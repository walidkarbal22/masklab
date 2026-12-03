import numpy as np
import pandas as pd
import pytest

from masklab.data import FEATURES, OUTCOME, load_adult
from masklab.experiments import RunConfig, auc_score, run_replication
from masklab.imputers import impute
from masklab.logistic import LogitFit, fit_logit, predict_proba, rubin_pool
from masklab.mechanisms import apply_mask, missingness_probabilities

DATA = "data/adult.data"


@pytest.fixture(scope="module")
def adult():
    return load_adult(DATA)


def synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2, z = rng.normal(size=(3, n))
    return pd.DataFrame({"a": x1, "b": 0.6 * x1 + 0.8 * x2, "z": z})


@pytest.mark.parametrize("mech", ["MCAR", "MAR", "MNAR"])
@pytest.mark.parametrize("rate", [0.1, 0.4])
def test_expected_rate_is_calibrated(mech, rate):
    p = missingness_probabilities(synthetic(), mech, rate, ["a", "b"], ["z"])
    assert p.mean().to_numpy() == pytest.approx([rate, rate], abs=1e-6)


def test_mcar_probability_is_constant():
    p = missingness_probabilities(synthetic(), "MCAR", 0.3, ["a"], ["z"])
    assert p["a"].nunique() == 1


def test_mar_depends_on_observed_not_on_own_value():
    df = synthetic(20000)
    p = missingness_probabilities(df, "MAR", 0.3, ["a"], ["z"], strength=2.0)["a"]
    assert abs(np.corrcoef(p, df["z"])[0, 1]) > 0.8
    assert abs(np.corrcoef(p, df["a"])[0, 1]) < 0.05


def test_mnar_depends_on_own_value():
    df = synthetic(20000)
    p = missingness_probabilities(df, "MNAR", 0.3, ["a"], ["z"], strength=2.0)["a"]
    assert np.corrcoef(p, df["a"])[0, 1] > 0.8


def test_invalid_mechanism_and_rate_rejected():
    df = synthetic()
    with pytest.raises(ValueError):
        missingness_probabilities(df, "XYZ", 0.2, ["a"], ["z"])
    with pytest.raises(ValueError):
        missingness_probabilities(df, "MCAR", 1.5, ["a"], ["z"])


def test_apply_mask_only_masks_target_columns_and_is_reproducible():
    df = synthetic()
    a, ma = apply_mask(df, "MCAR", 0.2, ["a"], ["z"], np.random.default_rng(3))
    b, mb = apply_mask(df, "MCAR", 0.2, ["a"], ["z"], np.random.default_rng(3))
    pd.testing.assert_frame_equal(ma, mb)
    assert a["b"].notna().all() and a["z"].notna().all()
    assert a["a"].isna().sum() == ma["a"].sum() > 0


def test_adult_loader(adult):
    assert len(adult) == 30162
    assert adult.notna().all().all()
    assert set(adult[OUTCOME].unique()) == {0.0, 1.0}


def test_logistic_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 2))
    true = np.array([-0.5, 1.0, -0.7])
    p = 1 / (1 + np.exp(-(true[0] + X @ true[1:])))
    y = (rng.random(20000) < p).astype(float)
    fit = fit_logit(X, y, ("x1", "x2"))
    assert fit.coef == pytest.approx(true, abs=0.08)
    assert np.all(fit.se > 0)


def test_rubin_pooling_adds_between_imputation_variance():
    names = ("i", "x")
    f1 = LogitFit(np.array([0.0, 1.0]), np.array([0.1, 0.1]), names)
    f2 = LogitFit(np.array([0.0, 1.4]), np.array([0.1, 0.1]), names)
    pooled = rubin_pool([f1, f2])
    assert pooled.coef[1] == pytest.approx(1.2)
    assert pooled.se[1] > 0.1
    assert pooled.se[0] == pytest.approx(0.1)


def test_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1.0])
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_imputers_fill_everything_and_keep_observed_values():
    df = synthetic()
    masked, mask = apply_mask(df, "MCAR", 0.2, ["a", "b"], ["z"], np.random.default_rng(0))
    for method in ["mean", "median", "knn", "iterative", "multiple_imputation"]:
        for comp in impute(method, masked):
            assert not comp.isna().any().any()
            observed = ~mask["a"].to_numpy()
            np.testing.assert_allclose(comp["a"].to_numpy()[observed], df["a"].to_numpy()[observed])
    assert len(impute("complete_case", masked)[0]) == (~mask[["a", "b"]].any(axis=1)).sum()


def test_replication_reproducible_and_complete(adult):
    cfg = RunConfig("MAR", 0.2, n_train=800, n_test=800, seed=5)
    a = run_replication(adult, cfg, methods=("mean", "multiple_imputation"))
    b = run_replication(adult, cfg, methods=("mean", "multiple_imputation"))
    pd.testing.assert_frame_equal(a, b)
    assert set(a["method"]) == {"mean", "multiple_imputation"}
    assert a["auc"].between(0.5, 1).all()
    assert (a["realized_missing_rate"] - 0.2).abs().max() < 0.05
