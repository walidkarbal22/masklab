"""One MASKLAB replication: mask, impute, analyse, compare with the full-data truth."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .data import ALWAYS_OBSERVED, FEATURES, OUTCOME, TARGET_FEATURES
from .imputers import METHODS, impute
from .logistic import ci95, fit_logit, predict_proba, rubin_pool
from .mechanisms import apply_mask


@dataclass(frozen=True)
class RunConfig:
    mechanism: str = "MAR"
    rate: float = 0.3
    strength: float = 1.0
    n_train: int = 3000
    n_test: int = 5000
    seed: int = 0


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def split(df: pd.DataFrame, cfg: RunConfig):
    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(df))
    train = df.iloc[idx[: cfg.n_train]].reset_index(drop=True)
    test = df.iloc[idx[cfg.n_train : cfg.n_train + cfg.n_test]].reset_index(drop=True)
    return train, test, rng


def run_replication(df: pd.DataFrame, cfg: RunConfig, methods=METHODS) -> pd.DataFrame:
    """Return one row per method with reconstruction, prediction and inference metrics."""
    train, test, rng = split(df, cfg)
    mu, sd = train[FEATURES].mean(), train[FEATURES].std()
    sd = sd.replace(0, 1.0)

    def std_features(frame: pd.DataFrame) -> pd.DataFrame:
        return (frame[FEATURES] - mu) / sd

    # Truth: model fitted on the fully observed training sample.
    Xt = std_features(train)
    full = fit_logit(Xt.to_numpy(), train[OUTCOME].to_numpy(), tuple(FEATURES))
    full_ci = ci95(full)
    full_sig = np.abs(full.coef / full.se) > 1.96
    Xtest = std_features(test).to_numpy()
    ytest = test[OUTCOME].to_numpy()
    p_full = predict_proba(full.coef, Xtest)

    masked_df, mask = apply_mask(
        train[FEATURES + [OUTCOME]], cfg.mechanism, cfg.rate, TARGET_FEATURES, ALWAYS_OBSERVED, rng, cfg.strength
    )
    X_missing = masked_df[FEATURES + [OUTCOME]]  # the outcome is part of the imputation model, as recommended for inference
    realized = float(mask[TARGET_FEATURES].to_numpy().mean())

    rows = []
    for method in methods:
        completed = impute(method, X_missing, seed=cfg.seed)
        fits = []
        for comp in completed:
            Xc = (comp[FEATURES] - mu) / sd
            fits.append(fit_logit(Xc.to_numpy(), comp[OUTCOME].to_numpy(), tuple(FEATURES)))
        fit = rubin_pool(fits) if len(fits) > 1 else fits[0]
        lo, hi = ci95(fit)
        sig = np.abs(fit.coef / fit.se) > 1.96
        # Reconstruction error on the masked cells only (not for deletion).
        if method == "complete_case":
            nrmse = np.nan
        else:
            comp_mean = sum(c[FEATURES] for c in completed) / len(completed)
            errs = []
            for col in TARGET_FEATURES:
                m = mask[col].to_numpy()
                if m.any():
                    e = comp_mean[col].to_numpy()[m] - train[col].to_numpy()[m]
                    errs.append(np.sqrt(np.mean(e**2)) / train[col].std())
            nrmse = float(np.mean(errs))
        p = predict_proba(fit.coef, Xtest)
        bias = fit.coef[1:] - full.coef[1:]
        covered = (full.coef >= lo) & (full.coef <= hi)
        rows.append({
            "mechanism": cfg.mechanism, "rate": cfg.rate, "seed": cfg.seed, "method": method,
            "realized_missing_rate": realized,
            "n_used": len(completed[0]),
            "imputation_nrmse": nrmse,
            "auc": auc_score(ytest, p), "brier": brier(ytest, p),
            "auc_full": auc_score(ytest, p_full), "brier_full": brier(ytest, p_full),
            "coef_mae_std": float(np.mean(np.abs(bias) / full.se[1:])),
            "coef_rmse": float(np.sqrt(np.mean(bias**2))),
            "ci_coverage": float(covered[1:].mean()),
            "ci_width_ratio": float(np.mean((hi - lo)[1:] / (full_ci[1] - full_ci[0])[1:])),
            "conclusion_agreement": float((sig[1:] == full_sig[1:]).mean()),
            **{f"bias_{n}": float(b) for n, b in zip(FEATURES, bias)},
        })
    return pd.DataFrame(rows)


def run_detailed(df: pd.DataFrame, cfg: RunConfig, methods=METHODS) -> dict:
    """Like run_replication, but also return what the interface needs to draw.

    Returns the metrics table, the true and imputed values of every masked
    cell, and the coefficients with 95 percent intervals for the full-data
    model and each method.
    """
    train, test, rng = split(df, cfg)
    mu, sd = train[FEATURES].mean(), train[FEATURES].std().replace(0, 1.0)
    full = fit_logit(((train[FEATURES] - mu) / sd).to_numpy(), train[OUTCOME].to_numpy(), tuple(FEATURES))
    masked_df, mask = apply_mask(
        train[FEATURES + [OUTCOME]], cfg.mechanism, cfg.rate, TARGET_FEATURES, ALWAYS_OBSERVED, rng, cfg.strength
    )
    coefs = {"full data": (full.coef, *ci95(full))}
    imputed = {}
    for method in methods:
        completed = impute(method, masked_df[FEATURES + [OUTCOME]], seed=cfg.seed)
        fits = [fit_logit(((c[FEATURES] - mu) / sd).to_numpy(), c[OUTCOME].to_numpy(), tuple(FEATURES)) for c in completed]
        fit = rubin_pool(fits) if len(fits) > 1 else fits[0]
        coefs[method] = (fit.coef, *ci95(fit))
        if method != "complete_case":
            imputed[method] = sum(c[FEATURES] for c in completed) / len(completed)
    return {
        "metrics": run_replication(df, cfg, methods),
        "truth": train[FEATURES], "mask": mask[TARGET_FEATURES], "imputed": imputed,
        "coefs": coefs, "names": ("intercept",) + tuple(FEATURES),
    }
