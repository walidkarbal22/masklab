"""Imputation methods compared by MASKLAB.

Every method takes a data frame with NaN and returns one or several
completed frames. The frame includes the analysis outcome, which belongs in
the imputation model: imputing without it biases coefficients toward zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge

METHODS = ("complete_case", "mean", "median", "knn", "iterative", "multiple_imputation")
N_MULTIPLE = 5


def _frame(values: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(values, index=like.index, columns=like.columns)


def impute(method: str, X: pd.DataFrame, seed: int = 0) -> list[pd.DataFrame]:
    """Return a list of completed feature frames (one, or m for multiple imputation).

    complete_case returns the rows without missing values only.
    """
    if method == "complete_case":
        return [X.dropna()]
    if method in ("mean", "median"):
        imp = SimpleImputer(strategy=method)
        return [_frame(imp.fit_transform(X), X)]
    if method == "knn":
        Z, mu, sd = _scaled(X)
        imp = KNNImputer(n_neighbors=5)
        return [_unscale(_frame(imp.fit_transform(Z), X), mu, sd)]
    if method == "iterative":
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=seed, sample_posterior=False)
        return [_frame(imp.fit_transform(X), X)]
    if method == "multiple_imputation":
        out = []
        for k in range(N_MULTIPLE):
            imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=seed * 100 + k, sample_posterior=True)
            out.append(_frame(imp.fit_transform(X), X))
        return out
    raise ValueError(f"Unknown method {method!r}")


def _scaled(X: pd.DataFrame):
    mu = X.mean()
    sd = X.std().replace(0, 1.0)
    return (X - mu) / sd, mu, sd


def _unscale(Z: pd.DataFrame, mu: pd.Series, sd: pd.Series) -> pd.DataFrame:
    return Z * sd + mu
