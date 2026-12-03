"""Logistic regression by IRLS with Wald standard errors and Rubin's rules."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class LogitFit:
    coef: np.ndarray  # intercept first
    se: np.ndarray
    names: tuple[str, ...]


def fit_logit(X: np.ndarray, y: np.ndarray, names: tuple[str, ...], ridge: float = 1e-8, max_iter: int = 50) -> LogitFit:
    """Maximum-likelihood logistic regression (tiny ridge only for numerical stability)."""
    A = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(A.shape[1])
    for _ in range(max_iter):
        eta = np.clip(A @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-9, None)
        H = A.T @ (A * w[:, None]) + ridge * np.eye(A.shape[1])
        step = np.linalg.solve(H, A.T @ (y - p) - ridge * beta)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
    eta = np.clip(A @ beta, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    w = np.clip(p * (1 - p), 1e-9, None)
    cov = np.linalg.inv(A.T @ (A * w[:, None]) + ridge * np.eye(A.shape[1]))
    return LogitFit(beta, np.sqrt(np.diag(cov)), ("intercept",) + tuple(names))


def predict_proba(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    eta = np.clip(coef[0] + X @ coef[1:], -30, 30)
    return 1 / (1 + np.exp(-eta))


def rubin_pool(fits: list[LogitFit]) -> LogitFit:
    """Pool m fits with Rubin's rules: total variance = within + (1 + 1/m) * between."""
    m = len(fits)
    coefs = np.stack([f.coef for f in fits])
    ses2 = np.stack([f.se**2 for f in fits])
    qbar = coefs.mean(axis=0)
    ubar = ses2.mean(axis=0)
    b = coefs.var(axis=0, ddof=1) if m > 1 else np.zeros_like(qbar)
    total = ubar + (1 + 1 / m) * b
    return LogitFit(qbar, np.sqrt(total), fits[0].names)


def ci95(fit: LogitFit) -> tuple[np.ndarray, np.ndarray]:
    z = norm.ppf(0.975)
    return fit.coef - z * fit.se, fit.coef + z * fit.se
