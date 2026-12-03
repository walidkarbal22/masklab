"""Missingness mechanisms: MCAR, MAR and MNAR.

For each masked variable j the probability that entry i is missing is

    MCAR:  p_ij = r
    MAR:   p_ij = sigmoid(a_j + w . z_i)         z_i = always-observed covariates
    MNAR:  p_ij = sigmoid(a_j + s * x_ij_std)    depends on the masked value itself

The intercept a_j is calibrated by bisection so that the expected missing
rate equals the requested rate r exactly. ``strength`` controls how
strongly missingness depends on the driver (MAR covariates or the value).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MECHANISMS = ("MCAR", "MAR", "MNAR")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate(score: np.ndarray, rate: float) -> np.ndarray:
    """Return probabilities sigmoid(a + score) with mean equal to rate."""
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(mid + score).mean() < rate:
            lo = mid
        else:
            hi = mid
    return _sigmoid((lo + hi) / 2 + score)


def _standardize(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / (sd if sd > 0 else 1.0)


def missingness_probabilities(
    df: pd.DataFrame,
    mechanism: str,
    rate: float,
    masked: list[str],
    observed: list[str],
    strength: float = 1.0,
) -> pd.DataFrame:
    if mechanism not in MECHANISMS:
        raise ValueError(f"Unknown mechanism {mechanism!r}")
    if not 0.0 < rate < 1.0:
        raise ValueError("rate must be in (0, 1)")
    probs = {}
    z = None
    if mechanism == "MAR":
        z = sum(_standardize(df[c].to_numpy()) for c in observed) / np.sqrt(len(observed))
    for col in masked:
        if mechanism == "MCAR":
            p = np.full(len(df), rate)
        elif mechanism == "MAR":
            p = _calibrate(strength * z, rate)
        else:
            p = _calibrate(strength * _standardize(df[col].to_numpy()), rate)
        probs[col] = p
    return pd.DataFrame(probs, index=df.index)


def apply_mask(
    df: pd.DataFrame,
    mechanism: str,
    rate: float,
    masked: list[str],
    observed: list[str],
    rng: np.random.Generator,
    strength: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (data with NaN, boolean mask of the introduced missing cells)."""
    probs = missingness_probabilities(df, mechanism, rate, masked, observed, strength)
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in masked:
        mask[col] = rng.random(len(df)) < probs[col].to_numpy()
    out = df.copy()
    out = out.mask(mask)
    return out, mask
