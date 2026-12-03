"""Reference dataset: UCI Adult (Census Income), complete cases only.

The fully observed table is the ground truth. Missing values are then
introduced under an explicit mechanism, so the true value behind every
masked cell is known and reconstruction error can be measured.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

# Variables that can be masked, and variables that stay fully observed.
TARGET_FEATURES = ["age", "education_num", "hours_per_week"]
ALWAYS_OBSERVED = ["sex_male", "married", "private_sector", "capital_gain_log", "capital_loss_log"]
FEATURES = TARGET_FEATURES + ALWAYS_OBSERVED
OUTCOME = "income_high"


def load_adult(path: str | Path) -> pd.DataFrame:
    """Load adult.data, drop rows with any missing field, build the analysis table."""
    df = pd.read_csv(
        path, header=None, names=COLUMNS, skipinitialspace=True, na_values="?"
    ).dropna()
    out = pd.DataFrame({
        "age": df["age"].astype(float),
        "education_num": df["education_num"].astype(float),
        "hours_per_week": df["hours_per_week"].astype(float),
        "sex_male": (df["sex"] == "Male").astype(float),
        "married": (df["marital_status"] == "Married-civ-spouse").astype(float),
        "private_sector": (df["workclass"] == "Private").astype(float),
        "capital_gain_log": np.log1p(df["capital_gain"].astype(float)),
        "capital_loss_log": np.log1p(df["capital_loss"].astype(float)),
        OUTCOME: (df["income"].str.strip().str.rstrip(".") == ">50K").astype(float),
    })
    return out.reset_index(drop=True)
