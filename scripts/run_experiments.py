"""Run the MASKLAB experiment grid and write experiments/results/.

    python scripts/run_experiments.py --mechanism MCAR     # one mechanism
    python scripts/run_experiments.py --aggregate          # build summary from raw runs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from masklab.data import load_adult  # noqa: E402
from masklab.experiments import RunConfig, run_replication  # noqa: E402

RATES = [0.1, 0.3, 0.5]
N_SEEDS = 30
OUT = ROOT / "experiments" / "results"
_DF = None


def _init():
    global _DF
    _DF = load_adult(ROOT / "data" / "adult.data")


def _job(args):
    mech, rate, seed = args
    return run_replication(_DF, RunConfig(mechanism=mech, rate=rate, seed=seed))


def run(mech: str, rate: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _init()
    frames = [_job((mech, rate, s)) for s in range(N_SEEDS)]
    pd.concat(frames).to_csv(OUT / f"raw_{mech}_{rate}.csv", index=False)


def aggregate() -> None:
    raw = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("raw_*.csv"))])
    metrics = ["imputation_nrmse", "auc", "brier", "coef_mae_std", "coef_rmse", "ci_coverage",
               "ci_width_ratio", "conclusion_agreement", "n_used", "bias_education_num", "bias_age", "bias_hours_per_week"]
    g = raw.groupby(["mechanism", "rate", "method"])
    summary = g[metrics].mean()
    for m in ["coef_mae_std", "auc", "ci_coverage"]:
        summary[m + "_se"] = g[m].std() / (g.size() ** 0.5)
    summary["auc_drop_vs_full"] = g["auc_full"].mean() - summary["auc"]
    summary["n_replications"] = g.size()
    summary = summary.reset_index()
    summary.to_csv(OUT / "metrics.csv", index=False)
    info = {
        "dataset": "UCI Adult (Census Income), complete cases",
        "n_complete_cases": 30162, "n_train_per_run": 3000, "n_test_per_run": 5000,
        "masked_variables": ["age", "education_num", "hours_per_week"],
        "rates": RATES, "replications_per_cell": N_SEEDS, "methods": sorted(raw["method"].unique().tolist()),
        "realized_missing_rate_mean": raw.groupby("mechanism")["realized_missing_rate"].mean().round(4).to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(info, indent=2))
    print(summary[["mechanism", "rate", "method", "imputation_nrmse", "auc", "coef_mae_std", "ci_coverage", "conclusion_agreement"]].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanism", choices=["MCAR", "MAR", "MNAR"])
    ap.add_argument("--rate", type=float, choices=RATES)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.mechanism:
        run(a.mechanism, a.rate)
    if a.aggregate:
        aggregate()
