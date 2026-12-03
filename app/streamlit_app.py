"""MASKLAB: an interactive laboratory for missing data.

    streamlit run app/streamlit_app.py

Pick a missingness mechanism and rate, then run one replication on the
UCI Adult data. The app shows what the imputers reconstructed and how
the statistical conclusions changed. It never claims to detect the real
mechanism of a dataset: it studies the consequences of a stated one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from masklab.data import TARGET_FEATURES, load_adult  # noqa: E402
from masklab.experiments import RunConfig, run_detailed  # noqa: E402
from masklab.imputers import METHODS  # noqa: E402

DATA = ROOT / "data" / "adult.data"
RESULTS = ROOT / "experiments" / "results" / "metrics.csv"
COLORS = {"truth": "#8A94A6", "mean": "#FFB74D", "median": "#FFD54F", "knn": "#81C784",
          "iterative": "#BA68C8", "multiple_imputation": "#4FC3F7", "complete_case": "#E57373", "full data": "#E6EDF7"}
EXPLAIN = {
    "MCAR": "Missing completely at random: every entry has the same chance of being missing.",
    "MAR": "Missing at random: the chance depends on fully observed variables (sex, marital status, sector, capital gain and loss).",
    "MNAR": "Missing not at random: the chance depends on the hidden value itself (larger values are more likely to be missing).",
}

st.set_page_config(page_title="MASKLAB", layout="wide")
st.markdown(
    """<style>.block-container{padding-top:4rem;max-width:1280px}
    .brand{letter-spacing:.18em;font-size:.8rem;color:#4FC3F7;margin:0}
    .title{font-size:2.1rem!important;font-weight:700;line-height:1.2;margin:0 0 .2rem 0}
    .sub{color:#9AA7BC;margin-bottom:1.2rem}</style>""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data():
    return load_adult(DATA)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_run(mechanism, rate, strength, seed):
    return run_detailed(get_data(), RunConfig(mechanism, rate, strength, seed=seed))


@st.cache_data(show_spinner=False)
def get_benchmark():
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()


def style(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=40, r=20, t=40, b=40), legend=dict(orientation="h", y=1.1))
    return fig


st.markdown('<p class="brand">MASKLAB  |  v0.1.0</p>', unsafe_allow_html=True)
st.markdown('<p class="title">The Missing Data Laboratory</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Hide values from a real dataset under a stated mechanism, repair them with different methods, '
            "and measure whether the statistical conclusions survive. The hidden truth is known, so every error is measured.</p>",
            unsafe_allow_html=True)

if not DATA.exists():
    st.error("data/adult.data not found. Run `python scripts/download_data.py` first.")
    st.stop()

with st.sidebar:
    st.header("Experiment")
    with st.form("cfg"):
        mechanism = st.selectbox("Missingness mechanism", ["MCAR", "MAR", "MNAR"], index=1)
        rate = st.select_slider("Missing rate per masked variable", [0.1, 0.2, 0.3, 0.4, 0.5], value=0.3,
                                format_func=lambda v: f"{int(v * 100)}%")
        strength = st.select_slider("Dependence strength (MAR, MNAR)", [0.5, 1.0, 1.5, 2.0], value=1.0)
        seed = st.number_input("Random seed", 0, 10**6, 0, 1)
        go_run = st.form_submit_button("Run experiment", type="primary", width="stretch")
    st.caption("Fixed: 3000 training rows, 5000 held-out test rows, masked variables age, education years and hours per week. "
               "The outcome (income above 50K) is part of the imputation model.")

if go_run:
    try:
        with st.spinner("Running experiment"):
            st.session_state["res"] = (cached_run(mechanism, float(rate), float(strength), int(seed)), mechanism, rate, strength, seed)
    except Exception as exc:
        st.session_state["err"] = f"{type(exc).__name__}: {exc}"

tabs = st.tabs(["Overview", "Reconstruction", "Conclusions", "Benchmark", "Limitations"])
state = st.session_state.get("res")

with tabs[0]:
    if "err" in st.session_state:
        st.error(st.session_state["err"])
    if state is None:
        st.info("Choose a mechanism in the sidebar and press Run experiment.")
        for k, v in EXPLAIN.items():
            st.markdown(f"**{k}.** {v}")
    else:
        res, mech, rt, stg, sd = state
        m = res["metrics"].set_index("method")
        st.markdown(f"**{mech}.** {EXPLAIN[mech]}")
        st.caption(f"Rate {rt:.0%}, strength {stg}, seed {sd}. Realized missing rate {m['realized_missing_rate'].iloc[0]:.1%}. "
                   f"Complete cases left for deletion: {int(m.loc['complete_case', 'n_used'])} of 3000.")
        show = m[["imputation_nrmse", "auc", "brier", "coef_mae_std", "ci_coverage", "conclusion_agreement"]].rename(columns={
            "imputation_nrmse": "reconstruction NRMSE", "auc": "test AUC", "brier": "test Brier",
            "coef_mae_std": "coefficient error (in std errors)", "ci_coverage": "CI covers truth",
            "conclusion_agreement": "same significance as truth"})
        st.dataframe(show.round(3), width="stretch")
        st.caption(f"Test AUC of the model fitted on the complete data: {m['auc_full'].iloc[0]:.3f}. "
                   "One replication is noisy. The Benchmark tab averages 30 replications per cell.")

with tabs[1]:
    if state is None:
        st.info("Run an experiment first.")
    else:
        res, *_ = state
        var = st.selectbox("Masked variable", TARGET_FEATURES, key="var")
        mask = res["mask"][var].to_numpy()
        truth = res["truth"][var].to_numpy()
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=truth[mask], name="hidden true values", marker_color=COLORS["truth"], opacity=0.7, histnorm="probability density"))
        for k, imp in res["imputed"].items():
            fig.add_trace(go.Histogram(x=imp[var].to_numpy()[mask], name=f"{k}", marker_color=COLORS[k], opacity=0.45, histnorm="probability density", visible=True if k in ("mean", "multiple_imputation") else "legendonly"))
        fig.update_layout(barmode="overlay")
        st.plotly_chart(style(fig), width="stretch")
        st.caption("Distribution of the hidden values and of what each method put in their place. Click legend entries to show other methods. "
                   "Mean imputation collapses all values to one point; reconstruction error alone does not show this.")
        rows = []
        for k, imp in res["imputed"].items():
            e = imp[var].to_numpy()[mask] - truth[mask]
            rows.append({"method": k, "RMSE": np.sqrt(np.mean(e**2)), "MAE": np.mean(np.abs(e)),
                         "std of imputed values": imp[var].to_numpy()[mask].std(), "std of hidden truth": truth[mask].std()})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")

with tabs[2]:
    if state is None:
        st.info("Run an experiment first.")
    else:
        res, *_ = state
        names = res["names"][1:]
        fig = go.Figure()
        for i, (k, (c, lo, hi)) in enumerate(res["coefs"].items()):
            fig.add_trace(go.Scatter(x=c[1:], y=[f"{n}" for n in names], mode="markers", name=k,
                                     marker=dict(color=COLORS[k], size=9, symbol="diamond" if k == "full data" else "circle"),
                                     error_x=dict(type="data", symmetric=False, array=(hi - c)[1:], arrayminus=(c - lo)[1:], thickness=1.2)))
        fig.update_xaxes(title_text="logistic coefficient (standardized feature) with 95% interval")
        st.plotly_chart(style(fig, 560), width="stretch")
        st.caption("Each row is one coefficient of the income model. The white diamond is the model fitted on the complete data, the hidden truth. "
                   "A good method puts its interval around the diamond. Single imputation reports intervals as if the filled values were real; "
                   "multiple imputation adds the between-imputation variance (Rubin's rules).")

with tabs[3]:
    b = get_benchmark()
    if b.empty:
        st.warning("experiments/results/metrics.csv not found. Run scripts/run_experiments.py first.")
    else:
        st.markdown("Stored results, 30 replications per mechanism, rate and method (seeds 0 to 29). Interactive runs are separate.")
        metric = st.selectbox("Metric", ["coef_mae_std", "ci_coverage", "conclusion_agreement", "imputation_nrmse", "auc"], format_func=lambda v: {
            "coef_mae_std": "coefficient error (std errors, lower is better)", "ci_coverage": "95% interval coverage (target 0.95)",
            "conclusion_agreement": "same significance as truth", "imputation_nrmse": "reconstruction NRMSE", "auc": "test AUC"}[v])
        cols = st.columns(3)
        for col, mech in zip(cols, ["MCAR", "MAR", "MNAR"]):
            fig = go.Figure()
            for k in METHODS:
                d = b[(b.mechanism == mech) & (b.method == k)]
                if d[metric].notna().any():
                    fig.add_trace(go.Scatter(x=d["rate"] * 100, y=d[metric], mode="lines+markers", name=k, line=dict(color=COLORS[k])))
            if metric == "ci_coverage":
                fig.add_hline(y=0.95, line_dash="dot", line_color="#9AA7BC")
            fig.update_layout(title=mech, xaxis_title="missing rate (%)", showlegend=mech == "MNAR")
            col.plotly_chart(style(fig, 360), width="stretch")
        st.dataframe(b.round(3), hide_index=True, width="stretch")

with tabs[4]:
    st.markdown(
        """
**Mechanisms are specified, not detected.** MNAR cannot be identified from the observed data alone. This lab studies the consequences of a stated mechanism and does not infer which one a real dataset has.

**One dataset, three masked variables.** Results come from UCI Adult complete cases (30,162 rows) with age, education years and hours per week masked. Other datasets and variable types may behave differently.

**Weak predictors.** The masked variables are only weakly predictable from the others, so reconstruction error stays near the spread of the variable for every method. Differences between imputers show up mainly in inference, not in reconstruction.

**Outcome in the imputation model.** The income outcome is used to impute the features, which is recommended for inference. It makes single imputation overstate associations, which the benchmark shows.

**Multiple imputation uses a Bayesian ridge model** with posterior sampling (m = 5) inside scikit-learn's iterative imputer. It is not a full chained-equations implementation, and interval coverage is only approximate.

**Replications.** Benchmark cells average 30 replications of 3000 training rows. Standard errors of the averages are in `metrics.csv`.
        """
      )
