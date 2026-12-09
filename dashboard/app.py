"""CloudShift dashboard.   streamlit run dashboard/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from cloudshift import (STRATEGIES, FailureConfig, Outage, WorkloadConfig, generate,  # noqa: E402
                        load_profile, make_scheduler, simulate)
from cloudshift.experiments import experiments, run_one  # noqa: E402
from cloudshift.metrics import summarize, task_frame  # noqa: E402
from cloudshift.plots import E4_RECOVERY_METRICS, METRICS, STRATEGY_COLORS, bar_grid  # noqa: E402

ENV_COLORS = {"local": "#6c5ce7", "aws": "#e6a03c", "gcp": "#4c78a8"}

st.set_page_config(page_title="CloudShift", layout="wide")
st.title("CloudShift: multi-cloud scheduling simulator")
st.caption("All costs and timings are **modelled** from stated assumptions "
           "(cloudshift/profiles/environments.json). They aren't measurements of real clouds.")


@st.cache_data(show_spinner="Simulating all four strategies…")
def run_all(wcfg: dict, outage: tuple | None, detection_delay: float, overrides: dict):
    profile = load_profile(overrides=overrides)
    wl = generate(WorkloadConfig(**wcfg))
    fc = FailureConfig([Outage(*outage)] if outage else [], detection_delay_s=detection_delay)
    summaries, traces, env_events = [], [], []
    for name in STRATEGIES:
        res = simulate(profile, wl, make_scheduler(name), fc)
        summaries.append(summarize(res))
        traces.append(task_frame(res))
        env_events = res.env_events
    return pd.DataFrame(summaries), pd.concat(traces), env_events


live, saved = st.tabs(["Interactive simulation", "Experiment results (E1–E5)"])

with live:
    with st.sidebar:
        st.header("Workload")
        n = st.slider("Workflows", 20, 400, 150, 10)
        rate = st.slider("Arrival rate (workflows/s)", 0.1, 0.8, 0.4, 0.05)
        arrival = st.radio("Arrival pattern", ["steady", "bursty"], horizontal=True)
        locality = st.radio("Data locality", ["high", "low"], horizontal=True)
        scale = st.select_slider("Data size multiplier", [0.5, 1, 2, 5, 10], 1)
        restricted = st.slider("Restricted-data fraction", 0.0, 0.5, 0.15, 0.05)
        slack = st.slider("Deadline slack", 1.5, 6.0, 3.0, 0.5)
        seed = st.number_input("Seed", 0, 10_000, 0)
        st.header("Resources")
        local_cpu = st.slider("Local CPU workers", 2, 32, 8)
        egress_mult = st.select_slider("Egress price multiplier", [0.0, 0.25, 0.5, 1.0, 2.0], 1.0)
        st.header("Failure injection")
        fail_env = st.selectbox("Fail environment", ["none", "aws", "gcp", "local"])
        fail_at = st.slider("Outage start (s)", 0, 600, 150, 10)
        fail_dur = st.slider("Outage duration (s)", 10, 600, 150, 10)
        detect = st.slider("Detection delay (s)", 0, 60, 5)

    base = load_profile()
    overrides = {"local": {"cpu": {"workers": local_cpu}}}
    for e, spec in base.environments.items():
        overrides.setdefault(e, {})["egress_price_per_gb"] = spec.egress_price_per_gb * egress_mult
    wcfg = dict(n_workflows=n, rate=rate, arrival=arrival, locality=locality, data_scale=scale,
                restricted_fraction=restricted, deadline_slack=slack, seed=int(seed))
    outage = None if fail_env == "none" else (fail_env, float(fail_at), float(fail_dur))
    summary, traces, env_events = run_all(wcfg, outage, float(detect), overrides)

    st.subheader("Strategy comparison")
    show = ["total_cost_usd", "transfer_cost_usd", "avg_latency_s", "p95_latency_s",
            "workflow_deadline_miss_rate", "transfer_gb", "utilization",
            "reassignments", "lineage_reruns", "recovery_success_rate", "sched_overhead_us"]
    st.dataframe(summary.set_index("strategy")[show].T.style.format("{:.3f}"),
                 width="stretch")
    fig = bar_grid(summary.assign(variant="current"), METRICS, title="Current scenario")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Task placement over time")
    cols = st.columns(len(STRATEGIES))
    for col, name in zip(cols, STRATEGIES):
        df = traces[(traces.strategy == name) & traces.start.notna()]
        fig, ax = plt.subplots(figsize=(4, 2.6))
        for env, c in ENV_COLORS.items():
            d = df[df.env == env]
            ax.scatter(d.start, d.env, s=4, color=c, alpha=0.5)
        for ev in env_events:
            ax.axvline(ev["time"], color={"fail": "red", "detected": "orange",
                                          "recover": "green"}[ev["event"]], lw=1, ls="--")
        ax.set_title(name, color=STRATEGY_COLORS[name], fontsize=10)
        ax.set_xlabel("start time (s)", fontsize=8)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        col.pyplot(fig)
        plt.close(fig)
    if env_events:
        st.caption("Dashed lines: red = failure, orange = detected by scheduler, green = recovered.")

    st.subheader("Share of completed tasks per environment")
    share = summary.set_index("strategy")[[c for c in summary.columns if c.startswith("share_")]]
    share = share.rename(columns=lambda c: c[6:])
    # Streamlit applies the colour list in column order, so build it from the columns.
    st.bar_chart(share, stack=True, color=[ENV_COLORS[e] for e in share.columns])

@st.cache_data(show_spinner="Re-running experiment with the sidebar settings…")
def rerun_experiment(exp: str, base_workload: dict, base_profile: dict, n_workflows: int,
                     seeds: int) -> pd.DataFrame:
    rows = []
    for variant in experiments()[exp]:
        for s in range(seeds):
            rows += run_one(exp, variant, s, n_workflows, base_workload, base_profile)[0]
    return pd.DataFrame(rows)


with saved:
    res_dir = ROOT / "results"
    source = st.radio(
        "Results source",
        ["Saved full runs (200 workflows, 5 seeds)", "Re-run with the sidebar settings"],
        horizontal=True)
    rerun = source.startswith("Re-run")
    exps = (list(experiments()) if rerun else
            sorted(p.name for p in res_dir.glob("E*") if (p / "summary.csv").exists()))
    if not exps:
        st.info("No saved results. Run `python -m cloudshift.experiments --exp all`, "
                "or choose 'Re-run with the sidebar settings'.")
    else:
        exp = st.selectbox("Experiment", exps)
        if rerun:
            seeds = st.slider("Seeds", 1, 5, 2)
            st.caption(
                "Each variant starts from the sidebar's workload and resource settings, then "
                "applies its own change (e.g. E1 sets the arrival rate, E3 locality and data "
                "size). The sidebar's failure injection is not used: E4 defines its own outages. "
                "Saved files in results/ are not changed.")
            base_workload = {k: v for k, v in wcfg.items() if k not in ("n_workflows", "seed")}
            summary = rerun_experiment(exp, base_workload, overrides, n, seeds)
        else:
            st.caption("Fixed results from `python -m cloudshift.experiments`; "
                       "the sidebar settings do not change them.")
            summary = pd.read_csv(res_dir / exp / "summary.csv")
        metric = st.selectbox("Metric", [c for c in summary.columns
                                         if c not in ("experiment", "variant", "seed", "strategy")])
        piv = summary.groupby(["variant", "strategy"], sort=False)[metric].agg(["mean", "std"])
        st.dataframe(piv.unstack("strategy").style.format("{:.3f}"), width="stretch")
        if rerun:
            figs = [bar_grid(summary, METRICS, title=f"{exp} (sidebar settings)")]
            if exp == "E4":
                figs.append(bar_grid(summary, E4_RECOVERY_METRICS, title="E4 recovery"))
            for fig in figs:
                st.pyplot(fig)
                plt.close(fig)
        else:
            for png in sorted((res_dir / exp).glob("*.png")):
                st.image(str(png), width="stretch")
