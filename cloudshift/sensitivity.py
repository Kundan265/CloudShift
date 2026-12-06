"""Sensitivity sweep for CloudShift's deadline padding.

padded_finish = T_est + safety_factor * (T_est - now) + risk_penalty_s * failure_score(env)

Sweeps both parameters on the reference workload and the E4 outage scenarios, with the
same workload trace and outage schedule per (scenario, seed). latency_aware is run once
per (scenario, seed) as the reference point.

    python -m cloudshift.sensitivity --seeds 5 --out results
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .experiments import experiments
from .config import load_profile
from .failures import FailureConfig, random_outages
from .metrics import summarize
from .schedulers import make_scheduler
from .simulator import simulate
from .workload import WorkloadConfig, generate

SAFETY_FACTORS = (0.0, 0.05, 0.1, 0.2, 0.4)
RISK_PENALTIES = (0.0, 15.0, 30.0, 60.0, 120.0)
SCENARIOS = ("no-failure", "aws-outage", "local-outage", "random-outages")
KEEP = ["total_cost_usd", "p95_latency_s", "workflow_deadline_miss_rate",
        "task_deadline_miss_rate", "transfer_gb", "reassignments"]


def _run(scenario: str, seed: int, n_workflows: int) -> list[dict]:
    variant = next(v for v in experiments()["E4"] if v.name == scenario)
    profile = load_profile(overrides=variant.profile)
    wl = generate(WorkloadConfig(n_workflows=n_workflows, seed=seed))
    if variant.outages == "random":
        outages = random_outages(profile.env_names, wl.workflows[-1].arrival, n=3,
                                 mean_duration_s=90, seed=seed)
    else:
        outages = list(variant.outages or [])
    fc = FailureConfig(outages, detection_delay_s=variant.detection_delay_s)
    rows = []
    tag = {"scenario": scenario, "seed": seed}
    s = summarize(simulate(profile, wl, make_scheduler("latency_aware"), fc))
    rows.append({**tag, "strategy": "latency_aware", "safety_factor": None,
                 "risk_penalty_s": None, **{k: s.get(k) for k in KEEP}})
    for sf in SAFETY_FACTORS:
        for rp in RISK_PENALTIES:
            sch = make_scheduler("cloudshift", safety_factor=sf, risk_penalty_s=rp)
            s = summarize(simulate(profile, wl, sch, fc))
            rows.append({**tag, "strategy": "cloudshift", "safety_factor": sf,
                         "risk_penalty_s": rp, **{k: s.get(k) for k in KEEP}})
    return rows


def run(seeds: int, n_workflows: int, out: Path, jobs: int | None) -> pd.DataFrame:
    args = [(sc, s, n_workflows) for sc in SCENARIOS for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for chunk in pool.map(_run, *zip(*args)) for r in chunk]
    df = pd.DataFrame(rows)
    d = out / "sensitivity"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "summary.csv", index=False)
    return df


def plot(df: pd.DataFrame, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cs = df[df.strategy == "cloudshift"]
    ref = df[df.strategy == "latency_aware"].groupby("scenario")
    metrics = [("total_cost_usd", "Modelled cost (USD)"),
               ("workflow_deadline_miss_rate", "Workflow deadline-miss rate")]
    fig, axes = plt.subplots(len(metrics), len(SCENARIOS),
                             figsize=(4.2 * len(SCENARIOS), 3.4 * len(metrics)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for j, sc in enumerate(SCENARIOS):
        sub = cs[cs.scenario == sc].groupby(["risk_penalty_s", "safety_factor"])
        for i, (col, label) in enumerate(metrics):
            ax = axes[i, j]
            mean = sub[col].mean()
            for k, rp in enumerate(RISK_PENALTIES):
                ax.plot(SAFETY_FACTORS, [mean[(rp, sf)] for sf in SAFETY_FACTORS], marker="o",
                        ms=3, color=cmap(k / (len(RISK_PENALTIES) - 1)),
                        label=f"risk penalty {rp:g}s")
            ax.axhline(ref[col].mean()[sc], color="#4c78a8", ls="--", lw=1,
                       label="latency_aware")
            ax.axvline(0.2, color="grey", ls=":", lw=1)
            ax.set_title(f"{sc}: {label}" if i == 0 else label, fontsize=9)
            ax.set_xlabel("safety factor" if i == len(metrics) - 1 else "", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle("CloudShift padding sensitivity (simulated; mean over seeds; "
                 "dotted = default safety 0.2)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out / "sensitivity" / "sensitivity.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def table(df: pd.DataFrame) -> pd.DataFrame:
    cs = df[df.strategy == "cloudshift"]
    return (cs.groupby(["scenario", "safety_factor", "risk_penalty_s"])
            [["total_cost_usd", "p95_latency_s", "workflow_deadline_miss_rate"]].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workflows", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    df = run(args.seeds, args.workflows, args.out, args.jobs)
    print(f"{len(df)} runs in {time.time() - t0:.1f}s")
    print(plot(df, args.out))
    with pd.option_context("display.max_rows", 200):
        print(table(df).round(3).to_string())


if __name__ == "__main__":
    main()
