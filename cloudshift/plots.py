"""Matplotlib comparison charts (mean +/- std across seeds)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STRATEGY_COLORS = {"round_robin": "#8c8c8c", "lowest_cost": "#e6a03c",
                   "latency_aware": "#4c78a8", "cloudshift": "#2a9d6f"}
METRICS = [("total_cost_usd", "Modelled cost (USD)"),
           ("p95_latency_s", "P95 workflow latency (s)"),
           ("workflow_deadline_miss_rate", "Workflow deadline-miss rate"),
           ("transfer_gb", "Data transferred (GB)")]
E4_RECOVERY_METRICS = [("reassignments", "Reassigned tasks"),
                       ("lineage_reruns", "Lineage re-executions"),
                       ("recovery_success_rate", "Recovery success rate"),
                       ("wasted_cost_usd", "Wasted compute (USD)")]


def bar_grid(summary: pd.DataFrame, metrics=METRICS, title: str = "") -> plt.Figure:
    variants = list(dict.fromkeys(summary.variant))
    strategies = [s for s in STRATEGY_COLORS if s in set(summary.strategy)]
    g = summary.groupby(["variant", "strategy"])
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.2))
    x = np.arange(len(variants))
    w = 0.8 / len(strategies)
    for ax, (col, label) in zip(np.atleast_1d(axes), metrics):
        mean, std = g[col].mean(), g[col].std().fillna(0)
        for i, s in enumerate(strategies):
            m = [mean.get((v, s), np.nan) for v in variants]
            e = [std.get((v, s), 0) for v in variants]
            ax.bar(x + (i - (len(strategies) - 1) / 2) * w, m, w, yerr=e, capsize=2,
                   label=s, color=STRATEGY_COLORS[s])
        ax.set_title(label, fontsize=10)
        ax.set_xticks(x, variants, rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        if col.startswith("p95") and mean.max() / max(mean.min(), 1e-9) > 20:
            ax.set_yscale("log")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(strategies), fontsize=9,
               frameon=False)
    fig.suptitle(f"{title}  (simulated; mean ± std over seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_experiment(summary: pd.DataFrame, out_dir: Path) -> Path:
    exp = summary.experiment.iloc[0]
    fig = bar_grid(summary, title=exp)
    path = Path(out_dir) / f"{exp}_comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    if exp == "E4":
        fig = bar_grid(summary, E4_RECOVERY_METRICS, title="E4 recovery")
        fig.savefig(Path(out_dir) / "E4_recovery.png", dpi=130)
        plt.close(fig)
    return path
