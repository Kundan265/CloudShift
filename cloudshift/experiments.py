"""Experiment runner for E1-E5. Every strategy gets the identical workload trace and
failure schedule for a given (variant, seed).

    python -m cloudshift.experiments --exp all --seeds 5 --out results
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import load_profile
from .failures import FailureConfig, Outage, random_outages
from .metrics import summarize, task_frame, workflow_frame
from .schedulers import STRATEGIES, make_scheduler
from .simulator import simulate
from .workload import WorkloadConfig, generate


@dataclass
class Variant:
    name: str
    workload: dict = field(default_factory=dict)          # WorkloadConfig overrides
    profile: dict = field(default_factory=dict)           # load_profile overrides
    outages: list[Outage] | str | None = None             # list, "random", or None
    detection_delay_s: float = 5.0


def experiments() -> dict[str, list[Variant]]:
    base_egress = {e.name: e.egress_price_per_gb for e in load_profile().environments.values()}
    return {
        "E1": [Variant(f"rate={r}", {"rate": r}) for r in (0.2, 0.4, 0.6)],
        "E2": [Variant("steady", {"arrival": "steady"}),
               Variant("bursty", {"arrival": "bursty"}),
               Variant("bursty-sharp", {"arrival": "bursty", "burst_multiplier": 3.5,
                                        "burst_on_s": 20, "burst_off_s": 100})],
        "E3": [Variant(f"{loc}-locality,data x{s}", {"locality": loc, "data_scale": s})
               for s in (1, 5) for loc in ("high", "low")],
        "E4": [Variant("no-failure"),
               Variant("aws-outage", outages=[Outage("aws", 150, 150)]),
               Variant("local-outage", outages=[Outage("local", 150, 120)]),
               Variant("aws-outage,slow-detect", outages=[Outage("aws", 150, 150)],
                       detection_delay_s=30.0),
               Variant("random-outages", outages="random")],
        "E5": [Variant("baseline"),
               Variant("gcp-spot-price", profile={"gcp": {"cpu": {"price_per_hour": 0.06},
                                                          "gpu": {"price_per_hour": 0.17}}}),
               Variant("small-local", profile={"local": {"cpu": {"workers": 4}}}),
               Variant("large-local", profile={"local": {"cpu": {"workers": 16},
                                                         "gpu": {"workers": 2}}}),
               Variant("cheap-egress", profile={e: {"egress_price_per_gb": p * 0.25}
                                                for e, p in base_egress.items()})],
        # Mechanism check: only CloudShift ranks sites using the deadline, so more slack
        # should let it pick cheaper placements while the other policies' choices stay fixed.
        "E6": [Variant(f"slack={s}", {"deadline_slack": s}) for s in (1.5, 2.0, 3.0, 4.0, 6.0)],
    }


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def run_one(exp: str, variant: Variant, seed: int, n_workflows: int,
            base_workload: dict | None = None, base_profile: dict | None = None):
    """Run all strategies on one (variant, seed).

    ``base_workload`` / ``base_profile`` set the reference scenario (e.g. from the
    dashboard sidebar); the variant's own overrides are applied on top of them.
    """
    profile = load_profile(overrides=_deep_merge(base_profile or {}, variant.profile))
    wcfg = dataclasses.replace(WorkloadConfig(n_workflows=n_workflows, seed=seed),
                               **{**(base_workload or {}), **variant.workload})
    wl = generate(wcfg)
    horizon = wl.workflows[-1].arrival
    if variant.outages == "random":
        outages = random_outages(profile.env_names, horizon, n=3, mean_duration_s=90, seed=seed)
    else:
        outages = list(variant.outages or [])
    fcfg = FailureConfig(outages, detection_delay_s=variant.detection_delay_s)
    summaries, traces, wtraces = [], [], []
    for name in STRATEGIES:
        res = simulate(profile, wl, make_scheduler(name), fcfg)
        tag = {"experiment": exp, "variant": variant.name, "seed": seed}
        summaries.append({**tag, **summarize(res)})
        traces.append(task_frame(res).assign(**tag))
        wtraces.append(workflow_frame(res).assign(**tag))
    return summaries, pd.concat(traces), pd.concat(wtraces)


def run_experiment(exp: str, seeds: int, n_workflows: int, out: Path, jobs: int) -> pd.DataFrame:
    variants = experiments()[exp]
    jobs_list = [(exp, v, s, n_workflows) for v in variants for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run_one, *zip(*jobs_list)))
    summary = pd.DataFrame([row for r in results for row in r[0]])
    d = out / exp
    d.mkdir(parents=True, exist_ok=True)
    summary.to_csv(d / "summary.csv", index=False)
    pd.concat([r[1] for r in results]).to_csv(d / "tasks.csv.gz", index=False)
    pd.concat([r[2] for r in results]).to_csv(d / "workflows.csv.gz", index=False)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="all", help="E1..E6 or 'all'")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workflows", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    exps = list(experiments()) if args.exp == "all" else args.exp.split(",")
    for exp in exps:
        t0 = time.time()
        summary = run_experiment(exp, args.seeds, args.workflows, args.out, args.jobs)
        print(f"[{exp}] {len(summary)} runs in {time.time() - t0:.1f}s -> {args.out / exp}")
        if not args.no_plots:
            from .plots import plot_experiment
            plot_experiment(summary, args.out / exp)
        cols = ["total_cost_usd", "p95_latency_s", "workflow_deadline_miss_rate", "transfer_gb"]
        print(summary.groupby(["variant", "strategy"], sort=False)[cols].mean().round(3)
              .to_string(), "\n")


if __name__ == "__main__":
    main()
