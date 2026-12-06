"""Synthetic workflow generator (DAGs of retrieval / compute / inference tasks)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .models import Dataset, Task, TaskType, Workflow


@dataclass
class WorkloadConfig:
    n_workflows: int = 200
    arrival: str = "steady"          # "steady" (Poisson) | "bursty" (on/off modulated Poisson)
    rate: float = 0.4                # mean workflow arrivals per second
    burst_multiplier: float = 3.0    # rate multiplier while in a burst
    burst_on_s: float = 30.0
    burst_off_s: float = 90.0
    locality: str = "high"           # "high": a workflow's sources co-located; "low": scattered
    data_scale: float = 1.0          # multiplies all dataset sizes
    replication: int = 1             # replicas per (non-restricted) source dataset
    restricted_fraction: float = 0.15
    inference_fraction: float = 0.5  # workflows ending in a GPU inference step
    mapreduce_fraction: float = 0.5
    deadline_slack: float = 3.0      # deadline = arrival + slack * critical-path time @ speed 1
    ref_bandwidth_gbps: float = 0.1  # slowest inter-environment link; sets the per-task
                                     # transfer allowance (input GB / bandwidth) in deadlines
    runtime_cv: float = 0.2          # spread of actual vs. estimated processing time
    placement_weights: dict[str, float] = field(
        default_factory=lambda: {"local": 0.5, "aws": 0.25, "gcp": 0.25})
    seed: int = 0


@dataclass
class Workload:
    config: WorkloadConfig
    workflows: list[Workflow]
    tasks: dict[str, Task]
    datasets: dict[str, Dataset]

    def fresh_copy(self) -> "Workload":
        """Independent copy so every strategy sees an identical, untouched trace."""
        return copy.deepcopy(self)


class WorkloadGenerator:
    def __init__(self, config: WorkloadConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.tasks: dict[str, Task] = {}
        self.datasets: dict[str, Dataset] = {}

    # ------------------------------------------------------------------ arrivals
    def _arrival_times(self) -> list[float]:
        c, rng = self.cfg, self.rng
        times, t = [], 0.0
        if c.arrival == "steady":
            for _ in range(c.n_workflows):
                t += rng.exponential(1.0 / c.rate)
                times.append(t)
            return times
        if c.arrival != "bursty":
            raise ValueError(f"unknown arrival pattern {c.arrival!r}")
        # Choose the off-rate so the long-run mean rate equals c.rate.
        period = c.burst_on_s + c.burst_off_s
        on_rate = c.rate * c.burst_multiplier
        off_rate = max((c.rate * period - on_rate * c.burst_on_s) / c.burst_off_s, 1e-6)
        while len(times) < c.n_workflows:
            phase = t % period
            in_burst = phase < c.burst_on_s
            rate = on_rate if in_burst else off_rate
            boundary = (t - phase) + (c.burst_on_s if in_burst else period)
            dt = rng.exponential(1.0 / rate)
            if t + dt < boundary:
                t += dt
                times.append(t)
            else:
                t = boundary  # memoryless: restart draw in the next phase
        return times

    # ------------------------------------------------------------------ data
    def _place(self, restricted: bool, anchor: str | None) -> set[str]:
        if restricted:
            return {"local"}
        names = list(self.cfg.placement_weights)
        w = np.array([self.cfg.placement_weights[n] for n in names], dtype=float)
        w /= w.sum()
        primary = anchor or str(self.rng.choice(names, p=w))
        replicas = {primary}
        others = [n for n in names if n != primary]
        extra = min(self.cfg.replication - 1, len(others))
        if extra > 0:
            replicas |= set(self.rng.choice(others, size=extra, replace=False).tolist())
        return replicas

    def _dataset(self, ds_id: str, size_gb: float, restricted: bool,
                 replicas: set[str] | None = None, producer: str | None = None) -> str:
        self.datasets[ds_id] = Dataset(ds_id, size_gb * self.cfg.data_scale,
                                       set(replicas or ()), restricted, producer)
        return ds_id

    def _noise(self) -> float:
        cv = self.cfg.runtime_cv
        if cv <= 0:
            return 1.0
        sigma = np.sqrt(np.log(1 + cv ** 2))
        return float(self.rng.lognormal(-sigma ** 2 / 2, sigma))  # mean 1.0

    def _task(self, wf_id: str, name: str, ttype: TaskType, work: float,
              inputs: list[str], out_gb: float, restricted: bool, parents: list[str]) -> Task:
        tid = f"{wf_id}.{name}"
        out = self._dataset(f"{tid}.out", out_gb, restricted, producer=tid)
        task = Task(tid, wf_id, ttype, work, inputs, out,
                    requires_gpu=(ttype == TaskType.INFERENCE), restricted=restricted,
                    parents=list(parents), runtime_noise=self._noise())
        self.tasks[tid] = task
        for p in parents:
            self.tasks[p].children.append(tid)
        return task

    # ------------------------------------------------------------------ shapes
    def _pipeline(self, wf_id: str, restricted: bool, anchor: str | None) -> list[Task]:
        rng = self.rng
        src = self._dataset(f"{wf_id}.src0", rng.lognormal(np.log(0.5), 0.6), restricted,
                            self._place(restricted, anchor))
        ret = self._task(wf_id, "retrieve", TaskType.RETRIEVAL, rng.uniform(2, 6), [src],
                         self.datasets[src].size_gb / self.cfg.data_scale * 0.5, restricted, [])
        comp = self._task(wf_id, "compute", TaskType.COMPUTE, rng.uniform(15, 40), [ret.output],
                          rng.uniform(0.02, 0.1), restricted, [ret.id])
        return [ret, comp]

    def _mapreduce(self, wf_id: str, restricted: bool, anchor: str | None) -> list[Task]:
        rng = self.rng
        k = int(rng.integers(3, 7))
        maps = []
        for i in range(k):
            src = self._dataset(f"{wf_id}.src{i}", rng.lognormal(np.log(0.3), 0.6), restricted,
                                self._place(restricted, anchor))
            m = self._task(wf_id, f"map{i}", TaskType.COMPUTE, rng.uniform(8, 20), [src],
                           self.datasets[src].size_gb / self.cfg.data_scale * 0.2, restricted, [])
            maps.append(m)
        red = self._task(wf_id, "reduce", TaskType.COMPUTE, rng.uniform(10, 25),
                         [m.output for m in maps], rng.uniform(0.02, 0.1), restricted,
                         [m.id for m in maps])
        return maps + [red]

    # ------------------------------------------------------------------ main
    def generate(self) -> Workload:
        c, rng = self.cfg, self.rng
        workflows = []
        for i, arrival in enumerate(self._arrival_times()):
            wf_id = f"wf{i:04d}"
            restricted = bool(rng.random() < c.restricted_fraction)
            shape = "mapreduce" if rng.random() < c.mapreduce_fraction else "pipeline"
            anchor = None
            if c.locality == "high" and not restricted:
                names = list(c.placement_weights)
                w = np.array([c.placement_weights[n] for n in names], float)
                anchor = str(rng.choice(names, p=w / w.sum()))
            elif c.locality not in ("high", "low"):
                raise ValueError(f"unknown locality {c.locality!r}")
            tasks = (self._mapreduce if shape == "mapreduce" else self._pipeline)(
                wf_id, restricted, anchor)
            if rng.random() < c.inference_fraction:
                last = tasks[-1]
                tasks.append(self._task(wf_id, "infer", TaskType.INFERENCE, rng.uniform(5, 20),
                                        [last.output], 0.01, restricted, [last.id]))
            # Sub-deadlines from the critical path at reference speed 1.0 (topological order).
            # Each task's step = processing work + time to move its inputs over the slowest
            # link (HEFT-style communication cost), so data-heavy tasks get matching slack.
            eft: dict[str, float] = {}
            for t in tasks:
                in_gb = sum(self.datasets[d].size_gb for d in t.inputs)
                step = t.work + in_gb / c.ref_bandwidth_gbps
                eft[t.id] = max((eft[p] for p in t.parents), default=0.0) + step
            for t in tasks:
                t.deadline = arrival + c.deadline_slack * eft[t.id]
            wf_deadline = arrival + c.deadline_slack * max(eft.values())
            workflows.append(Workflow(wf_id, shape, arrival, wf_deadline,
                                      [t.id for t in tasks], restricted))
        return Workload(c, workflows, self.tasks, self.datasets)


def generate(config: WorkloadConfig) -> Workload:
    return WorkloadGenerator(config).generate()
