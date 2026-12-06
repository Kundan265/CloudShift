"""Failure Manager: deterministic outage schedules shared by every strategy."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Outage:
    env: str
    start: float
    duration: float


@dataclass
class FailureConfig:
    outages: list[Outage] = field(default_factory=list)
    detection_delay_s: float = 5.0   # heartbeat timeout before the scheduler notices
    score_half_life_s: float = 300.0  # decay of the per-environment failure score


def random_outages(envs: list[str], horizon_s: float, n: int, mean_duration_s: float,
                   seed: int = 0) -> list[Outage]:
    """Non-overlapping-per-environment random outages within [0.1, 0.8] * horizon."""
    rng = np.random.default_rng(seed + 10_007)
    out: list[Outage] = []
    for _ in range(n):
        env = str(rng.choice(envs))
        start = float(rng.uniform(0.1, 0.8) * horizon_s)
        dur = float(rng.exponential(mean_duration_s))
        if any(o.env == env and o.start < start + dur and start < o.start + o.duration
               for o in out):
            continue
        out.append(Outage(env, start, dur))
    return sorted(out, key=lambda o: o.start)
