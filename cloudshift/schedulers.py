"""Scheduling Engine: three baselines and the CloudShift adaptive heuristic.

Every strategy receives only environments that are *eligible* for the task
(believed alive, has the required pool, and trusted if the task's data is restricted),
so all strategies obey the same data-placement and resource constraints.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .models import Task


@dataclass(frozen=True)
class Estimate:
    env: str
    queue_wait: float
    transfer_time: float
    processing_time: float
    finish_time: float      # absolute: now + queue + transfer + processing
    compute_cost: float
    transfer_cost: float
    transfer_gb: float

    @property
    def cost(self) -> float:
        return self.compute_cost + self.transfer_cost


class SchedulerContext(Protocol):
    now: float

    def estimate(self, task: Task, env: str) -> Estimate: ...
    def unit_price(self, env: str, pool: str) -> float: ...
    def failure_score(self, env: str) -> float: ...


class Scheduler:
    name = "base"

    def select(self, task: Task, eligible: list[str], ctx: SchedulerContext) -> str:
        raise NotImplementedError

    def reset(self) -> None:
        pass


class RoundRobin(Scheduler):
    name = "round_robin"

    def __init__(self):
        self.counter = 0

    def reset(self):
        self.counter = 0

    def select(self, task, eligible, ctx):
        env = eligible[self.counter % len(eligible)]
        self.counter += 1
        return env


class LowestCost(Scheduler):
    """Lowest configured unit price (USD / worker-hour) for the task's pool; ignores load and data."""
    name = "lowest_cost"

    def select(self, task, eligible, ctx):
        return min(eligible, key=lambda e: (ctx.unit_price(e, task.pool), e))


class LatencyAware(Scheduler):
    """Lowest estimated completion time (queue + transfer + processing); ignores cost."""
    name = "latency_aware"

    def select(self, task, eligible, ctx):
        return min((ctx.estimate(task, e) for e in eligible),
                   key=lambda est: (est.finish_time, est.cost, est.env)).env


class CloudShift(Scheduler):
    """Cheapest eligible environment expected to meet the task's deadline.

    * Estimated time  T = T_queue + T_transfer + T_processing
    * Estimated cost  C = C_compute + C_transfer
    * Deadline check uses a safety margin that grows with the environment's recent
      failure history (Dynamo-style: treat recently-flaky nodes as riskier).
    * If no environment is expected to meet the deadline, pick the one with the
      smallest expected lateness (lowest deadline-violation risk), breaking ties on cost.
    """
    name = "cloudshift"

    def __init__(self, safety_factor: float = 0.2, risk_penalty_s: float = 15.0):
        # Defaults chosen from the padding sweep (cloudshift/sensitivity.py): a larger
        # time-proportional margin cut misses; a large failure penalty raised cost and misses.
        self.safety_factor = safety_factor   # fraction of (finish - now) added as margin
        self.risk_penalty_s = risk_penalty_s  # seconds of margin per unit failure score

    def _padded_finish(self, est: Estimate, ctx) -> float:
        horizon = est.finish_time - ctx.now
        return (est.finish_time + self.safety_factor * horizon
                + self.risk_penalty_s * ctx.failure_score(est.env))

    def select(self, task, eligible, ctx):
        ests = [ctx.estimate(task, e) for e in eligible]
        on_time = [e for e in ests if self._padded_finish(e, ctx) <= task.deadline]
        if on_time:
            return min(on_time, key=lambda e: (e.cost, e.finish_time, e.env)).env
        return min(ests, key=lambda e: (self._padded_finish(e, ctx), e.cost, e.env)).env


STRATEGIES: dict[str, type[Scheduler]] = {
    s.name: s for s in (RoundRobin, LowestCost, LatencyAware, CloudShift)
}


def make_scheduler(name: str, **kwargs) -> Scheduler:
    return STRATEGIES[name](**kwargs)
