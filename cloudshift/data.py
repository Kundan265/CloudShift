"""Data Manager: replica locations, availability, and transfer planning (GFS-style locality)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import Profile
from .models import Dataset, Task


@dataclass
class TransferPlan:
    feasible: bool
    time_s: float = 0.0
    gb: float = 0.0
    cost: float = 0.0
    moves: list[tuple[str, str, float]] = field(default_factory=list)  # (dataset, src, gb)
    missing: list[str] = field(default_factory=list)                   # datasets with no live replica


class DataManager:
    def __init__(self, profile: Profile, datasets: dict[str, Dataset],
                 is_up: Callable[[str], bool], cache_inputs: bool = True):
        self.profile = profile
        self.datasets = datasets
        self.is_up = is_up
        self.cache_inputs = cache_inputs

    def live_replicas(self, ds_id: str) -> list[str]:
        return [e for e in self.datasets[ds_id].replicas if self.is_up(e)]

    def available(self, ds_id: str) -> bool:
        return bool(self.live_replicas(ds_id))

    def plan(self, task: Task, dst: str) -> TransferPlan:
        """Cheapest-then-fastest live source for each input not already at ``dst``.

        Inputs are fetched sequentially (no bandwidth sharing between concurrent transfers).
        """
        plan = TransferPlan(feasible=True)
        for ds_id in task.inputs:
            ds = self.datasets[ds_id]
            live = self.live_replicas(ds_id)
            if not live:
                plan.feasible = False
                plan.missing.append(ds_id)
                continue
            if dst in live:
                continue
            src = min(live, key=lambda s: (self.profile.transfer_cost(ds.size_gb, s, dst),
                                           self.profile.transfer_time(ds.size_gb, s, dst), s))
            plan.time_s += self.profile.transfer_time(ds.size_gb, src, dst)
            plan.cost += self.profile.transfer_cost(ds.size_gb, src, dst)
            plan.gb += ds.size_gb
            plan.moves.append((ds_id, src, ds.size_gb))
        return plan

    def commit(self, plan: TransferPlan, dst: str) -> None:
        if self.cache_inputs:
            for ds_id, _, _ in plan.moves:
                self.datasets[ds_id].replicas.add(dst)

    def store_output(self, task: Task, env: str) -> None:
        self.datasets[task.output].replicas.add(env)
