"""Environment, pool and network profiles (the Environment Manager's static view)."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).parent / "profiles" / "environments.json"


@dataclass(frozen=True)
class PoolSpec:
    workers: int
    speed: float          # work units processed per second per worker
    price_per_hour: float  # USD per worker-hour


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    trusted: bool                 # may hold / process restricted data
    egress_price_per_gb: float    # charged on data leaving this environment
    pools: dict[str, PoolSpec]


@dataclass(frozen=True)
class Link:
    bandwidth_gbps: float
    latency_s: float


@dataclass
class Profile:
    environments: dict[str, EnvironmentSpec]
    links: dict[tuple[str, str], Link] = field(default_factory=dict)

    @property
    def env_names(self) -> list[str]:
        return list(self.environments)

    def link(self, src: str, dst: str) -> Link:
        return self.links[(src, dst)]

    def transfer_time(self, size_gb: float, src: str, dst: str) -> float:
        if src == dst:
            return 0.0
        ln = self.link(src, dst)
        return ln.latency_s + size_gb / ln.bandwidth_gbps

    def transfer_cost(self, size_gb: float, src: str, dst: str) -> float:
        if src == dst:
            return 0.0
        return size_gb * self.environments[src].egress_price_per_gb


def _from_dict(raw: dict) -> Profile:
    envs = {}
    for name, e in raw["environments"].items():
        pools = {p: PoolSpec(**spec) for p, spec in e["pools"].items()}
        envs[name] = EnvironmentSpec(name, e["trusted"], e["egress_price_per_gb"], pools)
    links = {}
    for ln in raw["network"]["links"]:
        link = Link(ln["bandwidth_gbps"], ln["latency_s"])
        links[(ln["a"], ln["b"])] = link
        links[(ln["b"], ln["a"])] = link
    return Profile(envs, links)


def load_profile(path: str | Path = DEFAULT_PROFILE, overrides: dict | None = None) -> Profile:
    """Load a profile; ``overrides`` maps env -> {pool -> {field: value}} or env -> {field: value}.

    Example: {"gcp": {"cpu": {"price_per_hour": 0.06}}, "local": {"cpu": {"workers": 16}}}
    """
    raw = json.loads(Path(path).read_text())
    raw = copy.deepcopy(raw)
    for env, changes in (overrides or {}).items():
        e = raw["environments"][env]
        for key, val in changes.items():
            if key in e["pools"]:
                e["pools"][key].update(val)
            else:
                e[key] = val
    return _from_dict(raw)
