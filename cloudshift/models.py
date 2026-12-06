"""Core data model: datasets, tasks and workflows."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class TaskType(str, Enum):
    RETRIEVAL = "retrieval"
    COMPUTE = "compute"
    INFERENCE = "inference"


class TaskState(str, Enum):
    PENDING = "pending"      # waiting for parents or data
    QUEUED = "queued"        # assigned to an environment, waiting for a worker
    RUNNING = "running"
    LOST = "lost"            # on an environment that failed; not yet detected
    COMPLETED = "completed"
    REJECTED = "rejected"    # no environment can ever satisfy its constraints


@dataclass
class Dataset:
    id: str
    size_gb: float
    replicas: set[str] = field(default_factory=set)
    restricted: bool = False         # must stay in trusted environments
    producer: str | None = None      # task id; None for workflow source data


@dataclass
class Task:
    id: str
    workflow_id: str
    type: TaskType
    work: float                      # work units (seconds on a speed-1.0 worker)
    inputs: list[str]
    output: str
    requires_gpu: bool = False
    restricted: bool = False
    parents: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    deadline: float = math.inf       # absolute sub-deadline derived from workflow deadline
    runtime_noise: float = 1.0       # actual/estimated processing ratio (fixed per task for fairness)

    # --- runtime state (reset by the simulator) ---
    state: TaskState = TaskState.PENDING
    env: str | None = None
    attempts: int = 0
    start_time: float | None = None
    finish_time: float | None = None
    run_duration: float = 0.0
    transfer_time: float = 0.0
    transfer_gb: float = 0.0
    transfer_cost: float = 0.0
    compute_cost: float = 0.0
    wasted_cost: float = 0.0
    reassignments: int = 0
    lineage_reruns: int = 0
    affected_by_failure: bool = False

    @property
    def pool(self) -> str:
        return "gpu" if self.requires_gpu else "cpu"


@dataclass
class Workflow:
    id: str
    shape: str
    arrival: float
    deadline: float
    task_ids: list[str]
    restricted: bool = False
    completion: float | None = None
    rejected: bool = False
