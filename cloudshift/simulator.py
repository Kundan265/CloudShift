"""Execution Simulator: discrete-event engine with queues, DAG dependencies, data
transfers, failures (with heartbeat detection delay) and lineage re-execution.

Modelling assumptions (stated so results are interpretable):
* Push scheduling: a task is assigned to one environment when it becomes ready and
  waits in that environment's FIFO pool queue.
* A worker slot is held (and billed per second) for input transfer + processing.
* Transfers between environments don't contend for bandwidth.
* Outages are temporary: data stored in a failed environment is unavailable until it
  recovers. The data layer sees failures immediately; the scheduler only learns after
  ``detection_delay_s`` (tasks sent there meanwhile are lost and later reassigned).
* If a task needs an intermediate output whose replicas are all unavailable, its
  producer is re-executed (MapReduce-style lineage recovery). Missing source data
  can only wait for recovery.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time as _time
from collections import deque
from dataclasses import dataclass, field

from .config import EnvironmentSpec, PoolSpec, Profile
from .data import DataManager, TransferPlan
from .failures import FailureConfig
from .models import Task, TaskState
from .schedulers import Estimate, Scheduler
from .workload import Workload

ARRIVE, FINISH, FAIL, DETECT, RECOVER = "arrive", "finish", "fail", "detect", "recover"
_PRIORITY = {FAIL: 0, RECOVER: 1, DETECT: 2, FINISH: 3, ARRIVE: 4}


@dataclass
class PoolState:
    spec: PoolSpec
    free: int
    queue: deque = field(default_factory=deque)
    queued_est: float = 0.0
    running: dict[str, tuple[float, float]] = field(default_factory=dict)  # tid -> (start, est_end)
    busy_time: float = 0.0


@dataclass
class EnvState:
    spec: EnvironmentSpec
    pools: dict[str, PoolState]
    up: bool = True
    believed_up: bool = True
    lost: list[str] = field(default_factory=list)
    detected_failures: list[float] = field(default_factory=list)


@dataclass
class SimulationResult:
    strategy: str
    workload: Workload
    profile: Profile
    envs: dict[str, EnvState]
    makespan: float
    decisions: list[dict]
    env_events: list[dict]
    scheduling_calls: int
    scheduling_time_s: float


class Simulator:
    def __init__(self, profile: Profile, workload: Workload, scheduler: Scheduler,
                 failures: FailureConfig | None = None, cache_inputs: bool = True,
                 max_time: float = math.inf):
        self.profile = profile
        self.wl = workload.fresh_copy()
        self.tasks = self.wl.tasks
        self.workflows = {w.id: w for w in self.wl.workflows}
        self.scheduler = scheduler
        self.scheduler.reset()
        self.failures = failures or FailureConfig()
        self.max_time = max_time
        self.now = 0.0
        self.envs = {
            n: EnvState(spec, {p: PoolState(ps, ps.workers) for p, ps in spec.pools.items()})
            for n, spec in profile.environments.items()
        }
        self.data = DataManager(profile, self.wl.datasets, lambda e: self.envs[e].up, cache_inputs)
        self._events: list = []
        self._seq = itertools.count()
        self._queued_est: dict[str, float] = {}
        self._plans: dict[str, TransferPlan] = {}
        self._proc_est: dict[str, float] = {}
        self._blocked: set[str] = set()
        self._wf_done: dict[str, int] = {w: 0 for w in self.workflows}
        self.decisions: list[dict] = []
        self.env_events: list[dict] = []
        self.sched_calls = 0
        self.sched_time = 0.0

    # ================================================================ context API
    def unit_price(self, env: str, pool: str) -> float:
        return self.profile.environments[env].pools[pool].price_per_hour

    def failure_score(self, env: str) -> float:
        hl = self.failures.score_half_life_s
        return sum(0.5 ** ((self.now - t) / hl) for t in self.envs[env].detected_failures)

    def _queue_wait(self, ps: PoolState) -> float:
        if ps.free > len(ps.queue):
            return 0.0
        remaining = sum(max(0.0, end - self.now) for _, end in ps.running.values())
        return (remaining + ps.queued_est) / ps.spec.workers

    def estimate(self, task: Task, env: str) -> Estimate:
        ps = self.envs[env].pools[task.pool]
        plan = self.data.plan(task, env)
        proc = task.work / ps.spec.speed
        wait = self._queue_wait(ps)
        busy = plan.time_s + proc
        return Estimate(env, wait, plan.time_s, proc, self.now + wait + busy,
                        busy * ps.spec.price_per_hour / 3600.0, plan.cost, plan.gb)

    # ================================================================ helpers
    def _push(self, t: float, kind: str, payload) -> None:
        heapq.heappush(self._events, (t, _PRIORITY[kind], next(self._seq), kind, payload))

    def _statically_feasible(self, task: Task) -> bool:
        return any(task.pool in e.pools and (e.trusted or not task.restricted)
                   for e in self.profile.environments.values())

    def _eligible(self, task: Task) -> list[str]:
        return [n for n, e in self.envs.items()
                if e.believed_up and task.pool in e.pools
                and (e.spec.trusted or not task.restricted)]

    # ================================================================ scheduling
    def _try_schedule(self, task: Task) -> None:
        if task.state != TaskState.PENDING:
            return
        if any(self.tasks[p].state != TaskState.COMPLETED for p in task.parents):
            return
        if task.finish_time is not None and self.data.available(task.output):
            # A lineage re-run that is no longer needed: the lost output became reachable
            # again (its environment recovered) before the re-run was dispatched.
            task.state = TaskState.COMPLETED
            task.lineage_reruns -= 1
            self._wf_done[task.workflow_id] += 1
            for c in task.children:
                self._try_schedule(self.tasks[c])
            return
        waiting = False
        for ds_id in task.inputs:
            if self.data.available(ds_id):
                continue
            waiting = True
            producer = self.wl.datasets[ds_id].producer
            if producer is not None:
                self._rerun_lineage(self.tasks[producer])
            else:
                self._blocked.add(task.id)
        if waiting:
            return
        eligible = self._eligible(task)
        if not eligible:
            self._blocked.add(task.id)
            return
        t0 = _time.perf_counter()
        env = self.scheduler.select(task, eligible, self)
        self.sched_time += _time.perf_counter() - t0
        self.sched_calls += 1
        self._dispatch(task, env)

    def _rerun_lineage(self, producer: Task) -> None:
        if producer.state != TaskState.COMPLETED:
            return  # already being (re)produced
        producer.state = TaskState.PENDING
        producer.lineage_reruns += 1
        producer.affected_by_failure = True
        self._wf_done[producer.workflow_id] -= 1
        self._try_schedule(producer)

    def _dispatch(self, task: Task, env: str) -> None:
        est = self.estimate(task, env)
        self.decisions.append({"time": self.now, "task": task.id, "workflow": task.workflow_id,
                               "type": task.type.value, "env": env,
                               "est_finish": est.finish_time, "est_cost": est.cost,
                               "deadline": task.deadline, "attempt": task.attempts})
        task.env = env
        es = self.envs[env]
        if not es.up:  # scheduler doesn't know yet
            task.state = TaskState.LOST
            task.affected_by_failure = True
            es.lost.append(task.id)
            return
        task.state = TaskState.QUEUED
        ps = es.pools[task.pool]
        dur = est.transfer_time + est.processing_time
        self._queued_est[task.id] = dur
        ps.queue.append(task.id)
        ps.queued_est += dur
        self._try_start(env, task.pool)

    def _try_start(self, env: str, pool: str) -> None:
        es = self.envs[env]
        if not es.up:
            return
        ps = es.pools[pool]
        while ps.free > 0 and ps.queue:
            tid = ps.queue.popleft()
            ps.queued_est -= self._queued_est.pop(tid, 0.0)
            task = self.tasks[tid]
            plan = self.data.plan(task, env)
            if not plan.feasible:  # an input vanished while queued
                task.state, task.env = TaskState.PENDING, None
                self._try_schedule(task)
                continue
            proc_est = task.work / ps.spec.speed
            duration = plan.time_s + proc_est * task.runtime_noise
            task.state = TaskState.RUNNING
            task.start_time = self.now
            task.transfer_time += plan.time_s
            task.transfer_gb += plan.gb
            task.transfer_cost += plan.cost
            self._plans[tid] = plan
            ps.free -= 1
            ps.running[tid] = (self.now, self.now + plan.time_s + proc_est)
            self._push(self.now + duration, FINISH, (tid, task.attempts))

    # ================================================================ events
    def _on_arrive(self, wf_id: str) -> None:
        wf = self.workflows[wf_id]
        if not all(self._statically_feasible(self.tasks[t]) for t in wf.task_ids):
            wf.rejected = True
            for t in wf.task_ids:
                self.tasks[t].state = TaskState.REJECTED
            return
        for t in wf.task_ids:
            self._try_schedule(self.tasks[t])

    def _on_finish(self, tid: str, attempt: int) -> None:
        task = self.tasks[tid]
        if task.attempts != attempt or task.state != TaskState.RUNNING:
            return  # stale event from a lost attempt
        es = self.envs[task.env]
        ps = es.pools[task.pool]
        start, _ = ps.running.pop(tid)
        ps.free += 1
        dur = self.now - start
        ps.busy_time += dur
        task.run_duration += dur
        task.compute_cost += dur * ps.spec.price_per_hour / 3600.0
        task.state = TaskState.COMPLETED
        task.finish_time = self.now
        self.data.commit(self._plans.pop(tid), task.env)
        self.data.store_output(task, task.env)
        wf = self.workflows[task.workflow_id]
        self._wf_done[wf.id] += 1
        if self._wf_done[wf.id] == len(wf.task_ids) and wf.completion is None:
            wf.completion = self.now
        for c in task.children:
            self._try_schedule(self.tasks[c])
        self._try_start(task.env, task.pool)

    def _on_fail(self, env: str) -> None:
        es = self.envs[env]
        if not es.up:
            return
        es.up = False
        self.env_events.append({"time": self.now, "env": env, "event": "fail"})
        for ps in es.pools.values():
            for tid, (start, _) in ps.running.items():
                t = self.tasks[tid]
                elapsed = self.now - start
                ps.busy_time += elapsed
                t.wasted_cost += elapsed * ps.spec.price_per_hour / 3600.0
                t.attempts += 1  # invalidates the pending FINISH event
                t.state, t.affected_by_failure = TaskState.LOST, True
                self._plans.pop(tid, None)
                es.lost.append(tid)
            for tid in ps.queue:
                t = self.tasks[tid]
                self._queued_est.pop(tid, None)
                t.state, t.affected_by_failure = TaskState.LOST, True
                es.lost.append(tid)
            ps.running.clear()
            ps.queue.clear()
            ps.queued_est = 0.0
            ps.free = ps.spec.workers

    def _reclaim_lost(self, env: str) -> None:
        es = self.envs[env]
        lost, es.lost = es.lost, []
        for tid in lost:
            t = self.tasks[tid]
            if t.state == TaskState.LOST:
                t.state, t.env = TaskState.PENDING, None
                t.reassignments += 1
        for tid in lost:
            self._try_schedule(self.tasks[tid])

    def _on_detect(self, env: str) -> None:
        es = self.envs[env]
        if es.up:
            return  # recovered before the heartbeat timeout; RECOVER already reclaimed
        es.believed_up = False
        es.detected_failures.append(self.now)
        self.env_events.append({"time": self.now, "env": env, "event": "detected"})
        self._reclaim_lost(env)

    def _on_recover(self, env: str) -> None:
        es = self.envs[env]
        es.up, es.believed_up = True, True
        self.env_events.append({"time": self.now, "env": env, "event": "recover"})
        self._reclaim_lost(env)
        blocked, self._blocked = self._blocked, set()
        # Lineage re-runs still waiting to be dispatched: their original output may be
        # reachable again now, which makes the re-run unnecessary (see _try_schedule).
        blocked |= {tid for tid, t in self.tasks.items()
                    if t.state == TaskState.PENDING and t.finish_time is not None}
        for tid in sorted(blocked):
            self._try_schedule(self.tasks[tid])

    # ================================================================ main loop
    def run(self) -> SimulationResult:
        for wf in self.wl.workflows:
            self._push(wf.arrival, ARRIVE, wf.id)
        for o in self.failures.outages:
            if o.env not in self.envs:
                raise ValueError(f"outage for unknown environment {o.env!r}")
            self._push(o.start, FAIL, o.env)
            self._push(o.start + self.failures.detection_delay_s, DETECT, o.env)
            self._push(o.start + o.duration, RECOVER, o.env)
        handlers = {ARRIVE: self._on_arrive, FINISH: lambda p: self._on_finish(*p),
                    FAIL: self._on_fail, DETECT: self._on_detect, RECOVER: self._on_recover}
        makespan = 0.0
        while self._events:
            t, _, _, kind, payload = heapq.heappop(self._events)
            if t > self.max_time:
                break
            self.now = t
            handlers[kind](payload)
            if kind == FINISH:
                makespan = t
        return SimulationResult(self.scheduler.name, self.wl, self.profile, self.envs,
                                makespan, self.decisions, self.env_events,
                                self.sched_calls, self.sched_time)


def simulate(profile: Profile, workload: Workload, scheduler: Scheduler,
             failures: FailureConfig | None = None, **kwargs) -> SimulationResult:
    return Simulator(profile, workload, scheduler, failures, **kwargs).run()
