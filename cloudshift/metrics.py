"""Cost and Metrics Engine. All numbers are *modelled* (simulated), not measured."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import TaskState
from .simulator import SimulationResult


def task_frame(res: SimulationResult) -> pd.DataFrame:
    rows = []
    for t in res.workload.tasks.values():
        rows.append({
            "strategy": res.strategy, "task": t.id, "workflow": t.workflow_id,
            "type": t.type.value, "pool": t.pool, "restricted": t.restricted,
            "state": t.state.value, "env": t.env, "start": t.start_time,
            "finish": t.finish_time, "deadline": t.deadline,
            "missed_deadline": (t.finish_time is None) or (t.finish_time > t.deadline),
            "run_duration": t.run_duration, "transfer_time": t.transfer_time,
            "transfer_gb": t.transfer_gb, "transfer_cost": t.transfer_cost,
            "compute_cost": t.compute_cost, "wasted_cost": t.wasted_cost,
            "attempts": t.attempts, "reassignments": t.reassignments,
            "lineage_reruns": t.lineage_reruns, "affected_by_failure": t.affected_by_failure,
        })
    return pd.DataFrame(rows)


def workflow_frame(res: SimulationResult) -> pd.DataFrame:
    rows = []
    for w in res.workload.workflows:
        done = w.completion is not None
        rows.append({
            "strategy": res.strategy, "workflow": w.id, "shape": w.shape,
            "restricted": w.restricted, "arrival": w.arrival, "deadline": w.deadline,
            "completion": w.completion, "rejected": w.rejected,
            "latency": (w.completion - w.arrival) if done else np.nan,
            "missed_deadline": (not done) or (w.completion > w.deadline),
        })
    return pd.DataFrame(rows)


def utilization_frame(res: SimulationResult) -> pd.DataFrame:
    rows = []
    span = max(res.makespan, 1e-9)
    for name, es in res.envs.items():
        for pool, ps in es.pools.items():
            rows.append({"strategy": res.strategy, "env": name, "pool": pool,
                         "busy_s": ps.busy_time,
                         "utilization": ps.busy_time / (ps.spec.workers * span)})
    return pd.DataFrame(rows)


def summarize(res: SimulationResult) -> dict:
    tf, wf, uf = task_frame(res), workflow_frame(res), utilization_frame(res)
    done = tf[tf.state == TaskState.COMPLETED.value]
    affected = tf[tf.affected_by_failure]
    lat = wf.latency.dropna()
    compute = tf.compute_cost.sum() + tf.wasted_cost.sum()
    transfer = tf.transfer_cost.sum()
    span = max(res.makespan, 1e-9)
    total_workers = sum(ps.spec.workers for es in res.envs.values() for ps in es.pools.values())
    out = {
        "strategy": res.strategy,
        "total_cost_usd": compute + transfer,
        "compute_cost_usd": compute,
        "transfer_cost_usd": transfer,
        "wasted_cost_usd": tf.wasted_cost.sum(),
        "avg_latency_s": lat.mean() if len(lat) else np.nan,
        "p95_latency_s": lat.quantile(0.95) if len(lat) else np.nan,
        "makespan_s": res.makespan,
        "throughput_tasks_per_s": len(done) / span,
        "transfer_gb": tf.transfer_gb.sum(),
        "utilization": uf.busy_s.sum() / (total_workers * span),
        "workflow_deadline_miss_rate": wf.missed_deadline.mean(),
        "task_deadline_miss_rate": tf.missed_deadline.mean(),
        "rejection_rate": (wf.rejected | wf.completion.isna()).mean(),
        "tasks_affected_by_failure": int(len(affected)),
        "recovery_success_rate": (
            (affected.state == TaskState.COMPLETED.value).mean() if len(affected) else np.nan),
        "reassignments": int(tf.reassignments.sum()),
        "lineage_reruns": int(tf.lineage_reruns.sum()),
        "sched_overhead_us": 1e6 * res.scheduling_time_s / max(res.scheduling_calls, 1),
    }
    for name in res.envs:
        out[f"share_{name}"] = (done.env == name).mean() if len(done) else 0.0
    return out
