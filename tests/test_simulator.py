import math

import pytest

from cloudshift import (STRATEGIES, FailureConfig, Outage, WorkloadConfig, generate,
                        load_profile, make_scheduler, simulate)
from cloudshift.metrics import summarize, task_frame
from cloudshift.models import Dataset, Task, TaskState, TaskType, Workflow
from cloudshift.workload import Workload


@pytest.fixture(scope="module")
def profile():
    return load_profile()


@pytest.fixture(scope="module")
def workload():
    return generate(WorkloadConfig(n_workflows=60, seed=3))


# ---------------------------------------------------------------- workload
def test_workload_is_deterministic():
    a = generate(WorkloadConfig(n_workflows=30, seed=7))
    b = generate(WorkloadConfig(n_workflows=30, seed=7))
    assert [w.arrival for w in a.workflows] == [w.arrival for w in b.workflows]
    assert [t.work for t in a.tasks.values()] == [t.work for t in b.tasks.values()]


def test_bursty_mean_rate_close_to_target():
    wl = generate(WorkloadConfig(n_workflows=3000, arrival="bursty", rate=0.4, seed=1))
    rate = len(wl.workflows) / wl.workflows[-1].arrival
    assert rate == pytest.approx(0.4, rel=0.1)


def test_restricted_data_only_in_trusted_env(workload):
    for ds in workload.datasets.values():
        if ds.restricted and ds.producer is None:
            assert ds.replicas == {"local"}


def test_subdeadlines_increase_along_dag(workload):
    for t in workload.tasks.values():
        for p in t.parents:
            assert workload.tasks[p].deadline < t.deadline


# ---------------------------------------------------------------- execution
@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_all_tasks_complete_and_respect_dependencies(profile, workload, strategy):
    res = simulate(profile, workload, make_scheduler(strategy))
    tasks = res.workload.tasks
    assert all(t.state == TaskState.COMPLETED for t in tasks.values())
    for t in tasks.values():
        for p in t.parents:
            assert tasks[p].finish_time <= t.start_time + 1e-9


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_constraints_respected(profile, workload, strategy):
    res = simulate(profile, workload, make_scheduler(strategy))
    for t in res.workload.tasks.values():
        env = profile.environments[t.env]
        assert t.pool in env.pools
        if t.restricted:
            assert env.trusted


def test_original_workload_not_mutated(profile, workload):
    simulate(profile, workload, make_scheduler("cloudshift"))
    assert all(t.state == TaskState.PENDING for t in workload.tasks.values())


def test_simulation_is_deterministic(profile, workload):
    a = summarize(simulate(profile, workload, make_scheduler("cloudshift")))
    b = summarize(simulate(profile, workload, make_scheduler("cloudshift")))
    a.pop("sched_overhead_us"), b.pop("sched_overhead_us")
    assert a == pytest.approx(b, nan_ok=True)


def _single_task_workload(src_env: str, size_gb: float) -> Workload:
    ds = Dataset("d", size_gb, {src_env})
    out = Dataset("t.out", 0.01, set(), producer="t")
    t = Task("t", "w", TaskType.COMPUTE, work=10.0, inputs=["d"], output="t.out",
             deadline=math.inf)
    return Workload(WorkloadConfig(), [Workflow("w", "pipeline", 0.0, math.inf, ["t"])],
                    {"t": t}, {"d": ds, "t.out": out})


def test_cost_and_transfer_accounting(profile):
    wl = _single_task_workload("aws", 2.0)
    res = simulate(profile, wl, make_scheduler("lowest_cost"))  # runs on local
    t = res.workload.tasks["t"]
    assert t.env == "local"
    assert t.transfer_gb == pytest.approx(2.0)
    assert t.transfer_cost == pytest.approx(2.0 * 0.09)
    link = profile.link("aws", "local")
    expected = link.latency_s + 2.0 / link.bandwidth_gbps + 10.0 * t.runtime_noise
    assert t.finish_time == pytest.approx(expected)
    assert t.compute_cost == pytest.approx(expected * 0.04 / 3600)


def test_cloudshift_prefers_data_locality(profile):
    wl = _single_task_workload("gcp", 5.0)  # moving 5 GB out of GCP costs $0.60
    res = simulate(profile, wl, make_scheduler("cloudshift"))
    t = res.workload.tasks["t"]
    assert t.env == "gcp" and t.transfer_gb == 0


# ---------------------------------------------------------------- failures
@pytest.mark.parametrize("strategy", list(STRATEGIES))
@pytest.mark.parametrize("env", ["aws", "local"])
def test_recovery_after_outage(profile, workload, strategy, env):
    mid = workload.workflows[len(workload.workflows) // 2].arrival
    fc = FailureConfig([Outage(env, mid, 60)], detection_delay_s=5)
    res = simulate(profile, workload, make_scheduler(strategy), fc)
    s = summarize(res)
    assert all(t.state == TaskState.COMPLETED for t in res.workload.tasks.values())
    if s["tasks_affected_by_failure"]:
        assert s["recovery_success_rate"] == 1.0


def test_tasks_never_run_on_down_env(profile, workload):
    mid = workload.workflows[len(workload.workflows) // 2].arrival
    fc = FailureConfig([Outage("aws", mid, 100)], detection_delay_s=5)
    res = simulate(profile, workload, make_scheduler("latency_aware"), fc)
    for t in res.workload.tasks.values():
        if t.env == "aws":
            # a completed run on aws must have started after recovery or finished before failure
            assert t.finish_time <= mid or t.start_time >= mid + 100


def test_short_outage_shorter_than_detection(profile, workload):
    mid = workload.workflows[len(workload.workflows) // 2].arrival
    fc = FailureConfig([Outage("gcp", mid, 2)], detection_delay_s=10)
    res = simulate(profile, workload, make_scheduler("round_robin"), fc)
    assert all(t.state == TaskState.COMPLETED for t in res.workload.tasks.values())


def test_task_frame_columns(profile, workload):
    df = task_frame(simulate(profile, workload, make_scheduler("round_robin")))
    assert {"env", "transfer_gb", "compute_cost", "missed_deadline"} <= set(df.columns)


# ---------------------------------------------------------------- sensitivity sweep
def test_sensitivity_sweep_shapes():
    from cloudshift.sensitivity import RISK_PENALTIES, SAFETY_FACTORS, _run
    rows = _run("aws-outage", seed=0, n_workflows=20)
    assert len(rows) == 1 + len(SAFETY_FACTORS) * len(RISK_PENALTIES)
    assert sum(r["strategy"] == "latency_aware" for r in rows) == 1
    assert all(0 <= r["workflow_deadline_miss_rate"] <= 1 for r in rows)


def test_subdeadline_includes_transfer_allowance():
    wl = generate(WorkloadConfig(n_workflows=20, seed=5))
    c = wl.config
    for t in wl.tasks.values():
        if not t.parents:
            wf = next(w for w in wl.workflows if w.id == t.workflow_id)
            in_gb = sum(wl.datasets[d].size_gb for d in t.inputs)
            expected = wf.arrival + c.deadline_slack * (t.work + in_gb / c.ref_bandwidth_gbps)
            assert t.deadline == pytest.approx(expected)


def test_no_redundant_lineage_rerun_after_recovery(profile):
    # a -> b, both on AWS where the source data lives. AWS fails while b runs, so b is
    # reassigned and a's output is lost with AWS. a cannot re-run (its source is also on
    # AWS) and waits. When AWS recovers, a's original output is back, so a must NOT re-run.
    d = Dataset("d", 0.1, {"aws"})
    a_out = Dataset("a.out", 0.1, set(), producer="a")
    b_out = Dataset("b.out", 0.01, set(), producer="b")
    a = Task("a", "w", TaskType.COMPUTE, work=10.0, inputs=["d"], output="a.out",
             children=["b"])
    b = Task("b", "w", TaskType.COMPUTE, work=60.0, inputs=["a.out"], output="b.out",
             parents=["a"])
    wl = Workload(WorkloadConfig(), [Workflow("w", "pipeline", 0.0, math.inf, ["a", "b"])],
                  {"a": a, "b": b}, {"d": d, "a.out": a_out, "b.out": b_out})
    fc = FailureConfig([Outage("aws", 20.0, 30.0)], detection_delay_s=5)
    res = simulate(profile, wl, make_scheduler("cloudshift"), fc)
    a2, b2 = res.workload.tasks["a"], res.workload.tasks["b"]
    assert a2.state == b2.state == TaskState.COMPLETED
    assert a2.lineage_reruns == 0 and a2.finish_time < 20.0
    assert b2.reassignments == 1 and b2.start_time == pytest.approx(50.0)
