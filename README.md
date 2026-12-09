# CloudShift

A discrete-event simulator for scheduling that weighs cost, data locality and faults across three simulated environments (local, AWS, GCP).
See [docs/proposal](docs/proposal) and [docs/implementation](docs/implementation).

> All costs and timings are **modelled** from the assumptions in
> [cloudshift/profiles/environments.json](cloudshift/profiles/environments.json).
> They aren't measurements of real cloud services.

## Quick start

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate

pytest -q                                              # 30 tests
python -m cloudshift.experiments --exp all --seeds 5   # E1–E6 -> results/<EXP>/
python -m cloudshift.sensitivity --seeds 5             # padding sweep -> results/sensitivity/
python analysis/spark_trace_analysis.py                # PySpark (local mode, needs Java 17+)
streamlit run dashboard/app.py                         # dashboard (see below)
```

## Dashboard

* **Interactive simulation** tab: all four strategies on one scenario set by the sidebar (workload, resources, failure injection).
* **Experiment results** tab: either the saved full runs from `results/` (fixed; the sidebar does not change them) or **"Re-run with the sidebar settings"**, which re-runs the chosen experiment with the sidebar's workload and resources as the reference scenario. Each variant then applies its own change on top. E4 uses its own outages, and saved files are not modified.

## Layout (maps to the implementation plan, §1)

| Plan component | Module |
|---|---|
| Workload Generator | [cloudshift/workload.py](cloudshift/workload.py): pipeline and MapReduce-style DAGs, steady/bursty arrivals |
| Environment Manager | [cloudshift/config.py](cloudshift/config.py) + `profiles/environments.json` |
| Data Manager | [cloudshift/data.py](cloudshift/data.py): replicas, availability, transfer planning, input caching |
| Scheduling Engine | [cloudshift/schedulers.py](cloudshift/schedulers.py): `round_robin`, `lowest_cost`, `latency_aware`, `cloudshift` |
| Execution Simulator | [cloudshift/simulator.py](cloudshift/simulator.py): event queue, FIFO pools, DAG dependencies |
| Failure Manager | [cloudshift/failures.py](cloudshift/failures.py) + simulator fail/detect/recover handling |
| Cost & Metrics Engine | [cloudshift/metrics.py](cloudshift/metrics.py) |
| Experiments E1–E5 | [cloudshift/experiments.py](cloudshift/experiments.py), [cloudshift/plots.py](cloudshift/plots.py) |
| Trace analysis | [analysis/spark_trace_analysis.py](analysis/spark_trace_analysis.py) |
| Dashboard | [dashboard/app.py](dashboard/app.py) |
| Slide charts | [analysis/slide_charts.py](analysis/slide_charts.py) draws the figures in `docs/CloudShift_Revised.pptx` from `results/` |

## CloudShift heuristic

For each eligible environment *e* (alive as far as the scheduler knows, has the required CPU/GPU pool, and is trusted if the data is restricted):

* `T_est = T_queue + T_transfer + T_processing`
* `C_est = C_compute + C_transfer` (compute is billed per worker-second for the transfer and the processing; transfer pays the source's egress price)
* A placement is *on time* if `T_est + 0.2·(T_est − now) + 15 s · failure_score(e) ≤ task deadline`. The failure score is an exponentially decayed count of detected failures (half-life 300 s).
* The heuristic picks the cheapest on-time environment. If none is on time, it picks the one with the smallest padded finish time.

Task sub-deadlines are `arrival + slack × (earliest finish time on the critical path at speed 1.0)`, where each step on the path counts the task's processing work plus the time to move its inputs over the slowest link (0.1 GB/s). The padding defaults (0.2, 15 s) come from the sensitivity sweep.

## Modelling assumptions

* **Push scheduling:** a task is placed when it becomes ready and waits in that environment's FIFO pool queue.
* **Data transfers:** sequential per task, with no bandwidth contention. Fetched inputs are cached at the destination (GFS-style replica creation).
* **Outages are temporary.** Data in a failed environment is unavailable until it recovers.
* **Delayed detection:** the scheduler learns of a failure only after the heartbeat delay. Tasks sent to the failed environment before then are lost and get reassigned once the failure is detected.
* **Lost intermediate outputs** trigger re-execution of the task that produced them (MapReduce lineage). Source data can only wait for recovery.
* **Fair comparison:** every strategy gets the same workload trace, the same per-task runtime noise and the same outage schedule for each (variant, seed).

## Experiments

| ID | Variants |
|---|---|
| E1 | arrival rate 0.2 / 0.4 / 0.6 workflows/s (load sweep) |
| E2 | steady vs. bursty arrivals |
| E3 | high/low locality × data size ×1/×5 |
| E4 | no failure, AWS outage, local outage, slow detection (30 s), random outages |
| E5 | baseline, GCP spot-like prices, small/large local cluster, cheap egress |
| E6 | deadline slack 1.5 / 2 / 3 / 4 / 6 (only CloudShift ranks sites by deadline, so only its cost should move) |

**Sensitivity sweep** ([cloudshift/sensitivity.py](cloudshift/sensitivity.py)): CloudShift with safety factor ∈ {0, 0.05, 0.1, 0.2, 0.4} × risk penalty ∈ {0, 15, 30, 60, 120} s on the reference workload and the E4 outage scenarios, with latency-aware as the reference.

Outputs per experiment: `summary.csv` (one row per variant×seed×strategy), `tasks.csv.gz` and `workflows.csv.gz` traces, and comparison PNGs.
