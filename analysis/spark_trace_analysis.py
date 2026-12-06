"""Local-mode PySpark aggregation of simulator task traces.

    python analysis/spark_trace_analysis.py --results results

Reads results/<EXP>/tasks.csv.gz, writes:
  results/spark/traces_parquet/   (partitioned by experiment, strategy)
  results/spark/per_env.csv       (placement, cost and transfer per environment)
  results/spark/per_type.csv      (latency/deadline behaviour per task type)
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--partitions", type=int, default=8)
    args = ap.parse_args(argv)

    files = sorted(glob.glob(str(args.results / "E*" / "tasks.csv.gz")))
    if not files:
        raise SystemExit("no traces found; run `python -m cloudshift.experiments` first")

    spark = (SparkSession.builder.master("local[*]").appName("cloudshift-traces")
             .config("spark.driver.bindAddress", "127.0.0.1")  # local mode: loopback only
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.sql.shuffle.partitions", args.partitions)
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    df = (spark.read.option("header", True).option("inferSchema", True).csv(files)
          .withColumn("total_cost", F.col("compute_cost") + F.col("transfer_cost")
                      + F.col("wasted_cost"))
          .withColumn("service_time", F.col("finish") - F.col("start"))
          .repartition(args.partitions, "experiment", "strategy")
          .cache())
    print(f"loaded {df.count():,} task records from {len(files)} files, "
          f"{df.rdd.getNumPartitions()} partitions")

    out = args.results / "spark"
    (df.write.mode("overwrite").partitionBy("experiment", "strategy")
       .parquet(str(out / "traces_parquet")))

    seeds = df.select("experiment", "variant", "seed").distinct() \
        .groupBy("experiment", "variant").agg(F.count("*").alias("n_seeds"))

    per_env = (df.groupBy("experiment", "variant", "strategy", "env")
               .agg(F.count("*").alias("tasks"),
                    F.sum("transfer_gb").alias("transfer_gb"),
                    F.sum("total_cost").alias("cost_usd"),
                    F.avg("run_duration").alias("avg_run_s"),
                    F.avg(F.col("missed_deadline").cast("double")).alias("deadline_miss_rate"))
               .join(seeds, ["experiment", "variant"])
               .withColumn("tasks_per_seed", F.col("tasks") / F.col("n_seeds"))
               .withColumn("cost_per_seed", F.col("cost_usd") / F.col("n_seeds"))
               .orderBy("experiment", "variant", "strategy", "env"))

    per_type = (df.groupBy("experiment", "strategy", "type")
                .agg(F.count("*").alias("tasks"),
                     F.expr("percentile_approx(service_time, 0.95)").alias("p95_service_time_s"),
                     F.avg(F.col("missed_deadline").cast("double")).alias("deadline_miss_rate"),
                     F.avg("transfer_gb").alias("avg_transfer_gb"))
                .orderBy("experiment", "strategy", "type"))

    for name, frame in (("per_env", per_env), ("per_type", per_type)):
        pdf = frame.toPandas()
        pdf.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name} ==\n{pdf.head(24).round(3).to_string(index=False)}")
    spark.stop()


if __name__ == "__main__":
    main()
