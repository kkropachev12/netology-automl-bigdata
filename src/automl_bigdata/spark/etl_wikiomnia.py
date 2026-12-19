"""Convert WikiOmnia JSONL into partitioned Parquet, splits and benchmarks."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

if __package__:
    from . import etl_transforms as transforms
    from .etl_charts import generate_all_charts
else:
    import etl_transforms as transforms
    from etl_charts import generate_all_charts

RAW_FILENAME_GLOB = "wikiomnia_ruT5_raw_train_batch*.json"
CLEAN_NAME = "wikiomnia_clean.parquet"


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default="artifacts/spark_etl")
    parser.add_argument("--master", default="local[*]")
    parser.add_argument("--driver-memory", default="6g")
    parser.add_argument("--shuffle-partitions", type=_positive_int, default=64)
    parser.add_argument("--spark-local-dir", type=Path)
    parser.add_argument("--sample-limit", type=_positive_int)
    parser.add_argument("--benchmark-fraction", type=float, default=0.15)
    parser.add_argument("--final-codec", default="snappy", choices=transforms.CODECS)
    parser.add_argument(
        "--sft-train-size", type=_positive_int, default=transforms.SFT_TRAIN_SIZE,
    )
    parser.add_argument(
        "--eval-test-size", type=_positive_int, default=transforms.EVAL_TEST_SIZE,
    )
    parser.add_argument(
        "--rag-corpus-max-size", type=_positive_int, default=transforms.RAG_CORPUS_MAX_SIZE,
    )
    parser.add_argument("--seed", type=int, default=transforms.SEED)
    args = parser.parse_args(argv)
    if not 0 < args.benchmark_fraction <= 1:
        parser.error("--benchmark-fraction must be in (0, 1]")
    if args.rag_corpus_max_size < args.eval_test_size:
        parser.error("RAG capacity must be at least the eval size")
    return args


def create_spark(args):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName("WikiOmnia ETL").master(args.master)
        .config("spark.driver.memory", args.driver_memory)
        .config("spark.sql.shuffle.partitions", args.shuffle_partitions)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.files.maxPartitionBytes", 134_217_728)
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", args.final_codec)
        .config("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
        .config("spark.sql.execution.topKSortFallbackThreshold", 20_000)
        .config("spark.ui.showConsoleProgress", "false")
    )
    if args.spark_local_dir:
        args.spark_local_dir.mkdir(parents=True, exist_ok=True)
        builder.config("spark.local.dir", str(args.spark_local_dir.resolve()))
    return builder.getOrCreate()


def _timed(operation):
    start = time.perf_counter()
    result = operation()
    return result, time.perf_counter() - start


@contextmanager
def _stage(timings, name):
    print(name.replace("_", " "), flush=True)
    start = time.perf_counter()
    yield
    timings[name] = time.perf_counter() - start


def _uri(path):
    # Hadoop Path encodes the path component when it receives the URI.
    absolute = path.resolve().as_posix()
    return f"file:{absolute}" if absolute.startswith("/") else f"file:/{absolute}"


def _directory_bytes(directory):
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def scan_input(directory):
    paths = sorted(path for path in directory.glob(RAW_FILENAME_GLOB) if path.is_file())
    if not paths:
        raise ValueError(f"No files matching {RAW_FILENAME_GLOB} in {directory}")
    return paths, sum(path.stat().st_size for path in paths)


def _read_raw(spark, paths, limit):
    raw = spark.read.schema(transforms.RAW_SCHEMA).json([_uri(path) for path in paths])
    batch = F.regexp_extract(F.input_file_name(), r"_(batch[^/]+)\.json$", 1)
    raw = raw.withColumn("batch_id", batch)
    return raw.limit(limit) if limit is not None else raw


def clean_and_write(spark, args, paths):
    raw = _read_raw(spark, paths, args.sample_limit)
    cleaned, funnel = transforms.clean_and_deduplicate(raw)
    if not funnel["filtered_rows"]:
        raise ValueError("No valid WikiOmnia rows after cleaning")
    target = args.output_dir / CLEAN_NAME
    cleaned.write.mode("overwrite").partitionBy("batch_id").parquet(_uri(target))
    clean_pq = spark.read.parquet(_uri(target))
    counts = clean_pq.agg(
        F.count("*").alias("dedup_rows"),
        F.count_distinct("norm_title").alias("unique_titles"),
    ).first().asDict()
    return clean_pq, {**funnel, **counts}, cleaned, raw.schema.simpleString()


def _parquet_scan(frame):
    checksum = F.bit_xor(F.xxhash64(*frame.columns)).alias("checksum")
    return frame.agg(F.count("*").alias("rows"), checksum).first()["rows"]


def _benchmark_sample(clean_pq, args):
    if args.benchmark_fraction == 1:
        return clean_pq
    return clean_pq.sample(False, args.benchmark_fraction, args.seed)


def _benchmark_codec(spark, sample, target, codec):
    uri = _uri(target)
    writer = sample.write.mode("overwrite").option("compression", codec)
    _, write_seconds = _timed(lambda: writer.parquet(uri))
    size_bytes = _directory_bytes(target)
    rows, read_seconds = _timed(lambda: _parquet_scan(spark.read.parquet(uri)))
    return {
        "size_bytes": size_bytes, "rows": rows,
        "write_seconds": write_seconds, "read_seconds": read_seconds,
    }


def benchmark_compression(spark, clean_pq, args):
    sample = _benchmark_sample(clean_pq, args)
    scratch = args.output_dir / "_bench_compression"
    measurements = {}
    try:
        for codec in transforms.CODECS:
            target = scratch / codec
            try:
                measurements[codec] = _benchmark_codec(spark, sample, target, codec)
            finally:
                if target.exists():
                    shutil.rmtree(target)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    sample_counts = {entry["rows"] for entry in measurements.values()}
    if sample_counts == {0}:
        raise ValueError("Compression sample is empty. Increase --benchmark-fraction.")
    if len(sample_counts) != 1:
        raise ValueError("Compression benchmark row count changed across codecs")
    return transforms.compute_compression_summary(measurements)


def _cache_queries(frame):
    by_batch = frame.groupBy("batch_id")
    mean_length = F.avg(F.length("question")).alias("mean_question_length")
    return (
        by_batch.count(),
        frame.agg(F.sum(F.length("summary")).alias("summary_characters")),
        by_batch.agg(mean_length),
    )


def benchmark_cache(clean_pq, args):
    sample = _benchmark_sample(clean_pq, args)
    uncached = [_timed(query.collect)[1] for query in _cache_queries(sample)]
    sample.persist(StorageLevel.MEMORY_AND_DISK)
    try:
        _, materialization_seconds = _timed(sample.count)
        cached_queries = _cache_queries(sample)
        cached = [_timed(query.collect)[1] for query in cached_queries]
        cached_plan = _explain(sample.sparkSession, cached_queries[-1])
    finally:
        sample.unpersist(blocking=True)
    return {
        **transforms.compute_cache_speedup(uncached, cached),
        "materialization_seconds": materialization_seconds,
        "cache_fraction": args.benchmark_fraction,
        "storage_level": "MEMORY_AND_DISK",
    }, cached_plan


def benchmark_partitioning(clean_pq, target):
    batch_dirs = sorted(path for path in target.glob("batch_id=*") if path.is_dir())
    batch_id = batch_dirs[0].name.removeprefix("batch_id=")
    pruned = clean_pq.where(F.col("batch_id") == batch_id)
    full_rows, full_seconds = _timed(lambda: _parquet_scan(clean_pq))
    pruned_rows, pruned_seconds = _timed(lambda: _parquet_scan(pruned))
    return {
        "partition_column": "batch_id", "batch_id": batch_id,
        "full_scan_rows": full_rows, "pruned_rows": pruned_rows,
        "full_scan_seconds": full_seconds, "pruned_seconds": pruned_seconds,
        "speedup": full_seconds / pruned_seconds if pruned_seconds else None,
    }, pruned


def _write_and_verify_splits(spark, clean_pq, args, unique_titles):
    splits = transforms.build_zero_leakage_splits(
        clean_pq, args.sft_train_size, args.eval_test_size, args.rag_corpus_max_size,
        args.seed,
    )
    directory = args.output_dir / "splits"
    uris = {name: _uri(directory / f"{name}.parquet") for name in splits}
    for name, frame in splits.items():
        frame.write.mode("overwrite").parquet(uris[name])
    written = {name: spark.read.parquet(uri) for name, uri in uris.items()}
    rag_size = min(unique_titles, args.rag_corpus_max_size)
    counts = transforms.verify_written_splits(
        written, args.sft_train_size, args.eval_test_size, rag_size, args.seed,
        args.rag_corpus_max_size,
    )
    split_agg = transforms.split_rag_counts(written["rag_corpus"], written["eval_test"])
    return counts, split_agg


def _explain(spark, frame):
    query = frame._jdf.queryExecution()
    explain = spark._jvm.PythonSQLUtils.explainString
    return f"{explain(query, 'extended')}\n{explain(query, 'formatted')}"


def _total_ram_gb():
    if os.name == "nt":
        kilobytes = ctypes.c_ulonglong()
        get_memory = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory
        if get_memory(ctypes.byref(kilobytes)):
            return kilobytes.value * 1024 / 1e9
        return None
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9


def _environment(spark, args):
    java_version = spark._jvm.java.lang.System.getProperty("java.version")
    return {
        "spark_version": spark.version, "java_version": java_version,
        "python_version": platform.python_version(), "platform": platform.platform(),
        "cpu_cores": os.cpu_count(), "total_ram_gb": _total_ram_gb(),
        "master": spark.sparkContext.master,
        "driver_memory": spark.sparkContext.getConf().get("spark.driver.memory"),
        "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")),
        "sample_limit": args.sample_limit,
        "is_colab": "COLAB_RELEASE_TAG" in os.environ,
    }


def _storage(args, raw_bytes, raw_files, clean_bytes):
    return {
        "raw_input_bytes": raw_bytes, "raw_input_gb": raw_bytes / 1e9,
        "raw_file_count": raw_files,
        "clean_parquet_bytes": clean_bytes, "clean_parquet_gb": clean_bytes / 1e9,
        "splits_parquet_bytes": _directory_bytes(args.output_dir / "splits"),
        "overall_compression_ratio": raw_bytes / clean_bytes,
        "overall_size_reduction_pct": 100 * (1 - clean_bytes / raw_bytes),
    }


def _write_artifacts(args, metrics, timings, plans, schema, start):
    directory = args.artifacts_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "spark_dag_explain.txt").write_text(
        "\n\n".join(f"=== {name} ===\n{plan}" for name, plan in plans.items()) + "\n",
        encoding="utf-8",
    )
    metrics["transformations_verified"] = {
        "format_conversion": metrics["storage"]["clean_parquet_bytes"] > 0,
        "explicit_schema": schema == transforms.RAW_SCHEMA.simpleString(),
        "compression": all(item["size_bytes"] > 0 for item in metrics["compression"].values()),
        "partitioning": metrics["partitioning"]["pruned_rows"] > 0,
        "caching": len(metrics["cache"]["cached_seconds"]) == 3,
        "dag_explain": all("Physical Plan" in plan for plan in plans.values()),
    }
    with _stage(timings, "charts"):
        generate_all_charts(metrics, directory)
    timings["total_seconds"] = time.perf_counter() - start
    payload = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (directory / "spark_benchmark_metrics.json").write_text(payload, encoding="utf-8")


def run_job(spark, args):
    start = time.perf_counter()
    timings = {}
    metrics = {
        "benchmark_fraction": args.benchmark_fraction, "final_codec": args.final_codec,
        "spark_version": spark.version, "spark_ui_url": spark.sparkContext.uiWebUrl,
        "environment": _environment(spark, args), "stage_timings_seconds": timings,
    }
    target = args.output_dir / CLEAN_NAME
    with _stage(timings, "clean_and_write"):
        paths, raw_bytes = scan_input(args.input_dir)
        clean_pq, funnel, cleaned, schema = clean_and_write(spark, args, paths)
        metrics["funnel"] = funnel
        clean_bytes = _directory_bytes(target)
    with _stage(timings, "compression_benchmark"):
        metrics["compression"] = benchmark_compression(spark, clean_pq, args)
    with _stage(timings, "cache_benchmark"):
        metrics["cache"], cache_plan = benchmark_cache(clean_pq, args)
    with _stage(timings, "partitioning_benchmark"):
        metrics["partitioning"], pruned = benchmark_partitioning(clean_pq, target)
    with _stage(timings, "splits_and_verify"):
        metrics["splits"], split_agg = _write_and_verify_splits(
            spark, clean_pq, args, metrics["funnel"]["unique_titles"],
        )
    with _stage(timings, "eda"):
        metrics["eda"] = transforms.compute_eda_stats(clean_pq)
    metrics["storage"] = _storage(args, raw_bytes, len(paths), clean_bytes)
    plans = {
        "Cleaning and deterministic deduplication": _explain(spark, cleaned),
        "Partition-pruned scan": _explain(spark, pruned),
        "Cache aggregation": cache_plan,
        "RAG corpus and evaluation verification": _explain(spark, split_agg),
    }
    _write_artifacts(args, metrics, timings, plans, schema, start)
    print(f"ETL complete. Reports: {args.artifacts_dir}", flush=True)
    return metrics


def main(argv=None):
    args = parse_args(argv)
    spark = create_spark(args)
    try:
        ui_url = spark.sparkContext.uiWebUrl
        print(f"Spark UI: {ui_url} (Jobs → DAG Visualization)", flush=True)
        run_job(spark, args)
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
