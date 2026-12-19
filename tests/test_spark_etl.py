"""Focused tests for local downloads, transformations, charts and the Spark job."""

from __future__ import annotations

import hashlib
import json
from importlib import import_module
from unittest.mock import MagicMock

import pytest


def _spark_module(name):
    for package in ("automl_bigdata.spark", "handoff.bogdan_spark_etl.spark"):
        try:
            return import_module(f"{package}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != package and not package.startswith(f"{exc.name}."):
                raise
    return import_module(f"spark.{name}")


@pytest.fixture(scope="module")
def requests():
    return pytest.importorskip("requests")


@pytest.fixture(scope="module")
def download(requests):
    return _spark_module("download_wikiomnia")


@pytest.fixture(scope="module")
def transforms():
    return _spark_module("etl_transforms")


def _hash(title):
    return hashlib.md5(title.strip().lower().encode("utf-8")).hexdigest()


def _bucket(title):
    return int(_hash(title)[:8], 16) % 100


def test_download_inventory_and_dry_run(download, requests, tmp_path, monkeypatch, capsys):
    assert download.INVENTORY == download._fallback_inventory()
    assert [item.batch_id for item in download.INVENTORY] == [f"batch{i}" for i in range(3, 21)]
    assert sum(item.expected_bytes for item in download.INVENTORY) == 14_634_332_336
    base = "https://huggingface.co/datasets/RussianNLP/wikiomnia/resolve/main/dummy"
    for item in download.INVENTORY:
        assert item.filename == f"{download.CONFIG}_{item.batch_id}.json"
        assert item.url == f"{base}/{download.CONFIG}/{item.filename}"
    get = MagicMock()
    monkeypatch.setattr(requests, "get", get)
    args = ["--output-dir", str(tmp_path / "raw"), "--dry-run"]
    assert download.main(args) == 0
    assert "18 files, 14,634,332,336 bytes (14.63 GB)" in capsys.readouterr().out
    assert download.main([*args, "--batches", "batch3,4", "3", "batch5"]) == 0
    assert "3 files, 1,782,739,273 bytes" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    get.assert_not_called()


@pytest.mark.parametrize("args", [
    ["--batches", "batch21"], ["--batches", "oops"], ["--workers", "9"],
    ["--verify-only", "--dry-run"], ["--timeout", "0"],
])
def test_download_invalid_args(download, args):
    with pytest.raises(SystemExit, match="2"):
        download.main(args)


@pytest.fixture
def small_download(download, requests, tmp_path, monkeypatch):
    item = download.Source("batch3", "batch3.json", "https://example.org/batch3.json", 6)
    monkeypatch.setattr(download, "INVENTORY", (item,))
    get = MagicMock()
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(download.time, "sleep", MagicMock())
    response = get.return_value.__enter__.return_value
    response.status_code = 200
    response.iter_content.side_effect = lambda **_: iter((b"abc", b"def"))
    return item, tmp_path / item.filename, get, response, ["--output-dir", str(tmp_path)]


def test_download_atomic_manifest_skip_and_force(download, small_download):
    item, target, get, response, args = small_download
    partial = target.with_suffix(".json.part")

    def stream(**_):
        yield b"abc"
        assert partial.is_file() and not target.exists()
        yield b"def"

    response.iter_content.side_effect = stream
    assert download.main(args) == 0
    assert target.read_bytes() == b"abcdef" and not partial.exists()
    get.assert_called_once_with(item.url, headers={"Accept-Encoding": "identity"}, stream=True, timeout=(15, 120))
    manifest = json.loads((target.parent / "download_manifest.json").read_text())
    assert set(manifest) == {
        "dataset", "config", "license", "generated_at_utc", "output_dir", "requested_batches",
        "file_count", "verified_count", "total_expected_bytes", "total_actual_bytes", "total_gb",
        "total_gib", "meets_10gb_threshold", "files",
    }
    assert manifest["total_expected_bytes"] == manifest["total_actual_bytes"] == 6
    assert manifest["total_gb"] == 6 / 1e9 and manifest["total_gib"] == 6 / 2**30
    assert manifest["verified_count"] == 1 and not manifest["meets_10gb_threshold"]
    assert manifest["files"][0] == {
        "batch_id": item.batch_id, "filename": item.filename, "url": item.url,
        "expected_bytes": 6, "actual_bytes": 6, "status": "downloaded",
        "downloaded_at_utc": manifest["files"][0]["downloaded_at_utc"],
    }
    assert manifest["files"][0]["downloaded_at_utc"].endswith("+00:00")
    assert download.main(args) == 0
    assert get.call_count == 1
    response.iter_content.side_effect = lambda **_: iter((b"UVWXYZ",))
    assert download.main([*args, "--force"]) == 0
    assert get.call_count == 2 and target.read_bytes() == b"UVWXYZ"


@pytest.mark.parametrize(("partial_bytes", "status"), [(b"abc", 206), (b"OLD", 200), (b"exceeds", 200)])
def test_download_resume_or_restart(download, small_download, partial_bytes, status):
    _, target, get, response, args = small_download
    partial = target.with_suffix(".json.part")
    partial.write_bytes(partial_bytes)
    response.status_code = status
    if status == 206:
        response.headers = {"Content-Range": "bytes 3-5/6"}
        response.iter_content.side_effect = lambda **_: iter((b"def",))
    assert download.main(args) == 0
    assert get.call_args.kwargs["headers"].get("Range") == ("bytes=3-" if len(partial_bytes) == 3 else None)
    assert target.read_bytes() == b"abcdef" and not partial.exists()


def test_download_verify_only(download, small_download):
    _, target, get, _, args = small_download
    manifest = target.parent / "report" / "checked.json"
    args = [*args, "--verify-only", "--manifest-path", str(manifest)]
    for payload, result, status in [(None, 1, "missing"), (b"0", 1, "size_mismatch"), (b"123456", 0, "verified")]:
        if payload is not None:
            target.write_bytes(payload)
        assert download.main(args) == result
        assert json.loads(manifest.read_text())["files"][0]["status"] == status
    get.assert_not_called()


def test_download_transient_retry(download, requests, small_download):
    _, target, get, response, args = small_download
    rate_limit, server_error = requests.Response(), requests.Response()
    rate_limit.status_code, server_error.status_code = 429, 503
    response.raise_for_status.side_effect = [
        requests.HTTPError(response=rate_limit), requests.HTTPError(response=server_error), None,
    ]
    get.side_effect = [requests.Timeout("HTTP timeout"), get.return_value, get.return_value, get.return_value]
    assert download.main(args) == 0
    assert target.read_bytes() == b"abcdef" and get.call_count == 4
    assert [call.args[0] for call in download.time.sleep.call_args_list] == [1, 2, 4]


@pytest.mark.parametrize("payload", [b"abc", b"oversized"])
def test_download_rejects_size_mismatch(download, small_download, payload):
    _, target, get, response, args = small_download
    response.iter_content.side_effect = lambda **_: iter((payload,))
    assert download.main(args) == 1
    manifest = json.loads((target.parent / "download_manifest.json").read_text())
    assert manifest["verified_count"] == manifest["total_actual_bytes"] == 0
    assert manifest["files"][0]["status"] == "failed"
    assert not target.exists() and get.call_count == 4


def test_transform_helpers(transforms):
    assert transforms.parse_categories_str("['Категория:Города России', ' История ', 7]") == [
        "Города России", "История",
    ]
    assert transforms.parse_categories_str(None) == []
    assert transforms.parse_categories_str("['сломано'") == []
    assert transforms.parse_categories_str("__import__('os').getcwd()") == []
    title = "\t НИЖНИЙ НОВГОРОД\xa0"
    question = "\nКак называется река? "
    assert transforms.normalize_title(title) == "нижний новгород"
    assert transforms.title_bucket(title) == _bucket(title)
    assert transforms.make_doc_id(title) == _hash(title)[:16]
    expected_id = hashlib.md5(f"нижний новгород\x1f{question.strip().lower()}".encode()).hexdigest()
    assert transforms.make_qa_id(title, question) == expected_id[:16]
    valid = {"title": title, "summary": "Ж" * 80, "question": question, "answer": "Ока"}
    assert transforms.is_clean_record(valid)
    for name, value in (("summary", " Ж " * 10), ("question", ""), ("answer", " АБ "), ("title", None)):
        assert not transforms.is_clean_record({**valid, name: value})


def test_benchmark_math(transforms):
    rows = {
        "none": {"size_bytes": 2_000_000}, "snappy": {"size_bytes": 1_000_000},
        "zstd": {"size_bytes": 500_000},
    }
    summary = transforms.compute_compression_summary(rows)
    assert summary["snappy"]["size_mb"] == 1
    assert summary["zstd"]["size_reduction_pct"] == 75
    cache = transforms.compute_cache_speedup([2, 3, 4], [1, 1, 1])
    assert cache["no_cache_total_seconds"] == 9
    assert cache["cached_total_seconds"] == 3
    assert cache["speedup"] == 3
    assert transforms.compute_cache_speedup([1], [0])["speedup"] is None


def _assert_charts(paths):
    image_module = pytest.importorskip("PIL.Image")

    assert {path.name for path in paths} == {
        "compression_benchmark.png", "cache_speedup.png", "eda_distributions.png",
    }
    for path in paths:
        assert path.stat().st_size > 1024
        with image_module.open(path) as image:
            assert image.format == "PNG"
            encoded_dpi = round(150 / 0.0254) * 0.0254
            assert image.info["dpi"] == pytest.approx((encoded_dpi, encoded_dpi))
            image.verify()


def test_chart_generation(transforms, tmp_path):
    pytest.importorskip("matplotlib")
    etl_charts = _spark_module("etl_charts")
    lengths = {
        "min": 12, "max": 55, "avg": 29.5, "stddev": 3.5,
        "histogram": [{"left": 0, "right": 30, "count": 8}, {"left": 30, "right": None, "count": 6}],
    }
    metrics = {
        "compression": {
            codec: {"size_mb": size, "write_seconds": 1, "read_seconds": 0.4}
            for codec, size in (("none", 8), ("snappy", 4), ("zstd", 3))
        },
        "cache": transforms.compute_cache_speedup([1, 2, 3], [1, 1, 1]),
        "partitioning": {"batch_id": "batch3", "full_scan_seconds": 2, "pruned_seconds": 1, "speedup": 2},
        "eda": {
            "batch_rows": [{"batch_id": "batch3", "count": 14}],
            "text_lengths": {field: lengths for field in ("summary", "question", "answer")},
            "top_categories": [{"category": "Города России", "count": 10}],
        },
    }
    _assert_charts(etl_charts.generate_all_charts(metrics, tmp_path))


@pytest.fixture
def wikiomnia_jsonl(tmp_path):
    input_dir = tmp_path / "raw input"
    input_dir.mkdir()
    held_out = [f"Город на Волге {i}" for i in range(250) if _bucket(f"Город на Волге {i}") < 5][:6]
    training = [f"Река на Урале {i}" for i in range(25) if _bucket(f"Река на Урале {i}") >= 5][:16]
    assert len(held_out) == 6 and len(training) == 16
    training[-1] = next(title for title in (f"x ΟΣ1A İ {i}" for i in range(20)) if _bucket(title) >= 5)
    articles = [{
        "title": title, "categories": repr(["Категория:География России", "Край О'Брайена", 'Река "Урал"']),
        "summary": "Этот населённый пункт расположен на берегу крупной реки. "
                   "В окрестностях находятся природные памятники и исторические здания.",
        "question": "Где расположен этот населённый пункт?", "answer": "На берегу крупной реки.",
        "batch_id": f"batch{index % 3 + 3}",
    } for index, title in enumerate(held_out + training)]
    variants = [
        dict(row, title=row["title"].upper(), question="Какие памятники есть в окрестностях?",
             summary=row["summary"] + " Здесь встречаются редкие растения.")
        for row in (articles[0], articles[len(held_out)])
    ]
    duplicate = dict(articles[0], title=f"\t{articles[0]['title'].upper()}\xa0",
                     question=f"\n{articles[0]['question'].upper()} ", batch_id="batch5")
    invalid = [
        dict(articles[0], summary="Кратко"), dict(articles[0], answer=None),
        dict(articles[0], question="Где?"), dict(articles[0], title="\xa0\t"),
    ]
    for batch in ("batch3", "batch4", "batch5"):
        lines = [
            json.dumps(dict(row, batch_id="ignored"), ensure_ascii=False)
            for row in (*articles, *variants, duplicate, *invalid) if row["batch_id"] == batch
        ]
        path = input_dir / f"wikiomnia_ruT5_raw_train_{batch}.json"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (input_dir / "ignored.json").write_text("{}", encoding="utf-8")
    return input_dir


def _check_parquet(spark, output, transforms):
    cleaned = spark.read.parquet(str(output / "wikiomnia_clean.parquet"))
    assert cleaned.dtypes == [(column, "string") for column in transforms.CLEAN_COLUMNS]
    assert {p.name for p in (output / "wikiomnia_clean.parquet").glob("batch_id=*")} == {
        "batch_id=batch3", "batch_id=batch4", "batch_id=batch5",
    }
    rows = cleaned.selectExpr(
        "*", "xxhash64(42, norm_title, lower(question)) AS train_priority",
        "xxhash64(42, doc_id) AS rag_priority",
    ).collect()
    assert len(rows) == 24
    assert any(int(_hash(row.title)[:8], 16) >= 2**31 for row in rows)
    for row in rows:
        assert row.norm_title == row.title.strip().lower()
        assert row.doc_id == _hash(row.title)[:16]
        assert row.id == transforms.make_qa_id(row.title, row.question)
    assert len({row.doc_id for row in rows}) == len(rows) - 2
    first_eval = next(f"Город на Волге {i}" for i in range(250) if _bucket(f"Город на Волге {i}") < 5)
    original_id = transforms.make_qa_id(first_eval, "Где расположен этот населённый пункт?")
    original = next(row for row in rows if row.id == original_id)
    assert original.batch_id == "batch3" and original.title.startswith("Город")
    frames = [spark.read.parquet(str(output / "splits" / f"{split}.parquet"))
              for split in ("sft_train", "eval_test", "rag_corpus")]
    assert [tuple(frame.columns) for frame in frames] == [
        transforms.QA_COLUMNS, transforms.QA_COLUMNS, transforms.RAG_COLUMNS,
    ]
    train, evaluation, rag = [frame.collect() for frame in frames]
    assert [len(train), len(evaluation), len(rag)] == [10, 4, 12]
    assert all(_bucket(row.title) >= 5 for row in train)
    assert all(_bucket(row.title) < 5 for row in evaluation)
    eval_titles = {row.title.strip().lower() for row in evaluation}
    assert len(eval_titles) == 4
    assert not eval_titles.intersection(row.title.strip().lower() for row in train)
    assert {row.title for row in evaluation} <= {row.title for row in rag}
    rag_ids = {row.doc_id for row in rag}
    assert len(rag_ids) == len(rag)
    assert {row.doc_id for row in rows if row.title.isupper()} <= rag_ids
    ranked_train = sorted(
        (row.train_priority, row.norm_title, row.question.lower(), row.id)
        for row in rows if _bucket(row.title) >= 5
    )
    assert {row.id for row in train} == {item[-1] for item in ranked_train[:10]}
    eval_ids = {_hash(row.title)[:16] for row in evaluation}
    ranked_extras = sorted({(row.rag_priority, row.doc_id) for row in rows if row.doc_id not in eval_ids})
    assert rag_ids == eval_ids | {doc_id for _, doc_id in ranked_extras[:8]}


def _check_artifacts(artifacts, raw, transforms):
    metrics = json.loads((artifacts / "spark_benchmark_metrics.json").read_text())
    assert set(metrics) == {
        "funnel", "cache", "compression", "partitioning", "splits", "eda",
        "benchmark_fraction", "final_codec", "spark_version", "spark_ui_url",
        "environment", "storage", "stage_timings_seconds", "transformations_verified",
    }
    assert metrics["spark_version"].startswith("3.5.")
    assert metrics["environment"] | {
        "master": "local[2]", "driver_memory": "2g", "shuffle_partitions": 4, "sample_limit": 29,
    } == metrics["environment"]
    storage = metrics["storage"]
    assert storage["raw_file_count"] == 3
    assert storage["raw_input_bytes"] == sum(path.stat().st_size for path in raw.glob("wikiomnia_*.json"))
    assert storage["clean_parquet_bytes"] > 0 and storage["splits_parquet_bytes"] > 0
    assert storage["overall_compression_ratio"] == storage["raw_input_bytes"] / storage["clean_parquet_bytes"]
    timings = metrics["stage_timings_seconds"]
    assert set(timings) == {
        "clean_and_write", "compression_benchmark", "cache_benchmark", "partitioning_benchmark",
        "splits_and_verify", "eda", "charts", "total_seconds",
    }
    assert timings["total_seconds"] >= sum(value for key, value in timings.items() if key != "total_seconds")
    assert metrics["transformations_verified"] == dict.fromkeys((
        "format_conversion", "explicit_schema", "compression", "partitioning", "caching", "dag_explain",
    ), True)
    assert metrics["funnel"] == dict(
        raw_rows=29, non_null_rows=27, filtered_rows=25, dedup_rows=24, unique_titles=22,
    )
    assert set(metrics["compression"]) == set(transforms.CODECS)
    for codec in transforms.CODECS:
        result = metrics["compression"][codec]
        assert 0 < result["rows"] < 24
        assert result["size_bytes"] > 0
        assert min(result["read_seconds"], result["write_seconds"]) > 0
    assert len({entry["rows"] for entry in metrics["compression"].values()}) == 1
    assert metrics["cache"]["cache_fraction"] == 0.5
    assert metrics["cache"]["storage_level"] == "MEMORY_AND_DISK"
    assert len(metrics["cache"]["no_cache_seconds"]) == len(metrics["cache"]["cached_seconds"]) == 3
    assert metrics["cache"]["speedup"] > 0
    pruning = metrics["partitioning"]
    assert pruning["full_scan_rows"] == 24
    assert 0 < pruning["pruned_rows"] < pruning["full_scan_rows"]
    assert min(pruning["full_scan_seconds"], pruning["pruned_seconds"]) > 0
    assert metrics["splits"]["title_overlap"] == 0
    assert metrics["splits"]["eval_title_coverage"] == 1
    assert metrics["splits"]["eval_titles_in_rag"] == 4
    assert sum(row["count"] for row in metrics["eda"]["batch_rows"]) == 24
    assert sum(row["count"] for row in metrics["eda"]["text_lengths"]["summary"]["histogram"]) == 24
    categories = {row["category"]: row["count"] for row in metrics["eda"]["top_categories"]}
    assert categories == {"География России": 24, "Край О'Брайена": 24, 'Река "Урал"': 24}
    plan = (artifacts / "spark_dag_explain.txt").read_text()
    for phrase in ("Parsed Logical Plan", "Physical Plan", "PartitionFilters", "Cache aggregation", "RAG corpus"):
        assert phrase in plan
    cache_plan = plan.split("=== Cache aggregation ===", 1)[1].split("=== RAG corpus", 1)[0]
    assert "InMemoryTableScan" in cache_plan
    _assert_charts(list(artifacts.glob("*.png")))


def test_spark_etl_end_to_end(transforms, wikiomnia_jsonl, tmp_path, capsys):
    pytest.importorskip("pyspark")
    pytest.importorskip("matplotlib")
    from pyspark.sql import SparkSession

    etl_wikiomnia = _spark_module("etl_wikiomnia")
    assert transforms.RAW_SCHEMA.simpleString() == (
        "struct<title:string,categories:string,summary:string,question:string,answer:string,batch_id:string>"
    )
    assert all(field.nullable for field in transforms.RAW_SCHEMA)
    output = tmp_path / "processed data"
    artifacts = tmp_path / "artifacts"
    spark_tmp = tmp_path / "spark_tmp"
    assert etl_wikiomnia.main([
        "--input-dir", str(wikiomnia_jsonl), "--output-dir", str(output),
        "--artifacts-dir", str(artifacts), "--benchmark-fraction", "0.5",
        "--master", "local[2]", "--driver-memory", "2g", "--shuffle-partitions", "4",
        "--sample-limit", "29", "--spark-local-dir", str(spark_tmp),
        "--sft-train-size", "10", "--eval-test-size", "4", "--rag-corpus-max-size", "12",
    ]) == 0
    assert "DAG Visualization" in capsys.readouterr().out
    assert spark_tmp.is_dir()
    assert not (output / "_bench_compression").exists()
    _check_artifacts(artifacts, wikiomnia_jsonl, transforms)
    spark = SparkSession.builder.master("local[2]").appName("Verify WikiOmnia Parquet").getOrCreate()
    try:
        _check_parquet(spark, output, transforms)
        paths, _ = etl_wikiomnia.scan_input(wikiomnia_jsonl)
        assert etl_wikiomnia._read_raw(spark, paths, 2).count() == 2
    finally:
        spark.stop()
