"""Run and resume the four WikiOmnia QA variants."""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from .metrics import _percentile, evaluate_predictions, regression_analysis
from .rag import (
    DEFAULT_EMBEDDING_MODEL,
    WikiFaissRetriever,
    build_base_messages,
    build_rag_messages,
    compute_retrieval_recall,
)
from .splits import (
    WIKIOMNIA_RAW_FILES,
    download_and_build_splits_from_hf,
    load_split_stats,
    load_splits_from_parquet,
    read_json,
    read_parquet,
    verify_zero_leakage,
    write_json,
    write_parquet,
)
from .train_lora import DEFAULT_MODEL, LoRATrainConfig, train_lora

VARIANTS = ("base", "rag", "lora", "lora_rag")
STAGES = ("splits", "base", "rag", "train", "lora", "lora_rag", "plots")
_SPLIT_TABLES = ("eval_test", "sft_train", "rag_corpus")
_DEFAULT_EVAL_BATCH_SIZE = 8


def _synchronize(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _generate_batch(model, tokenizer, messages, max_new_tokens):
    prompts = [
        tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        for chat in messages
    ]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    inputs = inputs.to(model.device)
    generated = model.generate(
        **inputs,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    continuations = generated[:, inputs["input_ids"].shape[1] :]
    return [answer.strip() for answer in tokenizer.batch_decode(continuations, skip_special_tokens=True)]


def generate_answers_batched(
    model: Any,
    tokenizer: Any,
    message_lists: Sequence[list[dict[str, str]]],
    batch_size: int = _DEFAULT_EVAL_BATCH_SIZE,
    max_new_tokens: int = 64,
) -> tuple[list[str], float]:
    """Generate greedy answers and return amortized milliseconds per answer."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(message_lists) == 0:
        return [], 0.0

    import torch

    model.eval()
    padding_side, pad_token = tokenizer.padding_side, tokenizer.pad_token
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    predictions = []
    try:
        with torch.inference_mode():
            _synchronize(torch, model.device)
            start = perf_counter()
            for offset in range(0, len(message_lists), batch_size):
                messages = message_lists[offset : offset + batch_size]
                predictions.extend(_generate_batch(model, tokenizer, messages, max_new_tokens))
            _synchronize(torch, model.device)
            elapsed_ms = (perf_counter() - start) * 1_000
    finally:
        tokenizer.padding_side, tokenizer.pad_token = padding_side, pad_token
    return predictions, elapsed_ms / len(predictions)


def measure_single_query_latency(
    model: Any,
    tokenizer: Any,
    message_lists: Sequence[list[dict[str, str]]],
    n_queries: int = 40,
    max_new_tokens: int = 64,
) -> list[float]:
    """Measure end-to-end generation latency after three single-query warmups."""
    queries = message_lists[:max(0, n_queries)]
    if len(queries) == 0:
        return []
    generate_one = partial(
        generate_answers_batched, model, tokenizer, batch_size=1, max_new_tokens=max_new_tokens
    )
    for index in range(3):
        generate_one([queries[index % len(queries)]])
    return [generate_one([messages])[1] for messages in queries]


def _sync(path: Path, remote: str, *, subdir: str = "") -> None:
    destination = f"{remote.rstrip('/')}/{subdir}" if subdir else remote
    subprocess.run(["rclone", "copy", str(path), destination], check=True)


def _load_inference(model_name: str, adapter_dir: Path | None) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if adapter_dir is not None and not _adapter_exists(adapter_dir):
        raise FileNotFoundError(f"LoRA adapter missing at {adapter_dir}. Run the train stage first.")
    cuda = torch.cuda.is_available()
    dtype = torch.float32
    if cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir or model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    return model.to("cuda" if cuda else "cpu"), tokenizer


def _adapter_exists(path: Path) -> bool:
    return (path / "adapter_config.json").is_file() and any(
        (path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    )


def _clear_cuda_cache() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _retrieve(
    output: Path, corpus: list[dict], questions: list[str], top_k: int, latency_queries: int,
    retriever_model: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[list[dict]], dict[str, Any]]:
    index_dir = output / "rag_index"
    digest = hashlib.sha256()
    for row in corpus:
        data = [row[key] for key in ("doc_id", "title", "summary")]
        digest.update(json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n")
    corpus_hash = digest.hexdigest()
    fingerprint = {
        "corpus_sha256": corpus_hash,
        "questions_sha256": hashlib.sha256(json.dumps(questions).encode("utf-8")).hexdigest(),
        "top_k": top_k,
        "latency_queries": max(0, latency_queries),
        "retriever_model": retriever_model,
    }
    results_path = output / "rag_retrieval.json"
    cached = read_json(results_path)
    if cached.get("fingerprint") == fingerprint:
        return cached["contexts"], cached["timings"]

    marker = index_dir / "corpus.json"
    artifacts = (index_dir / "index.faiss", index_dir / "documents.json")
    index_info = read_json(marker)
    reuse_index = (
        index_info.get("corpus_sha256") == corpus_hash
        and index_info.get("retriever_model", DEFAULT_EMBEDDING_MODEL) == retriever_model
        and all(path.is_file() for path in artifacts)
    )
    retriever = (
        WikiFaissRetriever.load(index_dir, model_name=retriever_model)
        if reuse_index else WikiFaissRetriever(model_name=retriever_model)
    )
    index_build_time = index_info.get("index_build_time_sec")
    try:
        if not reuse_index:
            start = perf_counter()
            retriever.build_index(corpus)
            index_build_time = perf_counter() - start
            marker.unlink(missing_ok=True)
            retriever.save(index_dir)
            write_json(marker, {
                "corpus_sha256": corpus_hash,
                "index_build_time_sec": index_build_time,
                "retriever_model": retriever_model,
            })
        contexts = retriever.search(questions, top_k=top_k)
        queries = questions[:max(0, latency_queries)]
        latencies = []
        if queries:
            for index in range(3):
                retriever.search([queries[index % len(queries)]], top_k=top_k, batch_size=1)
            for question in queries:
                start = perf_counter()
                retriever.search([question], top_k=top_k, batch_size=1)
                latencies.append((perf_counter() - start) * 1_000)
        sorted_latencies = sorted(latencies)
        timings = {
            "retriever_model": retriever_model,
            "index_build_time_sec": index_build_time,
            "retrieval_latency_ms": mean(latencies) if latencies else 0.0,
            "retrieval_latencies_ms": latencies,
            "retrieval_p50_ms": _percentile(sorted_latencies, 0.5),
            "retrieval_p95_ms": _percentile(sorted_latencies, 0.95),
        }
        write_json(results_path, {"fingerprint": fingerprint, "contexts": contexts, "timings": timings})
    finally:
        del retriever
        _clear_cuda_cache()
    return contexts, timings


def _evaluate_variant(
    variant, output, eval_rows, contexts, model, tokenizer, batch_size, max_new_tokens, latency_queries,
    retriever_model,
) -> list[dict]:
    if contexts is None:
        messages = [build_base_messages(row["question"]) for row in eval_rows]
        contexts = [[] for _ in eval_rows]
    else:
        messages = [
            build_rag_messages(row["question"], hits)
            for row, hits in zip(eval_rows, contexts, strict=True)
        ]
    predictions, average = generate_answers_batched(
        model, tokenizer, messages, batch_size=batch_size, max_new_tokens=max_new_tokens
    )
    latencies = measure_single_query_latency(
        model, tokenizer, messages, n_queries=latency_queries, max_new_tokens=max_new_tokens
    )
    retrieval_metadata = {"retriever_model": retriever_model} if "rag" in variant else {}
    records = [
        {
            **row,
            **retrieval_metadata,
            "variant": variant,
            "prediction": answer,
            "latency_ms": latencies[index] if index < len(latencies) else None,
            "batched_avg_latency_ms": average,
            "retrieved_titles": [hit["title"] for hit in hits],
        }
        for index, (row, answer, hits) in enumerate(zip(eval_rows, predictions, contexts, strict=True))
    ]
    write_parquet(output / f"{variant}_preds.parquet", records)
    return records


def _hardware_info() -> dict[str, Any]:
    hardware = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch
    except ImportError:
        return hardware
    hardware["torch"] = str(torch.__version__)
    if torch.cuda.is_available():
        hardware.update(
            cuda=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(),
            gpu_vram_gb=torch.cuda.get_device_properties(0).total_memory / 1024**3,
        )
    return hardware


def _load_cached_predictions(
    output: Path, eval_rows: list[dict], retriever_model: str = DEFAULT_EMBEDDING_MODEL
) -> dict[str, list[dict]]:
    eval_by_id = {row["id"]: row for row in eval_rows}
    predictions = {}
    for variant in VARIANTS:
        path = output / f"{variant}_preds.parquet"
        if path.is_file():
            records = read_parquet(path)
            if "rag" in variant and any(
                row.get("retriever_model", DEFAULT_EMBEDDING_MODEL) != retriever_model
                for row in records
            ):
                continue
            if (
                len(records) != len(eval_rows)
                or {row.get("id") for row in records} != eval_by_id.keys()
                or any(
                    any(row.get(key) != eval_by_id[row["id"]][key] for key in ("question", "answer"))
                    for row in records
                )
            ):
                raise ValueError(
                    f"Cached predictions in {path} do not match eval_test IDs, questions, or answers. "
                    "Use a clean output directory or remove the stale prediction files."
                )
            records_by_id = {row["id"]: row for row in records}
            predictions[variant] = [records_by_id[row["id"]] for row in eval_rows]
    return predictions


def _aggregate(output, split_stats, predictions, retrieval_timings) -> dict[str, Any]:
    report = {
        "variants": {},
        "retrieval": dict(retrieval_timings),
        "regression": {},
        "training": read_json(output / "training_log.json"),
        "splits": split_stats,
        "hardware": read_json(output / "metrics.json").get("hardware") or _hardware_info(),
    }
    for variant, records in predictions.items():
        latencies = [
            value for row in records if (value := row["latency_ms"]) is not None and isfinite(value)
        ]
        scores = report["variants"][variant] = evaluate_predictions(
            [row["prediction"] for row in records], [row["answer"] for row in records], latencies or None
        )
        if records:
            scores["batched_avg_latency_ms"] = records[0]["batched_avg_latency_ms"]
        if "rag" in variant:
            generation = scores.get("avg_latency_ms", scores.get("batched_avg_latency_ms", 0.0))
            retrieval = retrieval_timings["retrieval_latency_ms"]
            scores.update(
                generation_latency_ms=generation,
                retrieval_latency_ms=retrieval,
                avg_latency_ms=generation + retrieval,
            )
            retrieval_latencies = retrieval_timings.get("retrieval_latencies_ms")
            if (
                retrieval_latencies
                and len(retrieval_latencies) == len(latencies)
                and all(
                    row["latency_ms"] is not None and isfinite(row["latency_ms"])
                    for row in records[:len(retrieval_latencies)]
                )
            ):
                paired = sorted(r + g for r, g in zip(retrieval_latencies, latencies, strict=True))
                scores.update(
                    avg_latency_ms=mean(paired),
                    p50_latency_ms=_percentile(paired, 0.5),
                    p95_latency_ms=_percentile(paired, 0.95),
                )
            report["retrieval"][variant] = compute_retrieval_recall(
                [row["title"] for row in records],
                [[{"title": title} for title in row["retrieved_titles"]] for row in records],
            )
        if variant != "base" and "base" in predictions:
            report["regression"][variant] = regression_analysis(predictions["base"], records)
    if predictions:
        write_parquet(output / "eval_predictions.parquet", [
            row for records in predictions.values() for row in records
        ])
    write_json(output / "metrics.json", report)
    return report


def _ensure_local_splits(location, config, max_batches, cache_dir, workers):
    if location.startswith("s3://"):
        return
    directory = Path(location)
    if not all((directory / f"{name}.parquet").is_file() for name in _SPLIT_TABLES):
        download_and_build_splits_from_hf(directory, max_batches, cache_dir, workers, seed=config.seed)


def run_full_experiment(
    output_dir: str | Path,
    *,
    stages: Sequence[str] | str = STAGES,
    splits_dir: str | Path | None = None,
    config: LoRATrainConfig | None = None,
    max_batches: int = len(WIKIOMNIA_RAW_FILES),
    cache_dir: str | Path | None = None,
    workers: int = 4,
    batch_size: int = _DEFAULT_EVAL_BATCH_SIZE,
    max_new_tokens: int = 64,
    latency_queries: int = 40,
    top_k: int = 3,
    sync_remote: str | None = None,
    retriever_model: str = DEFAULT_EMBEDDING_MODEL,
    raft_ratio: float | None = None,
    raft_distractors: int | None = None,
    raft_summary_chars: int | None = None,
    max_seq_length: int | None = None,
    filter_noise: bool | None = None,
) -> dict[str, Any]:
    """Run selected stages, using config defaults for omitted training overrides."""
    chosen = {stage.strip() for stage in (stages.split(",") if isinstance(stages, str) else stages)}
    if unknown := chosen.difference(STAGES):
        raise ValueError(f"Unknown stages: {', '.join(sorted(unknown))}")
    training_overrides = {
        "raft_ratio": raft_ratio,
        "raft_num_distractors": raft_distractors,
        "raft_max_summary_chars": raft_summary_chars,
        "max_seq_length": max_seq_length,
        "filter_generation_error": filter_noise,
    }
    config = replace(
        config or LoRATrainConfig(),
        **{key: value for key, value in training_overrides.items() if value is not None},
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    location = str(splits_dir or output / "splits").rstrip("/")
    adapter_dir = output / "lora_adapter"

    report = read_json(output / "metrics.json") if chosen == {"plots"} else {}
    if not report:
        if "splits" in chosen:
            _ensure_local_splits(location, config, max_batches, cache_dir, workers)
        splits = load_splits_from_parquet(location)
        sft_train_rows, eval_test_rows, rag_corpus_rows = (
            splits["sft_train"], splits["eval_test"], splits["rag_corpus"]
        )
        verify_zero_leakage(sft_train_rows, eval_test_rows, rag_corpus_rows)
        predictions = _load_cached_predictions(output, eval_test_rows, retriever_model)
        if "splits" in chosen and sync_remote:
            directory = Path(location)
            if not location.startswith("s3://") and not directory.resolve().is_relative_to(output.resolve()):
                _sync(directory, sync_remote, subdir="splits")
            _sync(output, sync_remote)
        contexts, retrieval_timings = None, {"retriever_model": retriever_model}
        if {"rag", "lora_rag"} & (chosen | predictions.keys()):
            questions = [row["question"] for row in eval_test_rows]
            contexts, retrieval_timings = _retrieve(
                output, rag_corpus_rows, questions, top_k, latency_queries, retriever_model
            )

        _run_model_stages(
            chosen, output, adapter_dir, config, sft_train_rows, eval_test_rows, predictions,
            contexts, batch_size, max_new_tokens, latency_queries, sync_remote, retriever_model,
        )
        report = _aggregate(output, load_split_stats(location), predictions, retrieval_timings)
    if "plots" in chosen:
        from .plots import generate_plots

        generate_plots(output / "metrics.json", output / "training_log.json", output)
    if sync_remote:
        _sync(output, sync_remote)
    return report


def _run_model_stages(
    chosen, output, adapter_dir, config, sft_train_rows, eval_test_rows, predictions,
    contexts, batch_size, max_new_tokens, latency_queries, sync_remote, retriever_model,
) -> None:
    model = tokenizer = loaded_adapter = None
    for stage in STAGES[1:-1]:
        if stage not in chosen or stage in predictions:
            continue
        if stage == "train":
            if not (output / "training_log.json").is_file() or not _adapter_exists(adapter_dir):
                del model
                model = tokenizer = None
                _clear_cuda_cache()
                hook = (
                    lambda checkpoint: _sync(checkpoint, sync_remote, subdir=checkpoint.name)
                ) if sync_remote else None
                train_lora(sft_train_rows, output, config, backup_hook=hook)
            else:
                logged_config = read_json(output / "training_log.json").get("config")
                fields = ("model_name", "max_train_samples", "max_seq_length", "raft_ratio",
                          "raft_num_distractors", "filter_generation_error")
                if not isinstance(logged_config, dict) or any(
                    field not in logged_config or logged_config[field] != getattr(config, field)
                    for field in fields
                ):
                    raise ValueError("Existing training configuration does not match requested config; use a clean output directory")
        else:
            adapter = adapter_dir if stage.startswith("lora") else None
            if model is None or loaded_adapter != adapter:
                if model is not None or adapter is not None:
                    del model
                    _clear_cuda_cache()
                model, tokenizer = _load_inference(config.model_name, adapter)
                loaded_adapter = adapter
            predictions[stage] = _evaluate_variant(
                stage, output, eval_test_rows, contexts if "rag" in stage else None,
                model, tokenizer, batch_size, max_new_tokens, latency_queries, retriever_model,
            )
        if sync_remote:
            _sync(output, sync_remote)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", help="Path or S3 URI for existing Parquet splits")
    parser.add_argument("--stages", default=",".join(STAGES), help="Comma-separated stages")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--max-batches", type=int, default=len(WIKIOMNIA_RAW_FILES))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    defaults = LoRATrainConfig()
    parser.add_argument("--train-batch-size", type=int, default=defaults.per_device_train_batch_size)
    parser.add_argument("--grad-accum", type=int, default=defaults.gradient_accumulation_steps)
    parser.add_argument("--max-train-samples", type=int, default=defaults.max_train_samples)
    parser.add_argument(
        "--eval-batch-size", "--batch-size", dest="batch_size", type=int,
        default=_DEFAULT_EVAL_BATCH_SIZE,
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--latency-queries", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retriever-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--raft-ratio", type=float, default=defaults.raft_ratio)
    parser.add_argument("--raft-distractors", type=int, default=defaults.raft_num_distractors)
    parser.add_argument("--raft-summary-chars", type=int, default=defaults.raft_max_summary_chars)
    parser.add_argument("--max-seq-length", type=int, default=defaults.max_seq_length)
    parser.add_argument("--filter-noise", action="store_true")
    parser.add_argument("--sync-remote", help="Optional rclone destination")
    options = vars(parser.parse_args(argv))
    options["config"] = LoRATrainConfig(
        model_name=options.pop("model_name"),
        per_device_train_batch_size=options.pop("train_batch_size"),
        gradient_accumulation_steps=options.pop("grad_accum"),
        max_train_samples=options.pop("max_train_samples"),
    )
    run_full_experiment(**options)


if __name__ == "__main__":
    main()
