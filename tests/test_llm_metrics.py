"""Offline unit tests for WikiOmnia splits, Russian QA scoring, and outputs."""

import hashlib
import json
import random
from collections import Counter

import pytest

from automl_bigdata.llm import (
    build_splits_from_jsonl_paths,
    evaluate_predictions,
    exact_match,
    is_clean_record,
    load_splits_from_parquet,
    make_doc_id,
    make_row_id,
    normalize_ru_text,
    normalize_title,
    regression_analysis,
    rouge_l_f1,
    title_bucket,
    token_f1,
    verify_zero_leakage,
)
from automl_bigdata.llm.rag import (
    build_base_messages,
    build_rag_messages,
    compute_retrieval_recall,
)
from automl_bigdata.llm.train_lora import (
    LoRATrainConfig,
    build_sft_example_tokens,
    prepare_sft_messages,
)


def test_russian_normalization():
    assert normalize_ru_text('  «ЁЖ» — „ЁЛКА“ – “ЁЛКИ”...\tПривет, мир!\n') == (
        "еж елка елки привет мир"
    )
    assert normalize_ru_text("…!?") == ""
    assert normalize_ru_text("1939—1945") == "1939 1945"


@pytest.mark.parametrize(
    ("prediction", "reference", "em", "f1", "rouge"),
    [
        ("«Орёл»", "орел", 1.0, 1.0, 1.0),
        ("Нижний Новгород", "Новгород", 0.0, 2 / 3, 2 / 3),
        ("Москва Тверь", "Тверь Москва", 0.0, 1.0, 0.5),
        ("далеко далеко", "далеко близко", 0.0, 0.5, 0.5),
        ("…", "  ", 1.0, 1.0, 1.0),
        ("", "", 1.0, 1.0, 1.0),
        ("", "…", 0.0, 0.0, 0.0),
        ("!", "…", 0.0, 0.0, 0.0),
        ("", "Москва", 0.0, 0.0, 0.0),
        ("Москва", "", 0.0, 0.0, 0.0),
    ],
)
def test_answer_scores(prediction, reference, em, f1, rouge):
    assert exact_match(prediction, reference) == em
    assert token_f1(prediction, reference) == pytest.approx(f1)
    assert rouge_l_f1(prediction, reference) == pytest.approx(rouge)


def test_evaluate_predictions():
    predictions = ["Орёл", "Нижний Новгород"]
    references = ["орел", "Новгород"]
    expected = {"exact_match": 0.5, "token_f1": 5 / 6, "rouge_l": 5 / 6, "n_samples": 2}
    assert evaluate_predictions(predictions, references) == pytest.approx(expected)
    assert evaluate_predictions(predictions, references, [20.0, 10.0]) == pytest.approx(
        {**expected, "avg_latency_ms": 15.0, "p50_latency_ms": 15.0, "p95_latency_ms": 19.5}
    )
    assert evaluate_predictions([], []) == {
        "exact_match": 0.0, "token_f1": 0.0, "rouge_l": 0.0, "n_samples": 0
    }
    with pytest.raises(ValueError, match="same length"):
        evaluate_predictions(predictions, references[:1])


def test_regression_analysis():
    cases = [
        ("fix", "Париж", "Мадрид", "Париж"),
        ("partial_fix", "Нижний Новгород", "Омск", "Новгород"),
        ("drop", "Тверь", "Тверь", "Омск"),
        ("partial_drop", "Нижний Новгород", "Нижний Новгород", "Новгород"),
        ("same_right", "Орёл", "Орёл", "орел"),
        ("same_wrong", "Тула", "Москва", "Омск"),
    ]
    base, variant = [], []
    for row_id, answer, base_prediction, variant_prediction in cases:
        common = {"id": row_id, "title": "Города", "question": "Как называется город?", "answer": answer}
        base.append({**common, "prediction": base_prediction})
        variant.append({**common, "prediction": variant_prediction})

    result = regression_analysis(base, list(reversed(variant)))
    counts = {
        "total": 6, "improved_f1": 2, "unchanged_f1": 2, "regressed_f1": 2,
        "base_wrong_variant_right_em": 1, "base_right_variant_wrong_em": 2,
        "both_right_em": 1, "both_wrong_em": 2,
    }
    for key, count in counts.items():
        assert result[key] == count
        if key != "total":
            assert result["rates"][key] == pytest.approx(count / len(cases))
    assert [example["id"] for example in result["fixed_examples"]] == ["fix", "partial_fix"]
    assert [example["id"] for example in result["regressed_examples"]] == ["drop", "partial_drop"]

    strict = regression_analysis(base, variant, f1_threshold=0.8, max_examples=1)
    assert strict["unchanged_f1"] == 4
    assert [entry["f1_delta"] for entry in strict["fixed_examples"]] == [1.0]
    assert [entry["f1_delta"] for entry in strict["regressed_examples"]] == [-1.0]


def _raw_row(title="Статья", **overrides):
    return {
        "title": title,
        "categories": "История",
        "summary": "Историческая справка об этой статье. " * 4,
        "question": "Какой город упомянут в статье?",
        "answer": "Париж",
        "batch_id": "3",
        **overrides,
    }


def test_split_keys_match_frozen_hash_rules():
    title = "  Петербург  "
    question = "  Какой это город?  "
    digest = hashlib.md5("петербург".encode()).hexdigest()
    row_hash = hashlib.md5("петербург\x1fкакой это город?".encode()).hexdigest()
    assert normalize_title(title) == "петербург"
    assert title_bucket(title) == title_bucket("ПЕТЕРБУРГ") == int(digest[:8], 16) % 100
    assert make_doc_id(title) == digest[:16]
    assert make_row_id(title, question) == row_hash[:16]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("title", None), ("title", "  "), ("title", 1),
        ("summary", " " + "а" * 79 + " "),
        ("question", " " + "а" * 11 + " "),
        ("answer", " 12 "), ("answer", None),
    ],
)
def test_clean_filter(field, invalid):
    record = _raw_row(summary=" а" + "а" * 79, question="а" * 12, answer="12а ")
    assert is_clean_record(record)
    assert not is_clean_record({**record, field: invalid})
    del record[field]
    assert not is_clean_record(record)


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _load_test_outputs(path, output_format):
    if output_format == "parquet":
        return load_splits_from_parquet(path)
    return {
        name: [json.loads(line) for line in (path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        for name in ("eval_test", "sft_train", "rag_corpus")
    }


@pytest.mark.parametrize("output_format", ["jsonl", "parquet"])
def test_build_splits_are_bounded_disjoint_and_order_independent(tmp_path, output_format):
    if output_format == "parquet":
        pytest.importorskip("pyarrow")

    titles = [f"Статья {index}" for index in range(300)]
    eval_titles = [title for title in titles if title_bucket(title) < 5][:5]
    train_titles = [title for title in titles if title_bucket(title) >= 5][:8]
    for_file_a = [_raw_row(title) for title in eval_titles + train_titles]
    for_file_a[len(eval_titles)]["batch_id"] = "batch3"
    for_file_b = [
        _raw_row(title, question="Когда был основан этот город?", answer="1147")
        for title in eval_titles + train_titles
    ]
    for_file_b.extend([
        _raw_row(" " + train_titles[0].upper(), question="  КАКОЙ ГОРОД УПОМЯНУТ В СТАТЬЕ?  ",
                 batch_id="batch10", answer="Дубликат"),
        _raw_row(train_titles[1], question="Допустим ли короткий ответ?", answer=" "),
    ])
    first = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, rows in zip(first, (for_file_a, for_file_b), strict=True):
        _write_jsonl(path, rows)
    shuffled = first[1].read_text(encoding="utf-8").splitlines() + first[0].read_text(encoding="utf-8").splitlines()
    random.Random(7).shuffle(shuffled)
    second = [tmp_path / "new_b.json", tmp_path / "new_a.json"]
    for path, lines in zip(second, (shuffled[::2], shuffled[1::2]), strict=True):
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    options = dict(eval_size=4, train_size=25, rag_corpus_size=7, seed=42)
    if output_format != "parquet":
        options["output_format"] = output_format
    outputs, stats = [], []
    for index, paths in enumerate((first, first, second)):
        output = tmp_path / f"out{index}"
        stats.append(build_splits_from_jsonl_paths(paths, output, **options))
        assert json.loads((output / "split_stats.json").read_text()) == stats[-1]
        outputs.append(_load_test_outputs(output, output_format))

    assert outputs[0] == outputs[1] == outputs[2]
    assert stats[0] == stats[1] == stats[2] == {
        "seed": 42, "raw_rows": 28, "clean_rows": 27, "eval_test": 4, "sft_train": 16, "rag_corpus": 7,
    }
    test, train, corpus = (outputs[0][name] for name in ("eval_test", "sft_train", "rag_corpus"))
    assert tuple(test[0]) == tuple(train[0]) == ("id", "title", "question", "answer", "summary", "batch_id")
    assert tuple(corpus[0]) == ("doc_id", "title", "categories", "summary")
    test_titles = {normalize_title(row["title"]) for row in test}
    assert len(test_titles) == len(test)
    assert test_titles.isdisjoint(normalize_title(row["title"]) for row in train)
    assert test_titles.issubset(normalize_title(row["title"]) for row in corpus)
    assert all(row["id"] == make_row_id(row["title"], row["question"]) for row in test + train)
    assert all(row["doc_id"] == make_doc_id(row["title"]) for row in corpus)
    assert Counter(normalize_title(row["title"]) for row in train) == dict.fromkeys(
        map(normalize_title, train_titles), 2
    )
    assert all(row["answer"] != "Дубликат" for row in train)
    assert any(row["batch_id"] == "batch3" and row["answer"] == "Париж" for row in train)
    verify_zero_leakage(train, test, corpus)
    with pytest.raises(ValueError, match="overlap"):
        verify_zero_leakage(test, test, corpus)
    with pytest.raises(ValueError, match="missing"):
        verify_zero_leakage(train, test, [])
    with pytest.raises(ValueError, match="Duplicate evaluation"):
        verify_zero_leakage(train, test + test, corpus)

    bounded = tmp_path / "bounded"
    build_splits_from_jsonl_paths(second, bounded, **{**options, "train_size": 3})
    expected = sorted(
        train,
        key=lambda row: hashlib.md5(
            f"42:{normalize_title(row['title'])}\x1f{row['question'].strip().lower()}".encode()
        ).hexdigest(),
    )[:3]
    assert _load_test_outputs(bounded, output_format)["sft_train"] == expected


def test_retrieval_recall():
    retrieved = [
        [{"title": "  оРЁл "}],
        [{"title": "Москва"}, {"title": "Тула"}, {"title": " ТвЕрЬ "}],
        [],
    ]
    assert compute_retrieval_recall(["ОРЁЛ", "тверь", "Казань"], retrieved) == pytest.approx(
        {"recall@1": 1 / 3, "recall@3": 2 / 3}
    )
    assert compute_retrieval_recall([], []) == {"recall@1": 0.0, "recall@3": 0.0}


def test_rag_messages_cap_each_summary():
    long, short = "а" * 898 + " " + "б" * 100, "Короткий фрагмент."
    messages = build_rag_messages("Какой это город?", [
        {"title": "Орёл", "summary": long},
        {"title": "Москва", "summary": short},
        {"title": "Тверь", "summary": "в" * 901},
    ])
    content = messages[-1]["content"]
    assert f"[1] Орёл\n{'а' * 898}…\n\n[2] Москва\n{short}" in content
    assert f"[3] Тверь\n{'в' * 899}…\n\nВопрос: Какой это город?" in content


def test_prepare_sft_messages_closed_book():
    rows = [{"question": "Какой город?", "answer": "Орёл"}]
    assert prepare_sft_messages(rows, LoRATrainConfig(raft_ratio=0.0)) == ([
        {"messages": build_base_messages("Какой город?"), "answer": "Орёл", "is_raft": False},
    ], 0)


def test_prepare_sft_messages_deterministic_mix():
    rows = [
        _raw_row(title, question=f"Вопрос {index}?", summary=f"Фрагмент {index}.")
        for index, title in enumerate(["Орёл", " ОРЁЛ ", "Москва", "Тверь", "Казань", "Тула"] * 3)
    ]
    config = LoRATrainConfig(raft_ratio=0.5, raft_num_distractors=2, seed=42)

    items, filtered = prepare_sft_messages(rows, config)
    assert (items, filtered) == prepare_sft_messages(rows, config)
    assert filtered == 0
    assert {item["is_raft"] for item in items} == {False, True}
    documents = {(row["title"], row["summary"]) for row in rows}
    for row, item in zip(rows, items, strict=True):
        assert item["answer"] == row["answer"]
        if not item["is_raft"]:
            assert item["messages"] == build_base_messages(row["question"])
            continue
        content = item["messages"][-1]["content"]
        passages, question = content.removeprefix("Фрагменты Википедии:\n").split("\n\nВопрос: ")
        assert question == row["question"]
        contexts = [
            tuple(passage.split("] ", 1)[1].split("\n", 1))
            for passage in passages.split("\n\n")
        ]
        assert (row["title"], row["summary"]) in contexts
        assert set(contexts) <= documents
        assert len(contexts) == len({normalize_title(title) for title, _ in contexts}) == 3


def test_prepare_sft_messages_filters_generation_error():
    rows = [
        _raw_row("Орёл"),
        _raw_row("Москва"),
        _raw_row("Тула", question="prefix Generation_Error suffix"),
        _raw_row("Казань", answer="generation_ERROR"),
    ]
    config = LoRATrainConfig(raft_ratio=1.0, filter_generation_error=True)
    items, filtered = prepare_sft_messages(rows, config)
    assert filtered == 2
    assert len(items) == 2
    for item in items:
        content = item["messages"][-1]["content"]
        assert "Орёл" in content and "Москва" in content
        assert "Тула" not in content and "Казань" not in content


@pytest.mark.parametrize("raft", [False, True])
def test_sft_masks_prompt_and_preserves_assistant_when_truncated(raft):
    class Tokenizer:
        eos_token_id = 1

        @staticmethod
        def apply_chat_template(messages, *, tokenize, add_generation_prompt):
            assert not tokenize
            prompt = f"[system]{messages[0]['content']}[user]{messages[1]['content']}[assistant]"
            return prompt if add_generation_prompt else prompt + messages[2]["content"] + "§\n"

        def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
            assert not add_special_tokens and return_offsets_mapping
            return {
                "input_ids": [1 if char == "§" else ord(char) for char in text],
                "offset_mapping": [(index, index + 1) for index in range(len(text))],
            }

    tokenizer = Tokenizer()
    contexts = [
        {"title": "Орёл", "summary": "Город на реке Оке."},
        {"title": "Москва", "summary": "Столица России."},
    ]
    question, long_question = "Какой город?", "Какой город?" * 40
    if raft:
        question = build_rag_messages(question, contexts)
        long_question = build_rag_messages(long_question, contexts)
    answer_ids = [ord(char) for char in "Орёл"] + [1]
    full = build_sft_example_tokens(tokenizer, question, "Орёл", 384)
    assert full["labels"] == [-100] * (len(full["input_ids"]) - 6) + answer_ids + [-100]
    truncated = build_sft_example_tokens(tokenizer, long_question, "Орёл", 9)
    assert truncated["labels"] == [-100] * 3 + answer_ids + [-100]
    assert len(truncated["input_ids"]) == len(truncated["labels"]) == len(truncated["attention_mask"]) == 9
    long_answer = build_sft_example_tokens(tokenizer, question, "Орёл" * 5, 5)
    assert long_answer["labels"] == [-100, *answer_ids[:3], tokenizer.eos_token_id]
    assert long_answer["input_ids"][-1] == tokenizer.eos_token_id


def test_training_resume_skips_incomplete_checkpoints(tmp_path):
    from automl_bigdata.llm.train_lora import _latest_checkpoint

    for step in (25, 100, 75, 5):
        directory = tmp_path / f"checkpoint-{step}"
        directory.mkdir()
        if step == 75:
            (directory / "trainer_state.json").write_text('{"global_step":')
        elif step in (25, 5):
            (directory / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    assert _latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-25")


@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("api", ["new", "old", "both", "neither"])
def test_training_arguments_sampling_compatibility(tmp_path, monkeypatch, grouped, api):
    import sys
    from types import SimpleNamespace

    from automl_bigdata.llm.train_lora import _create_trainer

    captured = {}

    class NewArguments:
        def __init__(self, train_sampling_strategy=None, **kwargs):
            captured.update(kwargs, train_sampling_strategy=train_sampling_strategy)

    class OldArguments:
        def __init__(self, group_by_length=None, **kwargs):
            captured.update(kwargs, group_by_length=group_by_length)

    class BothArguments:
        def __init__(self, train_sampling_strategy=None, group_by_length=None, **kwargs):
            captured.update(kwargs, train_sampling_strategy=train_sampling_strategy)
            assert group_by_length is None

    class NeitherArguments:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        TrainingArguments={"new": NewArguments, "old": OldArguments,
                           "both": BothArguments, "neither": NeitherArguments}[api],
        Trainer=lambda **kwargs: kwargs,
        DataCollatorForSeq2Seq=lambda *args, **kwargs: None,
    ))
    _create_trainer(LoRATrainConfig(group_by_length=grouped), tmp_path, None, None, [], None)
    if api in ("new", "both"):
        assert captured["train_sampling_strategy"] == ("group_by_length" if grouped else "random")
        assert "group_by_length" not in captured
    elif api == "old":
        assert captured["group_by_length"] is grouped
        assert "train_sampling_strategy" not in captured
    else:
        assert "group_by_length" not in captured and "train_sampling_strategy" not in captured


@pytest.mark.parametrize("field,value", [
    ("model_name", "another-model"),
    ("max_train_samples", 1),
    ("max_seq_length", 128),
    ("raft_ratio", 0.5),
    ("raft_num_distractors", 2),
    ("filter_generation_error", True),
    ("missing", None),
    ("config", None),
    (None, None),
])
def test_training_reuse_checks_config(tmp_path, monkeypatch, field, value):
    from dataclasses import asdict

    from automl_bigdata.llm import evaluate

    config = LoRATrainConfig()
    logged_config = asdict(config)
    if field == "missing":
        del logged_config["raft_ratio"]
    elif field == "config":
        logged_config = None
    elif field is not None:
        logged_config[field] = value
    (tmp_path / "training_log.json").write_text(json.dumps({"config": logged_config}))
    adapter = tmp_path / "lora_adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").touch()
    (adapter / "adapter_model.safetensors").touch()
    monkeypatch.setattr(evaluate, "train_lora", lambda *args, **kwargs: pytest.fail("Unexpected training"))

    def run():
        evaluate._run_model_stages(
            {"train"}, tmp_path, adapter, config, [], [], {}, None, 1, 1, 0, None, "model"
        )

    if field is None:
        run()
    else:
        with pytest.raises(ValueError, match="training configuration"):
            run()


@pytest.mark.parametrize("has_training_log", [True, False])
def test_plot_smoke(tmp_path, caplog, has_training_log):
    pytest.importorskip("matplotlib")
    from automl_bigdata.llm.plots import generate_plots

    variants = {
        name: {
            "exact_match": 0.2 + 0.1 * index,
            "token_f1": 0.3 + 0.1 * index,
            "rouge_l": 0.25 + 0.1 * index,
            "p50_latency_ms": 100 + 20 * index,
        }
        for index, name in enumerate(("base", "rag", "lora", "lora_rag"))
    }
    regression = {
        name: {
            "both_right_em": 10,
            "base_wrong_variant_right_em": 6,
            "base_right_variant_wrong_em": 3,
            "both_wrong_em": 12,
        }
        for name in ("rag", "lora", "lora_rag")
    }
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"variants": variants, "regression": regression}))
    training_log = tmp_path / "training_log.json"
    if has_training_log:
        training_log.write_text(json.dumps({"loss_history": [
            {"step": 25, "loss": 2.2}, {"step": 50, "loss": 1.8},
        ]}))
    generated = generate_plots(metrics, training_log, tmp_path)
    expected = {
        "metrics_comparison.png", "latency_vs_quality.png", "error_regression_breakdown.png",
    }
    if has_training_log:
        expected.add("lora_training_loss.png")
    else:
        assert "Skipping lora_training_loss.png" in caplog.text
        assert not (tmp_path / "lora_training_loss.png").exists()
    assert {path.name for path in generated} == expected
    for path in generated:
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 1024
        assert b"pHYs\x00\x00.\x23\x00\x00.\x23\x01" in data


@pytest.fixture
def experiment_splits(tmp_path):
    pytest.importorskip("pyarrow")
    from automl_bigdata.llm.splits import write_parquet

    row = {"id": "1", "title": "Орёл", "question": "Какой это город?", "answer": "Орёл"}
    splits = tmp_path / "splits"
    splits.mkdir()
    write_parquet(splits / "eval_test.parquet", [row])
    write_parquet(splits / "sft_train.parquet", [{**row, "id": "2", "title": "Москва"}])
    write_parquet(splits / "rag_corpus.parquet", [{"doc_id": "a", "title": "Орёл", "summary": "Город."}])
    return splits, row


def test_evaluation_rejects_leaked_prebuilt_splits(tmp_path, experiment_splits):
    from automl_bigdata.llm.evaluate import run_full_experiment
    from automl_bigdata.llm.splits import write_parquet

    splits, row = experiment_splits
    write_parquet(splits / "sft_train.parquet", [{**row, "title": "  ОРЁЛ "}])
    with pytest.raises(ValueError, match="Evaluation titles overlap training"):
        run_full_experiment(tmp_path, stages="splits")


@pytest.mark.parametrize("cached_ids", [["stale"], ["1", "1"]])
def test_evaluation_rejects_mismatched_cached_predictions(tmp_path, experiment_splits, cached_ids):
    from automl_bigdata.llm.evaluate import run_full_experiment
    from automl_bigdata.llm.splits import write_parquet

    _, row = experiment_splits
    write_parquet(tmp_path / "base_preds.parquet", [{**row, "id": value} for value in cached_ids])
    with pytest.raises(ValueError, match=r"base_preds.parquet.*clean output directory"):
        run_full_experiment(tmp_path, stages="base")


@pytest.mark.parametrize("field", ["question", "answer"])
def test_evaluation_rejects_changed_cached_row(tmp_path, experiment_splits, field):
    from automl_bigdata.llm.evaluate import run_full_experiment
    from automl_bigdata.llm.splits import write_parquet

    _, row = experiment_splits
    write_parquet(tmp_path / "base_preds.parquet", [{**row, field: "changed"}])
    with pytest.raises(ValueError, match=r"base_preds.parquet.*clean output directory"):
        run_full_experiment(tmp_path, stages="base")


def test_cached_predictions_follow_eval_row_order(tmp_path, experiment_splits):
    from automl_bigdata.llm.evaluate import _load_cached_predictions
    from automl_bigdata.llm.splits import write_parquet

    _, first = experiment_splits
    second = {**first, "id": "2", "question": "Другой вопрос?"}
    write_parquet(tmp_path / "rag_preds.parquet", [second, first])
    assert _load_cached_predictions(tmp_path, [first, second])["rag"] == [first, second]


def test_retrieval_timing_preserves_query_order_and_count(tmp_path, monkeypatch):
    from automl_bigdata.llm import evaluate

    searches = []

    class Retriever:
        def __init__(self, model_name):
            pass

        def build_index(self, corpus):
            pass

        def save(self, index_dir):
            index_dir.mkdir(exist_ok=True)

        def search(self, questions, *, top_k, batch_size=128):
            searches.append((questions, batch_size))
            return [[] for _ in questions]

    monkeypatch.setattr(evaluate, "WikiFaissRetriever", Retriever)
    monkeypatch.setattr(evaluate, "_clear_cuda_cache", lambda: None)
    times = iter([0, 1, 2, 2.03, 3, 3.01, 4, 4.02])
    monkeypatch.setattr(evaluate, "perf_counter", lambda: next(times))
    corpus = [{"doc_id": "1", "title": "a", "summary": "b"}]
    questions = ["first", "second", "third", "fourth"]
    _, timings = evaluate._retrieve(tmp_path, corpus, questions, 3, 3)
    assert timings["retrieval_latencies_ms"] == pytest.approx([30, 10, 20])
    assert timings["retrieval_p50_ms"] == pytest.approx(20)
    assert searches[-3:] == [([question], 1) for question in questions[:3]]
    saved = json.loads((tmp_path / "rag_retrieval.json").read_text())
    assert saved["timings"]["retrieval_latencies_ms"] == timings["retrieval_latencies_ms"]
    searches.clear()
    assert evaluate._retrieve(tmp_path, corpus, questions, 3, 3)[1] == timings
    assert not searches
    times = iter([0, 1, 2, 2.005])
    _, timings = evaluate._retrieve(tmp_path, corpus, questions, 3, 1)
    assert timings["retrieval_latencies_ms"] == pytest.approx([5])
    assert searches[-1] == (["first"], 1)


def test_retrieval_fingerprint_changes_with_model(tmp_path, monkeypatch):
    from automl_bigdata.llm import evaluate

    models = []

    class Retriever:
        def __init__(self, model_name):
            models.append(model_name)

        def build_index(self, corpus):
            pass

        def save(self, index_dir):
            index_dir.mkdir(exist_ok=True)
            (index_dir / "index.faiss").touch()
            (index_dir / "documents.json").touch()

        def search(self, questions, *, top_k):
            return [[] for _ in questions]

    monkeypatch.setattr(evaluate, "WikiFaissRetriever", Retriever)
    monkeypatch.setattr(evaluate, "_clear_cuda_cache", lambda: None)
    corpus = [{"doc_id": "1", "title": "a", "summary": "b"}]
    models_to_test = ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-base"]
    fingerprints = []
    for model in models_to_test:
        evaluate._retrieve(tmp_path, corpus, ["first"], 3, 0, retriever_model=model)
        cached = json.loads((tmp_path / "rag_retrieval.json").read_text())
        fingerprints.append(cached["fingerprint"])
    assert models == models_to_test
    assert fingerprints[0] != fingerprints[1]
    assert [fingerprint["retriever_model"] for fingerprint in fingerprints] == models_to_test


@pytest.mark.parametrize("variant", ["rag", "lora_rag"])
def test_rag_latency_percentiles_use_paired_queries(tmp_path, monkeypatch, variant):
    from automl_bigdata.llm import evaluate

    monkeypatch.setattr(evaluate, "_hardware_info", lambda: {})
    monkeypatch.setattr(evaluate, "write_parquet", lambda *args, **kwargs: None)
    rows = [
        {"id": str(index), "title": "a", "question": str(index), "answer": "a",
         "prediction": "a", "latency_ms": latency, "batched_avg_latency_ms": 10.0,
         "retrieved_titles": []}
        for index, latency in enumerate([10.0, 30.0, 20.0])
    ]
    timing = {"retrieval_latency_ms": 20.0, "retrieval_latencies_ms": [30.0, 10.0, 20.0]}
    scores = evaluate._aggregate(tmp_path, {}, {variant: rows}, timing)["variants"][variant]
    assert scores["generation_latency_ms"] == 20.0
    assert scores["retrieval_latency_ms"] == 20.0
    assert scores["avg_latency_ms"] == 40.0
    assert scores["p50_latency_ms"] == 40.0
    assert scores["p95_latency_ms"] == 40.0


def test_resumed_lora_rag_uses_adapter_when_lora_predictions_are_cached(
    tmp_path, monkeypatch, experiment_splits,
):
    from automl_bigdata.llm import evaluate
    from automl_bigdata.llm.splits import write_parquet

    _, row = experiment_splits
    write_parquet(tmp_path / "lora_preds.parquet", [{
        **row, "variant": "lora", "prediction": "Орёл", "latency_ms": 30.0,
        "batched_avg_latency_ms": 20.0, "retrieved_titles": [],
    }])
    events = []
    searches = []

    class Retriever:
        def __init__(self, model_name):
            pass

        def build_index(self, corpus):
            events.append("index")

        def save(self, index_dir):
            index_dir.mkdir(exist_ok=True)

        def search(self, questions, *, top_k, batch_size=128):
            searches.append((questions, batch_size))
            return [[{"title": "Орёл", "summary": "Город."}]]

    def load_model(model_name, adapter_dir):
        events.append(adapter_dir)
        saved = json.loads((tmp_path / "rag_retrieval.json").read_text())
        assert saved["contexts"][0][0]["title"] == row["title"]
        return object(), None

    monkeypatch.setattr(evaluate, "_load_inference", load_model)
    monkeypatch.setattr(evaluate, "_hardware_info", lambda: {"platform": "offline test"})
    monkeypatch.setattr(evaluate, "WikiFaissRetriever", Retriever)
    monkeypatch.setattr(evaluate, "_clear_cuda_cache", lambda: events.append("clear"))
    monkeypatch.setattr(evaluate, "generate_answers_batched", lambda *args, **kwargs: (["Орёл"], 10.0))
    monkeypatch.setattr(evaluate, "measure_single_query_latency", lambda *args, **kwargs: [15.0])
    metrics = evaluate.run_full_experiment(tmp_path, stages="base,lora,lora_rag")
    assert events == ["index", "clear", None, "clear", tmp_path / "lora_adapter"]
    assert searches == [([row["question"]], 128)] + [([row["question"]], 1)] * 4
    assert metrics["retrieval"]["lora_rag"] == {"recall@1": 1.0, "recall@3": 1.0}
    assert metrics["retrieval"]["retriever_model"] == "intfloat/multilingual-e5-small"
    assert metrics["retrieval"]["index_build_time_sec"] >= 0
    assert metrics["variants"]["lora"]["p50_latency_ms"] == 30.0
    rag = metrics["variants"]["lora_rag"]
    assert rag["generation_latency_ms"] == 15.0
    assert rag["retrieval_latency_ms"] == metrics["retrieval"]["retrieval_latency_ms"]
    assert rag["avg_latency_ms"] == rag["generation_latency_ms"] + rag["retrieval_latency_ms"]
    assert rag["p50_latency_ms"] == rag["p95_latency_ms"] == rag["avg_latency_ms"]
    assert metrics["splits"] == {"eval_test": 1, "sft_train": 1, "rag_corpus": 1}
    assert (tmp_path / "eval_predictions.parquet").is_file()

    events.clear()
    searches.clear()
    assert evaluate.run_full_experiment(tmp_path, stages="base,lora,lora_rag") == metrics
    assert not events and not searches

    model = "intfloat/multilingual-e5-base"
    metrics = evaluate.run_full_experiment(tmp_path, stages="lora_rag", retriever_model=model)
    assert events == ["index", "clear", "clear", tmp_path / "lora_adapter"]
    assert metrics["retrieval"]["retriever_model"] == model
    cached = evaluate._load_cached_predictions(tmp_path, [row], model)
    assert cached["lora_rag"][0]["retriever_model"] == model
