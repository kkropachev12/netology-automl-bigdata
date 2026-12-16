from dataclasses import FrozenInstanceError

import pytest

from automl_bigdata import contract


def test_wikiomnia_inventory():
    batch_numbers = tuple(range(3, 21))
    batch_ids = tuple(f"batch{number}" for number in batch_numbers)
    assert contract.WIKIOMNIA_BATCH_NUMBERS == batch_numbers
    assert contract.WIKIOMNIA_BATCH_IDS == batch_ids
    assert len(contract.WIKIOMNIA_FILES) == 18
    assert tuple(file.batch_id for file in contract.WIKIOMNIA_FILES) == batch_ids
    assert tuple(file.size_bytes for file in contract.WIKIOMNIA_FILES) == (
        628_479_392,
        585_764_425,
        568_495_456,
        1_047_652_428,
        1_001_988_909,
        1_003_385_470,
        1_011_477_034,
        907_969_183,
        561_105_782,
        519_844_253,
        817_224_196,
        628_919_326,
        556_433_806,
        827_928_948,
        930_669_753,
        1_025_978_044,
        1_033_798_435,
        977_217_496,
    )
    assert contract.WIKIOMNIA_TOTAL_BYTES == 14_634_332_336
    assert contract.MIN_RAW_DATASET_BYTES == 10_000_000_000
    assert contract.WIKIOMNIA_TOTAL_BYTES >= contract.MIN_RAW_DATASET_BYTES


def test_inventory_entries_are_frozen():
    file = contract.WIKIOMNIA_FILES[0]
    assert isinstance(file, contract.WikiOmniaFile)
    with pytest.raises(FrozenInstanceError):
        file.size_bytes = 0


def test_wikiomnia_paths_and_resolve_urls():
    assert contract.HF_DATASET_REPO == "RussianNLP/wikiomnia"
    assert contract.HF_DATASET_CONFIG == "wikiomnia_ruT5_raw_train"
    base_url = "https://huggingface.co/datasets/RussianNLP/wikiomnia/resolve/main"
    assert contract.HF_BASE_RESOLVE_URL == base_url
    for file in contract.WIKIOMNIA_FILES:
        filename = f"wikiomnia_ruT5_raw_train_{file.batch_id}.json"
        repo_path = f"dummy/wikiomnia_ruT5_raw_train/{filename}"
        assert file.filename == filename
        assert file.repo_path == repo_path
        assert contract.hf_resolve_url(file.repo_path) == f"{base_url}/{repo_path}"


def test_normalization_and_dedup_key():
    assert contract.normalize_title(None) == ""
    assert contract.normalize_text(None) == ""
    assert contract.normalize_title(" \t ") == ""
    assert contract.normalize_text("  Где  Москва? \n") == "где  москва?"
    assert contract.dedup_key("  МоСКВА \t", " ГДЕ находится Москва?  ") == (
        "москва",
        "где находится москва?",
    )


@pytest.mark.parametrize("title", ["Москва", "  МОСКВА\t", "\nмоСкВа  "])
def test_title_bucket_and_doc_id_use_normalized_titles(title):
    assert contract.title_bucket(title) == 7
    assert contract.make_doc_id(title) == "fb849d9367327cf2"


def test_title_bucket_range():
    titles = ["", "Санкт-Петербург", *(f"Статья {n}" for n in range(100))]
    assert all(0 <= contract.title_bucket(title) < 100 for title in titles)


def test_qa_id_uses_normalized_title_and_question():
    expected = "95d6e5e7924eb50f"
    assert contract.make_qa_id("Москва", "Где находится Москва?") == expected
    assert contract.make_qa_id("  МОСКВА ", " ГДЕ находится МОСКВА? ") == expected
    assert contract.make_qa_id("Москва", "Какая столица России?") != expected
    assert contract.make_qa_id("Сочи", "Где находится Москва?") != expected


def test_split_sizes_and_exclusive_eval_boundary():
    assert contract.EVAL_BUCKET_UPPER_EXCLUSIVE == 5
    assert contract.SFT_TRAIN_SIZE == 25_000
    assert contract.EVAL_TEST_SIZE == 500
    assert contract.RAG_CORPUS_MAX_SIZE == 100_000
    assert contract.SPLIT_SEED == 42
    assert contract.title_bucket("150") == 4
    assert contract.is_eval_title("150")
    assert contract.title_bucket("2") == 5
    assert not contract.is_eval_title("2")


@pytest.fixture
def clean_record():
    return {
        "title": "Москва",
        "summary": "я" * 80,
        "question": "г" * 12,
        "answer": "да!",
    }


def test_clean_record_accepts_exact_trimmed_minimum_lengths(clean_record):
    assert contract.is_clean_record(clean_record)
    padded = {field: f" \t{value}\n " for field, value in clean_record.items()}
    assert contract.is_clean_record(padded)


@pytest.mark.parametrize(
    ("field", "length"), [("summary", 79), ("question", 11), ("answer", 2)]
)
def test_clean_record_rejects_short_trimmed_fields(clean_record, field, length):
    clean_record[field] = f"  {'я' * length}  "
    assert not contract.is_clean_record(clean_record)


def test_clean_record_checks_length_before_lowercasing(clean_record):
    clean_record["answer"] = "İİ"
    assert not contract.is_clean_record(clean_record)


@pytest.mark.parametrize("field", ["title", "summary", "question", "answer"])
@pytest.mark.parametrize("value", [None, "", " \t\n", 123])
def test_clean_record_rejects_missing_text_values(clean_record, field, value):
    clean_record[field] = value
    assert not contract.is_clean_record(clean_record)


@pytest.mark.parametrize("field", ["title", "summary", "question", "answer"])
def test_clean_record_rejects_absent_fields(clean_record, field):
    del clean_record[field]
    assert not contract.is_clean_record(clean_record)


def test_assert_zero_title_leakage_accepts_disjoint_iterables():
    contract.assert_zero_title_leakage(iter(["  Москва ", "Тверь"]), iter(["Казань"]))


def test_assert_zero_title_leakage_reports_normalized_overlaps():
    with pytest.raises(ValueError, match="казань.*москва"):
        contract.assert_zero_title_leakage(
            ["КАЗАНЬ", "Москва", "Тверь"],
            ["  моСкВа\t", "казань "],
        )


def test_schema_column_order():
    assert contract.RAW_COLUMNS == (
        "title",
        "categories",
        "summary",
        "question",
        "answer",
        "batch_id",
    )
    assert contract.CLEAN_COLUMNS == (
        "id",
        "doc_id",
        "title",
        "norm_title",
        "categories",
        "summary",
        "question",
        "answer",
        "batch_id",
    )
    assert contract.RAG_CORPUS_COLUMNS == ("doc_id", "title", "categories", "summary")
    assert contract.SFT_TRAIN_COLUMNS == (
        "id",
        "title",
        "question",
        "answer",
        "summary",
        "batch_id",
    )
    assert contract.EVAL_TEST_COLUMNS == (
        "id",
        "title",
        "question",
        "answer",
        "summary",
        "batch_id",
    )


def test_s3_uri_helpers_handle_peripheral_slashes():
    assert contract.s3a_uri("/wiki-bucket//", "/raw/wikiomnia/") == (
        "s3a://wiki-bucket/raw/wikiomnia/"
    )
    assert contract.s3_uri(" wiki-bucket/ ", "//processed/file.parquet") == (
        "s3://wiki-bucket/processed/file.parquet"
    )


@pytest.mark.parametrize(
    "bucket", ["", "/", "s3a://wiki-bucket", "bucket/prefix", "a b"]
)
@pytest.mark.parametrize("uri", [contract.s3a_uri, contract.s3_uri])
def test_s3_uri_helpers_validate_bare_bucket_names(bucket, uri):
    with pytest.raises(ValueError, match="bare S3 bucket name"):
        uri(bucket, "raw/wikiomnia/")


def test_build_s3_layout_matches_storage_contract():
    assert contract.build_s3_layout("/wiki-bucket/") == {
        "raw": "s3a://wiki-bucket/raw/wikiomnia/",
        "clean_parquet": "s3a://wiki-bucket/processed/wikiomnia_clean.parquet/",
        "rag_corpus": "s3a://wiki-bucket/processed/splits/rag_corpus.parquet",
        "sft_train": "s3a://wiki-bucket/processed/splits/sft_train.parquet",
        "eval_test": "s3a://wiki-bucket/processed/splits/eval_test.parquet",
        "qwen_artifacts": "s3a://wiki-bucket/artifacts/qwen_experiment/",
    }
    with pytest.raises(ValueError, match="bare S3 bucket name"):
        contract.build_s3_layout("s3a://wiki-bucket")
