"""Frozen WikiOmnia data, cleaning, and storage contract."""

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

HF_DATASET_REPO = "RussianNLP/wikiomnia"
HF_DATASET_CONFIG = "wikiomnia_ruT5_raw_train"
HF_BASE_RESOLVE_URL = (
    "https://huggingface.co/datasets/RussianNLP/wikiomnia/resolve/main"
)
MIN_RAW_DATASET_BYTES = 10_000_000_000
WIKIOMNIA_BATCH_NUMBERS = tuple(range(3, 21))
WIKIOMNIA_BATCH_IDS = tuple(f"batch{i}" for i in WIKIOMNIA_BATCH_NUMBERS)


@dataclass(frozen=True)
class WikiOmniaFile:
    batch_id: str
    repo_path: str
    filename: str
    size_bytes: int


def _wikiomnia_file(batch_id: str, size_bytes: int) -> WikiOmniaFile:
    filename = f"{HF_DATASET_CONFIG}_{batch_id}.json"
    return WikiOmniaFile(
        batch_id=batch_id,
        repo_path=f"dummy/{HF_DATASET_CONFIG}/{filename}",
        filename=filename,
        size_bytes=size_bytes,
    )


_WIKIOMNIA_BATCH_SIZES = (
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

WIKIOMNIA_FILES = tuple(
    _wikiomnia_file(batch_id, size_bytes)
    for batch_id, size_bytes in zip(
        WIKIOMNIA_BATCH_IDS, _WIKIOMNIA_BATCH_SIZES, strict=True
    )
)
WIKIOMNIA_TOTAL_BYTES = sum(file.size_bytes for file in WIKIOMNIA_FILES)


def hf_resolve_url(repo_path: str) -> str:
    return f"{HF_BASE_RESOLVE_URL}/{repo_path.lstrip('/')}"


S3_RAW_PREFIX = "raw/wikiomnia/"
S3_CLEAN_PARQUET_PREFIX = "processed/wikiomnia_clean.parquet/"
S3_RAG_CORPUS_KEY = "processed/splits/rag_corpus.parquet"
S3_SFT_TRAIN_KEY = "processed/splits/sft_train.parquet"
S3_EVAL_TEST_KEY = "processed/splits/eval_test.parquet"
S3_QWEN_ARTIFACTS_PREFIX = "artifacts/qwen_experiment/"


def _s3_uri(scheme: str, bucket: str, key_or_prefix: str) -> str:
    bucket = bucket.strip().strip("/")
    if (
        not bucket
        or "/" in bucket
        or ":" in bucket
        or any(character.isspace() for character in bucket)
    ):
        raise ValueError("Expected a bare S3 bucket name")
    return f"{scheme}://{bucket}/{key_or_prefix.lstrip('/')}"


def s3a_uri(bucket: str, key_or_prefix: str) -> str:
    return _s3_uri("s3a", bucket, key_or_prefix)


def s3_uri(bucket: str, key_or_prefix: str) -> str:
    return _s3_uri("s3", bucket, key_or_prefix)


def build_s3_layout(bucket: str) -> dict[str, str]:
    """Return the Spark URI for each shared storage location."""
    return {
        "raw": s3a_uri(bucket, S3_RAW_PREFIX),
        "clean_parquet": s3a_uri(bucket, S3_CLEAN_PARQUET_PREFIX),
        "rag_corpus": s3a_uri(bucket, S3_RAG_CORPUS_KEY),
        "sft_train": s3a_uri(bucket, S3_SFT_TRAIN_KEY),
        "eval_test": s3a_uri(bucket, S3_EVAL_TEST_KEY),
        "qwen_artifacts": s3a_uri(bucket, S3_QWEN_ARTIFACTS_PREFIX),
    }


RAW_COLUMNS = ("title", "categories", "summary", "question", "answer", "batch_id")
CLEAN_COLUMNS = (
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
RAG_CORPUS_COLUMNS = ("doc_id", "title", "categories", "summary")
SFT_TRAIN_COLUMNS = ("id", "title", "question", "answer", "summary", "batch_id")
EVAL_TEST_COLUMNS = SFT_TRAIN_COLUMNS

MIN_SUMMARY_LEN = 80
MIN_QUESTION_LEN = 12
MIN_ANSWER_LEN = 3
EVAL_BUCKET_UPPER_EXCLUSIVE = 5
SFT_TRAIN_SIZE = 25_000
EVAL_TEST_SIZE = 500
RAG_CORPUS_MAX_SIZE = 100_000
SPLIT_SEED = 42


def normalize_text(value: str | None) -> str:
    return value.strip().lower() if value is not None else ""


def normalize_title(title: str | None) -> str:
    return normalize_text(title)


def _title_digest(title: str) -> str:
    return hashlib.md5(normalize_title(title).encode("utf-8")).hexdigest()


def title_bucket(title: str) -> int:
    return int(_title_digest(title)[:8], 16) % 100


def make_doc_id(title: str) -> str:
    return _title_digest(title)[:16]


def dedup_key(title: str, question: str) -> tuple[str, str]:
    return normalize_title(title), normalize_text(question)


def make_qa_id(title: str, question: str) -> str:
    key = "\x1f".join(dedup_key(title, question)).encode("utf-8")
    return hashlib.md5(key).hexdigest()[:16]


def is_clean_record(record: Mapping[str, Any]) -> bool:
    minimum_lengths = (
        ("title", 1),
        ("summary", MIN_SUMMARY_LEN),
        ("question", MIN_QUESTION_LEN),
        ("answer", MIN_ANSWER_LEN),
    )
    for field, minimum_length in minimum_lengths:
        value = record.get(field)
        if not isinstance(value, str) or len(value.strip()) < minimum_length:
            return False
    return True


def is_eval_title(title: str) -> bool:
    return title_bucket(title) < EVAL_BUCKET_UPPER_EXCLUSIVE


def assert_zero_title_leakage(
    train_titles: Iterable[str], eval_titles: Iterable[str]
) -> None:
    train = {normalize_title(title) for title in train_titles}
    evaluation = {normalize_title(title) for title in eval_titles}
    if overlap := train & evaluation:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Title leakage between train and eval: {sample!r}")
