"""Pure helpers and distributed transformations for the WikiOmnia contract."""

from __future__ import annotations

import ast
import hashlib
from functools import reduce
from operator import and_

try:
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType
except ModuleNotFoundError as exc:
    if exc.name != "pyspark":
        raise
    F = None

try:
    import automl_bigdata.contract as shared_contract
except ModuleNotFoundError as exc:
    if exc.name not in {"automl_bigdata", "automl_bigdata.contract"}:
        raise
    shared_contract = None

RAW_FIELDS = getattr(shared_contract, "RAW_COLUMNS", (
    "title", "categories", "summary", "question", "answer", "batch_id",
))
MIN_LENGTHS = {
    "summary": getattr(shared_contract, "MIN_SUMMARY_LEN", 80),
    "question": getattr(shared_contract, "MIN_QUESTION_LEN", 12),
    "answer": getattr(shared_contract, "MIN_ANSWER_LEN", 3),
}
QA_COLUMNS = getattr(shared_contract, "SFT_TRAIN_COLUMNS", (
    "id", "title", "question", "answer", "summary", "batch_id",
))
CLEAN_COLUMNS = getattr(shared_contract, "CLEAN_COLUMNS", (
    "id", "doc_id", "title", "norm_title", "categories", "summary", "question", "answer",
    "batch_id",
))
RAG_COLUMNS = getattr(
    shared_contract, "RAG_CORPUS_COLUMNS", ("doc_id", "title", "categories", "summary"),
)
RAW_SCHEMA = StructType([StructField(field, StringType()) for field in RAW_FIELDS]) if F else None
CODECS = ("none", "snappy", "zstd")
SFT_TRAIN_SIZE = getattr(shared_contract, "SFT_TRAIN_SIZE", 25_000)
EVAL_TEST_SIZE = getattr(shared_contract, "EVAL_TEST_SIZE", 500)
RAG_CORPUS_MAX_SIZE = getattr(shared_contract, "RAG_CORPUS_MAX_SIZE", 100_000)
SEED = getattr(shared_contract, "SPLIT_SEED", 42)
EVAL_BUCKET_LIMIT = getattr(shared_contract, "EVAL_BUCKET_UPPER_EXCLUSIVE", 5)
SEPARATOR = "\x1f"
CATEGORY_PREFIX = "Категория:"
# Python str.strip whitespace, including NBSP and the four ASCII information separators.
TRIM_PATTERN = (
    r"^[\x09-\x0d\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+"
    r"|[\x09-\x0d\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+\z"
)
# Unicode Final_Sigma uses Case_Ignorable, including the listed word-break punctuation.
_CASE_IGNORABLE = (
    r"[\p{Mn}\p{Me}\p{Cf}\p{Lm}\p{Sk}'.:\u00b7\u0387\u055f\u05f4\u2018\u2019"
    r"\u2024\u2027\ufe13\ufe52\ufe55\uff07\uff0e\uff1a]"
)
_CASED = rf"(?!{_CASE_IGNORABLE})[\p{{javaLowerCase}}\p{{javaUpperCase}}\p{{Lt}}]"
_FINAL_SIGMA = rf"({_CASED}{_CASE_IGNORABLE}*)Σ(?!{_CASE_IGNORABLE}*{_CASED})"
HISTOGRAM_EDGES = {
    "summary": (0, 80, 250, 500, 1000, 2000, 4000),
    "question": (0, 12, 25, 50, 75, 100, 150),
    "answer": (0, 3, 10, 25, 50, 100, 200),
}


def parse_categories_str(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        values = ast.literal_eval(raw.strip())
    except (ValueError, SyntaxError, RecursionError):
        return []
    if not isinstance(values, list):
        return []
    categories = []
    for value in values:
        if isinstance(value, str):
            name = value.strip()
            if name.startswith(CATEGORY_PREFIX):
                name = name[len(CATEGORY_PREFIX):].strip()
            if name:
                categories.append(name)
    return categories


def normalize_title(title: str | None) -> str:
    return title.strip().lower() if title is not None else ""


def _md5(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()


def title_bucket(title: str) -> int:
    return int(_md5(normalize_title(title))[:8], 16) % 100


def make_doc_id(title: str) -> str:
    return _md5(normalize_title(title))[:16]


def make_qa_id(title: str, question: str) -> str:
    key = SEPARATOR.join((normalize_title(title), normalize_title(question)))
    return _md5(key)[:16]


def is_clean_record(record: dict) -> bool:
    return all(
        isinstance(record.get(field), str)
        and len(record[field].strip()) >= minimum
        for field, minimum in {"title": 1, **MIN_LENGTHS}.items()
    )


normalize_title = getattr(shared_contract, "normalize_title", normalize_title)
title_bucket = getattr(shared_contract, "title_bucket", title_bucket)
make_doc_id = getattr(shared_contract, "make_doc_id", make_doc_id)
make_qa_id = getattr(shared_contract, "make_qa_id", make_qa_id)
is_clean_record = getattr(shared_contract, "is_clean_record", is_clean_record)


def compute_compression_summary(measurements: dict) -> dict:
    baseline = measurements["none"]["size_bytes"]
    return {
        codec: {
            **values,
            "size_mb": values["size_bytes"] / 1_000_000,
            "size_reduction_pct": (
                100 * (1 - values["size_bytes"] / baseline) if baseline else None
            ),
        }
        for codec, values in measurements.items()
    }


def compute_cache_speedup(no_cache_seconds, cached_seconds) -> dict:
    no_cache_total = sum(no_cache_seconds)
    cached_total = sum(cached_seconds)
    return {
        "no_cache_seconds": list(no_cache_seconds),
        "cached_seconds": list(cached_seconds),
        "no_cache_total_seconds": no_cache_total,
        "cached_total_seconds": cached_total,
        "speedup": no_cache_total / cached_total if cached_total else None,
    }


def _trimmed(column):
    return F.regexp_replace(column, TRIM_PATTERN, "")


def _lower(column):
    value = F.col(column) if isinstance(column, str) else column
    # Apply the contract's final-sigma rule ahead of JVM lowercasing.
    sigma_fixed = F.regexp_replace(value, _FINAL_SIGMA, "$1ς")
    return F.lower(F.when(value.contains("Σ"), F.translate(sigma_fixed, "Σ", "σ")).otherwise(value))


def _trim_and_filter(raw):
    trimmed = raw.select(*(_trimmed(field).alias(field) for field in RAW_FIELDS))
    nonempty = reduce(and_, (F.length(name) > 0 for name in ("title", *MIN_LENGTHS)))
    valid = nonempty & reduce(
        and_, (F.length(name) >= size for name, size in MIN_LENGTHS.items()),
    )
    counts = trimmed.agg(
        F.count("*").alias("raw_rows"),
        F.count(F.when(nonempty, 1)).alias("non_null_rows"),
        F.count(F.when(valid, 1)).alias("filtered_rows"),
    ).first().asDict()
    return trimmed.where(valid), counts


def clean_and_deduplicate(raw):
    valid, counts = _trim_and_filter(raw)
    normalized = valid.select(
        "*", _lower("title").alias("norm_title"),
        _lower("question").alias("norm_question"),
    )
    selected = _one_per_group(
        normalized, ("norm_title", "norm_question"),
        ("batch_id", "title", "question", "summary", "answer", "categories"),
    )
    key = F.concat_ws(SEPARATOR, "norm_title", "norm_question")
    cleaned = selected.withColumns({
        "id": F.substring(F.md5(key), 1, 16),
        "doc_id": F.substring(F.md5("norm_title"), 1, 16),
    })
    return cleaned.select(*CLEAN_COLUMNS), counts


def _title_bucket(column):
    prefix = F.substring(F.md5(column), 1, 8)
    return F.pmod(F.conv(prefix, 16, 10).cast("long"), F.lit(100))


def _sample(df, size, seed, *key_columns):
    return df.orderBy(F.xxhash64(F.lit(seed), *key_columns), *key_columns).limit(size)


def _sample_by_key(df, size, seed, key, *order_columns):
    # Spark resolves the ordering expressions from df and prunes the row payload.
    selected_keys = _sample(df.select(key), size, seed, *(order_columns or (key,)))
    return df.join(F.broadcast(selected_keys), on=key, how="inner")


def _one_per_group(df, keys, fields):
    grouped = df.groupBy(*keys).agg(F.min(F.struct(*fields)).alias("row"))
    return grouped.select(*keys, "row.*")


def _build_rag(clean, evaluation, size, seed):
    eval_articles = evaluation.select(*RAG_COLUMNS)
    candidates = clean.select(*RAG_COLUMNS).join(
        F.broadcast(eval_articles.select("doc_id")), on="doc_id", how="left_anti",
    )
    extras = _one_per_group(candidates, ("doc_id",), ("title", "categories", "summary"))
    return eval_articles.unionByName(_sample_by_key(extras, size, seed, "doc_id"))


def build_zero_leakage_splits(
    clean, sft_train_size=SFT_TRAIN_SIZE, eval_test_size=EVAL_TEST_SIZE,
    rag_corpus_max_size=RAG_CORPUS_MAX_SIZE, seed=SEED,
):
    with_keys = clean.withColumns({
        "title_bucket": _title_bucket("norm_title"), "norm_question": _lower("question"),
    })
    priority = F.xxhash64(F.lit(seed), "norm_title", "norm_question")
    eval_candidates = with_keys.where(F.col("title_bucket") < EVAL_BUCKET_LIMIT)
    eval_candidates = eval_candidates.withColumn("priority", priority)
    eval_by_title = _one_per_group(
        eval_candidates, ("norm_title",),
        ("priority", "norm_question", *QA_COLUMNS, "doc_id", "categories"),
    )
    evaluation = _sample(eval_by_title, eval_test_size, seed, "norm_title")
    train = _sample_by_key(
        with_keys.where(F.col("title_bucket") >= EVAL_BUCKET_LIMIT),
        sft_train_size, seed, "id", "norm_title", "norm_question",
    )
    rag = _build_rag(clean, evaluation, rag_corpus_max_size - eval_test_size, seed)
    return {
        "sft_train": train.select(*QA_COLUMNS),
        "eval_test": evaluation.select(*QA_COLUMNS),
        "rag_corpus": rag.select(*RAG_COLUMNS),
    }


def _split_titles(frame):
    return frame.select(_lower(_trimmed("title")).alias("norm_title"))


def split_rag_counts(rag, evaluation):
    eval_titles = evaluation.select("title", F.lit(True).alias("is_eval_title"))
    covered = F.when(F.col("is_eval_title"), F.col("title"))
    return rag.join(F.broadcast(eval_titles), "title", "left").agg(
        F.count("*").alias("rag_corpus_rows"),
        F.count_distinct("doc_id").alias("distinct_doc_ids"),
        F.count_distinct(covered).alias("eval_titles_in_rag"),
    )


def verify_written_splits(frames, sft_size, eval_size, rag_size, seed, rag_max_size):
    train = _split_titles(frames["sft_train"])
    evaluation = _split_titles(frames["eval_test"])
    train_count = train.count()
    eval_count = evaluation.count()
    if (train_count, eval_count) != (sft_size, eval_size):
        raise ValueError(
            f"Requested SFT/eval {sft_size}/{eval_size}, wrote {train_count}/{eval_count}",
        )

    title = F.col("norm_title")
    invalid = title.isNull() | (title == "")
    bucket = _title_bucket(title)
    wrong_train = train.where(invalid | (bucket < EVAL_BUCKET_LIMIT))
    wrong_eval = evaluation.where(invalid | (bucket >= EVAL_BUCKET_LIMIT))
    wrong_bucket = wrong_train.unionByName(wrong_eval).limit(1).count()
    if wrong_bucket or evaluation.distinct().count() != eval_size:
        raise ValueError("Unexpected title bucket or duplicate evaluation title")
    overlap = train.distinct().join(F.broadcast(evaluation), "norm_title").count()
    if overlap:
        raise ValueError(f"Title leakage: {overlap} titles shared by SFT and eval")

    rag_aggregate = split_rag_counts(frames["rag_corpus"], frames["eval_test"])
    rag_counts = rag_aggregate.first().asDict()
    rag_count = rag_counts["rag_corpus_rows"]
    if rag_count != rag_counts.pop("distinct_doc_ids"):
        raise ValueError("RAG corpus contains missing or duplicate doc_id values")
    if rag_count != rag_size:
        raise ValueError(f"Expected {rag_size} RAG rows, wrote {rag_count}")
    coverage = rag_counts["eval_titles_in_rag"] / eval_count
    if coverage != 1.0:
        raise ValueError("RAG corpus is missing evaluation titles")
    return {
        "sft_train_rows": train_count, "eval_test_rows": eval_count, **rag_counts,
        "title_overlap": overlap, "eval_title_coverage": coverage,
        "seed": seed, "rag_corpus_max_size": rag_max_size,
    }


def _length_stats(clean_df):
    aggregations = []
    for field, edges in HISTOGRAM_EDGES.items():
        length = F.length(field)
        aggregations.extend((
            F.min(length).alias(f"{field}_min"), F.max(length).alias(f"{field}_max"),
            F.avg(length).alias(f"{field}_avg"),
            F.stddev_pop(length).alias(f"{field}_stddev"),
        ))
        for index, left in enumerate(edges):
            condition = length >= left
            if index + 1 < len(edges):
                condition &= length < edges[index + 1]
            alias = f"{field}_bin_{index}"
            aggregations.append(F.count(F.when(condition, 1)).alias(alias))
    stats = clean_df.agg(*aggregations).first().asDict()
    names = ("min", "max", "avg", "stddev")
    return {
        field: {
            **{stat: stats[f"{field}_{stat}"] for stat in names},
            "histogram": [
                {
                    "left": left,
                    "right": edges[index + 1] if index + 1 < len(edges) else None,
                    "count": stats[f"{field}_bin_{index}"],
                }
                for index, left in enumerate(edges)
            ],
        }
        for field, edges in HISTOGRAM_EDGES.items()
    }


def _top_categories(clean_df):
    categories = F.trim("categories")
    quoted = F.expr(
        r"""regexp_extract_all(categories, r"'(?:\\.|[^'\\])*'|\x22(?:\\.|[^\x22\\])*\x22", 0)"""
    )
    # Match either Python quote style and unescape embedded quotes/backslashes in Spark SQL.
    names = F.transform(quoted, lambda value: F.trim(F.regexp_replace(
        F.trim(F.regexp_replace(F.regexp_replace(value, r"^.|.$", ""), r"""\\(['"\\])""", "$1")),
        f"^{CATEGORY_PREFIX}", "",
    )))
    return [
        row.asDict() for row in clean_df.where(
            categories.startswith("[") & categories.endswith("]"),
        ).select(
            F.explode(F.array_distinct(names)).alias("category"),
        ).where(F.col("category") != "").groupBy("category").count().orderBy(
            F.desc("count"), "category",
        ).limit(15).collect()
    ]


def compute_eda_stats(clean_df):
    by_batch = clean_df.groupBy("batch_id").count().orderBy("batch_id").collect()
    return {
        "batch_rows": [row.asDict() for row in by_batch],
        "text_lengths": _length_stats(clean_df),
        "top_categories": _top_categories(clean_df),
    }
