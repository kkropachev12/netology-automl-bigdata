"""Stream WikiOmnia into deterministic, article-disjoint experiment datasets."""

import hashlib
import heapq
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

WIKIOMNIA_REPO = "RussianNLP/wikiomnia"
WIKIOMNIA_RAW_FILES = tuple(
    f"dummy/wikiomnia_ruT5_raw_train/wikiomnia_ruT5_raw_train_batch{i}.json"
    for i in range(3, 21)
)
DEFAULT_SEED = 42
EVAL_SIZE = 500
TRAIN_SIZE = 25_000
RAG_CORPUS_SIZE = 100_000

_QA_COLUMNS = ("id", "title", "question", "answer", "summary", "batch_id")
_CORPUS_COLUMNS = ("doc_id", "title", "categories", "summary")
_SPLIT_COLUMNS = {
    "eval_test": _QA_COLUMNS,
    "sft_train": _QA_COLUMNS,
    "rag_corpus": _CORPUS_COLUMNS,
}

Row = dict[str, str]
_Key = tuple[str, ...]


def normalize_title(title: str) -> str:
    """Return the article key used by the split and retrieval metrics."""
    return title.strip().lower()


def _md5(value: str) -> str:
    return hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()


def title_bucket(title: str) -> int:
    """Assign all questions from an article to the same bucket."""
    return int(_md5(normalize_title(title))[:8], 16) % 100


def make_doc_id(title: str) -> str:
    """Return the stable document ID for an article."""
    return _md5(normalize_title(title))[:16]


def make_row_id(title: str, question: str) -> str:
    """Return the stable ID for a deduplicated question within an article."""
    return _md5(f"{normalize_title(title)}\x1f{question.strip().lower()}")[:16]


def is_clean_record(record: Mapping[str, object]) -> bool:
    """Apply the frozen clean-record filter."""
    for field, min_length in (("title", 1), ("summary", 80), ("question", 12), ("answer", 3)):
        value = record.get(field)
        if not isinstance(value, str) or len(value.strip()) < min_length:
            return False
    return True


def verify_zero_leakage(
    sft_train_rows: Iterable[Mapping[str, str]],
    eval_test_rows: Iterable[Mapping[str, str]],
    rag_corpus_rows: Iterable[Mapping[str, str]],
) -> None:
    """Validate the experiment's article-level separation and uniqueness."""
    sft_titles = {normalize_title(row["title"]) for row in sft_train_rows}
    eval_titles = [normalize_title(row["title"]) for row in eval_test_rows]
    corpus_titles, doc_ids = set(), []
    for row in rag_corpus_rows:
        corpus_titles.add(normalize_title(row["title"]))
        doc_ids.append(row["doc_id"])
    unique_eval_titles = set(eval_titles)
    if not unique_eval_titles.isdisjoint(sft_titles):
        raise ValueError("Evaluation titles overlap training")
    if not unique_eval_titles.issubset(corpus_titles):
        raise ValueError("Evaluation titles missing from corpus")
    if len(eval_titles) != len(unique_eval_titles):
        raise ValueError("Duplicate evaluation titles")
    if len(doc_ids) != len(corpus_titles):
        raise ValueError("Duplicate corpus titles")
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Duplicate corpus document IDs")


def _record_order(row: Row) -> tuple:
    batch = row["batch_id"]
    batch_number = batch.removeprefix("batch")
    return (
        (0, int(batch_number)) if batch_number.isdecimal() else (1, batch),
        row["question"].strip().lower(),
        batch,
        row["title"],
        row["question"],
        row["summary"],
        row["answer"],
        row["categories"],
    )


class _TopRows:
    """Bounded max-heap for the smallest seeded hashes, with one row per key."""

    def __init__(self, size: int, seed: int):
        self.size = size
        self.seed = seed
        self.heap: list[tuple[int, _Key]] = []
        self.rows: dict[_Key, Row] = {}

    def offer(self, key: _Key, row: Row) -> None:
        if self.size == 0:
            return
        if key in self.rows:
            if _record_order(row) < _record_order(self.rows[key]):
                self.rows[key] = row
            return
        key_text = "\x1f".join(key)
        rank = (-int(_md5(f"{self.seed}:{key_text}"), 16), key)
        if len(self.heap) < self.size:
            heapq.heappush(self.heap, rank)
        elif rank > self.heap[0]:
            _, discarded = heapq.heapreplace(self.heap, rank)
            del self.rows[discarded]
        else:
            return
        self.rows[key] = row

    def selected(self) -> list[tuple[_Key, Row]]:
        return [(key, self.rows[key]) for _, key in sorted(self.heap, reverse=True)]


def _json_records(paths: Iterable[str | Path]) -> Iterable[Row]:
    try:
        from orjson import loads
    except ImportError:
        from json import loads

    for path in paths:
        with Path(path).open("rb") as source:
            for line in source:
                if line.strip():
                    yield loads(line)


def _sample_rows(
    paths: Iterable[str | Path], eval_size: int, train_size: int, corpus_size: int, seed: int
) -> tuple[dict[str, list[Row]], dict[str, int]]:
    evaluation = _TopRows(eval_size, seed)
    train = _TopRows(train_size, seed)
    corpus = _TopRows(corpus_size, seed)
    raw_rows = clean_rows = 0
    for row in _json_records(paths):
        raw_rows += 1
        if not is_clean_record(row):
            continue
        clean_rows += 1
        title = normalize_title(row["title"])
        if title_bucket(title) < 5:
            evaluation.offer((title,), row)
        else:
            train.offer((title, row["question"].strip().lower()), row)
        corpus.offer((title,), row)

    eval_articles = dict(evaluation.selected())
    if len(eval_articles) > corpus_size:
        raise ValueError("rag_corpus_size must accommodate every selected evaluation article")
    corpus_articles = eval_articles | {
        key: row for key, row in corpus.selected() if key not in eval_articles
    }
    rows = {
        "eval_test": [_qa_row(row) for row in eval_articles.values()],
        "sft_train": [_qa_row(row) for _, row in train.selected()],
        "rag_corpus": [
            {"doc_id": make_doc_id(title), **{col: row[col] for col in _CORPUS_COLUMNS[1:]}}
            for (title,), row in list(corpus_articles.items())[:corpus_size]
        ],
    }
    return rows, {"raw_rows": raw_rows, "clean_rows": clean_rows}


def _qa_row(row: Row) -> Row:
    return {
        "id": make_row_id(row["title"], row["question"]),
        **{col: row[col] for col in _QA_COLUMNS[1:]},
    }


def _atomic_write(path: Path, write: Callable[[Path], Any]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary_path = Path(tmp.name)
    try:
        write(temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    """Replace a JSON artifact only after it has been written in full."""
    _atomic_write(path, lambda tmp: tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    ))


def read_json(path: str | Path) -> dict[str, Any]:
    """Read JSON metadata from local storage or S3 if it exists."""
    try:
        if str(path).startswith("s3://"):
            try:
                from pyarrow.fs import FileSystem
            except ImportError:
                from fsspec import open as open_s3

                stream = open_s3(str(path), "rb")
            else:
                filesystem, key = FileSystem.from_uri(str(path))
                stream = filesystem.open_input_stream(key)
        else:
            stream = Path(path).open("rb")
        with stream as source:
            return json.load(source)
    except FileNotFoundError:
        return {}


def write_parquet(
    path: Path, rows: Sequence[Mapping[str, Any]], string_columns: Sequence[str] = ()
) -> None:
    """Replace a local Parquet artifact atomically, inferring non-split columns."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        import pandas as pd

        frame = pd.DataFrame(rows, columns=string_columns or None)
        _atomic_write(path, lambda tmp: frame.to_parquet(tmp, index=False))
        return
    schema = pa.schema([(column, pa.string()) for column in string_columns]) if string_columns else None
    table = pa.Table.from_pylist(list(rows), schema=schema)
    _atomic_write(path, lambda tmp: pq.write_table(table, tmp))


def read_parquet(path: str | Path) -> list[dict[str, Any]]:
    """Read local or S3 Parquet into records without requiring both engines."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")
    return pq.read_table(path).to_pylist()


def build_splits_from_jsonl_paths(
    paths: Iterable[str | Path],
    output_dir: str | Path,
    eval_size: int = EVAL_SIZE,
    train_size: int = TRAIN_SIZE,
    rag_corpus_size: int = RAG_CORPUS_SIZE,
    seed: int = DEFAULT_SEED,
    *,
    output_format: str = "parquet",
) -> dict[str, int]:
    """Sample the three splits in one pass using bounded memory.

    Duplicate rows use the first occurrence in canonical batch and field order.
    This preserves the representative when input files or lines are shuffled.
    """
    if min(eval_size, train_size, rag_corpus_size) < 0:
        raise ValueError("Split sizes must be nonnegative")
    if output_format not in {"parquet", "jsonl"}:
        raise ValueError("output_format must be 'parquet' or 'jsonl'")
    rows, counts = _sample_rows(paths, eval_size, train_size, rag_corpus_size, seed)
    verify_zero_leakage(rows["sft_train"], rows["eval_test"], rows["rag_corpus"])

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in rows.items():
        path = output / f"{name}.{output_format}"
        if output_format == "parquet":
            write_parquet(path, records, _SPLIT_COLUMNS[name])
        else:
            _atomic_write(path, partial(_write_jsonl, records=records))
    stats = {"seed": seed, **counts, **{name: len(records) for name, records in rows.items()}}
    write_json(output / "split_stats.json", stats)
    return stats


def _write_jsonl(path: Path, records: Sequence[Row]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def download_and_build_splits_from_hf(
    output_dir: str | Path,
    max_batches: int = len(WIKIOMNIA_RAW_FILES),
    cache_dir: str | Path | None = None,
    workers: int = 4,
    **split_options: Any,
) -> dict[str, int]:
    """Fetch the specified WikiOmnia batches and build the splits."""
    from huggingface_hub import hf_hub_download

    if not 1 <= max_batches <= len(WIKIOMNIA_RAW_FILES):
        raise ValueError(f"max_batches must be between 1 and {len(WIKIOMNIA_RAW_FILES)}")
    download = partial(
        hf_hub_download, WIKIOMNIA_REPO, repo_type="dataset", cache_dir=cache_dir
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(download, WIKIOMNIA_RAW_FILES[:max_batches]))
    return build_splits_from_jsonl_paths(paths, output_dir, **split_options)


def load_splits_from_parquet(splits_dir: str | Path) -> dict[str, list[Row]]:
    """Load named Parquet splits from a local directory or an S3 URI."""
    root = str(splits_dir).rstrip("/")
    return {name: read_parquet(f"{root}/{name}.parquet") for name in _SPLIT_COLUMNS}


def load_split_stats(splits_dir: str | Path) -> dict[str, Any]:
    """Read split statistics or derive row counts for externally built splits."""
    root = str(splits_dir).rstrip("/")
    if stats := read_json(f"{root}/split_stats.json"):
        return stats
    if not root.startswith("s3://") and not Path(root).is_dir():
        return {}

    try:
        from pyarrow.parquet import read_metadata
    except ImportError:
        def count_rows(path: str) -> int:
            return len(read_parquet(path))
    else:
        def count_rows(path: str) -> int:
            return read_metadata(path).num_rows

    counts = {}
    for name in _SPLIT_COLUMNS:
        try:
            counts[name] = count_rows(f"{root}/{name}.parquet")
        except FileNotFoundError:
            continue
    return counts
