"""Download and verify the public WikiOmnia JSONL files on a local filesystem."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

try:
    import automl_bigdata.contract as contract
except ModuleNotFoundError as exc:
    if exc.name not in {"automl_bigdata", "automl_bigdata.contract"}:
        raise
    contract = None

DATASET = getattr(contract, "HF_DATASET_REPO", "RussianNLP/wikiomnia")
CONFIG = getattr(contract, "HF_DATASET_CONFIG", "wikiomnia_ruT5_raw_train")
MIN_RAW_BYTES = getattr(contract, "MIN_RAW_DATASET_BYTES", 10_000_000_000)
LICENSE = "Apache-2.0"
ATTEMPTS = 4
CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Source:
    batch_id: str
    filename: str
    url: str
    expected_bytes: int


def _fallback_inventory() -> tuple[Source, ...]:
    base = "https://huggingface.co/datasets/RussianNLP/wikiomnia/resolve/main"
    sizes = (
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
    sources = []
    for number, size in enumerate(sizes, start=3):
        batch = f"batch{number}"
        filename = f"{CONFIG}_{batch}.json"
        sources.append(
            Source(batch, filename, f"{base}/dummy/{CONFIG}/{filename}", size)
        )
    return tuple(sources)


INVENTORY = (
    tuple(
        Source(
            item.batch_id,
            item.filename,
            contract.hf_resolve_url(item.repo_path),
            item.size_bytes,
        )
        for item in contract.WIKIOMNIA_FILES
    )
    if contract is not None
    else _fallback_inventory()
)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/wikiomnia_raw"))
    parser.add_argument(
        "--batches", nargs="+", metavar="BATCH", help="Batch numbers or IDs"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--timeout", type=int, default=120, help="HTTP read timeout in seconds"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be in 1..8")
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    selected = {item.batch_id: item for item in INVENTORY}
    if args.batches:
        tokens = ",".join(args.batches).replace(",", " ").split()
        batch_ids = [
            token if token.startswith("batch") else f"batch{token}" for token in tokens
        ]
        if not batch_ids or (set(batch_ids) - selected.keys()):
            parser.error("--batches must contain batch IDs from batch3 through batch20")
        selected = {
            batch_id: selected[batch_id] for batch_id in dict.fromkeys(batch_ids)
        }
    args.manifest_path = (
        args.manifest_path or args.output_dir / "download_manifest.json"
    )
    return args, tuple(selected.values())


class TransferError(Exception):
    """A response ended before the expected file could be verified."""


def _stream(source, partial, offset, timeout):
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(
        source.url, headers=headers, stream=True, timeout=(15, timeout)
    ) as response:
        response.raise_for_status()
        if response.status_code == 206:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if not match:
                raise TransferError(f"Invalid Content-Range: {content_range!r}")
            start, end, total = map(int, match.groups())
            if (
                start != offset
                or total != source.expected_bytes
                or not start <= end < total
            ):
                raise TransferError(f"Unexpected Content-Range: {content_range!r}")
        elif response.status_code == 200:
            offset = 0
        else:
            raise TransferError(f"Unexpected HTTP status {response.status_code}")

        _write_response(response, partial, offset, source.expected_bytes)


def _write_response(response, partial, offset, expected_bytes):
    size = offset
    try:
        with partial.open("ab" if offset else "wb") as stream:
            for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                size += len(chunk)
                if size > expected_bytes:
                    raise TransferError(f"Response exceeds {expected_bytes:,} bytes")
                stream.write(chunk)
    finally:
        if size > expected_bytes:
            partial.unlink()
    if size != expected_bytes:
        raise TransferError(f"Expected {expected_bytes:,} bytes, received {size:,}")


def _stat(path):
    try:
        return path.stat()
    except FileNotFoundError:
        return None


def _transfer(source, target, timeout):
    partial = target.with_name(f"{target.name}.part")
    for attempt in range(1, ATTEMPTS + 1):
        current = _stat(partial)
        offset = current.st_size if current else 0
        if offset > source.expected_bytes:
            partial.unlink()
            offset = 0
        try:
            if offset != source.expected_bytes:
                _stream(source, partial, offset, timeout)
            if partial.stat().st_size != source.expected_bytes:
                raise TransferError("Partial file size changed during download")
            partial.replace(target)
            return
        except (requests.RequestException, TransferError) as exc:
            status = (
                exc.response.status_code
                if isinstance(exc, requests.HTTPError)
                else None
            )
            retryable = status is None or status == 429 or 500 <= status < 600
            if not retryable or attempt == ATTEMPTS:
                raise
            time.sleep(2 ** (attempt - 1))


def _process(source, args):
    target = args.output_dir / source.filename
    current = _stat(target)
    complete = current is not None and current.st_size == source.expected_bytes
    if args.verify_only:
        status = "verified" if complete else ("size_mismatch" if current else "missing")
    elif complete and not args.force:
        status = "skipped"
    else:
        try:
            _transfer(source, target, args.timeout)
        except (OSError, requests.RequestException, TransferError) as exc:
            print(f"{source.filename}: {exc}", file=sys.stderr, flush=True)
            status = "failed"
        else:
            status = "downloaded"
        current = _stat(target)

    verified = status in {"downloaded", "skipped", "verified"}
    return {
        "batch_id": source.batch_id,
        "filename": source.filename,
        "url": source.url,
        "expected_bytes": source.expected_bytes,
        "actual_bytes": current.st_size if current else 0,
        "status": status,
        "downloaded_at_utc": datetime.fromtimestamp(current.st_mtime, UTC).isoformat()
        if verified and current
        else None,
    }


def _manifest(args, files):
    expected = sum(item["expected_bytes"] for item in files)
    actual = sum(item["actual_bytes"] for item in files)
    return {
        "dataset": DATASET,
        "config": CONFIG,
        "license": LICENSE,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "output_dir": str(args.output_dir.resolve()),
        "requested_batches": [item["batch_id"] for item in files],
        "file_count": len(files),
        "verified_count": sum(
            item["status"] in {"downloaded", "skipped", "verified"} for item in files
        ),
        "total_expected_bytes": expected,
        "total_actual_bytes": actual,
        "total_gb": actual / 1e9,
        "total_gib": actual / 2**30,
        "meets_10gb_threshold": actual >= MIN_RAW_BYTES,
        "files": files,
    }


def main(argv=None):
    args, sources = _parse_args(argv)
    if args.dry_run:
        for source in sources:
            print(f"{source.filename}: {source.expected_bytes:,} bytes")
        total = sum(source.expected_bytes for source in sources)
        print(f"{len(sources)} files, {total:,} bytes ({total / 1e9:.2f} GB)")
        return 0

    if not args.verify_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        files = list(executor.map(lambda source: _process(source, args), sources))
    manifest = _manifest(args, files)
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for item in files:
        print(f"{item['batch_id']}: {item['status']} ({item['actual_bytes']:,} bytes)")
    verified = manifest["verified_count"]
    print(f"{verified}/{len(files)} files verified, {manifest['total_gb']:.2f} GB")
    return int(verified != len(files))


if __name__ == "__main__":
    raise SystemExit(main())
