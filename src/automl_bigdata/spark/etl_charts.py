"""Generate report PNGs from a WikiOmnia ETL metrics dictionary."""

from __future__ import annotations

from pathlib import Path
from textwrap import shorten

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

BLUE = "#276681"
TEAL = "#168879"
GOLD = "#9b6619"


def _bars(ax, labels, values, ylabel, *, colors=BLUE, fmt="{:,.3f}"):
    bars = ax.bar(labels, values, color=colors, width=0.63)
    ax.bar_label(bars, labels=[fmt.format(value) for value in values], padding=3, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values, default=0) * 1.22 or 1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, directory, filename):
    target = directory / filename
    try:
        fig.savefig(target, dpi=150, facecolor="white")
    finally:
        plt.close(fig)
    return target


def _compression(metrics, directory):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    fig.suptitle("Parquet compression benchmark", fontsize=16)
    data = metrics["compression"]
    for index, (field, label) in enumerate((
        ("size_mb", "File size (MB)"), ("write_seconds", "Write time (s)"),
        ("read_seconds", "Read + count time (s)"),
    )):
        _bars(axes[index], list(data), [entry[field] for entry in data.values()], label,
              colors=(BLUE, TEAL, GOLD))
    return _save(fig, directory, "compression_benchmark.png")


def _speedup(value):
    return f" · {value:.2f}× speedup" if value is not None else ""


def _cache(metrics, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    fig.suptitle("Spark cache and partition pruning", fontsize=16)
    cache = metrics["cache"]
    _bars(
        axes[0], ["No cache", "MEMORY_AND_DISK"],
        [cache["no_cache_total_seconds"], cache["cached_total_seconds"]],
        "Elapsed (s)", colors=(BLUE, TEAL),
    )
    axes[0].set_title("Three aggregations" + _speedup(cache["speedup"]))
    pruning = metrics["partitioning"]
    batch = pruning["batch_id"] if pruning["batch_id"] is not None else "(null batch_id)"
    _bars(
        axes[1], ["Full scan", str(batch)],
        [pruning["full_scan_seconds"], pruning["pruned_seconds"]],
        "Elapsed (s)", colors=(BLUE, TEAL),
    )
    axes[1].set_title("Partition pruning" + _speedup(pruning["speedup"]))
    return _save(fig, directory, "cache_speedup.png")


def _length_histogram(ax, name, stats):
    bins = stats["histogram"]
    labels = [
        f"{entry['left']:,}–{entry['right'] - 1:,}" if entry["right"] is not None
        else f"{entry['left']:,}+"
        for entry in bins
    ]
    bars = ax.bar(labels, [entry["count"] for entry in bins], color=TEAL, width=0.7)
    ax.bar_label(bars, labels=[f"{entry['count']:,}" for entry in bins], padding=2, fontsize=8)
    ax.margins(y=0.16)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("Rows")
    ax.set_xlabel("Characters")
    title = name.capitalize()
    if stats["avg"] is not None:
        title += f" · mean {stats['avg']:,.1f} · σ {stats['stddev']:,.1f}"
        ax.set_title(f"{title}\nMin {stats['min']:,} · Max {stats['max']:,}", fontsize=10)
    else:
        ax.set_title(title)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)


def _categories(ax, categories):
    labels = [shorten(row["category"], width=42, placeholder="…") for row in categories]
    values = [row["count"] for row in categories]
    bars = ax.barh(range(len(values)), values, color=BLUE)
    ax.set_yticks(range(len(values)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=3, fontsize=8)
    ax.set_xlim(0, max(values, default=0) * 1.24 or 1)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("Top 10 Wikipedia categories")
    ax.set_xlabel("Rows")
    ax.spines[["top", "right"]].set_visible(False)


def _eda(metrics, directory):
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(1.12, 1))
    fig.suptitle("Cleaned WikiOmnia data", fontsize=17)
    eda = metrics["eda"]
    batches = eda["batch_rows"]
    ax = fig.add_subplot(grid[0, :])
    _bars(ax, [str(row["batch_id"]) for row in batches], [row["count"] for row in batches],
          "Rows", fmt="{:,.0f}")
    ax.set_title("Rows per batch")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for row, col, name in ((1, 0, "summary"), (1, 1, "question"), (2, 0, "answer")):
        _length_histogram(fig.add_subplot(grid[row, col]), name, eda["text_lengths"][name])
    _categories(fig.add_subplot(grid[2, 1]), eda["top_categories"][:10])
    return _save(fig, directory, "eda_distributions.png")


def generate_all_charts(metrics: dict, artifacts_dir) -> list[Path]:
    directory = Path(artifacts_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return [chart(metrics, directory) for chart in (_compression, _cache, _eda)]
