"""Render the WikiOmnia experiment charts as Russian-labeled PNGs."""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_VARIANT_LABELS = {
    "base": "Базовая модель",
    "rag": "Поиск по Википедии",
    "lora": "Дообучение LoRA",
    "lora_rag": "LoRA и поиск",
}
_VARIANT_COLORS = {"base": "#435767", "rag": "#176994", "lora": "#765499", "lora_rag": "#23755f"}
_METRIC_LABELS = {"exact_match": "Точное совпадение", "token_f1": "Токенный F1", "rouge_l": "ROUGE-L"}
_METRIC_COLORS = ("#176994", "#23755f", "#765499")
_TEXT = "#172a38"


def _chart(title: str, subtitle: str, height: float = 5.3) -> tuple[Any, Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.4, height), dpi=300, facecolor="white")
    FigureCanvasAgg(figure)
    figure.subplots_adjust(left=0.20, right=0.91, bottom=0.20, top=0.76)
    figure.text(0.05, 0.94, title, fontsize=20, weight="bold", color=_TEXT, va="top")
    figure.text(0.05, 0.86, subtitle, fontsize=11, color="#435767", va="top")
    axis = figure.subplots()
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.tick_params(length=0, colors="#435767", pad=8)
    axis.set_axisbelow(True)
    return figure, axis


def _percent(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def _metrics_comparison(variants: dict[str, dict]) -> Any:
    from matplotlib.ticker import PercentFormatter

    figure, axis = _chart(
        "Качество ответов на вопросы WikiOmnia",
        "Доля точных совпадений и средние оценки F1 и ROUGE-L",
    )
    x = list(range(len(variants)))
    width = 0.23
    for index, ((metric, label), color) in enumerate(zip(_METRIC_LABELS.items(), _METRIC_COLORS, strict=True)):
        values = [scores[metric] for scores in variants.values()]
        positions = [position + (index - 1) * width for position in x]
        bars = axis.bar(positions, values, width * 0.9, label=label, color=color)
        axis.bar_label(bars, labels=[_percent(value) for value in values], padding=4, fontsize=9)
    axis.set_xticks(x, [_VARIANT_LABELS[name] for name in variants])
    axis.set_ylim(0, 1.10)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.grid(axis="y", color="#e0e7eb")
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=3)
    return figure


def _latency_vs_quality(variants: dict[str, dict]) -> Any:
    from matplotlib.ticker import PercentFormatter

    figure, axis = _chart(
        "Задержка и качество ответов",
        "Медиана времени генерации одного ответа и средний токенный F1",
    )
    offsets = ((-8, 8), (8, 8), (-8, -8), (8, -8))
    for (name, scores), (dx, dy) in zip(variants.items(), offsets, strict=False):
        if "p50_latency_ms" not in scores:
            continue
        latency = scores["p50_latency_ms"]
        quality = scores["token_f1"]
        axis.scatter(latency, quality, s=95, color=_VARIANT_COLORS[name], label=_VARIANT_LABELS[name])
        axis.annotate(
            f"{latency:.0f} мс · {_percent(quality)}",
            (latency, quality), xytext=(dx, dy), textcoords="offset points", fontsize=9,
            ha="left" if dx > 0 else "right", va="bottom" if dy > 0 else "top",
        )
    axis.set_xlabel("Медианная задержка (мс)", labelpad=10)
    axis.set_ylabel("Токенный F1", labelpad=10)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.margins(x=0.13, y=0.25)
    axis.grid(color="#e0e7eb")
    if axis.collections:
        axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.44), ncol=2)
    else:
        axis.text(0.5, 0.5, "Нет замеров задержки", transform=axis.transAxes, ha="center")
    figure.subplots_adjust(bottom=0.26)
    return figure


def _regression_breakdown(regression: dict[str, dict]) -> Any:
    figure, axis = _chart(
        "Изменение точности относительно базовой модели",
        "Количество вопросов по совпадению ответа с эталоном",
    )
    x = list(range(len(regression)))
    offsets = [0] * len(x)
    segments = (
        ("both_right_em", "Обе модели правы", "#23755f"),
        ("base_wrong_variant_right_em", "Ответ исправлен", "#176994"),
        ("base_right_variant_wrong_em", "Появилась ошибка", "#a14342"),
        ("both_wrong_em", "Обе модели ошиблись", "#606e79"),
    )
    for key, label, color in segments:
        counts = [results[key] for results in regression.values()]
        bars = axis.bar(x, counts, bottom=offsets, width=0.56, color=color, label=label)
        axis.bar_label(
            bars, labels=[str(count) if count else "" for count in counts], label_type="center",
            color="white", weight="bold",
        )
        offsets = [offset + count for offset, count in zip(offsets, counts, strict=True)]
    axis.set_xticks(x, [_VARIANT_LABELS[name] for name in regression])
    axis.set_ylabel("Количество вопросов", labelpad=10)
    axis.grid(axis="y", color="#e0e7eb")
    if regression:
        axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.41), ncol=2)
    else:
        axis.text(0.5, 0.5, "Нет парных результатов", transform=axis.transAxes, ha="center")
    figure.subplots_adjust(bottom=0.25)
    return figure


def _training_loss(training_log: dict) -> Any:
    figure, axis = _chart(
        "Функция потерь при обучении LoRA",
        "Средние потери на интервале между записями журнала",
    )
    history = training_log["loss_history"]
    if history:
        steps = [entry["step"] for entry in history]
        losses = [entry["loss"] for entry in history]
        axis.plot(steps, losses, linewidth=2, color="#176994", marker="o", markersize=3)
        label = f"{losses[-1]:.3f}".replace(".", ",")
        axis.annotate(
            label, (steps[-1], losses[-1]), xytext=(7, 9),
            textcoords="offset points", color=_TEXT, weight="bold",
        )
        axis.margins(x=0.08, y=0.20)
    else:
        axis.text(0.5, 0.5, "Нет записей о потерях", transform=axis.transAxes, ha="center")
    axis.set_xlabel("Шаг оптимизатора", labelpad=10)
    axis.set_ylabel("Потери", labelpad=10)
    axis.grid(color="#e0e7eb")
    return figure


def generate_plots(
    metrics_path: str | Path, training_log_path: str | Path, output_dir: str | Path
) -> list[Path]:
    """Read saved results and render the available 300-DPI charts."""
    from matplotlib import rc_context

    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    variants = {name: metrics["variants"][name] for name in _VARIANT_LABELS if name in metrics["variants"]}
    regression = {
        name: metrics["regression"][name] for name in _VARIANT_LABELS if name in metrics["regression"]
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    chart_specs = [
        ("metrics_comparison.png", _metrics_comparison, variants),
        ("latency_vs_quality.png", _latency_vs_quality, variants),
        ("error_regression_breakdown.png", _regression_breakdown, regression),
    ]
    try:
        training = json.loads(Path(training_log_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("Skipping lora_training_loss.png because %s is missing", training_log_path)
    else:
        chart_specs.append(("lora_training_loss.png", _training_loss, training))
    paths = []
    with rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": _TEXT}):
        for name, draw, data in chart_specs:
            path = output / name
            figure = draw(data)
            figure.savefig(path, dpi=300)
            figure.clear()
            paths.append(path)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for rendering experiment results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--training-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args(argv)
    generate_plots(options.metrics, options.training_log, options.output_dir)


if __name__ == "__main__":
    main()
