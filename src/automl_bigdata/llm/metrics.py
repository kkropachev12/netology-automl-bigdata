"""Normalized Russian QA metrics and paired regression analysis."""

import string
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

_PUNCTUATION = dict.fromkeys(map(ord, string.punctuation + "«»„“”—–…"), " ")


def normalize_ru_text(text: str) -> str:
    """Normalize case, Cyrillic yo, punctuation, and whitespace."""
    return " ".join(text.lower().replace("ё", "е").translate(_PUNCTUATION).split())


def exact_match(prediction: str, reference: str) -> float:
    """Score normalized equality, treating punctuation-only references as invalid."""
    predicted, expected = map(normalize_ru_text, (prediction, reference))
    return float(predicted == expected and (bool(expected) or not reference.strip()))


def token_f1(prediction: str, reference: str) -> float:
    """Compute F1 from the multiset overlap of normalized tokens."""
    predicted, expected = (normalize_ru_text(value).split() for value in (prediction, reference))
    total = len(predicted) + len(expected)
    if not total:
        return float(not reference.strip())
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2.0 * overlap / total


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Compute F1 from the longest common subsequence of normalized tokens."""
    predicted, expected = (normalize_ru_text(value).split() for value in (prediction, reference))
    total = len(predicted) + len(expected)
    if not total:
        return float(not reference.strip())
    if len(expected) > len(predicted):
        predicted, expected = expected, predicted
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for index, other in enumerate(expected):
            length = previous[index] + 1 if token == other else max(previous[index + 1], current[-1])
            current.append(length)
        previous = current
    return 2.0 * previous[-1] / total


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def evaluate_predictions(
    predictions: Sequence[str],
    references: Sequence[str],
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, float | int]:
    """Compute macro scores and optional latency statistics in milliseconds."""
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same length")
    metrics: dict[str, float | int] = {
        name: mean(
            score(prediction, reference)
            for prediction, reference in zip(predictions, references, strict=True)
        )
        if len(predictions) else 0.0
        for name, score in (("exact_match", exact_match), ("token_f1", token_f1), ("rouge_l", rouge_l_f1))
    }
    metrics["n_samples"] = len(predictions)
    if latencies_ms is not None:
        values = sorted(latencies_ms)
        metrics.update(
            avg_latency_ms=mean(values) if values else 0.0,
            p50_latency_ms=_percentile(values, 0.5),
            p95_latency_ms=_percentile(values, 0.95),
        )
    return metrics


def _paired_scores(base: Mapping[str, str], variant: Mapping[str, str]) -> dict[str, Any]:
    answer = base["answer"]
    base_prediction, variant_prediction = base["prediction"], variant["prediction"]
    base_f1 = token_f1(base_prediction, answer)
    variant_f1 = token_f1(variant_prediction, answer)
    return {
        **{field: base[field] for field in ("id", "title", "question", "answer")},
        "base_prediction": base_prediction,
        "variant_prediction": variant_prediction,
        "base_em": exact_match(base_prediction, answer),
        "variant_em": exact_match(variant_prediction, answer),
        "base_f1": base_f1,
        "variant_f1": variant_f1,
        "f1_delta": variant_f1 - base_f1,
    }


def regression_analysis(
    base_records: Sequence[Mapping[str, str]],
    variant_records: Sequence[Mapping[str, str]],
    f1_threshold: float = 0.05,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Compare matching IDs using the Base records' reference answers."""
    base_by_id = {row["id"]: row for row in base_records}
    variant_by_id = {row["id"]: row for row in variant_records}
    em_outcomes = {
        (0, 1): "base_wrong_variant_right_em",
        (1, 0): "base_right_variant_wrong_em",
        (1, 1): "both_right_em",
        (0, 0): "both_wrong_em",
    }
    em_counts = dict.fromkeys(em_outcomes.values(), 0)
    fixed, regressed = [], []
    paired_ids = base_by_id.keys() & variant_by_id.keys()
    for record_id in paired_ids:
        item = _paired_scores(base_by_id[record_id], variant_by_id[record_id])
        em_counts[em_outcomes[item["base_em"], item["variant_em"]]] += 1
        delta = item["f1_delta"]
        if delta > 0 and delta >= f1_threshold:
            fixed.append(item)
        elif delta < 0 and -delta >= f1_threshold:
            regressed.append(item)
    total = len(paired_ids)
    counts = {
        "improved_f1": len(fixed),
        "regressed_f1": len(regressed),
        "unchanged_f1": total - len(fixed) - len(regressed),
        **em_counts,
    }
    return {
        "total": total,
        **counts,
        "rates": {name: count / total if total else 0.0 for name, count in counts.items()},
        "fixed_examples": sorted(fixed, key=lambda item: (-item["f1_delta"], item["id"]))[:max_examples],
        "regressed_examples": sorted(regressed, key=lambda item: (item["f1_delta"], item["id"]))[:max_examples],
    }
