from __future__ import annotations

from collections.abc import Iterable, Mapping


def binary_metrics(rows: Iterable[Mapping]) -> dict:
    """Compute fixed-threshold metrics only for rows with defensible binary labels."""
    rows = list(rows)
    labeled = [row for row in rows if row.get("label") in (0, 1)]
    if not labeled:
        return {
            "labeled_count": 0,
            "unlabeled_count": len(rows),
            "confusion": None,
            "recall": None,
            "false_negative_rate": None,
            "false_positive_rate": None,
            "precision": None,
            "false_negative_ids": [],
            "false_positive_ids": [],
        }
    tp = fp = tn = fn = 0
    fn_ids: list[str] = []
    fp_ids: list[str] = []
    for row in labeled:
        predicted = row.get("predicted")
        if type(predicted) is not bool:
            raise ValueError("labeled metric row needs a boolean prediction")
        truth = row["label"]
        if truth == 1 and predicted:
            tp += 1
        elif truth == 1:
            fn += 1
            fn_ids.append(str(row.get("input_id", "")))
        elif predicted:
            fp += 1
            fp_ids.append(str(row.get("input_id", "")))
        else:
            tn += 1
    positives, negatives = tp + fn, fp + tn
    return {
        "labeled_count": len(labeled),
        "unlabeled_count": len(rows) - len(labeled) if hasattr(rows, "__len__") else None,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "recall": tp / positives if positives else None,
        "false_negative_rate": fn / positives if positives else None,
        "false_positive_rate": fp / negatives if negatives else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_negative_ids": fn_ids,
        "false_positive_ids": fp_ids,
    }


def latency_summary(samples: list[float]) -> dict:
    if not samples or any(value < 0 for value in samples):
        raise ValueError("latency samples must be nonempty and nonnegative")
    ordered = sorted(samples)

    def percentile(p: float) -> float:
        index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * p + 0.5)))
        return ordered[index]

    total = sum(samples)
    return {
        "count": len(samples),
        "median_seconds": percentile(0.5),
        "p95_seconds": percentile(0.95),
        "images_per_second": len(samples) / total if total else None,
    }
