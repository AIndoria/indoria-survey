from __future__ import annotations

import pytest

from indoria.baselines.metrics import binary_metrics, latency_summary


def test_metrics_report_confusion_and_false_example_ids_only_for_labeled_rows():
    result = binary_metrics(
        [
            {"input_id": "tp", "label": 1, "predicted": True},
            {"input_id": "fn", "label": 1, "predicted": False},
            {"input_id": "tn", "label": 0, "predicted": False},
            {"input_id": "fp", "label": 0, "predicted": True},
            {"input_id": "unlabeled", "label": None, "predicted": True},
        ]
    )
    assert result["confusion"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert result["false_negative_ids"] == ["fn"]
    assert result["false_positive_ids"] == ["fp"]
    assert result["recall"] == 0.5
    assert result["false_positive_rate"] == 0.5
    assert result["unlabeled_count"] == 1


def test_unlabeled_controls_never_receive_accuracy_metrics():
    result = binary_metrics([{"input_id": "synthetic", "label": None, "predicted": True}])
    assert result["labeled_count"] == 0
    assert result["confusion"] is None
    assert result["recall"] is None
    assert result["false_positive_rate"] is None


def test_latency_summary_is_deterministic_and_rejects_empty_samples():
    result = latency_summary([1.0, 2.0, 3.0, 4.0])
    assert result["median_seconds"] == 3.0
    assert result["p95_seconds"] == 4.0
    with pytest.raises(ValueError, match="nonempty"):
        latency_summary([])
