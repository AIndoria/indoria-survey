from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from indoria.baselines.schemas import (
    validate_dataset_manifest,
    validate_fixture_manifest,
    validate_prediction,
    validate_request,
)

ROOT = Path(__file__).parents[2]


def test_checked_in_baseline_input_manifests_are_strict_and_unlabeled():
    for path in (ROOT / "data/fixtures/baselines").glob("*-inputs.json"):
        value = validate_dataset_manifest(json.loads(path.read_text()))
        assert value["labels_status"] == "unlabeled"
        assert all(record["label"] is None for record in value["records"])
    fixture = validate_fixture_manifest(
        json.loads((ROOT / "data/fixtures/baselines/manifest.json").read_text())
    )
    assert fixture["fixture_id"] == "phase01-synthetic-controls-v1"


def test_dataset_schema_rejects_unknown_or_unsafe_values():
    value = json.loads((ROOT / "data/fixtures/baselines/deepstreaks-inputs.json").read_text())
    bad = copy.deepcopy(value)
    bad["untrusted"] = True
    with pytest.raises(ValueError, match="fields"):
        validate_dataset_manifest(bad)
    bad = copy.deepcopy(value)
    bad["records"][0]["path"] = "../../outside.png"
    with pytest.raises(ValueError, match="path/hash"):
        validate_dataset_manifest(bad)
    bad = copy.deepcopy(value)
    bad["records"][0]["label"] = 0
    with pytest.raises(ValueError, match="paired"):
        validate_dataset_manifest(bad)


def _request() -> dict:
    return {
        "schema_version": 1,
        "task_id": "unit-run",
        "batch_id": "batch-1",
        "task": "deepstreaks_branches",
        "inputs": [
            {
                "input_id": "blank",
                "path": "data/fixtures/baselines/deepstreaks/blank.png",
                "sha256": "a" * 64,
                "size_bytes": 1,
                "kind": "synthetic_image_control",
                "label": None,
                "label_source": None,
            }
        ],
        "model": {
            "model_id": "deep-vgg6",
            "upstream_revision": "2eb648c3de552ec0ec90947d2af8a100f2b67ce1",
            "artifacts": [
                {
                    "role": "architecture",
                    "path": "arch.json",
                    "sha256": "b" * 64,
                    "size_bytes": 10,
                    "branch": None,
                },
                {
                    "role": "weights",
                    "path": "rb.h5",
                    "sha256": "c" * 64,
                    "size_bytes": 10,
                    "branch": "rb",
                },
                {
                    "role": "weights",
                    "path": "sl.h5",
                    "sha256": "d" * 64,
                    "size_bytes": 10,
                    "branch": "sl",
                },
                {
                    "role": "weights",
                    "path": "kd.h5",
                    "sha256": "e" * 64,
                    "size_bytes": 10,
                    "branch": "kd",
                },
            ],
        },
        "preprocessing": {"preprocessing_id": "gray-144", "config": {"resize": [144, 144]}},
        "runtime": {"image": "baseline:test", "threads": 1, "batch_size": 32},
        "output_path": "predictions.jsonl",
        "plan": {
            "plan_id": "phase-01",
            "plan_sha256": "3a6fb79cca699cd9023d757ad4112ca5b5685680e97d510cae9aad5e011b39fc",
        },
    }


def test_request_schema_requires_all_three_distinct_deepstreaks_branches():
    value = validate_request(_request())
    assert {artifact["branch"] for artifact in value["model"]["artifacts"]} == {
        None,
        "rb",
        "sl",
        "kd",
    }
    bad = _request()
    bad["surprise"] = "ignored?"
    with pytest.raises(ValueError, match="request fields"):
        validate_request(bad)
    bad = _request()
    bad["model"]["artifacts"].pop()
    with pytest.raises(ValueError, match="artifact count"):
        validate_request(bad)
    bad = _request()
    bad["inputs"][0]["path"] = "../secret.png"
    with pytest.raises(ValueError, match="path/hash"):
        validate_request(bad)


def test_prediction_schema_rejects_nonfinite_scores_and_unknown_fields():
    value = {
        "schema_version": 1,
        "task_id": "unit-run",
        "batch_id": "batch-1",
        "task": "deepstreaks_branches",
        "input_id": "blank",
        "input_sha256": "a" * 64,
        "model_id": "deep-vgg6",
        "upstream_revision": "2eb648c3de552ec0ec90947d2af8a100f2b67ce1",
        "branch": "rb",
        "output": {"scores": {"score": 0.5}, "localization": None, "raw": {"score": 0.5}},
        "decision": {
            "threshold": 0.5,
            "operator": ">",
            "positive": False,
            "semantics": "streak-like",
        },
        "duration_seconds": 0.01,
        "error": None,
    }
    assert validate_prediction(value)["output"]["scores"]["score"] == 0.5
    bad = copy.deepcopy(value)
    bad["output"]["scores"]["score"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        validate_prediction(bad)
    bad = copy.deepcopy(value)
    bad["extra"] = True
    with pytest.raises(ValueError, match="prediction fields"):
        validate_prediction(bad)
