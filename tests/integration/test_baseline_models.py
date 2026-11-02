from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from indoria.baselines.records import verify_manifest
from indoria.provenance.hashing import sha256_file
from tools import baselines

ROOT = Path(__file__).parents[2]


@pytest.mark.baseline_model
def test_frozen_braai_m7_and_deepstreaks_vgg6_reference_comparisons():
    if os.environ.get("INDORIA_RUN_BASELINES") != "1":
        pytest.fail("set INDORIA_RUN_BASELINES=1 to enable heavyweight baseline inference")
    braai_inputs = ROOT / "data/raw/baselines/braai/examples-inputs.json"
    deep_model = ROOT / "data/raw/baselines/deepstreaks/models"
    braai_image = "indoria-survey/braai-m7:phase01"
    deep_image = "indoria-survey/deepstreaks-vgg6:phase01"
    required = [
        braai_inputs,
        deep_model / baselines.DEEP_ARCH,
        *(deep_model / name for name in baselines.DEEP_FILES),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        pytest.fail(f"baseline assets are missing; run explicit prepare first: {missing}")
    engine = baselines.oci_engine()
    images = subprocess.run(
        [engine, "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if braai_image not in images:
        pytest.fail("BRAAI OCI image is missing; run explicit prepare first")
    if deep_image not in images:
        pytest.fail("DeepStreaks OCI image is missing; run explicit prepare first")

    suffix = uuid4().hex[:8]
    braai_result = baselines.run_baseline(
        ROOT,
        ROOT / "configs/baselines/braai.toml",
        "phase01-braai-model-" + suffix,
    )
    braai_manifest_path = ROOT / braai_result["manifest"]
    braai_manifest = verify_manifest(braai_manifest_path, ROOT)
    braai_predictions = [
        json.loads(line)
        for line in (braai_manifest_path.parent / "predictions.jsonl").read_text().splitlines()
    ]
    assert len(braai_predictions) == 1
    assert abs(braai_predictions[0]["output"]["scores"]["real_score"] - 0.9999416) <= 1e-4
    assert (
        abs(
            braai_predictions[0]["output"]["raw"]["adapter_score"]
            - braai_predictions[0]["output"]["raw"]["upstream_reference_score"]
        )
        <= 1e-6
    )
    assert braai_manifest["upstream"]["revision"] == baselines.BRAAI_REV

    deep_result = baselines.run_baseline(
        ROOT,
        ROOT / "configs/baselines/deepstreaks.toml",
        "phase01-deepstreaks-model-" + suffix,
    )
    deep_manifest_path = ROOT / deep_result["manifest"]
    deep_manifest = verify_manifest(deep_manifest_path, ROOT)
    deep_predictions = [
        json.loads(line)
        for line in (deep_manifest_path.parent / "predictions.jsonl").read_text().splitlines()
    ]
    assert len(deep_predictions) == 12
    assert {row["branch"] for row in deep_predictions} == {"rb", "sl", "kd"}
    assert all(row["output"]["raw"]["score_difference"] <= 1e-6 for row in deep_predictions)
    assert all(
        row["output"]["raw"]["preprocessing_max_abs_difference"] == 0 for row in deep_predictions
    )
    assert deep_manifest["upstream"]["revision"] == baselines.DEEP_REV


@pytest.mark.baseline_download
def test_explicit_prepare_acquisition_is_opt_in_and_hash_checked():
    if os.environ.get("INDORIA_RUN_BASELINE_DOWNLOAD") != "1":
        pytest.fail("set INDORIA_RUN_BASELINE_DOWNLOAD=1 to enable upstream acquisition")
    braai = baselines.prepare(ROOT, "braai", allow_download=True, build=False)
    assert braai["revision"] == baselines.BRAAI_REV
    for filename, (_role, _branch, expected) in baselines.BRAAI_FILES.items():
        path = ROOT / "data/raw/baselines/braai/models" / filename
        assert sha256_file(path)[0] == expected
