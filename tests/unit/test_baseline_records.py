from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from indoria.baselines.records import (
    file_record,
    source_identity,
    utcnow,
    validate_manifest,
    verify_manifest,
    write_manifest,
)
from indoria.config import digest_json
from indoria.provenance.hashing import sha256_file

ROOT = Path(__file__).parents[2]


def _complete_manifest(tmp_path: Path) -> Path:
    root = tmp_path
    for relative in (
        "runs/baselines/sample",
        "configs/baselines",
        "data/inputs",
        "data/models",
        "src",
        "baselines/deepstreaks",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "src/indoria", root / "src/indoria")
    shutil.copyfile(
        ROOT / "configs/baselines/deepstreaks.toml", root / "configs/baselines/deepstreaks.toml"
    )
    shutil.copyfile(ROOT / "uv.lock", root / "uv.lock")
    shutil.copyfile(ROOT / "pyproject.toml", root / "pyproject.toml")
    shutil.copyfile(
        ROOT / "baselines/deepstreaks/requirements.lock",
        root / "baselines/deepstreaks/requirements.lock",
    )
    input_path = root / "data/inputs/blank.png"
    shutil.copyfile(ROOT / "data/fixtures/baselines/deepstreaks/blank.png", input_path)
    input_hash, input_size = sha256_file(input_path)
    model_path = root / "data/models/model.bin"
    model_path.write_bytes(b"upstream model bytes")
    model_hash, model_size = sha256_file(model_path)
    run = root / "runs/baselines/sample"
    outputs = {
        "config.json": {
            "original_config": {"task": "deepstreaks_branches"},
            "normalized_config": {"task": "deepstreaks_branches"},
        },
        "environment.json": {},
        "inputs.json": {},
        "request.json": {},
        "predictions.jsonl": "",
        "benchmark.json": {
            "schema_version": 1,
            "preprocessing_seconds": [0.001],
            "preprocessing_max_abs_difference": 0.0,
            "score_max_abs_difference": 0.0,
            "threads": 1,
            "branches": {
                branch: {
                    "model_load_seconds": 0.01,
                    "batch_sizes": {
                        str(size): {
                            "warmup_calls": 1,
                            "measured_calls": 10,
                            "latency_seconds": [0.001] * 10,
                            "median_seconds": 0.001,
                            "p95_seconds": 0.001,
                            "images_per_second": float(size) * 1000,
                            "unique_inputs": 1,
                            "cycled_for_throughput": size > 1,
                        }
                        for size in (1, 32)
                    },
                }
                for branch in ("rb", "sl", "kd")
            },
            "container_elapsed_seconds": 1.0,
            "peak_memory_bytes": None,
            "peak_memory_status": "unavailable",
        },
        "summary.json": {"schema_version": 1},
        "logs.json": {"returncode": 0},
    }
    environment = {
        "python": "3.12.16",
        "platform": "test-platform",
        "architecture": "x86_64",
        "indoria_version": "0.1.0",
        "core_dependency_versions": {"httpx": "0.28", "astropy": "7.0", "numpy": "2.0"},
        "uv_lock_sha256": sha256_file(root / "uv.lock")[0],
        "oci_engine": "docker",
        "oci_image_id": "sha256:" + "a" * 64,
        "model_runtime": {
            "python": "3.6.15",
            "platform": "test-platform",
            "architecture": "x86_64",
            "dependencies": {"tensorflow": "1.12.0"},
            "threads": 1,
            "device": "cpu",
            "requirements_lock_sha256": sha256_file(
                ROOT / "baselines/deepstreaks/requirements.lock"
            )[0],
        },
    }
    outputs["environment.json"] = environment
    dataset = json.loads((ROOT / "data/fixtures/baselines/deepstreaks-inputs.json").read_text())
    row = dataset["records"][0]
    row = {
        **row,
        "path": input_path.relative_to(root).as_posix(),
        "sha256": input_hash,
        "size_bytes": input_size,
    }
    dataset["records"] = [row]
    outputs["inputs.json"] = dataset
    outputs["summary.json"] = {
        "schema_version": 1,
        "task": "deepstreaks_branches",
        "dataset_id": dataset["dataset_id"],
        "labels_status": dataset["labels_status"],
        "unique_input_count": 1,
        "prediction_count": 3,
        "metrics": {
            branch: {
                "labeled_count": 0,
                "unlabeled_count": 1,
                "confusion": None,
                "recall": None,
                "false_negative_rate": None,
                "false_positive_rate": None,
                "precision": None,
                "false_negative_ids": [],
                "false_positive_ids": [],
            }
            for branch in ("rb", "sl", "kd")
        },
        "scientific_claim": "unlabeled fixture test; no accuracy claim",
    }
    artifacts = [
        {
            "role": "architecture",
            "branch": None,
            "path": model_path.relative_to(root).as_posix(),
            "sha256": model_hash,
            "size_bytes": model_size,
        },
        {
            "role": "weights",
            "branch": "rb",
            "path": model_path.relative_to(root).as_posix(),
            "sha256": model_hash,
            "size_bytes": model_size,
        },
        {
            "role": "weights",
            "branch": "sl",
            "path": model_path.relative_to(root).as_posix(),
            "sha256": model_hash,
            "size_bytes": model_size,
        },
        {
            "role": "weights",
            "branch": "kd",
            "path": model_path.relative_to(root).as_posix(),
            "sha256": model_hash,
            "size_bytes": model_size,
        },
    ]
    request = {
        "schema_version": 1,
        "task_id": "sample",
        "batch_id": "all-inputs",
        "task": "deepstreaks_branches",
        "inputs": [
            {
                "input_id": row["input_id"],
                "path": row["path"],
                "sha256": row["sha256"],
                "size_bytes": row["size_bytes"],
                "kind": row["kind"],
                "label": None,
                "label_source": None,
            }
        ],
        "model": {
            "model_id": "deepstreaks-vgg6-test",
            "upstream_revision": "2eb648c3de552ec0ec90947d2af8a100f2b67ce1",
            "artifacts": artifacts,
        },
        "preprocessing": {"preprocessing_id": "gray-144", "config": {"resize": [144, 144]}},
        "runtime": {"image": "test-image", "threads": 1, "batch_size": 32},
        "output_path": "predictions.jsonl",
        "plan": {
            "plan_id": "phase-01",
            "plan_sha256": "3a6fb79cca699cd9023d757ad4112ca5b5685680e97d510cae9aad5e011b39fc",
        },
    }
    outputs["request.json"] = request
    prediction_rows = []
    for branch in ("rb", "sl", "kd"):
        prediction_rows.append(
            {
                "schema_version": 1,
                "task_id": "sample",
                "batch_id": "all-inputs",
                "task": "deepstreaks_branches",
                "input_id": row["input_id"],
                "input_sha256": row["sha256"],
                "model_id": "deepstreaks-vgg6-test",
                "upstream_revision": "2eb648c3de552ec0ec90947d2af8a100f2b67ce1",
                "branch": branch,
                "output": {
                    "scores": {"score": 0.4},
                    "localization": None,
                    "raw": {"adapter_score": 0.4},
                },
                "decision": {
                    "threshold": 0.5,
                    "operator": ">",
                    "positive": False,
                    "semantics": branch,
                },
                "duration_seconds": 0.01,
                "error": None,
            }
        )
    outputs["predictions.jsonl"] = "".join(
        json.dumps(item, sort_keys=True) + "\n" for item in prediction_rows
    )
    for name, value in outputs.items():
        path = run / name
        if name.endswith(".jsonl"):
            path.write_text(value)
        else:
            path.write_text(json.dumps(value, sort_keys=True) + "\n")
    source_code = source_identity(root)
    original_config = root / "configs/baselines/deepstreaks.toml"
    config_snapshot = outputs["config.json"]
    manifest = {
        "schema_version": 1,
        "manifest_type": "baseline_run",
        "run_id": "sample",
        "status": "success",
        "task": "deepstreaks_branches",
        "command": "run",
        "plan": {
            "plan_id": "phase-01",
            "plan_sha256": "3a6fb79cca699cd9023d757ad4112ca5b5685680e97d510cae9aad5e011b39fc",
        },
        "created_at_utc": utcnow(),
        "finished_at_utc": utcnow(),
        "config": {
            "path": original_config.relative_to(root).as_posix(),
            "sha256": sha256_file(original_config)[0],
            "normalized_sha256": digest_json(config_snapshot["normalized_config"]),
        },
        "code": source_code,
        "upstream": {
            "repository": "https://github.com/dmitryduev/DeepStreaks",
            "revision": "2eb648c3de552ec0ec90947d2af8a100f2b67ce1",
            "license": "MIT; test-only mock artifact",
            "artifacts": [
                {
                    "path": model_path.relative_to(root).as_posix(),
                    "sha256": model_hash,
                    "size_bytes": model_size,
                    "role": "architecture",
                    "branch": None,
                    "license": "MIT test mock",
                }
            ],
        },
        "environment": environment,
        "inputs": [
            {
                "input_id": row["input_id"],
                "path": row["path"],
                "sha256": row["sha256"],
                "size_bytes": row["size_bytes"],
                "kind": row["kind"],
                "label": row["label"],
                "label_source": row["label_source"],
                "source": row["source"],
            }
        ],
        "outputs": [],
        "errors": [],
    }
    # Each branch request artifact must be provenance-linked; keep the same hashed test bytes.
    manifest["upstream"]["artifacts"] = [
        {
            "path": model_path.relative_to(root).as_posix(),
            "sha256": model_hash,
            "size_bytes": model_size,
            "role": item["role"],
            "branch": item["branch"],
            "license": "MIT test mock",
        }
        for item in artifacts
    ]
    for name in sorted(outputs):
        manifest["outputs"].append(
            file_record(root, run / name, kind=Path(name).stem, media_type="application/json")
        )
    manifest_path = run / "manifest.json"
    write_manifest(manifest_path, manifest)
    return manifest_path


def test_strict_baseline_manifest_rejects_incomplete_values(tmp_path):
    manifest_path = _complete_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    verify_manifest(manifest_path, tmp_path)
    broken = copy.deepcopy(manifest)
    del broken["environment"]
    with pytest.raises(ValueError, match="fields"):
        validate_manifest(broken)
    broken = copy.deepcopy(manifest)
    broken["outputs"][0]["size_bytes"] = "large"
    with pytest.raises(ValueError, match="size"):
        validate_manifest(broken)
    broken = copy.deepcopy(manifest)
    broken["command"] = "not-a-command"
    with pytest.raises(ValueError, match="command"):
        validate_manifest(broken)


def test_baseline_verify_rejects_corruption_and_incomplete_run(tmp_path):
    manifest_path = _complete_manifest(tmp_path)
    prediction_file = manifest_path.parent / "predictions.jsonl"
    prediction_file.write_text(prediction_file.read_text() + "{}\n")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_manifest(manifest_path, tmp_path)

    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "running"
    manifest["finished_at_utc"] = None
    with pytest.raises(ValueError, match="not successful"):
        validate_manifest(manifest, require_success=True)


def test_baseline_verify_checks_recorded_source_inventory(tmp_path):
    manifest_path = _complete_manifest(tmp_path)
    source = tmp_path / "src/indoria/__init__.py"
    source.write_text(source.read_text() + "\n# changed after run\n")
    with pytest.raises(ValueError, match="source inventory integrity mismatch"):
        verify_manifest(manifest_path, tmp_path)


@pytest.mark.parametrize(
    ("record_name", "bad_value", "expected"),
    [
        ("benchmark.json", {"schema_version": 1, "branches": {}}, "benchmark"),
        ("summary.json", {"schema_version": 1}, "summary"),
    ],
)
def test_baseline_verify_rejects_hash_consistent_but_malformed_records(
    tmp_path, record_name, bad_value, expected
):
    manifest_path = _complete_manifest(tmp_path)
    record_path = manifest_path.parent / record_name
    record_path.write_text(json.dumps(bad_value) + "\n")
    manifest = json.loads(manifest_path.read_text())
    for index, output in enumerate(manifest["outputs"]):
        if Path(output["path"]).name == record_name:
            manifest["outputs"][index] = file_record(
                tmp_path,
                record_path,
                kind=Path(record_name).stem,
                media_type="application/json",
            )
    write_manifest(manifest_path, manifest)
    with pytest.raises(ValueError, match=expected):
        verify_manifest(manifest_path, tmp_path)
