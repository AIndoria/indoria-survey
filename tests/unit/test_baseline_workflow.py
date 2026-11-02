from __future__ import annotations

import json
import shutil
from pathlib import Path

from indoria.baselines.records import verify_manifest
from indoria.provenance.hashing import sha256_file
from tools import baselines

ROOT = Path(__file__).parents[2]


def test_mocked_prepare_run_verify_and_relocated_offline_replay(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    (root / "configs/baselines").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "data/raw/baselines/deepstreaks/models").mkdir(parents=True)
    shutil.copytree(ROOT / "src/indoria", root / "src/indoria")
    shutil.copytree(ROOT / "baselines", root / "baselines")
    shutil.copytree(ROOT / "data/fixtures/baselines", root / "data/fixtures/baselines")
    shutil.copyfile(ROOT / "uv.lock", root / "uv.lock")
    shutil.copyfile(ROOT / "pyproject.toml", root / "pyproject.toml")
    model_dir = root / "data/raw/baselines/deepstreaks"
    (model_dir / "UPSTREAM-MIT-LICENSE.txt").write_text("MIT test notice\n")
    (model_dir / "source").mkdir()
    (model_dir / "source/eval.py").write_text("frozen evaluator reference\n")

    revision = "d" * 40
    architecture_name = "mock-vgg6.architecture.json"
    architecture = model_dir / "models" / architecture_name
    architecture.write_text('{"class_name":"Sequential"}\n')
    weights = {
        "rb": "mock-rb.weights.h5",
        "sl": "mock-sl.weights.h5",
        "kd": "mock-kd.weights.h5",
    }
    for branch, filename in weights.items():
        (model_dir / "models" / filename).write_bytes((branch + " weights").encode())
    arch_sha = sha256_file(architecture)[0]
    monkeypatch.setattr(baselines, "DEEP_REV", revision)
    monkeypatch.setattr(baselines, "DEEP_ARCH", architecture_name)
    monkeypatch.setattr(baselines, "DEEP_ARCH_SHA", arch_sha)
    monkeypatch.setattr(
        baselines,
        "DEEP_FILES",
        {
            filename: ("weights", branch, sha256_file(model_dir / "models" / filename)[0])
            for branch, filename in weights.items()
        },
    )
    config = {
        "plan_id": "phase-01",
        "plan_sha256": baselines.PLAN_SHA256,
        "task": "deepstreaks_branches",
        "model_id": "mock-deepstreaks-vgg6",
        "upstream_repository": "https://github.com/dmitryduev/DeepStreaks",
        "upstream_revision": revision,
        "license": "MIT mock for offline composition test",
        "dataset_manifest": "data/fixtures/baselines/deepstreaks-inputs.json",
        "model_directory": "data/raw/baselines/deepstreaks/models",
        "preprocessing_id": "deepstreaks-vgg6-grayscale-bilinear-144-v1",
        "image": "mock/deepstreaks:test",
        "timeout_seconds": 60,
        "threads": 1,
        "batch_sizes": [1, 32],
        "warmup_calls": 1,
        "measured_repeats": 10,
        "diagnostic_threshold": 0.5,
    }
    config_path = root / "configs/baselines/mock.toml"
    config_path.write_text(
        "\n".join(
            f"{key} = {json.dumps(value) if isinstance(value, (str, list)) else str(value).lower() if isinstance(value, bool) else value}"
            for key, value in config.items()
        )
        + "\n"
    )

    def model_artifacts(_root, _config):
        records = [
            {
                "role": "architecture",
                "branch": None,
                "path": architecture.relative_to(root).as_posix(),
                "sha256": sha256_file(architecture)[0],
                "size_bytes": architecture.stat().st_size,
            }
        ]
        for branch, filename in weights.items():
            path = model_dir / "models" / filename
            records.append(
                {
                    "role": "weights",
                    "branch": branch,
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path)[0],
                    "size_bytes": path.stat().st_size,
                }
            )
        return records

    monkeypatch.setattr(baselines, "_model_artifacts", model_artifacts)

    def upstream_artifacts(_root, _config, artifacts):
        result = [
            {
                "path": item["path"],
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
                "role": item["role"],
                "branch": item["branch"],
                "license": "MIT mock license",
            }
            for item in artifacts
        ]
        for path, role in (
            (model_dir / "UPSTREAM-MIT-LICENSE.txt", "source"),
            (model_dir / "source/eval.py", "source"),
        ):
            result.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path)[0],
                    "size_bytes": path.stat().st_size,
                    "role": role,
                    "branch": None,
                    "license": "MIT mock source",
                }
            )
        return result

    monkeypatch.setattr(baselines, "_all_upstream_artifacts", upstream_artifacts)
    monkeypatch.setattr(baselines, "oci_engine", lambda: "/usr/bin/docker")
    monkeypatch.setattr(baselines, "image_identity", lambda _engine, _image: "sha256:" + "a" * 64)

    def mock_runner(_root, run_dir, request_path, *, image, timeout_seconds):
        request = json.loads(request_path.read_text())
        predictions = []
        for item in request["inputs"]:
            for branch in ("rb", "sl", "kd"):
                predictions.append(
                    {
                        "schema_version": 1,
                        "task_id": request["task_id"],
                        "batch_id": request["batch_id"],
                        "task": request["task"],
                        "input_id": item["input_id"],
                        "input_sha256": item["sha256"],
                        "model_id": request["model"]["model_id"],
                        "upstream_revision": request["model"]["upstream_revision"],
                        "branch": branch,
                        "output": {
                            "scores": {"score": 0.4},
                            "localization": None,
                            "raw": {"adapter_score": 0.4, "upstream_reference_score": 0.4},
                        },
                        "decision": {
                            "threshold": 0.5,
                            "operator": ">",
                            "positive": False,
                            "semantics": branch,
                        },
                        "duration_seconds": 0.001,
                        "error": None,
                    }
                )
        batch = {
            "warmup_calls": 1,
            "measured_calls": 10,
            "latency_seconds": [0.001] * 10,
            "median_seconds": 0.001,
            "p95_seconds": 0.001,
            "images_per_second": 1000.0,
            "unique_inputs": len(request["inputs"]),
            "cycled_for_throughput": False,
        }
        batch32 = {**batch, "images_per_second": 32000.0, "cycled_for_throughput": True}
        (run_dir / "benchmark.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "preprocessing_seconds": [0.001] * len(request["inputs"]),
                    "preprocessing_max_abs_difference": 0.0,
                    "score_max_abs_difference": 0.0,
                    "threads": 1,
                    "branches": {
                        branch: {
                            "model_load_seconds": 0.01,
                            "batch_sizes": {"1": batch, "32": batch32},
                        }
                        for branch in ("rb", "sl", "kd")
                    },
                    "container_elapsed_seconds": 1.0,
                    "peak_memory_bytes": None,
                    "peak_memory_status": "unavailable",
                }
            )
        )
        (run_dir / "container-environment.json").write_text(
            json.dumps(
                {
                    "python": "3.6.15",
                    "platform": "mock-linux",
                    "architecture": "x86_64",
                    "dependencies": {"tensorflow": "1.12.0"},
                    "threads": 1,
                    "device": "cpu",
                    "requirements_lock_sha256": sha256_file(
                        root / "baselines/deepstreaks/requirements.lock"
                    )[0],
                }
            )
            + "\n"
        )
        return predictions, {"returncode": 0, "stdout": "", "stderr": ""}, "sha256:" + "a" * 64

    monkeypatch.setattr(baselines, "run_request", mock_runner)
    result = baselines.run_baseline(root, config_path, "mock-full-workflow")
    manifest_path = root / result["manifest"]
    verified = verify_manifest(manifest_path, root)
    assert verified["status"] == "success"
    assert len(json.loads((manifest_path.parent / "summary.json").read_text())["metrics"]) == 3

    relocated = tmp_path / "elsewhere" / "copied-workspace"
    relocated.parent.mkdir()
    shutil.copytree(root, relocated)
    (relocated / "data/cache").mkdir(parents=True)
    assert (
        verify_manifest(relocated / result["manifest"], relocated)["run_id"] == "mock-full-workflow"
    )
    for record in relocated.rglob("*.json"):
        assert str(root) not in record.read_text()
