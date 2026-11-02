from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from indoria.baselines.process import BaselineProcessError, run_request
from indoria.provenance.hashing import sha256_file

ROOT = Path(__file__).parents[2]


def _request_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "workspace"
    root.mkdir()
    input_path = root / "blank.png"
    input_path.write_bytes((ROOT / "data/fixtures/baselines/deepstreaks/blank.png").read_bytes())
    input_hash, input_size = sha256_file(input_path)
    artifact_paths = []
    for name, content, role, branch in (
        ("architecture.json", b"arch", "architecture", None),
        ("rb.weights.h5", b"rb", "weights", "rb"),
        ("sl.weights.h5", b"sl", "weights", "sl"),
        ("kd.weights.h5", b"kd", "weights", "kd"),
    ):
        path = root / name
        path.write_bytes(content)
        digest, size = sha256_file(path)
        artifact_paths.append(
            {
                "role": role,
                "branch": branch,
                "path": name,
                "sha256": digest,
                "size_bytes": size,
            }
        )
    request = {
        "schema_version": 1,
        "task_id": "process-run",
        "batch_id": "batch-1",
        "task": "deepstreaks_branches",
        "inputs": [
            {
                "input_id": "blank",
                "path": "blank.png",
                "sha256": input_hash,
                "size_bytes": input_size,
                "label": None,
                "label_source": None,
                "kind": "synthetic_image_control",
            }
        ],
        "model": {
            "model_id": "deep-vgg6-test",
            "upstream_revision": "2eb648c3de552ec0ec90947d2af8a100f2b67ce1",
            "artifacts": artifact_paths,
        },
        "preprocessing": {"preprocessing_id": "gray-144", "config": {}},
        "runtime": {"image": "deep:test", "threads": 1, "batch_size": 32},
        "output_path": "predictions.jsonl",
        "plan": {"plan_id": "phase-01", "plan_sha256": "a" * 64},
    }
    request_path = root / "request.json"
    request_path.write_text(json.dumps(request))
    run_dir = root / "runs" / "sample"
    run_dir.mkdir(parents=True)
    return root, request_path, run_dir


def _predictions(request: dict) -> str:
    rows = []
    for branch in ("rb", "sl", "kd"):
        score = 0.25
        rows.append(
            {
                "schema_version": 1,
                "task_id": request["task_id"],
                "batch_id": request["batch_id"],
                "task": request["task"],
                "input_id": "blank",
                "input_sha256": request["inputs"][0]["sha256"],
                "model_id": request["model"]["model_id"],
                "upstream_revision": request["model"]["upstream_revision"],
                "branch": branch,
                "output": {"scores": {"score": score}, "localization": None, "raw": {}},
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
    return "".join(json.dumps(row) + "\n" for row in rows)


def test_process_mounts_only_separate_result_directory_writable(tmp_path, monkeypatch):
    root, request_path, run_dir = _request_workspace(tmp_path)
    monkeypatch.setattr("indoria.baselines.process.oci_engine", lambda: "docker")
    monkeypatch.setattr(
        "indoria.baselines.process.image_identity", lambda *_args: "sha256:" + "b" * 64
    )
    captured_output_directory = None
    request = json.loads(request_path.read_text())

    def fake_run(command, **kwargs):
        nonlocal captured_output_directory
        assert "--network=none" in command
        assert "--read-only" in command
        mounts = [
            command[index + 1] for index, value in enumerate(command[:-1]) if value == "--mount"
        ]
        assert len(mounts) == 2
        assert mounts[0].endswith("dst=/workspace,readonly")
        assert mounts[1].endswith("dst=/output")
        captured_output_directory = Path(mounts[1].split("src=", 1)[1].split(",dst=", 1)[0])
        assert captured_output_directory != run_dir
        (captured_output_directory / "predictions.jsonl").write_text(_predictions(request))
        (captured_output_directory / "benchmark.json").write_text("{}\n")
        (captured_output_directory / "container-environment.json").write_text("{}\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("indoria.baselines.process.subprocess.run", fake_run)
    predictions, evidence, identity = run_request(
        root, run_dir, request_path, image="deep:test", timeout_seconds=30
    )
    assert len(predictions) == 3
    assert evidence["network"] == "none"
    assert identity == "sha256:" + "b" * 64
    assert (run_dir / "predictions.jsonl").is_file()
    assert (run_dir / "benchmark.json").is_file()
    assert (run_dir / "container-environment.json").is_file()
    assert captured_output_directory is not None and not captured_output_directory.exists()


def test_process_timeout_cleans_temporary_outputs_without_publishing(tmp_path, monkeypatch):
    root, request_path, run_dir = _request_workspace(tmp_path)
    monkeypatch.setattr("indoria.baselines.process.oci_engine", lambda: "docker")
    monkeypatch.setattr(
        "indoria.baselines.process.image_identity", lambda *_args: "sha256:" + "b" * 64
    )
    captured_output_directory = None

    def timed_out(command, **kwargs):
        nonlocal captured_output_directory
        mount = command[command.index("--mount", command.index("--mount") + 1) + 1]
        captured_output_directory = Path(mount.split("src=", 1)[1].split(",dst=", 1)[0])
        raise subprocess.TimeoutExpired(command, 0.01)

    monkeypatch.setattr("indoria.baselines.process.subprocess.run", timed_out)
    with pytest.raises(BaselineProcessError, match="deadline exceeded"):
        run_request(root, run_dir, request_path, image="deep:test", timeout_seconds=1)
    assert captured_output_directory is not None and not captured_output_directory.exists()
    assert sorted(path.name for path in run_dir.iterdir()) == []
    assert request_path.is_file()
