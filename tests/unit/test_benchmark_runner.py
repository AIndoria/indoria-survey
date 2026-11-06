import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

from indoria.benchmark.runner import run_case
from indoria.benchmark.schemas import seal_record
from indoria.provenance.storage import atomic_json


def _artifact(root, rel, kind, media="application/json"):
    path = root / rel
    return {
        "path": rel,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "kind": kind,
        "media_type": media,
    }


def test_failed_case_is_sealed_without_vault_inputs(monkeypatch, tmp_path):
    from indoria.benchmark import runner

    root = tmp_path
    bundle = root / "bundle"
    (bundle / "data").mkdir(parents=True)
    (bundle / "configs/phase02").mkdir(parents=True)
    (bundle / "runs").mkdir()
    (bundle / "data/obs.json").write_text("{}\n")
    (bundle / "configs/phase02/detect-link.toml").write_text("[frozen]\n")
    inputs = [
        _artifact(bundle, "data/obs.json", "observation_set"),
        _artifact(
            bundle, "configs/phase02/detect-link.toml", "accepted_engine_config", "application/toml"
        ),
    ]
    record = seal_record(
        {
            "schema_name": "blind_bundle",
            "schema_version": 1,
            "status": "success",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "case_id": "neutral-case",
            "observation_set": "data/obs.json",
            "config": "configs/phase02/detect-link.toml",
            "inputs": inputs,
            "engine_head": "a" * 40,
            "engine_plan_sha256": "b" * 64,
        }
    )
    atomic_json(bundle / "bundle.json", record)
    monkeypatch.setattr(
        runner,
        "source_identity",
        lambda _source: {"git_dirty": False, "git_head": "a" * 40},
    )
    monkeypatch.setattr(
        runner,
        "load_phase02_config",
        lambda *_: SimpleNamespace(values={"plan": {"sha256": "b" * 64}}),
    )
    descriptor = _artifact(root, "bundle/bundle.json", "blind_bundle")
    monkeypatch.setattr(
        runner,
        "run_blind_case",
        lambda *a, **k: {
            "status": "failed",
            "exit_code": 2,
            "stdout": "",
            "stderr": json.dumps({"error": "phase02_error", "message": "fixture failure"}),
            "command": ["bwrap"],
        },
    )
    result = run_case(
        root,
        {"case_id": "neutral-case", "bundle": descriptor},
        source=root,
        python="unused",
        result_dir=root / "results",
    )
    assert result["status"] == "failed"
    assert result["failure_code"] == "phase02_error"
    assert result["process"]["vault_mount"] is False
    assert result["process"]["environment_whitelist"] == [
        "PATH",
        "LANG",
        "LC_ALL",
        "PYTHONHASHSEED",
    ]
    assert "object_number" not in json.dumps(result).lower()
