import json
from pathlib import Path

import pytest

from indoria.provenance.manifests import (
    validate_fixture_manifest,
    validate_run_manifest,
    verify_manifest,
)


def test_replay_rejects_structurally_incomplete_manifest_that_looked_successful(tmp_path):
    run = tmp_path / "runs/x"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "success", "outputs": []})
    )
    with pytest.raises(ValueError, match="fields"):
        verify_manifest(run / "manifest.json", tmp_path)


def test_replay_rejects_unsafe_path_even_with_valid_hash_fields():
    value = {
        "schema_version": 1,
        "status": "success",
        "run_id": "x",
        "command": "query",
        "arguments": {
            "workspace": ".",
            "config": "configs/phase00.toml",
            "run_id": "x",
            "debug": False,
            "command": "query",
            "offline": False,
            "refresh": False,
        },
        "started_at_utc": "2026-11-01T00:00:00Z",
        "finished_at_utc": "2026-11-01T00:00:01Z",
        "config_sha256": "a" * 64,
        "inputs": [],
        "outputs": [{"path": "../config.json", "sha256": "a" * 64, "size_bytes": 1}],
        "parents": [],
        "warnings": [],
        "error_code": None,
    }
    with pytest.raises(ValueError, match="output record"):
        validate_run_manifest(value)


def test_run_schema_rejects_wrong_command_contract():
    value = {
        "schema_version": 1,
        "status": "success",
        "run_id": "x",
        "command": "query",
        "arguments": {
            "workspace": ".",
            "config": "configs/phase00.toml",
            "run_id": "x",
            "debug": False,
            "command": "query",
            "offline": False,
            "refresh": False,
        },
        "started_at_utc": "2026-11-01T00:00:00Z",
        "finished_at_utc": "2026-11-01T00:00:01Z",
        "config_sha256": "a" * 64,
        "inputs": [],
        "outputs": [
            {"path": "config.json", "sha256": "a" * 64, "size_bytes": 1},
            {"path": "environment.json", "sha256": "b" * 64, "size_bytes": 1},
            {"path": "query.json", "sha256": "c" * 64, "size_bytes": 1},
        ],
        "parents": [],
        "warnings": [],
        "error_code": None,
    }
    with pytest.raises(ValueError, match="metadata artifact"):
        validate_run_manifest(value)


def test_fixture_schema_rejects_missing_or_untrusted_fields(tmp_path):
    root = Path(__file__).parents[2]
    fixture = json.loads((root / "data/fixtures/ztf-science/manifest.json").read_text())
    validate_fixture_manifest(fixture)
    del fixture["metadata_row"]
    with pytest.raises(ValueError, match="fields"):
        validate_fixture_manifest(fixture)


def test_fixture_schema_rejects_path_injection(tmp_path):
    root = Path(__file__).parents[2]
    fixture = json.loads((root / "data/fixtures/ztf-science/manifest.json").read_text())
    fixture["files"]["science-32.fits"]["path"] = "../../outside.fits"
    with pytest.raises(ValueError, match="file record"):
        validate_fixture_manifest(fixture)
