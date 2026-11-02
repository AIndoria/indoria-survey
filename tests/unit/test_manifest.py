import json

import pytest

from indoria.provenance.manifests import verify_manifest


def test_replay_rejects_incomplete_manifest(tmp_path):
    p = tmp_path / "runs/x"
    p.mkdir(parents=True)
    (p / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "status": "running", "outputs": []})
    )
    with pytest.raises(ValueError):
        verify_manifest(p / "manifest.json", tmp_path)


def test_replay_checks_output_digest(tmp_path):

    p = tmp_path / "runs/x"
    p.mkdir(parents=True)
    (p / "a").write_text("wrong")
    m = {
        "schema_version": 1,
        "status": "success",
        "outputs": [{"path": "a", "sha256": "0" * 64, "size_bytes": 5}],
    }
    (p / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        verify_manifest(p / "manifest.json", tmp_path)
