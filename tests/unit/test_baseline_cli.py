from __future__ import annotations

import json

import pytest

from indoria.provenance.hashing import sha256_file
from tools import baselines


def _error(capsys, call, expected_code, expected_exit):
    assert call() == expected_exit
    payload = json.loads(capsys.readouterr().err)
    assert payload["status"] in {"failed", "interrupted"}
    assert payload["error"] == expected_code


def test_baseline_cli_reports_argument_config_and_missing_asset_failures_as_json(tmp_path, capsys):
    _error(capsys, lambda: baselines.main(["unknown"]), "configuration_error", 2)
    _error(
        capsys,
        lambda: baselines.main(["--workspace", str(tmp_path), "run", "--config", "missing.toml"]),
        "configuration_error",
        2,
    )


def test_baseline_cli_reports_unexpected_failure_and_interrupt_as_json(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(
        baselines,
        "run_baseline",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("unexpected")),
    )
    _error(
        capsys,
        lambda: baselines.main(["--workspace", str(tmp_path), "run", "--config", "anything.toml"]),
        "internal_error",
        1,
    )
    monkeypatch.setattr(
        baselines,
        "run_baseline",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    _error(
        capsys,
        lambda: baselines.main(["--workspace", str(tmp_path), "run", "--config", "anything.toml"]),
        "interrupted",
        130,
    )


def test_core_runtime_has_no_legacy_tensorflow_or_keras_distribution():
    from importlib.metadata import distributions

    names = {dist.metadata.get("Name", "").lower().replace("_", "-") for dist in distributions()}
    assert not any(name == "tensorflow" or name.startswith("tensorflow-") for name in names)
    assert not any(name == "keras" or name.startswith("keras-") for name in names)


def test_prepare_refuses_network_without_explicit_flag(tmp_path):
    with pytest.raises(baselines.BaselineCLIError, match="explicit --allow-download"):
        baselines.prepare(tmp_path, "braai", allow_download=False, build=False)


def test_prepare_asset_publication_is_no_clobber_and_preserves_corruption(tmp_path):
    source = tmp_path / "source.bin"
    target = tmp_path / "cache" / "model.bin"
    source.write_bytes(b"frozen model bytes")
    baselines._copy_verified(source, target, sha256_file(source)[0])
    assert target.read_bytes() == source.read_bytes()

    target.write_bytes(b"corrupt existing bytes")
    with pytest.raises(baselines.BaselineCLIError, match="existing cache asset differs"):
        baselines._copy_verified(source, target, sha256_file(source)[0])
    assert target.read_bytes() == b"corrupt existing bytes"
