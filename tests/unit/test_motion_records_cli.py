import json
from pathlib import Path

import pytest

from indoria.cli.main import main
from indoria.errors import (
    ArchiveError,
    ConfigurationError,
    FitsError,
    OfflineError,
    ReplayError,
    SelectionError,
)
from indoria.experiments.schemas import validate_record


def _call(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    captured = capsys.readouterr()
    return exc.value.code, json.loads(captured.err)


def test_fixture_observation_manifest_is_strictly_validated_and_rejects_incomplete_values():
    fixture = Path(__file__).parents[2] / "data/fixtures/phase02/observation-set.json"
    value = json.loads(fixture.read_text())
    assert validate_record(value, require_success=True) is value
    missing = dict(value)
    missing.pop("set_quality")
    with pytest.raises(ValueError, match="fields"):
        validate_record(missing)
    malformed = json.loads(json.dumps(value))
    malformed["exposures"][0]["midpoint_tai_mjd"] = "later"
    malformed.pop("record_id")
    # Re-sealing an untrusted structurally bad record must still fail validation.
    from indoria.experiments.schemas import canonical_sha256

    malformed["record_id"] = "sha256:" + canonical_sha256(malformed)
    with pytest.raises(ValueError, match="exposure time/seeing"):
        validate_record(malformed)


def test_cli_argument_and_replay_failures_are_structured_json(tmp_path, capsys):
    code, error = _call(["motion"], capsys)
    assert code == 2 and error["status"] == "failed"

    code, error = _call(
        ["--workspace", str(tmp_path), "motion", "replay", "--manifest", "missing.json"], capsys
    )
    assert code == ReplayError.exit_code and error["error"] == ReplayError.code

    code, error = _call(
        ["--workspace", str(tmp_path), "motion", "detect-link", "--observations", "obs.json"],
        capsys,
    )
    assert code == ConfigurationError.exit_code and error["error"] == ConfigurationError.code

    code, error = _call(
        [
            "--workspace",
            str(tmp_path),
            "motion",
            "detect-link",
            "--observations",
            "obs.json",
            "--prepared-exposures",
            "caller-state.json",
        ],
        capsys,
    )
    assert code == ConfigurationError.exit_code and error["error"] == ConfigurationError.code

    code, error = _call(
        [
            "--workspace",
            str(tmp_path),
            "motion",
            "evaluate",
            "--truth",
            "t.json",
            "--run-manifest",
            "r.json",
        ],
        capsys,
    )
    assert code == FitsError.exit_code and error["status"] == "failed"


@pytest.mark.parametrize(
    "error_type,expected_code,expected_exit",
    [
        (SelectionError, SelectionError.code, SelectionError.exit_code),
        (ArchiveError, ArchiveError.code, ArchiveError.exit_code),
        (OfflineError, OfflineError.code, OfflineError.exit_code),
        (FitsError, FitsError.code, FitsError.exit_code),
        (RuntimeError, "internal_error", 1),
    ],
)
def test_cli_domain_and_unexpected_failures_have_stable_json(
    monkeypatch, tmp_path, capsys, error_type, expected_code, expected_exit
):
    import indoria.cli.motion

    def fail(*args, **kwargs):
        raise error_type("injected failure")

    monkeypatch.setattr(indoria.cli.motion, "run_motion", fail)
    code, error = _call(
        ["--workspace", str(tmp_path), "motion", "replay", "--manifest", "x.json"], capsys
    )
    assert code == expected_exit
    assert error["status"] == "failed" and error["error"] == expected_code


def test_cli_interruption_returns_130_and_structured_json(monkeypatch, tmp_path, capsys):
    import indoria.cli.motion

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(indoria.cli.motion, "run_motion", interrupt)
    code, error = _call(
        ["--workspace", str(tmp_path), "motion", "replay", "--manifest", "x.json"], capsys
    )
    assert code == 130 and error == {
        "schema_version": 1,
        "status": "interrupted",
        "error": "interrupted",
    }


def test_cli_failed_run_persists_safe_failure_manifest(tmp_path, capsys):
    source = Path(__file__).parents[2] / "configs/phase02/detect-link.toml"
    config_dir = tmp_path / "configs/phase02"
    config_dir.mkdir(parents=True)
    (config_dir / "detect-link.toml").write_bytes(source.read_bytes())
    code, error = _call(
        [
            "--workspace",
            str(tmp_path),
            "--run-id",
            "failed-workflow",
            "motion",
            "detect-link",
            "--config",
            "configs/phase02/detect-link.toml",
            "--observations",
            "missing-observation-set.json",
        ],
        capsys,
    )
    assert code == FitsError.exit_code and error["error"] == FitsError.code
    manifest = json.loads((tmp_path / "runs/phase02/failed-workflow/manifest.json").read_text())
    assert validate_record(manifest)["status"] == "failed"
    assert manifest["error"] == FitsError.code
    assert {x["kind"] for x in manifest["outputs"]} == {"failure_evidence"}


def test_cli_acquisition_reports_bounded_candidate_failure(monkeypatch, tmp_path, capsys):
    import indoria.cli.motion

    source = Path(__file__).parents[2] / "configs/phase02/acquire.toml"
    config_dir = tmp_path / "configs/phase02"
    config_dir.mkdir(parents=True)
    (config_dir / "acquire.toml").write_bytes(source.read_bytes())

    async def no_usable_window(*args, **kwargs):
        return {"selected": None, "status": "candidate_window_cap_exhausted"}

    monkeypatch.setattr(indoria.cli.motion, "_acquire", no_usable_window)
    code, error = _call(
        [
            "--workspace",
            str(tmp_path),
            "--run-id",
            "bounded-acquisition-failure",
            "motion",
            "acquire",
            "--config",
            "configs/phase02/acquire.toml",
        ],
        capsys,
    )
    assert code == FitsError.exit_code and error["error"] == FitsError.code
    assert error["message"] == "candidate_window_cap_exhausted"
