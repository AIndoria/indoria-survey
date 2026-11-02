from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import httpx
import pytest

from indoria.cli import main as cli_module
from indoria.provenance.hashing import sha256_file


def _fixture_root() -> Path:
    return Path(__file__).parents[2] / "data/fixtures/ztf-science"


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.copytree(Path(__file__).parents[2] / "configs", workspace / "configs")
    config = workspace / "configs/phase00.toml"
    config.write_text(
        config.read_text().replace("interval_seconds = 1.0", "interval_seconds = 0.0")
    )
    return workspace


def _mock_transport():
    fixture = _fixture_root()
    metadata = (fixture / "metadata.csv").read_bytes()
    fits = (fixture / "science-32.fits").read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/ibe/search/"):
            return httpx.Response(
                200, headers={"content-type": "text/csv"}, content=metadata, request=request
            )
        return httpx.Response(
            200, headers={"content-type": "application/fits"}, content=fits, request=request
        )

    return httpx.MockTransport(handler)


def test_mocked_query_fetch_inspect_replay_and_fetched_run_relocation(tmp_path, capsys):
    workspace = _workspace(tmp_path)
    transport = _mock_transport()

    cli_module.main(
        ["--workspace", str(workspace), "--run-id", "query-one", "query"], transport=transport
    )
    query_result = json.loads(capsys.readouterr().out)
    assert query_result["status"] == "success"
    query_run = workspace / "runs/query-one"
    query_manifest = json.loads((query_run / "manifest.json").read_text())
    metadata_artifact = query_manifest["inputs"][0]
    assert metadata_artifact["kind"] == "metadata_csv"
    assert metadata_artifact["source_service"] == "irsa_ztf"

    cli_module.main(
        [
            "--workspace",
            str(workspace),
            "--run-id",
            "fetch-one",
            "fetch",
            "--query-run",
            "runs/query-one",
        ],
        transport=transport,
    )
    fetch_result = json.loads(capsys.readouterr().out)
    assert fetch_result["status"] == "success"
    fetch_run = workspace / "runs/fetch-one"
    fetch_manifest = json.loads((fetch_run / "manifest.json").read_text())
    inspection_record = json.loads((fetch_run / "inspection.json").read_text())
    assert len(fetch_manifest["inputs"]) == 2
    assert inspection_record["product_artifact"]["parent_artifact_ids"] == [
        metadata_artifact["artifact_id"]
    ]

    environment = json.loads((fetch_run / "environment.json").read_text())
    assert environment["python"] and environment["platform"]
    assert environment["indoria_version"]
    assert environment["dependency_versions"]["astropy"]
    assert len(environment["uv_lock_sha256"]) == 64
    assert environment["source"]["source_hashes"]
    assert environment["source"]["source_digest"]
    assert environment["normalized_config_sha256"]
    assert fetch_manifest["outputs"]

    moved = tmp_path / "different-parent" / "copied-workspace"
    moved.parent.mkdir()
    shutil.copytree(workspace, moved)
    shutil.rmtree(moved / "data/cache", ignore_errors=True)
    cli_module.main(
        [
            "--workspace",
            str(moved),
            "--run-id",
            "replay-one",
            "replay",
            "--manifest",
            "runs/fetch-one/manifest.json",
        ]
    )
    replay_result = json.loads(capsys.readouterr().out)
    assert replay_result["status"] == "success"
    assert replay_result["result"]["inspection"] == inspection_record["inspection"]
    assert sha256_file(moved / inspection_record["product_artifact"]["relative_path"]) == (
        inspection_record["product_artifact"]["sha256"],
        inspection_record["product_artifact"]["size_bytes"],
    )
    original_text = str(workspace)
    for record in moved.rglob("*.json"):
        assert original_text not in record.read_text()


def _assert_cli_error(capsys, operation, expected_code: str, expected_exit: int):
    with pytest.raises(SystemExit) as exc:
        operation()
    assert exc.value.code == expected_exit
    payload = json.loads(capsys.readouterr().err)
    assert payload["schema_version"] == 1
    assert payload["status"] in {"failed", "interrupted"}
    assert payload["error"] == expected_code


def test_cli_argument_config_selection_and_archive_errors_are_json(tmp_path, capsys):
    _assert_cli_error(
        capsys, lambda: cli_module.main(["query", "--unknown"]), "configuration_error", 2
    )

    workspace = _workspace(tmp_path)
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            ["--workspace", str(workspace), "--config", "missing.toml", "query"]
        ),
        "configuration_error",
        2,
    )
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            [
                "--workspace",
                str(workspace),
                "--run-id",
                "bad-selection",
                "fetch",
                "--query-run",
                "runs/missing",
            ]
        ),
        "selection_error",
        2,
    )

    transport = httpx.MockTransport(lambda request: httpx.Response(404, request=request))
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            ["--workspace", str(workspace), "--run-id", "archive-failure", "query"],
            transport=transport,
        ),
        "archive_error",
        3,
    )


def test_cli_offline_fits_replay_unexpected_and_interrupt_errors_are_json(
    tmp_path, capsys, monkeypatch
):
    workspace = _workspace(tmp_path)
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            ["--workspace", str(workspace), "--run-id", "offline-fail", "query", "--offline"]
        ),
        "offline_cache_miss",
        4,
    )

    broken_fits = workspace / "broken.fits"
    broken_fits.write_bytes(b"not a FITS file")
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            [
                "--workspace",
                str(workspace),
                "--run-id",
                "fits-fail",
                "inspect",
                "--fits",
                "broken.fits",
            ]
        ),
        "fits_error",
        5,
    )

    malformed = workspace / "bad-fixture.json"
    malformed.write_text(json.dumps({"schema_version": 1, "manifest_type": "fixture"}))
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            [
                "--workspace",
                str(workspace),
                "--run-id",
                "replay-fail",
                "replay",
                "--manifest",
                "bad-fixture.json",
            ]
        ),
        "replay_error",
        5,
    )

    def fail(*_args, **_kwargs):
        raise RuntimeError("unexpected fixture failure")

    monkeypatch.setattr(cli_module, "_run_query", fail)
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            ["--workspace", str(workspace), "--run-id", "internal-fail", "query"]
        ),
        "internal_error",
        1,
    )

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "_run_query", interrupt)
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(["--workspace", str(workspace), "--run-id", "interrupt", "query"]),
        "interrupted",
        130,
    )


def test_cli_corrupt_cache_returns_integrity_error_json(tmp_path, capsys):
    workspace = _workspace(tmp_path)
    cli_module.main(
        ["--workspace", str(workspace), "--run-id", "cache-fill", "query"],
        transport=_mock_transport(),
    )
    assert json.loads(capsys.readouterr().out)["status"] == "success"
    index = next((workspace / "data/cache").glob("*.json"))
    record = json.loads(index.read_text())
    (workspace / record["path"]).write_bytes(b"tampered")
    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            ["--workspace", str(workspace), "--run-id", "cache-corrupt", "query", "--offline"]
        ),
        "integrity_error",
        4,
    )


def test_cli_operation_deadline_is_structured_json(tmp_path, capsys):
    workspace = _workspace(tmp_path)
    config = workspace / "configs/phase00.toml"
    config.write_text(
        config.read_text().replace("query_timeout_seconds = 60", "query_timeout_seconds = 1")
    )

    async def slow_response(request):
        await asyncio.sleep(2)
        return httpx.Response(200, content=b"pid,ok\n", request=request)

    _assert_cli_error(
        capsys,
        lambda: cli_module.main(
            ["--workspace", str(workspace), "--run-id", "deadline", "query"],
            transport=httpx.MockTransport(slow_response),
        ),
        "deadline_exceeded",
        3,
    )
