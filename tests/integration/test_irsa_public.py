from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import httpx
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.skipif(
    os.getenv("INDORIA_RUN_INTEGRATION") != "1",
    reason="set INDORIA_RUN_INTEGRATION=1 to query public IRSA",
)
def test_public_query_full_fetch_and_offline_manifest_replay(tmp_path, capsys) -> None:
    from indoria.cli.main import main
    from indoria.provenance.hashing import sha256_file
    from indoria.provenance.manifests import verify_manifest

    source = Path(__file__).parents[2]
    evidence = source / "runs" / ("integration-evidence-" + uuid.uuid4().hex)
    workspace = evidence / "workspace"
    workspace.mkdir(parents=True)
    shutil.copytree(source / "configs", workspace / "configs")

    main(["--workspace", str(workspace), "--run-id", "live-query", "query"])
    query_output = json.loads(capsys.readouterr().out)
    assert query_output["status"] == "success"
    query_run = workspace / "runs/live-query"
    query_manifest = verify_manifest(query_run / "manifest.json", workspace)
    query_record = json.loads((query_run / "query.json").read_text())
    assert query_record["count"] == 1
    assert len(query_manifest["inputs"]) == 1
    metadata_artifact = query_manifest["inputs"][0]
    assert metadata_artifact == query_record["metadata_artifact"]
    assert metadata_artifact["request_evidence"]["cache_hit"] is False

    main(
        [
            "--workspace",
            str(workspace),
            "--run-id",
            "live-fetch",
            "fetch",
            "--query-run",
            "runs/live-query",
            "--row",
            "0",
        ]
    )
    capsys.readouterr()
    fetch_run = workspace / "runs/live-fetch"
    fetch_manifest = verify_manifest(fetch_run / "manifest.json", workspace)
    record = json.loads((fetch_run / "inspection.json").read_text())
    row = record["metadata_row"]
    product = record["product_artifact"]
    assert fetch_manifest["parents"][0]["manifest_sha256"] == record["query_manifest_sha256"]
    assert fetch_manifest["inputs"][0] == metadata_artifact
    assert fetch_manifest["inputs"][1] == product
    assert product["parent_artifact_ids"] == [metadata_artifact["artifact_id"]]
    assert product["selected_row_identity"]["pid"] == row["pid"]
    assert product["request_evidence"]["cache_hit"] is False
    assert sha256_file(workspace / product["relative_path"]) == (
        product["sha256"],
        product["size_bytes"],
    )
    details = record["inspection"]
    assert details["selected_image"]["wcs"]
    assert any(
        timestamp["source_type"] == "fits_header"
        and timestamp["interpretation"] == "exposure_start"
        for timestamp in details["timestamps"]
    )
    assert any(timestamp["source_type"] == "irsa_metadata" for timestamp in details["timestamps"])
    assert fetch_manifest["outputs"]

    shutil.rmtree(workspace / "data/cache", ignore_errors=True)
    fail_if_network = httpx.MockTransport(
        lambda request: (_ for _ in ()).throw(
            AssertionError(f"replay attempted network: {request.url}")
        )
    )
    main(
        [
            "--workspace",
            str(workspace),
            "--run-id",
            "offline-replay",
            "replay",
            "--manifest",
            "runs/live-fetch/manifest.json",
        ],
        transport=fail_if_network,
    )
    replay_output = json.loads(capsys.readouterr().out)
    assert replay_output["status"] == "success"
    assert replay_output["result"]["inspection"] == details
    assert evidence.exists()
