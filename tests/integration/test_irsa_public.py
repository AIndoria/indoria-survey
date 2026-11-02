from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.skipif(
    os.getenv("INDORIA_RUN_INTEGRATION") != "1",
    reason="set INDORIA_RUN_INTEGRATION=1 to query public IRSA",
)
def test_public_query_full_fetch_and_offline_replay() -> None:
    from indoria.archive.http import ArchiveClient
    from indoria.archive.irsa import SEARCH, QuerySpec, parse_csv, query_params
    from indoria.config import load_config
    from indoria.images.fits import inspect
    from indoria.provenance.hashing import sha256_file

    root = Path(__file__).parents[2]
    evidence = root / "runs" / ("integration-evidence-" + uuid.uuid4().hex)
    ws = evidence / "workspace"
    ws.mkdir(parents=True)
    shutil.copytree(root / "configs", ws / "configs")
    cfg = load_config(ws / "configs/phase00.toml", ws)
    q = cfg.query
    spec = QuerySpec(
        float(q["ra_deg"]),
        float(q["dec_deg"]),
        datetime.fromisoformat(q["start_utc"]),
        datetime.fromisoformat(q["end_utc"]),
        *[q.get(k) for k in ("field", "ccdid", "qid", "filtercode", "filefracday")],
    )
    client = ArchiveClient(
        ws,
        cfg.raw,
        cfg.cache,
        user_agent=cfg.network["user_agent"],
        attempts=cfg.network["attempts"],
        interval=cfg.network["interval_seconds"],
        timeout=cfg.network["query_timeout_seconds"],
        max_bytes=cfg.network["max_query_bytes"],
    )
    csvpath, csvhash, csvsize = asyncio.run(client.get(SEARCH, query_params(spec)))
    rows = parse_csv(csvpath.read_bytes())
    assert len(rows) == 1
    query = {
        "rows": [r.row for r in rows],
        "metadata": client.last_evidence,
        "sha256": csvhash,
        "size_bytes": csvsize,
    }
    (evidence / "query.json").write_text(json.dumps(query, sort_keys=True) + "\n")
    row = rows[0].row
    url = rows[0].product_url
    client.timeout = cfg.network["product_timeout_seconds"]
    client.max_bytes = cfg.network["max_product_bytes"]
    fits, fh, fs = asyncio.run(client.get(url, kind="science_full", media_type="application/fits"))
    details = inspect(fits, row)
    assert details["selected_image"]["wcs"] and details["timestamps"]
    assert any(
        t["source_type"] == "fits_header" and t["interpretation"] == "exposure_start"
        for t in details["timestamps"]
    )
    assert any(t["source_type"] == "irsa_metadata" for t in details["timestamps"])
    result = {
        "path": fits.relative_to(ws).as_posix(),
        "sha256": fh,
        "size_bytes": fs,
        "metadata_row": row,
        "query_csv_sha256": csvhash,
        "inspection": details,
        "product_request": client.last_evidence,
    }
    (evidence / "fetch.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "status": "success",
        "outputs": [
            {
                "path": "fetch.json",
                "sha256": sha256_file(evidence / "fetch.json")[0],
                "size_bytes": (evidence / "fetch.json").stat().st_size,
            }
        ],
    }
    (evidence / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")

    shutil.rmtree(cfg.cache)
    replay_path = (ws / result["path"]).resolve()
    replay_path.relative_to(ws.resolve())
    assert sha256_file(replay_path) == (fh, fs)
    assert inspect(replay_path, row) == details
    from indoria.provenance.manifests import verify_manifest

    verify_manifest(evidence / "manifest.json", root)
