import hashlib
import json
import shutil
from pathlib import Path

import httpx

from indoria.benchmark.config import load_config
from indoria.benchmark.discovery import run_object_discovery
from indoria.benchmark.object_pool import SBDB_FIELDS, run_object_pool
from indoria.benchmark.schemas import seal_record, validate_record
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PROJECT = Path(__file__).resolve().parents[2]


def test_synthetic_sbdb_pool_to_committed_discovery_freeze(monkeypatch, tmp_path):
    config_dir = tmp_path / "configs/phase03"
    config_dir.mkdir(parents=True)
    shutil.copyfile(PROJECT / "configs/phase03/object-aware.toml", config_dir / "object-aware.toml")
    (tmp_path / "configs/phase02").mkdir(parents=True)
    shutil.copyfile(
        PROJECT / "configs/phase02/detect-link.toml", tmp_path / "configs/phase02/detect-link.toml"
    )
    exclusions = tmp_path / "data/reference/phase03-object-aware-exposure-exclusions.json"
    exclusions.parent.mkdir(parents=True)
    shutil.copyfile(
        PROJECT / "data/reference/phase03-object-aware-exposure-exclusions.json", exclusions
    )
    config = load_config(config_dir / "object-aware.toml", tmp_path)
    # Preserve the validated production envelope while avoiding wall-clock
    # sleeps in this synthetic, socket-blocked source lifecycle test.
    config.raw["truth"]["request_interval_seconds"] = 0.0

    def source_identity(_root):
        return {
            "git_dirty": False,
            "git_head": "a" * 40,
            "source_inventory": {"synthetic": "phase03-object-aware-lifecycle"},
        }

    monkeypatch.setattr("indoria.benchmark.object_pool.source_identity", source_identity)
    monkeypatch.setattr(
        "indoria.benchmark.object_pool.environment_identity", lambda _root: {"synthetic": True}
    )
    monkeypatch.setattr("indoria.experiments.provenance.source_identity", source_identity)

    rows = []
    number = 1
    for magnitude in (5.0, 12.0, 16.0, 20.0):
        for _ in range(24):
            rows.append([str(number + 10000), str(number), "an", "Y", magnitude, "0", "MBA"])
            number += 1
    signature = {"source": "JPL Small-Body Database (SBDB)", "version": "test"}
    field_response = json.dumps(
        {
            "signature": signature,
            "info": {
                "field": {
                    "object": {
                        "field_label": "Object Fields",
                        "list": [
                            {"name": name, "units": "Y/N" if name == "neo" else None}
                            for name in SBDB_FIELDS
                            if name != "kind"
                        ],
                    }
                }
            },
        }
    ).encode()
    data_response = json.dumps(
        {
            "signature": signature,
            "fields": list(SBDB_FIELDS),
            "count": len(rows),
            "data": rows,
        }
    ).encode()
    most_response = b"pid,filefracday,field,ccdid,qid,filtercode,obsjd\n"

    def handler(request):
        if request.url.host == "ssd-api.jpl.nasa.gov":
            if request.url.params.get("info") == "field":
                return httpx.Response(200, content=field_response, request=request)
            return httpx.Response(200, content=data_response, request=request)
        if request.url.path == "/cgi-bin/MOST/nph-most":
            return httpx.Response(200, content=most_response, request=request)
        raise AssertionError(f"unexpected synthetic source request: {request.url}")

    transport = httpx.MockTransport(handler)
    pool_result = run_object_pool(tmp_path, config, transport=transport)
    assert pool_result["status"] == "success"
    assert pool_result["minimums_met"] is True
    assert pool_result["selected_objects"] == 64
    freeze_path = tmp_path / pool_result["pool_freeze"]["path"]
    freeze = validate_record(json.loads(freeze_path.read_text()), "object_pool_freeze")
    resumed_pool_result = run_object_pool(tmp_path, config, transport=transport)
    assert resumed_pool_result["resumed"] is True
    assert resumed_pool_result["pool_freeze"]["sha256"] == pool_result["pool_freeze"]["sha256"]

    planning_commit = "b" * 40
    commitment_path = tmp_path / "data/derived/phase03-object-aware-v1/object-pool-commitment.json"
    commitment_path.parent.mkdir(parents=True, exist_ok=True)
    commitment = seal_record(
        {
            "schema_name": "phase03_commitment",
            "schema_version": 1,
            "campaign_id": "phase03-object-aware-v1",
            "created_at_utc": "2026-11-07T00:00:00Z",
            "status": "verified_pushed",
            "freeze_kind": "object_pool_freeze",
            "freeze_sha256": sha256_file(freeze_path)[0],
            "plan_sha256": config.raw["plan"]["sha256"],
            "code_head": freeze["code_head"],
            "planning_commit_sha": planning_commit,
            "planning_path": "reports/evidence/phase03/object-pool-freeze.json",
            "planning_file_sha256": hashlib.sha256(b"synthetic-pool-commitment\n").hexdigest(),
            "planning_remote_ref": "refs/heads/main",
            "planning_remote_head": planning_commit,
            "repository_private": True,
        }
    )
    atomic_json(commitment_path, commitment)

    discovery_result = run_object_discovery(
        tmp_path,
        config,
        freeze_path,
        commitment_path,
        transport=transport,
    )
    assert discovery_result["status"] == "success"
    assert discovery_result["inventory_complete"] is True
    assert discovery_result["most_requests"] == 128
    discovery_path = tmp_path / discovery_result["discovery"]["path"]
    discovery = validate_record(json.loads(discovery_path.read_text()), "benchmark_discovery")
    assert discovery["population"]["pool_object_count"] == 64
    assert discovery["population"]["most_hit_count"] == 0
    assert discovery["groups"] == []
    assert discovery["proposals"] == []
    assert discovery["resources"]["logical_requests"]["most"] == 128
