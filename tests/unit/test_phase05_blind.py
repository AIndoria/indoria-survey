import hashlib
import json

import pytest

from indoria.benchmark.schemas import seal_record as seal_bundle_record
from indoria.phase05.blind import (
    Phase05BlindError,
    _canonical_json,
    _parse_frozen_metadata_rows,
    _persist_bundle_manifest,
    _prior_campaign_active_seconds,
    _sha,
    _validate_blind_result,
    build_bundles,
    build_freeze_b,
)
from indoria.provenance.hashing import sha256_file


def _csv(columns, rows):
    return (",".join(columns) + "\n" + "\n".join(",".join(row) for row in rows) + "\n").encode()


def _result(ordinal, status, *, truth_access=False):
    body = {
        "schema_name": "phase05_blind_window_result",
        "schema_version": 1,
        "campaign_id": "phase05-blind-v1",
        "case_id": f"case-{ordinal}",
        "ordinal": ordinal,
        "window_id": f"window-{ordinal}",
        "status": status,
        "failure_code": None if status == "success" else "synthetic_capacity_failure",
        "failure_stage": None if status == "success" else "linker",
        "bundle": None
        if ordinal >= 22
        else {"path": "bundle", "sha256": "a" * 64, "size_bytes": 1},
        "observation_set_sha256": None if ordinal >= 22 else "b" * 64,
        "process": {"network_namespace": "bwrap-unshare-all"},
        "summary": None,
        "output_bytes": 0,
        "artifacts": [],
        "truth_access": truth_access,
    }
    return {**body, "record_sha256": _sha(body)}


def test_frozen_metadata_parser_accepts_documented_columns_and_is_permutation_stable():
    columns = [
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "rcid",
        "filtercode",
        "nid",
        "expid",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "infobits",
    ]
    rows = [
        [
            "100",
            "20200102196597",
            "612",
            "1",
            "1",
            "0",
            "zr",
            "1",
            "100",
            "o",
            "2020-01-02",
            "2458850.69",
            "30",
            "0",
        ],
        [
            "101",
            "20200102202002",
            "612",
            "1",
            "1",
            "0",
            "zr",
            "1",
            "101",
            "o",
            "2020-01-02",
            "2458850.70",
            "30",
            "0",
        ],
    ]
    first = _parse_frozen_metadata_rows(_csv(columns, rows), columns)
    second = _parse_frozen_metadata_rows(_csv(columns, list(reversed(rows))), columns)
    assert first == second
    assert len(first) == 2


def test_frozen_metadata_parser_fails_closed_on_schema_and_conflicting_identity():
    columns = [
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "rcid",
        "filtercode",
        "nid",
        "expid",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "infobits",
    ]
    row = [
        "100",
        "20200102196597",
        "612",
        "1",
        "1",
        "0",
        "zr",
        "1",
        "100",
        "o",
        "2020-01-02",
        "2458850.69",
        "30",
        "0",
    ]
    with pytest.raises(Phase05BlindError, match="columns_invalid"):
        _parse_frozen_metadata_rows(_csv(columns, [row]), columns[:-1])
    conflicting = [*row]
    conflicting[0] = "101"
    with pytest.raises(Phase05BlindError, match="conflicting_duplicate"):
        _parse_frozen_metadata_rows(_csv(columns, [row, conflicting]), columns)


def test_blind_result_rejects_truth_access():
    with pytest.raises(Phase05BlindError, match="truth_access_flag_invalid"):
        _validate_blind_result(_result(0, "success", truth_access=True))


def test_prior_campaign_active_charge_is_required_and_finite():
    assert (
        _prior_campaign_active_seconds(
            {"cumulative_resource_ledger": {"campaign_active_seconds_pre_freeze_a": 12.5}}
        )
        == 12.5
    )
    for value in (None, True, -1, float("inf"), "12"):
        with pytest.raises(Phase05BlindError, match="cumulative_campaign_active_ledger_invalid"):
            _prior_campaign_active_seconds(
                {"cumulative_resource_ledger": {"campaign_active_seconds_pre_freeze_a": value}}
            )


def test_bundle_manifest_round_trip_validates_record_digest_not_file_format(tmp_path):
    record = seal_bundle_record(
        {
            "schema_name": "blind_bundle",
            "schema_version": 1,
            "status": "success",
            "created_at_utc": "2026-11-11T00:00:00Z",
            "case_id": "case-0",
            "observation_set": "data/derived/phase03/observation-set.json",
            "config": "configs/phase02/detect-link.toml",
            "inputs": [
                {
                    "path": "data/derived/phase03/observation-set.json",
                    "size_bytes": 1,
                    "sha256": "a" * 64,
                    "kind": "observation_set",
                    "media_type": "application/json",
                }
            ],
            "engine_head": "b" * 40,
            "engine_plan_sha256": "c" * 64,
        }
    )
    path = tmp_path / "bundle.json"

    persisted = _persist_bundle_manifest(path, record)

    assert persisted == record
    assert sha256_file(path)[0] != hashlib.sha256(_canonical_json(record)).hexdigest()


def test_build_bundles_can_skip_only_already_attempted_ordinals(tmp_path, monkeypatch):
    from indoria.phase05 import blind

    windows = []
    for ordinal in range(24):
        identity = [f"20200101{ordinal:06d}", "612", "1", "1", "zr"]
        available = ordinal < 22
        windows.append(
            {
                "ordinal": ordinal,
                "window_id": f"window-{ordinal}",
                "physical_window": {"product_identities": [identity]},
                "preparation": {"status": "prepared" if available else "unavailable"},
                "products": [{"status": "downloaded" if available else "not_found"}],
            }
        )

    def fake_build_observation(*_args, **_kwargs):
        return {"synthetic": True}

    def fake_export(
        _root, destination, _observation, _config, *, engine_head, engine_plan_sha256, case_id
    ):
        destination.mkdir(parents=True)
        observation = destination / "observation-set.json"
        observation.write_text("{}", encoding="utf-8")
        config = destination / "configs/phase02/detect-link.toml"
        config.parent.mkdir(parents=True)
        config.write_text("config", encoding="utf-8")
        inputs = []
        for path, kind, media in (
            (observation, "observation_set", "application/json"),
            (config, "config", "application/toml"),
        ):
            digest, size = sha256_file(path)
            inputs.append(
                {
                    "path": path.relative_to(destination).as_posix(),
                    "size_bytes": size,
                    "sha256": digest,
                    "kind": kind,
                    "media_type": media,
                }
            )
        return seal_bundle_record(
            {
                "schema_name": "blind_bundle",
                "schema_version": 1,
                "status": "success",
                "created_at_utc": "2026-11-11T00:00:00Z",
                "case_id": case_id,
                "observation_set": "observation-set.json",
                "config": "configs/phase02/detect-link.toml",
                "inputs": inputs,
                "engine_head": engine_head,
                "engine_plan_sha256": engine_plan_sha256,
            }
        )

    monkeypatch.setattr(blind, "build_observation_set", fake_build_observation)
    monkeypatch.setattr(blind, "export_bundle", fake_export)
    rows = build_bundles(
        tmp_path,
        {"ordered_windows": windows},
        {},
        {},
        {},
        code={"git_head": "e" * 40},
        bundle_root=tmp_path / "bundles",
        skip_ordinals=set(range(5)),
    )

    assert len(rows) == 24
    assert [row["ordinal"] for row in rows] == list(range(24))
    assert all(rows[index]["skipped_for_preserved_attempt"] for index in range(5))
    assert all(rows[index]["bundle_path"] is None for index in range(5))
    assert all(rows[index]["available"] for index in range(5))
    assert all(rows[index]["bundle_path"] for index in range(5, 22))
    assert all(not rows[index]["available"] for index in (22, 23))


def test_freeze_b_preserves_full_order_and_unavailable_denominator(tmp_path):
    windows = [{"ordinal": i, "window_id": f"window-{i}"} for i in range(24)]
    bundles = [
        {
            "ordinal": i,
            "case_id": f"case-{i}",
            "window_id": f"window-{i}",
            "available": i < 22,
        }
        for i in range(24)
    ]
    results = [_result(i, "success" if i == 0 else "failed") for i in range(22)]
    results.extend(
        [
            {
                **_result(i, "failed"),
                "failure_code": "freeze_a_product_unavailable",
            }
            for i in (22, 23)
        ]
    )
    # Recompute the two unavailable result checksums after changing their typed failure.
    for index in (22, 23):
        body = {key: value for key, value in results[index].items() if key != "record_sha256"}
        results[index] = {**body, "record_sha256": _sha(body)}
    windows_ledger = []
    for i, result in enumerate(results):
        result_path = tmp_path / f"results/{i}.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")))
        windows_ledger.append(
            {
                "case_id": f"case-{i}",
                "result_path": f"results/{i}.json",
                "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
            }
        )
    freeze_b = build_freeze_b(
        tmp_path,
        {"ordered_windows": windows, "cumulative_resource_ledger": {"prior": 1}},
        bundles,
        results,
        binding={"binding_sha256": "c" * 64},
        attestation={"attestation_sha256": "d" * 64},
        code={"git_head": "e" * 40, "git_dirty": False},
        resource_totals={"windows": windows_ledger, "network_requests": 0},
    )
    assert freeze_b["ordered_case_count"] == 24
    assert freeze_b["success_count"] == 1
    assert freeze_b["failure_count"] == 23
    assert [item["ordinal"] for item in freeze_b["ordered_cases"]] == list(range(24))
    assert freeze_b["ordered_cases"][-1]["failure_code"] == "freeze_a_product_unavailable"
    assert (
        _sha({key: value for key, value in freeze_b.items() if key != "freeze_b_sha256"})
        == freeze_b["freeze_b_sha256"]
    )
