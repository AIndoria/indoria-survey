"""Explicit, offline integration over retained Phase 03/04 evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import httpx
import pytest

from indoria.phase04.diagnostic import build_phase03_attrition_diagnostic
from indoria.phase04.native import build_native_roster


@pytest.mark.integration
def test_phase04_retained_campaign_integration_is_offline_and_hash_bound(monkeypatch):
    root = Path(os.environ.get("INDORIA_PHASE04_RETAINED_ROOT", ".")).resolve()

    def deny_network(*_args, **_kwargs):
        raise AssertionError("retained Phase 04 integration attempted network access")

    monkeypatch.setattr(httpx.Client, "send", deny_network)

    diagnostic = build_phase03_attrition_diagnostic(root)
    assert diagnostic["read_only"] is True
    assert diagnostic["no_phase03_execution_or_score_invoked"] is True
    assert diagnostic["aggregate"]["frozen_case_count"] == 8
    assert diagnostic["aggregate"]["raw_truth_associations"] == 33
    assert diagnostic["aggregate"]["post_stationarity_truth_associations"] == 14
    assert diagnostic["aggregate"]["raw_matched_eligible_quality_count"] == 14
    assert diagnostic["aggregate"]["raw_matched_ineligible_and_stationary_count"] == 0
    assert diagnostic["aggregate"]["raw_matched_eligible_and_stationary_count"] == 0
    assert diagnostic["aggregate"]["post_stationarity_associations_in_tracklet_members"] == 6
    assert diagnostic["aggregate"]["recovered_object_windows"] == 1
    assert diagnostic["aggregate"]["appearance_stage_status"] == {
        "eligible_unsuppressed": 14,
        "no_raw_match": 15,
        "raw_but_classically_ineligible": 19,
    }
    assert len(diagnostic["appearances"]) == 48
    assert (
        sum(
            row["post_stationarity_associated_detection_id"] is not None
            and not row["linker_support"]
            for row in diagnostic["appearances"]
        )
        == 8
    )

    first = build_native_roster(root, limit=32)
    second = build_native_roster(root, limit=32)
    assert first == second
    assert first["candidate_count_before_cap"] == 104
    assert first["selected_count"] == 32
    exposed_nights = set(first["phase03_exposed_cases"]["exposed_utc_nights"])
    exposed_fields = set(first["phase03_exposed_cases"]["exposed_field_ids"])
    exposed_fields.update(first["phase02_exclusion"]["field_ids"])
    exposed_nights.update(first["phase02_exclusion"]["utc_nights"])
    assert all(
        item["utc_night"] not in exposed_nights and item["field_id"] not in exposed_fields
        for item in first["windows"]
    )
    retained_roster = json.loads((root / "data/derived/phase04/native-roster.json").read_text())
    assert retained_roster == first

    source = json.loads((root / "data/derived/phase04/alert-source-preflight.json").read_text())
    listing = json.loads((root / source["listing_evidence_path"]).read_text())
    prefix = json.loads((root / source["prefix_request_evidence_path"]).read_text())
    inspection = json.loads(
        (root / "data/derived/phase04/alert-prefix-inspection.json").read_text()
    )
    listing_body_hash = hashlib.sha256(
        json.dumps(listing["entries"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    raw_prefix = root / prefix["raw_prefix_artifact"]["path"]
    assert source["requests_made"] == 2
    assert source["bulk_archive_retrieval"] is False
    assert source["labels_created"] == 0
    assert source["truth_queries"] == 0
    assert source["source_bytes_charged"] == 2_254_321
    assert listing["http_status"] == 200 and len(listing["entries"]) == 12
    assert [row["rank_sha256"] for row in listing["entries"]] == sorted(
        row["rank_sha256"] for row in listing["entries"]
    )
    assert listing["body_sha256"] == source["listing_response_sha256"]
    assert source["ranked_queue_sha256"] == listing_body_hash
    assert prefix["http_status"] == 206
    assert prefix["range_honored"] is True
    assert prefix["request_headers"]["Range"] == "bytes=0-1048575"
    assert prefix["response_headers"]["content-range"] == ("bytes 0-1048575/10923693323")
    assert prefix["response_headers"].get("content-encoding", "identity") == "identity"
    assert prefix["received_bytes"] == 1_048_576
    assert hashlib.sha256(raw_prefix.read_bytes()).hexdigest() == source["prefix_sha256"]
    assert inspection["raw_source_sha256"] == source["prefix_sha256"]
    assert source["rights_note"].find("did not state a redistribution license") >= 0
    assert set(source["cutout_channels"]) == {
        "cutoutScience",
        "cutoutTemplate",
        "cutoutDifference",
    }
    assert all(
        row["fits_simple_card"] and row["gzip_signature"] == "1f8b08"
        for row in source["cutout_channels"].values()
    )
