from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from indoria.phase05 import truth

WINDOWS = ("window-a", "window-b", "window-c", "window-d")
EXPOSURES = tuple(f"exposure-{index}" for index in range(6))
BASE_MJD = 60000.0


def _write_json(path: Path, value: dict) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _truth_record(object_number: int, *, eligible: bool) -> dict:
    ra_origin = {101: 10.0, 202: 100.0, 303: 200.0, 404: 40.0}[object_number]
    ra_step = {101: 0.01, 202: 0.02, 303: 0.03, 404: 0.01}[object_number]
    exposures = []
    for index, exposure_id in enumerate(EXPOSURES):
        prediction = {
            "exposure_id": exposure_id,
            "ra_deg": ra_origin + ra_step * index,
            "dec_deg": 5.0,
            "time_tai_mjd": BASE_MJD + index * 10 / 1440,
            "ra_3sigma_arcsec": 0.6,
            "dec_3sigma_arcsec": 0.6,
        }
        exposures.append({"exposure_id": exposure_id, "midpoint_prediction": prediction})
    flags = [eligible] * len(exposures)
    eligibility = {
        "geometrically_usable": flags,
        "eligible": eligible,
        "usable_appearances": sum(flags) if eligible else 0,
        "usable_span_minutes": 50.0 if eligible else 0.0,
        "fit_speed_arcsec_min": 3.6,
        "rejection_reasons": [] if eligible else ["synthetic_ineligible"],
    }
    return {
        "case_id": f"case-{object_number}",
        "window_id": WINDOWS[0],
        "object_number": object_number,
        "exposures": exposures,
        "eligibility": eligibility,
    }


def _detection(detection_id: str, exposure_id: str, ra: float, *, dec: float = 5.0) -> dict:
    return {
        "detection_id": detection_id,
        "exposure_id": exposure_id,
        "ra_deg": ra,
        "dec_deg": dec,
        "time_tai_mjd": BASE_MJD,
        "eligible": True,
        "stationary_group_id": None,
        "covariance_east_north_arcsec2": [[0.01, 0.0], [0.0, 0.01]],
    }


def _track(tracklet_id: str, members: list[dict]) -> dict:
    return {
        "tracklet_id": tracklet_id,
        "member_detection_ids": [item["detection_id"] for item in members],
        "member_times_tai_mjd": [item["time_tai_mjd"] for item in members],
        "velocity_east_north_arcsec_min": [1.0, 0.0],
        "plane_origin_icrs_deg": [10.0, 5.0],
    }


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, dict, dict]:
    root = tmp_path
    candidate_tables = []
    freeze_a_windows = [
        {
            "ordinal": ordinal,
            "window_id": window,
            "stratum": "short" if ordinal % 2 == 0 else "long",
        }
        for ordinal, window in enumerate(WINDOWS)
    ]
    freeze_b_cases = []

    # Complete object 101: six matches and one qualifying accepted tracklet.
    detections = []
    by_object: dict[int, list[dict]] = {101: [], 202: [], 303: []}
    for index, exposure_id in enumerate(EXPOSURES):
        for object_number, origin, step in (
            (101, 10.0, 0.01),
            (202, 100.0, 0.02),
            (303, 200.0, 0.03),
        ):
            item = _detection(f"d-{object_number}-{index}", exposure_id, origin + step * index)
            item["time_tai_mjd"] = BASE_MJD + index * 10 / 1440
            by_object[object_number].append(item)
            if (
                object_number == 101
                or (object_number == 202 and index < 2)
                or (object_number == 303 and index in {2, 3})
            ):
                detections.append(item)
    # Candidate detections at unrelated coordinates make a deterministic unmatched tracklet.
    unmatched_members = []
    for index in range(4):
        item = _detection(f"d-unmatched-{index}", EXPOSURES[index], 250.0 + index)
        item["time_tai_mjd"] = BASE_MJD + index * 10 / 1440
        unmatched_members.append(item)
        detections.append(item)

    ambiguous_members = [by_object[202][0], by_object[202][1], by_object[303][2], by_object[303][3]]
    tracks = [
        _track("track-matched", by_object[101]),
        _track("track-ambiguous", ambiguous_members),
        _track("track-unmatched", unmatched_members),
    ]
    synthetic_tables = {
        WINDOWS[0]: {
            "candidate_table": {
                "detections": detections,
                "stationary_groups": [],
                "stationary_detection_ids": [],
            },
            "tracklet_table": {"tracklets": tracks},
        },
        WINDOWS[1]: {
            "candidate_table": {
                "detections": [],
                "stationary_groups": [],
                "stationary_detection_ids": [],
            },
            "tracklet_table": {"tracklets": []},
        },
    }

    for ordinal, window_id in enumerate(WINDOWS[:2]):
        serialized = synthetic_tables[window_id]
        descriptors = []
        for kind, key in (("candidates", "candidate_table"), ("tracklets", "tracklet_table")):
            path = Path("synthetic") / f"{window_id}-{kind}.json"
            digest, size = _write_json(root / path, serialized[key])
            descriptors.append(
                {"kind": kind, "path": path.as_posix(), "sha256": digest, "size_bytes": size}
            )
        candidate_tables.append({"window_id": window_id, **serialized})
        freeze_b_cases.append(
            {
                "ordinal": ordinal,
                "window_id": window_id,
                "case_id": f"blind-case-{ordinal}",
                "status": "success",
                "summary": {"linker_counts": {"seeds": 2 + ordinal, "hypotheses": 3}},
                "execution_provenance": {"elapsed_seconds": 1.0, "peak_rss_bytes": 2048},
                "artifacts": descriptors,
            }
        )
    freeze_b_cases.extend(
        [
            {
                "ordinal": 2,
                "window_id": WINDOWS[2],
                "case_id": "blind-case-2",
                "status": "failed",
                "failure_code": "synthetic_linker_timeout",
                "failure_stage": "linking",
                "summary": None,
                "execution_provenance": {"elapsed_seconds": None, "peak_rss_bytes": None},
                "artifacts": [],
            },
            {
                "ordinal": 3,
                "window_id": WINDOWS[3],
                "case_id": "blind-case-3",
                "status": "unavailable",
                "failure_code": "synthetic_product_unavailable",
                "failure_stage": "preparation",
                "summary": None,
                "execution_provenance": {"elapsed_seconds": None, "peak_rss_bytes": None},
                "artifacts": [],
            },
        ]
    )

    monkeypatch.setattr(
        truth, "_load_candidate_tables", lambda _root, _freeze: (candidate_tables, {})
    )
    monkeypatch.setattr(
        truth,
        "_common_area_time_metrics",
        lambda _root, _freeze_a, _freeze_b: {
            "realized_square_degree_hours": 1.0,
            "realized_usable_shutter_seconds": 120.0,
            "planned_square_degree_hours": 1.0,
            "windows": [],
        },
    )

    freeze_a = {"ordered_windows": freeze_a_windows}
    freeze_b = {
        "ordered_cases": freeze_b_cases,
        "success_count": 2,
        "failure_count": 2,
        "resource_totals": {
            "output_bytes": 100,
            "new_active_seconds": 4.0,
            "max_window_rss_bytes": 2048,
        },
    }
    complete_objects = []
    for object_number, eligible in ((101, True), (202, True), (303, True), (404, False)):
        record = _truth_record(object_number, eligible=eligible)
        complete_objects.append(
            {
                "case_id": record["case_id"],
                "window_id": WINDOWS[0],
                "window_ordinal": 0,
                "object_number": object_number,
                "truth_status": "complete",
                "truth_record": record,
                "eligibility": record["eligibility"],
                "horizons_request_sha256": f"h-request-{object_number}",
            }
        )
    inventory = {
        "record_sha256": "synthetic-inventory",
        "object_windows": complete_objects
        + [
            {
                "window_id": WINDOWS[0],
                "window_ordinal": 0,
                "object_number": 505,
                "truth_status": "unavailable",
                "failure": "synthetic_horizons_unavailable",
                "horizons_request_sha256": "h-request-505",
            }
        ],
        "screening_by_window": {
            WINDOWS[0]: {
                "status": "complete",
                "skybot_status": "complete",
                "skybot_rows": 4,
                "distinct_numbered_objects": 3,
                "plausible_objects": 3,
                "coverage_partial": False,
                "horizons_requests_planned": 5,
                "horizons_requests_completed": 4,
                "horizons_requests_failed": 1,
                "horizons_requests": [],
                "overflow_objects": [],
            },
            WINDOWS[1]: {
                "status": "complete",
                "skybot_rows": 0,
                "distinct_numbered_objects": 0,
                "plausible_objects": 0,
                "coverage_partial": False,
                "horizons_requests_planned": 0,
                "horizons_requests_completed": 0,
                "horizons_requests_failed": 0,
                "horizons_requests": [],
                "overflow_objects": [],
            },
            WINDOWS[2]: {
                "status": "geometry_unavailable",
                "skybot_rows": 0,
                "distinct_numbered_objects": None,
                "plausible_objects": 0,
                "coverage_partial": True,
                "horizons_requests_planned": 0,
                "horizons_requests_completed": 0,
                "horizons_requests_failed": 0,
                "horizons_requests": [],
                "overflow_objects": [],
            },
            WINDOWS[3]: {
                "status": "complete_empty",
                "skybot_rows": 0,
                "distinct_numbered_objects": 0,
                "plausible_objects": 0,
                "coverage_partial": False,
                "horizons_requests_planned": 0,
                "horizons_requests_completed": 0,
                "horizons_requests_failed": 0,
                "horizons_requests": [],
                "overflow_objects": [],
            },
        },
    }
    skybot = {
        "results": [
            {
                "ordinal": 0,
                "window_id": WINDOWS[0],
                "status": "complete",
                "hits": [
                    {"number": 101, "raw": {}},
                    {"number": 101, "raw": {}},
                    {"number": 202, "raw": {}},
                    {"number": 303, "raw": {}},
                ],
            },
            {"ordinal": 1, "window_id": WINDOWS[1], "status": "complete", "hits": []},
            {"ordinal": 2, "window_id": WINDOWS[2], "status": "unavailable", "hits": None},
            {"ordinal": 3, "window_id": WINDOWS[3], "status": "complete", "hits": []},
        ]
    }
    _write_json(root / truth.SKYBOT_RESULTS_PATH, skybot)
    _write_json(
        root / truth.RESOURCE_LEDGER_PATH,
        {
            "skybot_logical_requests": 3,
            "horizons_logical_requests": 5,
            "attempt_count": 8,
            "source_response_bytes": 500,
            "truth_active_seconds": 12.0,
            "pre_truth_source_response_bytes": 1000,
            "pre_truth_campaign_active_seconds": 30.0,
            "requests": [],
            "limits": {},
        },
    )
    return freeze_a, freeze_b, inventory


def test_full_synthetic_phase05_score_and_phase06_handoff_schema(tmp_path, monkeypatch):
    freeze_a, freeze_b, inventory = _fixture(tmp_path, monkeypatch)

    first = truth._score_frozen_campaign(tmp_path, freeze_a, freeze_b, inventory)
    handoff = truth._build_phase06_handoff(tmp_path, freeze_b, inventory, first)
    replay = truth._score_frozen_campaign(tmp_path, freeze_a, freeze_b, inventory)
    replay_handoff = truth._build_phase06_handoff(tmp_path, freeze_b, inventory, replay)
    relocated_root = tmp_path.parent / f"{tmp_path.name}-relocated"
    shutil.copytree(tmp_path, relocated_root)
    relocated_score = truth._score_frozen_campaign(relocated_root, freeze_a, freeze_b, inventory)
    relocated_handoff = truth._build_phase06_handoff(
        relocated_root, freeze_b, inventory, relocated_score
    )

    funnel = first["funnel"]
    assert funnel["skybot_returned_numbered_rows"] == 4
    assert funnel["skybot_distinct_numbered_objects"] == 3
    assert funnel["skybot_distinct_numbered_object_identities_campaign"] == 3
    assert funnel["skybot_geometrically_plausible_objects"] == 3
    assert funnel["horizons_requests"] == 5
    assert funnel["horizons_failed_requests"] == 1
    assert funnel["horizons_confirmed_object_windows"] == 4
    assert funnel["eligible_object_windows"] == 3
    assert funnel["usable_truth_appearances"] == 18
    assert funnel["raw_matched_appearances"] == 10
    assert funnel["post_stationarity_matched_appearances"] == 10
    assert funnel["recovered_object_windows"] == 1
    assert funnel["distinct_recovered_objects"] == 1

    operational = first["operational"]
    assert operational["blind_windows"] == 4
    assert operational["blind_successes"] == 2
    assert operational["blind_failures_or_unavailable"] == 2
    assert operational["raw_detections"] == 14
    assert operational["eligible_detections"] == 14
    assert operational["accepted_tracklets"] == 3
    assert operational["linker_counters"] == {"seeds": 5, "hypotheses": 6}
    assert operational["accepted_tracklet_association_status_counts"] == {
        "matched_known": 1,
        "ambiguous_association": 1,
        "unmatched": 1,
    }
    assert operational["windows"][0]["accepted_tracklets"] == 3
    assert operational["windows"][1]["accepted_tracklets"] == 0
    assert operational["windows"][2]["linker_counters"] == {}
    assert operational["windows"][2]["execution_status"] == "failed"
    assert operational["windows"][3]["linker_counters"] == {}
    assert operational["windows"][3]["execution_status"] == "unavailable"

    assert handoff["status_counts"] == {
        "matched_known": 1,
        "ambiguous_association": 1,
        "unmatched": 1,
    }
    assert [item["tracklet_id"] for item in handoff["entries"]] == [
        "track-matched",
        "track-ambiguous",
        "track-unmatched",
    ]
    assert [item["tracklet_count"] for item in handoff["window_execution_status"]] == [3, 0, 0, 0]
    assert handoff["window_execution_status"][2]["failure_code"] == "synthetic_linker_timeout"
    assert handoff["window_execution_status"][3]["failure_stage"] == "preparation"
    assert first == replay
    assert handoff == replay_handoff
    assert first == relocated_score
    assert handoff == relocated_handoff


def test_full_synthetic_scorer_fails_closed_for_missing_raw_skybot_number(tmp_path, monkeypatch):
    freeze_a, freeze_b, inventory = _fixture(tmp_path, monkeypatch)
    skybot = json.loads((tmp_path / truth.SKYBOT_RESULTS_PATH).read_text())
    skybot["results"][0]["hits"][0] = {"raw": {}}
    _write_json(tmp_path / truth.SKYBOT_RESULTS_PATH, skybot)

    with pytest.raises(truth.Phase05TruthError, match="raw_skybot_hit_number_missing"):
        truth._score_frozen_campaign(tmp_path, freeze_a, freeze_b, inventory)


def test_screening_null_distinct_count_is_only_accepted_for_geometry_unavailable():
    assert (
        truth._phase05_screened_distinct_object_total(
            {
                "known": {"status": "complete", "distinct_numbered_objects": 3},
                "unavailable": {
                    "status": "geometry_unavailable",
                    "distinct_numbered_objects": None,
                },
            }
        )
        == 3
    )
    with pytest.raises(
        truth.Phase05TruthError, match="truth_inventory_distinct_numbered_count_invalid"
    ):
        truth._phase05_screened_distinct_object_total(
            {"malformed": {"status": "complete", "distinct_numbered_objects": None}}
        )
