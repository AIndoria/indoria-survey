"""Structural-only verification of immutable Phase 05 scoring inputs.

This module checks record shape, parent identities, and artifact hashes before
a governed scorer invocation. It may import Phase 05 constants/path helpers,
but does not call scoring, association, residual, or metric-producing routines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from indoria.phase05 import truth as phase05_truth


class Phase05SchemaPreflightError(ValueError):
    """A frozen Phase 05 input failed structural validation."""


def _canonical_sha(value: Any) -> str:
    body = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _file_sha(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            size += len(block)
            digest.update(block)
    return digest.hexdigest(), size


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise Phase05SchemaPreflightError(f"required_record_missing_or_symlink:{path}")
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Phase05SchemaPreflightError(f"record_unreadable:{path}") from error
    if not isinstance(value, dict):
        raise Phase05SchemaPreflightError(f"record_not_object:{path}")
    return value


def _require(condition: bool, issue: str) -> None:
    if not condition:
        raise Phase05SchemaPreflightError(issue)


def _mapping(value: Any, issue: str) -> dict:
    _require(isinstance(value, dict), issue)
    return value


def _sequence(value: Any, issue: str) -> list:
    _require(isinstance(value, list), issue)
    return value


def _integer(value: Any, issue: str) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), issue)
    return value


def _record_digest(record: dict, key: str, issue: str) -> str:
    identity = record.get(key)
    _require(
        isinstance(identity, str)
        and _canonical_sha({name: value for name, value in record.items() if name != key})
        == identity,
        issue,
    )
    return identity


def _check_artifact(root: Path, descriptor: dict, issue: str) -> str:
    _require(isinstance(descriptor, dict), f"{issue}:descriptor_not_object")
    relative = Path(descriptor.get("path", ""))
    _require(
        bool(relative.parts) and not relative.is_absolute() and ".." not in relative.parts,
        f"{issue}:unsafe_path",
    )
    path = root / relative
    _require(not path.is_symlink() and path.is_file(), f"{issue}:missing_or_symlink")
    digest, size = _file_sha(path)
    _require(
        descriptor.get("sha256") == digest
        and _integer(descriptor.get("size_bytes"), f"{issue}:size_not_integer") == size,
        f"{issue}:hash_or_size_mismatch",
    )
    return digest


def _validate_freeze_a(root: Path) -> tuple[dict, list[dict], str]:
    path = root / phase05_truth.FREEZE_A_PATH
    file_sha, _ = _file_sha(path) if path.is_file() else (None, None)
    _require(file_sha == phase05_truth.FREEZE_A_FILE_SHA256, "freeze_a_file_sha256_mismatch")
    freeze = _read_json(path)
    _require(freeze.get("schema_name") == "phase05_blind_observation_freeze_a", "freeze_a_schema")
    _require(freeze.get("schema_version") == 1, "freeze_a_schema_version")
    identity = _record_digest(freeze, "freeze_sha256", "freeze_a_record_digest")
    _require(identity == phase05_truth.FREEZE_A_SHA256, "freeze_a_identity_mismatch")
    windows = _sequence(freeze.get("ordered_windows"), "freeze_a_windows_not_array")
    _require(len(windows) == 24, "freeze_a_window_cardinality")
    ids = []
    for ordinal, window in enumerate(windows):
        _mapping(window, "freeze_a_window_not_object")
        _require(window.get("ordinal") == ordinal, "freeze_a_window_ordinal_mismatch")
        _require(isinstance(window.get("window_id"), str), "freeze_a_window_id_type")
        _require(isinstance(window.get("stratum"), str), "freeze_a_stratum_type")
        ids.append(window["window_id"])
    _require(len(set(ids)) == len(ids), "freeze_a_duplicate_window_id")
    return freeze, windows, file_sha


def _validate_freeze_b(root: Path, windows: list[dict]) -> tuple[dict, str, int]:
    path = root / phase05_truth.FREEZE_B_PATH
    file_sha, _ = _file_sha(path) if path.is_file() else (None, None)
    _require(file_sha == phase05_truth.FREEZE_B_FILE_SHA256, "freeze_b_file_sha256_mismatch")
    freeze = _read_json(path)
    _require(freeze.get("schema_name") == "phase05_candidate_output_freeze_b", "freeze_b_schema")
    _require(freeze.get("schema_version") == 1, "freeze_b_schema_version")
    identity = _record_digest(freeze, "freeze_b_sha256", "freeze_b_record_digest")
    _require(identity == phase05_truth.FREEZE_B_SHA256, "freeze_b_identity_mismatch")
    cases = _sequence(freeze.get("ordered_cases"), "freeze_b_cases_not_array")
    _require(
        len(cases) == 24 and freeze.get("ordered_case_count") == 24, "freeze_b_case_cardinality"
    )
    _require(
        [case.get("window_id") for case in cases] == [window["window_id"] for window in windows],
        "freeze_b_window_order_mismatch",
    )
    _require(
        freeze.get("parent_freeze_a_file_sha256") == phase05_truth.FREEZE_A_FILE_SHA256,
        "freeze_b_freeze_a_parent_mismatch",
    )
    _require(
        freeze.get("parent_freeze_a_sha256") == phase05_truth.FREEZE_A_SHA256,
        "freeze_b_freeze_a_identity_mismatch",
    )
    success_count = failure_count = descriptor_count = output_count = 0
    for ordinal, case in enumerate(cases):
        _mapping(case, "freeze_b_case_not_object")
        _require(case.get("ordinal") == ordinal, "freeze_b_case_ordinal_mismatch")
        _require(case.get("status") in {"success", "failed", "unavailable"}, "freeze_b_case_status")
        _require("summary" in case, "freeze_b_summary_missing")
        summary = case["summary"]
        _require(
            summary is None or isinstance(summary, dict), "freeze_b_summary_not_object_or_null"
        )
        provenance = _mapping(
            case.get("execution_provenance"), "freeze_b_execution_provenance_not_object"
        )
        _require(
            isinstance(provenance.get("execution_attempted"), bool),
            "freeze_b_execution_provenance_attempted_type",
        )
        artifacts = _sequence(case.get("artifacts"), "freeze_b_artifacts_not_array")
        descriptor_count += len(artifacts)
        for descriptor in artifacts:
            _check_artifact(root, descriptor, "freeze_b_output_artifact")
            output_count += 1
        if case.get("result_path") is not None:
            _check_artifact(
                root,
                {
                    "path": case.get("result_path"),
                    "sha256": case.get("result_sha256"),
                    "size_bytes": case.get("result_size_bytes"),
                },
                "freeze_b_result_record",
            ) if case.get("result_size_bytes") is not None else _check_result_descriptor(root, case)
            output_count += 1
        bundle = case.get("bundle")
        if bundle is not None:
            _check_artifact(root, bundle, "freeze_b_bundle")
            output_count += 1
        if case["status"] == "success":
            success_count += 1
            kinds = {item.get("kind") for item in artifacts if isinstance(item, dict)}
            _require(
                {"candidates", "tracklets"} <= kinds,
                "freeze_b_success_missing_candidate_or_tracklet",
            )
            _validate_candidate_and_tracklet_payloads(root, artifacts)
        else:
            failure_count += 1
            _require(isinstance(case.get("failure_code"), str), "freeze_b_failure_code_missing")
            _require(isinstance(case.get("failure_stage"), str), "freeze_b_failure_stage_missing")
    _require(success_count == 19 and failure_count == 5, "freeze_b_success_failure_counts")
    _require(descriptor_count == 236, "freeze_b_output_descriptor_count")
    _require(output_count == 282, "freeze_b_total_hashed_artifact_count")
    resources = _mapping(freeze.get("resource_totals"), "freeze_b_resource_totals_not_object")
    for name in ("output_bytes", "new_active_seconds", "max_window_rss_bytes"):
        value = resources.get(name)
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"freeze_b_resource_total_type:{name}",
        )
    return freeze, file_sha, descriptor_count


def _check_result_descriptor(root: Path, case: dict) -> str:
    relative = Path(case["result_path"])
    _require(
        not relative.is_absolute() and ".." not in relative.parts, "freeze_b_result_path_unsafe"
    )
    path = root / relative
    _require(not path.is_symlink() and path.is_file(), "freeze_b_result_missing_or_symlink")
    digest, _ = _file_sha(path)
    _require(digest == case.get("result_sha256"), "freeze_b_result_hash_mismatch")
    return digest


def _validate_candidate_and_tracklet_payloads(root: Path, artifacts: list[dict]) -> None:
    by_kind = {item.get("kind"): item for item in artifacts if isinstance(item, dict)}
    candidate_table = _read_json(root / by_kind["candidates"]["path"])
    tracklet_table = _read_json(root / by_kind["tracklets"]["path"])
    _require(
        candidate_table.get("schema_name") == "candidate_table"
        and candidate_table.get("schema_version") == 1,
        "candidate_table_schema",
    )
    _require(
        tracklet_table.get("schema_name") == "tracklet_table"
        and tracklet_table.get("schema_version") == 1,
        "tracklet_table_schema",
    )
    detections = _sequence(candidate_table.get("detections"), "candidate_detections_not_array")
    stationary_ids = _sequence(
        candidate_table.get("stationary_detection_ids"), "candidate_stationary_ids_not_array"
    )
    _sequence(candidate_table.get("stationary_groups"), "candidate_stationary_groups_not_array")
    detection_ids: set[str] = set()
    for detection in detections:
        _mapping(detection, "candidate_detection_not_object")
        detection_id = detection.get("detection_id")
        _require(isinstance(detection_id, str), "candidate_detection_id_not_string")
        _require(detection_id not in detection_ids, "candidate_detection_id_duplicate")
        detection_ids.add(detection_id)
        _require(isinstance(detection.get("exposure_id"), str), "candidate_exposure_id_not_string")
        for coordinate in ("ra_deg", "dec_deg"):
            value = detection.get(coordinate)
            _require(
                isinstance(value, (int, float)) and not isinstance(value, bool),
                f"candidate_detection_coordinate_type:{coordinate}",
            )
        _require(
            isinstance(detection.get("eligible"), bool), "candidate_detection_eligibility_type"
        )
        _require(
            detection.get("stationary_group_id") is None
            or isinstance(detection.get("stationary_group_id"), str),
            "candidate_stationary_group_id_type",
        )
    _require(
        all(isinstance(value, str) for value in stationary_ids), "candidate_stationary_id_type"
    )
    tracks = _sequence(tracklet_table.get("tracklets"), "tracklets_not_array")
    _require(
        tracklet_table.get("candidate_table_sha256") == by_kind["candidates"].get("sha256"),
        "tracklet_candidate_parent_hash_mismatch",
    )
    track_ids: set[str] = set()
    for track in tracks:
        _mapping(track, "tracklet_not_object")
        track_id = track.get("tracklet_id")
        _require(isinstance(track_id, str), "tracklet_id_not_string")
        _require(track_id not in track_ids, "tracklet_id_duplicate")
        track_ids.add(track_id)
        members = _sequence(track.get("member_detection_ids"), "tracklet_members_not_array")
        times = _sequence(track.get("member_times_tai_mjd"), "tracklet_member_times_not_array")
        _require(len(members) == len(times), "tracklet_member_time_cardinality")
        _require(all(isinstance(value, str) for value in members), "tracklet_member_id_type")
        _require(set(members) <= detection_ids, "tracklet_member_missing_from_candidate_table")
        _require(
            all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in times),
            "tracklet_member_time_type",
        )
        for field in ("plane_origin_icrs_deg", "velocity_east_north_arcsec_min"):
            value = track.get(field)
            _require(
                isinstance(value, list)
                and len(value) == 2
                and all(
                    isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
                ),
                f"tracklet_vector_schema:{field}",
            )


def _validate_skybot(root: Path, freeze_b: dict) -> tuple[dict, int]:
    record = _read_json(root / phase05_truth.SKYBOT_RESULTS_PATH)
    _require(record.get("schema_name") == "phase05_truth_skybot_results", "skybot_results_schema")
    _require(record.get("schema_version") == 1, "skybot_results_schema_version")
    _record_digest(record, "record_sha256", "skybot_results_record_digest")
    _require(
        record.get("freeze_b_file_sha256") == phase05_truth.FREEZE_B_FILE_SHA256,
        "skybot_results_freeze_b_parent",
    )
    results = _sequence(record.get("results"), "skybot_results_not_array")
    _require(len(results) == len(freeze_b["ordered_cases"]), "skybot_results_cardinality")
    total_rows = 0
    for ordinal, row in enumerate(results):
        _mapping(row, "skybot_result_not_object")
        _require(row.get("ordinal") == ordinal, "skybot_result_ordinal_mismatch")
        _require(
            row.get("window_id") == freeze_b["ordered_cases"][ordinal]["window_id"],
            "skybot_result_window_mismatch",
        )
        _require(row.get("status") in {"complete", "unavailable"}, "skybot_result_status")
        raw_hits = row.get("hits")
        if row["status"] == "unavailable":
            _require(raw_hits is None or raw_hits == [], "skybot_unavailable_result_has_hits")
            hits = []
        else:
            hits = _sequence(raw_hits, "skybot_hits_not_array")
        for hit in hits:
            _mapping(hit, "skybot_hit_not_object")
            number = hit.get("number")
            _require(
                isinstance(number, int) and not isinstance(number, bool) and number > 0,
                "skybot_raw_hit_number_missing_or_malformed",
            )
            _require(isinstance(hit.get("raw"), dict), "skybot_raw_hit_payload_not_object")
            for coordinate in ("ra_deg", "dec_deg"):
                value = hit.get(coordinate)
                _require(
                    value is None
                    or (isinstance(value, (int, float)) and not isinstance(value, bool)),
                    f"skybot_hit_coordinate_type:{coordinate}",
                )
            total_rows += 1
        if row["status"] == "unavailable":
            _require(
                row.get("response_artifact") is None,
                "skybot_unavailable_response_artifact_must_be_null",
            )
            continue
        response = _mapping(row.get("response_artifact"), "skybot_response_artifact_not_object")
        http_status = response.get("http_status")
        _require(
            http_status is None
            or (
                isinstance(http_status, int)
                and not isinstance(http_status, bool)
                and 100 <= http_status <= 599
            ),
            "skybot_response_http_status",
        )
        _validate_optional_response_artifact(root, response, "skybot_response")
    return record, total_rows


def _validate_optional_response_artifact(root: Path, response: dict, issue: str) -> None:
    path_value = response.get("path")
    digest = response.get("sha256")
    size = response.get("size_bytes")
    if path_value is None:
        _require(digest is None and size == 0, f"{issue}:null_path_contract")
        return
    _require(isinstance(path_value, str) and isinstance(digest, str), f"{issue}:identity_missing")
    _require(_integer(size, f"{issue}:size_not_integer") >= 0, f"{issue}:size_negative")
    _check_artifact(root, {"path": path_value, "sha256": digest, "size_bytes": size}, issue)


def _validate_horizons(root: Path, windows: list[dict], skybot: dict) -> tuple[dict, dict, int]:
    queue = _read_json(root / phase05_truth.HORIZONS_QUEUE_PATH)
    _require(queue.get("schema_name") == "phase05_truth_horizons_queue", "horizons_queue_schema")
    _require(queue.get("schema_version") == 1, "horizons_queue_schema_version")
    queue_sha = _record_digest(queue, "queue_sha256", "horizons_queue_record_digest")
    _require(
        queue.get("freeze_a_file_sha256") == phase05_truth.FREEZE_A_FILE_SHA256,
        "horizons_queue_freeze_a_parent",
    )
    _require(
        queue.get("freeze_b_file_sha256") == phase05_truth.FREEZE_B_FILE_SHA256,
        "horizons_queue_freeze_b_parent",
    )
    _require(
        queue.get("skybot_results_sha256") == skybot["record_sha256"],
        "horizons_queue_skybot_parent",
    )
    screening = _mapping(queue.get("screening_by_window"), "horizons_queue_screening_not_object")
    window_ids = {window["window_id"] for window in windows}
    _require(set(screening) == window_ids, "horizons_queue_screening_window_domain")
    for screen in screening.values():
        _mapping(screen, "horizons_screen_not_object")
        status = screen.get("status")
        _require(isinstance(status, str), "horizons_screen_status_not_string")
        for key in ("skybot_rows", "plausible_objects"):
            _integer(screen.get(key), f"horizons_screen_count_not_integer:{key}")
        if status == "geometry_unavailable":
            _require(
                screen.get("distinct_numbered_objects") is None,
                "horizons_geometry_unavailable_distinct_not_null",
            )
            _require(
                screen.get("screens") is None, "horizons_geometry_unavailable_screens_not_null"
            )
        else:
            _integer(
                screen.get("distinct_numbered_objects"),
                "horizons_screen_count_not_integer:distinct_numbered_objects",
            )
        _require(
            isinstance(screen.get("coverage_partial"), bool), "horizons_screen_partial_not_bool"
        )
        screens = (
            []
            if status == "geometry_unavailable"
            else _sequence(screen.get("screens"), "horizons_screen_rows_not_array")
        )
        for item in screens:
            _mapping(item, "horizons_screen_row_not_object")
            _integer(item.get("object_number"), "horizons_screen_object_number_not_integer")
            _require(isinstance(item.get("plausible"), bool), "horizons_screen_plausible_not_bool")
            _sequence(
                item.get("exposure_decisions"), "horizons_screen_exposure_decisions_not_array"
            )
        _sequence(screen.get("selected_horizons"), "horizons_screen_selected_not_array")
        _sequence(screen.get("overflow_objects"), "horizons_screen_overflow_not_array")
    requests = _sequence(queue.get("ordered_requests"), "horizons_requests_not_array")
    _require(queue.get("logical_request_count") == len(requests), "horizons_request_count_mismatch")
    for ordinal, request in enumerate(requests):
        _mapping(request, "horizons_request_not_object")
        _require(request.get("ordinal") == ordinal, "horizons_request_ordinal_mismatch")
        _integer(request.get("object_number"), "horizons_request_object_number_not_integer")
        _integer(request.get("window_ordinal"), "horizons_request_window_ordinal_not_integer")
        _require(
            0 <= request["window_ordinal"] < len(windows), "horizons_request_window_ordinal_range"
        )
        _require(
            request.get("window_id") == windows[request["window_ordinal"]]["window_id"],
            "horizons_request_window_mismatch",
        )
        _mapping(request.get("screening"), "horizons_request_screening_not_object")
        request_body = _mapping(request.get("request"), "horizons_request_body_not_object")
        _require(
            isinstance(request_body.get("request_sha256"), str), "horizons_request_digest_missing"
        )
        _sequence(request.get("times_utc"), "horizons_request_times_not_array")
        _sequence(request.get("skybot_rows"), "horizons_request_skybot_rows_not_array")

    reparse = _read_json(root / phase05_truth.HORIZONS_REPARSE_PATH)
    _require(
        reparse.get("schema_name") == "phase05_horizons_offline_reparse", "horizons_results_schema"
    )
    _require(reparse.get("schema_version") == 1, "horizons_results_schema_version")
    _record_digest(reparse, "record_sha256", "horizons_results_record_digest")
    _require(reparse.get("horizons_queue_sha256") == queue_sha, "horizons_results_queue_parent")
    results = _sequence(reparse.get("results"), "horizons_results_not_array")
    _require(
        len(results) == len(requests) == reparse.get("result_count"), "horizons_results_cardinality"
    )
    for ordinal, (result, request) in enumerate(zip(results, requests, strict=True)):
        _mapping(result, "horizons_result_not_object")
        _require(
            result.get("ordinal") == ordinal == request["ordinal"],
            "horizons_result_ordinal_mismatch",
        )
        for key in ("window_id", "object_number"):
            _require(result.get(key) == request.get(key), f"horizons_result_{key}_mismatch")
        request_sha = request["request"]["request_sha256"]
        _require(
            result.get("request_sha256") == request_sha, "horizons_result_request_parent_mismatch"
        )
        _require(result.get("status") in {"complete", "failed"}, "horizons_result_status")
        _mapping(result.get("evidence"), "horizons_result_evidence_not_object")
        _mapping(result.get("response_artifact"), "horizons_result_response_artifact_not_object")
        if result["status"] == "complete":
            _sequence(result.get("ephemeris"), "horizons_complete_ephemeris_not_array")
        _validate_optional_response_artifact(root, result["response_artifact"], "horizons_response")
    return queue, reparse, len(requests)


def _validate_inventory(
    root: Path, windows: list[dict], skybot: dict, horizons_queue: dict, horizons_reparse: dict
) -> tuple[dict, int, int]:
    inventory = _read_json(root / phase05_truth.TRUTH_INVENTORY_PATH)
    _require(inventory.get("schema_name") == "phase05_truth_inventory", "truth_inventory_schema")
    _require(inventory.get("schema_version") == 1, "truth_inventory_schema_version")
    _record_digest(inventory, "record_sha256", "truth_inventory_record_digest")
    for key, expected in (
        ("freeze_a_file_sha256", phase05_truth.FREEZE_A_FILE_SHA256),
        ("freeze_b_file_sha256", phase05_truth.FREEZE_B_FILE_SHA256),
        ("skybot_results_sha256", skybot["record_sha256"]),
        ("horizons_queue_sha256", horizons_queue["queue_sha256"]),
        ("offline_reparse_record_sha256", horizons_reparse["record_sha256"]),
    ):
        _require(inventory.get(key) == expected, f"truth_inventory_parent_mismatch:{key}")
    screens = _mapping(inventory.get("screening_by_window"), "truth_inventory_screening_not_object")
    window_ids = {window["window_id"] for window in windows}
    _require(set(screens) == window_ids, "truth_inventory_screening_window_domain")
    for screen in screens.values():
        _mapping(screen, "truth_inventory_screen_not_object")
        for key in (
            "skybot_rows",
            "plausible_objects",
            "horizons_requests_planned",
            "horizons_requests_completed",
            "horizons_requests_failed",
        ):
            _integer(screen.get(key), f"truth_inventory_screen_count_not_integer:{key}")
        if screen.get("status") == "geometry_unavailable":
            _require(
                screen.get("distinct_numbered_objects") is None,
                "truth_inventory_geometry_unavailable_distinct_not_null",
            )
            _require(
                screen.get("screens") is None,
                "truth_inventory_geometry_unavailable_screens_not_null",
            )
        else:
            _integer(
                screen.get("distinct_numbered_objects"),
                "truth_inventory_screen_count_not_integer:distinct_numbered_objects",
            )
            _sequence(screen.get("screens"), "truth_inventory_screen_rows_not_array")
        _sequence(screen.get("selected_horizons"), "truth_inventory_selected_not_array")
        _sequence(screen.get("horizons_requests"), "truth_inventory_horizons_requests_not_array")
        _require(
            isinstance(screen.get("coverage_partial"), bool),
            "truth_inventory_coverage_partial_not_bool",
        )
    object_windows = _sequence(
        inventory.get("object_windows"), "truth_inventory_object_windows_not_array"
    )
    requests = horizons_queue["ordered_requests"]
    _require(len(object_windows) == len(requests), "truth_inventory_object_window_cardinality")
    complete = unavailable = 0
    for ordinal, (item, request) in enumerate(zip(object_windows, requests, strict=True)):
        _mapping(item, "truth_inventory_object_window_not_object")
        _require(
            item.get("window_id") == request.get("window_id"),
            "truth_inventory_window_parent_mismatch",
        )
        _require(
            item.get("window_ordinal") == request.get("window_ordinal"),
            "truth_inventory_window_ordinal_mismatch",
        )
        _require(
            item.get("object_number") == request.get("object_number"),
            "truth_inventory_object_number_parent_mismatch",
        )
        _require(
            item.get("horizons_request_sha256") == request["request"]["request_sha256"],
            "truth_inventory_horizons_request_parent_mismatch",
        )
        status = item.get("truth_status")
        _require(status in {"complete", "unavailable"}, "truth_inventory_object_window_status")
        if status == "complete":
            complete += 1
            truth_record = _mapping(
                item.get("truth_record"), "truth_inventory_complete_record_missing"
            )
            _require(
                isinstance(item.get("case_id"), str), "truth_inventory_complete_case_id_missing"
            )
            _require(
                truth_record.get("case_id") == item.get("case_id"),
                "truth_inventory_case_id_mismatch",
            )
            _require(
                truth_record.get("window_id") == item.get("window_id"),
                "truth_inventory_truth_window_mismatch",
            )
            _require(
                truth_record.get("object_number") == item.get("object_number"),
                "truth_inventory_truth_object_mismatch",
            )
            exposures = _sequence(
                truth_record.get("exposures"), "truth_inventory_truth_exposures_not_array"
            )
            _require(len(exposures) == 6, "truth_inventory_truth_exposure_cardinality")
            eligibility = _mapping(
                truth_record.get("eligibility"), "truth_inventory_truth_eligibility_missing"
            )
            _require(
                eligibility == item.get("eligibility"),
                "truth_inventory_eligibility_projection_mismatch",
            )
            _require(
                isinstance(eligibility.get("eligible"), bool), "truth_inventory_eligible_not_bool"
            )
            geometric = _sequence(
                eligibility.get("geometrically_usable"), "truth_inventory_geometry_flags_missing"
            )
            _require(
                len(geometric) == len(exposures) and all(isinstance(x, bool) for x in geometric),
                "truth_inventory_geometry_flags_shape",
            )
            for exposure in exposures:
                _mapping(exposure, "truth_inventory_exposure_not_object")
                _mapping(
                    exposure.get("midpoint_prediction"),
                    "truth_inventory_midpoint_prediction_missing",
                )
        else:
            unavailable += 1
            _require(
                item.get("truth_record") is None or "truth_record" not in item,
                "truth_inventory_unavailable_has_truth_record",
            )
            _require(
                item.get("eligibility") is None or "eligibility" not in item,
                "truth_inventory_unavailable_has_eligibility",
            )
    return inventory, complete, unavailable


def _validate_resource_ledger(root: Path, skybot: dict) -> tuple[dict, str]:
    path = root / phase05_truth.RESOURCE_LEDGER_PATH
    ledger = _read_json(path)
    _require(
        ledger.get("schema_name") == "phase05_truth_resource_ledger",
        "truth_resource_ledger_schema",
    )
    _require(ledger.get("schema_version") == 1, "truth_resource_ledger_schema_version")
    _require(
        ledger.get("freeze_a_file_sha256") == phase05_truth.FREEZE_A_FILE_SHA256,
        "truth_resource_ledger_freeze_a_parent",
    )
    _require(
        ledger.get("freeze_b_file_sha256") == phase05_truth.FREEZE_B_FILE_SHA256,
        "truth_resource_ledger_freeze_b_parent",
    )
    _require(
        ledger.get("skybot_results_sha256") == skybot.get("record_sha256"),
        "truth_resource_ledger_skybot_parent",
    )
    integer_fields = (
        "skybot_logical_requests",
        "horizons_logical_requests",
        "attempt_count",
        "source_response_bytes",
        "pre_truth_source_response_bytes",
    )
    for field in integer_fields:
        _integer(ledger.get(field), f"truth_resource_ledger_field_not_integer:{field}")
    for field in ("truth_active_seconds", "pre_truth_campaign_active_seconds"):
        value = ledger.get(field)
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"truth_resource_ledger_field_not_numeric:{field}",
        )
    _sequence(ledger.get("requests"), "truth_resource_ledger_requests_not_array")
    _mapping(ledger.get("limits"), "truth_resource_ledger_limits_not_object")
    return ledger, _file_sha(path)[0]


def validate_phase05_frozen_schemas(root: Path) -> dict:
    """Validate Phase 05 frozen record structure and hashes only.

    The returned counts describe record cardinality/status fields. No matching,
    association, scoring, or scientific metrics are computed.
    """
    root = root.resolve()
    _freeze_a, windows, freeze_a_sha = _validate_freeze_a(root)
    freeze_b, freeze_b_sha, descriptor_count = _validate_freeze_b(root, windows)
    # This production verifier additionally confirms the exact 236 output
    # descriptors, result records, bundles and all parent artifact hashes.
    phase05_truth._verify_all_blind_artifacts(root, freeze_b)
    skybot, skybot_rows = _validate_skybot(root, freeze_b)
    horizons_queue, horizons_reparse, horizons_count = _validate_horizons(root, windows, skybot)
    resource_ledger, resource_ledger_sha = _validate_resource_ledger(root, skybot)
    inventory, complete, unavailable = _validate_inventory(
        root, windows, skybot, horizons_queue, horizons_reparse
    )
    result = {
        "schema_name": "phase05_structural_schema_preflight",
        "schema_version": 1,
        "structural_only": True,
        "scientific_metrics_computed": False,
        "freeze_a_file_sha256": freeze_a_sha,
        "freeze_b_file_sha256": freeze_b_sha,
        "skybot_results_sha256": skybot["record_sha256"],
        "horizons_queue_sha256": horizons_queue["queue_sha256"],
        "horizons_results_sha256": horizons_reparse["record_sha256"],
        "truth_inventory_sha256": inventory["record_sha256"],
        "resource_ledger_file_sha256": resource_ledger_sha,
        "window_count": len(windows),
        "freeze_b_case_count": len(freeze_b["ordered_cases"]),
        "freeze_b_success_count": freeze_b["success_count"],
        "freeze_b_failure_count": freeze_b["failure_count"],
        "freeze_b_output_descriptor_count": descriptor_count,
        "skybot_result_count": len(skybot["results"]),
        "skybot_raw_hit_row_count": skybot_rows,
        "horizons_queue_request_count": horizons_count,
        "horizons_result_count": len(horizons_reparse["results"]),
        "truth_object_window_count": len(inventory["object_windows"]),
        "truth_complete_record_count": complete,
        "truth_unavailable_record_count": unavailable,
        "resource_ledger_request_record_count": len(resource_ledger["requests"]),
        "record_sha256": "",
    }
    result["record_sha256"] = _canonical_sha(
        {key: value for key, value in result.items() if key != "record_sha256"}
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    print(json.dumps(validate_phase05_frozen_schemas(args.root), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
