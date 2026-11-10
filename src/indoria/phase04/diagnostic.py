"""Read-only audit of the accepted Phase 03 frozen attrition evidence."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from indoria.benchmark.score import (
    _detection_match_maps,
    _tracklet_edges_for_window,
    _truth_appearances,
)
from indoria.phase04.corpus import canonical_sha256, sha256_file

FREEZE_B = "data/derived/phase03-cadence-first-v1/freeze-b.json"
FREEZE_C = "data/derived/phase03-cadence-first-v1/freeze-c-distinct-preparation.json"
SCORE = "runs/phase03/scores/38ce2b5fa4e526eb282605ca951de82aaf8ea5d72bfc37f9ddd6dc885060d0c0.json"
EXPECTED = {
    FREEZE_B: "d46fa6a5f4ee26cc62fde10f55309131daaa255177066a525f7ce1050d8ee76b",
    FREEZE_C: "a510faa9c11bb42532b1eb6648dc84eb78e09a29ea77886921367ce6ef4d2621",
    SCORE: "155a3281f25f2d9eafd04405a465f757d302b87191c3e9d579a3888a82f2b8d2",
}


class DiagnosticError(ValueError):
    """Sealed Phase 03 diagnostic parents are absent, mismatched, or malformed."""


def _json(root: Path, relative: str) -> dict[str, Any]:
    try:
        value = json.loads((root / relative).read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DiagnosticError(f"required_phase03_artifact_invalid:{relative}") from error
    if not isinstance(value, dict):
        raise DiagnosticError(f"required_phase03_record_not_object:{relative}")
    return value


def _verify_record(root: Path, artifact: dict[str, Any]) -> Path:
    if set(artifact) < {"path", "sha256", "size_bytes"}:
        raise DiagnosticError("artifact_descriptor_incomplete")
    path = root / artifact["path"]
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise DiagnosticError("artifact_path_escape") from error
    digest, size = sha256_file(path)
    if digest != artifact["sha256"] or size != artifact["size_bytes"]:
        raise DiagnosticError("phase03_artifact_hash_mismatch")
    return path


def _exposure_identity(value: str) -> tuple[str, int, int, int, str]:
    parts = value.split(":")
    if len(parts) != 5:
        raise DiagnosticError("phase03_exposure_identity_invalid")
    return parts[0], int(parts[1]), int(parts[2]), int(parts[3]), parts[4]


def build_phase03_attrition_diagnostic(root: Path) -> dict[str, Any]:
    """Validate and summarize accepted Freeze B/C and sealed score without writes."""
    root = root.resolve()
    for relative, digest in EXPECTED.items():
        if sha256_file(root / relative)[0] != digest:
            raise DiagnosticError(f"accepted_phase03_parent_hash_mismatch:{relative}")
    freeze_b = _json(root, FREEZE_B)
    freeze_c = _json(root, FREEZE_C)
    score = _json(root, SCORE)
    if freeze_b.get("status") != "success" or freeze_c.get("status") != "success":
        raise DiagnosticError("phase03_freeze_status_invalid")
    case_order = [case.get("case_id") for case in freeze_b.get("cases", [])]
    if len(case_order) != 8 or freeze_c.get("case_order") != case_order:
        raise DiagnosticError("phase03_freeze_case_order_invalid")
    if score.get("status") != "success":
        raise DiagnosticError("accepted_phase03_score_not_success")
    if score.get("input_freeze_sha256") != canonical_sha256(freeze_b):
        raise DiagnosticError("phase03_score_does_not_parent_freeze_b")
    if score.get("output_freeze_sha256") != canonical_sha256(freeze_c):
        raise DiagnosticError("phase03_score_does_not_parent_freeze_c")
    if [case.get("case_id") for case in score.get("case_scores", [])] != case_order:
        raise DiagnosticError("phase03_score_case_order_invalid")

    verified_output_artifacts = []
    for artifact in freeze_c.get("outputs", []):
        _verify_record(root, artifact)
        verified_output_artifacts.append(
            {
                "path": artifact["path"],
                "sha256": artifact["sha256"],
                "size_bytes": artifact["size_bytes"],
            }
        )
    if len(verified_output_artifacts) != 80:
        raise DiagnosticError("phase03_frozen_output_count_unexpected")
    attestation_descriptor = score.get("output_commitment_attestation_artifact")
    if not isinstance(attestation_descriptor, dict):
        raise DiagnosticError("phase03_score_attestation_descriptor_missing")
    attestation = _json(root, attestation_descriptor["path"])
    if sha256_file(root / attestation_descriptor["path"]) != (
        attestation_descriptor["sha256"],
        attestation_descriptor["size_bytes"],
    ):
        raise DiagnosticError("phase03_score_attestation_hash_mismatch")
    if (
        attestation.get("status") != "coordinator_verified"
        or attestation.get("code_head") != freeze_c.get("code_head")
        or attestation.get("output_freeze_file_sha256") != EXPECTED[FREEZE_C]
        or attestation.get("input_freeze_record_sha256") != canonical_sha256(freeze_b)
        or attestation.get("output_freeze_record_sha256") != canonical_sha256(freeze_c)
    ):
        raise DiagnosticError("phase03_attestation_parent_mismatch")

    truth_cases = []
    candidate_tables = []
    case_details = []
    nights: set[str] = set()
    freeze_c_by_case = {case["case_id"]: case for case in freeze_c.get("cases", [])}
    score_by_case = {case["case_id"]: case for case in score.get("case_scores", [])}
    exposure_union: set[str] = set()
    for frozen_case in freeze_b["cases"]:
        case_id = frozen_case["case_id"]
        _verify_record(root, frozen_case["truth"])
        truth_record = _json(root, frozen_case["truth"]["path"])
        truth_rows = _truth_appearances(truth_record)
        exposures = [row["exposure_id"] for row in truth_rows]
        exposure_union.update(exposures)
        for exposure_id in exposures:
            filefracday, _field_id, _ccdid, _qid, _filter = _exposure_identity(exposure_id)
            nights.add(f"{filefracday[:4]}-{filefracday[4:6]}-{filefracday[6:8]}")
        truth_case = {
            **frozen_case,
            "truth_record": truth_record,
            "truth_rows": truth_rows,
            "execution": "success",
        }
        truth_cases.append(truth_case)
        output_case = freeze_c_by_case.get(case_id)
        score_case = score_by_case.get(case_id)
        if output_case is None or output_case.get("status") != "success" or score_case is None:
            raise DiagnosticError("phase03_case_output_or_score_missing")
        result_artifact = output_case["result"]
        _verify_record(root, result_artifact)
        result = _json(root, result_artifact["path"])
        paths = {item["kind"]: item for item in result.get("scientific_outputs", [])}
        if not {"candidates", "tracklets"} <= set(paths):
            raise DiagnosticError("phase03_case_missing_scientific_tables")
        loaded: dict[str, dict[str, Any]] = {}
        for kind in ("candidates", "tracklets"):
            _verify_record(root, paths[kind])
            loaded[kind] = _json(root, paths[kind]["path"])
        window_id = frozen_case["window_id"]
        candidate_tables.append(
            {
                "window_id": window_id,
                "candidate_table": loaded["candidates"],
                "tracklet_table": loaded["tracklets"],
            }
        )
        detections = loaded["candidates"].get("detections", [])
        stationary_ids = set(loaded["candidates"].get("stationary_detection_ids", []))
        exposure_counts = Counter(row.get("exposure_id") for row in detections)
        case_details.append(
            {
                "case_id": case_id,
                "object_number": frozen_case["object_number"],
                "window_id": window_id,
                "truth_artifact_sha256": frozen_case["truth"]["sha256"],
                "truth_appearance_count": len(truth_rows),
                "usable_appearance_count": score_case["geometrically_usable_appearances"],
                "raw_truth_associations": score_case["raw_detected_appearances"],
                "post_stationarity_truth_associations": score_case[
                    "eligible_post_stationarity_detected_appearances"
                ],
                "recovered": score_case["recovered"],
                "unmatched_tracklets": score_case["unmatched_tracklets"],
                "ambiguous_tracklets": score_case["ambiguous_tracklets"],
                "candidate_count": len(detections),
                "classically_eligible_candidate_count": sum(
                    row.get("eligible") is True for row in detections
                ),
                "stationary_suppressed_detection_count": len(stationary_ids),
                "unsuppressed_eligible_candidate_count": sum(
                    row.get("eligible") is True
                    and row.get("stationary_group_id") is None
                    and row.get("detection_id") not in stationary_ids
                    for row in detections
                ),
                "stationary_group_count": len(loaded["candidates"].get("stationary_groups", [])),
                "extraction_count_by_exposure": dict(sorted(exposure_counts.items())),
                "link_counts": loaded["tracklets"].get("counts", {}),
                "accepted_tracklet_count": len(loaded["tracklets"].get("tracklets", [])),
                "candidate_table_sha256": paths["candidates"]["sha256"],
                "tracklet_table_sha256": paths["tracklets"]["sha256"],
                "blind_result_sha256": result_artifact["sha256"],
            }
        )

    match_maps = _detection_match_maps(truth_cases, candidate_tables)
    raw_status = Counter()
    raw_match_rows = 0
    raw_by_appearance: dict[tuple[str, str], dict[str, Any]] = {}
    eligible_by_appearance: dict[tuple[str, str], dict[str, Any]] = {}
    for match in match_maps["raw"].values():
        raw_match_rows += 1
        raw_by_appearance[(match["case_id"], match["exposure_id"])] = match
        detection = match["detection"]
        if detection.get("eligible") is not True:
            raw_status["raw_matched_but_classically_ineligible"] += 1
        elif detection.get("stationary_group_id") is not None or detection.get(
            "detection_id"
        ) in set().union(
            *(
                set(item["candidate_table"].get("stationary_detection_ids", []))
                for item in candidate_tables
                if item["window_id"] == match["window_id"]
            )
        ):
            raw_status["raw_matched_and_stationary_suppressed"] += 1
        else:
            raw_status["raw_matched_candidate_not_suppressed"] += 1
    post_ids = set(match_maps["eligible"])
    for match in match_maps["eligible"].values():
        eligible_by_appearance[(match["case_id"], match["exposure_id"])] = match
    link_admissibility: dict[str, Any] = {}
    link_info_by_window: dict[str, dict[str, Any]] = {}
    for window_id in sorted({case["window_id"] for case in truth_cases}):
        cases = [case for case in truth_cases if case["window_id"] == window_id]
        tables = [item for item in candidate_tables if item["window_id"] == window_id]
        link_info = _tracklet_edges_for_window(cases, tables, match_maps)
        link_info_by_window[window_id] = link_info
        represented_post_matches = set()
        for tracklet in link_info["tracklets"].values():
            represented_post_matches.update(
                (window_id, member_id)
                for member_id in tracklet["member_detection_ids"]
                if (window_id, member_id) in post_ids
            )
        link_admissibility[window_id] = {
            "accepted_tracklet_count": len(link_info["tracklets"]),
            "matched_post_stationarity_detections_in_tracklets": len(represented_post_matches),
            "qualifying_truth_tracklet_edges": sum(
                len(rows) for rows in link_info["qualified_by_truth"].values()
            ),
            "unmatched_tracklet_count": sum(
                not any(edge["matched_members"] > 0 for edge in alternatives)
                for alternatives in link_info["alternatives"].values()
            ),
            "case_associations": {
                case_id: [
                    {
                        "tracklet_id": item["tracklet_id"],
                        "matched_member_count": item["matched_member_count"],
                        "member_count": item["member_count"],
                        "matched_span_minutes": item["matched_span_minutes"],
                        "purity": item["purity"],
                        "recovered": item["recovered"],
                    }
                    for item in link_info["case_tracklets"].get(case_id, [])
                ]
                for case_id in sorted(link_info["case_tracklets"])
            },
        }

    table_by_window = {item["window_id"]: item for item in candidate_tables}
    appearance_rows = []
    appearance_status = Counter()
    for case in truth_cases:
        for truth in case["truth_rows"]:
            exposure_id = truth["exposure_id"]
            raw = raw_by_appearance.get((case["case_id"], exposure_id))
            post = eligible_by_appearance.get((case["case_id"], exposure_id))
            raw_detection = raw["detection"] if raw else None
            post_detection = post["detection"] if post else None
            table = table_by_window[case["window_id"]]["candidate_table"]
            stationary_ids = set(table.get("stationary_detection_ids", []))
            stationary_member_ids = {
                member_id
                for group in table.get("stationary_groups", [])
                for member_id in group.get("member_ids", [])
            }
            raw_is_stationary = raw_detection is not None and (
                raw_detection.get("detection_id") in stationary_ids
                or raw_detection.get("detection_id") in stationary_member_ids
                or raw_detection.get("stationary_group_id") is not None
            )
            status = "no_raw_match"
            flags: list[str] = []
            stationary_evidence = None
            if raw_detection is not None:
                if raw_detection.get("eligible") is not True:
                    status = "raw_but_classically_ineligible"
                    flags = sorted(str(item) for item in raw_detection.get("quality_reasons", []))
                elif raw_is_stationary:
                    status = "eligible_but_stationary_suppressed"
                    group_id = raw_detection.get("stationary_group_id")
                    group = next(
                        (
                            row
                            for row in table.get("stationary_groups", [])
                            if row.get("group_id") == group_id
                            or raw_detection["detection_id"] in row.get("member_ids", [])
                        ),
                        None,
                    )
                    if group is not None:
                        stationary_evidence = {
                            "group_id": group.get("group_id"),
                            "member_count": len(group.get("member_ids", [])),
                            "chi2": group.get("chi2"),
                        }
                else:
                    status = "eligible_unsuppressed"
            appearance_status[status] += 1
            linker_support = []
            selected_detection_ids = {
                detection["detection_id"]
                for detection in (raw_detection, post_detection)
                if detection is not None
            }
            for tracklet in link_info_by_window[case["window_id"]]["tracklets"].values():
                linked = selected_detection_ids.intersection(tracklet["member_detection_ids"])
                if linked:
                    linker_support.append(
                        {
                            "tracklet_id": tracklet["tracklet_id"],
                            "matched_pipeline_detection_ids": sorted(linked),
                            "member_count": len(tracklet["member_detection_ids"]),
                        }
                    )
            qualifying = [
                row
                for row in link_info_by_window[case["window_id"]]["case_tracklets"].get(
                    case["case_id"], []
                )
                if row["tracklet_id"] in {item["tracklet_id"] for item in linker_support}
            ]
            appearance_rows.append(
                {
                    "case_id": case["case_id"],
                    "object_number": case["object_number"],
                    "window_id": case["window_id"],
                    "exposure_id": exposure_id,
                    "truth_status": status,
                    "raw_associated_detection_id": (
                        raw_detection.get("detection_id") if raw_detection is not None else None
                    ),
                    "raw_match_separation_arcsec": raw.get("separation_arcsec") if raw else None,
                    "raw_detection_classical_eligible": (
                        raw_detection.get("eligible") if raw_detection is not None else None
                    ),
                    "raw_detection_stationary_suppressed": (
                        raw_is_stationary if raw_detection is not None else None
                    ),
                    "raw_detection_quality_flags": flags,
                    "stationary_group_evidence": stationary_evidence,
                    "post_stationarity_associated_detection_id": (
                        post_detection.get("detection_id") if post_detection is not None else None
                    ),
                    "post_stationarity_match_separation_arcsec": (
                        post.get("separation_arcsec") if post else None
                    ),
                    "linker_support": linker_support,
                    "qualifying_tracklet_edges": [
                        {
                            "tracklet_id": row["tracklet_id"],
                            "matched_members": row["matched_member_count"],
                            "purity": row["purity"],
                            "matched_span_minutes": row["matched_span_minutes"],
                            "recovered": row["recovered"],
                        }
                        for row in qualifying
                    ],
                }
            )

    aggregate = {
        "frozen_case_count": len(case_details),
        "distinct_object_count": len({str(item["object_number"]) for item in case_details}),
        "distinct_window_count": len({item["window_id"] for item in case_details}),
        "distinct_utc_nights": len(nights),
        "truth_appearances": sum(item["truth_appearance_count"] for item in case_details),
        "usable_appearances": sum(item["usable_appearance_count"] for item in case_details),
        "raw_truth_associations": sum(item["raw_truth_associations"] for item in case_details),
        "post_stationarity_truth_associations": sum(
            item["post_stationarity_truth_associations"] for item in case_details
        ),
        "raw_matched_candidate_status": dict(sorted(raw_status.items())),
        "appearance_stage_status": dict(sorted(appearance_status.items())),
        "raw_matched_candidate_status_total": raw_match_rows,
        "raw_matched_eligible_quality_count": sum(
            row["raw_detection_classical_eligible"] is True
            for row in appearance_rows
            if row["raw_associated_detection_id"] is not None
        ),
        "raw_matched_stationary_membership_count": sum(
            row["raw_detection_stationary_suppressed"] is True
            for row in appearance_rows
            if row["raw_associated_detection_id"] is not None
        ),
        "raw_matched_eligible_and_stationary_count": sum(
            row["raw_detection_classical_eligible"] is True
            and row["raw_detection_stationary_suppressed"] is True
            for row in appearance_rows
            if row["raw_associated_detection_id"] is not None
        ),
        "raw_matched_ineligible_and_stationary_count": sum(
            row["raw_detection_classical_eligible"] is False
            and row["raw_detection_stationary_suppressed"] is True
            for row in appearance_rows
            if row["raw_associated_detection_id"] is not None
        ),
        "non_raw_usable_appearances": sum(item["usable_appearance_count"] for item in case_details)
        - raw_match_rows,
        "post_stationarity_associations_in_tracklet_members": sum(
            item["matched_post_stationarity_detections_in_tracklets"]
            for item in link_admissibility.values()
        ),
        "accepted_tracklets": sum(item["accepted_tracklet_count"] for item in case_details),
        "recovered_object_windows": sum(item["recovered"] is True for item in case_details),
        "total_classical_detections": sum(item["candidate_count"] for item in case_details),
        "total_classically_eligible_detections": sum(
            item["classically_eligible_candidate_count"] for item in case_details
        ),
        "total_stationary_suppressed_detections": sum(
            item["stationary_suppressed_detection_count"] for item in case_details
        ),
        "total_unsuppressed_eligible_detections": sum(
            item["unsuppressed_eligible_candidate_count"] for item in case_details
        ),
        "linker_counts": {
            key: sum(
                item["link_counts"].get(key, 0)
                for item in case_details
                if isinstance(item["link_counts"].get(key, 0), (int, float))
            )
            for key in (
                "raw_candidate_pairs",
                "exact_admissible_seed_pairs",
                "root_impossible_seeds",
                "root_viable_seeds",
                "visited_hypothesis_nodes",
                "final_hypotheses",
            )
        },
    }
    if aggregate["raw_truth_associations"] != score["denominators"]["raw_detected_appearances"]:
        raise DiagnosticError("read_only_reassociation_disagrees_with_sealed_score_raw")
    if (
        aggregate["post_stationarity_truth_associations"]
        != score["denominators"]["eligible_post_stationarity_detected_appearances"]
    ):
        raise DiagnosticError(
            "read_only_reassociation_disagrees_with_sealed_score_post_stationarity"
        )
    return {
        "schema_name": "phase04_phase03_attrition_diagnostic",
        "schema_version": 1,
        "read_only": True,
        "no_phase03_execution_or_score_invoked": True,
        "parents": {relative: digest for relative, digest in EXPECTED.items()},
        "phase03_case_order": case_order,
        "phase03_exposure_count": len(exposure_union),
        "verified_output_count": len(verified_output_artifacts),
        "verified_output_set_sha256": hashlib.sha256(
            json.dumps(verified_output_artifacts, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "aggregate": aggregate,
        "cases": case_details,
        "appearances": appearance_rows,
        "linker_admissibility": link_admissibility,
        "interpretation": {
            "observed": "Frozen evidence records attrition from 33 raw truth-associated appearances to 14 post-stationarity associations and 1 recovered object-window.",
            "causal_limit": "These stage counts do not establish that stationary suppression alone caused failed recovery. Individual exposure-level instrumentation is not complete for all intermediate rejection causes; unavailable attribution is unknown.",
            "development_rule": "Any Phase 04 diagnostic-derived groups are diagnostic-only and excluded from fresh validation/test. No Phase 03 case was rerun.",
        },
    }
