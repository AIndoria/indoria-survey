"""Post-freeze, deterministic truth scoring helpers."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from scipy.optimize import linear_sum_assignment

from indoria.benchmark.schemas import (
    canonical_sha256,
    seal_record,
    validate_record,
    verify_artifact,
)
from indoria.benchmark.truth import verify_i41_truth_provenance

MATCH_RADIUS_ARCSEC = 2.0


def angular_separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    if not all(math.isfinite(x) for x in (ra1, dec1, ra2, dec2)):
        raise ValueError("nonfinite sky coordinate")
    return float(
        SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
        .separation(SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg))
        .arcsec
    )


def match_detections(
    truth: list[dict], candidates: list[dict], radius_arcsec: float = MATCH_RADIUS_ARCSEC
) -> dict:
    if not math.isfinite(radius_arcsec) or radius_arcsec <= 0:
        raise ValueError("invalid fixed matching radius")
    if not truth or not candidates:
        return {
            "matches": [],
            "unmatched_truth": list(range(len(truth))),
            "unmatched_candidates": list(range(len(candidates))),
            "alternatives": [],
        }
    distance = np.full((len(truth), len(candidates)), np.inf)
    for i, t in enumerate(truth):
        for j, c in enumerate(candidates):
            distance[i, j] = angular_separation_arcsec(
                t["ra_deg"], t["dec_deg"], c["ra_deg"], c["dec_deg"]
            )
    valid = distance <= radius_arcsec
    # A private dummy column for every truth row permits unmatched truths. The
    # reward exceeds the largest possible aggregate distance change, so the
    # assignment first maximizes valid-edge cardinality and only then minimizes
    # total angular separation.
    rows, cols = _maximum_cardinality_minimum_distance(valid, distance, radius_arcsec)
    matches = []
    for i, j in zip(rows, cols, strict=True):
        if j < len(candidates) and valid[i, j]:
            matches.append(
                {
                    "truth_index": int(i),
                    "candidate_index": int(j),
                    "separation_arcsec": float(distance[i, j]),
                }
            )
    ti = {m["truth_index"] for m in matches}
    ci = {m["candidate_index"] for m in matches}
    alternatives = [
        {"truth_index": i, "candidate_index": j, "separation_arcsec": float(distance[i, j])}
        for i in range(len(truth))
        for j in range(len(candidates))
        if valid[i, j]
        and not any(m["truth_index"] == i and m["candidate_index"] == j for m in matches)
    ]
    return {
        "matches": matches,
        "unmatched_truth": [i for i in range(len(truth)) if i not in ti],
        "unmatched_candidates": [j for j in range(len(candidates)) if j not in ci],
        "alternatives": alternatives,
    }


def _maximum_cardinality_minimum_distance(
    valid: np.ndarray, distance: np.ndarray, radius_arcsec: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lexicographically maximize valid-edge count, then minimize valid distance.

    Each truth row has its own dummy unmatched column. Invalid real edges receive
    a cost larger than any possible assignment improvement, while a valid edge
    receives a cardinality reward larger than the maximum aggregate distance
    difference across all possible matches.
    """
    n_truth, n_candidates = valid.shape
    if n_truth == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    max_matches = min(n_truth, n_candidates)
    reward = (max_matches + 1) * (radius_arcsec + 1.0)
    invalid_cost = reward * (max_matches + 2)
    cost = np.zeros((n_truth, n_candidates + n_truth), dtype=float)
    cost[:, :n_candidates] = invalid_cost
    cost[:, :n_candidates][valid] = distance[valid] - reward
    return linear_sum_assignment(cost)


def recovery(tracklet_matches: list[dict], exposure_count: int, span_minutes: float) -> bool:
    if len(tracklet_matches) < 4 or span_minutes < 20:
        return False
    purity = sum(bool(x.get("truth_match")) for x in tracklet_matches) / len(tracklet_matches)
    ids = {x.get("exposure_id") for x in tracklet_matches if x.get("truth_match")}
    return purity >= 0.8 and len(ids) >= 4 and exposure_count >= 4


def truth_ellipse_covariance(exposure: dict) -> np.ndarray | None:
    """Convert Horizons quantity 37 formal 3-sigma axes to east/north 1-sigma covariance."""
    major = exposure.get("ellipse_major_3sigma_arcsec")
    minor = exposure.get("ellipse_minor_3sigma_arcsec")
    theta = exposure.get("ellipse_theta_deg")
    if major is None or minor is None or theta is None:
        return None
    if not all(
        math.isfinite(float(x)) and float(x) > 0 for x in (major, minor)
    ) or not math.isfinite(float(theta)):
        return None
    # Horizons Theta is clockwise from increasing RA toward increasing DEC;
    # the east/north major-axis vector is therefore (cos(theta), sin(theta)).
    angle = math.radians(float(theta))
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    sigma = np.diag([(float(major) / 3) ** 2, (float(minor) / 3) ** 2])
    return rotation @ sigma @ rotation.T


def _offset_east_north_arcsec(truth: dict, candidate: dict) -> np.ndarray:
    origin = SkyCoord(ra=float(truth["ra_deg"]) * u.deg, dec=float(truth["dec_deg"]) * u.deg)
    target = SkyCoord(
        ra=float(candidate["ra_deg"]) * u.deg, dec=float(candidate["dec_deg"]) * u.deg
    )
    lon, lat = origin.spherical_offsets_to(target)
    return np.array([lon.to_value(u.arcsec), lat.to_value(u.arcsec)], dtype=float)


def _truth_position_covariance(exposure: dict) -> np.ndarray | None:
    covariance = truth_ellipse_covariance(exposure)
    if covariance is not None:
        return covariance
    ra3 = exposure.get("ra_3sigma_arcsec")
    dec3 = exposure.get("dec_3sigma_arcsec")
    dec = exposure.get("dec_deg")
    if not all(x is not None and math.isfinite(float(x)) and float(x) > 0 for x in (ra3, dec3)):
        return None
    if dec is None or not math.isfinite(float(dec)) or abs(float(dec)) > 90:
        return None
    east_sigma = float(ra3) / 3.0 * math.cos(math.radians(float(dec)))
    north_sigma = float(dec3) / 3.0
    covariance = np.diag([east_sigma**2, north_sigma**2])
    return covariance if np.linalg.eigvalsh(covariance).min() > 0 else None


def _weighted_truth_velocity(
    matched: list[dict], tangent_origin_icrs_deg: tuple[float, float] | None = None
) -> dict:
    """GLS linear truth fit at exact matched times and the supplied tangent origin."""
    if len(matched) < 2:
        return {"status": "insufficient_matched_times"}
    origin_values = tangent_origin_icrs_deg or (
        float(matched[0]["truth"]["ra_deg"]),
        float(matched[0]["truth"]["dec_deg"]),
    )
    origin = SkyCoord(ra=origin_values[0] * u.deg, dec=origin_values[1] * u.deg, frame="icrs")
    coordinates = SkyCoord(
        ra=[float(x["truth"]["ra_deg"]) for x in matched] * u.deg,
        dec=[float(x["truth"]["dec_deg"]) for x in matched] * u.deg,
        frame="icrs",
    )
    offsets = coordinates.transform_to(SkyOffsetFrame(origin=origin))
    positions = np.column_stack((offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)))
    times = np.asarray([float(x["time_tai_mjd"]) for x in matched], dtype=float)
    times_min = (times - times[0]) * 1440.0
    covariance = [_truth_position_covariance(x["truth"]) for x in matched]
    if any(x is None for x in covariance):
        return {"status": "truth_covariance_unavailable"}
    design = np.zeros((2 * len(matched), 4), dtype=float)
    values = np.empty(2 * len(matched), dtype=float)
    weight = np.zeros((2 * len(matched), 2 * len(matched)), dtype=float)
    for i, (tau, position, cov) in enumerate(zip(times_min, positions, covariance, strict=True)):
        design[2 * i] = [1.0, tau, 0.0, 0.0]
        design[2 * i + 1] = [0.0, 0.0, 1.0, tau]
        values[2 * i : 2 * i + 2] = position
        try:
            weight[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            return {"status": "truth_covariance_singular"}
    try:
        beta = np.linalg.solve(design.T @ weight @ design, design.T @ weight @ values)
    except np.linalg.LinAlgError:
        return {"status": "truth_fit_singular"}
    fitted = (design @ beta).reshape((-1, 2))
    curvature = positions - fitted
    radial = np.linalg.norm(curvature, axis=1)
    return {
        "status": "success",
        "velocity_east_north_arcsec_min": [float(beta[1]), float(beta[3])],
        "curvature_residuals_east_north_arcsec": curvature.tolist(),
        "curvature_rms_arcsec": float(np.sqrt(np.mean(np.sum(curvature**2, axis=1)))),
        "curvature_p95_arcsec": float(np.quantile(radial, 0.95)),
        "tangent_origin_icrs_deg": [float(origin.ra.deg), float(origin.dec.deg)],
        "matched_time_count": len(matched),
        "fit_method": "generalized_least_squares_formal_truth_covariance",
    }


def _assign_tracklets(
    truth_ids: list[str], tracklet_edges: dict[tuple[str, str], dict]
) -> dict[str, str]:
    """Maximize matched members, then minimize residual and stable sorted IDs."""
    truth_ids = sorted(truth_ids)
    tracklet_ids = sorted({tracklet_id for _, tracklet_id in tracklet_edges})
    if not truth_ids or not tracklet_ids:
        return {}
    max_members = max(edge["matched_members"] for edge in tracklet_edges.values())
    max_pairs = min(len(truth_ids), len(tracklet_ids))
    reward = 4.0 * max_members * max_pairs + 1.0
    invalid_cost = reward * (max_pairs + 2)
    cost = np.zeros((len(truth_ids), len(tracklet_ids) + len(truth_ids)), dtype=float)
    cost[:, : len(tracklet_ids)] = invalid_cost
    for i, truth_id in enumerate(truth_ids):
        for j, tracklet_id in enumerate(tracklet_ids):
            edge = tracklet_edges.get((truth_id, tracklet_id))
            if edge is not None:
                cost[i, j] = -reward * edge["matched_members"] + edge["residual_cost_arcsec2"]
    rows, cols = linear_sum_assignment(cost)
    return {
        truth_ids[i]: tracklet_ids[j]
        for i, j in zip(rows, cols, strict=True)
        if j < len(tracklet_ids) and (truth_ids[i], tracklet_ids[j]) in tracklet_edges
    }


def _truth_appearances(record: dict) -> list[dict]:
    rows = []
    for exposure in record["exposures"]:
        prediction = exposure.get("midpoint_prediction")
        if not isinstance(prediction, dict):
            continue
        row = dict(prediction)
        row["exposure_id"] = exposure["exposure_id"]
        rows.append(row)
    return rows


def _detection_match_maps(truth_cases: list[dict], candidate_tables: list[dict]) -> dict:
    """Associate detections one-to-one across all truths in each window/exposure."""
    by_window_exposure_truth: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    for case in truth_cases:
        truth_record = case["truth_record"]
        for row in _truth_appearances(truth_record):
            by_window_exposure_truth.setdefault((case["window_id"], row["exposure_id"]), []).append(
                (case, row)
            )

    tables_by_window: dict[str, list[dict]] = {}
    for item in candidate_tables:
        tables_by_window.setdefault(item["window_id"], []).append(item)

    raw_map: dict[tuple[str, str], dict] = {}
    eligible_map: dict[tuple[str, str], dict] = {}
    alternatives: dict[str, list] = {}
    raw_detection_ids: set[str] = set()
    eligible_detection_ids: set[str] = set()
    all_truth_cases = {case["case_id"]: case for case in truth_cases}
    for (window_id, exposure_id), truth_rows in sorted(by_window_exposure_truth.items()):
        truth_rows.sort(key=lambda pair: (pair[0]["case_id"], pair[0]["object_number"]))
        truths = [row for _, row in truth_rows]
        detections = []
        for table_item in tables_by_window.get(window_id, []):
            for detection in table_item["candidate_table"].get("detections", []):
                if detection["exposure_id"] == exposure_id:
                    detections.append(detection)
        # The same window may be represented by multiple truth cases. Identical
        # blind outputs are deduplicated by immutable detection identity.
        unique_detections = {d["detection_id"]: d for d in detections}
        detections = [unique_detections[key] for key in sorted(unique_detections)]
        if not detections:
            continue
        eligible_indices = [
            i
            for i, detection in enumerate(detections)
            if detection.get("eligible") is True
            and detection.get("stationary_group_id") is None
            and detection["detection_id"]
            not in set().union(
                *(
                    set(item["candidate_table"].get("stationary_detection_ids", []))
                    for item in tables_by_window.get(window_id, [])
                )
            )
        ]
        eligible_detections = [detections[i] for i in eligible_indices]
        matched_raw = match_detections(truths, detections)
        matched_eligible = match_detections(truths, eligible_detections)
        truth_case_rows = [case for case, _ in truth_rows]
        for match in matched_raw["matches"]:
            truth_case = truth_case_rows[match["truth_index"]]
            detection = detections[match["candidate_index"]]
            raw_map[(window_id, detection["detection_id"])] = {
                "window_id": window_id,
                "case_id": truth_case["case_id"],
                "exposure_id": exposure_id,
                "separation_arcsec": match["separation_arcsec"],
                "truth": truths[match["truth_index"]],
                "detection": detection,
            }
            raw_detection_ids.add(detection["detection_id"])
        for match in matched_eligible["matches"]:
            truth_case = truth_case_rows[match["truth_index"]]
            detection = eligible_detections[match["candidate_index"]]
            eligible_map[(window_id, detection["detection_id"])] = {
                "window_id": window_id,
                "case_id": truth_case["case_id"],
                "exposure_id": exposure_id,
                "separation_arcsec": match["separation_arcsec"],
                "truth": truths[match["truth_index"]],
                "detection": detection,
            }
            eligible_detection_ids.add(detection["detection_id"])
        alternatives[window_id + ":" + exposure_id] = matched_eligible["alternatives"]
    return {
        "raw": raw_map,
        "eligible": eligible_map,
        "alternatives": alternatives,
        "raw_detection_ids": raw_detection_ids,
        "eligible_detection_ids": eligible_detection_ids,
        "all_truth_cases": all_truth_cases,
    }


def _tracklet_edges_for_window(
    window_cases: list[dict], candidate_tables: list[dict], match_maps: dict
):
    window_id = window_cases[0]["window_id"] if window_cases else ""
    tracklets_by_id = {}
    for item in candidate_tables:
        for tracklet in item["tracklet_table"].get("tracklets", []):
            tracklet_id = tracklet["tracklet_id"]
            previous = tracklets_by_id.get(tracklet_id)
            if previous is not None and previous != tracklet:
                raise ValueError("same window produced conflicting records for one tracklet ID")
            tracklets_by_id[tracklet_id] = tracklet

    truth_ids = sorted(case["case_id"] for case in window_cases)
    edges: dict[tuple[str, str], dict] = {}
    tracklet_truth_alternatives: dict[str, list[dict]] = {}
    for tracklet_id, tracklet in sorted(tracklets_by_id.items()):
        member_ids = list(tracklet["member_detection_ids"])
        mapped = [match_maps["eligible"].get((window_id, member_id)) for member_id in member_ids]
        counts: dict[str, list] = {}
        for member_id, match in zip(member_ids, mapped, strict=True):
            if match is not None:
                counts.setdefault(match["case_id"], []).append((member_id, match))
        member_times = {
            detection_id: float(time_mjd)
            for detection_id, time_mjd in zip(
                member_ids, tracklet["member_times_tai_mjd"], strict=True
            )
        }
        candidate_edges = []
        for case_id, member_matches in sorted(counts.items()):
            span = (
                max(member_times[item[0]] for item in member_matches)
                - min(member_times[item[0]] for item in member_matches)
            ) * 1440.0
            residual_cost = sum(float(item[1]["separation_arcsec"]) ** 2 for item in member_matches)
            edge = {
                "matched_members": len(member_matches),
                "residual_cost_arcsec2": residual_cost,
                "purity": len(member_matches) / len(member_ids),
                "matched_span_minutes": span,
                "member_ids": [item[0] for item in member_matches],
                "matches": [item[1] for item in member_matches],
            }
            edges[(case_id, tracklet_id)] = edge
            candidate_edges.append(
                {"case_id": case_id, **{k: v for k, v in edge.items() if k != "matches"}}
            )
        tracklet_truth_alternatives[tracklet_id] = candidate_edges
    assignments = _assign_tracklets(truth_ids, edges)
    qualified_by_truth: dict[str, list[str]] = {truth_id: [] for truth_id in truth_ids}
    qualified_by_tracklet: dict[str, list[str]] = {
        tracklet_id: [] for tracklet_id in tracklets_by_id
    }
    for (truth_id, tracklet_id), edge in edges.items():
        if (
            edge["matched_members"] >= 4
            and edge["purity"] >= 0.8
            and edge["matched_span_minutes"] >= 20.0
        ):
            qualified_by_truth[truth_id].append(tracklet_id)
            qualified_by_tracklet[tracklet_id].append(truth_id)

    case_tracklets = {truth_id: [] for truth_id in truth_ids}
    for tracklet_id, tracklet in sorted(tracklets_by_id.items()):
        assigned_truth = next(
            (truth_id for truth_id, assigned in assignments.items() if assigned == tracklet_id),
            None,
        )
        qualifying_truths = sorted(qualified_by_tracklet[tracklet_id])
        for truth_id in qualifying_truths:
            edge = edges[(truth_id, tracklet_id)]
            member_matches = edge["matches"]
            match_rows = [
                {
                    "truth": match["truth"],
                    "time_tai_mjd": member_times,
                    "detection_id": match["detection"]["detection_id"],
                }
                for member_id, match in zip(edge["member_ids"], member_matches, strict=True)
                for member_times in [
                    float(
                        tracklet["member_times_tai_mjd"][
                            list(tracklet["member_detection_ids"]).index(member_id)
                        ]
                    )
                ]
            ]
            fit = _weighted_truth_velocity(
                match_rows, tuple(float(x) for x in tracklet["plane_origin_icrs_deg"])
            )
            truth_velocity = fit.get("velocity_east_north_arcsec_min")
            fitted_velocity = tracklet.get("velocity_east_north_arcsec_min")
            velocity_residual = None
            if truth_velocity is not None and isinstance(fitted_velocity, list):
                velocity_residual = [
                    float(fitted_velocity[0] - truth_velocity[0]),
                    float(fitted_velocity[1] - truth_velocity[1]),
                ]
            fitted_speed = (
                float(np.linalg.norm(fitted_velocity))
                if isinstance(fitted_velocity, list)
                else None
            )
            truth_speed = (
                float(np.linalg.norm(truth_velocity)) if truth_velocity is not None else None
            )
            speed_error = (
                fitted_speed - truth_speed
                if fitted_speed is not None and truth_speed is not None
                else None
            )
            direction_error = None
            if (
                fitted_speed is not None
                and truth_speed is not None
                and fitted_speed > 0
                and truth_speed > 0
            ):
                cosine = float(
                    np.clip(
                        np.dot(fitted_velocity, truth_velocity) / (fitted_speed * truth_speed),
                        -1,
                        1,
                    )
                )
                direction_error = math.degrees(math.acos(cosine))
            case_tracklets[truth_id].append(
                {
                    "tracklet_id": tracklet_id,
                    "member_count": len(tracklet["member_detection_ids"]),
                    "matched_member_count": edge["matched_members"],
                    "purity": edge["purity"],
                    "matched_span_minutes": edge["matched_span_minutes"],
                    "residual_cost_arcsec2": edge["residual_cost_arcsec2"],
                    "assigned_truth": assigned_truth,
                    "ambiguous": len(qualifying_truths) > 1,
                    "qualifying_alternative_truth_ids": qualifying_truths,
                    "recovered": assigned_truth == truth_id and len(qualifying_truths) == 1,
                    "truth_velocity_fit": fit,
                    "velocity_residual_east_north_arcsec_min": velocity_residual,
                    "speed_error_arcsec_min": speed_error,
                    "direction_error_deg": direction_error,
                }
            )
    return {
        "assignments": assignments,
        "edges": edges,
        "tracklets": tracklets_by_id,
        "case_tracklets": case_tracklets,
        "qualified_by_truth": qualified_by_truth,
        "qualified_by_tracklet": qualified_by_tracklet,
        "alternatives": tracklet_truth_alternatives,
    }


def _velocity_residual_matrix(tracklets: list[dict]) -> np.ndarray:
    """Return finite east/north velocity residuals as an ``(N, 2)`` matrix."""
    vectors = []
    for tracklet in tracklets:
        value = tracklet["velocity_residual_east_north_arcsec_min"]
        if value is None:
            continue
        vector = np.asarray(value, dtype=float)
        if vector.shape != (2,) or not np.all(np.isfinite(vector)):
            raise ValueError("velocity residual must be a finite east/north vector of shape (2,)")
        vectors.append(vector)
    return np.stack(vectors, axis=0) if vectors else np.empty((0, 2), dtype=float)


def score_benchmark(
    workspace: Path,
    input_freeze: dict,
    output_freeze: dict,
    truth_root: Path,
    *,
    input_freeze_artifact: dict,
    output_freeze_artifact: dict,
    output_commitment_attestation: dict | None = None,
    output_commitment_attestation_artifact: dict | None = None,
) -> dict:
    if output_commitment_attestation is None or output_commitment_attestation_artifact is None:
        raise ValueError("scoring requires a coordinator-verified output commitment proof")
    if not isinstance(output_commitment_attestation, dict) or not isinstance(
        output_commitment_attestation_artifact, dict
    ):
        raise TypeError("output commitment proof and artifact must be objects")
    validate_record(input_freeze, "benchmark_freeze")
    validate_record(output_freeze, "candidate_output_freeze")
    if output_freeze["input_freeze_sha256"] != canonical_sha256(input_freeze):
        raise ValueError("output freeze does not match selected input freeze")
    expected_order = [item["case_id"] for item in input_freeze["cases"]]
    if (
        output_freeze["case_order"] != expected_order
        or output_freeze["code_head"] != input_freeze["code_head"]
    ):
        raise ValueError("output freeze order or code identity differs from the input freeze")
    input_freeze_path = verify_artifact(workspace, input_freeze_artifact)
    output_freeze_path = verify_artifact(workspace, output_freeze_artifact)
    if (
        input_freeze_artifact["kind"] != "benchmark_freeze"
        or output_freeze_artifact["kind"] != "candidate_output_freeze"
        or canonical_sha256(json.loads(input_freeze_path.read_text("utf-8")))
        != canonical_sha256(input_freeze)
        or canonical_sha256(json.loads(output_freeze_path.read_text("utf-8")))
        != canonical_sha256(output_freeze)
    ):
        raise ValueError("score parent freeze artifacts differ from supplied records")
    attestation_path = verify_artifact(workspace, output_commitment_attestation_artifact)
    attestation_from_disk = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "phase03_output_commitment_attestation"
    )
    if canonical_sha256(attestation_from_disk) != canonical_sha256(output_commitment_attestation):
        raise ValueError("output commitment attestation differs from its frozen artifact")
    output_bytes_digest = hashlib.sha256(output_freeze_path.read_bytes()).hexdigest()
    if (
        output_commitment_attestation["status"] != "coordinator_verified"
        or output_commitment_attestation["plan_id"] != input_freeze["plan_id"]
        or output_commitment_attestation["plan_sha256"] != input_freeze["plan_sha256"]
        or output_commitment_attestation["input_freeze_record_sha256"]
        != canonical_sha256(input_freeze)
        or output_commitment_attestation["output_freeze_record_sha256"]
        != canonical_sha256(output_freeze)
        or output_commitment_attestation["output_freeze_file_sha256"] != output_bytes_digest
        or output_commitment_attestation["planning_file_sha256"] != output_bytes_digest
        or output_commitment_attestation["code_head"] != output_freeze["code_head"]
        or output_commitment_attestation["case_order_sha256"]
        != canonical_sha256(output_freeze["case_order"])
        or output_commitment_attestation["planning_ref"] != "refs/heads/main"
    ):
        raise ValueError("output commitment proof does not attest this frozen campaign")
    for artifact in output_freeze["outputs"]:
        verify_artifact(workspace, artifact)
    output_cases = {item["case_id"]: item for item in output_freeze["cases"]}
    case_results = {}
    truth_cases = []
    failures = []
    for frozen_case in input_freeze["cases"]:
        truth_path = (truth_root / frozen_case["truth"]["path"]).resolve()
        truth_path.relative_to(truth_root.resolve())
        if hashlib.sha256(truth_path.read_bytes()).hexdigest() != frozen_case["truth"]["sha256"]:
            raise ValueError("truth artifact hash mismatch")
        truth_record = validate_record(json.loads(truth_path.read_text("utf-8")), "benchmark_truth")
        verify_i41_truth_provenance(workspace, truth_record)
        case = {
            **frozen_case,
            "truth_record": truth_record,
            "truth_rows": _truth_appearances(truth_record),
            "execution": "failed",
        }
        truth_cases.append(case)
        result_record = output_cases.get(frozen_case["case_id"])
        if result_record is None or result_record["status"] != "success":
            case["failure"] = (
                result_record["failure_code"] if result_record else "case_not_in_output_freeze"
            )
            failures.append({"case_id": case["case_id"], "reason": case["failure"]})
            continue
        if result_record["bundle"] != frozen_case["bundle"]:
            raise ValueError("case output bundle does not match the frozen input bundle")
        result_path = verify_artifact(workspace, result_record["result"])
        result = validate_record(json.loads(result_path.read_text("utf-8")), "blind_case_result")
        if result["status"] != "success" or result["case_id"] != frozen_case["case_id"]:
            raise ValueError("output freeze and case result status/identity mismatch")
        paths = {x["kind"]: x for x in result["scientific_outputs"]}
        if not {"candidates", "tracklets"}.issubset(paths):
            raise ValueError("successful blind result lacks candidate/tracklet tables")
        loaded = {}
        for kind in ("candidates", "tracklets"):
            item = paths[kind]
            artifact = {
                "path": item["path"],
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
                "kind": item["kind"],
                "media_type": item["media_type"],
            }
            path = verify_artifact(workspace, artifact)
            loaded[kind] = json.loads(path.read_text("utf-8"))
        case["execution"] = "success"
        case["result"] = result
        case_results[case["case_id"]] = {
            "window_id": case["window_id"],
            "candidate_table": loaded["candidates"],
            "tracklet_table": loaded["tracklets"],
        }

    candidate_tables = []
    seen_window_table_pairs = set()
    for case_id, item in sorted(case_results.items()):
        key = (item["window_id"], item["candidate_table"].get("record_id"))
        if key not in seen_window_table_pairs:
            seen_window_table_pairs.add(key)
            candidate_tables.append(item)
    match_maps = _detection_match_maps(truth_cases, candidate_tables)

    scores = []
    window_links = {}
    for window_id in sorted({case["window_id"] for case in truth_cases}):
        cases = [case for case in truth_cases if case["window_id"] == window_id]
        tables = [item for item in candidate_tables if item["window_id"] == window_id]
        window_links[window_id] = _tracklet_edges_for_window(cases, tables, match_maps)
    for case in truth_cases:
        truth_record = case["truth_record"]
        link_info = window_links[case["window_id"]]
        appearances = case["truth_rows"]
        exposure_ids = [row["exposure_id"] for row in appearances]
        eligibility = truth_record.get("eligibility", {})
        usable_vector = eligibility.get("geometrically_usable")
        if isinstance(usable_vector, list) and len(usable_vector) == len(appearances):
            usable_exposures = {
                exposure
                for exposure, usable in zip(exposure_ids, usable_vector, strict=True)
                if usable
            }
        else:
            usable_exposures = set(exposure_ids)
        raw_matches = [
            value
            for value in match_maps["raw"].values()
            if value["case_id"] == case["case_id"] and value["exposure_id"] in usable_exposures
        ]
        eligible_matches = [
            value
            for value in match_maps["eligible"].values()
            if value["case_id"] == case["case_id"] and value["exposure_id"] in usable_exposures
        ]
        astrometric_matches = [
            value
            for value in match_maps["eligible"].values()
            if value["case_id"] == case["case_id"] and value["exposure_id"] in usable_exposures
        ]
        astrometric = [
            _offset_east_north_arcsec(value["truth"], value["detection"])
            for value in astrometric_matches
        ]
        normalized_residuals = []
        normalized_unavailable = 0
        for value, residual in zip(astrometric_matches, astrometric, strict=True):
            truth_cov = _truth_position_covariance(value["truth"])
            if truth_cov is None:
                normalized_unavailable += 1
                continue
            det_cov = np.asarray(value["detection"]["covariance_east_north_arcsec2"], dtype=float)
            try:
                total_cov = det_cov + truth_cov
                normalized = float(residual @ np.linalg.solve(total_cov, residual))
            except np.linalg.LinAlgError:
                normalized_unavailable += 1
                continue
            if not math.isfinite(normalized) or np.linalg.eigvalsh(total_cov).min() <= 0:
                normalized_unavailable += 1
                continue
            normalized_residuals.append(normalized)
        link_rows = link_info["case_tracklets"].get(case["case_id"], [])
        strict_rows = [row for row in link_rows if row["recovered"]]
        possible_rows = [
            row for row in link_rows if case["case_id"] in row["qualifying_alternative_truth_ids"]
        ]
        assigned_truth_tracklet = link_info["assignments"].get(case["case_id"])
        recovered = any(row["recovered"] for row in strict_rows)
        recorded_span = eligibility.get("usable_span_minutes")
        if isinstance(recorded_span, (int, float)) and math.isfinite(float(recorded_span)):
            usable_span = float(recorded_span)
        else:
            usable_times = [
                datetime.fromisoformat(item["midpoint_utc"])
                for item in truth_record["exposures"]
                if item["exposure_id"] in usable_exposures and item.get("midpoint_utc")
            ]
            usable_span = (
                (max(usable_times) - min(usable_times)).total_seconds() / 60.0
                if len(usable_times) >= 2
                else 0.0
            )
        unmatched_tracklets = (
            sum(
                1
                for tracklet_id, alternatives in link_info["alternatives"].items()
                if not any(edge["matched_members"] > 0 for edge in alternatives)
            )
            if cases and case is cases[0]
            else 0
        )
        score = {
            "case_id": case["case_id"],
            "window_id": case["window_id"],
            "object_number": case.get("object_number"),
            "strata": case.get("strata", []),
            "engine_status": case["execution"],
            "engine_failure_code": case.get("failure"),
            "truth_appearances": len(appearances),
            "geometrically_usable_appearances": len(usable_exposures),
            "raw_detected_appearances": len(raw_matches),
            "eligible_post_stationarity_detected_appearances": len(eligible_matches),
            "usable_truth_span_minutes": usable_span,
            "matched_detection_alternatives": match_maps["alternatives"],
            "astrometric_residuals_east_north_arcsec": [x.tolist() for x in astrometric],
            "normalized_squared_astrometric_residuals": normalized_residuals,
            "normalized_residuals_unavailable": normalized_unavailable,
            "tracklet_assigned_by_global_window_matching": assigned_truth_tracklet,
            "qualified_tracklet_edges": possible_rows,
            "recovered": recovered,
            "recovered_upper_bound_ambiguous_included": bool(possible_rows),
            "duplicate_recoveries": max(
                0, len(link_info["qualified_by_truth"].get(case["case_id"], [])) - int(recovered)
            ),
            "unmatched_tracklets": unmatched_tracklets,
            "ambiguous_tracklets": sum(row["ambiguous"] for row in link_rows),
            "tracklets": link_rows,
            "failure": case.get("failure"),
        }
        scores.append(score)
    total = len(scores)
    conditional = [
        score
        for score in scores
        if score["geometrically_usable_appearances"] >= 4
        and score.get("usable_truth_span_minutes", 0) >= 20
    ]
    recovered = sum(bool(score["recovered"]) for score in scores)
    conditional_recovered = sum(bool(score["recovered"]) for score in conditional)
    raw_num = sum(score["raw_detected_appearances"] for score in scores)
    eligible_num = sum(score["eligible_post_stationarity_detected_appearances"] for score in scores)
    raw_den = sum(score["geometrically_usable_appearances"] for score in scores)
    total_truth = sum(score["truth_appearances"] for score in scores)
    arrays = [
        np.asarray(score["astrometric_residuals_east_north_arcsec"], dtype=float)
        for score in scores
        if score["astrometric_residuals_east_north_arcsec"]
    ]
    residuals = np.concatenate(arrays, axis=0) if arrays else np.empty((0, 2))
    velocity_residuals = _velocity_residual_matrix(
        [tracklet for score in scores for tracklet in score["tracklets"]]
    )
    normalized_values = [
        value for score in scores for value in score["normalized_squared_astrometric_residuals"]
    ]
    speed_errors = [
        tracklet["speed_error_arcsec_min"]
        for score in scores
        for tracklet in score["tracklets"]
        if tracklet["speed_error_arcsec_min"] is not None
    ]
    direction_errors = [
        tracklet["direction_error_deg"]
        for score in scores
        for tracklet in score["tracklets"]
        if tracklet["direction_error_deg"] is not None
    ]

    def summarize(subset: list[dict]) -> dict:
        subset_residuals = [
            np.asarray(row["astrometric_residuals_east_north_arcsec"], dtype=float)
            for row in subset
            if row["astrometric_residuals_east_north_arcsec"]
        ]
        joined = np.concatenate(subset_residuals, axis=0) if subset_residuals else np.empty((0, 2))
        truth_count = sum(row["truth_appearances"] for row in subset)
        usable_count = sum(row["geometrically_usable_appearances"] for row in subset)
        raw_count = sum(row["raw_detected_appearances"] for row in subset)
        eligible_count = sum(
            row["eligible_post_stationarity_detected_appearances"] for row in subset
        )
        recovered_count = sum(bool(row["recovered"]) for row in subset)
        return {
            "object_windows": len(subset),
            "recovered_object_windows": recovered_count,
            "unconditional_recovery": recovered_count / len(subset) if subset else None,
            "truth_appearances": truth_count,
            "geometrically_usable_appearances": usable_count,
            "raw_detected_appearances": raw_count,
            "post_stationarity_detected_appearances": eligible_count,
            "raw_detection_completeness": raw_count / usable_count if usable_count else None,
            "post_stationarity_detection_completeness": eligible_count / usable_count
            if usable_count
            else None,
            "astrometric_residual_median_arcsec": float(np.median(np.linalg.norm(joined, axis=1)))
            if len(joined)
            else None,
        }

    strata_keys = sorted({tag for score in scores for tag in score["strata"]})
    metrics_by_stratum = {
        tag: summarize([score for score in scores if tag in score["strata"]]) for tag in strata_keys
    }
    object_keys = sorted({str(score["object_number"]) for score in scores})
    metrics_by_object = {
        key: summarize([score for score in scores if str(score["object_number"]) == key])
        for key in object_keys
    }
    metrics = {
        "unconditional_object_window_recovery": recovered / total if total else None,
        "conditional_object_window_recovery": conditional_recovered / len(conditional)
        if conditional
        else None,
        "raw_usable_appearance_detection_completeness": raw_num / raw_den if raw_den else None,
        "eligible_post_stationarity_appearance_completeness": eligible_num / raw_den
        if raw_den
        else None,
        "astrometric_residual_median_arcsec": float(np.median(np.linalg.norm(residuals, axis=1)))
        if len(residuals)
        else None,
        "astrometric_residual_rms_arcsec": float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
        if len(residuals)
        else None,
        "astrometric_residual_p95_arcsec": float(
            np.quantile(np.linalg.norm(residuals, axis=1), 0.95)
        )
        if len(residuals)
        else None,
        "velocity_residual_rms_arcsec_min": float(
            np.sqrt(np.mean(np.sum(velocity_residuals**2, axis=1)))
        )
        if len(velocity_residuals)
        else None,
        "velocity_speed_error_median_arcsec_min": float(np.median(speed_errors))
        if speed_errors
        else None,
        "velocity_direction_error_median_deg": float(np.median(direction_errors))
        if direction_errors
        else None,
        "normalized_squared_astrometric_residual_median": float(np.median(normalized_values))
        if normalized_values
        else None,
        "normalized_squared_astrometric_residual_p95": float(np.quantile(normalized_values, 0.95))
        if normalized_values
        else None,
        "duplicate_recoveries": sum(score["duplicate_recoveries"] for score in scores),
        "unmatched_tracklets_by_window": sum(score["unmatched_tracklets"] for score in scores),
        "ambiguous_tracklet_associations": sum(score["ambiguous_tracklets"] for score in scores),
    }
    denoms = {
        "frozen_cases": total,
        "executed_cases": sum(score["engine_status"] == "success" for score in scores),
        "truth_appearances": total_truth,
        "geometrically_usable_appearances": raw_den,
        "raw_detected_appearances": raw_num,
        "eligible_post_stationarity_detected_appearances": eligible_num,
        "conditionally_eligible_cases": len(conditional),
        "recovered_object_windows": recovered,
        "matched_astrometric_residuals": len(residuals),
        "weighted_truth_velocity_residuals": len(velocity_residuals),
    }
    return seal_record(
        {
            "schema_name": "benchmark_scores",
            "schema_version": 1,
            "status": "success"
            if all(score["engine_status"] in {"success", "failed"} for score in scores)
            else "incomplete",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "input_freeze_artifact": input_freeze_artifact,
            "output_freeze_artifact": output_freeze_artifact,
            "output_commitment_attestation_artifact": output_commitment_attestation_artifact,
            "input_freeze_sha256": canonical_sha256(input_freeze),
            "output_freeze_sha256": canonical_sha256(output_freeze),
            "denominators": denoms,
            "metrics": metrics,
            "metrics_by_stratum": metrics_by_stratum,
            "metrics_by_object": metrics_by_object,
            "failures": failures,
            "case_scores": scores,
            "limitations": [
                "Unmatched tracklets are unresolved against a non-exhaustive truth list and are not labeled false or unknown discoveries.",
                "Predicted visual magnitude is not a calibrated ZTF flux or SNR.",
                "Truth-velocity residuals use formal Horizons covariance when available; missing formal covariance is reported as unavailable.",
            ],
        }
    )
