"""Deterministic native Phase 04 sample selection and input preparation.

This module consumes only already frozen candidate tables and post-freeze
truth. It never chooses windows, requests remote data, or changes classical
candidate identities.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from indoria.benchmark.score import match_detections


class NativeSamplesError(ValueError):
    """The frozen native sample frame or normalized input is invalid."""


def _rank(seed: str, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}|{sample_id}".encode()).hexdigest()


def inference_population(candidate_tables: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the fixed Phase 02 post-stationarity eligible input population."""
    result: dict[str, dict[str, Any]] = {}
    for table in candidate_tables:
        detections = table.get("detections")
        if not isinstance(detections, list):
            raise NativeSamplesError("candidate_table_detections_invalid")
        stationary = table.get("stationary_detection_ids", [])
        if not isinstance(stationary, list) or not all(isinstance(x, str) for x in stationary):
            raise NativeSamplesError("candidate_table_stationary_ids_invalid")
        stationary_ids = set(stationary)
        for detection in detections:
            if not isinstance(detection, dict):
                raise NativeSamplesError("candidate_detection_invalid")
            detection_id = detection.get("detection_id")
            if not isinstance(detection_id, str) or not detection_id:
                raise NativeSamplesError("candidate_detection_id_invalid")
            if (
                detection.get("eligible") is not True
                or detection.get("stationary_group_id") is not None
                or detection_id in stationary_ids
            ):
                continue
            if detection_id in result and result[detection_id] != detection:
                raise NativeSamplesError("candidate_detection_identity_conflict")
            result[detection_id] = dict(detection)
    return [result[key] for key in sorted(result)]


def attach_local_crowding(
    candidates: Iterable[Mapping[str, Any]], *, radius_px: float = 15.5
) -> list[dict[str, Any]]:
    """Add a deterministic same-exposure neighbor count for sampling only."""
    if not math.isfinite(radius_px) or radius_px <= 0:
        raise NativeSamplesError("crowding_radius_invalid")
    rows = [dict(row) for row in candidates]
    by_exposure: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        exposure_id = row.get("exposure_id")
        xy = row.get("pixel_xy_zero_based")
        if not isinstance(exposure_id, str) or not isinstance(xy, list) or len(xy) != 2:
            raise NativeSamplesError("candidate_sampling_position_invalid")
        try:
            x, y = float(xy[0]), float(xy[1])
        except (TypeError, ValueError) as error:
            raise NativeSamplesError("candidate_sampling_position_invalid") from error
        if not math.isfinite(x) or not math.isfinite(y):
            raise NativeSamplesError("candidate_sampling_position_nonfinite")
        by_exposure[exposure_id].append(index)
    neighbor_counts = [0] * len(rows)
    for indexes in by_exposure.values():
        if len(indexes) < 2:
            continue
        points = np.asarray([rows[i]["pixel_xy_zero_based"] for i in indexes], dtype=np.float64)
        tree = cKDTree(points)
        counts = tree.query_ball_point(points, radius_px, return_length=True) - 1
        for index, count in zip(indexes, counts, strict=True):
            neighbor_counts[index] = int(count)
    for row, count in zip(rows, neighbor_counts, strict=True):
        row["phase04_local_neighbor_count_31px"] = count
    return rows


def deterministic_sample_frame(
    candidates: Iterable[Mapping[str, Any]],
    mover_sample_ids: Iterable[str],
    *,
    uniform_cap: int = 512,
    per_quality_crowding_cell_cap: int = 128,
    total_cap: int = 12_000,
) -> dict[str, Any]:
    """Select a bounded uniform, quality/crowding, and truth-enriched frame.

    A truth-enriched positive is retained with certainty when it falls within
    the cap. Unmatched detections are not assigned a negative label here.
    """
    rows = [dict(row) for row in candidates]
    if any(type(cap) is not int or cap < 0 for cap in (uniform_cap, per_quality_crowding_cell_cap)):
        raise NativeSamplesError("sample_cap_invalid")
    if type(total_cap) is not int or total_cap < 1 or total_cap > 12_000:
        raise NativeSamplesError("native_sample_total_cap_invalid")
    ids = [row.get("detection_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise NativeSamplesError("sample_frame_detection_ids_invalid")
    for row in rows:
        snr = row.get("snr")
        crowd = row.get("phase04_local_neighbor_count_31px")
        if type(snr) not in {int, float} or not math.isfinite(float(snr)):
            raise NativeSamplesError("sample_frame_snr_invalid")
        if type(crowd) is not int or crowd < 0:
            raise NativeSamplesError("sample_frame_crowding_invalid")
    if not rows:
        return {
            "selection_rule": "phase04-native-samples-v1",
            "frame_count": 0,
            "selected_count": 0,
            "selected": [],
            "strata": {},
            "mover_enrichment_count": 0,
            "uniform_inclusion_probability": 0.0,
        }
    snr_median = float(np.median(np.asarray([float(row["snr"]) for row in rows])))
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        quality = "lower_snr" if float(row["snr"]) <= snr_median else "higher_snr"
        crowding = "local_neighbor" if row["phase04_local_neighbor_count_31px"] > 0 else "isolated"
        row["phase04_sampling_quality"] = quality
        row["phase04_sampling_crowding"] = crowding
        strata[(quality, crowding)].append(row)

    selected_ids: set[str] = set()
    inclusion_routes: dict[str, set[str]] = defaultdict(set)
    uniform_rows = sorted(
        rows,
        key=lambda row: (
            _rank("phase04-native-uniform-v1", row["detection_id"]),
            row["detection_id"],
        ),
    )[:uniform_cap]
    for row in uniform_rows:
        selected_ids.add(row["detection_id"])
        inclusion_routes[row["detection_id"]].add("uniform")
    stratum_counts = {}
    for (quality, crowding), members in sorted(strata.items()):
        ordered = sorted(
            members,
            key=lambda row: (
                _rank("phase04-native-strata-v1", row["detection_id"]),
                row["detection_id"],
            ),
        )
        chosen = ordered[:per_quality_crowding_cell_cap]
        stratum_counts[f"{quality}/{crowding}"] = {
            "frame_count": len(members),
            "selected_count": len(chosen),
            "design_inclusion_probability": min(1.0, len(chosen) / len(members)),
        }
        for row in chosen:
            selected_ids.add(row["detection_id"])
            inclusion_routes[row["detection_id"]].add("quality_crowding")

    known = set(mover_sample_ids)
    unknown_ids = known - set(ids)
    if unknown_ids:
        raise NativeSamplesError("mover_enrichment_references_unknown_candidate")
    for sample_id in sorted(known):
        inclusion_routes[sample_id].add("known_mover_enrichment")
        selected_ids.add(sample_id)
    if len(selected_ids) > total_cap:
        mover_ids = [
            sample_id
            for sample_id in selected_ids
            if "known_mover_enrichment" in inclusion_routes[sample_id]
        ]
        if len(mover_ids) > total_cap:
            mover_ids = sorted(
                mover_ids, key=lambda value: (_rank("phase04-native-mover-v1", value), value)
            )[:total_cap]
        rest = sorted(
            selected_ids - set(mover_ids),
            key=lambda value: (_rank("phase04-native-final-cap-v1", value), value),
        )[: max(0, total_cap - len(mover_ids))]
        selected_ids = set(mover_ids) | set(rest)
    row_by_id = {row["detection_id"]: row for row in rows}
    p_uniform = min(1.0, uniform_cap / len(rows))
    selected = []
    for sample_id in sorted(selected_ids):
        row = row_by_id[sample_id]
        route = inclusion_routes[sample_id]
        quality_cell = f"{row['phase04_sampling_quality']}/{row['phase04_sampling_crowding']}"
        p_stratum = stratum_counts[quality_cell]["design_inclusion_probability"]
        probability = (
            1.0
            if "known_mover_enrichment" in route
            else 1.0 - (1.0 - p_uniform) * (1.0 - p_stratum)
        )
        selected.append(
            {
                "detection": row,
                "sampling_routes": sorted(route),
                "quality_crowding_cell": quality_cell,
                "inclusion_probability": probability,
            }
        )
    return {
        "selection_rule": "phase04-native-samples-v1",
        "hash_seeds": {
            "uniform": "phase04-native-uniform-v1",
            "quality_crowding": "phase04-native-strata-v1",
            "mover_enrichment": "phase04-native-mover-v1",
            "final_cap": "phase04-native-final-cap-v1",
        },
        "frame_count": len(rows),
        "selected_count": len(selected),
        "selected": selected,
        "quality_snr_median": snr_median,
        "strata": stratum_counts,
        "mover_enrichment_count": len(known),
        "uniform_cap": uniform_cap,
        "per_quality_crowding_cell_cap": per_quality_crowding_cell_cap,
        "total_cap": total_cap,
        "uniform_inclusion_probability": p_uniform,
    }


def high_confidence_truth_matches(
    truths_by_window_exposure: Mapping[tuple[str, str], list[Mapping[str, Any]]],
    candidates_by_window_exposure: Mapping[tuple[str, str], list[Mapping[str, Any]]],
    *,
    radius_arcsec: float = 2.0,
) -> dict[str, dict[str, Any]]:
    """Associate candidate IDs to exact truth with global one-to-one matching."""
    if not math.isfinite(radius_arcsec) or radius_arcsec != 2.0:
        raise NativeSamplesError("phase04_truth_association_radius_must_remain_2_arcsec")
    output: dict[str, dict[str, Any]] = {}
    keys = sorted(set(truths_by_window_exposure) | set(candidates_by_window_exposure))
    for key in keys:
        truths = [dict(row) for row in truths_by_window_exposure.get(key, [])]
        candidates = [dict(row) for row in candidates_by_window_exposure.get(key, [])]
        result = match_detections(truths, candidates, radius_arcsec=radius_arcsec)
        for match in result["matches"]:
            truth = truths[match["truth_index"]]
            candidate = candidates[match["candidate_index"]]
            detection_id = candidate.get("detection_id")
            object_number = truth.get("object_number")
            if not isinstance(detection_id, str) or type(object_number) is not int:
                raise NativeSamplesError("truth_match_identity_invalid")
            evidence = {
                "window_id": key[0],
                "exposure_id": key[1],
                "object_number": object_number,
                "separation_arcsec": match["separation_arcsec"],
                "truth_response_sha256": truth.get("truth_response_sha256"),
                "truth_position_icrs_deg": [truth["ra_deg"], truth["dec_deg"]],
            }
            if detection_id in output:
                raise NativeSamplesError("candidate_assigned_to_multiple_truth_rows")
            output[detection_id] = evidence
    return output


def normalize_native_cutout(
    science: np.ndarray,
    bad_mask: np.ndarray,
    background: np.ndarray,
    rms: np.ndarray,
    x: float,
    y: float,
    *,
    side: int = 31,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build the frozen science+bad/padded-mask tensor around a measured pixel."""
    if type(side) is not int or side != 31:
        raise NativeSamplesError("native_cutout_side_must_be_31")
    image = np.asarray(science)
    bad = np.asarray(bad_mask, dtype=bool)
    bkg = np.asarray(background)
    sigma = np.asarray(rms)
    if image.ndim != 2 or any(array.shape != image.shape for array in (bad, bkg, sigma)):
        raise NativeSamplesError("native_cutout_array_shape_mismatch")
    if not math.isfinite(float(x)) or not math.isfinite(float(y)):
        return None, {"status": "abstain", "reason": "invalid_measured_center"}
    cx, cy = math.floor(float(x) + 0.5), math.floor(float(y) + 0.5)
    radius = side // 2
    x0, y0, x1, y1 = cx - radius, cy - radius, cx + radius + 1, cy + radius + 1
    result = np.zeros((side, side, 2), dtype=np.float32)
    result[:, :, 1] = 1.0
    src_x0, src_y0 = max(0, x0), max(0, y0)
    src_x1, src_y1 = min(image.shape[1], x1), min(image.shape[0], y1)
    if src_x0 >= src_x1 or src_y0 >= src_y1:
        return None, {
            "status": "abstain",
            "reason": "cutout_outside_frame",
            "center_xy_rounded": [cx, cy],
        }
    dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
    dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)
    image_view = np.asarray(image[src_y0:src_y1, src_x0:src_x1], dtype=np.float64)
    bkg_view = np.asarray(bkg[src_y0:src_y1, src_x0:src_x1], dtype=np.float64)
    rms_view = np.asarray(sigma[src_y0:src_y1, src_x0:src_x1], dtype=np.float64)
    invalid = (
        bad[src_y0:src_y1, src_x0:src_x1]
        | ~np.isfinite(image_view)
        | ~np.isfinite(bkg_view)
        | ~np.isfinite(rms_view)
        | (rms_view <= 0)
    )
    normalized = np.zeros_like(image_view, dtype=np.float64)
    valid = ~invalid
    normalized[valid] = (
        np.clip((image_view[valid] - bkg_view[valid]) / rms_view[valid], -8.0, 8.0) / 8.0
    )
    result[dst_y0:dst_y1, dst_x0:dst_x1, 0] = normalized.astype(np.float32)
    result[dst_y0:dst_y1, dst_x0:dst_x1, 1] = invalid.astype(np.float32)
    invalid_fraction = float(result[:, :, 1].mean())
    metadata = {
        "status": "ready" if invalid_fraction <= 0.25 else "abstain",
        "reason": None if invalid_fraction <= 0.25 else "more_than_25_percent_invalid_or_padded",
        "center_xy_rounded": [cx, cy],
        "coordinate_rounding": "floor(value+0.5)",
        "invalid_fraction": invalid_fraction,
        "channel_order": ["normalized_science", "bad_or_padded_mask"],
        "normalization": "clip((science-background)/positive_rms,-8,8)/8; invalid science=0",
    }
    return (result if metadata["status"] == "ready" else None), metadata
