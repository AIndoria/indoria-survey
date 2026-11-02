"""Post-output injection matching and denominator-preserving metrics."""

from __future__ import annotations

from math import sqrt

import numpy as np
from astropy.coordinates import SkyCoord
from scipy.optimize import linear_sum_assignment


def match_detections(
    truth: list[dict], detections: list, *, numerical_sigma_arcsec: float = 0.05
) -> dict:
    """One-to-one sky match; this evaluator must run after candidate files close."""
    visible = [r for r in truth if not r.get("dropped", False) and "ra_deg" in r]
    if not visible or not detections:
        return {
            "matches": [],
            "unmatched_truth": [r.get("exposure_index") for r in visible],
            "unmatched_detections": [d.detection_id for d in detections],
            "ambiguous": [],
        }
    truth_coord = SkyCoord(
        [x["ra_deg"] for x in visible], [x["dec_deg"] for x in visible], unit="deg"
    )
    det_coord = SkyCoord(
        [x.ra_deg for x in detections], [x.dec_deg for x in detections], unit="deg"
    )
    distance = truth_coord[:, None].separation(det_coord[None, :]).arcsec
    cost = np.where(distance <= 2.0, distance, 1e9)
    rows, cols = linear_sum_assignment(cost)
    matches = []
    ambiguous = []
    used_truth, used_det = set(), set()
    for i, j in zip(rows, cols, strict=True):
        if cost[i, j] >= 1e9:
            continue
        sigma = sqrt(max(float(np.trace(np.asarray(detections[j].covariance_arcsec2))) / 2, 0))
        radius = min(2.0, max(1.0, 3 * sqrt(sigma**2 + numerical_sigma_arcsec**2)))
        if distance[i, j] > radius:
            continue
        matches.append(
            {
                "exposure_index": visible[i]["exposure_index"],
                "detection_id": detections[j].detection_id,
                "separation_arcsec": float(distance[i, j]),
            }
        )
        used_truth.add(i)
        used_det.add(j)
        alternatives = [int(k) for k in np.flatnonzero(distance[i] <= 2.0) if k != j]
        if alternatives:
            ambiguous.append(
                {
                    "exposure_index": visible[i]["exposure_index"],
                    "detection_ids": [
                        detections[j].detection_id,
                        *[detections[k].detection_id for k in alternatives],
                    ],
                }
            )
    return {
        "matches": matches,
        "unmatched_truth": [
            visible[i]["exposure_index"] for i in range(len(visible)) if i not in used_truth
        ],
        "unmatched_detections": [
            detections[j].detection_id for j in range(len(detections)) if j not in used_det
        ],
        "ambiguous": ambiguous,
    }


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float | None, float | None]:
    if type(successes) is not int or type(total) is not int or not 0 <= successes <= total:
        raise ValueError("invalid binomial counts")
    if total == 0:
        return None, None
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize_recovery(
    *,
    rendered: int,
    eligible_appearances: int,
    matched_appearances: int,
    recoverable: int,
    recovered: int,
    pure_tracklets: int,
    all_tracklets: int,
    false_tracklets: int,
    analyzed_exposures: int,
) -> dict:
    if any(
        type(x) is not int or x < 0
        for x in (
            rendered,
            eligible_appearances,
            matched_appearances,
            recoverable,
            recovered,
            pure_tracklets,
            all_tracklets,
            false_tracklets,
            analyzed_exposures,
        )
    ):
        raise ValueError("invalid metric counts")
    interval_det = wilson_interval(matched_appearances, eligible_appearances)
    interval_track = wilson_interval(recovered, recoverable)
    return {
        "injected_objects": rendered,
        "eligible_appearances": eligible_appearances,
        "matched_appearances": matched_appearances,
        "detection_completeness": matched_appearances / eligible_appearances
        if eligible_appearances
        else None,
        "detection_completeness_wilson95": interval_det,
        "recoverable_objects": recoverable,
        "recovered_tracklets": recovered,
        "tracklet_recovery_rate": recovered / recoverable if recoverable else None,
        "tracklet_recovery_wilson95": interval_track,
        "tracklet_purity": pure_tracklets / all_tracklets if all_tracklets else None,
        "pure_tracklets": pure_tracklets,
        "all_tracklets": all_tracklets,
        "false_tracklets_per_exposure": false_tracklets / analyzed_exposures
        if analyzed_exposures
        else None,
        "false_tracklets_per_field_sequence": false_tracklets,
    }
