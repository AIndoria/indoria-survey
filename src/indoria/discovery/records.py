"""Canonical serialisation of sealed discovery output (no truth fields exist in these records)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from indoria.motion.extract import Detection


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def detection_row(d: Detection) -> dict:
    return {
        "detection_id": d.detection_id, "exposure_id": d.exposure_id, "time_tai_mjd": d.time_tai_mjd,
        "ra_deg": round(d.ra_deg, 9), "dec_deg": round(d.dec_deg, 9), "x": round(d.x, 4), "y": round(d.y, 4),
        "snr": round(d.snr, 4), "flux": round(d.flux, 4), "fwhm_px": round(d.fwhm, 4),
        "axis_ratio": round(d.axis_ratio, 4), "sep_flags": d.flags, "eligible": d.eligible,
        "quality_reasons": list(d.quality_reasons),
        "covariance_east_north_arcsec2": [[round(v, 8) for v in row] for row in d.covariance_arcsec2],
    }


def candidate_id(member_ids) -> str:
    return sha256_text("|".join(sorted(member_ids)))[:24]


def candidate_row(track, lookup: dict[str, Detection]) -> dict:
    return {
        "candidate_id": candidate_id(track.member_ids), "member_detection_ids": list(track.member_ids),
        "member_times_tai_mjd": list(track.member_times_tai_mjd),
        "member_sky_icrs_deg": [[round(a, 9), round(b, 9)] for a, b in track.member_sky_coordinates_deg],
        "member_pixel_xy": [[round(lookup[m].x, 4), round(lookup[m].y, 4)] for m in track.member_ids],
        "member_exposure_ids": [lookup[m].exposure_id for m in track.member_ids],
        "member_snr": [round(lookup[m].snr, 3) for m in track.member_ids],
        "velocity_east_north_arcsec_min": [round(v, 6) for v in track.velocity_arcsec_min],
        "speed_arcsec_min": round(track.speed_arcsec_min, 6), "reduced_chi2": round(track.reduced_chi2, 6),
        "chi2": round(track.chi2, 6), "dof": track.dof, "speed_snr": round(track.speed_snr, 3),
        "residual_magnitude_arcsec": [round(float(x[0] ** 2 + x[1] ** 2) ** 0.5, 4) for x in track.residuals_arcsec],
        "flags": list(track.flags), "conflict_group": track.conflict_group, "rank": track.rank,
        "plane_origin_icrs_deg": [track.origin_ra_deg, track.origin_dec_deg],
    }


def build_arm_payload(arm: str, window_id: str, result, *, include_detection_rows: bool = True) -> dict:
    lookup = {d.detection_id: d for d in result.detections}
    link = result.link
    return {
        "arm": arm, "window_id": window_id, "config_sha256": result.config_sha256,
        "status": "EXECUTED", "exposures": result.exposures, "usable_exposure_ids": list(result.exposures),
        "detections": [detection_row(d) for d in result.detections] if include_detection_rows else [],
        "detection_count": len(result.detections),
        "stationary_flagged": len(result.stationary_ids),
        "linker_input_count": sum(d.eligible for d in result.link_input),
        "candidates": [candidate_row(t, lookup) for t in link.tracklets] if link else [],
        "link_counts": {
            "raw_candidate_pairs": link.raw_candidate_pairs, "exact_admissible_seed_pairs": link.exact_admissible_seed_pairs,
            "root_viable_seeds": link.root_viable_seeds, "visited_hypothesis_nodes": link.visited_hypothesis_nodes,
            "final_hypotheses": link.final_hypotheses, "conflict_groups": link.conflict_groups,
        } if link else {},
        "coverage": result.coverage, "accounting": result.accounting,
        "resources": {"timings_seconds": {k: round(v, 3) for k, v in result.timings.items()},
                      "peak_rss_bytes": result.peak_rss_bytes},
    }


def write_json(path: Path, payload) -> str:
    text = canonical(payload)
    path.write_text(text)
    return sha256_text(text)
