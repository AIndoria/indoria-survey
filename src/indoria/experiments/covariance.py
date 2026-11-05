"""Pre-freeze Monte Carlo validation for fixed-window centroid covariance."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS

from indoria.motion.extract import extract_candidates

A = 1.0 + 8.0 / (1.5 * 2.354820045) ** 2
CHI2_2_68 = 2.278868566
CHI2_2_95 = 5.991464547


def validate_centroid_covariance(
    *,
    seed: int = 20261103,
    repetitions: int = 20,
    size: int = 128,
    covariance_scale: float = 1.0,
    low_snr_inflation: bool = False,
) -> dict:
    if repetitions < 1 or size < 96:
        raise ValueError("invalid Monte Carlo bounds")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size]
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [(size + 1) / 2, (size + 1) / 2]
    wcs.wcs.crval = [177.0, 43.0]
    wcs.wcs.cd = np.array([[-1 / 3600, 0], [0, 1 / 3600]])
    groups: dict[str, list] = {}
    observations = []
    losses = []
    combinations = [
        (snr, phase, seeing, crowded)
        for snr in (5.0, 10.0, 20.0)
        for phase in ((0.15, 0.35), (0.65, 0.85))
        for seeing in (2.3, 3.4)
        for crowded in (False, True)
    ]
    for snr, phase, seeing, crowded in combinations:
        key = f"snr{int(snr)}-phase{phase[0]:.2f}-{phase[1]:.2f}-fwhm{seeing:.1f}-crowded{int(crowded)}"
        errors, covariance, normalized = [], [], []
        losses_by_reason: dict[str, int] = {}
        ineligible_near_truth = 0
        for repeat in range(repetitions):
            x0 = size / 2 + phase[0]
            y0 = size / 2 + phase[1]
            background = 900 + 0.03 * x + 0.02 * y + 4 * np.sin(x / 15) * np.cos(y / 18)
            gain, read = 1.7, 5.5
            sigma = seeing / 2.354820045
            aperture_variance = np.pi * (1.5 * seeing) ** 2 * (read**2 + 900 / gain)
            flux = snr * np.sqrt(aperture_variance)
            expected = background + flux * np.exp(
                -((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2)
            ) / (2 * np.pi * sigma**2)
            if crowded:
                nx, ny, nflux = x0 + 2.2 * seeing, y0 + 0.4 * seeing, flux * 0.65
                expected += (
                    nflux
                    * np.exp(-((x - nx) ** 2 + (y - ny) ** 2) / (2 * sigma**2))
                    / (2 * np.pi * sigma**2)
                )
            image = rng.poisson(np.maximum(expected, 0) * gain) / gain
            image += rng.normal(0, read, image.shape)
            found = extract_candidates(
                image,
                np.zeros_like(image, dtype=bool),
                wcs,
                exposure_id=f"mc-{repeat}",
                time_tai_mjd=61000,
                seeing_fwhm_px=seeing,
                registration_scatter_arcsec=0.2,
                gain_e_per_unit=gain,
                threshold_sigma=3,
                covariance_scale=covariance_scale,
                low_snr_inflation=low_snr_inflation,
            )
            eligible_near = [
                d for d in found if d.eligible and np.hypot(d.x - x0, d.y - y0) <= 2.0 * seeing
            ]
            if not eligible_near:
                nearby = [d for d in found if np.hypot(d.x - x0, d.y - y0) <= 2.0 * seeing]
                reasons = (
                    sorted({reason for d in nearby for reason in d.quality_reasons})
                    if nearby
                    else ["no_detection_within_2_seeing_fwhm"]
                )
                if nearby:
                    ineligible_near_truth += 1
                for reason in reasons:
                    losses_by_reason[reason] = losses_by_reason.get(reason, 0) + 1
                losses.append(
                    {
                        "cell": key,
                        "repeat": repeat,
                        "reason_codes": reasons,
                        "eligible_nearby_count": sum(d.eligible for d in nearby),
                        "ineligible_nearby": [
                            {
                                "detection_id": d.detection_id,
                                "distance_from_truth_px": float(np.hypot(d.x - x0, d.y - y0)),
                                "snr_aperture": d.snr,
                                "quality_reasons": list(d.quality_reasons),
                            }
                            for d in nearby
                            if not d.eligible
                        ],
                        "eligible_nearby": [
                            {
                                "detection_id": d.detection_id,
                                "distance_from_truth_px": float(np.hypot(d.x - x0, d.y - y0)),
                                "snr_aperture": d.snr,
                                "quality_reasons": list(d.quality_reasons),
                            }
                            for d in nearby
                            if d.eligible
                        ],
                    }
                )
                continue
            nearest = min(
                eligible_near,
                key=lambda d: (np.hypot(d.x - x0, d.y - y0), d.detection_id),
            )
            delta = np.array([nearest.x - x0, nearest.y - y0])
            moment = np.asarray(nearest.measured_moment_pixel2)
            snr_measured = float(nearest.snr)
            cov = np.asarray(nearest.centroid_covariance_pixel, dtype=float)
            try:
                q = float(delta @ np.linalg.solve(cov, delta))
                if not np.isfinite(q) or q < 0:
                    raise np.linalg.LinAlgError("invalid normalized residual")
                normalized.append(q)
            except np.linalg.LinAlgError:
                losses_by_reason["invalid_positional_covariance"] = (
                    losses_by_reason.get("invalid_positional_covariance", 0) + 1
                )
                losses.append(
                    {
                        "cell": key,
                        "repeat": repeat,
                        "reason_codes": ["invalid_positional_covariance"],
                        "eligible_nearby_count": len(eligible_near),
                        "ineligible_nearby": [],
                        "eligible_nearby": [
                            {
                                "detection_id": d.detection_id,
                                "distance_from_truth_px": float(np.hypot(d.x - x0, d.y - y0)),
                                "snr_aperture": d.snr,
                                "quality_reasons": list(d.quality_reasons),
                            }
                            for d in eligible_near
                        ],
                    }
                )
                continue
            errors.append(delta.tolist())
            covariance.append(cov.tolist())
            others = [d for d in found if d.eligible and d.detection_id != nearest.detection_id]
            neighbor = min(
                (np.hypot(d.x - nearest.x, d.y - nearest.y) / seeing for d in others), default=None
            )
            observations.append(
                {
                    "cell": key,
                    "delta_pixel_xy": delta.tolist(),
                    "moment_pixel2": moment.tolist(),
                    "covariance_pixel_xy": cov.tolist(),
                    "snr_aperture": snr_measured,
                    "seeing_fwhm_px": seeing,
                    "q": q,
                    "neighbor_fwhm": None if neighbor is None else float(neighbor),
                    "quality_reasons": list(nearest.quality_reasons),
                    "eligible": nearest.eligible,
                    "covariance_snr_inflation": nearest.covariance_snr_inflation,
                }
            )
        err = np.asarray(errors, dtype=float)
        cov = np.asarray(covariance, dtype=float)
        mean_cov = cov.mean(axis=0).tolist() if len(cov) else None
        empirical = np.cov(err.T, ddof=1).tolist() if len(err) >= 2 else None
        groups[key] = {
            "snr_target": snr,
            "subpixel_phase_xy": list(phase),
            "seeing_fwhm_px": seeing,
            "crowded": crowded,
            "attempts": repetitions,
            "valid_centroids": len(errors),
            "eligible_matched": len(errors),
            "missed_or_ineligible": repetitions - len(errors),
            "ineligible_near_truth": ineligible_near_truth,
            "detection_eligibility_completeness": len(errors) / repetitions,
            "losses_by_reason": losses_by_reason,
            "bias_pixel_xy": err.mean(axis=0).tolist() if len(err) else None,
            "mean_model_covariance_pixel2": mean_cov,
            "empirical_covariance_pixel2": empirical,
            "normalized_residual_median": float(np.median(normalized)) if normalized else None,
            "normalized_residual_p68": float(np.quantile(normalized, 0.68)) if normalized else None,
            "normalized_residual_p95": float(np.quantile(normalized, 0.95)) if normalized else None,
            "nominal_chi2_2_p68": CHI2_2_68,
            "nominal_chi2_2_p95": CHI2_2_95,
            "interpretation": "working covariance diagnostic; not absolute astrometric calibration",
        }
    return {
        "schema_name": "centroid_covariance_monte_carlo",
        "schema_version": 1,
        "seed": seed,
        "repetitions_per_cell": repetitions,
        "cells": groups,
        "observations": observations,
        "losses": losses,
        "low_snr_inflation": low_snr_inflation,
        "covariance_scale": covariance_scale,
        "matching": "nearest production-eligible detection within 2 seeing FWHM; ineligible and unmatched are losses",
    }


def development_scale(result: dict) -> tuple[float, dict]:
    observations = result.get("observations")
    if not isinstance(observations, list) or len(observations) < 384:
        raise ValueError("development covariance sample count below 80 percent")
    quantile = float(np.quantile([float(x["q"]) for x in observations], 0.95, method="linear"))
    scale = max(1.0, quantile / CHI2_2_95)
    return scale, {
        "valid_matches": len(observations),
        "attempts": sum(x["attempts"] for x in result["cells"].values()),
        "pooled_q95": quantile,
        "chi2_2_95": CHI2_2_95,
        "global_scale": scale,
        "calibration_rule": "max(1, linear_q95(q)/5.991464547)",
    }


def validate_frozen_covariance(
    result: dict, *, scale: float, low_snr_inflation: bool = False
) -> dict:
    """Score the one preregistered independent validation without fitting parameters."""
    from math import sqrt

    if scale < 1 or not np.isfinite(scale):
        raise ValueError("invalid frozen covariance scale")
    observations = result.get("observations")
    cells = result.get("cells")
    if not isinstance(observations, list) or not isinstance(cells, dict):
        raise TypeError("invalid independent covariance evidence")

    def wilson_lower(successes: int, n: int, z: float) -> float:
        if n == 0:
            return 0.0
        p = successes / n
        z2 = z * z
        return (p + z2 / (2 * n) - z * sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / (1 + z2 / n)

    summaries = {}
    failures = []
    groupings = {"snr": {}, "seeing": {}, "neighbor": {"<3_fwhm": [], ">=3_fwhm": [], "none": []}}
    group_observations = {
        "snr": {},
        "seeing": {},
        "neighbor": {"<3_fwhm": [], ">=3_fwhm": [], "none": []},
    }
    for name, subset in cells.items():
        n = int(subset["eligible_matched"])
        qs = [x["q"] for x in observations if x["cell"] == name]
        if len(qs) != n:
            failures.append(f"eligible_observation_count_mismatch:{name}")
        summaries[name] = {
            "n": n,
            "coverage68": sum(q <= CHI2_2_68 for q in qs) / max(1, n),
            "coverage95": sum(q <= CHI2_2_95 for q in qs) / max(1, n),
            "q_median": float(np.median(qs)) if qs else None,
            "q95": float(np.quantile(qs, 0.95, method="linear")) if qs else None,
            "bias_pixel_xy": subset["bias_pixel_xy"],
            "empirical_covariance_pixel2": subset["empirical_covariance_pixel2"],
            "mean_model_covariance_pixel2": subset["mean_model_covariance_pixel2"],
            "missed_or_ineligible": subset["missed_or_ineligible"],
            "losses_by_reason": subset["losses_by_reason"],
        }
    for observation in observations:
        name = observation["cell"]
        cell = cells[name]
        q = observation["q"]
        snr_key = str(cell["snr_target"])
        seeing_key = str(cell["seeing_fwhm_px"])
        groupings["snr"].setdefault(snr_key, []).append(q)
        groupings["seeing"].setdefault(seeing_key, []).append(q)
        group_observations["snr"].setdefault(snr_key, []).append(observation)
        group_observations["seeing"].setdefault(seeing_key, []).append(observation)
        neighbor = observation["neighbor_fwhm"]
        regime = "none" if neighbor is None else ("<3_fwhm" if neighbor < 3 else ">=3_fwhm")
        groupings["neighbor"][regime].append(q)
        group_observations["neighbor"][regime].append(observation)

    pooled = [x["q"] for x in observations]
    pooled_bounds = {
        "coverage68_wilson_lower_99": wilson_lower(
            sum(q <= CHI2_2_68 for q in pooled), len(pooled), 2.576
        ),
        "q_median": float(np.median(pooled)) if pooled else None,
        "q95": float(np.quantile(pooled, 0.95, method="linear")) if pooled else None,
        "coverage95_wilson_lower_99": wilson_lower(
            sum(q <= CHI2_2_95 for q in pooled), len(pooled), 2.576
        ),
    }
    strata = {}
    for axis, groups in groupings.items():
        strata[axis] = {}
        for key, qs in groups.items():
            records = group_observations[axis][key]
            deltas = np.asarray([item["delta_pixel_xy"] for item in records], dtype=float)
            covariances = np.asarray([item["covariance_pixel_xy"] for item in records], dtype=float)
            attempt_count = (
                sum(
                    int(cell["attempts"])
                    for cell in cells.values()
                    if str(cell["snr_target"] if axis == "snr" else cell["seeing_fwhm_px"]) == key
                )
                if axis in {"snr", "seeing"}
                else None
            )
            bounds = {
                "n": len(qs),
                "attempts": attempt_count,
                "detection_eligibility_completeness": (
                    len(qs) / attempt_count if attempt_count else None
                ),
                "coverage68": sum(q <= CHI2_2_68 for q in qs) / max(1, len(qs)),
                "coverage95": sum(q <= CHI2_2_95 for q in qs) / max(1, len(qs)),
                "coverage68_wilson_lower_99_9": wilson_lower(
                    sum(q <= CHI2_2_68 for q in qs), len(qs), 3.291
                ),
                "coverage95_wilson_lower_99_9": wilson_lower(
                    sum(q <= CHI2_2_95 for q in qs), len(qs), 3.291
                ),
                "q_median": float(np.median(qs)) if qs else None,
                "q95": float(np.quantile(qs, 0.95, method="linear")) if qs else None,
                "bias_pixel_xy": deltas.mean(axis=0).tolist() if len(deltas) else None,
                "empirical_covariance_pixel2": (
                    np.cov(deltas.T, ddof=1).tolist() if len(deltas) >= 2 else None
                ),
                "mean_model_covariance_pixel2": (
                    covariances.mean(axis=0).tolist() if len(covariances) else None
                ),
            }
            if axis in {"snr", "seeing"} and (
                bounds["coverage68_wilson_lower_99_9"] < 0.58
                or bounds["coverage95_wilson_lower_99_9"] < 0.87
            ):
                failures.append(f"stratum_undercoverage:{axis}:{key}")
            strata[axis][key] = bounds
    passed = (
        pooled_bounds["coverage68_wilson_lower_99"] >= 0.65
        and pooled_bounds["coverage95_wilson_lower_99"] >= 0.92
    )
    if not passed:
        failures.append("pooled_undercoverage")
    low_snr_failure = "stratum_undercoverage:snr:5.0" in failures
    fallback_authorized = low_snr_failure and all(
        failure in {"stratum_undercoverage:snr:5.0", "pooled_undercoverage"} for failure in failures
    )
    return {
        "schema_name": "phase02_covariance_validation",
        "schema_version": 1,
        "seed": result["seed"],
        "repetitions_per_cell": result["repetitions_per_cell"],
        "global_scale": scale,
        "low_snr_inflation": low_snr_inflation,
        "valid_matches": len(observations),
        "attempts": sum(x["attempts"] for x in cells.values()),
        "missed_or_ineligible": sum(x["missed_or_ineligible"] for x in cells.values()),
        "losses_by_reason": {
            reason: sum(cell["losses_by_reason"].get(reason, 0) for cell in cells.values())
            for reason in sorted(
                {reason for cell in cells.values() for reason in cell["losses_by_reason"]}
            )
        },
        "pooled": pooled_bounds,
        "strata": strata,
        "cells": summaries,
        "failures": failures,
        "low_snr_fallback_authorized": fallback_authorized,
        "passed": not failures,
    }
