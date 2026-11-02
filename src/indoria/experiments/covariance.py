"""Pre-freeze Monte Carlo validation for fixed-window centroid covariance."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS

from indoria.motion.extract import extract_candidates

A = 1.0 + 8.0 / (1.5 * 2.354820045) ** 2
CHI2_2_68 = 2.278868566
CHI2_2_95 = 5.991464547


def validate_centroid_covariance(
    *, seed: int = 20261103, repetitions: int = 20, size: int = 128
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
    combinations = [
        (snr, phase, seeing, crowded)
        for snr in (5.0, 10.0, 20.0)
        for phase in ((0.15, 0.35), (0.65, 0.85))
        for seeing in (2.3, 3.4)
        for crowded in (False, True)
    ]
    for snr, phase, seeing, crowded in combinations:
        key = f"snr{int(snr)}-phase{phase[0]:.2f}-{phase[1]:.2f}-fwhm{seeing:.1f}-crowded{int(crowded)}"
        errors, covariance, normalized, missed = [], [], [], 0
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
            )
            if not found:
                missed += 1
                continue
            nearest = min(found, key=lambda d: np.hypot(d.x - x0, d.y - y0))
            if np.hypot(nearest.x - x0, nearest.y - y0) > 2.0 * seeing:
                missed += 1
                continue
            delta = np.array([nearest.x - x0, nearest.y - y0])
            moment = np.asarray(nearest.measured_moment_pixel2)
            snr_measured = float(nearest.snr)
            cov = A * moment / snr_measured**2 + np.eye(2) * 0.05**2
            try:
                q = float(delta @ np.linalg.solve(cov, delta))
                normalized.append(q)
            except np.linalg.LinAlgError:
                missed += 1
                continue
            errors.append(delta.tolist())
            covariance.append(cov.tolist())
            others = [d for d in found if d.detection_id != nearest.detection_id]
            neighbor = min(
                (np.hypot(d.x - nearest.x, d.y - nearest.y) / seeing for d in others), default=None
            )
            observations.append(
                {
                    "cell": key,
                    "delta_pixel_xy": delta.tolist(),
                    "moment_pixel2": moment.tolist(),
                    "snr_aperture": snr_measured,
                    "seeing_fwhm_px": seeing,
                    "q": q,
                    "neighbor_fwhm": None if neighbor is None else float(neighbor),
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
            "missed_or_ineligible": missed,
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


def validate_frozen_covariance(result: dict, *, scale: float) -> dict:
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
    for name, subset in cells.items():
        n = int(subset["valid_centroids"])
        qs = [x["q"] / scale for x in observations if x["cell"] == name]
        if n < 80 or len(qs) != n:
            failures.append(f"minimum_valid_matches:{name}")
        summaries[name] = {
            "n": n,
            "coverage68": sum(q <= CHI2_2_68 for q in qs) / max(1, n),
            "coverage95": sum(q <= CHI2_2_95 for q in qs) / max(1, n),
            "q_median": float(np.median(qs)) if qs else None,
            "q95": float(np.quantile(qs, 0.95, method="linear")) if qs else None,
            "bias_pixel_xy": subset["bias_pixel_xy"],
            "empirical_covariance_pixel2": subset["empirical_covariance_pixel2"],
            "mean_model_covariance_pixel2": (
                np.asarray(subset["mean_model_covariance_pixel2"]) * scale
            ).tolist(),
            "missed_or_ineligible": subset["missed_or_ineligible"],
        }
    for observation in observations:
        name = observation["cell"]
        cell = cells[name]
        q = observation["q"] / scale
        snr_key = str(cell["snr_target"])
        seeing_key = str(cell["seeing_fwhm_px"])
        groupings["snr"].setdefault(snr_key, []).append(q)
        groupings["seeing"].setdefault(seeing_key, []).append(q)
        neighbor = observation["neighbor_fwhm"]
        regime = "none" if neighbor is None else ("<3_fwhm" if neighbor < 3 else ">=3_fwhm")
        groupings["neighbor"][regime].append(q)

    pooled = [x["q"] / scale for x in observations]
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
            bounds = {
                "n": len(qs),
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
    return {
        "schema_name": "phase02_covariance_validation",
        "schema_version": 1,
        "seed": result["seed"],
        "repetitions_per_cell": result["repetitions_per_cell"],
        "global_scale": scale,
        "valid_matches": len(observations),
        "attempts": sum(x["attempts"] for x in cells.values()),
        "missed_or_ineligible": sum(x["missed_or_ineligible"] for x in cells.values()),
        "pooled": pooled_bounds,
        "strata": strata,
        "cells": summaries,
        "failures": failures,
        "passed": not failures,
    }
