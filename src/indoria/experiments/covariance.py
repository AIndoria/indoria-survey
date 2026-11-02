"""Pre-freeze Monte Carlo validation for fixed-window centroid covariance."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS

from indoria.motion.extract import extract_candidates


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
            cov = np.asarray(nearest.centroid_covariance_pixel)
            try:
                normalized.append(float(delta @ np.linalg.solve(cov, delta)))
            except np.linalg.LinAlgError:
                missed += 1
                continue
            errors.append(delta.tolist())
            covariance.append(cov.tolist())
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
            "nominal_chi2_2_p68": 2.30,
            "nominal_chi2_2_p95": 5.99,
            "interpretation": "working covariance diagnostic; not absolute astrometric calibration",
        }
    return {
        "schema_name": "centroid_covariance_monte_carlo",
        "schema_version": 1,
        "seed": seed,
        "repetitions_per_cell": repetitions,
        "cells": groups,
    }
