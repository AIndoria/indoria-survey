"""Frozen real-background Tier B injection and detection workflow."""

from __future__ import annotations

import json
import resource
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sep
from astropy import units as u
from astropy.coordinates import SkyCoord

from indoria.experiments.inject import (
    _integrated_psf,
    resolve_tier_b_gain,
    tier_a_scenarios,
)
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import canonical_sha256, seal_record
from indoria.experiments.workflow import (
    _crop_set,
    _file_artifact,
    _observation_value,
    _registration,
    detection_record,
    tracklet_record,
)
from indoria.images.preparation import PreparedExposure, prepare_exposure
from indoria.motion.extract import extract_candidates
from indoria.motion.link import bounded_link_result, suppress_stationary
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _psf_ellipse(image: np.ndarray, mask: np.ndarray, seeing: float) -> dict:
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.ascontiguousarray(mask, dtype=bool)
    background = sep.Background(data, mask=bad, bw=64, bh=64)
    sub = np.ascontiguousarray(data - background.back())
    rms = np.ascontiguousarray(background.rms())
    sources = sep.extract(
        sub,
        8.0,
        err=rms,
        mask=bad,
        minarea=8,
        deblend_nthresh=16,
        deblend_cont=0.01,
    )
    shapes = [
        source
        for source in sources
        if int(source["flag"]) == 0
        and float(source["a"]) > 0
        and float(source["b"]) > 0
        and 0.5 <= 2.354820045 * np.sqrt(float(source["a"] * source["b"])) <= 1.8 * seeing
        and float(source["a"]) / float(source["b"]) <= 1.8
    ]
    if len(shapes) < 20:
        raise ValueError("Tier B PSF ellipse requires at least 20 isolated real sources")
    ratios = np.asarray([float(s["a"]) / float(s["b"]) for s in shapes])
    angles = np.asarray([float(s["theta"]) for s in shapes])
    median_ratio = float(np.median(ratios))
    angle = float(np.arctan2(np.mean(np.sin(2 * angles)), np.mean(np.cos(2 * angles))) / 2)
    return {
        "model": "robust_roi_median_elliptical_gaussian_v1",
        "source_count": len(shapes),
        "axis_ratio_major_minor": median_ratio,
        "position_angle_pixel_radians": angle,
        "geometric_fwhm_px": seeing,
        "limitation": "Gaussian approximation from observed isolated SEP second moments; not PSF reconstruction",
    }


def _background_variance(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.ascontiguousarray(mask, dtype=bool)
    background = sep.Background(data, mask=bad, bw=64, bh=64)
    rms = np.ascontiguousarray(background.rms(), dtype=np.float32)
    if np.any(~np.isfinite(rms)) or np.any(rms <= 0):
        raise ValueError("invalid Tier B real-background RMS map")
    import hashlib

    return rms.astype(np.float64) ** 2, {
        "rms_map_sha256": hashlib.sha256(rms.tobytes()).hexdigest(),
        "rms_median_image_units": float(np.median(rms)),
        "rms_p95_image_units": float(np.quantile(rms, 0.95)),
    }


def _flux_for_target_snr(
    target_snr: float, background_variance: float, gain: float | None
) -> float:
    if background_variance <= 0 or not np.isfinite(background_variance):
        raise ValueError("Tier B injection aperture has no valid background pixels")
    if gain is None:
        return float(target_snr * np.sqrt(background_variance))
    a = target_snr**2 / gain
    return float(0.5 * (a + np.sqrt(a * a + 4 * target_snr**2 * background_variance)))


def _render_real_mover(
    exposures: list[PreparedExposure],
    images: tuple[np.ndarray, ...],
    variances: tuple[np.ndarray, ...],
    gains: tuple,
    psfs: tuple[dict, ...],
    scenario,
) -> tuple[tuple[np.ndarray, ...], dict]:
    n_exp = int(scenario.available_exposures)
    if len(exposures) < n_exp:
        raise ValueError("unavailable_insufficient_exposure_count")
    chosen = exposures[:n_exp]
    chosen_images = [np.asarray(image, dtype=np.float32).copy() for image in images[:n_exp]]
    times = np.asarray([exposure.midpoint_tai_mjd for exposure in chosen], dtype=float)
    reference_tai = float(np.mean(times))
    anchor_index = int(np.argmin(np.abs(times - reference_tai)))
    anchor = chosen[anchor_index]
    height, width = anchor.image.shape
    x_origin = (width - 1) / 2 + scenario.start_fraction_xy[0]
    y_origin = (height - 1) / 2 + scenario.start_fraction_xy[1]
    origin_coord = SkyCoord(
        *anchor.wcs.pixel_to_world_values(x_origin, y_origin), unit="deg", frame="icrs"
    )
    theta = np.deg2rad(scenario.direction_deg_east_of_north)
    velocity_east_north = np.array(
        [scenario.speed_arcsec_min * np.sin(theta), scenario.speed_arcsec_min * np.cos(theta)]
    )
    rngs = [
        np.random.default_rng(np.random.SeedSequence([int(scenario.seed), index]))
        for index in range(n_exp)
    ]
    truth = []
    fluxes = []
    aperture_variances = []
    for index, exposure in enumerate(chosen):
        dt_minutes = (times[index] - reference_tai) * 1440.0
        east = velocity_east_north[0] * dt_minutes * u.arcsec
        north = velocity_east_north[1] * dt_minutes * u.arcsec
        target_coord = origin_coord.spherical_offsets_by(east, north)
        x, y = map(
            float,
            exposure.wcs.world_to_pixel_values(target_coord.ra.deg, target_coord.dec.deg),
        )
        exptime = exposure.exposure_seconds
        dt_half_min = exptime / 120.0
        before = origin_coord.spherical_offsets_by(
            velocity_east_north[0] * (dt_minutes - dt_half_min) * u.arcsec,
            velocity_east_north[1] * (dt_minutes - dt_half_min) * u.arcsec,
        )
        after = origin_coord.spherical_offsets_by(
            velocity_east_north[0] * (dt_minutes + dt_half_min) * u.arcsec,
            velocity_east_north[1] * (dt_minutes + dt_half_min) * u.arcsec,
        )
        before_xy = exposure.wcs.world_to_pixel_values(before.ra.deg, before.dec.deg)
        after_xy = exposure.wcs.world_to_pixel_values(after.ra.deg, after.dec.deg)
        velocity_px_s = (
            float(after_xy[0] - before_xy[0]) / exptime,
            float(after_xy[1] - before_xy[1]) / exptime,
        )
        seeing = exposure.seeing_fwhm_px
        aperture_radius = 1.5 * seeing
        xa, xb = (
            max(0, int(np.floor(x - aperture_radius))),
            min(width, int(np.ceil(x + aperture_radius)) + 1),
        )
        ya, yb = (
            max(0, int(np.floor(y - aperture_radius))),
            min(height, int(np.ceil(y + aperture_radius)) + 1),
        )
        yy, xx = np.mgrid[ya:yb, xa:xb]
        aperture = (xx - x) ** 2 + (yy - y) ** 2 <= aperture_radius**2
        valid = aperture & ~exposure.mask[ya:yb, xa:xb]
        variance_map = variances[index][ya:yb, xa:xb]
        background_variance = float(np.sum(variance_map[valid]))
        gain = gains[index].electrons_per_image_unit
        flux = _flux_for_target_snr(scenario.target_snr, background_variance, gain)
        aperture_variances.append(background_variance)
        fluxes.append(flux)
        dropped = scenario.missing_exposure_index == index
        if dropped:
            truth.append(
                {
                    "exposure_index": index,
                    "dropped": True,
                    "eligible_for_detection": False,
                    "censored_reason": "intentional_missing_detection",
                    "x": x,
                    "y": y,
                    "ra_deg": float(target_coord.ra.deg),
                    "dec_deg": float(target_coord.dec.deg),
                    "requested_target_snr": scenario.target_snr,
                }
            )
            continue
        ellipse = psfs[index]
        profile = _integrated_psf(
            max(width, height),
            x,
            y,
            flux,
            seeing,
            velocity_px_s,
            exptime,
            rngs[index],
            gain,
            axis_ratio=ellipse["axis_ratio_major_minor"],
            position_angle_rad=ellipse["position_angle_pixel_radians"],
        )
        chosen_images[index] += profile[:height, :width].astype(np.float32)
        in_frame = float(profile.sum())
        masked_flux = float(profile[exposure.mask].sum())
        valid_flux = max(0.0, in_frame - masked_flux)
        valid_fraction = valid_flux / flux if flux > 0 else 0.0
        censored_reason = None if valid_fraction >= 0.70 else "less_than_70_percent_unmasked_flux"
        truth.append(
            {
                "exposure_index": index,
                "dropped": False,
                "eligible_for_detection": censored_reason is None,
                "censored_reason": censored_reason,
                "x": x,
                "y": y,
                "ra_deg": float(target_coord.ra.deg),
                "dec_deg": float(target_coord.dec.deg),
                "flux": flux,
                "requested_target_snr": scenario.target_snr,
                "achieved_model_valid_flux_fraction": valid_fraction,
                "masked_flux_fraction": masked_flux / flux,
                "off_frame_flux_fraction": max(0.0, (flux - in_frame) / flux),
                "source_shot_noise_mode": gains[index].mode,
            }
        )
    gain_modes = {gain.mode for gain in gains[:n_exp]}
    if gain_modes == {"exact"}:
        case_gain_mode = "exact"
    elif gain_modes == {"approximate"}:
        case_gain_mode = "approximate"
    else:
        case_gain_mode = "omitted"
    return tuple(chosen_images), {
        "scenario": scenario.__dict__,
        "truth": truth,
        "reference_tai_mjd": reference_tai,
        "origin_icrs_deg": [float(origin_coord.ra.deg), float(origin_coord.dec.deg)],
        "velocity_east_north_arcsec_min": velocity_east_north.tolist(),
        "gain_mode": case_gain_mode,
        "gain_by_exposure": [
            {
                "mode": gain.mode,
                "electrons_per_image_unit": gain.electrons_per_image_unit,
                "source": gain.source,
                "units": gain.units,
                "limitation": gain.limitation,
            }
            for gain in gains[:n_exp]
        ],
        "target_fluxes_image_units": fluxes,
        "aperture_background_variances_image_units2": aperture_variances,
        "target_flux_formula": "source-shot-noise quadratic per exposure"
        if case_gain_mode != "omitted"
        else "background-only nominal target; source-shot-noise omitted",
        "renderer": "integrated-local-elliptical-gaussian-psf-v1",
        "temporal_max_step_seconds": 1.0,
        "temporal_max_motion_px": 0.1,
        "minimum_temporal_samples": 8,
        "subpixel_quadrature": "5x5",
    }


def _run_real_images(exposures, images, config, scenario_id: str) -> dict:
    detections_by_frame = []
    background_evidence = []
    for index, (exposure, image) in enumerate(zip(exposures, images, strict=True)):
        evidence = {}
        found = extract_candidates(
            image,
            exposure.mask,
            exposure.wcs,
            exposure_id=exposure.exposure_id,
            time_tai_mjd=exposure.midpoint_tai_mjd,
            seeing_fwhm_px=exposure.seeing_fwhm_px,
            registration_scatter_arcsec=0.2,
            exposure_seconds=exposure.exposure_seconds,
            time_source=exposure.quality["source_time_keyword"],
            config_sha256=config.normalized_sha256,
            background_evidence=evidence,
            covariance_scale=config.values["covariance"]["global_scale"],
            low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
        )
        if len(found) > config.values["limits"]["detections_per_exposure"]:
            raise RuntimeError("tier_b_detection_cap_exceeded")
        detections_by_frame.append(found)
        background_evidence.append(evidence)

    scatter, registration = _registration(
        detections_by_frame[0], detections_by_frame[1:], exposures[0].image.shape
    )
    if scatter > 0.2:
        detections_by_frame = []
        background_evidence = []
        for exposure, image in zip(exposures, images, strict=True):
            evidence = {}
            detections_by_frame.append(
                extract_candidates(
                    image,
                    exposure.mask,
                    exposure.wcs,
                    exposure_id=exposure.exposure_id,
                    time_tai_mjd=exposure.midpoint_tai_mjd,
                    seeing_fwhm_px=exposure.seeing_fwhm_px,
                    registration_scatter_arcsec=scatter,
                    exposure_seconds=exposure.exposure_seconds,
                    time_source=exposure.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    background_evidence=evidence,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                )
            )
            background_evidence.append(evidence)
    detections = [item for frame in detections_by_frame for item in frame]
    stationary_ids, stationary_groups, ambiguous = suppress_stationary(
        [d for d in detections if d.eligible]
    )
    link_input = [
        d
        if d.detection_id not in stationary_ids
        else __import__("dataclasses").replace(
            d,
            eligible=False,
            quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})),
        )
        for d in detections
    ]
    link = config.values["linking"]
    limits = config.values["limits"]
    linked = bounded_link_result(
        link_input,
        min_speed=link["min_speed_arcsec_min"],
        max_speed=link["max_speed_arcsec_min"],
        max_chi2_reduced=link["max_reduced_chi2"],
        max_hypotheses=limits["active_hypotheses"],
        max_seed_pairs=limits["seed_pairs"],
        max_final_hypotheses=limits["final_hypotheses"],
        deadline_seconds=limits["linker_seconds"],
    )
    return {
        "scenario_id": scenario_id,
        "detections": [
            detection_record(d, exposure_index=index)
            for index, frame in enumerate(detections_by_frame)
            for d in frame
        ],
        "stationary_detection_ids": sorted(stationary_ids),
        "stationary_groups": stationary_groups,
        "ambiguous_stationary_matches": ambiguous,
        "background_evidence": background_evidence,
        "tracklets": [tracklet_record(track, detections) for track in linked.tracklets],
        "discarded_subsets": list(linked.discarded_subsets),
        "link_counts": {
            "seed_pairs": linked.seed_pairs,
            "raw_candidate_pairs": linked.raw_candidate_pairs,
            "exact_admissible_seed_pairs": linked.exact_admissible_seed_pairs,
            "root_impossible_seeds": linked.root_impossible_seeds,
            "root_viable_seeds": linked.root_viable_seeds,
            "active_hypotheses": linked.active_hypotheses,
            "visited_hypothesis_nodes": linked.visited_hypothesis_nodes,
            "final_hypotheses": linked.final_hypotheses,
            "conflict_groups": linked.conflict_groups,
            "duplicate_candidates": linked.duplicate_member_sets,
            "linker_elapsed_seconds": linked.linker_elapsed_seconds,
            "peak_rss_bytes": linked.peak_rss_bytes,
        },
        "exposure_count": len(exposures),
        "eligible_detection_count": sum(d.eligible for d in detections),
        "registration_scatter_arcsec": scatter,
        "registration": registration,
    }


def run_tier_b_grid(root: Path, run_id: str, config, observations_path: Path) -> dict:
    root = root.resolve()
    observation_path = (root / observations_path).resolve()
    observation_path.relative_to(root)
    observation_set = _observation_value(observation_path, root)
    started = time.monotonic()
    prepared = []
    for entry in observation_set["exposures"]:
        science = (root / entry["science"]["path"]).resolve()
        mask = (root / entry["mask"]["path"]).resolve()
        science.relative_to(root)
        mask.relative_to(root)
        if sha256_file(science) != (entry["science"]["sha256"], entry["science"]["size_bytes"]):
            raise ValueError("Tier B science artifact integrity failure")
        if sha256_file(mask) != (entry["mask"]["sha256"], entry["mask"]["size_bytes"]):
            raise ValueError("Tier B mask artifact integrity failure")
        prepared.append(
            prepare_exposure(science, mask, entry["row"], exposure_id=entry["exposure_id"])
        )
    if len(prepared) < 4:
        raise ValueError("Tier B requires at least four frozen valid exposures")
    prepared, transforms = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))
    evaluation_count = min(6, len(prepared))
    exposures = prepared[:evaluation_count]
    base_images = tuple(np.asarray(x.image, dtype=np.float32) for x in exposures)
    variance_records, variances = [], []
    psfs, gains = [], []
    from indoria.images.preparation import _select_image

    for exposure, entry, image in zip(
        exposures, observation_set["exposures"], base_images, strict=False
    ):
        variance, evidence = _background_variance(image, exposure.mask)
        variances.append(variance)
        variance_records.append(evidence)
        psfs.append(_psf_ellipse(image, exposure.mask, exposure.seeing_fwhm_px))
        _, selected_header = _select_image(exposure.science_path)
        header = dict(selected_header)
        gain = resolve_tier_b_gain(header, entry["row"]["filtercode"])
        gains.append(gain)
    variances = tuple(variances)
    psfs, gains = tuple(psfs), tuple(gains)
    scenario_set = tier_a_scenarios(int(config.values["injection"]["seed"]))
    run_dir = config.path_values["runs"] / "phase02" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    identity = source_identity(root)
    observation_artifact = _file_artifact(
        observation_path, root, kind="observation_set", media_type="application/json"
    )
    config_artifact = _file_artifact(
        config.source_path, root, kind="config", media_type="application/toml"
    )
    freeze = {
        "schema_name": "phase02_injection_freeze",
        "schema_version": 1,
        "plan_id": "phase-02",
        "plan_sha256": config.values["plan"]["sha256"],
        "config_sha256": config.normalized_sha256,
        "observation_set_sha256": observation_artifact["sha256"],
        "scenario_digest": canonical_sha256([scenario.__dict__ for scenario in scenario_set]),
        "scenario_count": len(scenario_set),
        "generator": "integrated-local-elliptical-gaussian-psf-v1",
        "selected_exposure_ids": [exposure.exposure_id for exposure in exposures],
        "gain_evidence": [gain.__dict__ for gain in gains],
        "psf_evidence": list(psfs),
        "source_inventory": identity["source_inventory"],
        "code_head": identity["git_head"],
        "code_dirty": identity["git_dirty"],
        "truth_isolation": "truth is produced only by renderer and post-output evaluator; detector APIs receive images and frozen config only",
    }
    atomic_json(run_dir / "injection-freeze.json", freeze)
    preparation = {
        "schema_name": "phase02_tier_b_preparation",
        "schema_version": 1,
        "observation_set_sha256": observation_artifact["sha256"],
        "roi_transforms": transforms,
        "exposures": [
            {
                "exposure_id": exposure.exposure_id,
                "science_sha256": exposure.science_sha256,
                "mask_sha256": exposure.mask_sha256,
                "midpoint_tai_mjd": exposure.midpoint_tai_mjd,
                "seeing_fwhm_px": exposure.seeing_fwhm_px,
                "mask_evidence": exposure.mask_evidence,
                "quality": exposure.quality,
                "background_variance": variance_records[index],
                "gain": gains[index].__dict__,
                "psf": psfs[index],
            }
            for index, exposure in enumerate(exposures)
        ],
    }
    atomic_json(run_dir / "preparation.json", preparation)
    try:
        control = _run_real_images(exposures, base_images, config, "tier-b-no-injection-control")
        control["status"] = "success"
    except Exception as exc:  # noqa: BLE001 - retain the control failure and continue bounded cells.
        control = {
            "scenario_id": "tier-b-no-injection-control",
            "status": "failed",
            "error": f"{type(exc).__name__}:{str(exc)[:300]}",
            "linker_diagnostics": getattr(exc, "diagnostics", None),
            "detections": [],
            "stationary_detection_ids": [],
        }
    atomic_json(run_dir / "no-injection-control.json", control)
    scenario_truth = []
    scenario_times = []
    results_path = run_dir / "scenarios.jsonl"
    max_seconds = float(config.values["limits"]["tier_hours"]) * 3600
    with results_path.open("w", encoding="utf-8", newline="\n") as output:
        for scenario in scenario_set:
            case_start = time.monotonic()
            if scenario.available_exposures > evaluation_count:
                result = {
                    "scenario_id": scenario.scenario_id,
                    "status": "unavailable_insufficient_exposure_count",
                    "scenario": scenario.__dict__,
                    "detections": [],
                    "tracklets": [],
                }
                truth_bundle = {
                    "scenario": scenario.__dict__,
                    "truth": [],
                    "unavailable_reason": "insufficient_frozen_exposure_count",
                    "gain_mode": "unavailable",
                    "gain_e_per_unit": None,
                    "gain_source": None,
                    "gain_limitation": "scenario not run because frozen observation set contains fewer exposures",
                    "image_size_px": int(exposures[0].image.shape[0]),
                }
            elif time.monotonic() - started >= max_seconds:
                result = {
                    "scenario_id": scenario.scenario_id,
                    "status": "unavailable_tier_time_budget",
                    "scenario": scenario.__dict__,
                    "detections": [],
                    "tracklets": [],
                }
                truth_bundle = {
                    "scenario": scenario.__dict__,
                    "truth": [],
                    "unavailable_reason": "tier_time_budget_exhausted",
                    "gain_mode": "unavailable",
                    "gain_e_per_unit": None,
                    "gain_source": None,
                    "gain_limitation": "scenario not run before frozen four-hour tier budget",
                    "image_size_px": int(exposures[0].image.shape[0]),
                }
            else:
                case_exposures = exposures[: scenario.available_exposures]
                case_variances = variances[: scenario.available_exposures]
                case_gains = gains[: scenario.available_exposures]
                case_psfs = psfs[: scenario.available_exposures]
                case_base = base_images[: scenario.available_exposures]
                try:
                    images, renderer = _render_real_mover(
                        case_exposures,
                        case_base,
                        case_variances,
                        case_gains,
                        case_psfs,
                        scenario,
                    )
                    result = _run_real_images(case_exposures, images, config, scenario.scenario_id)
                    image_hashes = [
                        __import__("hashlib")
                        .sha256(np.ascontiguousarray(image).tobytes())
                        .hexdigest()
                        for image in images
                    ]
                    result.update(
                        {
                            "status": "success",
                            "derived_image_sha256": image_hashes,
                            "requested_pre_render_target_snr": scenario.target_snr,
                            "gain_mode": renderer["gain_mode"],
                        }
                    )
                    gain_values = [gain.electrons_per_image_unit for gain in case_gains]
                    gain_value = gain_values[0] if len(set(gain_values)) == 1 else None
                    gain_sources = [gain.source for gain in case_gains]
                    gain_bundle = {
                        "gain_e_per_unit": gain_value,
                        "gain_source": "; ".join(
                            sorted({str(source) for source in gain_sources if source})
                        )
                        or None,
                        "gain_limitation": "; ".join(
                            sorted({gain.limitation for gain in case_gains})
                        ),
                    }
                    truth_bundle = {
                        **renderer,
                        **gain_bundle,
                        "image_size_px": int(case_exposures[0].image.shape[0]),
                    }
                    result["elapsed_seconds"] = time.monotonic() - case_start
                except Exception as exc:  # noqa: BLE001 - preserve every scenario failure.
                    result = {
                        "scenario_id": scenario.scenario_id,
                        "scenario": scenario.__dict__,
                        "status": "failed",
                        "error": f"{type(exc).__name__}:{str(exc)[:300]}",
                        "linker_diagnostics": getattr(exc, "diagnostics", None),
                        "detections": [],
                        "tracklets": [],
                    }
                    truth_bundle = {
                        "scenario": scenario.__dict__,
                        "truth": [],
                        "failed_reason": result["error"],
                        "gain_mode": "failed",
                        "gain_e_per_unit": None,
                        "gain_source": None,
                        "gain_limitation": "scenario failed before a complete renderer/evaluator record",
                        "image_size_px": int(case_exposures[0].image.shape[0]),
                    }
            output.write(
                json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            )
            output.flush()
            scenario_truth.append(truth_bundle)
            scenario_times.append(time.monotonic() - case_start)
    truth_path = run_dir / "truth" / "tier-b-truth.json"
    atomic_json(
        truth_path,
        {
            "schema_name": "phase02_truth_set",
            "schema_version": 1,
            "tier": "B",
            "scenario_count": len(scenario_truth),
            "scenarios": scenario_truth,
        },
    )
    expected_unavailable = {"insufficient_frozen_exposure_count"}
    complete = (
        control["status"] == "success"
        and len(scenario_truth) == len(scenario_set)
        and all(
            bundle.get("failed_reason") is None
            and bundle.get("unavailable_reason") in (None, *expected_unavailable)
            for bundle in scenario_truth
        )
    )
    injection_set = seal_record(
        {
            "schema_name": "injection_set",
            "schema_version": 1,
            "created_at_utc": _now(),
            "status": "success" if complete else "failed",
            "parents": [{"role": "observation_set", "sha256": observation_artifact["sha256"]}],
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": identity["git_head"],
            "code_dirty": identity["git_dirty"],
            "source_inventory": identity["source_inventory"],
            "config_sha256": config.normalized_sha256,
            "original_config": config_artifact,
            "generator": "src/indoria/experiments/tier_b.py:integrated-local-elliptical-gaussian-psf-v1",
            "seed": int(config.values["injection"]["seed"]),
            "scenarios": [scenario.__dict__ for scenario in scenario_set],
            "truth_path": truth_path.relative_to(root).as_posix(),
            "truth_sha256": sha256_file(truth_path)[0],
        }
    )
    atomic_json(run_dir / "injection-set.json", injection_set)
    outputs = []
    for path, kind in (
        (run_dir / "preparation.json", "preparation"),
        (run_dir / "injection-freeze.json", "injection_freeze"),
        (results_path, "scenario_results"),
        (run_dir / "no-injection-control.json", "control"),
        (run_dir / "injection-set.json", "injection_set"),
        (truth_path, "truth_set"),
    ):
        digest, size = sha256_file(path)
        outputs.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "media_type": "application/x-ndjson"
                if path.suffix == ".jsonl"
                else "application/json",
                "kind": kind,
            }
        )
    manifest = seal_record(
        {
            "schema_name": "motion_run",
            "schema_version": 1,
            "created_at_utc": _now(),
            "status": "success" if complete else "failed",
            "parents": [{"role": "observation_set", "sha256": observation_artifact["sha256"]}],
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": identity["git_head"],
            "code_dirty": identity["git_dirty"],
            "source_inventory": identity["source_inventory"],
            "config_sha256": config.normalized_sha256,
            "original_config": config_artifact,
            "command": "inject",
            "environment": environment_identity(root),
            "inputs": [observation_artifact],
            "outputs": outputs,
            "error": None if complete else "tier_b_grid_incomplete_or_scenarios_censored",
        }
    )
    atomic_json(run_dir / "manifest.json", manifest)
    return {
        "run_path": run_dir.relative_to(root).as_posix(),
        "manifest": manifest,
        "scenario_count": len(scenario_truth),
        "target_scenario_count": len(scenario_set),
        "elapsed_seconds": time.monotonic() - started,
        "median_scenario_seconds": float(np.median(scenario_times)) if scenario_times else None,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "complete": complete,
        "gain_modes": sorted({gain.mode for gain in gains}),
    }
