"""Frozen sequential Tier A injection, candidate/link outputs, and later evaluation."""

from __future__ import annotations

import json
import resource
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from indoria.experiments.inject import make_tier_a_sequence, render_mover, tier_a_scenarios
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import canonical_sha256, seal_record, validate_record
from indoria.experiments.workflow import detection_record, tracklet_record
from indoria.motion.extract import Detection, extract_candidates
from indoria.motion.link import bounded_link_result, suppress_stationary
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _disable_stationary(detection: Detection) -> Detection:
    values = dict(detection.__dict__)
    values["eligible"] = False
    values["quality_reasons"] = tuple(sorted({*detection.quality_reasons, "stationary_source"}))
    return Detection(**values)


def _target_scenario_count(truth_record: dict) -> int:
    """Use the frozen truth-set denominator, including bounded Tier B studies."""
    scenarios = truth_record.get("scenarios")
    count = truth_record.get("target_scenario_count", len(tier_a_scenarios()))
    if type(count) is not int or count < 0:
        raise ValueError("invalid frozen scenario denominator")
    population = truth_record.get("scenario_count")
    if type(population) is not int or population < 0:
        raise ValueError("invalid frozen scenario population")
    if scenarios is not None and len(scenarios) != population:
        raise ValueError("frozen scenario population differs from truth rows")
    if population > count:
        raise ValueError("frozen scenario population exceeds target denominator")
    return count


def _gain_summary_fields(truth_bundle: dict) -> dict:
    """Expose optional scalar gain metadata without collapsing per-exposure evidence."""
    return {
        "gain_e_per_unit": truth_bundle.get("gain_e_per_unit"),
        "gain_source": truth_bundle.get("gain_source"),
        "gain_limitation": truth_bundle.get("gain_limitation"),
    }


def _scenario_wall_seconds(result: dict) -> float:
    """Read legacy elapsed time or the Tier-B wall-time field without inventing timing."""
    elapsed = result.get("elapsed_seconds")
    if elapsed is None:
        elapsed = result.get("wall_seconds", 0.0)
    return float(elapsed)


def _run_image_sequence(
    sequence, images: tuple[np.ndarray, ...], scenario_id: str, config, *, gain: float | None
) -> dict:
    detections: list[Detection] = []
    frames = []
    background_evidence = []
    for index, image in enumerate(images):
        exposure_id = f"{scenario_id}:{index:02d}"
        background = {}
        found = extract_candidates(
            image,
            sequence.masks[index],
            sequence.wcs,
            exposure_id=exposure_id,
            time_tai_mjd=sequence.times_tai_mjd[index],
            seeing_fwhm_px=sequence.seeing_fwhm_px[index],
            registration_scatter_arcsec=0.2,
            gain_e_per_unit=gain,
            exposure_seconds=30.0,
            time_source="synthetic_tai_schedule",
            config_sha256=config.normalized_sha256,
            background_evidence=background,
            covariance_scale=config.values["covariance"]["global_scale"],
            low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
        )
        frames.append(found)
        background_evidence.append(background)
        detections.extend(found)
    stationary_ids, groups, ambiguous_stationary = suppress_stationary(
        [d for d in detections if d.eligible]
    )
    link_input = [
        _disable_stationary(d) if d.detection_id in stationary_ids else d for d in detections
    ]
    linking = config.values["linking"]
    limits = config.values["limits"]
    linked = bounded_link_result(
        link_input,
        min_speed=linking["min_speed_arcsec_min"],
        max_speed=linking["max_speed_arcsec_min"],
        max_chi2_reduced=linking["max_reduced_chi2"],
        max_hypotheses=limits["active_hypotheses"],
        max_seed_pairs=limits["seed_pairs"],
        max_final_hypotheses=limits["final_hypotheses"],
        deadline_seconds=limits["linker_seconds"],
    )
    return {
        "scenario_id": scenario_id,
        "detections": [
            detection_record(
                d,
                exposure_index=index,
                stationary_group=next(
                    (
                        f"stationary-{g}"
                        for g, group in enumerate(groups)
                        if d.detection_id in group["member_ids"]
                    ),
                    None,
                ),
            )
            for index, frame in enumerate(frames)
            for d in frame
        ],
        "stationary_groups": groups,
        "ambiguous_stationary_matches": ambiguous_stationary,
        "background_evidence": background_evidence,
        "stationary_detection_ids": sorted(stationary_ids),
        "tracklets": [tracklet_record(t, detections) for t in linked.tracklets],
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
        "exposure_count": len(images),
        "eligible_detection_count": sum(d.eligible for d in detections),
    }


def run_tier_a_grid(root: Path, run_id: str, config, *, full: bool = True) -> dict:
    root = root.resolve()
    run_dir = config.path_values["runs"] / "phase02" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    scenario_set = tier_a_scenarios(int(config.values["injection"]["seed"]))
    if not full:
        scenario_set = tuple(
            s
            for s in scenario_set
            if s.target_snr == 20
            and s.speed_arcsec_min in {1.0, 5.0}
            and s.available_exposures == 6
            and s.missing_exposure_index is None
        )
    sequence = make_tier_a_sequence(
        size=int(config.values["injection"]["tier_a_size_px"]),
        seed=int(config.values["injection"]["seed"]),
    )
    source = source_identity(root)
    freeze = {
        "schema_name": "phase02_injection_freeze",
        "schema_version": 1,
        "plan_id": "phase-02",
        "plan_sha256": config.values["plan"]["sha256"],
        "config_sha256": config.normalized_sha256,
        "seed": int(config.values["injection"]["seed"]),
        "renderer": "integrated-gaussian-psf-v1",
        "scenario_count": len(scenario_set),
        "scenario_digest": canonical_sha256([s.__dict__ for s in scenario_set]),
        "source_inventory": source["source_inventory"],
        "code_head": source["git_head"],
        "code_dirty": source["git_dirty"],
        "truth_separation": "truth is not passed to extraction, stationary suppression, linking, or run serialization APIs",
    }
    atomic_json(run_dir / "injection-freeze.json", freeze)
    scenario_truth = []
    timings = []
    rows = []
    max_seconds = float(config.values["limits"]["tier_hours"]) * 3600
    started = time.monotonic()
    sequence_path = run_dir / "scenarios.jsonl"
    with sequence_path.open("w", encoding="utf-8", newline="\n") as out:
        for scenario in scenario_set:
            if time.monotonic() - started >= max_seconds:
                break
            scenario_start = time.monotonic()
            images, truth = render_mover(sequence, scenario, gain_mode="exact")
            image_hashes = [
                __import__("hashlib").sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                for a in images
            ]
            # The following detector call receives images and config only; truth stays in a separate list.
            result = _run_image_sequence(
                sequence, images, scenario.scenario_id, config, gain=sequence.gain_e_per_unit
            )
            result["derived_image_sha256"] = image_hashes
            result["requested_target_snr"] = scenario.target_snr
            result["gain_mode"] = "exact"
            result["elapsed_seconds"] = time.monotonic() - scenario_start
            out.write(
                json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            )
            out.flush()
            scenario_truth.append(
                {
                    **truth,
                    "base_seed": sequence.base_seed,
                    "image_size_px": sequence.images[0].shape[0],
                    "image_sha256": image_hashes,
                }
            )
            timings.append(time.monotonic() - scenario_start)
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "elapsed_seconds": timings[-1],
                    "detections": result["eligible_detection_count"],
                    "tracklets": len(result["tracklets"]),
                }
            )
    out.close()
    # No-injection control runs on the same frozen synthetic backgrounds.
    control = _run_image_sequence(
        sequence,
        sequence.images,
        "tier-a-no-injection-control",
        config,
        gain=sequence.gain_e_per_unit,
    )
    atomic_json(run_dir / "no-injection-control.json", control)
    truth_path = run_dir / "truth" / "tier-a-truth.json"
    atomic_json(
        truth_path,
        {
            "schema_name": "phase02_truth_set",
            "schema_version": 1,
            "scenario_count": len(scenario_truth),
            "scenarios": scenario_truth,
        },
    )
    injection_set = {
        "schema_name": "injection_set",
        "schema_version": 1,
        "created_at_utc": _now(),
        "status": "success" if len(scenario_truth) == len(scenario_set) else "failed",
        "parents": [],
        "plan_id": "phase-02",
        "plan_sha256": config.values["plan"]["sha256"],
        "code_head": source["git_head"],
        "code_dirty": source["git_dirty"],
        "source_inventory": source["source_inventory"],
        "config_sha256": config.normalized_sha256,
        "original_config": {
            "path": config.source_path.relative_to(root).as_posix(),
            "sha256": config.source_sha256,
            "size_bytes": config.source_path.stat().st_size,
            "media_type": "application/toml",
            "kind": "config",
        },
        "generator": "src/indoria/experiments/inject.py:integrated-gaussian-psf-v1",
        "seed": int(config.values["injection"]["seed"]),
        "scenarios": [s.__dict__ for s in scenario_set],
        "truth_path": truth_path.relative_to(root).as_posix(),
        "truth_sha256": sha256_file(truth_path)[0],
    }
    injection_set = seal_record(injection_set)
    atomic_json(run_dir / "injection-set.json", injection_set)
    source_artifact = {
        "path": config.source_path.relative_to(root).as_posix(),
        "sha256": config.source_sha256,
        "size_bytes": config.source_path.stat().st_size,
        "media_type": "application/toml",
        "kind": "config",
    }
    outputs = []
    for name, kind in (
        ("injection-freeze.json", "injection_freeze"),
        ("scenarios.jsonl", "scenario_results"),
        ("no-injection-control.json", "control"),
        ("injection-set.json", "injection_set"),
        (truth_path.relative_to(run_dir).as_posix(), "truth_set"),
    ):
        path = run_dir / name
        digest, size = sha256_file(path)
        outputs.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "media_type": "application/json"
                if path.suffix == ".json"
                else "application/x-ndjson",
                "kind": kind,
            }
        )
    run_manifest = seal_record(
        {
            "schema_name": "motion_run",
            "schema_version": 1,
            "created_at_utc": _now(),
            "status": "success" if len(scenario_truth) == len(scenario_set) else "failed",
            "parents": [{"role": "injection_set", "sha256": injection_set["record_id"][7:]}],
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": source["git_head"],
            "code_dirty": source["git_dirty"],
            "source_inventory": source["source_inventory"],
            "config_sha256": config.normalized_sha256,
            "original_config": source_artifact,
            "command": "inject",
            "environment": environment_identity(root),
            "inputs": [],
            "outputs": outputs,
            "error": None
            if len(scenario_truth) == len(scenario_set)
            else "tier_a_time_budget_exhausted",
        }
    )
    atomic_json(run_dir / "manifest.json", run_manifest)
    elapsed = time.monotonic() - started
    return {
        "run_path": run_dir.relative_to(root).as_posix(),
        "manifest": run_manifest,
        "scenario_count": len(scenario_truth),
        "scenario_target_count": len(scenario_set),
        "elapsed_seconds": elapsed,
        "median_scenario_seconds": float(np.median(timings)) if timings else None,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "complete": len(scenario_truth) == len(scenario_set),
    }


def evaluate_tier_a(root: Path, run_manifest_path: Path, *, allow_partial: bool = False) -> dict:
    root = root.resolve()
    path = run_manifest_path.resolve()
    path.relative_to(root)
    manifest = validate_record(
        json.loads(path.read_text("utf-8")), require_success=not allow_partial
    )
    if manifest["command"] != "inject":
        raise ValueError("injection workflow manifest required")
    run_dir = path.parent
    truth_artifact = next(x for x in manifest["outputs"] if x["kind"] == "truth_set")
    truth_record = json.loads((root / truth_artifact["path"]).read_text("utf-8"))
    tier = str(truth_record.get("tier", "A"))
    scenario_elapsed_seconds = []
    from astropy.coordinates import SkyCoord
    from scipy.optimize import linear_sum_assignment

    cells = []
    total_visible = total_matched_raw = total_matched_post = 0
    total_recoverable = total_recovered = false_tracks = total_tracks = pure_tracks = (
        impure_tracks
    ) = ambiguous_tracks = 0
    residuals = []
    normalized_residuals = []
    velocity_errors = []
    direction_errors = []
    censored_appearances = 0
    censored_reasons: dict[str, int] = {}
    unavailable_scenarios = 0
    failed_scenarios = 0

    def assign(rows, detections):
        """One-to-one per-exposure evaluator assignment, inaccessible to detector."""
        matches = []
        exp_indices = sorted({int(r["exposure_index"]) for r in rows})
        for exp_index in exp_indices:
            truth_rows = [r for r in rows if int(r["exposure_index"]) == exp_index]
            candidates = [
                d for d in detections if int(d["exposure_index"]) == exp_index and d["eligible"]
            ]
            if not truth_rows or not candidates:
                continue
            tcoord = SkyCoord(
                [r["ra_deg"] for r in truth_rows], [r["dec_deg"] for r in truth_rows], unit="deg"
            )
            dcoord = SkyCoord(
                [d["ra_deg"] for d in candidates], [d["dec_deg"] for d in candidates], unit="deg"
            )
            distances = tcoord[:, None].separation(dcoord[None, :]).arcsec
            cost = np.full(distances.shape, 1e9, dtype=float)
            for i, truth_row in enumerate(truth_rows):
                for j, det in enumerate(candidates):
                    covariance = np.asarray(det["covariance_east_north_arcsec2"], dtype=float)
                    sigma = float(np.sqrt(max(np.trace(covariance) / 2, 0.0)))
                    radius = min(2.0, max(1.0, 3.0 * np.sqrt(sigma**2 + 0.05**2)))
                    if distances[i, j] <= radius:
                        cost[i, j] = float(distances[i, j])
            ir, ic = linear_sum_assignment(cost)
            for i, j in zip(ir, ic, strict=True):
                if cost[i, j] < 1e9:
                    det = candidates[j]
                    covariance = np.asarray(det["covariance_east_north_arcsec2"], dtype=float)
                    sigma2 = float(np.trace(covariance) / 2 + 0.05**2)
                    matches.append(
                        {
                            "exposure_index": exp_index,
                            "detection_id": det["detection_id"],
                            "separation_arcsec": float(distances[i, j]),
                            "normalized_residual": float(distances[i, j] ** 2 / sigma2),
                            "achieved_measured_snr": float(det["snr"]),
                        }
                    )
        return matches

    results_path = run_dir / "scenarios.jsonl"
    with results_path.open(encoding="utf-8") as result_stream:
        for truth_bundle, result_line in zip(truth_record["scenarios"], result_stream, strict=True):
            result = json.loads(result_line)
            scenario_id = truth_bundle["scenario"]["scenario_id"]
            if result.get("scenario_id") != scenario_id:
                raise ValueError("scenario result order/identity differs from frozen truth")
            scenario_elapsed_seconds.append(_scenario_wall_seconds(result))
            scen = truth_bundle["scenario"]
            if truth_bundle.get("unavailable_reason"):
                unavailable_scenarios += 1
                cells.append(
                    {
                        "scenario_id": scenario_id,
                        "status": "unavailable",
                        "unavailable_reason": truth_bundle["unavailable_reason"],
                        "snr_target": scen["target_snr"],
                        "speed_arcsec_min": scen["speed_arcsec_min"],
                        "available_exposures": scen["available_exposures"],
                        "missing_exposure_index": scen["missing_exposure_index"],
                        "gain_mode": truth_bundle["gain_mode"],
                        "eligible_appearances": 0,
                        "tracklet_count": 0,
                    }
                )
                continue
            scenario_truth = truth_bundle["truth"]
            if result.get("status", "success") != "success":
                failed_scenarios += 1
                cells.append(
                    {
                        "scenario_id": scenario_id,
                        "status": result.get("status", "failed"),
                        "error": result.get("error"),
                        "snr_target": scen["target_snr"],
                        "speed_arcsec_min": scen["speed_arcsec_min"],
                        "available_exposures": scen["available_exposures"],
                        "missing_exposure_index": scen["missing_exposure_index"],
                        "gain_mode": truth_bundle["gain_mode"],
                        "eligible_appearances": 0,
                        "tracklet_count": 0,
                    }
                )
                continue
            detections = result["detections"]
            image_size = int(truth_bundle["image_size_px"])
            all_visible_rows = [row for row in scenario_truth if not row.get("dropped", False)]
            visible_rows = [
                row
                for row in all_visible_rows
                if row.get("eligible_for_detection", True)
                and 20 <= row.get("x", -1) < image_size - 20
                and 20 <= row.get("y", -1) < image_size - 20
            ]
            censored_rows = [row for row in all_visible_rows if row not in visible_rows]
            censored_appearances += len(censored_rows)
            for row in censored_rows:
                reason = row.get("censored_reason") or "outside_frozen_20_pixel_edge_margin"
                censored_reasons[reason] = censored_reasons.get(reason, 0) + 1
            raw_matches = assign(visible_rows, detections)
            stationary_ids = set(result["stationary_detection_ids"])
            post_matches = assign(
                visible_rows, [d for d in detections if d["detection_id"] not in stationary_ids]
            )
            post_ids = {m["detection_id"] for m in post_matches}
            residuals.extend(m["separation_arcsec"] for m in post_matches)
            normalized_residuals.extend(m["normalized_residual"] for m in post_matches)
            recovered_any = [
                t
                for t in result["tracklets"]
                if len(t["member_detection_ids"]) >= 4
                and all(d in post_ids for d in t["member_detection_ids"])
            ]
            recovered = [t for t in recovered_any if t["conflict_group"] is None]
            all_tracklets = result["tracklets"]
            recoverable = len(visible_rows) >= 4
            total_visible += len(visible_rows)
            total_matched_raw += len(raw_matches)
            total_matched_post += len(post_matches)
            total_recoverable += int(recoverable)
            total_recovered += int(bool(recovered))
            total_tracks += len(all_tracklets)
            pure_tracks += len(recovered_any)
            impure_tracks += sum(
                bool(set(t["member_detection_ids"]) & post_ids) and t not in recovered_any
                for t in all_tracklets
            )
            ambiguous_tracks += sum(t["conflict_group"] is not None for t in all_tracklets)
            false_tracks += sum(
                t["conflict_group"] is None and not (set(t["member_detection_ids"]) & post_ids)
                for t in all_tracklets
            )
            truth_velocity = np.asarray(truth_bundle["velocity_east_north_arcsec_min"], dtype=float)
            cell_velocity_errors = []
            cell_direction_errors = []
            for tracklet in recovered:
                measured = np.asarray(tracklet["velocity_east_north_arcsec_min"], dtype=float)
                delta_v = measured - truth_velocity
                cell_velocity_errors.append(float(np.linalg.norm(delta_v)))
                velocity_errors.append(float(np.linalg.norm(delta_v)))
                if np.linalg.norm(measured) > 0 and np.linalg.norm(truth_velocity) > 0:
                    measured_angle = np.degrees(np.arctan2(measured[0], measured[1])) % 360
                    truth_angle = np.degrees(np.arctan2(truth_velocity[0], truth_velocity[1])) % 360
                    error_angle = abs((measured_angle - truth_angle + 180) % 360 - 180)
                    cell_direction_errors.append(float(error_angle))
                    direction_errors.append(float(error_angle))
            cells.append(
                {
                    "scenario_id": scenario_id,
                    "status": "measured",
                    "snr_target": scen["target_snr"],
                    "speed_arcsec_min": scen["speed_arcsec_min"],
                    "direction_deg_east_of_north": scen["direction_deg_east_of_north"],
                    "fractional_position_xy": scen["start_fraction_xy"],
                    "available_exposures": scen["available_exposures"],
                    "missing_exposure_index": scen["missing_exposure_index"],
                    "gain_mode": truth_bundle["gain_mode"],
                    **_gain_summary_fields(truth_bundle),
                    "requested_pre_render_target_snr": scen["target_snr"],
                    "total_non_dropped_appearances": len(all_visible_rows),
                    "visible_appearances": len(visible_rows),
                    "censored_appearances": len(censored_rows),
                    "censored_reasons": {
                        row.get("censored_reason") or "outside_frozen_20_pixel_edge_margin": sum(
                            (item.get("censored_reason") or "outside_frozen_20_pixel_edge_margin")
                            == (row.get("censored_reason") or "outside_frozen_20_pixel_edge_margin")
                            for item in censored_rows
                        )
                        for row in censored_rows
                    },
                    "matched_raw_appearances": len(raw_matches),
                    "matched_post_suppression_appearances": len(post_matches),
                    "achieved_measured_snr": [x["achieved_measured_snr"] for x in post_matches],
                    "detection_completeness_raw": len(raw_matches) / len(visible_rows)
                    if visible_rows
                    else None,
                    "detection_completeness_post_suppression": len(post_matches) / len(visible_rows)
                    if visible_rows
                    else None,
                    "recoverable_object": recoverable,
                    "recovered_tracklet": bool(recovered),
                    "tracklet_count": len(all_tracklets),
                    "analyzed_exposures": int(result["exposure_count"]),
                    "pure_tracklets": len(recovered_any),
                    "impure_tracklets": sum(
                        bool(set(t["member_detection_ids"]) & post_ids) and t not in recovered_any
                        for t in all_tracklets
                    ),
                    "ambiguous_tracklets": sum(
                        t["conflict_group"] is not None for t in all_tracklets
                    ),
                    "duplicate_recovered_tracklets": max(
                        0, len(recovered_any) - int(bool(recovered_any))
                    ),
                    "false_unambiguous_tracklets": sum(
                        t["conflict_group"] is None
                        and not (set(t["member_detection_ids"]) & post_ids)
                        for t in all_tracklets
                    ),
                    "matched_astrometric_residuals_arcsec": [
                        x["separation_arcsec"] for x in post_matches
                    ],
                    "normalized_astrometric_residual_chi2": [
                        x["normalized_residual"] for x in post_matches
                    ],
                    "velocity_error_arcsec_min": cell_velocity_errors,
                    "direction_error_deg": cell_direction_errors,
                }
            )
    control = json.loads((run_dir / "no-injection-control.json").read_text("utf-8"))
    total_exposures = sum(
        int(x.get("analyzed_exposures", x.get("available_exposures", 0)))
        for x in cells
        if x.get("status") == "measured"
    )
    from indoria.experiments.evaluate import wilson_interval

    det_interval = wilson_interval(total_matched_post, total_visible)
    raw_interval = wilson_interval(total_matched_raw, total_visible)
    track_interval = wilson_interval(total_recovered, total_recoverable)
    purity_interval = wilson_interval(pure_tracks, total_tracks)
    control_tracks = len(control["tracklets"])
    if tier == "A":
        unmatched_tracklet_metrics = {
            "false_tracklets_per_exposure": false_tracks / total_exposures
            if total_exposures
            else None,
            "false_tracklets_per_field_sequence": false_tracks,
            "noise_control_false_tracklets": control_tracks,
            "noise_control_false_tracklets_per_exposure": control_tracks / 6,
        }
        unmatched_tracklet_denominator = {"false_unambiguous_tracklets": false_tracks}
        control_metrics = {"noise_control_false_tracklets": control_tracks}
    else:
        unmatched_tracklet_metrics = {
            "unmatched_tracklets_to_injected_object": false_tracks,
            "unmatched_tracklets_to_injected_object_per_exposure": (
                false_tracks / total_exposures if total_exposures else None
            ),
        }
        unmatched_tracklet_denominator = {"unmatched_tracklets_to_injected_object": false_tracks}
        control_metrics = {
            "unmodified_background_tracklet_count": control_tracks,
            "interpretation": "unclassified real-background candidates, not a false-tracklet count",
        }
    return {
        "schema_name": "phase02_metrics",
        "schema_version": 1,
        "tier": tier,
        "scenario_count": len(cells),
        "target_scenario_count": _target_scenario_count(truth_record),
        "gain_stratified": {
            mode: {
                "scenario_count": sum(cell.get("gain_mode") == mode for cell in cells),
                "eligible_appearances": sum(
                    cell.get("visible_appearances", 0)
                    for cell in cells
                    if cell.get("gain_mode") == mode
                ),
                "matched_appearances": sum(
                    cell.get("matched_post_suppression_appearances", 0)
                    for cell in cells
                    if cell.get("gain_mode") == mode
                ),
            }
            for mode in sorted({str(cell.get("gain_mode")) for cell in cells})
        },
        "denominators": {
            "rendered_objects": len(cells),
            "measured_scenarios": len(cells) - unavailable_scenarios - failed_scenarios,
            "unavailable_scenarios": unavailable_scenarios,
            "failed_scenarios": failed_scenarios,
            "total_non_dropped_appearances": sum(
                x.get("total_non_dropped_appearances", 0) for x in cells
            ),
            "censored_appearances": censored_appearances,
            "eligible_appearances": total_visible,
            "visible_appearances": total_visible,
            "matched_raw_appearances": total_matched_raw,
            "matched_post_suppression_appearances": total_matched_post,
            "recoverable_objects": total_recoverable,
            "recovered_objects": total_recovered,
            "tracklets": total_tracks,
            "pure_tracklets": pure_tracks,
            "impure_tracklets": impure_tracks,
            "ambiguous_tracklets": ambiguous_tracks,
            **unmatched_tracklet_denominator,
            "analyzed_exposures": total_exposures,
        },
        "metrics": {
            "detection_completeness_raw": total_matched_raw / total_visible
            if total_visible
            else None,
            "detection_completeness_raw_wilson95": raw_interval,
            "detection_completeness_post_suppression": total_matched_post / total_visible
            if total_visible
            else None,
            "detection_completeness_post_suppression_wilson95": det_interval,
            "tracklet_recovery_conditional": total_recovered / total_recoverable
            if total_recoverable
            else None,
            "tracklet_recovery_conditional_wilson95": track_interval,
            "tracklet_recovery_unconditional": total_recovered / len(cells) if cells else None,
            "tracklet_purity": pure_tracks / total_tracks if total_tracks else None,
            "tracklet_purity_wilson95": purity_interval,
            "unmatched_tracklets_to_injected_object": false_tracks,
            **unmatched_tracklet_metrics,
            "astrometric_residual_rms_arcsec": float(np.sqrt(np.mean(np.square(residuals))))
            if residuals
            else None,
            "astrometric_residual_median_arcsec": float(np.median(residuals))
            if residuals
            else None,
            "astrometric_residual_p95_arcsec": float(np.quantile(residuals, 0.95))
            if residuals
            else None,
            "normalized_residual_chi2_median": float(np.median(normalized_residuals))
            if normalized_residuals
            else None,
            "normalized_residual_fraction_within_chi2_2_68": float(
                np.mean(np.asarray(normalized_residuals) <= 2.30)
            )
            if normalized_residuals
            else None,
            "normalized_residual_fraction_within_chi2_2_95": float(
                np.mean(np.asarray(normalized_residuals) <= 5.99)
            )
            if normalized_residuals
            else None,
            "velocity_error_median_arcsec_min": float(np.median(velocity_errors))
            if velocity_errors
            else None,
            "velocity_error_p95_arcsec_min": float(np.quantile(velocity_errors, 0.95))
            if velocity_errors
            else None,
            "direction_error_median_deg": float(np.median(direction_errors))
            if direction_errors
            else None,
            **control_metrics,
        },
        "censoring": {
            "appearance_count": censored_appearances,
            "reasons": censored_reasons,
            "unavailable_scenario_count": unavailable_scenarios,
            "failed_scenario_count": failed_scenarios,
        },
        "cells": cells,
        "control_tracklet_count": control_tracks,
        "control_tracklet_interpretation": (
            "synthetic-background noise control"
            if tier == "A"
            else "unclassified real-background tracklets; not false-object evidence"
        ),
        "timing": {
            "total_wall_seconds": sum(scenario_elapsed_seconds),
            "median_scenario_seconds": float(np.median(scenario_elapsed_seconds))
            if scenario_elapsed_seconds
            else None,
            "scenario_timings_count": len(scenario_elapsed_seconds),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "limitations": (
            [
                "Tier A is a synthetic engineering baseline; not a public-sky accuracy claim",
                "flux gain is synthetic input, not a calibrated ZTF parameter",
            ]
            if tier == "A"
            else [
                "unmatched-to-injection real-background tracklets may be real sources and are not false-object claims",
                "Tier B does not identify unmodified real tracklets",
                "gain-stratified SNR interpretation is limited by each recorded gain mode",
            ]
        ),
    }
