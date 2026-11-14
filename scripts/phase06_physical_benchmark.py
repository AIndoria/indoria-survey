#!/usr/bin/env python3
"""Run the frozen synthetic Package-0 physical-refit benchmark offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from astropy.time import Time, TimeDelta

from indoria.phase06.ephemeris import AU_KM, open_dynamics_assets
from indoria.phase06.physical import (
    ARCSEC_RAD,
    AstrometryBatch,
    PhysicalState,
    _chart_seed_parameters,
    _rhs_factory,
    build_attributable,
    fit_initial_range_cell,
    fit_stage1_seed,
    predict_observation,
    propagate,
    propagate_sigma_point_envelope,
    seed_state,
    stage1_mode_state_covariance,
    validate_analytic_state_jacobian,
    validate_stage1_refit_jacobian,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "tests/fixtures/phase06/physical-benchmark-inputs-v1.json"
ASSET_MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def _freeze_socket_api() -> None:
    def denied(*_args, **_kwargs):
        raise RuntimeError("network access disabled by physical benchmark")

    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.create_connection = denied
    socket.getaddrinfo = denied


def _normalized(vector: list[float]) -> np.ndarray:
    result = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(result))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("invalid frozen synthetic direction")
    return result / norm


def _synthetic_truth_state(regime: str, settings: dict, t0: Time, assets) -> PhysicalState:
    """Generator-only hidden state; returned only to synthetic image/measurement creation."""
    tdb = assets.tdb_from_tai(t0)
    if regime == "main_belt_like":
        sun_position, sun_velocity = assets.body_state(10, tdb)
        radial = _normalized(settings["heliocentric_radial_unit"])
        transverse = np.cross(np.asarray([0.0, 0.0, 1.0]), radial)
        transverse /= np.linalg.norm(transverse)
        radius = float(settings["heliocentric_radius_au"]) * AU_KM
        speed = math.sqrt(assets.gm_km3_s2[10] / radius)
        return PhysicalState(
            sun_position + radius * radial,
            sun_velocity + speed * transverse,
            tdb,
        )

    observer_position, observer_velocity, _ = assets.observer_state(t0)
    direction = _normalized(settings["icrs_direction_unit"])
    transverse = np.cross(np.asarray([0.0, 0.0, 1.0]), direction)
    transverse /= np.linalg.norm(transverse)
    radius = float(settings["topocentric_range_au_at_t0"]) * AU_KM
    velocity = (
        observer_velocity
        + float(settings["relative_radial_speed_km_s"]) * direction
        + float(settings["relative_transverse_speed_km_s"]) * transverse
    )
    return PhysicalState(observer_position + radius * direction, velocity, tdb)


def _make_batch(regime: str, settings: dict, config: dict, assets, config_sha: str):
    t0 = Time(config["t0_tai"], scale="tai")
    offsets = (
        config["original_exposure_offsets_seconds"] + config["stage1_exposure_offsets_seconds"]
    )
    epochs = tuple(t0 + TimeDelta(float(offset), format="sec") for offset in offsets)
    generator_truth = _synthetic_truth_state(regime, settings, t0, assets)
    propagation = propagate(
        generator_truth,
        tuple(assets.tdb_from_tai(epoch) for epoch in epochs),
        assets,
    )
    ra: list[float] = []
    dec: list[float] = []
    for epoch in epochs:
        observer, _, _ = assets.observer_state(epoch)
        predicted = predict_observation(propagation, epoch, observer, assets)
        ra.append(predicted.ra_rad)
        dec.append(predicted.dec_rad)
    names = tuple(f"synthetic:{regime}:exposure:{index:02d}" for index in range(len(epochs)))
    covariance = (
        np.eye(2 * len(epochs), dtype=np.float64) * float(config["astrometry_sigma_arcsec"]) ** 2
    )
    visible_batch = AstrometryBatch(
        tai_epochs=epochs,
        ra_rad=np.asarray(ra),
        dec_rad=np.asarray(dec),
        covariance_arcsec2=covariance,
        exposure_ids=names,
        parent_sha256=config_sha,
        original_exposure_ids=names[:4],
    )
    visible_original = AstrometryBatch(
        tai_epochs=epochs[:4],
        ra_rad=np.asarray(ra[:4]),
        dec_rad=np.asarray(dec[:4]),
        covariance_arcsec2=covariance[:8, :8],
        exposure_ids=names[:4],
        parent_sha256=config_sha,
        original_exposure_ids=names[:4],
    )
    # The hidden injection state is intentionally dropped before every fit/search call.
    del generator_truth, propagation
    return t0, visible_original, visible_batch


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def _fit_summary(rows: list[dict]) -> dict:
    counts = Counter(row["status"] for row in rows)
    failure_counts = Counter(row["failure"] for row in rows if row["failure"])
    costs = [float(row["cpu_seconds"]) for row in rows]
    iterations = [int(row["attempted_steps"]) for row in rows]
    rhs = [int(row["rhs_calls"]) for row in rows]
    by_iteration: dict[str, dict] = {}
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["attempted_steps"])].append(float(row["cpu_seconds"]))
    for steps, values in sorted(grouped.items()):
        by_iteration[str(steps)] = {
            "count": len(values),
            "p50_cpu_seconds": _percentile(values, 0.50),
            "p95_cpu_seconds": _percentile(values, 0.95),
            "p99_cpu_seconds": _percentile(values, 0.99),
        }
    p95_steps = math.ceil(np.quantile(iterations, 0.95)) if iterations else 0
    same_steps = grouped.get(p95_steps, [])
    return {
        "count": len(rows),
        "statuses": dict(sorted(counts.items())),
        "failures": dict(sorted(failure_counts.items())),
        "attempted_steps": {
            "p50": _percentile([float(value) for value in iterations], 0.50),
            "p95": p95_steps,
            "p99": _percentile([float(value) for value in iterations], 0.99),
        },
        "cpu_seconds": {
            "sum": float(sum(costs)),
            "p50": _percentile(costs, 0.50),
            "p95": _percentile(costs, 0.95),
            "p99": _percentile(costs, 0.99),
            "p95_iteration_bucket_cost_p95": _percentile(same_steps, 0.95),
        },
        "rhs_calls": {
            "sum": int(sum(rhs)),
            "p50": _percentile([float(x) for x in rhs], 0.50),
            "p95": _percentile([float(x) for x in rhs], 0.95),
        },
        "cost_by_attempted_steps": by_iteration,
    }


def _timed_ephemeris_primitives(assets, state: PhysicalState, tdb: Time) -> dict:
    bodies = (1, 2, 4, 5, 6, 7, 8, 10, 301, 399)
    repetitions = 1000
    start = time.process_time()
    for _ in range(repetitions):
        for body in bodies:
            assets.direct_body_state(body, tdb)
    direct_cpu = time.process_time() - start
    start = time.process_time()
    for _ in range(repetitions):
        for body in bodies:
            assets.body_state(body, tdb)
    cached_cpu = time.process_time() - start
    rhs, _ = _rhs_factory(assets, state.epoch_tdb)
    y0 = np.concatenate(
        [
            state.position_barycentric_km / AU_KM,
            state.velocity_barycentric_km_s / 30.0,
            np.eye(6).ravel(),
        ]
    )
    rhs_repetitions = 1000
    start = time.process_time()
    for index in range(rhs_repetitions):
        rhs(float(index), y0)
    stm_rhs_cpu = time.process_time() - start
    return {
        "body_evaluation_repetitions": repetitions,
        "bodies_per_repetition": len(bodies),
        "direct_jplephem_cpu_seconds": direct_cpu,
        "cached_chebyshev_cpu_seconds": cached_cpu,
        "cache_speedup": direct_cpu / cached_cpu if cached_cpu else None,
        "cached_stm_rhs_repetitions": rhs_repetitions,
        "cached_stm_rhs_cpu_seconds": stm_rhs_cpu,
        "cached_stm_rhs_count": rhs_repetitions,
    }


def _grid_indices(count: int, n: int) -> list[int]:
    return sorted({int(value) for value in np.rint(np.linspace(0, count - 1, n))})


def run(output_root: Path) -> dict:
    _freeze_socket_api()
    config_bytes = CONFIG_PATH.read_bytes()
    config = json.loads(config_bytes)
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    if _sha256(ASSET_MANIFEST) != config["asset_manifest_sha256"]:
        raise RuntimeError("frozen dynamics-asset manifest hash mismatch")
    output_root.mkdir(parents=True, exist_ok=True)
    assets = open_dynamics_assets(ASSET_MANIFEST, ROOT)
    t0 = Time(config["t0_tai"], scale="tai")
    regimes = config["synthetic_regimes"]
    scenario_data = {
        name: _make_batch(name, settings, config, assets, config_sha)
        for name, settings in regimes.items()
    }

    # The state/seed Jacobian validation geometries are fixed to measured
    # synthetic inputs and fixed grid seeds, never to generator-only truth.
    rank_validation = {}
    grid_validation_count = int(config["initial_grid"]["count"])
    rr_grid_validation = np.linspace(
        config["initial_grid"]["range_rate_min_km_s"],
        config["initial_grid"]["range_rate_max_km_s"],
        grid_validation_count,
    )
    r_grid_validation = np.geomspace(
        config["initial_grid"]["range_min_au"],
        config["initial_grid"]["range_max_au"],
        grid_validation_count,
    )
    validation_range = float(r_grid_validation[64])
    validation_rate = float(rr_grid_validation[64])
    floors = []
    for name, (_t0, original, _full) in scenario_data.items():
        attributable = build_attributable(original, assets)
        representative_seed = seed_state(attributable, validation_range, validation_rate, assets)
        reception = tuple(original.tai_epochs)
        state_check = validate_analytic_state_jacobian(representative_seed, reception, assets)
        full_batch = _full
        stage1_check = validate_stage1_refit_jacobian(full_batch, representative_seed, assets)
        floor = max(
            float(state_check["relative_spectral_error_floor"]),
            float(stage1_check["relative_spectral_error_floor"]),
        )
        floors.append(floor)
        rank_validation[name] = {
            "state_transition_jacobian": state_check,
            "stage1_parameter_jacobian": stage1_check,
            "conservative_relative_error_floor": floor,
            "rank_cutoff_minimum": floor * 1000.0,
        }
    relative_rank_cutoff = max(floors) * 1000.0
    rank_validation["frozen_campaign_threshold"] = {
        "rule": "max validated conservative floor across all predeclared synthetic strata times 1000",
        "relative_rank_cutoff": relative_rank_cutoff,
    }

    summary = {
        "schema_name": "phase06_physical_benchmark_result",
        "schema_version": 1,
        "benchmark_config_sha256": config_sha,
        "asset_manifest_sha256": assets.manifest_sha256,
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": sys.version,
        "platform": platform.platform(),
        "dependency_versions": {
            "numpy": np.__version__,
            "jplephem": __import__("jplephem").__version__,
        },
        "network_socket_api": "monkeypatched to fail closed; execution additionally required an isolated network namespace",
        "synthetic_truth_firewall": "generator state discarded before fitter calls; fitter inputs are AstrometryBatch and fixed grid seeds only",
        "grid_order": "range-major, then range-rate index",
        "rank_validation": rank_validation,
        "relative_rank_cutoff": relative_rank_cutoff,
        "ephemeris_primitives": {},
        "initial_grids": {},
        "stage1_seed_benchmark": {},
        "prediction_envelopes": {},
        "projection": {},
    }

    first_name = next(iter(scenario_data))
    first_t0, first_original, _ = scenario_data[first_name]
    representative_attr = build_attributable(first_original, assets)
    representative_seed = seed_state(representative_attr, validation_range, validation_rate, assets)
    summary["ephemeris_primitives"] = _timed_ephemeris_primitives(
        assets, representative_seed, assets.tdb_from_tai(first_t0)
    )

    fine_grid_count = int(config["fine_seed_benchmark"]["grid_count"])
    fine_ranges = np.geomspace(
        config["fine_seed_benchmark"]["range_min_au"],
        config["fine_seed_benchmark"]["range_max_au"],
        fine_grid_count,
    )
    fine_rates = np.linspace(
        config["fine_seed_benchmark"]["range_rate_min_km_s"],
        config["fine_seed_benchmark"]["range_rate_max_km_s"],
        fine_grid_count,
    )
    fine_index_lists = {
        name: (
            _grid_indices(fine_grid_count, int(sample["range_index_count"])),
            _grid_indices(fine_grid_count, int(sample["range_rate_index_count"])),
        )
        for name, sample in config["fine_seed_benchmark"]["sample_counts"].items()
    }

    with (output_root / "initial-grid-cells.ndjson").open("w", encoding="utf-8") as grid_stream:
        for name, (_scenario_t0, original, _full) in scenario_data.items():
            attr = build_attributable(original, assets)
            ranges = np.geomspace(
                config["initial_grid"]["range_min_au"],
                config["initial_grid"]["range_max_au"],
                grid_validation_count,
            )
            rates = np.linspace(
                config["initial_grid"]["range_rate_min_km_s"],
                config["initial_grid"]["range_rate_max_km_s"],
                grid_validation_count,
            )
            rows: list[dict] = []
            fits = []
            elapsed_rows = []
            for range_index, range_au in enumerate(ranges):
                row_start = time.monotonic()
                for rate_index, rate in enumerate(rates):
                    cpu_start = time.process_time()
                    fit = fit_initial_range_cell(
                        original,
                        attr,
                        float(range_au),
                        float(rate),
                        assets,
                        relative_rank_cutoff=relative_rank_cutoff,
                    )
                    cpu_seconds = time.process_time() - cpu_start
                    row = {
                        "regime": name,
                        "range_index": range_index,
                        "range_rate_index": rate_index,
                        "range_au": float(range_au),
                        "range_rate_km_s": float(rate),
                        "status": fit.status,
                        "failure": fit.failure,
                        "chi2": fit.chi2,
                        "rank": fit.rank,
                        "attempted_steps": fit.attempted_steps,
                        "accepted_steps": fit.accepted_steps,
                        "rhs_calls": fit.rhs_calls,
                        "integrations": fit.integrations,
                        "light_time_iterations": fit.light_time_iterations,
                        "cpu_seconds": cpu_seconds,
                    }
                    rows.append(row)
                    fits.append(fit)
                    grid_stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
                grid_stream.flush()
                row_elapsed = time.monotonic() - row_start
                elapsed_rows.append(row_elapsed)
                if row_elapsed > float(
                    config["resource_contract"]["per_grid_row_wall_cap_seconds"]
                ):
                    raise RuntimeError(
                        f"grid row exceeded frozen 20-minute job cap:{name}:{range_index}"
                    )
            admissible_chi2 = [
                fit.chi2
                for fit in fits
                if fit.state is not None
                and fit.chi2 is not None
                and fit.failure
                not in ("inside_earth_hill_radius_at_e0", "unbound_heliocentric_energy_at_e0")
            ]
            chi2_min = min(admissible_chi2) if admissible_chi2 else None
            supported = [
                (index, fit)
                for index, fit in enumerate(fits)
                if fit.status == "supported"
                and fit.chi2 is not None
                and chi2_min is not None
                and fit.chi2 - chi2_min <= 11.83
            ]
            summary["initial_grids"][name] = {
                "expected_cells": grid_validation_count**2,
                "attempted_cells": len(rows),
                "chi2_min_physically_admissible_before_residual_cuts": chi2_min,
                "selected_mode_count_after_frozen_delta_chi2": len(supported),
                "fit_metrics": _fit_summary(rows),
                "range_row_wall_seconds": {
                    "p50": _percentile(elapsed_rows, 0.50),
                    "p95": _percentile(elapsed_rows, 0.95),
                    "maximum": max(elapsed_rows) if elapsed_rows else None,
                },
                "records_for_envelope_mode_candidates": [
                    index
                    for index, _ in sorted(supported, key=lambda pair: (pair[1].chi2, pair[0]))[:8]
                ],
            }

    stage1_rows: dict[str, list[dict]] = {}
    stage1_records: dict[str, list] = {}
    stage1_stream_path = output_root / "stage1-seed-results.ndjson"
    with stage1_stream_path.open("w", encoding="utf-8") as stage_stream:
        for name, (_scenario_t0, original, full) in scenario_data.items():
            attr = build_attributable(original, assets)
            range_indices, rate_indices = fine_index_lists[name]
            rows = []
            records = []
            for range_index in range_indices:
                for rate_index in rate_indices:
                    rho = float(fine_ranges[range_index])
                    rate = float(fine_rates[rate_index])
                    seed = seed_state(attr, rho, rate, assets)
                    cpu_start = time.process_time()
                    fit = fit_stage1_seed(
                        full,
                        seed,
                        assets,
                        relative_rank_cutoff=relative_rank_cutoff,
                    )
                    cpu_seconds = time.process_time() - cpu_start
                    row = {
                        "regime": name,
                        "range_index": range_index,
                        "range_rate_index": rate_index,
                        "range_au": rho,
                        "range_rate_km_s": rate,
                        "status": fit.status,
                        "failure": fit.failure,
                        "chi2": fit.chi2,
                        "rank": fit.rank,
                        "attempted_steps": fit.attempted_steps,
                        "accepted_steps": fit.accepted_steps,
                        "rhs_calls": fit.rhs_calls,
                        "integrations": fit.integrations,
                        "light_time_iterations": fit.light_time_iterations,
                        "cpu_seconds": cpu_seconds,
                    }
                    rows.append(row)
                    records.append((range_index, rate_index, rho, rate, seed, fit))
                    stage_stream.write(
                        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                    )
                stage_stream.flush()
            stage1_rows[name] = rows
            stage1_records[name] = records
            summary["stage1_seed_benchmark"][name] = {
                "predeclared_seed_count": len(rows),
                "expected_seed_count": int(
                    config["fine_seed_benchmark"]["sample_counts"][name]["total"]
                ),
                "seed_index_sha256": hashlib.sha256(
                    json.dumps(
                        [(row["range_index"], row["range_rate_index"]) for row in rows],
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
                "fit_metrics": _fit_summary(rows),
            }

    hourly_epochs = tuple(t0 + TimeDelta(hour * 3600.0, format="sec") for hour in range(-48, 49))
    envelope_metrics: dict[str, dict] = {}
    envelope_modes: list[tuple[str, PhysicalState, np.ndarray, str]] = []
    for name, records in stage1_records.items():
        attr = build_attributable(scenario_data[name][1], assets)
        scales = np.asarray(
            [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0]
        )
        supported_records = [
            item
            for item in records
            if item[-1].status == "supported" and item[-1].covariance is not None
        ]
        for ordinal, (ri, rri, rho, rate, seed, fit) in enumerate(supported_records[:8]):
            parameters0 = _chart_seed_parameters(seed, attr, assets)
            parameters = parameters0 + fit.parameters_scaled * scales
            state, cov = stage1_mode_state_covariance(attr, parameters, fit.covariance, assets)
            envelope_modes.append((name, state, cov, f"{name}:{ri}:{rri}:{ordinal}"))
        envelope_metrics[name] = {
            "supported_modes_available": len(supported_records),
            "modes_retained_for_timing": min(8, len(supported_records)),
        }

    for count in (1, 8):
        selected = envelope_modes[:count]
        if len(selected) < count and envelope_modes:
            selected = selected + [
                envelope_modes[index % len(envelope_modes)]
                for index in range(count - len(selected))
            ]
        if not selected:
            summary["prediction_envelopes"][str(count)] = {
                "status": "no_supported_synthetic_stage1_mode",
                "requested_modes": count,
            }
            continue
        start_cpu = time.process_time()
        start_wall = time.monotonic()
        work_records = []
        for regime, state, covariance, mode_id in selected:
            work = propagate_sigma_point_envelope(
                state,
                covariance,
                hourly_epochs,
                assets,
                numerical_tolerance_arcsec=float(
                    config["envelope_benchmark"]["nonlinear_tolerance_arcsec"]
                ),
            )
            work_records.append(
                {
                    "regime": regime,
                    "mode_id": mode_id,
                    "status": work.status,
                    "rhs_calls": work.rhs_calls,
                    "integrations": work.integrations,
                    "light_time_iterations": work.light_time_iterations,
                    "sigma_point_count": work.sigma_point_count,
                    "hourly_sample_count": len(work.samples),
                    "maximum_outward_scale": max(item.outward_scale for item in work.samples),
                    "containment_claim": work.containment_claim,
                }
            )
        summary["prediction_envelopes"][str(count)] = {
            "requested_modes": count,
            "actual_mode_evaluations": len(selected),
            "cpu_seconds": time.process_time() - start_cpu,
            "wall_seconds": time.monotonic() - start_wall,
            "work": work_records,
            "grid_discreteness_and_mode_union": "additional 97-sample comparisons charged in projection using measured per-mode angular propagation cost; no continuous containment claim",
            "stage2_recomputation": "projection charges a second full evaluation of the selected mode population",
        }

    # Conservative measured-p95 projection; use the worst observed synthetic
    # stratum for each fit family, not a favorable weighted mean.
    initial_p95 = max(
        float(
            summary["initial_grids"][name]["fit_metrics"]["cpu_seconds"][
                "p95_iteration_bucket_cost_p95"
            ]
            or 0.0
        )
        for name in summary["initial_grids"]
    )
    stage1_p95 = max(
        float(
            summary["stage1_seed_benchmark"][name]["fit_metrics"]["cpu_seconds"][
                "p95_iteration_bucket_cost_p95"
            ]
            or 0.0
        )
        for name in summary["stage1_seed_benchmark"]
    )
    envelope_1 = summary["prediction_envelopes"].get("1", {})
    envelope_8 = summary["prediction_envelopes"].get("8", {})
    per_mode_envelope = max(
        float(envelope_1.get("cpu_seconds", 0.0)),
        float(envelope_8.get("cpu_seconds", 0.0))
        / max(1, int(envelope_8.get("actual_mode_evaluations", 1))),
    )
    supported_count = max(
        [
            int(value.get("selected_mode_count_after_frozen_delta_chi2", 0))
            for value in summary["initial_grids"].values()
        ]
        + [1]
    )
    envelope_total = 2 * supported_count * per_mode_envelope
    monte_carlo = int(config["validation_projection"]["covariance_monte_carlo_realizations"])
    control_count = int(config["validation_projection"]["known_object_control_count"])
    input_fit_validations = sum(
        float(summary["initial_grids"][name]["fit_metrics"]["cpu_seconds"]["p95"] or 0.0)
        for name in summary["initial_grids"]
    ) + sum(
        float(summary["stage1_seed_benchmark"][name]["fit_metrics"]["cpu_seconds"]["p95"] or 0.0)
        for name in summary["stage1_seed_benchmark"]
    )
    fitted_cost = 81_920 * initial_p95 + 131_072 * stage1_p95
    validation_cost = monte_carlo * stage1_p95 + control_count * initial_p95 + input_fit_validations
    nonfit_cost = envelope_total + float(
        summary["ephemeris_primitives"]["cached_stm_rhs_cpu_seconds"]
    )
    total_p95 = fitted_cost + validation_cost + nonfit_cost
    ceiling_cost = (
        81_920
        * max(
            float(summary["initial_grids"][name]["fit_metrics"]["cpu_seconds"]["p99"] or 0.0)
            for name in summary["initial_grids"]
        )
        + 131_072
        * max(
            float(
                summary["stage1_seed_benchmark"][name]["fit_metrics"]["cpu_seconds"]["p99"] or 0.0
            )
            for name in summary["stage1_seed_benchmark"]
        )
        + validation_cost
        + nonfit_cost
    )
    summary["projection"] = {
        "initial_fit_count": 81_920,
        "stage1_fit_count": 131_072,
        "measured_worst_stratum_initial_p95_cost_seconds": initial_p95,
        "measured_worst_stratum_stage1_p95_cost_seconds": stage1_p95,
        "measured_synthetic_supported_mode_count": supported_count,
        "per_mode_full_97_epoch_13_point_envelope_seconds": per_mode_envelope,
        "initial_plus_stage2_envelope_cost_seconds": envelope_total,
        "monte_carlo_validation_realizations": monte_carlo,
        "known_control_count": control_count,
        "fit_workload_p95_cpu_seconds": fitted_cost,
        "validation_p95_cpu_seconds": validation_cost,
        "nonfit_p95_cpu_seconds": nonfit_cost,
        "projected_total_p95_cpu_seconds": total_p95,
        "projected_total_p95_cpu_hours": total_p95 / 3600.0,
        "projected_25_attempt_worst_case_cpu_seconds": ceiling_cost,
        "projected_25_attempt_worst_case_cpu_hours": ceiling_cost / 3600.0,
        "p95_gate_seconds": 3 * 3600,
        "gate": "PASS" if total_p95 <= 3 * 3600 else "HOLD",
        "projection_method": "worst synthetic-stratum measured fit p95 at p95 attempted-iteration bucket; no weighted-average credit; complete covariance/MC/control and two envelope passes charged",
        "limitations": [
            "The full 256x256 fine grid is not run at this checkpoint; 4096 Stage-I throughput seeds are a frozen measurement sample only.",
            "The reported envelope helper checks 13 sigma points hourly but does not certify continuous or between-hour containment; the full Package-0 implementation must add its validated bounds before acceptance.",
            "The p99 fit bucket is a disclosed sensitivity proxy for the separate 25-attempt ceiling, not a direct 25-attempt run for every seed.",
        ],
    }

    for path_key, path in (
        ("initial_grid_ndjson_sha256", output_root / "initial-grid-cells.ndjson"),
        ("stage1_ndjson_sha256", stage1_stream_path),
    ):
        summary[path_key] = _sha256(path)
        summary[path_key.replace("sha256", "bytes")] = path.stat().st_size
    summary["exit_status"] = "completed"
    summary_path = output_root / "physical-benchmark-summary.json"
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return summary


def preflight() -> dict:
    _freeze_socket_api()
    config = json.loads(CONFIG_PATH.read_bytes())
    if _sha256(ASSET_MANIFEST) != config["asset_manifest_sha256"]:
        raise RuntimeError("frozen dynamics-asset manifest hash mismatch")
    assets = open_dynamics_assets(ASSET_MANIFEST, ROOT)
    name = next(iter(config["synthetic_regimes"]))
    _t0, original, full = _make_batch(
        name,
        config["synthetic_regimes"][name],
        config,
        assets,
        hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
    )
    return {
        "status": "preflight_passed",
        "config_sha256": _sha256(CONFIG_PATH),
        "asset_manifest_sha256": assets.manifest_sha256,
        "original_measurements": len(original.tai_epochs),
        "two_night_measurements": len(full.tai_epochs),
        "network_policy": "socket API blocked; run through bwrap --unshare-net for kernel namespace isolation",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", nargs="?")
    parser.add_argument("--preflight", action="store_true")
    arguments = parser.parse_args()
    if arguments.preflight:
        print(json.dumps(preflight(), sort_keys=True))
    elif arguments.output_root:
        result = run(Path(arguments.output_root))
        summary_path = Path(arguments.output_root) / "physical-benchmark-summary.json"
        print(
            json.dumps(
                {
                    "gate": result["projection"]["gate"],
                    "summary": str(summary_path),
                    "summary_sha256": _sha256(summary_path),
                    "initial_grid_sha256": result["initial_grid_ndjson_sha256"],
                    "stage1_sha256": result["stage1_ndjson_sha256"],
                }
            )
        )
    else:
        parser.error("provide OUTPUT_ROOT or --preflight")
