#!/usr/bin/env python3
"""Authorized bounded Phase-06 batched numerical microbenchmark."""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.time import Time, TimeDelta

from indoria.phase06 import compiled as _compiled
from indoria.phase06 import compiled_selftest as _selftest
from indoria.phase06 import envelope as _envelope
from indoria.phase06 import envelope_validation as _envelope_validation
from indoria.phase06.batched import (
    BODY_FORCE_ORDER,
    _rhs_batch,
    coefficient_identity,
    integrate_batched,
)
from indoria.phase06.batched_fit import (
    _normalize_sensitivity,
    _predict_batch,
    fit_initial_range_row,
    fit_stage1_batch,
)
from indoria.phase06.ephemeris import (
    AU_KM,
    C_KM_S,
    open_dynamics_assets,
    validate_testpo,
)
from indoria.phase06.physical import (
    ARCSEC_RAD,
    AstrometryBatch,
    PhysicalState,
    _chart_seed_parameters,
    _evaluate_initial_parameters,
    _evaluate_stage1_parameters,
    _physical_derivative,
    _projected_stage1_gradient,
    _state_from_stage1_parameters,
    _validate_batch,
    _whitened_measurements,
    build_attributable,
    chart_state_and_jacobian,
    earth_hill_and_energy,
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
CONFIG_PATH = ROOT / "tests/fixtures/phase06/physical-batched-microbenchmark-inputs-v1.json"
ASSET_MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"
PREVIOUS_HELPERS = ROOT / "scripts/phase06_physical_benchmark.py"
_PREFLIGHT_STAGE_CLOCK: tuple[float, float] | None = None
# Attempt-15 (NumPy production path) frozen constants, for the >2x growth review rule.
ATTEMPT15_CONSTANTS = {
    "delta_r_initial": 4.976980019937951e-07,
    "delta_r_stage1": 8.443612759454357e-07,
    "relative_rank_cutoff": 4.087155485300988e-06,
    "deltaJ_j": [
        7.210109743353393e-06,
        4.7360343147249575e-06,
        7.4921176558260875e-06,
        5.217738519058804e-06,
        0.0020338324069120177,
        2.8665836817632516e-05,
    ],
}
_APPEND_JSONL_CPU_SECONDS = 0.0
CODE_FILES = (
    ROOT / "src/indoria/phase06/batched.py",
    ROOT / "src/indoria/phase06/batched_fit.py",
    ROOT / "src/indoria/phase06/compiled.py",
    ROOT / "src/indoria/phase06/compiled_selftest.py",
    ROOT / "src/indoria/phase06/envelope.py",
    ROOT / "src/indoria/phase06/envelope_validation.py",
    ROOT / "src/indoria/phase06/ephemeris.py",
    ROOT / "src/indoria/phase06/physical.py",
    ROOT / "scripts/phase06_physical_benchmark.py",
    ROOT / "tests/unit/test_phase06_physical.py",
    Path(__file__).resolve(),
    CONFIG_PATH,
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    data = (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=_json_default) + "\n"
    ).encode()
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")


def _append_jsonl(path: Path, value: object) -> None:
    global _APPEND_JSONL_CPU_SECONDS
    started = time.process_time()
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _APPEND_JSONL_CPU_SECONDS += time.process_time() - started


def _freeze_socket_api() -> None:
    def denied(*_args, **_kwargs):
        raise RuntimeError("Phase-06 synthetic microbenchmark network access denied")

    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.create_connection = denied
    socket.getaddrinfo = denied


def _code_identity() -> dict[str, object]:
    return {
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {str(path.relative_to(ROOT)): _sha256_file(path) for path in CODE_FILES},
        "config_sha256": _sha256_file(CONFIG_PATH),
        "asset_manifest_sha256": _sha256_file(ASSET_MANIFEST),
    }


def _validate_frozen_configuration(config: dict) -> None:
    grid = config["initial_grid"]
    regimes = config["synthetic_regimes"]
    rows = [int(value) for value in grid["range_row_indices"]]
    stage_axis = [int(value) for value in config["stage1_seeds"]["indices_per_axis"]]
    contract = config["resource_contract"]
    if (
        len(regimes) != 3
        or len(rows) != 16
        or len(set(rows)) != 16
        or any(value < 0 or value >= int(grid["count"]) for value in rows)
        or len(stage_axis) != 16
        or len(set(stage_axis)) != 16
        or len(stage_axis) ** 2 != config["stage1_seeds"]["per_regime"]
        or len(stage_axis) ** 2 * len(regimes) != config["stage1_seeds"]["expected_total"]
        or len(rows) * int(grid["count"]) * len(regimes) != grid["expected_total_cells"]
        or len(rows) * int(grid["count"]) != grid["expected_cells_per_regime"]
        or contract["scientific_workers"] != 1
        or contract["numerical_threads"] != 1
        or contract["aggregate_process_tree_rss_bytes"] != 4 * 1024**3
        or contract["swap_bytes"] != 0
        or contract["elapsed_cap_seconds"] != 7200
        or contract["cpu_cap_seconds"] != 7200
    ):
        raise RuntimeError("frozen microbenchmark configuration violates its authorization")
    thread_values = (
        os.environ.get("OPENBLAS_NUM_THREADS"),
        os.environ.get("OMP_NUM_THREADS"),
        os.environ.get("MKL_NUM_THREADS"),
        os.environ.get("NUMEXPR_NUM_THREADS"),
        os.environ.get("NUMBA_NUM_THREADS"),
    )
    if any(value != "1" for value in thread_values):
        raise RuntimeError("single-thread numerical environment was not frozen")


def _previous_helpers():
    spec = importlib.util.spec_from_file_location(
        "phase06_previous_benchmark_helpers", PREVIOUS_HELPERS
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("historical synthetic fixture builder unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scenarios(
    config: dict, assets, config_sha: str
) -> dict[str, tuple[Time, AstrometryBatch, AstrometryBatch]]:
    helpers = _previous_helpers()
    return {
        name: helpers._make_batch(name, settings, config, assets, config_sha)
        for name, settings in config["synthetic_regimes"].items()
    }


def _serialize_record(record) -> dict:
    state = None
    if record.state is not None:
        state = {
            "position_barycentric_km": record.state.position_barycentric_km.tolist(),
            "velocity_barycentric_km_s": record.state.velocity_barycentric_km_s.tolist(),
            "epoch_tdb_jd1": float(record.state.epoch_tdb.jd1),
            "epoch_tdb_jd2": float(record.state.epoch_tdb.jd2),
        }
    covariance = None if record.covariance is None else record.covariance.tolist()
    return {
        "status": record.status,
        "failure": record.failure,
        "convergence": record.convergence,
        "parameters_scaled": np.asarray(record.parameters_scaled).tolist(),
        "residual_whitened": np.asarray(record.residual_whitened).tolist(),
        "chi2": record.chi2,
        "rank": record.rank,
        "singular_values": np.asarray(record.singular_values).tolist(),
        "jacobian": None if record.jacobian is None else record.jacobian.tolist(),
        "covariance": covariance,
        "state": state,
        "attempted_steps": record.attempted_steps,
        "accepted_steps": record.accepted_steps,
        "rhs_calls": record.rhs_calls,
        "integrations": record.integrations,
        "light_time_iterations": record.light_time_iterations,
    }


def _fit_difference(
    actual,
    reference,
    observer_state: tuple[np.ndarray, np.ndarray] | None = None,
    assets=None,
) -> dict[str, float | int | bool | str | None]:
    result: dict[str, float | int | bool | str | None] = {
        "status_match": actual.status == reference.status,
        "convergence_match": actual.convergence == reference.convergence,
        "failure_match": actual.failure == reference.failure,
        "rank_match": actual.rank == reference.rank,
        "covariance_presence_match": (actual.covariance is None) == (reference.covariance is None),
        "jacobian_presence_match": (actual.jacobian is None) == (reference.jacobian is None),
        "state_presence_match": (actual.state is None) == (reference.state is None),
        "actual_state_present": actual.state is not None,
        "reference_state_present": reference.state is not None,
        "residual_presence_match": (actual.residual_whitened.size > 0)
        == (reference.residual_whitened.size > 0),
        "actual_status": actual.status,
        "reference_status": reference.status,
        "actual_convergence": actual.convergence,
        "reference_convergence": reference.convergence,
        "actual_failure": actual.failure,
        "reference_failure": reference.failure,
    }
    if (
        actual.residual_whitened.shape == reference.residual_whitened.shape
        and actual.residual_whitened.size
    ):
        delta = np.asarray(actual.residual_whitened) - np.asarray(reference.residual_whitened)
        result["whitened_residual_l2"] = float(np.linalg.norm(delta))
        result["actual_residual_l2"] = float(np.linalg.norm(actual.residual_whitened))
        result["reference_residual_l2"] = float(np.linalg.norm(reference.residual_whitened))
    else:
        result["whitened_residual_l2"] = None
    if actual.chi2 is not None and reference.chi2 is not None:
        result["chi2_absolute_delta"] = abs(float(actual.chi2) - float(reference.chi2))
    else:
        result["chi2_absolute_delta"] = None
    if actual.state is not None and reference.state is not None:
        result["position_delta_km"] = float(
            np.linalg.norm(
                actual.state.position_barycentric_km - reference.state.position_barycentric_km
            )
        )
        result["velocity_delta_km_s"] = float(
            np.linalg.norm(
                actual.state.velocity_barycentric_km_s - reference.state.velocity_barycentric_km_s
            )
        )
        if observer_state is not None:
            observer_position, observer_velocity = observer_state
            actual_relative = actual.state.position_barycentric_km - observer_position
            reference_relative = reference.state.position_barycentric_km - observer_position
            actual_direction = actual_relative / np.linalg.norm(actual_relative)
            reference_direction = reference_relative / np.linalg.norm(reference_relative)
            result["state_direction_delta_arcsec"] = (
                math.atan2(
                    float(np.linalg.norm(np.cross(actual_direction, reference_direction))),
                    float(actual_direction @ reference_direction),
                )
                / ARCSEC_RAD
            )
            delta_direction = actual_direction - reference_direction
            relative_velocity = reference.state.velocity_barycentric_km_s - observer_velocity
            tangent_velocity = relative_velocity - reference_direction * float(
                reference_direction @ relative_velocity
            )
            angular_rate = float(np.linalg.norm(tangent_velocity)) / np.linalg.norm(
                reference_relative
            )
            if angular_rate > 0.0:
                along_direction = tangent_velocity / np.linalg.norm(tangent_velocity)
                along_angle = float(delta_direction @ along_direction)
                result["along_track_time_equivalent_seconds"] = along_angle / angular_rate
            else:
                result["along_track_time_equivalent_seconds"] = None
    else:
        result["position_delta_km"] = None
        result["velocity_delta_km_s"] = None
        result["state_direction_delta_arcsec"] = None
        result["along_track_time_equivalent_seconds"] = None
    if assets is not None and actual.state is not None and reference.state is not None:
        actual_geo, actual_hill, actual_energy = earth_hill_and_energy(
            actual.state, actual.state.epoch_tdb, assets
        )
        reference_geo, reference_hill, reference_energy = earth_hill_and_energy(
            reference.state, reference.state.epoch_tdb, assets
        )
        actual_hill_margin = actual_geo - actual_hill
        reference_hill_margin = reference_geo - reference_hill
        result.update(
            {
                "actual_earth_hill_margin_km": actual_hill_margin,
                "reference_earth_hill_margin_km": reference_hill_margin,
                "earth_hill_margin_absolute_delta_km": abs(
                    actual_hill_margin - reference_hill_margin
                ),
                "earth_hill_boundary_sign_match": (actual_hill_margin > 0.0)
                == (reference_hill_margin > 0.0),
                "actual_heliocentric_energy_km2_s2": actual_energy,
                "reference_heliocentric_energy_km2_s2": reference_energy,
                "heliocentric_energy_absolute_delta_km2_s2": abs(actual_energy - reference_energy),
                "heliocentric_energy_boundary_sign_match": (actual_energy < 0.0)
                == (reference_energy < 0.0),
            }
        )
    else:
        for name in (
            "actual_earth_hill_margin_km",
            "reference_earth_hill_margin_km",
            "earth_hill_margin_absolute_delta_km",
            "actual_heliocentric_energy_km2_s2",
            "reference_heliocentric_energy_km2_s2",
            "heliocentric_energy_absolute_delta_km2_s2",
        ):
            result[name] = None
        result["earth_hill_boundary_sign_match"] = None
        result["heliocentric_energy_boundary_sign_match"] = None
    if actual.covariance is not None and reference.covariance is not None:
        denominator = max(float(np.linalg.norm(reference.covariance, ord=2)), 1e-300)
        result["covariance_relative_spectral_delta"] = float(
            np.linalg.norm(actual.covariance - reference.covariance, ord=2) / denominator
        )
    else:
        result["covariance_relative_spectral_delta"] = None
    if actual.jacobian is not None and reference.jacobian is not None:
        denominator = max(float(np.linalg.norm(reference.jacobian, ord=2)), 1e-300)
        result["jacobian_relative_spectral_delta"] = float(
            np.linalg.norm(actual.jacobian - reference.jacobian, ord=2) / denominator
        )
    else:
        result["jacobian_relative_spectral_delta"] = None
    return result


def _convergence_parity(actual, reference) -> bool:
    """Treat ordinary/floor labels as equivalent only for two successful fits."""
    success_statuses = {"supported", "insufficient", "excluded", "rejected"}
    actual_success = (
        actual.status in success_statuses
        and actual.state is not None
        and np.asarray(actual.residual_whitened).size > 0
        and actual.jacobian is not None
    )
    reference_success = (
        reference.status in success_statuses
        and reference.state is not None
        and np.asarray(reference.residual_whitened).size > 0
        and reference.jacobian is not None
    )
    if actual_success and reference_success:
        labels = {actual.convergence, reference.convergence}
        if labels.issubset({"ordinary", "converged_numerical_floor"}):
            return True
    return actual.convergence == reference.convergence


_OPTIMIZER_FAILURE_PREFIXES = ("initial_evaluation", "evaluation", "linear_solve")
_OPTIMIZER_FAILURES = {"iteration_limit", "no_accepted_step"}
_STAGE1_BUCKETS = (
    ("range_index_le_8", lambda index: index <= 8),
    ("range_index_16_to_64", lambda index: 16 <= index <= 64),
    ("range_index_ge_80", lambda index: index >= 80),
)


def _stage1_bucket(range_index: int) -> str | None:
    for name, member in _STAGE1_BUCKETS:
        if member(int(range_index)):
            return name
    return None


def _finite_state(state) -> bool:
    return bool(
        state is not None
        and np.isfinite(state.position_barycentric_km).all()
        and np.isfinite(state.velocity_barycentric_km_s).all()
    )


def _stage1_scalar_qualifies(record) -> bool:
    """Complete-fit qualification by the corrected scalar Stage-I fit only."""
    failure = record.failure or ""
    typed_failure = failure in _OPTIMIZER_FAILURES or failure.startswith(
        _OPTIMIZER_FAILURE_PREFIXES
    )
    return bool(
        not typed_failure
        and _finite_state(record.state)
        and np.asarray(record.residual_whitened).size > 0
        and np.isfinite(record.residual_whitened).all()
        and record.jacobian is not None
        and np.isfinite(record.jacobian).all()
        and record.covariance is not None
        and np.isfinite(record.covariance).all()
    )


def _timed_stage1_parity_pairs(declared_pairs, seed_axis: list[int]) -> list[tuple[int, int]]:
    """Map the frozen scalar-parity pairs onto the timed Stage-I seed axis.

    The rule is predeclared and result-independent: each declared index maps to the
    nearest member of the timed axis (ties to the lower index). The timed sample itself
    is unchanged.
    """
    axis = sorted(int(value) for value in seed_axis)

    def nearest(value: int) -> int:
        return min(axis, key=lambda member: (abs(member - int(value)), member))

    mapped: list[tuple[int, int]] = []
    for ri, rri in declared_pairs:
        pair = (nearest(ri), nearest(rri))
        if pair not in mapped:
            mapped.append(pair)
    return mapped


def _identical_typed_failure(difference: dict) -> bool:
    """Both paths return the same typed failure with no fitted output of any kind.

    Output comparisons that need a fitted state are not applicable; any single-sided
    failure, differing failure, or partially emitted scientific output is excluded.
    """
    return bool(
        difference["status_match"] is True
        and difference["failure_match"] is True
        and difference["state_presence_match"] is True
        and difference["actual_state_present"] is False
        and difference["reference_state_present"] is False
        and difference["covariance_presence_match"] is True
        and difference["jacobian_presence_match"] is True
        and difference["residual_presence_match"] is True
        and difference["rank_match"] is True
        and difference["actual_failure"] is not None
        and difference["actual_status"] == "rejected"
        and difference["reference_status"] == "rejected"
    )


def _direction_row_passed(row: dict) -> bool:
    """State-direction and along-track parity, with identical typed failures not applicable."""
    if _identical_typed_failure(row):
        return True
    return bool(
        row.get("state_direction_delta_arcsec") is not None
        and row["state_direction_delta_arcsec"] <= 0.01
        and row.get("along_track_time_equivalent_seconds") is not None
        and abs(row["along_track_time_equivalent_seconds"]) <= 0.1
    )


def _margins_not_ambiguous(row: dict, hill_margin_delta: float, energy_margin_delta: float) -> bool:
    if _identical_typed_failure(row):
        return True
    return bool(
        row["actual_earth_hill_margin_km"] is not None
        and row["reference_earth_hill_margin_km"] is not None
        and abs(row["actual_earth_hill_margin_km"]) > hill_margin_delta
        and abs(row["reference_earth_hill_margin_km"]) > hill_margin_delta
        and abs(row["actual_heliocentric_energy_km2_s2"]) > energy_margin_delta
        and abs(row["reference_heliocentric_energy_km2_s2"]) > energy_margin_delta
    )


def _armed_parity_evaluation(
    difference: dict,
    original,
    scalar_record,
    batched_record,
    delta_r: float,
    m_chi: float,
    relative_rank_cutoff: float,
    hill_margin_delta: float,
    energy_margin_delta: float,
) -> dict:
    """Armed optimizer-parity adjudication of one scalar/batched initial fit pair."""
    residual_delta = difference["whitened_residual_l2"]
    scalar_norm = (
        float(np.linalg.norm(scalar_record.residual_whitened))
        if scalar_record.residual_whitened.size
        else math.inf
    )
    objective_bound = 2.0 * scalar_norm * delta_r + delta_r * delta_r + m_chi
    objective_ok = (
        difference["chi2_absolute_delta"] is not None
        and difference["chi2_absolute_delta"] <= objective_bound
    )
    ambiguities = _residual_threshold_ambiguities(
        original, _serialize_record(scalar_record), delta_r, m_chi
    ) + _residual_threshold_ambiguities(original, _serialize_record(batched_record), delta_r, m_chi)
    convergence_ok = _convergence_parity(batched_record, scalar_record)
    if _identical_typed_failure(difference):
        # Same typed failure, no fitted output on either path: output comparisons that need
        # a fitted state are not applicable. Failure parity and absence parity were checked.
        return {
            "objective_ambiguity_bound": objective_bound,
            "objective_ambiguity_passed": True,
            "residual_gate_threshold_ambiguities": [],
            "convergence_parity_under_governed_rule": True,
            "identical_typed_failure": True,
            "passed": True,
        }
    passed = bool(
        difference["status_match"]
        and difference["failure_match"]
        and difference["state_presence_match"]
        and difference["covariance_presence_match"]
        and difference["residual_presence_match"]
        and convergence_ok
        and residual_delta is not None
        and residual_delta <= delta_r
        and objective_ok
        and difference["rank_match"]
        and difference["state_direction_delta_arcsec"] is not None
        and difference["state_direction_delta_arcsec"] <= 0.01
        and difference["along_track_time_equivalent_seconds"] is not None
        and abs(difference["along_track_time_equivalent_seconds"]) <= 0.1
        and difference["jacobian_relative_spectral_delta"] is not None
        and difference["jacobian_relative_spectral_delta"] <= relative_rank_cutoff
        and difference["earth_hill_margin_absolute_delta_km"] is not None
        and difference["earth_hill_margin_absolute_delta_km"] <= hill_margin_delta
        and difference["heliocentric_energy_absolute_delta_km2_s2"] is not None
        and difference["heliocentric_energy_absolute_delta_km2_s2"] <= energy_margin_delta
        and difference["actual_earth_hill_margin_km"] is not None
        and abs(difference["actual_earth_hill_margin_km"]) > hill_margin_delta
        and difference["reference_earth_hill_margin_km"] is not None
        and abs(difference["reference_earth_hill_margin_km"]) > hill_margin_delta
        and difference["actual_heliocentric_energy_km2_s2"] is not None
        and abs(difference["actual_heliocentric_energy_km2_s2"]) > energy_margin_delta
        and difference["reference_heliocentric_energy_km2_s2"] is not None
        and abs(difference["reference_heliocentric_energy_km2_s2"]) > energy_margin_delta
        and not ambiguities
    )
    return {
        "objective_ambiguity_bound": objective_bound,
        "objective_ambiguity_passed": objective_ok,
        "residual_gate_threshold_ambiguities": ambiguities,
        "convergence_parity_under_governed_rule": convergence_ok,
        "passed": passed,
    }


def _stage1_gradient_evidence(
    record, seed, attributable, assets, delta_r: float, delta_j: np.ndarray
) -> dict | None:
    """Near-solution gradient evidence (reporting only; no threshold is derived)."""
    if record.jacobian is None or not record.residual_whitened.size:
        return None
    residual = np.asarray(record.residual_whitened, dtype=np.float64)
    jacobian = np.asarray(record.jacobian, dtype=np.float64)
    parameters0 = _chart_seed_parameters(seed, attributable, assets)
    scale = np.asarray([ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0])
    gradient = jacobian.T @ residual
    projected = _projected_stage1_gradient(
        np.asarray(record.parameters_scaled, dtype=np.float64), gradient, parameters0, scale
    )
    column_norms = np.linalg.norm(jacobian, axis=0)
    residual_norm = float(np.linalg.norm(residual))
    epsilon_g = column_norms * delta_r + np.asarray(delta_j) * (residual_norm + delta_r)
    return {
        "convergence": record.convergence,
        "status": record.status,
        "residual_l2": residual_norm,
        "jacobian_column_l2": column_norms.tolist(),
        "epsilon_g_j": epsilon_g.tolist(),
        "projected_gradient": projected.tolist(),
        "absolute_projected_gradient_over_epsilon_g_or_1e-6": (
            np.abs(projected) / np.maximum(1e-6, epsilon_g)
        ).tolist(),
        "attempted_steps": record.attempted_steps,
        "accepted_steps": record.accepted_steps,
    }


def _residual_threshold_ambiguities(
    batch: AstrometryBatch,
    record: dict,
    delta_r: float,
    objective_margin: float,
) -> list[dict[str, float | str]]:
    """Bound numerical uncertainty at the original joint and member gates."""
    residual = np.asarray(record["residual_whitened"], dtype=np.float64)
    _ra, _dec, covariance, _order = _validate_batch(batch)
    if residual.shape != (covariance.shape[0],) or not np.isfinite(residual).all():
        return [{"gate": "residual_vector_unavailable"}]
    full_cholesky = np.linalg.cholesky(covariance)
    raw = full_cholesky @ residual
    ambiguous = []
    joint_chi2 = float(residual @ residual)
    joint_epsilon = 2.0 * float(np.linalg.norm(residual)) * delta_r + delta_r**2 + objective_margin
    if abs(18.47 - joint_chi2) <= joint_epsilon:
        ambiguous.append(
            {
                "gate": "original_joint_chi2",
                "distance_to_threshold": abs(18.47 - joint_chi2),
                "uncertainty_bound": joint_epsilon,
            }
        )
    for exposure_index in range(len(batch.tai_epochs)):
        coords = np.asarray([2 * exposure_index, 2 * exposure_index + 1], dtype=int)
        marginal = covariance[np.ix_(coords, coords)]
        marginal_cholesky = np.linalg.cholesky(marginal)
        standardized = np.linalg.solve(marginal_cholesky, raw[coords])
        sensitivity = np.linalg.solve(marginal_cholesky, full_cholesky[coords, :])
        vector_bound = float(np.linalg.norm(sensitivity, ord=2)) * delta_r
        member_chi2 = float(standardized @ standardized)
        member_epsilon = 2.0 * float(np.linalg.norm(standardized)) * vector_bound + vector_bound**2
        if abs(9.0 - member_chi2) <= member_epsilon:
            ambiguous.append(
                {
                    "gate": f"original_member_{exposure_index}_radial_chi2",
                    "distance_to_threshold": abs(9.0 - member_chi2),
                    "uncertainty_bound": member_epsilon,
                }
            )
    return ambiguous


def _identical_stage1_residual_paths(batch, seed, assets) -> dict[str, np.ndarray]:
    """Evaluate numerical methods at one immutable physical parameter vector."""
    ra, dec, covariance, order = _validate_batch(batch)
    directions, east, north, chol, epochs = _whitened_measurements(
        batch, ra, dec, covariance, order
    )
    observed = (directions, east, north, chol, epochs)
    scalar_observed = (epochs, directions, east, north, chol)
    original_ids = np.asarray(batch.exposure_ids, dtype=object)
    original_indices = np.asarray(
        [int(np.flatnonzero(original_ids == key)[0]) for key in batch.original_exposure_ids],
        dtype=int,
    )
    original = AstrometryBatch(
        tuple(np.asarray(batch.tai_epochs, dtype=object)[original_indices]),
        np.asarray(batch.ra_rad)[original_indices],
        np.asarray(batch.dec_rad)[original_indices],
        np.asarray(batch.covariance_arcsec2).reshape(
            2 * len(batch.tai_epochs), 2 * len(batch.tai_epochs)
        )[
            np.ix_(
                np.ravel(np.column_stack((2 * original_indices, 2 * original_indices + 1))),
                np.ravel(np.column_stack((2 * original_indices, 2 * original_indices + 1))),
            )
        ],
        tuple(batch.exposure_ids[i] for i in original_indices),
        batch.parent_sha256,
        original_exposure_ids=batch.original_exposure_ids,
    )
    attributable = build_attributable(original, assets)
    parameters = _chart_seed_parameters(seed, attributable, assets)
    state, initial_jacobian, epoch_derivative = _state_from_stage1_parameters(
        attributable, parameters, assets
    )
    initial_jacobian -= np.outer(_physical_derivative(state, assets), epoch_derivative)
    scale = np.asarray([ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600, ARCSEC_RAD / 3600, 1.0, 1.0])
    sensitivity = _normalize_sensitivity(initial_jacobian[None, :, :], scale)
    evaluation_batch = SimpleNamespace(**batch.__dict__)
    evaluation_batch._phase06_attributable = attributable
    evaluation_batch._phase06_ranges = np.asarray([1.0])
    evaluation_batch._phase06_rates = np.asarray([0.0])
    evaluation_batch._phase06_parameter_scale = scale
    evaluation_batch._phase06_is_stage1 = True
    evaluation_batch._phase06_fallback_parameters = {0: parameters}
    augmented = _predict_batch(evaluation_batch, epochs, [state], sensitivity, assets, observed)[0][
        0
    ]
    state_only = _predict_batch(evaluation_batch, epochs, [state], None, assets, observed)[0][0]
    refined = _predict_batch(
        evaluation_batch, epochs, [state], sensitivity, assets, observed, 10_800.0
    )[0][0]
    alternate_seed = seed_state(attributable, 2.3, 7.0, assets)
    alternate_parameters = _chart_seed_parameters(alternate_seed, attributable, assets)
    alternate_state, alternate_jacobian, alternate_epoch_derivative = _state_from_stage1_parameters(
        attributable, alternate_parameters, assets
    )
    alternate_jacobian -= np.outer(
        _physical_derivative(alternate_state, assets), alternate_epoch_derivative
    )
    alternate_sensitivity = _normalize_sensitivity(alternate_jacobian[None, :, :], scale)
    alternate_batch = SimpleNamespace(**batch.__dict__)
    for name, value in (
        ("_phase06_attributable", attributable),
        ("_phase06_ranges", np.asarray([1.0, 2.3])),
        ("_phase06_rates", np.asarray([0.0, 7.0])),
        ("_phase06_parameter_scale", scale),
        ("_phase06_is_stage1", True),
        ("_phase06_fallback_parameters", {0: parameters, 1: alternate_parameters}),
    ):
        setattr(alternate_batch, name, value)
    alternate = _predict_batch(
        alternate_batch,
        epochs,
        [state, alternate_state],
        np.concatenate((sensitivity, alternate_sensitivity), axis=0),
        assets,
        observed,
    )[0][0]
    scalar = _evaluate_stage1_parameters(batch, attributable, parameters, assets, scalar_observed)[
        0
    ]
    tightened = _evaluate_stage1_parameters(
        batch,
        attributable,
        parameters,
        assets,
        scalar_observed,
        {"tolerance_factor": 10.0, "max_step_seconds": 10800.0},
        state_only=True,
    )[0]
    return {
        "ordinary_scalar": scalar,
        "tightened_scalar": tightened,
        "batched_augmented": augmented,
        "batched_state_only": state_only,
        "refined_batched": refined,
        "alternate_batch_composition": alternate,
    }


def _identical_initial_residual_paths(
    batch, attributable, range_au: float, range_rate_km_s: float, assets
) -> dict[str, np.ndarray]:
    """Evaluate all numerical paths at one immutable initial-fit parameter vector."""
    ra, dec, covariance, order = _validate_batch(batch)
    directions, east, north, chol, epochs = _whitened_measurements(
        batch, ra, dec, covariance, order
    )
    observed = (directions, east, north, chol, epochs)
    scalar_observed = (epochs, directions, east, north, chol)
    parameters = np.asarray(attributable.chart_parameters, dtype=np.float64)
    state, state_jacobian = chart_state_and_jacobian(
        attributable, parameters, range_au, range_rate_km_s, assets
    )
    scale = np.asarray([ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0])
    sensitivity = _normalize_sensitivity(state_jacobian[None, :, :], scale)

    def wrapper(states, parameter_vectors, ranges, rates, state_only):
        wrapped = SimpleNamespace(**batch.__dict__)
        wrapped._phase06_attributable = attributable
        wrapped._phase06_ranges = np.asarray(ranges, dtype=np.float64)
        wrapped._phase06_rates = np.asarray(rates, dtype=np.float64)
        wrapped._phase06_parameter_scale = scale
        wrapped._phase06_is_stage1 = False
        wrapped._phase06_fallback_parameters = {
            index: np.asarray(value, dtype=np.float64)
            for index, value in enumerate(parameter_vectors)
        }
        sensitivities = (
            None if state_only else np.concatenate([sensitivity for _ in states], axis=0)
        )
        return _predict_batch(wrapped, epochs, states, sensitivities, assets, observed)[0][0]

    scalar = _evaluate_initial_parameters(
        batch,
        attributable,
        parameters,
        range_au,
        range_rate_km_s,
        assets,
        scalar_observed,
    )[0]
    tightened = _evaluate_initial_parameters(
        batch,
        attributable,
        parameters,
        range_au,
        range_rate_km_s,
        assets,
        scalar_observed,
        {"tolerance_factor": 10.0, "max_step_seconds": 10_800.0},
        state_only=True,
    )[0]
    augmented = wrapper([state], [parameters], [range_au], [range_rate_km_s], False)
    state_only = wrapper([state], [parameters], [range_au], [range_rate_km_s], True)

    def batch_path(states, params, ranges, rates, *, base_step_seconds=21_600.0):
        wrapped = SimpleNamespace(**batch.__dict__)
        wrapped._phase06_attributable = attributable
        wrapped._phase06_ranges = np.asarray(ranges, dtype=np.float64)
        wrapped._phase06_rates = np.asarray(rates, dtype=np.float64)
        wrapped._phase06_parameter_scale = scale
        wrapped._phase06_is_stage1 = False
        wrapped._phase06_fallback_parameters = {
            index: np.asarray(value, dtype=np.float64) for index, value in enumerate(params)
        }
        sensitivities = np.concatenate([sensitivity for _ in states], axis=0)
        return _predict_batch(
            wrapped,
            epochs,
            states,
            sensitivities,
            assets,
            observed,
            base_step_seconds,
        )[0][0]

    refined = batch_path(
        [state], [parameters], [range_au], [range_rate_km_s], base_step_seconds=10_800.0
    )
    alternate_state = seed_state(attributable, 2.3, 7.0, assets)
    alternate_params = np.asarray(attributable.chart_parameters, dtype=np.float64)
    alternate = batch_path(
        [state, alternate_state],
        [parameters, alternate_params],
        [range_au, 2.3],
        [range_rate_km_s, 7.0],
    )
    return {
        "ordinary_scalar": scalar,
        "tightened_scalar": tightened,
        "batched_augmented": augmented,
        "batched_state_only": state_only,
        "refined_batched": refined,
        "alternate_batch_composition": alternate,
    }


def _load_historical_rows(config: dict) -> dict[tuple[str, int, int], dict]:
    entry = config["historical_scalar_baseline"]
    path = Path(entry["path"])
    if _sha256_file(path) != entry["compressed_sha256"]:
        raise RuntimeError("historical scalar baseline digest mismatch")
    rows = {}
    uncompressed = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for line in stream:
            uncompressed.update(line)
            row = json.loads(line)
            key = (row["regime"], int(row["range_index"]), int(row["range_rate_index"]))
            rows[key] = row
    if uncompressed.hexdigest() != entry["uncompressed_sha256"] or len(rows) != entry["rows"]:
        raise RuntimeError("historical scalar baseline content mismatch")
    return rows


def _matched_kernel_timing_probe(config: dict, scenarios: dict, assets) -> dict:
    """Time direct, packed, state-only and augmented kernels on fixed inputs."""
    epochs = tuple(
        sorted(
            {
                (float(epoch.jd1), float(epoch.jd2))
                for segment in assets.segments.values()
                for epoch in (
                    Time(segment.initial_jd, format="jd", scale="tdb"),
                    Time(segment.initial_jd + segment.interval_days, format="jd", scale="tdb"),
                    Time(segment.end_jd, format="jd", scale="tdb"),
                )
            }
        )
    )[:64]
    jd1 = np.asarray([item[0] for item in epochs], dtype=np.float64)
    jd2 = np.asarray([item[1] for item in epochs], dtype=np.float64)
    direct_start = time.process_time()
    direct = np.asarray(
        [
            assets.direct_body_state(body, (first, second))[0]
            for first, second in epochs
            for body in BODY_FORCE_ORDER
        ],
        dtype=np.float64,
    ).reshape(len(epochs), len(BODY_FORCE_ORDER), 3)
    direct_cpu = time.process_time() - direct_start
    packed_start = time.process_time()
    packed = assets.body_positions_packed(BODY_FORCE_ORDER, jd1, jd2)
    packed_cpu = time.process_time() - packed_start
    if not np.array_equal(direct.shape, packed.shape):
        raise RuntimeError("matched direct/packed timing probe shape mismatch")

    selected_states = []
    selected_sensitivities = []
    parameter_scale = np.asarray([ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0])
    state_scale = np.asarray([1.0 / AU_KM] * 3 + [1.0 / 30.0] * 3)
    for regime in config["synthetic_regimes"]:
        _t0, original, _full = scenarios[regime]
        attributable = build_attributable(original, assets)
        for range_au, rate in ((0.01, -80.0), (0.05, 1.5), (50.0, 80.0)):
            state, jacobian = chart_state_and_jacobian(
                attributable, attributable.chart_parameters, range_au, rate, assets
            )
            selected_states.append(state)
            selected_sensitivities.append(
                state_scale[:, None] * jacobian * parameter_scale[None, :]
            )
    positions = np.asarray([state.position_barycentric_km for state in selected_states])
    velocities = np.asarray([state.velocity_barycentric_km_s for state in selected_states])
    origins = [state.epoch_tdb for state in selected_states]
    origin_jd1 = np.asarray([float(epoch.jd1) for epoch in origins])
    origin_jd2 = np.asarray([float(epoch.jd2) for epoch in origins])
    state_start = time.process_time()
    state_rhs = _rhs_batch(
        0.0,
        np.column_stack((positions / AU_KM, velocities / 30.0)),
        origin_jd1,
        origin_jd2,
        assets,
        0,
    )
    state_cpu = time.process_time() - state_start
    augmented = np.concatenate(
        (
            np.column_stack((positions / AU_KM, velocities / 30.0)),
            np.asarray(selected_sensitivities).reshape(len(origins), -1),
        ),
        axis=1,
    )
    augmented_start = time.process_time()
    augmented_rhs = _rhs_batch(0.0, augmented, origin_jd1, origin_jd2, assets, 4)
    augmented_cpu = time.process_time() - augmented_start
    if not np.isfinite(state_rhs).all() or not np.isfinite(augmented_rhs).all():
        raise RuntimeError("matched batched RHS probe produced a nonfinite derivative")
    return {
        "packed_epoch_count": len(epochs),
        "body_count": len(BODY_FORCE_ORDER),
        "direct_jplephem_body_calls": len(epochs) * len(BODY_FORCE_ORDER),
        "direct_jplephem_cpu_seconds": direct_cpu,
        "packed_position_cpu_seconds": packed_cpu,
        "maximum_direct_packed_discrepancy_m": float(
            np.max(np.linalg.norm(direct - packed, axis=2)) * 1000.0
        ),
        "rhs_trajectory_count": len(origins),
        "state_only_rhs_cpu_seconds": state_cpu,
        "augmented_sensitivity_rhs_cpu_seconds": augmented_cpu,
        "state_only_rhs_evaluations": 1,
        "augmented_rhs_evaluations": 1,
    }


def _write_preflight_failure(output: Path, identity: dict, error: BaseException) -> None:
    _atomic_json(
        output / "preflight.json",
        {
            "schema_name": "phase06_batched_preflight",
            "schema_version": 1,
            "status": "HOLD",
            "failure": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "identity": identity,
        },
    )


def _checkpoint_preflight(output: Path, number: int, name: str, details: dict) -> None:
    """Persist the last completed preflight stage independently of final status."""
    global _PREFLIGHT_STAGE_CLOCK
    now_wall = time.monotonic()
    now_cpu = time.process_time()
    if _PREFLIGHT_STAGE_CLOCK is None:
        _PREFLIGHT_STAGE_CLOCK = (now_wall, now_cpu)
    wall_seconds = now_wall - _PREFLIGHT_STAGE_CLOCK[0]
    cpu_seconds = now_cpu - _PREFLIGHT_STAGE_CLOCK[1]
    _atomic_json(
        output / f"preflight-stage-{number:02d}-{name}.json",
        {
            "schema_name": "phase06_batched_preflight_stage",
            "schema_version": 1,
            "stage": number,
            "name": name,
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage_wall_seconds": wall_seconds,
            "stage_process_cpu_seconds": cpu_seconds,
            "stage_warning_over_20_minutes": wall_seconds > 1200.0,
            "details": details,
        },
    )
    _PREFLIGHT_STAGE_CLOCK = (now_wall, now_cpu)
    if wall_seconds > 1200.0:
        raise RuntimeError(f"preflight_stage_exceeded_20_minutes:{name}")


def preflight(output: Path) -> dict:
    """Complete and persist numerical preflight before any timed campaign."""
    global _PREFLIGHT_STAGE_CLOCK
    _freeze_socket_api()
    _PREFLIGHT_STAGE_CLOCK = (time.monotonic(), time.process_time())
    config_bytes = CONFIG_PATH.read_bytes()
    config = json.loads(config_bytes)
    config_sha = _sha256_bytes(config_bytes)
    identity = _code_identity()
    _atomic_json(
        output / "preflight-start.json",
        {
            "schema_name": "phase06_batched_preflight_start",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "identity": identity,
        },
    )
    _checkpoint_preflight(output, 1, "identity-assets-coefficients-start", {"identity": identity})
    try:
        _validate_frozen_configuration(config)
        if identity["asset_manifest_sha256"] != config["asset_manifest_sha256"]:
            raise RuntimeError("frozen dynamics manifest hash mismatch")
        assets = open_dynamics_assets(ASSET_MANIFEST, ROOT)
        scenarios = _scenarios(config, assets, config_sha)
        coefficient_id = coefficient_identity()
        kernel_timing = _matched_kernel_timing_probe(config, scenarios, assets)
        regimes = tuple(config["synthetic_regimes"])
        _checkpoint_preflight(
            output,
            1,
            "identity-assets-coefficients",
            {
                "identity": identity,
                "coefficient_identity": coefficient_id,
                "asset_manifest_sha256": identity["asset_manifest_sha256"],
            },
        )

        # Packed/direct parity includes all force bodies, reception epochs and
        # deterministic segment-record boundaries from the pinned type-2 cache.
        packed_errors_m = []
        packed_epochs: set[tuple[float, float]] = set()
        for day in (14, 15, 16):
            epoch = assets.tdb_from_tai(Time(f"2026-09-{day:02d}T00:00:00", scale="tai"))
            packed_epochs.add((float(epoch.jd1), float(epoch.jd2)))
        for segment in assets.segments.values():
            for jd in (
                segment.initial_jd,
                segment.initial_jd + segment.interval_days,
                segment.end_jd,
            ):
                epoch = Time(jd, format="jd", scale="tdb")
                packed_epochs.add((float(epoch.jd1), float(epoch.jd2)))
        packed_ordered = sorted(packed_epochs)
        packed_jd1 = np.asarray([item[0] for item in packed_ordered])
        packed_jd2 = np.asarray([item[1] for item in packed_ordered])
        packed = assets.body_positions_packed(BODY_FORCE_ORDER, packed_jd1, packed_jd2)
        for epoch_index, (jd1, jd2) in enumerate(packed_ordered):
            for body_index, body in enumerate(BODY_FORCE_ORDER):
                direct = assets.direct_body_state(body, (jd1, jd2))[0]
                packed_errors_m.append(
                    float(np.linalg.norm(packed[epoch_index, body_index] - direct) * 1000.0)
                )
        testpo = validate_testpo(ROOT / "data/reference/phase06-dynamics/raw/testpo.440", assets)
        if max(packed_errors_m, default=0.0) > 1.0:
            raise RuntimeError("packed position/direct jplephem parity exceeded 1 m")
        _checkpoint_preflight(
            output,
            2,
            "packed-spk-parity",
            {
                "maximum_position_error_m": max(packed_errors_m, default=0.0),
                "epoch_count": len(packed_ordered),
                "testpo": testpo,
            },
        )

        state_only_rows = []
        for regime in regimes:
            _t0, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            candidate_state = seed_state(attributable, 1.0, 0.0, assets)
            tdb_epochs = tuple(assets.tdb_from_tai(epoch) for epoch in original.tai_epochs)
            augmented = propagate(candidate_state, tdb_epochs, assets)
            state_only = propagate(candidate_state, tdb_epochs, assets, with_sensitivity=False)
            residual_delta = 0.0
            for epoch in original.tai_epochs:
                observer, _, _ = assets.observer_state(epoch)
                a = predict_observation(augmented, epoch, observer, assets)
                b = predict_observation(state_only, epoch, observer, assets)
                residual_delta = max(
                    residual_delta, float(np.linalg.norm(a.unit_icrs - b.unit_icrs))
                )
            state_only_rows.append({"regime": regime, "maximum_direction_delta": residual_delta})
        if max(row["maximum_direction_delta"] for row in state_only_rows) > 1e-12:
            raise RuntimeError("state-only scalar residual parity failed")
        _checkpoint_preflight(
            output,
            3,
            "scalar-state-only-augmented-parity",
            {
                "rows": state_only_rows,
                "maximum_direction_delta_limit": 1e-12,
            },
        )

        # Rank threshold comes from independently checked analytic Jacobians.
        rank_rows = []
        jacobian_floors = []
        stage1_delta_j_rows = []
        rank_selection = {
            regimes[0]: {"ordinary": (64, 64), "high_range_weak_direction": (127, 64)},
            regimes[1]: {"close_fast_low_range": (0, 127), "mid_range": (24, 64)},
            regimes[2]: {"low_range_low_rate": (0, 0), "low_range_high_rate": (0, 127)},
        }
        stage1_rank_seed = {
            regimes[0]: (64, 64),
            regimes[1]: (24, 64),
            regimes[2]: (0, 127),
        }
        for regime in regimes:
            _t0, original, full = scenarios[regime]
            attributable = build_attributable(original, assets)
            ranges = np.geomspace(0.01, 50.0, 128)
            rates = np.linspace(-80.0, 80.0, 128)
            strata = rank_selection[regime]
            stage1_range_index, stage1_rate_index = stage1_rank_seed[regime]
            stage1_seed = seed_state(
                attributable,
                float(ranges[stage1_range_index]),
                float(rates[stage1_rate_index]),
                assets,
            )
            stage1_check = validate_stage1_refit_jacobian(full, stage1_seed, assets)
            if stage1_check.get("status") != "measured":
                _checkpoint_preflight(
                    output,
                    4,
                    "jacobian-rank-oracle-unresolved",
                    {
                        "strata": rank_rows,
                        "stage1_parameter_oracle": {
                            "regime": regime,
                            "range_index": stage1_range_index,
                            "range_rate_index": stage1_rate_index,
                            "result": stage1_check,
                        },
                        "reason": "Stage-I parameter finite-difference plateau/order unresolved",
                        "no_rank_floor_or_deltaJ_j_frozen": True,
                    },
                )
                raise RuntimeError(
                    f"Stage-I Jacobian oracle unresolved for {regime}; no rank floor or deltaJ_j"
                )
            stage1_delta_j_rows.append(
                {
                    "regime": regime,
                    "range_index": stage1_range_index,
                    "range_rate_index": stage1_rate_index,
                    "columns": stage1_check["deltaJ_j_absolute_l2"],
                    "jacobian_column_l2": stage1_check["analytic_jacobian_column_l2"],
                    "baseline_residual_l2": stage1_check["baseline_residual_l2"],
                }
            )
            for stratum, (range_index, rate_index) in strata.items():
                seed = seed_state(
                    attributable,
                    float(ranges[range_index]),
                    float(rates[rate_index]),
                    assets,
                )
                state_check = validate_analytic_state_jacobian(
                    seed, tuple(original.tai_epochs), assets
                )
                if state_check.get("status") != "measured":
                    rank_rows.append(
                        {
                            "regime": regime,
                            "stratum": stratum,
                            "range_index": range_index,
                            "range_rate_index": rate_index,
                            "state_transition": state_check,
                            "stage1_parameter": stage1_check,
                            "status": "oracle_unresolved",
                            "relative_error_floor": None,
                        }
                    )
                    _checkpoint_preflight(
                        output,
                        4,
                        "jacobian-rank-oracle-unresolved",
                        {
                            "strata": rank_rows,
                            "stage1_deltaJ_j_absolute_l2": stage1_delta_j_rows,
                            "reason": "state-transition finite-difference plateau/order unresolved",
                            "no_rank_floor_frozen": True,
                        },
                    )
                    raise RuntimeError(
                        f"state Jacobian oracle unresolved for {regime}/{stratum}; no rank floor"
                    )
                floor = max(
                    float(state_check["relative_spectral_error_floor"]),
                    float(stage1_check["relative_spectral_error_floor"]),
                )
                jacobian_floors.append(floor)
                rank_rows.append(
                    {
                        "regime": regime,
                        "stratum": stratum,
                        "range_index": range_index,
                        "range_rate_index": rate_index,
                        "state_transition": state_check,
                        "stage1_parameter": stage1_check,
                        "conservative_relative_error_floor": floor,
                        "rank_cutoff_minimum": 1000.0 * floor,
                    }
                )
        relative_rank_cutoff = 1000.0 * max(jacobian_floors)
        delta_j_columns = np.max(
            np.asarray([row["columns"] for row in stage1_delta_j_rows], dtype=np.float64),
            axis=0,
        )
        delta_j_sources = [
            {
                "regime": row["regime"],
                "range_index": row["range_index"],
                "range_rate_index": row["range_rate_index"],
            }
            for column in range(6)
            for row in [max(stage1_delta_j_rows, key=lambda item: float(item["columns"][column]))]
        ]
        if not math.isfinite(relative_rank_cutoff) or relative_rank_cutoff <= 0.0:
            raise RuntimeError("Jacobian rank cutoff could not be frozen")
        _checkpoint_preflight(
            output,
            4,
            "jacobian-rank-oracle",
            {
                "strata": rank_rows,
                "relative_error_floor": max(jacobian_floors),
                "relative_rank_cutoff": relative_rank_cutoff,
                "stage1_deltaJ_j_absolute_l2": delta_j_columns.tolist(),
                "stage1_deltaJ_j_sources": delta_j_sources,
                "rule": "1000x conservative measured relative Jacobian error floor",
            },
        )

        # Corrected scalar versus production batches on the predeclared
        # stratified subset. Indices 5, 10 and 17 are withheld per regime.
        initial_pairs = config["scalar_parity"]["initial_cells_per_regime"]
        calibration_indices = set(config["scalar_parity"]["calibration_pair_indices_per_regime"])
        withheld_indices = set(config["scalar_parity"]["withheld_pair_indices_per_regime"])
        ranges = np.geomspace(0.01, 50.0, 128)
        rates = np.linspace(-80.0, 80.0, 128)
        parity_rows = []
        grouped_pairs: dict[tuple[str, int], list[tuple[int, int, int]]] = defaultdict(list)
        for regime in regimes:
            for pair_index, (range_index, rate_index) in enumerate(initial_pairs):
                grouped_pairs[(regime, int(range_index))].append(
                    (pair_index, int(range_index), int(rate_index))
                )
        standard_records: dict[tuple[str, int, int], object] = {}
        scalar_initial_records: dict[tuple[str, int, int], object] = {}
        for (regime, range_index), pairs in grouped_pairs.items():
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            selected_rates = np.asarray([rates[rate_index] for _, _, rate_index in pairs])
            work = fit_initial_range_row(
                original,
                attributable,
                float(ranges[range_index]),
                selected_rates,
                assets,
                relative_rank_cutoff=relative_rank_cutoff,
            )
            for local_index, (pair_index, ri, rri) in enumerate(pairs):
                batched_record = work.records[local_index]
                scalar_record = fit_initial_range_cell(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                )
                key = (regime, ri, rri)
                standard_records[key] = batched_record
                scalar_initial_records[key] = scalar_record
                difference = _fit_difference(batched_record, scalar_record, observer_pair, assets)
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "pair_index": pair_index,
                        "role": "calibration" if pair_index in calibration_indices else "withheld",
                        "scalar_fallback": local_index in work.fallback_cell_indices,
                        "scalar": _serialize_record(scalar_record),
                        "batched": _serialize_record(batched_record),
                    }
                )
                parity_rows.append(difference)

        initial_parity_artifact = {
            "schema_name": "phase06_initial_scalar_batch_parity",
            "schema_version": 1,
            "role": "calibration_unarmed_diagnostic_not_the_optimizer_parity_gate",
            "numerical_floor_armed": False,
            "rows": parity_rows,
        }
        _atomic_json(output / "preflight-stage-05-initial-parity.json", initial_parity_artifact)
        initial_parity_sha256 = _sha256_file(output / "preflight-stage-05-initial-parity.json")
        _checkpoint_preflight(
            output,
            5,
            "initial-scalar-batched-calibration-unarmed",
            {
                "pair_count": len(parity_rows),
                "regimes": list(regimes),
                "calibration_pair_indices": sorted(calibration_indices),
                "withheld_pair_indices": sorted(withheld_indices),
                "role": "calibration_unarmed_diagnostic_not_the_optimizer_parity_gate",
                "calibration_status_parity_unarmed": all(
                    bool(row["status_match"]) for row in parity_rows
                ),
                "parity_row_count": len(parity_rows),
                "parity_artifact_sha256": initial_parity_sha256,
                "parity_artifact_path": "preflight-stage-05-initial-parity.json",
            },
        )

        # Tightened scalar cells, alternate batch composition, and a refined
        # two-times step subset are prospectively selected in the input file.
        tightened_differences = []
        for regime in regimes:
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            for ri, rri in config["scalar_parity"]["tightened_scalar_cells_per_regime"]:
                default = fit_initial_range_cell(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                )
                tight = fit_initial_range_cell(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    **config["scalar_parity"]["scalar_tightening"],
                )
                difference = _fit_difference(tight, default, observer_pair, assets)
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "actual_record": _serialize_record(tight),
                        "reference_record": _serialize_record(default),
                    }
                )
                tightened_differences.append(difference)

        refined_differences = []
        alternate_shape_differences = []
        for regime in regimes:
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            for ri, rri in ((0, 0), (64, 64), (127, 127)):
                reference = standard_records[(regime, ri, rri)]
                base_work = fit_initial_range_row(
                    original,
                    attributable,
                    float(ranges[ri]),
                    np.asarray([rates[rri]]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    base_step_seconds=10800.0,
                )
                refined = base_work.records[0]
                difference = _fit_difference(refined, reference, observer_pair, assets)
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "actual_record": _serialize_record(refined),
                        "reference_record": _serialize_record(reference),
                    }
                )
                refined_differences.append(difference)
                alternate_work = fit_initial_range_row(
                    original,
                    attributable,
                    float(ranges[ri]),
                    np.asarray([rates[rri]]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                )
                alternate = alternate_work.records[0]
                shape_diff = _fit_difference(alternate, reference, observer_pair, assets)
                shape_diff.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "actual_record": _serialize_record(alternate),
                        "reference_record": _serialize_record(reference),
                    }
                )
                alternate_shape_differences.append(shape_diff)

        floating_floor = 1e-12
        initial_noise_calibration = []
        initial_noise_withheld = []
        for regime in regimes:
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            for pair_index, (ri, rri) in enumerate(initial_pairs):
                paths = _identical_initial_residual_paths(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                )
                values = tuple(paths.values())
                pairwise = [
                    float(np.linalg.norm(left - right))
                    for index, left in enumerate(values)
                    for right in values[index + 1 :]
                ]
                row = {
                    "regime": regime,
                    "range_index": int(ri),
                    "range_rate_index": int(rri),
                    "pair_index": pair_index,
                    "paths": {name: residual.tolist() for name, residual in paths.items()},
                    "maximum_pairwise_residual_l2": max(pairwise, default=0.0),
                    "objective_differences": [
                        {
                            "path_a": name_a,
                            "path_b": name_b,
                            "absolute_delta_chi2": abs(
                                float(residual_a @ residual_a) - float(residual_b @ residual_b)
                            ),
                            "residual_norm_a": float(np.linalg.norm(residual_a)),
                            "residual_norm_b": float(np.linalg.norm(residual_b)),
                        }
                        for index, (name_a, residual_a) in enumerate(paths.items())
                        for name_b, residual_b in list(paths.items())[index + 1 :]
                    ],
                }
                (
                    initial_noise_calibration
                    if pair_index in calibration_indices
                    else initial_noise_withheld
                ).append(row)
        maximum_pairwise_delta = max(
            row["maximum_pairwise_residual_l2"] for row in initial_noise_calibration
        )
        delta_r = max(10.0 * maximum_pairwise_delta, floating_floor)
        objective_noise_rows = [
            objective
            for row in initial_noise_calibration
            for objective in row["objective_differences"]
        ]
        m_chi = max(
            (
                max(
                    0.0,
                    item["absolute_delta_chi2"]
                    - 2.0 * item["residual_norm_a"] * delta_r
                    - delta_r * delta_r,
                    item["absolute_delta_chi2"]
                    - 2.0 * item["residual_norm_b"] * delta_r
                    - delta_r * delta_r,
                )
                for item in objective_noise_rows
            ),
            default=0.0,
        )
        withheld_residual_deltas = [
            float(row["maximum_pairwise_residual_l2"]) for row in initial_noise_withheld
        ]
        withheld_objective_differences = [
            (
                float(item["absolute_delta_chi2"]),
                max(float(item["residual_norm_a"]), float(item["residual_norm_b"])),
            )
            for row in initial_noise_withheld
            for item in row["objective_differences"]
        ]
        withheld_ok = (
            len(initial_noise_withheld) == len(regimes) * len(withheld_indices)
            and bool(withheld_residual_deltas)
            and max(withheld_residual_deltas) <= delta_r
        )
        withheld_objective_ok = bool(withheld_objective_differences) and all(
            discrepancy <= 2.0 * residual_norm * delta_r + delta_r * delta_r + m_chi
            for discrepancy, residual_norm in withheld_objective_differences
        )
        margin_calibration_rows = (
            [row for row in parity_rows if row["role"] == "calibration"]
            + tightened_differences
            + refined_differences
            + alternate_shape_differences
        )
        hill_margin_delta = max(
            10.0
            * max(
                (
                    float(row["earth_hill_margin_absolute_delta_km"])
                    for row in margin_calibration_rows
                    if row["earth_hill_margin_absolute_delta_km"] is not None
                ),
                default=0.0,
            ),
            1e-6,
        )
        energy_margin_delta = max(
            10.0
            * max(
                (
                    float(row["heliocentric_energy_absolute_delta_km2_s2"])
                    for row in margin_calibration_rows
                    if row["heliocentric_energy_absolute_delta_km2_s2"] is not None
                ),
                default=0.0,
            ),
            1e-12,
        )
        _checkpoint_preflight(
            output,
            6,
            "residual-noise-bound",
            {
                "delta_r_initial": delta_r,
                "maximum_calibration_pairwise_l2": maximum_pairwise_delta,
                "floating_point_floor": floating_floor,
                "m_chi_initial": m_chi,
                "hill_margin_bound_km": hill_margin_delta,
                "energy_margin_bound_km2_s2": energy_margin_delta,
                "identical_parameter_calibration_count": len(initial_noise_calibration),
                "identical_parameter_withheld_count": len(initial_noise_withheld),
                "calibration_method_paths": sorted(initial_noise_calibration[0]["paths"]),
                "calibration_rows": initial_noise_calibration,
            },
        )
        stage1_calibration = []
        stage1_withheld = []
        fine_ranges_for_noise = np.geomspace(0.01, 50.0, 256)
        fine_rates_for_noise = np.linspace(-80.0, 80.0, 256)
        stage1_noise_excluded = []
        stage1_withheld_pair_indices = (1, 2)
        stage1_noise_progress_path = output / "preflight-stage-06a-stage1-residual-noise-bound.json"
        _atomic_json(
            stage1_noise_progress_path,
            {
                "schema_name": "phase06_batched_preflight_stage",
                "schema_version": 1,
                "stage": "6a",
                "name": "stage1-identical-parameter-residual-noise",
                "status": "running",
                "selection_rule": (
                    "one frozen Stage-I Jacobian-oracle seed per regime for calibration; "
                    "the second and third existing Stage-I fixture seeds per regime for "
                    "withheld checks; the first fixture seed is retained for failure/extreme "
                    "parity and is not used as a residual vector if it leaves the chart"
                ),
                "calibration": [],
                "withheld": [],
                "excluded_from_residual_vector_calibration": [],
            },
        )
        for regime in regimes:
            _, _original, full = scenarios[regime]
            attributable = build_attributable(scenarios[regime][1], assets)
            calibration_pair = stage1_rank_seed[regime]
            fixture_pairs = config["scalar_parity"]["stage1_seed_pairs_per_regime"]
            first_extreme = fixture_pairs[0]
            stage1_noise_excluded.append(
                {
                    "regime": regime,
                    "fixture_pair_index": 0,
                    "range_index": first_extreme[0],
                    "range_rate_index": first_extreme[1],
                    "range_grid_size": len(fine_ranges_for_noise),
                    "range_au": float(fine_ranges_for_noise[first_extreme[0]]),
                    "range_rate_km_s": float(fine_rates_for_noise[first_extreme[1]]),
                    "disposition": "failure_extreme_parity_only",
                    "reason": (
                        "predeclared low-range, negative-extreme-rate fixture may leave the "
                        "observation chart; it remains in full Stage-I failure/extreme parity"
                    ),
                }
            )
            selected_pairs = [
                ("calibration", None, calibration_pair, ranges, rates),
                *[
                    (
                        "withheld",
                        index,
                        fixture_pairs[index],
                        fine_ranges_for_noise,
                        fine_rates_for_noise,
                    )
                    for index in stage1_withheld_pair_indices
                ],
            ]
            for role, fixture_index, pair, range_grid, rate_grid in selected_pairs:
                destination = stage1_calibration if role == "calibration" else stage1_withheld
                seed = seed_state(
                    attributable,
                    float(range_grid[pair[0]]),
                    float(rate_grid[pair[1]]),
                    assets,
                )
                vectors = _identical_stage1_residual_paths(full, seed, assets)
                pairwise = [
                    float(np.linalg.norm(a - b))
                    for i, a in enumerate(vectors.values())
                    for b in list(vectors.values())[i + 1 :]
                ]
                destination.append(
                    {
                        "regime": regime,
                        "role": role,
                        "fixture_pair_index": fixture_index,
                        "range_index": pair[0],
                        "range_rate_index": pair[1],
                        "range_grid_size": len(range_grid),
                        "range_au": float(range_grid[pair[0]]),
                        "range_rate_km_s": float(rate_grid[pair[1]]),
                        "paths": {key: value.tolist() for key, value in vectors.items()},
                        "maximum_pairwise_residual_l2": max(pairwise, default=0.0),
                        "objective_differences": [
                            {
                                "path_a": name_a,
                                "path_b": name_b,
                                "absolute_delta_chi2": abs(float(a @ a) - float(b @ b)),
                                "residual_norm_a": float(np.linalg.norm(a)),
                                "residual_norm_b": float(np.linalg.norm(b)),
                            }
                            for i, (name_a, a) in enumerate(vectors.items())
                            for name_b, b in list(vectors.items())[i + 1 :]
                        ],
                    }
                )
                _atomic_json(
                    stage1_noise_progress_path,
                    {
                        "schema_name": "phase06_batched_preflight_stage",
                        "schema_version": 1,
                        "stage": "6a",
                        "name": "stage1-identical-parameter-residual-noise",
                        "status": "running",
                        "selection_rule": (
                            "one frozen Stage-I Jacobian-oracle seed per regime for calibration; "
                            "the second and third existing Stage-I fixture seeds per regime for "
                            "withheld checks; the first fixture seed is retained for "
                            "failure/extreme parity and is not used as a residual vector if it "
                            "leaves the chart"
                        ),
                        "calibration": stage1_calibration,
                        "withheld": stage1_withheld,
                        "excluded_from_residual_vector_calibration": stage1_noise_excluded,
                    },
                )
        delta_r_stage1 = max(
            10.0 * max(row["maximum_pairwise_residual_l2"] for row in stage1_calibration),
            floating_floor,
        )
        m_chi_stage1 = max(
            (
                max(
                    0.0,
                    item["absolute_delta_chi2"]
                    - 2.0 * item["residual_norm_a"] * delta_r_stage1
                    - delta_r_stage1**2,
                    item["absolute_delta_chi2"]
                    - 2.0 * item["residual_norm_b"] * delta_r_stage1
                    - delta_r_stage1**2,
                )
                for row in stage1_calibration
                for item in row["objective_differences"]
            ),
            default=0.0,
        )
        gradient_uncertainty_by_column = []
        for column, delta_j in enumerate(delta_j_columns):
            jacobian_norms = [
                float(row["jacobian_column_l2"][column]) for row in stage1_delta_j_rows
            ]
            residual_norms = [float(row["baseline_residual_l2"]) for row in stage1_delta_j_rows]
            epsilon_values = [
                jacobian_norm * delta_r_stage1 + float(delta_j) * (residual_norm + delta_r_stage1)
                for jacobian_norm, residual_norm in zip(jacobian_norms, residual_norms, strict=True)
            ]
            gradient_uncertainty_by_column.append(
                {
                    "column_index": column,
                    "deltaJ_j_absolute_l2": float(delta_j),
                    "jacobian_column_l2_min": min(jacobian_norms),
                    "jacobian_column_l2_max": max(jacobian_norms),
                    "baseline_residual_l2_min": min(residual_norms),
                    "baseline_residual_l2_max": max(residual_norms),
                    "epsilon_g_min": min(epsilon_values),
                    "epsilon_g_max": max(epsilon_values),
                }
            )
        stage1_withheld_passed = len(stage1_withheld) == len(regimes) * len(
            stage1_withheld_pair_indices
        ) and all(row["maximum_pairwise_residual_l2"] <= delta_r_stage1 for row in stage1_withheld)
        stage1_withheld_objective_differences = [
            (
                float(item["absolute_delta_chi2"]),
                max(float(item["residual_norm_a"]), float(item["residual_norm_b"])),
            )
            for row in stage1_withheld
            for item in row["objective_differences"]
        ]
        stage1_withheld_objective_passed = bool(stage1_withheld_objective_differences) and all(
            discrepancy <= 2.0 * residual_norm * delta_r_stage1 + delta_r_stage1**2 + m_chi_stage1
            for discrepancy, residual_norm in stage1_withheld_objective_differences
        )
        _atomic_json(
            stage1_noise_progress_path,
            {
                "schema_name": "phase06_batched_preflight_stage",
                "schema_version": 1,
                "stage": "6a",
                "name": "stage1-identical-parameter-residual-noise",
                "status": "complete",
                "selection_rule": (
                    "one frozen Stage-I Jacobian-oracle seed per regime for calibration; "
                    "the second and third existing Stage-I fixture seeds per regime for "
                    "withheld checks; the first fixture seed is retained for failure/extreme "
                    "parity and is not used as a residual vector if it leaves the chart"
                ),
                "delta_r_stage1": delta_r_stage1,
                "m_chi_stage1": m_chi_stage1,
                "gradient_uncertainty_by_column": gradient_uncertainty_by_column,
                "calibration": stage1_calibration,
                "withheld": stage1_withheld,
                "excluded_from_residual_vector_calibration": stage1_noise_excluded,
                "withheld_passed": stage1_withheld_passed,
                "withheld_objective_differences": [
                    {"objective_delta": delta, "residual_norm": norm}
                    for delta, norm in stage1_withheld_objective_differences
                ],
                "withheld_objective_passed": stage1_withheld_objective_passed,
            },
        )
        # Authoritative initial optimizer parity (spec section 4): all 60 frozen rows are
        # rerun with BOTH paths armed, only after delta_r/m_chi/rank cutoff are frozen.
        armed_rows = []
        armed_scalar_initial_records: dict[tuple[str, int, int], object] = {}
        for (regime, range_index), pairs in grouped_pairs.items():
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            selected_rates = np.asarray([rates[rate_index] for _, _, rate_index in pairs])
            armed_work = fit_initial_range_row(
                original,
                attributable,
                float(ranges[range_index]),
                selected_rates,
                assets,
                relative_rank_cutoff=relative_rank_cutoff,
                numerical_floor_delta_r=delta_r,
                numerical_floor_objective_margin=m_chi,
            )
            for local_index, (pair_index, ri, rri) in enumerate(pairs):
                batched_record = armed_work.records[local_index]
                scalar_record = fit_initial_range_cell(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    numerical_floor_delta_r=delta_r,
                    numerical_floor_objective_margin=m_chi,
                )
                armed_scalar_initial_records[(regime, ri, rri)] = scalar_record
                difference = _fit_difference(batched_record, scalar_record, observer_pair, assets)
                difference.update(
                    _armed_parity_evaluation(
                        difference,
                        original,
                        scalar_record,
                        batched_record,
                        delta_r,
                        m_chi,
                        relative_rank_cutoff,
                        hill_margin_delta,
                        energy_margin_delta,
                    )
                )
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "pair_index": pair_index,
                        "role": "calibration" if pair_index in calibration_indices else "withheld",
                        "scalar_fallback": local_index in armed_work.fallback_cell_indices,
                        "scalar": _serialize_record(scalar_record),
                        "batched": _serialize_record(batched_record),
                    }
                )
                armed_rows.append(difference)
        armed_optimizer_parity_passed = len(armed_rows) == 60 and all(
            row["passed"] for row in armed_rows
        )
        armed_artifact = {
            "schema_name": "phase06_initial_scalar_batch_parity_armed",
            "schema_version": 1,
            "role": "authoritative_initial_optimizer_parity",
            "numerical_floor_armed": True,
            "delta_r_initial": delta_r,
            "m_chi_initial": m_chi,
            "relative_rank_cutoff": relative_rank_cutoff,
            "frozen_before_this_pass": True,
            "passed": armed_optimizer_parity_passed,
            "rows": armed_rows,
        }
        _atomic_json(output / "initial-optimizer-parity-armed.json", armed_artifact)
        armed_parity_sha256 = _sha256_file(output / "initial-optimizer-parity-armed.json")
        _checkpoint_preflight(
            output,
            7,
            "initial-armed-optimizer-parity",
            {
                "role": "authoritative_initial_optimizer_parity",
                "row_count": len(armed_rows),
                "passed_row_count": sum(bool(row["passed"]) for row in armed_rows),
                "armed_optimizer_parity_passed": armed_optimizer_parity_passed,
                "convergence_label_counts": {
                    "batched": dict(Counter(row["batched"]["convergence"] for row in armed_rows)),
                    "scalar": dict(Counter(row["scalar"]["convergence"] for row in armed_rows)),
                },
                "maximum_whitened_residual_l2_delta": max(
                    (
                        row["whitened_residual_l2"]
                        for row in armed_rows
                        if row["whitened_residual_l2"] is not None
                    ),
                    default=None,
                ),
                "delta_r_initial": delta_r,
                "failed_rows": [
                    {
                        "regime": row["regime"],
                        "range_index": row["range_index"],
                        "range_rate_index": row["range_rate_index"],
                    }
                    for row in armed_rows
                    if not row["passed"]
                ],
                "artifact_path": "initial-optimizer-parity-armed.json",
                "artifact_sha256": armed_parity_sha256,
            },
        )
        # Authoritative tightened / refined / alternate-shape comparisons: both sides armed
        # with the frozen constants. The unarmed versions above are calibration evidence only.
        armed_tightened_differences = []
        armed_refined_differences = []
        armed_alternate_shape_differences = []
        armed_floor_kwargs = {
            "numerical_floor_delta_r": delta_r,
            "numerical_floor_objective_margin": m_chi,
        }
        for regime in regimes:
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            armed_reference: dict[tuple[int, int], object] = {}

            def armed_default(ri, rri, *, _o=original, _a=attributable, _c=armed_reference):
                if (ri, rri) not in _c:
                    _c[(ri, rri)] = fit_initial_range_cell(
                        _o,
                        _a,
                        float(ranges[ri]),
                        float(rates[rri]),
                        assets,
                        relative_rank_cutoff=relative_rank_cutoff,
                        **armed_floor_kwargs,
                    )
                return _c[(ri, rri)]

            def annotate(difference, ri, rri, actual, reference, *, _regime=regime):
                difference.update(
                    {
                        "regime": _regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "numerical_floor_armed": True,
                        "actual_record": _serialize_record(actual),
                        "reference_record": _serialize_record(reference),
                    }
                )
                return difference

            for ri, rri in config["scalar_parity"]["tightened_scalar_cells_per_regime"]:
                reference = armed_default(ri, rri)
                tight = fit_initial_range_cell(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    **config["scalar_parity"]["scalar_tightening"],
                    **armed_floor_kwargs,
                )
                armed_tightened_differences.append(
                    annotate(
                        _fit_difference(tight, reference, observer_pair, assets),
                        ri,
                        rri,
                        tight,
                        reference,
                    )
                )
            for ri, rri in ((0, 0), (64, 64), (127, 127)):
                reference = armed_default(ri, rri)
                refined = fit_initial_range_row(
                    original,
                    attributable,
                    float(ranges[ri]),
                    np.asarray([rates[rri]]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    base_step_seconds=10800.0,
                    **armed_floor_kwargs,
                ).records[0]
                armed_refined_differences.append(
                    annotate(
                        _fit_difference(refined, reference, observer_pair, assets),
                        ri,
                        rri,
                        refined,
                        reference,
                    )
                )
                alternate = fit_initial_range_row(
                    original,
                    attributable,
                    float(ranges[ri]),
                    np.asarray([rates[rri]]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    **armed_floor_kwargs,
                ).records[0]
                armed_alternate_shape_differences.append(
                    annotate(
                        _fit_difference(alternate, reference, observer_pair, assets),
                        ri,
                        rri,
                        alternate,
                        reference,
                    )
                )
        armed_secondary_rows = (
            armed_tightened_differences
            + armed_refined_differences
            + armed_alternate_shape_differences
        )
        _atomic_json(
            output / "initial-secondary-parity-armed.json",
            {
                "schema_name": "phase06_initial_secondary_parity_armed",
                "schema_version": 1,
                "role": "authoritative_tightened_refined_alternate_shape_parity",
                "numerical_floor_armed": True,
                "delta_r_initial": delta_r,
                "m_chi_initial": m_chi,
                "tightened_scalar": armed_tightened_differences,
                "refined_step": armed_refined_differences,
                "alternate_batch_shape": armed_alternate_shape_differences,
            },
        )

        withheld_margin_rows = [row for row in armed_rows if row["role"] == "withheld"]
        withheld_margin_applicable = []
        withheld_margin_common_failures = []
        withheld_margin_invalid = []
        for row in withheld_margin_rows:
            if row["actual_state_present"] and row["reference_state_present"]:
                withheld_margin_applicable.append(row)
            elif (
                not row["actual_state_present"]
                and not row["reference_state_present"]
                and row["status_match"]
                and row["failure_match"]
                and row["actual_failure"] is not None
            ):
                withheld_margin_common_failures.append(
                    {
                        "regime": row["regime"],
                        "range_index": row["range_index"],
                        "range_rate_index": row["range_rate_index"],
                        "status": row["actual_status"],
                        "failure": row["actual_failure"],
                        "margin_status": "not_applicable_no_state",
                    }
                )
            else:
                withheld_margin_invalid.append(
                    {
                        "regime": row["regime"],
                        "range_index": row["range_index"],
                        "range_rate_index": row["range_rate_index"],
                        "status_match": row["status_match"],
                        "failure_match": row["failure_match"],
                        "actual_state_present": row["actual_state_present"],
                        "reference_state_present": row["reference_state_present"],
                    }
                )
        withheld_margins_passed = (
            len(withheld_margin_rows) == len(regimes) * len(withheld_indices)
            and bool(withheld_margin_applicable)
            and not withheld_margin_invalid
            and all(
                row["earth_hill_margin_absolute_delta_km"] is not None
                and row["earth_hill_margin_absolute_delta_km"] <= hill_margin_delta
                and row["heliocentric_energy_absolute_delta_km2_s2"] is not None
                and row["heliocentric_energy_absolute_delta_km2_s2"] <= energy_margin_delta
                for row in withheld_margin_applicable
            )
        )
        _checkpoint_preflight(
            output,
            7,
            "withheld-parity-validation",
            {
                "delta_r_initial": delta_r,
                "m_chi_initial": m_chi,
                "delta_r_stage1": delta_r_stage1,
                "m_chi_stage1": m_chi_stage1,
                "withheld_residual_deltas": withheld_residual_deltas,
                "withheld_residual_passed": withheld_ok,
                "withheld_objective_passed": withheld_objective_ok,
                "stage1_withheld_residual_passed": stage1_withheld_passed,
                "stage1_withheld_objective_passed": stage1_withheld_objective_passed,
                "withheld_margin_passed": withheld_margins_passed,
                "withheld_margin_applicable_count": len(withheld_margin_applicable),
                "withheld_margin_common_failure_count": len(withheld_margin_common_failures),
                "withheld_margin_common_failures": withheld_margin_common_failures,
                "withheld_margin_invalid_applicability": withheld_margin_invalid,
            },
        )

        threshold_rows = armed_rows + armed_secondary_rows
        residual_threshold_passed = True
        for row in threshold_rows:
            regime = row["regime"]
            original = scenarios[regime][1]
            first_record = row.get("scalar", row.get("reference_record"))
            second_record = row.get("batched", row.get("actual_record"))
            if _identical_typed_failure(row):
                row["residual_gate_threshold_ambiguities"] = []
                continue
            row["residual_gate_threshold_ambiguities"] = _residual_threshold_ambiguities(
                original, first_record, delta_r, m_chi
            ) + _residual_threshold_ambiguities(original, second_record, delta_r, m_chi)
            residual_threshold_passed &= not row["residual_gate_threshold_ambiguities"]
        threshold_ambiguity_free = residual_threshold_passed and all(
            _margins_not_ambiguous(row, hill_margin_delta, energy_margin_delta)
            for row in threshold_rows
        )
        numerical_floor_rows = []
        numerical_floor_parity_passed = True
        for regime in regimes:
            _, original, _full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            for ri, rri in config["scalar_parity"]["tightened_scalar_cells_per_regime"]:
                scalar_floor = fit_initial_range_cell(
                    original,
                    attributable,
                    float(ranges[ri]),
                    float(rates[rri]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    numerical_floor_delta_r=delta_r,
                    numerical_floor_objective_margin=m_chi,
                )
                batched_floor = fit_initial_range_row(
                    original,
                    attributable,
                    float(ranges[ri]),
                    np.asarray([rates[rri]]),
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    numerical_floor_delta_r=delta_r,
                    numerical_floor_objective_margin=m_chi,
                ).records[0]
                difference = _fit_difference(batched_floor, scalar_floor, observer_pair, assets)
                evaluation = _armed_parity_evaluation(
                    difference,
                    original,
                    scalar_floor,
                    batched_floor,
                    delta_r,
                    m_chi,
                    relative_rank_cutoff,
                    hill_margin_delta,
                    energy_margin_delta,
                )
                row_passed = evaluation["passed"]
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        **evaluation,
                        "scalar": _serialize_record(scalar_floor),
                        "batched": _serialize_record(batched_floor),
                    }
                )
                numerical_floor_rows.append(difference)
                numerical_floor_parity_passed &= row_passed
        status_parity = all(bool(row["status_match"]) for row in armed_rows)
        residual_complete = all(row["whitened_residual_l2"] is not None for row in armed_rows)
        output_parity_complete = all(
            row["rank_match"]
            and row["covariance_presence_match"]
            and row["jacobian_relative_spectral_delta"] is not None
            for row in armed_rows
        )
        maximum_jacobian_delta = max(
            (
                float(row["jacobian_relative_spectral_delta"])
                for row in armed_rows
                if row["jacobian_relative_spectral_delta"] is not None
            ),
            default=math.inf,
        )
        jacobian_parity_passed = (
            output_parity_complete and maximum_jacobian_delta <= relative_rank_cutoff
        )
        direction_parity_rows = armed_rows + armed_secondary_rows
        direction_parity_passed = all(_direction_row_passed(row) for row in direction_parity_rows)

        # Scalar-only prequalification of Stage-I complete-fit parity seeds (spec section 8).
        # Pool: the frozen 20-cell initial parity list per regime in retained order. Each
        # candidate uses the corrected, armed scalar initial fit (above) and then the
        # corrected scalar Stage-I fit. No batched Stage-I result is consulted or computed
        # until the selection is frozen below.
        complete_stage1_seeds: dict[str, list[tuple[tuple[int, int], PhysicalState]]] = {}
        prequalified_scalar_stage1: dict[tuple[str, int, int], object] = {}
        prequalification_rows = []
        selection_summaries = []
        for regime in regimes:
            _, _original, full = scenarios[regime]
            candidates = []
            for pair_index, (ri, rri) in enumerate(initial_pairs):
                ri, rri = int(ri), int(rri)
                initial_record = armed_scalar_initial_records[(regime, ri, rri)]
                candidate = {
                    "pair_index": pair_index,
                    "range_index": ri,
                    "range_rate_index": rri,
                    "bucket": _stage1_bucket(ri),
                    "scalar_initial": {
                        "status": initial_record.status,
                        "failure": initial_record.failure,
                        "convergence": initial_record.convergence,
                        "chi2": initial_record.chi2,
                        "state_finite": _finite_state(initial_record.state),
                    },
                    "scalar_stage1": None,
                    "qualifies": False,
                }
                if _finite_state(initial_record.state):
                    stage1_record = fit_stage1_seed(
                        full,
                        initial_record.state,
                        assets,
                        relative_rank_cutoff=relative_rank_cutoff,
                        numerical_floor_delta_r_stage1=delta_r_stage1,
                        numerical_floor_objective_margin_stage1=m_chi_stage1,
                        numerical_floor_deltaJ_j_absolute_l2=delta_j_columns,
                    )
                    prequalified_scalar_stage1[(regime, ri, rri)] = stage1_record
                    candidate["scalar_stage1"] = _serialize_record(stage1_record)
                    candidate["qualifies"] = _stage1_scalar_qualifies(stage1_record)
                candidates.append(candidate)
            chosen: list[int] = []
            for bucket_name, _member in _STAGE1_BUCKETS:
                first = next(
                    (
                        index
                        for index, item in enumerate(candidates)
                        if item["qualifies"] and item["bucket"] == bucket_name
                    ),
                    None,
                )
                if first is not None:
                    chosen.append(first)
            filled_from_pool = []
            for index, item in enumerate(candidates):
                if len(chosen) >= 3:
                    break
                if item["qualifies"] and index not in chosen:
                    chosen.append(index)
                    filled_from_pool.append(index)
            prequalification_rows.append(
                {
                    "regime": regime,
                    "candidates": candidates,
                    "qualifying_count": sum(bool(item["qualifies"]) for item in candidates),
                    "selected_pair_indices": chosen,
                    "slots_filled_from_unused_qualifying_pool_order": filled_from_pool,
                }
            )
            selection_summaries.append(
                {
                    "regime": regime,
                    "qualifying_count": sum(bool(item["qualifies"]) for item in candidates),
                    "selected_initial_cells": [
                        [candidates[index]["range_index"], candidates[index]["range_rate_index"]]
                        for index in chosen
                    ],
                    "buckets": [candidates[index]["bucket"] for index in chosen],
                }
            )
            complete_stage1_seeds[regime] = [
                (
                    (candidates[index]["range_index"], candidates[index]["range_rate_index"]),
                    armed_scalar_initial_records[
                        (
                            regime,
                            candidates[index]["range_index"],
                            candidates[index]["range_rate_index"],
                        )
                    ].state,
                )
                for index in chosen
            ]
            _checkpoint_preflight(
                output,
                7,
                f"stage1-scalar-prequalification-{regime}",
                {"regime": regime, **selection_summaries[-1]},
            )
        selection_record = {
            "schema_name": "phase06_stage1_complete_fit_parity_seed_selection",
            "schema_version": 2,
            "input_fixture_sha256": config_sha,
            "source": (
                "scalar-only prequalification of the frozen 20-cell initial parity pool; "
                "no batched Stage-I output, no latent truth"
            ),
            "selection_rule": (
                "per regime: first scalar-complete candidate in each of buckets "
                "range_index<=8, 16..64, >=80 in frozen pool order; an empty bucket is "
                "filled by the first unused scalar-complete candidate in pool order; "
                "three required; initial scientific status need not be supported"
            ),
            "qualification": (
                "corrected scalar Stage I returns finite state, residual, Jacobian and "
                "covariance and no typed optimizer/evaluation failure"
            ),
            "required_per_regime": 3,
            "delta_r_stage1": delta_r_stage1,
            "m_chi_stage1": m_chi_stage1,
            "relative_rank_cutoff": relative_rank_cutoff,
            "rows": prequalification_rows,
        }
        selection_bytes = (
            json.dumps(selection_record, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode()
        selection_record["selection_sha256"] = _sha256_bytes(selection_bytes)
        _atomic_json(output / "stage1-complete-parity-seed-selection.json", selection_record)
        _checkpoint_preflight(
            output,
            7,
            "stage1-complete-parity-seed-selection",
            {
                "selection_sha256": selection_record["selection_sha256"],
                "selected_counts_per_regime": {
                    row["regime"]: len(row["selected_initial_cells"]) for row in selection_summaries
                },
                "selection": selection_summaries,
                "selection_path": "stage1-complete-parity-seed-selection.json",
                "frozen_before_any_batched_stage1_evaluation": True,
            },
        )
        if any(len(complete_stage1_seeds[regime]) < 3 for regime in regimes):
            raise RuntimeError(
                "stage1_complete_fit_scalar_prequalification_shortfall; HOLD without expanding "
                "the frozen pool; see frozen selection artifact"
            )

        # The fixed fine-grid seed pairs are the separate failure/extreme
        # parity fixture; they are not altered by complete-fit selection.
        fine_grid = 256
        fine_ranges = np.geomspace(0.01, 50.0, fine_grid)
        fine_rates = np.linspace(-80.0, 80.0, fine_grid)
        stage1_rows = []
        stage1_fallbacks = []
        stage1_parity_passed = True
        stage1_convergence_parity_passed = True
        stage1_complete_fit_rows = []
        stage1_complete_fit_parity_passed = True
        stage1_residual_complete = True
        stage1_output_parity_complete = True
        stage1_direction_parity_passed = True
        stage1_jacobian_deltas = []
        stage1_residual_deltas = []
        stage1_complete_fit_counts = Counter()
        stage1_failure_extreme_counts = Counter()
        stage1_gradient_evidence: list[dict] = []
        stage1_jacobian_column_norms: list[np.ndarray] = []
        stage1_residual_norms: list[float] = []
        for regime in regimes:
            _, original, full = scenarios[regime]
            attributable = build_attributable(original, assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            pair_list = config["scalar_parity"]["stage1_seed_pairs_per_regime"]
            seeds = tuple(
                seed_state(attributable, float(fine_ranges[ri]), float(fine_rates[rri]), assets)
                for ri, rri in pair_list
            )
            batch_work = fit_stage1_batch(
                full,
                attributable,
                seeds,
                assets,
                relative_rank_cutoff=relative_rank_cutoff,
                numerical_floor_delta_r_stage1=delta_r_stage1,
                numerical_floor_objective_margin_stage1=m_chi_stage1,
                numerical_floor_deltaJ_j_absolute_l2=delta_j_columns,
            )
            stage1_fallbacks.extend(
                {"regime": regime, "cell_index": int(index)}
                for index in batch_work.fallback_cell_indices
            )
            for local, ((ri, rri), batched_record) in enumerate(
                zip(pair_list, batch_work.records, strict=True)
            ):
                scalar_record = fit_stage1_seed(
                    full,
                    seeds[local],
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    numerical_floor_delta_r_stage1=delta_r_stage1,
                    numerical_floor_objective_margin_stage1=m_chi_stage1,
                    numerical_floor_deltaJ_j_absolute_l2=delta_j_columns,
                )
                difference = _fit_difference(batched_record, scalar_record, observer_pair, assets)
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "fixture_class": "failure_extreme",
                        "scalar_fallback": local in batch_work.fallback_cell_indices,
                        "scalar": _serialize_record(scalar_record),
                        "batched": _serialize_record(batched_record),
                    }
                )
                stage1_rows.append(difference)
                stage1_failure_extreme_counts[regime] += 1
                identical_failed_outcome = bool(
                    difference["state_presence_match"] is True
                    and difference["actual_state_present"] is False
                    and difference["reference_state_present"] is False
                    and difference["failure_match"] is True
                    and difference["covariance_presence_match"] is True
                    and difference["jacobian_presence_match"] is True
                    and difference["residual_presence_match"] is True
                    and difference["rank_match"] is True
                    and difference["actual_failure"] is not None
                    and difference["actual_status"] == difference["reference_status"]
                    and difference["actual_status"] == "rejected"
                )
                stage1_parity_passed &= bool(
                    difference["status_match"] and difference["failure_match"]
                )
                convergence_matches = _convergence_parity(batched_record, scalar_record)
                difference["convergence_parity_under_governed_rule"] = convergence_matches
                stage1_convergence_parity_passed &= convergence_matches
                stage1_residual_complete &= bool(
                    difference["whitened_residual_l2"] is not None or identical_failed_outcome
                )
                stage1_direction_parity_passed &= bool(
                    identical_failed_outcome
                    or (
                        difference["state_direction_delta_arcsec"] is not None
                        and difference["state_direction_delta_arcsec"] <= 0.01
                        and difference["along_track_time_equivalent_seconds"] is not None
                        and abs(difference["along_track_time_equivalent_seconds"]) <= 0.1
                    )
                )
                stage1_output_parity_complete &= bool(
                    (
                        difference["rank_match"]
                        and difference["covariance_presence_match"]
                        and difference["jacobian_presence_match"]
                        and difference["state_presence_match"]
                        and difference["residual_presence_match"]
                        and difference["jacobian_relative_spectral_delta"] is not None
                    )
                    or identical_failed_outcome
                )
                if difference["jacobian_relative_spectral_delta"] is not None:
                    stage1_jacobian_deltas.append(
                        float(difference["jacobian_relative_spectral_delta"])
                    )
                if difference["whitened_residual_l2"] is not None:
                    stage1_residual_deltas.append(float(difference["whitened_residual_l2"]))
                for record in (batched_record, scalar_record):
                    if record.jacobian is not None and record.residual_whitened.size:
                        stage1_jacobian_column_norms.append(np.linalg.norm(record.jacobian, axis=0))
                        stage1_residual_norms.append(
                            float(np.linalg.norm(record.residual_whitened))
                        )

        for regime in regimes:
            _, _original, full = scenarios[regime]
            attributable = build_attributable(scenarios[regime][1], assets)
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            observer_pair = (observer_position, observer_velocity)
            selected = complete_stage1_seeds[regime]
            seeds = tuple(seed for _pair, seed in selected)
            batch_work = fit_stage1_batch(
                full,
                attributable,
                seeds,
                assets,
                relative_rank_cutoff=relative_rank_cutoff,
                numerical_floor_delta_r_stage1=delta_r_stage1,
                numerical_floor_objective_margin_stage1=m_chi_stage1,
                numerical_floor_deltaJ_j_absolute_l2=delta_j_columns,
            )
            for (ri, rri), seed, batched_record in zip(
                [pair for pair, _seed in selected], seeds, batch_work.records, strict=True
            ):
                # The scalar reference was computed during, and frozen with, the
                # prequalification; it is deterministic and reused unchanged.
                scalar_record = prequalified_scalar_stage1[(regime, ri, rri)]
                for family, family_record in (
                    ("batched", batched_record),
                    ("scalar", scalar_record),
                ):
                    evidence = _stage1_gradient_evidence(
                        family_record, seed, attributable, assets, delta_r_stage1, delta_j_columns
                    )
                    if evidence is not None:
                        stage1_gradient_evidence.append(
                            {
                                "regime": regime,
                                "range_index": ri,
                                "range_rate_index": rri,
                                "path": family,
                                **evidence,
                            }
                        )
                difference = _fit_difference(batched_record, scalar_record, observer_pair, assets)
                difference.update(
                    {
                        "regime": regime,
                        "range_index": ri,
                        "range_rate_index": rri,
                        "fixture_class": "complete_fit_from_frozen_initial_output",
                        "scalar": _serialize_record(scalar_record),
                        "batched": _serialize_record(batched_record),
                    }
                )
                difference["convergence_parity_under_governed_rule"] = _convergence_parity(
                    batched_record, scalar_record
                )
                stage1_rows.append(difference)
                stage1_complete_fit_rows.append(difference)
                stage1_complete_fit_counts[regime] += 1
                complete_fit = all(
                    record.state is not None
                    and record.residual_whitened.size > 0
                    and record.jacobian is not None
                    for record in (batched_record, scalar_record)
                )
                stage1_complete_fit_parity_passed &= bool(
                    complete_fit
                    and difference["status_match"]
                    and difference["failure_match"]
                    and difference["convergence_parity_under_governed_rule"]
                    and difference["rank_match"]
                    and difference["covariance_presence_match"]
                    and difference["jacobian_presence_match"]
                    and difference["residual_presence_match"]
                    and difference["jacobian_relative_spectral_delta"] is not None
                )
                stage1_parity_passed &= bool(
                    difference["status_match"] and difference["failure_match"]
                )
                stage1_convergence_parity_passed &= difference[
                    "convergence_parity_under_governed_rule"
                ]
                stage1_residual_complete &= bool(difference["whitened_residual_l2"] is not None)
                stage1_direction_parity_passed &= bool(
                    difference["state_direction_delta_arcsec"] is not None
                    and difference["state_direction_delta_arcsec"] <= 0.01
                    and difference["along_track_time_equivalent_seconds"] is not None
                    and abs(difference["along_track_time_equivalent_seconds"]) <= 0.1
                )
                stage1_output_parity_complete &= bool(
                    difference["rank_match"]
                    and difference["covariance_presence_match"]
                    and difference["jacobian_presence_match"]
                    and difference["state_presence_match"]
                    and difference["residual_presence_match"]
                    and difference["jacobian_relative_spectral_delta"] is not None
                )
                if difference["jacobian_relative_spectral_delta"] is not None:
                    stage1_jacobian_deltas.append(
                        float(difference["jacobian_relative_spectral_delta"])
                    )
                if difference["whitened_residual_l2"] is not None:
                    stage1_residual_deltas.append(float(difference["whitened_residual_l2"]))
                for record in (batched_record, scalar_record):
                    if record.jacobian is not None and record.residual_whitened.size:
                        stage1_jacobian_column_norms.append(np.linalg.norm(record.jacobian, axis=0))
                        stage1_residual_norms.append(
                            float(np.linalg.norm(record.residual_whitened))
                        )

        stage1_norm_matrix = (
            np.asarray(stage1_jacobian_column_norms, dtype=np.float64)
            if stage1_jacobian_column_norms
            else np.empty((0, 6), dtype=np.float64)
        )
        stage1_residual_norm_array = np.asarray(stage1_residual_norms, dtype=np.float64)
        stage1_delta_j_report = []
        parameter_names = (
            "east_offset",
            "north_offset",
            "east_rate",
            "north_rate",
            "log_range",
            "range_rate",
        )
        for column, name in enumerate(parameter_names):
            norms = stage1_norm_matrix[:, column]
            epsilon_values = (
                norms * delta_r_stage1
                + float(delta_j_columns[column]) * (stage1_residual_norm_array + delta_r_stage1)
                if len(norms) == len(stage1_residual_norm_array)
                else np.asarray([], dtype=np.float64)
            )
            source = delta_j_sources[column]
            stage1_delta_j_report.append(
                {
                    "column_index": column,
                    "parameter": name,
                    "deltaJ_j_absolute_l2": float(delta_j_columns[column]),
                    "source_stratum": source,
                    "production_J_column_l2_range": (
                        [float(np.min(norms)), float(np.max(norms))] if len(norms) else None
                    ),
                    "epsilon_g_j_range": (
                        [
                            float(np.min(epsilon_values)),
                            float(np.max(epsilon_values)),
                        ]
                        if len(epsilon_values)
                        else None
                    ),
                }
            )

        gradient_evidence_artifact = {
            "schema_name": "phase06_stage1_near_solution_gradient_evidence",
            "schema_version": 1,
            "role": "evidence_only_no_deltaJ_redesign",
            "delta_r_stage1": delta_r_stage1,
            "deltaJ_j_absolute_l2": delta_j_columns.tolist(),
            "rows": stage1_gradient_evidence,
        }
        _atomic_json(
            output / "stage1-near-solution-gradient-evidence.json", gradient_evidence_artifact
        )
        gradient_evidence_sha256 = _sha256_file(
            output / "stage1-near-solution-gradient-evidence.json"
        )
        stage1_convergence_counts = {
            "complete_fit": {
                path: dict(Counter(row[path]["convergence"] for row in stage1_complete_fit_rows))
                for path in ("batched", "scalar")
            },
            "all_rows": {
                path: dict(Counter(row[path]["convergence"] for row in stage1_rows))
                for path in ("batched", "scalar")
            },
        }
        _checkpoint_preflight(
            output,
            8,
            "stage1-scalar-batched-parity",
            {
                "convergence_mode_counts": stage1_convergence_counts,
                "gradient_evidence_path": "stage1-near-solution-gradient-evidence.json",
                "gradient_evidence_sha256": gradient_evidence_sha256,
                "rows": stage1_rows,
                "complete_fit_rows": stage1_complete_fit_rows,
                "status_parity": stage1_parity_passed,
                "fallbacks": stage1_fallbacks,
                "complete_fit_counts_per_regime": dict(stage1_complete_fit_counts),
                "failure_extreme_counts_per_regime": dict(stage1_failure_extreme_counts),
                "complete_fit_parity_passed": stage1_complete_fit_parity_passed,
            },
        )

        # Actual retarded-epoch dense direction parity on a measured batch.
        dense_case = None
        for regime in regimes:
            candidates = [
                (key, record)
                for key, record in standard_records.items()
                if key[0] == regime and record.state is not None
            ]
            if not candidates:
                continue
            key, record = candidates[len(candidates) // 2]
            _, original, _full = scenarios[regime]
            dense_case = _dense_direction_parity(record.state, original.tai_epochs, assets)
            dense_case.update({"regime": regime, "range_index": key[1], "range_rate_index": key[2]})
            break
        _checkpoint_preflight(
            output,
            9,
            "retarded-dense-output-error-control",
            {
                "dense_case": dense_case,
                "maximum_direction_delta_arcsec_limit": 0.01,
                "maximum_emission_epoch_delta_seconds_limit": 0.1,
            },
        )

        # Compiled-kernel self-tests (A1-A4). Thresholds are the freshly derived constants.
        _compiled.require_single_thread()
        compiled_environment = _compiled.environment_identity()
        a2_selftest = _selftest.scalar_rhs_bitwise_selftest(
            assets, _selftest.scalar_rhs_cases(assets)
        )
        shadow_results = []
        named_results = []
        stage1_axis = [int(v) for v in config["stage1_seeds"]["indices_per_axis"]]
        fine_ranges_st = np.geomspace(0.01, 50.0, 256)
        fine_rates_st = np.linspace(-80.0, 80.0, 256)
        floor_kwargs_stage1 = {
            "numerical_floor_delta_r_stage1": delta_r_stage1,
            "numerical_floor_objective_margin_stage1": m_chi_stage1,
            "numerical_floor_deltaJ_j_absolute_l2": np.asarray(delta_j_columns, dtype=np.float64),
        }
        for regime in regimes:
            _, original, full = scenarios[regime]
            attributable = build_attributable(original, assets)
            all_pairs = [(ri, rri) for ri in stage1_axis for rri in stage1_axis]
            pairs = list(all_pairs[::17])
            for name, ri, rri in _selftest.NAMED_STAGE1_REGRESSIONS:
                if name == regime and (ri, rri) not in pairs:
                    pairs.append((ri, rri))
            seeds = tuple(
                seed_state(
                    attributable, float(fine_ranges_st[ri]), float(fine_rates_st[rri]), assets
                )
                for ri, rri in pairs
            )
            with _selftest.ShadowComparison(
                delta_r_stage1, np.asarray(delta_j_columns), relative_rank_cutoff
            ) as shadow:
                fit_stage1_batch(
                    full,
                    attributable,
                    seeds,
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    **floor_kwargs_stage1,
                )
            shadow_summary = shadow.summary()
            shadow_summary.update({"regime": regime, "family": "stage1", "seeds": len(seeds)})
            shadow_results.append(shadow_summary)
            with _selftest.ShadowComparison(delta_r, None, relative_rank_cutoff) as shadow_initial:
                for ri in (0, 64, 127):
                    fit_initial_range_row(
                        original,
                        attributable,
                        float(ranges[ri]),
                        rates,
                        assets,
                        relative_rank_cutoff=relative_rank_cutoff,
                        numerical_floor_delta_r=delta_r,
                        numerical_floor_objective_margin=m_chi,
                    )
            initial_summary = shadow_initial.summary()
            initial_summary.update({"regime": regime, "family": "initial", "rows": [0, 64, 127]})
            shadow_results.append(initial_summary)
            # Named regressions run on the complete frozen timed Stage-I population.
            if any(name == regime for name, _ri, _rri in _selftest.NAMED_STAGE1_REGRESSIONS):
                population_pairs = all_pairs
                population_seeds = tuple(
                    seed_state(
                        attributable, float(fine_ranges_st[ri]), float(fine_rates_st[rri]), assets
                    )
                    for ri, rri in population_pairs
                )
                population_work = fit_stage1_batch(
                    full,
                    attributable,
                    population_seeds,
                    assets,
                    relative_rank_cutoff=relative_rank_cutoff,
                    **floor_kwargs_stage1,
                )
                by_pair = dict(zip(population_pairs, population_work.records, strict=True))
                for name, ri, rri in _selftest.NAMED_STAGE1_REGRESSIONS:
                    if name != regime:
                        continue
                    record = by_pair[(ri, rri)]
                    named_results.append(
                        {
                            "regime": regime,
                            "range_index": ri,
                            "range_rate_index": rri,
                            "status": record.status,
                            "failure": record.failure,
                            "rank": record.rank,
                            "convergence": record.convergence,
                            "attempted_steps": record.attempted_steps,
                            "accepted_steps": record.accepted_steps,
                            "expected_hard": list(
                                _selftest.NAMED_STAGE1_EXPECTED_HARD[(regime, ri, rri)]
                            ),
                            "passed": (record.status, record.failure, record.rank)
                            == _selftest.NAMED_STAGE1_EXPECTED_HARD[(regime, ri, rri)]
                            and record.convergence in ("ordinary", "converged_numerical_floor"),
                        }
                    )
        compiled_self_test_passed = bool(
            a2_selftest["passed"]
            and shadow_results
            and all(item["passed"] for item in shadow_results)
            and len(named_results) == len(_selftest.NAMED_STAGE1_REGRESSIONS)
            and all(item["passed"] for item in named_results)
        )
        constant_growth = {
            "delta_r_initial": delta_r / ATTEMPT15_CONSTANTS["delta_r_initial"],
            "delta_r_stage1": delta_r_stage1 / ATTEMPT15_CONSTANTS["delta_r_stage1"],
            "relative_rank_cutoff": relative_rank_cutoff
            / ATTEMPT15_CONSTANTS["relative_rank_cutoff"],
            "deltaJ_j": [
                float(new) / old
                for new, old in zip(delta_j_columns, ATTEMPT15_CONSTANTS["deltaJ_j"], strict=True)
            ],
        }
        flattened_growth = [
            constant_growth["delta_r_initial"],
            constant_growth["delta_r_stage1"],
            constant_growth["relative_rank_cutoff"],
            *constant_growth["deltaJ_j"],
        ]
        constants_growth_ok = all(value <= 2.0 for value in flattened_growth)
        compiled_artifact = {
            "schema_name": "phase06_compiled_kernel_self_tests",
            "schema_version": 1,
            "environment": compiled_environment,
            "a2_scalar_rhs_bitwise": a2_selftest,
            "shadow_comparison": shadow_results,
            "named_regressions": named_results,
            "constants_growth_vs_attempt15": constant_growth,
            "constants_growth_within_2x": constants_growth_ok,
            "passed": compiled_self_test_passed,
        }
        _atomic_json(output / "compiled-kernel-self-tests.json", compiled_artifact)
        _checkpoint_preflight(
            output,
            9,
            "compiled-kernel-self-tests",
            {
                "passed": compiled_self_test_passed,
                "constants_growth_within_2x": constants_growth_ok,
                "constants_growth_vs_attempt15": constant_growth,
                "a2_cases": a2_selftest["cases"],
                "a2_passed": a2_selftest["passed"],
                "shadow_calls": sum(item["calls"] for item in shadow_results),
                "shadow_cells": sum(item["cells"] for item in shadow_results),
                "named_regressions": named_results,
                "artifact_path": "compiled-kernel-self-tests.json",
                "environment_numba": compiled_environment["numba"],
            },
        )

        historical = _load_historical_rows(config)
        selected_historical_count = sum(
            (regime, ri, rri) in historical
            for regime in regimes
            for ri in config["initial_grid"]["range_row_indices"]
            for rri in range(128)
        )
        if (
            selected_historical_count
            != config["historical_scalar_baseline"]["selected_rows_expected"]
        ):
            raise RuntimeError(
                "historical baseline selected-row coverage differs from frozen input"
            )
        historical_status_differences = Counter()
        for regime in regimes:
            for ri in config["initial_grid"]["range_row_indices"]:
                for rri in range(128):
                    old = historical.get((regime, ri, rri))
                    if old is None:
                        continue
                    # The small fresh subset is the corrected scalar oracle;
                    # this comparison remains historical context only.
                    fresh = next(
                        (
                            row
                            for row in armed_rows
                            if row["regime"] == regime
                            and row["range_index"] == ri
                            and row["range_rate_index"] == rri
                        ),
                        None,
                    )
                    if fresh and old["status"] != fresh["reference_status"]:
                        historical_status_differences[
                            f"{regime}:{old['status']}->{fresh['reference_status']}"
                        ] += 1

        passed = (
            armed_optimizer_parity_passed
            and status_parity
            and residual_complete
            and withheld_ok
            and withheld_objective_ok
            and stage1_withheld_passed
            and stage1_withheld_objective_passed
            and withheld_margins_passed
            and threshold_ambiguity_free
            and numerical_floor_parity_passed
            and dense_case is not None
            and dense_case["maximum_direction_delta_arcsec"] <= 0.01
            and dense_case["maximum_emission_epoch_delta_seconds"] <= 0.1
            and dense_case["final_state_and_sensitivity_embedded_controls_passed"]
            and stage1_parity_passed
            and stage1_convergence_parity_passed
            and stage1_residual_complete
            and stage1_direction_parity_passed
            and jacobian_parity_passed
            and direction_parity_passed
            and stage1_output_parity_complete
            and stage1_complete_fit_parity_passed
            and all(stage1_complete_fit_counts[regime] >= 3 for regime in regimes)
            and all(stage1_failure_extreme_counts[regime] >= 2 for regime in regimes)
            and max(stage1_jacobian_deltas, default=math.inf) <= relative_rank_cutoff
            and compiled_self_test_passed
            and constants_growth_ok
        )
        stage_checkpoints = []
        for path in sorted(output.glob("preflight-stage-*.json")):
            checkpoint = json.loads(path.read_text())
            if (
                checkpoint.get("schema_name") != "phase06_batched_preflight_stage"
                or "stage_wall_seconds" not in checkpoint
                or "stage_process_cpu_seconds" not in checkpoint
            ):
                continue
            stage_checkpoints.append(
                {
                    "path": path.name,
                    "stage": checkpoint["stage"],
                    "name": checkpoint["name"],
                    "stage_wall_seconds": checkpoint["stage_wall_seconds"],
                    "stage_process_cpu_seconds": checkpoint["stage_process_cpu_seconds"],
                    "stage_warning_over_20_minutes": checkpoint["stage_warning_over_20_minutes"],
                }
            )
        result = {
            "schema_name": "phase06_batched_preflight",
            "schema_version": 1,
            "status": "preflight_passed" if passed else "HOLD",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "identity": identity,
            "input_fixture": {"path": str(CONFIG_PATH.relative_to(ROOT)), "sha256": config_sha},
            "pinned_environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "jplephem": __import__("jplephem").__version__,
                "dtype": "float64",
                "thread_environment": {
                    key: os.environ.get(key)
                    for key in (
                        "OPENBLAS_NUM_THREADS",
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                    )
                },
            },
            "solver_coefficients": coefficient_id,
            "matched_kernel_timing": kernel_timing,
            "packed_spk": {
                "body_order": list(BODY_FORCE_ORDER),
                "epoch_count_including_record_boundaries": len(packed_ordered),
                "maximum_position_error_m": max(packed_errors_m, default=0.0),
                "limit_m": 1.0,
                "testpo_440": testpo,
            },
            "jacobian_rank": {
                "strata": rank_rows,
                "relative_error_floor": max(jacobian_floors),
                "relative_rank_cutoff": relative_rank_cutoff,
                "rule": "1000 times maximum conservative measured spectral error floor",
            },
            "residual_error_bound": {
                "calibration_pair_indices_per_regime": sorted(calibration_indices),
                "withheld_pair_indices_per_regime": sorted(withheld_indices),
                "maximum_calibration_pairwise_l2": maximum_pairwise_delta,
                "floating_point_floor": floating_floor,
                "delta_r": delta_r,
                "delta_r_initial": delta_r,
                "objective_ambiguity_formula": "2*||r||_2*delta_r + delta_r^2",
                "m_chi": m_chi,
                "m_chi_initial": m_chi,
                "initial_identical_parameter_calibration": initial_noise_calibration,
                "initial_identical_parameter_withheld": initial_noise_withheld,
                "withheld_maximum_l2": max(withheld_residual_deltas, default=None),
                "withheld_bound_passed": withheld_ok,
                "withheld_objective_bound_passed": withheld_objective_ok,
                "withheld_objective_discrepancies": [
                    {"objective_delta": item[0], "scalar_residual_l2": item[1]}
                    for item in withheld_objective_differences
                ],
                "earth_hill_margin_bound_km": hill_margin_delta,
                "heliocentric_energy_margin_bound_km2_s2": energy_margin_delta,
                "withheld_physical_margin_bound_passed": withheld_margins_passed,
                "scientific_threshold_ambiguity_free": threshold_ambiguity_free,
                "residual_threshold_ambiguity_free": residual_threshold_passed,
                "numerical_floor_scalar_batch_parity_passed": numerical_floor_parity_passed,
                "numerical_floor_scalar_batch_parity": numerical_floor_rows,
                "scalar_tightening": armed_tightened_differences,
                "refined_step": armed_refined_differences,
                "alternate_batch_shape": armed_alternate_shape_differences,
                "scalar_tightening_calibration_unarmed": tightened_differences,
                "refined_step_calibration_unarmed": refined_differences,
                "alternate_batch_shape_calibration_unarmed": alternate_shape_differences,
                "initial_scalar_batch_calibration_unarmed": parity_rows,
                "initial_scalar_batch_calibration_unarmed_status_parity": all(
                    bool(row["status_match"]) for row in parity_rows
                ),
                "initial_scalar_batch_parity": armed_rows,
                "initial_scalar_batch_parity_role": "authoritative_armed_after_freeze",
                "initial_armed_optimizer_parity_passed": armed_optimizer_parity_passed,
                "initial_armed_parity_artifact_path": "initial-optimizer-parity-armed.json",
                "initial_armed_parity_artifact_sha256": armed_parity_sha256,
                "initial_armed_convergence_label_counts": {
                    "batched": dict(Counter(row["batched"]["convergence"] for row in armed_rows)),
                    "scalar": dict(Counter(row["scalar"]["convergence"] for row in armed_rows)),
                },
                "initial_parity_row_count": len(armed_rows),
                "initial_calibration_artifact_sha256": initial_parity_sha256,
                "initial_calibration_artifact_path": "preflight-stage-05-initial-parity.json",
                "initial_calibration_convergence_label_counts": {
                    "batched": dict(Counter(row["batched"]["convergence"] for row in parity_rows)),
                    "scalar": dict(Counter(row["scalar"]["convergence"] for row in parity_rows)),
                },
                "status_parity_passed": status_parity,
                "complete_residuals_available": residual_complete,
                "complete_state_jacobian_covariance_parity": output_parity_complete,
                "maximum_jacobian_relative_spectral_delta": maximum_jacobian_delta,
                "jacobian_parity_tolerance": relative_rank_cutoff,
                "jacobian_parity_passed": jacobian_parity_passed,
                "tightened_refined_direction_and_along_track_parity_passed": direction_parity_passed,
            },
            "stage1_residual_error_bound": {
                "delta_r_stage1": delta_r_stage1,
                "m_chi_stage1": m_chi_stage1,
                "gradient_uncertainty_by_column": gradient_uncertainty_by_column,
                "calibration": stage1_calibration,
                "withheld": stage1_withheld,
                "withheld_residual_passed": stage1_withheld_passed,
                "withheld_objective_passed": stage1_withheld_objective_passed,
                "deltaJ_j_absolute_l2": delta_j_columns.tolist(),
                "deltaJ_j_sources": delta_j_sources,
                "deltaJ_j_by_parameter": stage1_delta_j_report,
            },
            "compiled_kernel_self_tests": {
                "path": "compiled-kernel-self-tests.json",
                "passed": compiled_self_test_passed,
                "environment": compiled_environment,
                "constants_growth_vs_attempt15": constant_growth,
                "constants_growth_within_2x": constants_growth_ok,
            },
            "stage1_scalar_batch_parity": stage1_rows,
            "stage1_complete_fit_parity": stage1_complete_fit_rows,
            "stage1_complete_fit_parity_passed": stage1_complete_fit_parity_passed,
            "stage1_complete_fit_counts_per_regime": dict(stage1_complete_fit_counts),
            "stage1_failure_extreme_counts_per_regime": dict(stage1_failure_extreme_counts),
            "stage1_complete_seed_selection": {
                "path": "stage1-complete-parity-seed-selection.json",
                "selection_sha256": selection_record["selection_sha256"],
                "counts_per_regime": dict(stage1_complete_fit_counts),
                "selection": selection_summaries,
                "protocol": "scalar_only_prequalification_frozen_before_batched_stage1",
            },
            "stage1_convergence_mode_counts": stage1_convergence_counts,
            "stage1_near_solution_gradient_evidence": {
                "path": "stage1-near-solution-gradient-evidence.json",
                "sha256": gradient_evidence_sha256,
            },
            "stage1_deltaJ_j_by_parameter": stage1_delta_j_report,
            "stage1_convergence_label_counts": {
                "batched": dict(Counter(row["batched"]["convergence"] for row in stage1_rows)),
                "scalar": dict(Counter(row["scalar"]["convergence"] for row in stage1_rows)),
            },
            "stage1_scalar_batch_parity_passed": stage1_parity_passed,
            "stage1_convergence_parity_passed": stage1_convergence_parity_passed,
            "stage1_complete_residuals_available": stage1_residual_complete,
            "stage1_complete_state_jacobian_covariance_parity": stage1_output_parity_complete,
            "stage1_maximum_jacobian_relative_spectral_delta": max(
                stage1_jacobian_deltas, default=None
            ),
            "stage1_state_direction_and_along_track_parity_passed": stage1_direction_parity_passed,
            "stage1_maximum_whitened_residual_l2_delta": max(stage1_residual_deltas, default=None),
            "stage1_refinement_fallbacks": stage1_fallbacks,
            "dense_output_at_retarded_observation_epochs": dense_case,
            "historical_baseline": {
                "compressed_sha256": config["historical_scalar_baseline"]["compressed_sha256"],
                "uncompressed_sha256": config["historical_scalar_baseline"]["uncompressed_sha256"],
                "total_rows": len(historical),
                "selected_rows_with_history": selected_historical_count,
                "selected_rows_without_history": 6144 - selected_historical_count,
                "status_differences_in_fresh_scalar_subset": dict(historical_status_differences),
                "limitation": "historical rows are status/cost context only; corrected scalar is the fresh parity oracle",
            },
            "issues": []
            if passed
            else [
                label
                for label, condition in (
                    ("armed_initial_optimizer_parity_failed", armed_optimizer_parity_passed),
                    ("scalar_batch_status_mismatch", status_parity),
                    ("missing_complete_residual_parity", residual_complete),
                    (
                        "state_jacobian_covariance_parity_failed",
                        output_parity_complete and jacobian_parity_passed,
                    ),
                    (
                        "tightened_refined_angle_or_along_track_parity_failed",
                        direction_parity_passed,
                    ),
                    ("withheld_delta_r_validation_failed", withheld_ok),
                    ("withheld_objective_bound_failed", withheld_objective_ok),
                    ("withheld_physical_margin_bound_failed", withheld_margins_passed),
                    ("physical_threshold_ambiguity", threshold_ambiguity_free),
                    ("numerical_floor_scalar_batch_parity_failed", numerical_floor_parity_passed),
                    (
                        "retarded_dense_direction_or_embedded_error_failed",
                        dense_case is not None
                        and dense_case["maximum_direction_delta_arcsec"] <= 0.01
                        and dense_case["maximum_emission_epoch_delta_seconds"] <= 0.1
                        and dense_case["final_state_and_sensitivity_embedded_controls_passed"],
                    ),
                    ("stage1_status_parity_failed", stage1_parity_passed),
                    ("stage1_complete_fit_parity_failed", stage1_complete_fit_parity_passed),
                    ("stage1_convergence_parity_failed", stage1_convergence_parity_passed),
                    ("stage1_residual_parity_missing", stage1_residual_complete),
                    (
                        "stage1_direction_or_along_track_parity_failed",
                        stage1_direction_parity_passed,
                    ),
                    (
                        "stage1_state_jacobian_covariance_parity_failed",
                        stage1_output_parity_complete,
                    ),
                    (
                        "stage1_jacobian_parity_failed",
                        max(stage1_jacobian_deltas, default=math.inf) <= relative_rank_cutoff,
                    ),
                    ("compiled_kernel_self_test_failed", compiled_self_test_passed),
                    (
                        "numerical_constant_growth_over_2x_requires_review",
                        constants_growth_ok,
                    ),
                )
                if not condition
            ],
            "progressive_stage_accounting": stage_checkpoints,
            "benchmark_execution_started": False,
        }
        _atomic_json(output / "preflight.json", result)
        _checkpoint_preflight(
            output,
            10,
            "final-disposition",
            {
                "status": result["status"],
                "issues": result["issues"],
                "identity": identity,
            },
        )
        return result
    except BaseException as error:
        _write_preflight_failure(output, identity, error)
        raise


def _dense_direction_parity(state: PhysicalState, epochs_tai: tuple[Time, ...], assets) -> dict:
    scalar = propagate(state, tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai), assets)
    scale = np.diag([1.0 / AU_KM] * 3 + [1.0 / 30.0] * 3)
    inverse = np.linalg.inv(scale)
    sensitivity = (scale @ np.eye(6) @ inverse)[None, :, :]
    offsets = np.asarray(
        [(assets.tdb_from_tai(epoch) - state.epoch_tdb).to_value("sec") for epoch in epochs_tai]
    )
    span = float(np.max(np.abs(offsets), initial=0.0))
    range_bound = (
        float(np.linalg.norm(state.position_barycentric_km))
        + float(np.linalg.norm(state.velocity_barycentric_km_s)) * span
        + 2.0 * AU_KM
    )
    low = np.asarray([offsets.min() - range_bound / C_KM_S - 120.0])
    high = np.full(1, offsets.max() + 1e-3)
    batched = integrate_batched(
        state.position_barycentric_km[None, :],
        state.velocity_barycentric_km_s[None, :],
        np.asarray([float(state.epoch_tdb.jd1)]),
        np.asarray([float(state.epoch_tdb.jd2)]),
        sensitivity,
        low,
        high,
        assets,
    )
    if batched.fallback_indices:
        raise RuntimeError("dense validation state required scalar refinement fallback")
    angular_errors = []
    emission_errors = []
    for index, epoch in enumerate(epochs_tai):
        observer, _, _ = assets.observer_state(epoch)
        reference = predict_observation(scalar, epoch, observer, assets)
        offset = offsets[index]
        emission = offset - np.linalg.norm(state.position_barycentric_km - observer) / C_KM_S
        for _ in range(12):
            value, _ = batched.sample(np.asarray([emission]))
            position = value[0, :3] * AU_KM
            updated = offset - np.linalg.norm(position - observer) / C_KM_S
            if abs(updated - emission) <= 1e-6:
                emission = updated
                break
            emission = updated
        else:
            raise RuntimeError("batched dense light-time validation did not converge")
        value, _ = batched.sample(np.asarray([emission]))
        unit = value[0, :3] * AU_KM - observer
        unit /= np.linalg.norm(unit)
        angle = math.atan2(
            float(np.linalg.norm(np.cross(unit, reference.unit_icrs))),
            float(unit @ reference.unit_icrs),
        )
        angular_errors.append(angle / ARCSEC_RAD)
        emission_errors.append(abs(emission - reference.emission_offset_seconds))
    final_bucket_checks = {}
    for item in batched.bucket_history:
        for local, cell_index in enumerate(item.cell_indices):
            final_bucket_checks[(cell_index, item.direction)] = (
                cell_index not in item.failed_indices
                and item.maximum_state_error_by_cell[local] <= 1.0
                and item.maximum_sensitivity_error_by_cell[local] <= 1.0
            )
    embedded_controls_passed = all(
        final_bucket_checks.get((0, direction), False) for direction in ("forward", "backward")
    )
    return {
        "maximum_direction_delta_arcsec": max(angular_errors, default=0.0),
        "maximum_emission_epoch_delta_seconds": max(emission_errors, default=0.0),
        "observation_count": len(epochs_tai),
        "fallback_indices": list(batched.fallback_indices),
        "final_state_and_sensitivity_embedded_controls_passed": embedded_controls_passed,
        "bucket_history": [
            {
                "direction": item.direction,
                "factor": item.factor,
                "cell_indices": list(item.cell_indices),
                "failed_indices": list(item.failed_indices),
                "state_error_norm_peak": max(item.maximum_state_error_by_cell, default=0.0),
                "sensitivity_error_norm_peak": max(
                    item.maximum_sensitivity_error_by_cell, default=0.0
                ),
            }
            for item in batched.bucket_history
        ],
    }


def _cell_payload(
    regime: str, ri: int, rri: int, range_au: float, rate: float, record, assets
) -> dict:
    result = {
        "regime": regime,
        "range_index": ri,
        "range_rate_index": rri,
        "range_au": range_au,
        "range_rate_km_s": rate,
        **_serialize_record(record),
    }
    if record.state is not None:
        geo, hill, energy = earth_hill_and_energy(record.state, record.state.epoch_tdb, assets)
        result["geocentric_distance_km"] = geo
        result["earth_hill_radius_km"] = hill
        result["earth_hill_margin_km"] = geo - hill
        result["heliocentric_specific_energy_km2_s2"] = energy
    return result


def _attributed_batch_cost(work, cell_count: int) -> tuple[list[float], dict]:
    """Allocate operation CPU to active cells and reconcile to process CPU.

    Shared batched CPU (operation CPU minus the scalar-fallback CPU it contains) is split over
    the participating active cells. Scalar-fallback CPU is charged directly to the triggering
    cell. The fit bookkeeping remainder is split over all cells, as before.
    """
    attributed = np.zeros(cell_count, dtype=np.float64)
    operations = []
    shared_allocated = 0.0
    fallback_allocated = 0.0
    for operation in work.shared_operations:
        raw_ids = str(operation["active_cell_indices"])
        ids = [int(value) for value in raw_ids.split(",") if value]
        cpu = float(operation["cpu_seconds"])
        fallback_cpu = min(float(operation.get("fallback_cpu_seconds", 0.0)), cpu)
        if ids:
            attributed[ids] += (cpu - fallback_cpu) / len(ids)
            shared_allocated += cpu - fallback_cpu
            fallback_allocated += fallback_cpu
        operations.append(dict(operation))
    measured_by_cell = {int(k): float(v) for k, v in work.fallback_cpu_seconds_by_cell.items()}
    measured_total = sum(measured_by_cell.values())
    if measured_total > 0.0:
        scale = fallback_allocated / measured_total
        for cell, seconds in measured_by_cell.items():
            attributed[cell] += seconds * scale
    elif fallback_allocated > 0.0:
        raise RuntimeError("scalar-fallback CPU was measured without a triggering cell")
    allocated = shared_allocated + fallback_allocated
    total = float(work.elapsed_cpu_seconds)
    remainder = total - allocated
    if remainder < -max(1e-6, total * 1e-6):
        raise RuntimeError("batch cost allocation exceeded measured process CPU")
    if cell_count:
        attributed += max(0.0, remainder) / cell_count
    if abs(float(attributed.sum()) - total) > max(1e-6, total * 1e-6):
        raise RuntimeError("per-cell attributed CPU did not reconcile to the batch total")
    return attributed.tolist(), {
        "measured_process_cpu_seconds": total,
        "shared_operation_cpu_seconds": shared_allocated,
        "scalar_fallback_direct_cpu_seconds": fallback_allocated,
        "fit_bookkeeping_cpu_seconds": max(0.0, remainder),
        "attributed_cpu_seconds_sum": float(attributed.sum()),
        "accounting_tolerance_seconds": max(1e-6, total * 1e-6),
        "fallback_cells": sorted(measured_by_cell),
        "fallback_calls": {str(k): int(v) for k, v in work.fallback_calls_by_cell.items()},
        "fallback_failure_types": {
            str(k): list(v) for k, v in work.fallback_failure_types_by_cell.items()
        },
        "batch_composition_digest": work.batch_composition_digest,
        "maximum_batch_size": work.maximum_batch_size,
        "batch_formation_policy": work.batch_formation_policy,
        "shared_operations": operations,
    }


def projection_statistic(rows: list[dict], label: str) -> dict:
    """Frozen per-stratum projection rule (inverted-CDF order statistics, fail closed).

    k = ceil(0.95 n); P_all = k-th smallest attributed CPU; A95 = k-th smallest attempt count;
    T = rows with attempts >= A95; C_tail = mean attributed CPU over T; S = max(P_all, C_tail).
    """
    costs = np.asarray([float(row["attributed_cpu_seconds"]) for row in rows], dtype=np.float64)
    attempts = np.asarray([int(row["attempted_steps"]) for row in rows], dtype=np.int64)
    if len(rows) == 0 or not np.isfinite(costs).all() or np.any(costs < 0.0):
        raise RuntimeError(f"projection_statistic_stratum_invalid:{label}")
    n = len(rows)
    k = math.ceil(0.95 * n)
    ordered_costs = np.sort(costs)
    ordered_attempts = np.sort(attempts)
    p_all = float(ordered_costs[k - 1])
    a95 = int(ordered_attempts[k - 1])
    tail_mask = attempts >= a95
    tail = costs[tail_mask]
    if not len(tail):
        raise RuntimeError(f"projection_statistic_empty_tail:{label}")
    c_tail = float(tail.mean())
    legacy_cells = costs[attempts == a95]
    return {
        "label": label,
        "n": n,
        "k": k,
        "P_all": p_all,
        "A95": a95,
        "tail_count": int(tail_mask.sum()),
        "C_tail": c_tail,
        "tail_max": float(tail.max()),
        "S": max(p_all, c_tail),
        "legacy_exact_attempt_p95_diagnostic_only": (
            float(np.quantile(legacy_cells, 0.95, method="inverted_cdf"))
            if len(legacy_cells)
            else None
        ),
        "legacy_exact_attempt_cell_count": len(legacy_cells),
    }


def _summary_cost(rows: list[dict], label: str = "stratum") -> dict:
    costs = np.asarray([float(row["attributed_cpu_seconds"]) for row in rows], dtype=np.float64)
    attempts = np.asarray([int(row["attempted_steps"]) for row in rows], dtype=np.int64)
    rhs = np.asarray([int(row["rhs_calls"]) for row in rows], dtype=np.int64)
    p95_attempts = math.ceil(float(np.quantile(attempts, 0.95))) if len(attempts) else 0
    same = costs[attempts == p95_attempts]
    return {
        "count": len(rows),
        "cpu_seconds": {
            "sum": float(costs.sum()) if len(costs) else 0.0,
            "p50": float(np.quantile(costs, 0.50)) if len(costs) else None,
            "p95": float(np.quantile(costs, 0.95)) if len(costs) else None,
            "p99": float(np.quantile(costs, 0.99)) if len(costs) else None,
            "p95_at_measured_p95_attempt_count": float(np.quantile(same, 0.95))
            if len(same)
            else None,
            "p95_attempt_count_cells": len(same),
        },
        "attempted_steps": {
            "p50": float(np.quantile(attempts, 0.50)) if len(attempts) else None,
            "p95": p95_attempts,
            "p99": float(np.quantile(attempts, 0.99)) if len(attempts) else None,
        },
        "rhs_calls": {
            "sum": int(rhs.sum()) if len(rhs) else 0,
            "p95": float(np.quantile(rhs, 0.95)) if len(rhs) else None,
        },
        "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
        "convergence_modes": dict(sorted(Counter(row["convergence"] for row in rows).items())),
        "fallback_cells": int(sum(bool(row.get("scalar_fallback")) for row in rows)),
        "fallback_calls": int(sum(int(row.get("fallback_calls", 0)) for row in rows)),
        "fallback_cpu_seconds": float(
            sum(float(row.get("fallback_cpu_seconds", 0.0)) for row in rows)
        ),
        "projection_statistic": projection_statistic(rows, label) if rows else None,
    }


def _verify_benchmark_outputs(output: Path, paths: tuple[Path, ...]) -> dict:
    """Hash and count ordered benchmark outputs for a bounded replay check."""
    started = time.process_time()
    artifacts = []
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"required benchmark artifact is missing: {path.name}")
        digest = hashlib.sha256()
        size = 0
        lines = 0
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
                size += len(block)
                lines += block.count(b"\n")
        artifacts.append(
            {
                "path": path.name,
                "sha256": digest.hexdigest(),
                "size_bytes": size,
                "line_count": lines,
            }
        )
    return {
        "status": "verified",
        "artifacts": artifacts,
        "process_cpu_seconds": time.process_time() - started,
        "semantics": "byte-hash and line-count verification of the ordered frozen microbenchmark ledgers",
    }


def run_benchmark(output: Path) -> dict:
    """Run only the frozen 6,144-cell, 768-seed and envelope checkpoint."""
    global _APPEND_JSONL_CPU_SECONDS
    _freeze_socket_api()
    _compiled.require_single_thread()
    jit_warmup_seconds = 0.0  # measured once the assets exist (compiles or loads every kernel)
    campaign_cpu_start = time.process_time()
    _APPEND_JSONL_CPU_SECONDS = 0.0
    config = json.loads(CONFIG_PATH.read_text())
    _validate_frozen_configuration(config)
    identity = _code_identity()
    preflight_path = output / "preflight.json"
    if not preflight_path.is_file():
        raise RuntimeError("durable numerical preflight must precede timed execution")
    preflight_record = json.loads(preflight_path.read_text())
    if preflight_record.get("status") != "preflight_passed":
        raise RuntimeError("numerical preflight did not pass; timed benchmark is forbidden")
    if preflight_record.get("identity") != identity:
        raise RuntimeError("source, fixture, asset or commit identity changed after preflight")
    assets = open_dynamics_assets(ASSET_MANIFEST, ROOT)
    config_sha = _sha256_file(CONFIG_PATH)
    scenarios = _scenarios(config, assets, config_sha)
    historical = _load_historical_rows(config)
    rank_cutoff = float(preflight_record["jacobian_rank"]["relative_rank_cutoff"])
    # Cold-JIT charge: one tiny armed Stage-I and initial fit exercise (compile or cache-load)
    # every compiled kernel before the campaign clock starts; its CPU is charged separately.
    warm_start = time.process_time()
    _warm_regime = next(iter(config["synthetic_regimes"]))
    _w_attr = build_attributable(scenarios[_warm_regime][1], assets)
    _w_seed = seed_state(_w_attr, 1.0, 0.0, assets)
    fit_stage1_batch(
        scenarios[_warm_regime][2],
        _w_attr,
        (_w_seed,),
        assets,
        relative_rank_cutoff=rank_cutoff,
        max_steps=2,
    )
    fit_initial_range_row(
        scenarios[_warm_regime][1],
        _w_attr,
        1.0,
        np.asarray([0.0]),
        assets,
        relative_rank_cutoff=rank_cutoff,
        numerical_floor_delta_r=float(preflight_record["residual_error_bound"]["delta_r"]),
    )
    jit_warmup_seconds = time.process_time() - warm_start
    _APPEND_JSONL_CPU_SECONDS = 0.0
    delta_r = float(preflight_record["residual_error_bound"]["delta_r"])
    m_chi = float(preflight_record["residual_error_bound"]["m_chi"])
    grid = config["initial_grid"]
    ranges = np.geomspace(grid["range_min_au"], grid["range_max_au"], grid["count"])
    rates = np.linspace(grid["range_rate_min_km_s"], grid["range_rate_max_km_s"], grid["count"])
    cell_output = output / "initial-grid-cells.ndjson"
    row_output = output / "initial-grid-row-ledger.ndjson"
    stage_output = output / "stage1-seed-ledger.ndjson"
    stage_parity_output = output / "stage1-scalar-parity.ndjson"
    for path in (cell_output, row_output, stage_output, stage_parity_output):
        path.write_text("")
    summary = {
        "schema_name": "phase06_batched_microbenchmark_result",
        "schema_version": 1,
        "status": "running",
        "identity": identity,
        "input_fixture_sha256": config_sha,
        "preflight_sha256": _sha256_file(preflight_path),
        "rank_cutoff": rank_cutoff,
        "delta_r": delta_r,
        "m_chi": m_chi,
        "jit_warmup_cpu_seconds": jit_warmup_seconds,
        "compiled_environment": _compiled.environment_identity(),
        "initial_rows_completed": 0,
        "initial_cells_completed": 0,
        "stage1_regimes_completed": 0,
        "stage1_seeds_completed": 0,
        "initial_by_regime": {},
        "stage1_by_regime": {},
        "prediction_envelopes": {},
        "projection": {},
        "resources": {"maximum_process_tree_rss_bytes": 4294967296, "swap_bytes": 0},
    }
    _atomic_json(output / "benchmark-checkpoint.json", summary)
    all_initial_rows: dict[str, list[dict]] = defaultdict(list)
    stage1_scalar_parity_rows: list[dict] = []
    range_row_indices = [int(value) for value in grid["range_row_indices"]]
    for regime in config["synthetic_regimes"]:
        _, original, _full = scenarios[regime]
        attributable = build_attributable(original, assets)
        regime_rows = []
        for range_index in range_row_indices:
            row_start = time.monotonic()
            cpu_start = time.process_time()
            work = fit_initial_range_row(
                original,
                attributable,
                float(ranges[range_index]),
                rates,
                assets,
                relative_rank_cutoff=rank_cutoff,
                numerical_floor_delta_r=delta_r,
                numerical_floor_objective_margin=m_chi,
            )
            row_cpu = time.process_time() - cpu_start
            attributed, accounting = _attributed_batch_cost(work, 128)
            row_cells = []
            for rate_index, record in enumerate(work.records):
                key = (regime, range_index, rate_index)
                old = historical.get(key)
                parity = next(
                    (
                        item
                        for item in preflight_record["residual_error_bound"][
                            "initial_scalar_batch_parity"
                        ]
                        if item["regime"] == regime
                        and item["range_index"] == range_index
                        and item["range_rate_index"] == rate_index
                    ),
                    None,
                )
                cell = _cell_payload(
                    regime,
                    range_index,
                    rate_index,
                    float(ranges[range_index]),
                    float(rates[rate_index]),
                    record,
                    assets,
                )
                cell["attributed_cpu_seconds"] = attributed[rate_index]
                cell["historical_status"] = None if old is None else old["status"]
                cell["historical_cpu_seconds"] = None if old is None else old["cpu_seconds"]
                cell["historical_status_is_oracle"] = False
                cell["fresh_scalar_status"] = None if parity is None else parity["reference_status"]
                cell["fresh_scalar_status_match"] = (
                    None if parity is None else parity["status_match"]
                )
                cell["scalar_fallback"] = rate_index in work.fallback_cell_indices
                cell["fallback_cpu_seconds"] = float(
                    work.fallback_cpu_seconds_by_cell.get(rate_index, 0.0)
                )
                cell["fallback_calls"] = int(work.fallback_calls_by_cell.get(rate_index, 0))
                cell["fallback_failure_types"] = list(
                    work.fallback_failure_types_by_cell.get(rate_index, ())
                )
                row_cells.append(cell)
                _append_jsonl(cell_output, cell)
            wall = time.monotonic() - row_start
            row_entry = {
                "regime": regime,
                "range_index": range_index,
                "range_au": float(ranges[range_index]),
                "range_rate_indices": list(range(128)),
                "cells": len(row_cells),
                "process_cpu_seconds": row_cpu,
                "fit_work_cpu_seconds": work.elapsed_cpu_seconds,
                "wall_seconds": wall,
                "accounting": accounting,
                "rhs_calls_sum": int(sum(record.rhs_calls for record in work.records)),
                "integrations_sum": int(sum(record.integrations for record in work.records)),
                "light_time_iterations_sum": int(
                    sum(record.light_time_iterations for record in work.records)
                ),
                "refinement_fallback_indices": list(work.fallback_cell_indices),
            }
            if wall > config["resource_contract"]["per_grid_row_wall_cap_seconds"]:
                _atomic_json(
                    output / "benchmark-checkpoint.json",
                    summary | {"status": "HOLD", "failure": "per_grid_row_wall_cap"},
                )
                raise RuntimeError(
                    f"selected range row exceeded 20-minute cap: {regime}:{range_index}"
                )
            _append_jsonl(row_output, row_entry)
            regime_rows.extend(row_cells)
            all_initial_rows[regime].extend(row_cells)
            summary["initial_rows_completed"] += 1
            summary["initial_cells_completed"] += len(row_cells)
            summary["initial_by_regime"][regime] = _summary_cost(regime_rows, f"initial:{regime}")
            _atomic_json(output / "benchmark-checkpoint.json", summary)
        summary["initial_by_regime"][regime] = _summary_cost(regime_rows, f"initial:{regime}")

    # Stage-I population is frozen at exactly 256 seeds per synthetic regime.
    fine_ranges = np.geomspace(0.01, 50.0, 256)
    fine_rates = np.linspace(-80.0, 80.0, 256)
    seed_axis = [int(value) for value in config["stage1_seeds"]["indices_per_axis"]]
    stage1_bound = preflight_record["stage1_residual_error_bound"]
    stage1_floor = {
        "numerical_floor_delta_r_stage1": float(stage1_bound["delta_r_stage1"]),
        "numerical_floor_objective_margin_stage1": float(stage1_bound["m_chi_stage1"]),
        "numerical_floor_deltaJ_j_absolute_l2": np.asarray(
            stage1_bound["deltaJ_j_absolute_l2"], dtype=np.float64
        ),
    }
    if (
        not math.isfinite(stage1_floor["numerical_floor_delta_r_stage1"])
        or stage1_floor["numerical_floor_deltaJ_j_absolute_l2"].shape != (6,)
        or not np.isfinite(stage1_floor["numerical_floor_deltaJ_j_absolute_l2"]).all()
    ):
        raise RuntimeError("frozen Stage-I floor constants are missing or invalid")
    stage_records_by_regime = {}
    for regime in config["synthetic_regimes"]:
        _, original, full = scenarios[regime]
        attributable = build_attributable(original, assets)
        pairs = [(ri, rri) for ri in seed_axis for rri in seed_axis]
        seeds = tuple(
            seed_state(attributable, float(fine_ranges[ri]), float(fine_rates[rri]), assets)
            for ri, rri in pairs
        )
        cpu_start = time.process_time()
        work = fit_stage1_batch(
            full,
            attributable,
            seeds,
            assets,
            relative_rank_cutoff=rank_cutoff,
            **stage1_floor,
        )
        stage_cpu = time.process_time() - cpu_start
        attributed, accounting = _attributed_batch_cost(work, len(pairs))
        stage_rows = []
        for index, ((ri, rri), record) in enumerate(zip(pairs, work.records, strict=True)):
            row = {
                "regime": regime,
                "range_index": ri,
                "range_rate_index": rri,
                "range_au": float(fine_ranges[ri]),
                "range_rate_km_s": float(fine_rates[rri]),
                **_serialize_record(record),
                "attributed_cpu_seconds": attributed[index],
                "scalar_fallback": index in work.fallback_cell_indices,
                "fallback_cpu_seconds": float(work.fallback_cpu_seconds_by_cell.get(index, 0.0)),
                "fallback_calls": int(work.fallback_calls_by_cell.get(index, 0)),
                "fallback_failure_types": list(work.fallback_failure_types_by_cell.get(index, ())),
            }
            stage_rows.append(row)
            _append_jsonl(stage_output, row)
        stage_records_by_regime[regime] = (attributable, pairs, seeds, work.records)
        summary["stage1_seeds_completed"] += len(stage_rows)
        summary["stage1_regimes_completed"] += 1
        summary["stage1_by_regime"][regime] = {
            **_summary_cost(stage_rows, f"stage1:{regime}"),
            "population_cpu_seconds": stage_cpu,
            "batch_composition_digest": work.batch_composition_digest,
            "maximum_batch_size": work.maximum_batch_size,
            "batch_formation_policy": work.batch_formation_policy,
            "operation_count": len(work.shared_operations),
            "accounting": accounting,
            "seed_index_sha256": _sha256_bytes(json.dumps(pairs, separators=(",", ":")).encode()),
        }
        _atomic_json(output / "benchmark-checkpoint.json", summary)

        for ri, rri in _timed_stage1_parity_pairs(
            config["scalar_parity"]["stage1_seed_pairs_per_regime"], seed_axis
        ):
            selected = pairs.index((ri, rri))
            scalar = fit_stage1_seed(
                full,
                seeds[selected],
                assets,
                relative_rank_cutoff=rank_cutoff,
                **stage1_floor,
            )
            batched_record = work.records[selected]
            observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
            parity = _fit_difference(
                batched_record,
                scalar,
                (observer_position, observer_velocity),
                assets,
            )
            parity["convergence_parity_under_governed_rule"] = _convergence_parity(
                batched_record, scalar
            )
            parity.update(
                {
                    "regime": regime,
                    "range_index": ri,
                    "range_rate_index": rri,
                    "numerical_floor_armed": True,
                    "scalar": _serialize_record(scalar),
                    "batched": _serialize_record(batched_record),
                }
            )
            _append_jsonl(stage_parity_output, parity)
            stage1_scalar_parity_rows.append(parity)

    # Supported close/high-curvature fixture: a deterministic synthetic bound object fitted by
    # the unchanged production Stage-I path with the frozen constants and the same seed axes. It
    # is outside the three frozen projection strata (no cost enters the S statistics).
    fixture_config = config["close_high_curvature_supported_fixture"]
    fixture_id = str(fixture_config["regime_id"])
    _, fixture_original, fixture_full = _previous_helpers()._make_batch(
        fixture_id, fixture_config["settings"], config, assets, config_sha
    )
    fixture_attributable = build_attributable(fixture_original, assets)
    fixture_pairs = [(ri, rri) for ri in seed_axis for rri in seed_axis]
    fixture_seeds = tuple(
        seed_state(fixture_attributable, float(fine_ranges[ri]), float(fine_rates[rri]), assets)
        for ri, rri in fixture_pairs
    )
    fixture_cpu_start = time.process_time()
    fixture_work = fit_stage1_batch(
        fixture_full,
        fixture_attributable,
        fixture_seeds,
        assets,
        relative_rank_cutoff=rank_cutoff,
        **stage1_floor,
    )
    fixture_cpu = time.process_time() - fixture_cpu_start
    stage_records_by_regime[fixture_id] = (
        fixture_attributable,
        fixture_pairs,
        fixture_seeds,
        fixture_work.records,
    )
    fixture_fit_summary = {
        "regime_id": fixture_id,
        "settings": fixture_config["settings"],
        "stage1_seeds": len(fixture_pairs),
        "status_counts": dict(
            sorted(Counter(record.status for record in fixture_work.records).items())
        ),
        "failure_counts": dict(
            sorted(
                Counter(
                    str(record.failure) for record in fixture_work.records if record.failure
                ).items()
            )
        ),
        "cpu_seconds": fixture_cpu,
        "batch_composition_digest": fixture_work.batch_composition_digest,
        "role": "validation fixture; excluded from the projection strata",
    }
    summary["close_high_curvature_fixture"] = fixture_fit_summary
    _atomic_json(output / "benchmark-checkpoint.json", summary)

    # Measure the required representative modes and the larger frozen scaling
    # population. The central mode retains the scalar sensitivity path; the
    # twelve noncentral trajectories use the production batched state-only path.
    hourly_epochs = tuple(
        Time(config["t0_tai"], scale="tai") + TimeDelta(float(hour) * 3600.0, format="sec")
        for hour in range(-48, 49)
    )
    mode_candidates_by_regime: dict[str, list[tuple]] = {}
    parameter_scale = np.asarray(
        [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0]
    )
    for regime in (*config["synthetic_regimes"], fixture_id):
        attributable, pairs, seeds, records = stage_records_by_regime[regime]
        supported_modes: list[tuple] = []
        numerical_modes: list[tuple] = []
        for index, record in enumerate(records):
            if record.covariance is None or record.state is None:
                continue
            parameters0 = _chart_seed_parameters(seeds[index], attributable, assets)
            parameters = parameters0 + record.parameters_scaled * parameter_scale
            state, covariance_state = stage1_mode_state_covariance(
                attributable, parameters, record.covariance, assets
            )
            entry = (regime, index, state, covariance_state, record.status)
            (supported_modes if record.status == "supported" else numerical_modes).append(entry)
        # Supported modes are preferred. A regime with none (the close/extreme-rate regime has
        # only physically excluded fits) contributes finite-state, finite-covariance fits, labelled
        # as cost-measurement modes: envelope propagation cost and validity do not depend on the
        # physical status, and no scientific gate is relaxed.
        mode_candidates_by_regime[regime] = (
            supported_modes if regime == fixture_id else supported_modes or numerical_modes
        )
    target_mode_count = int(config["prediction_envelopes"]["alternate_batch_population"])
    selected_modes: list[tuple] = []
    cursor = {regime: 0 for regime in mode_candidates_by_regime}
    while len(selected_modes) < target_mode_count and any(
        cursor[regime] < len(mode_candidates_by_regime[regime]) for regime in cursor
    ):
        for regime, candidates in mode_candidates_by_regime.items():  # deterministic round-robin
            if len(selected_modes) >= target_mode_count:
                break
            if cursor[regime] < len(candidates):
                selected_modes.append(candidates[cursor[regime]])
                cursor[regime] += 1
    envelope_rows = []
    _atomic_json(output / "prediction-envelopes.json", envelope_rows)
    mode_works: list = []
    for ordinal, (regime, seed_index, state, covariance_state, mode_status) in enumerate(
        selected_modes[:target_mode_count]
    ):
        cpu_start = time.process_time()
        envelope = propagate_sigma_point_envelope(state, covariance_state, hourly_epochs, assets)
        cpu = time.process_time() - cpu_start
        mode_works.append(envelope)
        envelope_rows.append(
            {
                "ordinal": ordinal,
                "regime": regime,
                "seed_index": seed_index,
                "mode_fit_status": mode_status,
                "cost_measurement_mode_unsupported": mode_status != "supported",
                "mode_cpu_seconds": cpu,
                "sample_count": len(envelope.samples),
                "sigma_point_count": envelope.sigma_point_count,
                "rhs_calls": envelope.rhs_calls,
                "integrations": envelope.integrations,
                "light_time_iterations": envelope.light_time_iterations,
                "status": envelope.status,
                "maximum_sigma_point_mahalanobis_radius": max(
                    (sample.maximum_sigma_point_mahalanobis_radius for sample in envelope.samples),
                    default=0.0,
                ),
                "outward_scale_max": max(
                    (sample.outward_scale for sample in envelope.samples), default=1.0
                ),
            }
        )
        _atomic_json(output / "prediction-envelopes.json", envelope_rows)
        _atomic_json(
            output / "benchmark-checkpoint.json",
            summary
            | {
                "prediction_envelope_modes_completed": len(envelope_rows),
                "last_prediction_envelope": envelope_rows[-1],
            },
        )
    # Envelope semantics: certified between-sample bounds, outward bounding, per-mode and
    # cross-mode unions, grid/coarse-fine rule, original-versus-Stage-II comparison. The
    # operations are measured, validated, and persisted before the semantic status is read.
    gm_vector = np.asarray([assets.gm_km3_s2[body] for body in BODY_FORCE_ORDER])
    blocks = [(6 * b, 6 * b + 6) for b in range(7)] + [(54 + 6 * b, 60 + 6 * b) for b in range(7)]
    semantic_cpu_start = time.process_time()
    population = _envelope_validation.population_checks(mode_works, gm_vector, blocks)
    certifiable_flags = _envelope_validation.certifiable_mode_flags(population)
    certifiable_indices = [i for i, flag in enumerate(certifiable_flags) if flag]
    certifiable_by_regime: dict[str, dict[str, int]] = {}
    for _i, _row in enumerate(envelope_rows):
        entry = certifiable_by_regime.setdefault(_row["regime"], {"modes": 0, "certifiable": 0})
        entry["modes"] += 1
        entry["certifiable"] += int(certifiable_flags[_i])
    certifiable_population = (
        _envelope_validation.population_checks(
            [mode_works[i] for i in certifiable_indices], gm_vector, blocks
        )
        if certifiable_indices
        else None
    )
    half = max(1, len(mode_works) // 2)
    stage2_like = [
        _envelope.union_modes([mode_blocks[b] for mode_blocks in population["mode_blocks"][:half]])
        for b in range(len(blocks))
    ]
    comparison = _envelope.compare_original_to_stage2(population["unions"], stage2_like)
    semantic_cpu = time.process_time() - semantic_cpu_start
    t0_time = Time(config["t0_tai"], scale="tai")
    containment_checks = []
    uncertifiable = {}
    for _regime in (*config["synthetic_regimes"], fixture_id):
        index = next(
            (
                i
                for i, row in enumerate(envelope_rows)
                if row["regime"] == _regime and certifiable_flags[i]
            ),
            None,
        )
        if index is None:
            continue
        _r, _seed, mode_state, mode_covariance, _status = selected_modes[index]
        for window_hours in (0, 24, -44):
            hourly_window = tuple(
                t0_time + TimeDelta((window_hours + h) * 3600.0, format="sec") for h in range(-4, 5)
            )
            fine_window = tuple(
                t0_time + TimeDelta(window_hours * 3600.0 + m * 600.0, format="sec")
                for m in range(-24, 25)
            )
            # The envelope propagation requires the epochs to bracket the mode epoch, so the
            # mode epoch itself leads each window and is dropped from the comparison.
            hourly_work = propagate_sigma_point_envelope(
                mode_state, mode_covariance, (t0_time, *hourly_window), assets
            )
            fine_work = propagate_sigma_point_envelope(
                mode_state, mode_covariance, (t0_time, *fine_window), assets
            )
            hourly_work = dataclasses.replace(hourly_work, samples=hourly_work.samples[1:])
            fine_work = dataclasses.replace(fine_work, samples=fine_work.samples[1:])
            check = _envelope_validation.fine_sample_containment(
                hourly_work, fine_work, gm_vector, 4
            )
            check.update({"regime": _regime, "window_center_hours": window_hours})
            containment_checks.append(check)
        if not uncertifiable:
            uncertifiable = _envelope_validation.uncertifiable_cases(mode_works[index], gm_vector)
    if not uncertifiable and certifiable_indices:
        uncertifiable = _envelope_validation.uncertifiable_cases(
            mode_works[certifiable_indices[0]], gm_vector
        )
    synthetic_checks = _envelope_validation.synthetic_semantic_checks()
    semantics_record = _envelope_validation.assemble_semantics(
        synthetic_checks,
        population,
        containment_checks,
        uncertifiable,
        certifiable_population,
    )
    _atomic_json(
        output / "envelope-semantics-validation.json",
        {
            "schema_name": "phase06_envelope_semantics_validation",
            "schema_version": 1,
            "semantics": semantics_record,
            "synthetic_checks": synthetic_checks,
            "population": {
                key: value
                for key, value in population.items()
                if key not in ("mode_blocks", "unions")
            },
            "certifiable_modes_by_regime": certifiable_by_regime,
            "certifiable_population": None
            if certifiable_population is None
            else {
                key: value
                for key, value in certifiable_population.items()
                if key not in ("mode_blocks", "unions")
            },
            "union_blocks": [
                {
                    "status": union.status,
                    "area_sr": union.area_sr,
                    "reasons": list(union.reasons),
                    "edge_occupancy": union.edge_occupancy,
                    "maximum_between_sample_margin_arcsec": union.maximum_between_sample_margin_rad
                    / ARCSEC_RAD,
                }
                for union in population["unions"]
            ],
            "stage2_like_comparison": {
                "narrowed": comparison.narrowed,
                "strictly_smaller_blocks": comparison.strictly_smaller_blocks,
                "not_larger_everywhere": comparison.not_larger_everywhere,
                "unresolved_blocks": list(comparison.unresolved_blocks),
                "reasons": list(comparison.reasons),
                "role": "operation-cost measurement on a subset-versus-full union; semantics are "
                "validated by the synthetic checks",
            },
            "fine_sample_containment": containment_checks,
            "uncertifiable_cases": uncertifiable,
            "semantic_operations_cpu_seconds": semantic_cpu,
            "semantic_operations_cpu_seconds_per_mode": semantic_cpu / max(len(mode_works), 1),
        },
    )
    envelope_semantics = _envelope_semantic_status(output)
    close_regimes = (_envelope_validation.NAMED_CLOSE_HIGH_CURVATURE_REGIME, fixture_id)
    close_rows = _envelope_validation.supported_close_high_curvature_rows(
        envelope_rows, close_regimes
    )
    close_row_ordinals = {row["ordinal"] for row in close_rows}
    fixture_indices = [i for i, row in enumerate(envelope_rows) if row["regime"] == fixture_id]
    fixture_supported_records = [
        record for record in stage_records_by_regime[fixture_id][3] if record.status == "supported"
    ]

    def _median_hourly_motion_arcsec(indices: list[int]) -> float | None:
        medians = []
        for i in indices:
            centers = [(x.center_ra_rad, x.center_dec_rad) for x in mode_works[i].samples]
            steps = [
                _envelope.angular_separation(a_[0], a_[1], b_[0], b_[1])
                for a_, b_ in itertools.pairwise(centers)
            ]
            if steps:
                medians.append(float(np.median(steps)) / ARCSEC_RAD)
        return float(np.median(medians)) if medians else None

    motion_by_regime = {
        regime: _median_hourly_motion_arcsec(
            [i for i, row in enumerate(envelope_rows) if row["regime"] == regime]
        )
        for regime in (*config["synthetic_regimes"], fixture_id)
    }
    margin_by_regime: dict[str, float] = {}
    for i, row in enumerate(envelope_rows):
        margin = max(
            (block.maximum_between_sample_margin_rad for block in population["mode_blocks"][i]),
            default=0.0,
        )
        margin_by_regime[row["regime"]] = max(margin_by_regime.get(row["regime"], 0.0), margin)
    ordinary = [
        motion_by_regime[name]
        for name in ("main_belt_like", "neo_0p05_au")
        if motion_by_regime.get(name) is not None
    ]
    fixture_motion = motion_by_regime.get(fixture_id)
    motion_ratio = (
        None
        if fixture_motion is None or not ordinary
        else fixture_motion / max(max(ordinary), 1e-300)
    )
    fixture_settings = fixture_config["settings"]
    fixture_range_au = float(fixture_settings["topocentric_range_au_at_t0"])
    fixture_qualifies = bool(
        motion_ratio is not None
        and motion_ratio >= float(fixture_config["minimum_hourly_motion_ratio"])
        and fixture_range_au <= float(fixture_config["maximum_topocentric_range_au"])
    )
    fixture_blocks = [population["mode_blocks"][i] for i in fixture_indices]
    fixture_unions = [
        _envelope.union_modes([blocks_[b] for blocks_ in fixture_blocks])
        for b in range(len(blocks))
    ]
    fixture_checks = [c for c in containment_checks if c.get("regime") == fixture_id]
    fixture_block_statuses = Counter(
        block.status for blocks_ in fixture_blocks for block in blocks_
    )
    fixture_evidence = {
        "stage1_supported_full_rank_finite_covariance": bool(
            fixture_supported_records
            and all(
                record.rank == 6
                and record.covariance is not None
                and np.isfinite(record.covariance).all()
                for record in fixture_supported_records
            )
        ),
        "stage1_evidence": {
            "supported_fits": len(fixture_supported_records),
            "ranks": sorted({int(record.rank) for record in fixture_supported_records}),
            "covariance_finite": bool(
                all(np.isfinite(record.covariance).all() for record in fixture_supported_records)
            ),
            "status_counts": fixture_fit_summary["status_counts"],
        },
        "production_path_exercised": bool(
            fixture_indices
            and all(envelope_rows[i]["sample_count"] > 0 for i in fixture_indices)
            and all(envelope_rows[i]["sigma_point_count"] == 13 for i in fixture_indices)
            and any(block.rectangle is not None for blocks_ in fixture_blocks for block in blocks_)
            and all(
                union.status in ("certified", "insufficient", "unavailable")
                for union in fixture_unions
            )
        ),
        "path_evidence": {
            "fixture_modes": len(fixture_indices),
            "close_supported_ordinals": sorted(close_row_ordinals),
            "mode_block_status_counts": dict(fixture_block_statuses),
            "fixture_union_statuses": dict(Counter(union.status for union in fixture_unions)),
            "fixture_union_reasons": sorted(
                {reason for union in fixture_unions for reason in union.reasons}
            ),
            "fixture_union_edge_occupancy_max": max(
                (union.edge_occupancy for union in fixture_unions), default=0.0
            ),
            "outward_scale_max": max(
                (envelope_rows[i]["outward_scale_max"] for i in fixture_indices), default=None
            ),
            "availability_gate": "2 degrees",
        },
        "between_sample_checked": bool(
            fixture_checks and all(c["checked"] > 0 for c in fixture_checks)
        ),
        "between_sample_contained": bool(
            fixture_checks and all(c["contained"] for c in fixture_checks)
        ),
        "between_sample_evidence": fixture_checks,
        "qualifies": fixture_qualifies,
        "qualification_evidence": {
            "rule": fixture_config["qualification_rule"],
            "topocentric_range_au": fixture_range_au,
            "relative_speed_km_s": [
                float(fixture_settings["relative_radial_speed_km_s"]),
                float(fixture_settings["relative_transverse_speed_km_s"]),
            ],
            "median_hourly_motion_arcsec_by_regime": motion_by_regime,
            "hourly_motion_ratio_to_larger_ordinary_regime": motion_ratio,
            "maximum_between_sample_margin_arcsec_by_regime": {
                key: value / ARCSEC_RAD for key, value in margin_by_regime.items()
            },
        },
    }
    checklist, checklist_complete = _envelope_validation.completeness_checklist(
        semantics=envelope_semantics,
        measured_mode_count=len(envelope_rows),
        required_mode_count=8,
        scaling_population_complete=len(envelope_rows) >= target_mode_count,
        close_rows=close_rows,
        fixture=fixture_evidence,
    )
    _atomic_json(
        output / "envelope-completeness-checklist.json",
        {
            "schema_name": "phase06_envelope_completeness_checklist",
            "schema_version": 1,
            "complete_approved_path": checklist_complete,
            "checklist": checklist,
            "close_high_curvature_fixture": fixture_fit_summary,
            "close_high_curvature_fixture_envelope": fixture_evidence,
        },
    )
    summary["prediction_envelopes"] = {
        "measured_mode_count": len(envelope_rows),
        "required_mode_count": 8,
        "target_scaling_population": target_mode_count,
        "scaling_population_complete": len(envelope_rows) >= target_mode_count,
        "semantics": envelope_semantics,
        "semantic_operations_cpu_seconds_per_mode": semantic_cpu / max(len(mode_works), 1),
        "semantic_operations_measured_blocks": len(blocks),
        "complete_approved_path": checklist_complete,
        "completeness_checklist": checklist,
        "supported_close_high_curvature_mode_count": len(close_rows),
        "close_high_curvature_fixture": fixture_evidence["qualification_evidence"],
        "unimplemented_semantics": [
            name
            for name, item in envelope_semantics.items()
            if not (item["implemented"] and item["validated"])
        ],
        "includes_close_high_curvature": bool(close_rows),
        "rows": envelope_rows,
        "measured_mode_cpu_p50": float(
            np.median([row["mode_cpu_seconds"] for row in envelope_rows])
        )
        if envelope_rows
        else None,
        "measured_mode_cpu_p95": float(
            np.quantile([row["mode_cpu_seconds"] for row in envelope_rows], 0.95)
        )
        if envelope_rows
        else None,
        "measured_mode_cpu_sum": float(sum(row["mode_cpu_seconds"] for row in envelope_rows)),
        "implementation": "scalar central sensitivity plus production batched state-only sigma trajectories",
    }
    summary["initial_total_cost"] = {
        regime: _summary_cost(rows) for regime, rows in all_initial_rows.items()
    }
    summary["stage1_scalar_parity"] = stage1_scalar_parity_rows
    summary["replay_manifest_verification"] = _verify_benchmark_outputs(
        output,
        (
            cell_output,
            row_output,
            stage_output,
            stage_parity_output,
            output / "prediction-envelopes.json",
        ),
    )
    summary["campaign_cpu_seconds"] = time.process_time() - campaign_cpu_start - jit_warmup_seconds
    summary["append_jsonl_cpu_seconds"] = _APPEND_JSONL_CPU_SECONDS
    summary["projection"] = _project_full_workload(config, summary, preflight_record)
    summary["status"] = summary["projection"]["gate"]
    summary["completion_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_json(output / "benchmark-summary.json", summary)
    _atomic_json(output / "benchmark-checkpoint.json", summary)
    return summary


def _stratum_statistics(summary: dict, family: str) -> list[dict]:
    strata = summary[f"{family}_by_regime"]
    statistics = []
    for regime, value in strata.items():
        statistic = value.get("projection_statistic")
        if (
            not isinstance(statistic, dict)
            or not math.isfinite(float(statistic.get("S", math.nan)))
            or int(statistic.get("n", 0)) <= 0
        ):
            raise RuntimeError(f"projection_statistic_missing:{family}:{regime}")
        statistics.append({**statistic, "regime": regime})
    if len(statistics) != 3:
        raise RuntimeError(f"projection_statistic_strata_incomplete:{family}")
    return statistics


ENVELOPE_SEMANTICS = (
    "certified_between_sample_containment",
    "grid_discreteness_and_coarse_fine_comparison",
    "outward_wrap_safe_bounding_and_per_mode_union",
    "cross_mode_union",
    "original_versus_stage2_comparison",
    "nonlinear_sigma_containment_and_edge_occupancy",
)


def _envelope_semantic_status(output: Path | None) -> dict[str, dict[str, bool]]:
    """Per-semantic implementation/validation status, derived from a persisted validation
    artifact; absent artifact means unimplemented/unvalidated (never hard-coded true)."""
    status = {name: {"implemented": False, "validated": False} for name in ENVELOPE_SEMANTICS}
    if output is not None and (output / "envelope-semantics-validation.json").is_file():
        recorded = json.loads((output / "envelope-semantics-validation.json").read_text())
        for name in ENVELOPE_SEMANTICS:
            item = recorded.get("semantics", {}).get(name)
            if isinstance(item, dict):
                status[name] = {
                    "implemented": bool(item.get("implemented")),
                    "validated": bool(item.get("validated")),
                }
    return status


def _project_full_workload(config: dict, summary: dict, preflight_record: dict) -> dict:
    initial_statistics = _stratum_statistics(summary, "initial")
    stage1_statistics = _stratum_statistics(summary, "stage1")
    initial_p95 = max(float(item["S"]) for item in initial_statistics)
    stage1_p95 = max(float(item["S"]) for item in stage1_statistics)
    legacy_initial = max(
        (
            float(value["cpu_seconds"]["p95_at_measured_p95_attempt_count"] or 0.0)
            for value in summary["initial_by_regime"].values()
        ),
        default=0.0,
    )
    legacy_stage1 = max(
        (
            float(value["cpu_seconds"]["p95_at_measured_p95_attempt_count"] or 0.0)
            for value in summary["stage1_by_regime"].values()
        ),
        default=0.0,
    )
    counts = config["full_workload_projection"]
    initial_seconds = initial_p95 * int(counts["initial_fits"])
    stage1_seconds = stage1_p95 * int(counts["stage1_fits_upper_bound"])
    envelope_p95 = summary["prediction_envelopes"].get("measured_mode_cpu_p95") or 0.0
    envelope_worst = max(
        (float(row["mode_cpu_seconds"]) for row in summary["prediction_envelopes"].get("rows", [])),
        default=0.0,
    )
    envelope_population = int(config["prediction_envelopes"]["alternate_batch_population"])
    envelope_seconds = envelope_worst * envelope_population * 2.0
    # Hold one additional full envelope pass as a conservative CPU allowance
    # for between-sample bounds and outward-union bookkeeping until those
    # prospective operations have their own measured implementation.
    envelope_bound_union_seconds = envelope_seconds
    measured_semantic = summary["prediction_envelopes"].get(
        "semantic_operations_cpu_seconds_per_mode"
    )
    if measured_semantic is not None and summary["prediction_envelopes"].get("semantics"):
        # The between-sample bound, outward bounding, unions and comparison were actually measured
        # (14 six-hour blocks over the mode population): charge the measured per-mode cost for the
        # original and Stage-II populations in place of the conservative allowance.
        envelope_bound_union_seconds = float(measured_semantic) * envelope_population * 2.0
    # The 3x500 covariance-validation allowance is bounded by charging every
    # realization for a complete worst-stratum initial fit, Stage-I fit and
    # full nonlinear envelope. That is deliberately larger than a single
    # state-only Monte Carlo propagation.
    monte_carlo_realizations = int(counts["covariance_monte_carlo_geometries"]) * int(
        counts["covariance_monte_carlo_realizations_per_geometry"]
    )
    monte_carlo_per_realization_upper = initial_p95 + stage1_p95 + envelope_worst
    monte_carlo_seconds = monte_carlo_realizations * monte_carlo_per_realization_upper
    known_control_seconds = int(counts["known_object_controls"]) * stage1_p95
    preflight_seconds = sum(
        float(stage.get("stage_process_cpu_seconds", 0.0))
        for stage in preflight_record.get("progressive_stage_accounting", [])
    )
    initial_measured = sum(
        float(value["cpu_seconds"]["sum"] or 0.0) for value in summary["initial_by_regime"].values()
    )
    stage1_measured = sum(
        float(value["population_cpu_seconds"] or 0.0)
        for value in summary["stage1_by_regime"].values()
    )
    envelope_measured = float(summary["prediction_envelopes"].get("measured_mode_cpu_sum", 0.0))
    append_measured = float(summary.get("append_jsonl_cpu_seconds", 0.0))
    other_measured = max(
        0.0,
        float(summary.get("campaign_cpu_seconds", 0.0))
        - initial_measured
        - stage1_measured
        - envelope_measured
        - append_measured,
    )
    measured_fit_records = max(
        1,
        int(summary.get("initial_cells_completed", 0))
        + int(summary.get("stage1_seeds_completed", 0)),
    )
    authorized_fit_records = int(counts["initial_fits"]) + int(counts["stage1_fits_upper_bound"])
    append_seconds = append_measured / measured_fit_records * authorized_fit_records
    replay_measured = float(
        summary.get("replay_manifest_verification", {}).get("process_cpu_seconds", 0.0)
    )
    replay_seconds = replay_measured * authorized_fit_records / measured_fit_records
    validation_seconds = other_measured + preflight_seconds
    # Reserve one additional full initial-fit projection for the 256-grid
    # grid-discreteness/convergence check.
    grid_discreteness_upper_seconds = initial_seconds
    cold_jit_seconds = float(summary.get("jit_warmup_cpu_seconds", 0.0))
    subtotal = (
        initial_seconds
        + grid_discreteness_upper_seconds
        + stage1_seconds
        + envelope_seconds
        + envelope_bound_union_seconds
        + monte_carlo_seconds
        + known_control_seconds
        + validation_seconds
        + append_seconds
        + replay_seconds
        + cold_jit_seconds
    )
    population_complete = (
        int(summary.get("initial_cells_completed", 0)) == 6144
        and int(summary.get("stage1_seeds_completed", 0)) >= 768
        and int(summary["prediction_envelopes"].get("measured_mode_count", 0)) >= 8
        and bool(summary["prediction_envelopes"].get("includes_close_high_curvature"))
        and bool(summary["prediction_envelopes"].get("scaling_population_complete"))
    )
    semantics = summary["prediction_envelopes"].get("semantics", {})
    envelope_complete = bool(
        summary["prediction_envelopes"].get("complete_approved_path")
        and semantics
        and all(
            semantics.get(name, {}).get("implemented") and semantics.get(name, {}).get("validated")
            for name in ENVELOPE_SEMANTICS
        )
    )
    complete_inputs = population_complete and envelope_complete
    stage1_parity = all(
        _identical_typed_failure(row)
        or (
            bool(row.get("status_match"))
            and bool(row.get("failure_match"))
            and bool(row.get("convergence_parity_under_governed_rule"))
            and bool(row.get("rank_match"))
            and bool(row.get("covariance_presence_match"))
            and row.get("whitened_residual_l2") is not None
            and row.get("state_direction_delta_arcsec") is not None
            and row["state_direction_delta_arcsec"] <= 0.01
            and row.get("along_track_time_equivalent_seconds") is not None
            and abs(row["along_track_time_equivalent_seconds"]) <= 0.1
        )
        for row in summary.get("stage1_scalar_parity", [])
    )
    parity_pass = bool(
        preflight_record.get("status") == "preflight_passed"
        and stage1_parity
        and len(summary.get("stage1_scalar_parity", [])) >= 9
    )
    ceiling_initial = max(
        float(item["S"]) * 25.0 / max(int(item["A95"]), 1) for item in initial_statistics
    )
    ceiling_stage1 = max(
        float(item["S"]) * 25.0 / max(int(item["A95"]), 1) for item in stage1_statistics
    )
    ceiling_seconds = (
        ceiling_initial * int(counts["initial_fits"])
        + ceiling_stage1 * int(counts["stage1_fits_upper_bound"])
        + envelope_seconds
        + envelope_bound_union_seconds
        + grid_discreteness_upper_seconds
        + monte_carlo_seconds
        + known_control_seconds
        + validation_seconds
        + append_seconds
        + replay_seconds
        + cold_jit_seconds
    )
    performance_band = (
        "GO" if subtotal <= 1.5 * 3600 else "REVIEW" if subtotal <= 3.0 * 3600 else "HOLD"
    )
    if not math.isfinite(subtotal):
        performance_band = "HOLD"
    gate_reasons = []
    if not population_complete:
        gate_reasons.append("incomplete_benchmark_population")
    if not parity_pass:
        gate_reasons.append("numerical_scientific_parity_failure")
    if not envelope_complete:
        gate_reasons.append("prediction_envelope_semantics_incomplete")
    if performance_band == "HOLD":
        gate_reasons.append("cpu_projection_above_limit")
    if gate_reasons:
        gate = "HOLD"
        reason = "; ".join(gate_reasons)
    elif performance_band == "GO":
        gate = "GO"
        reason = (
            "complete projected physical workload is at or below the architecture-checkpoint margin"
        )
    else:
        gate = "REVIEW"
        reason = "complete projected physical workload meets the approved 3-hour feasibility bound"
    return {
        "method": "frozen per-stratum S = max(P_all, C_tail) order-statistic rule (maximum over strata) for both fit families; full authorized fit counts; 64-mode envelopes across original and Stage-II ensembles; conservative per-realization validation allowance; measured setup, cold-JIT, preflight, serialization and replay costs",
        "initial_fit_S_seconds": initial_p95,
        "initial_fit_cpu_seconds": initial_seconds,
        "stage1_fit_S_seconds": stage1_p95,
        "stage1_fit_cpu_seconds": stage1_seconds,
        "initial_strata_statistics": initial_statistics,
        "stage1_strata_statistics": stage1_statistics,
        "legacy_exact_attempt_initial_diagnostic_only": legacy_initial,
        "legacy_exact_attempt_stage1_diagnostic_only": legacy_stage1,
        "cold_jit_cpu_seconds": cold_jit_seconds,
        "performance_band": performance_band,
        "population_complete": population_complete,
        "envelope_semantics_complete": envelope_complete,
        "gate_reasons": gate_reasons,
        "prediction_envelope_measured_p95_mode_seconds": envelope_p95,
        "prediction_envelope_worst_measured_mode_seconds": envelope_worst,
        "prediction_envelope_population": envelope_population,
        "prediction_envelope_projection_seconds": envelope_seconds,
        "between_sample_and_mode_union_upper_seconds": envelope_bound_union_seconds,
        "grid_discreteness_upper_seconds": grid_discreteness_upper_seconds,
        "covariance_monte_carlo_realizations": monte_carlo_realizations,
        "covariance_monte_carlo_per_realization_upper_seconds": monte_carlo_per_realization_upper,
        "covariance_monte_carlo_upper_seconds": monte_carlo_seconds,
        "known_control_comparison_upper_seconds": known_control_seconds,
        "preflight_validation_cpu_seconds": preflight_seconds,
        "other_measured_validation_cpu_seconds": other_measured,
        "serialization_projected_cpu_seconds": append_seconds,
        "replay_manifest_verification_projected_cpu_seconds": replay_seconds,
        "complete_projected_cpu_seconds": subtotal,
        "complete_projected_cpu_hours": subtotal / 3600.0,
        "projected_25_attempt_sensitivity_cpu_seconds": ceiling_seconds,
        "projected_25_attempt_sensitivity_cpu_hours": ceiling_seconds / 3600.0,
        "complete_inputs_passed": complete_inputs,
        "complete_approved_envelope_path": envelope_complete,
        "numerical_scientific_parity_passed": parity_pass,
        "gate": gate,
        "gate_reason": reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "run"))
    parser.add_argument("output_root", type=Path)
    arguments = parser.parse_args()
    arguments.output_root.mkdir(parents=True, exist_ok=True)
    if arguments.mode == "preflight":
        result = preflight(arguments.output_root)
    else:
        result = run_benchmark(arguments.output_root)
    print(
        json.dumps(
            {
                "status": result.get("status"),
                "output_root": str(arguments.output_root),
                "identity": result.get("identity"),
            },
            sort_keys=True,
        )
    )
    return (
        0
        if result.get("status") == "preflight_passed"
        or result.get("status") in ("GO", "REVIEW", "HOLD")
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
