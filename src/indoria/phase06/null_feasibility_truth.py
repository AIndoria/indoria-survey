"""Frozen truth-only generator for the Package-0 null-feasibility study.

This module produces hidden synthetic states and then exposes only noisy angular observations to
the fitter. It contains no search, fit, geometry-selection, or pixel interface.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import astropy.units as u
import erfa
import numpy as np
from astropy.time import Time, TimeDelta

from indoria.phase06.contracts import canonical_sha256
from indoria.phase06.ephemeris import AU_KM, C_KM_S, DynamicsAssets
from indoria.phase06.physical import (
    ARCSEC_RAD,
    AstrometryBatch,
    PhysicalState,
    _direction_and_basis,
    earth_hill_and_energy,
    predict_observation,
    propagate,
)

APPROVED_PLAN_SHA256 = "2c2244cac316da3336b76a8f58b8ef3d49e55ee9d6ff1c2d92b94fad4945912a"
PRIMARY_GRID_SHA256 = "2f7e609ebfd6ae37e5d1f6ce0ffcd85c26df525a026b766dd41669be1d8fe4a9"
NOISE_A_SHA256 = "6e08f6c29b89c689ff43b1b606b2c99be7c151753b4909ed1959696a5b9feb68"
NOISE_B_SHA256 = "4305b8e24e08f15aa8b0f7e8a3b8f15a5a88bc1608a645fd8a658758595d9854"
NOISE_B_CELLS = ("N01", "N03", "N10", "N12", "N19", "N21", "N28", "N30")
REFERENCE_UTC = datetime(2026, 9, 15, 12, tzinfo=UTC)
ORIGINAL_MINUTES = (-30.0, -15.0, 30.0, 45.0)
NOISE_A_INTEGER_MATRIX = (
    (251992858937, -585239806309),
    (-89851944704, -3074253553375),
    (262738738050, 1192187747064),
    (1171333619854, 672093384028),
)
NOISE_B_INTEGER_MATRIX = (
    (484760245676, -1002313904286),
    (2247208226706, 860555686174),
    (-68848914144, 312026427210),
    (-153496696359, -183201444696),
)
DISTANCES_AU = ("0.10", "0.20")
RATES_DEG_DAY = ("0.40", "0.80")
GEOMETRIES = ("opposition", "east", "west")
RADIAL_CLASSES = ("inward", "zero", "outward")
TEMPLATE_ROTATION_DEG = {"opposition": 180.0, "east": 90.0, "west": -90.0}
SENSITIVITY_SUN_EARTH_MU_RATIO = None  # recorded only for diagnostic provenance


@dataclass(frozen=True)
class TruthCell:
    cell_id: str
    distance_au: str
    rate_deg_day: str
    geometry: str
    radial_class: str

    def canonical_row(self) -> list[str]:
        return [self.cell_id, self.distance_au, self.rate_deg_day, self.geometry, self.radial_class]


@dataclass(frozen=True)
class TruthGeneration:
    cell: TruthCell
    valid: bool
    reason: str | None
    state: PhysicalState | None
    truth_record: dict[str, Any]
    directions_icrs: tuple[np.ndarray, ...] = ()


def ordered_primary_grid() -> tuple[TruthCell, ...]:
    rows = []
    for index, values in enumerate(
        itertools.product(DISTANCES_AU, RATES_DEG_DAY, GEOMETRIES, RADIAL_CLASSES), start=1
    ):
        rows.append(TruthCell(f"N{index:02d}", *values))
    return tuple(rows)


def _compact_json(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def primary_grid_bytes() -> bytes:
    return _compact_json([cell.canonical_row() for cell in ordered_primary_grid()])


def derive_noise_integer_matrix(tag: str) -> tuple[tuple[int, int], ...]:
    raw_plan_digest = bytes.fromhex(APPROVED_PLAN_SHA256)
    rows = []
    for index in range(4):
        digest = hashlib.sha256(raw_plan_digest + tag.encode("ascii") + bytes([index])).digest()
        words = (int.from_bytes(digest[:8], "big"), int.from_bytes(digest[8:16], "big"))
        uniform_a = ((words[0] >> 12) + 0.5) / 2**52
        uniform_b = ((words[1] >> 12) + 0.5) / 2**52
        radius = math.sqrt(-2.0 * math.log(uniform_a))
        east = radius * math.cos(2.0 * math.pi * uniform_b)
        north = radius * math.sin(2.0 * math.pi * uniform_b)
        rows.append((round(east * 1e12), round(north * 1e12)))
    return tuple(rows)


def verify_frozen_inputs() -> dict[str, str]:
    grid_bytes = primary_grid_bytes()
    noise_a_bytes = _compact_json([list(row) for row in NOISE_A_INTEGER_MATRIX])
    noise_b_bytes = _compact_json([list(row) for row in NOISE_B_INTEGER_MATRIX])
    derived_a = derive_noise_integer_matrix("phase06-package0-null-feasibility-v1/noise")
    derived_b = derive_noise_integer_matrix(
        "phase06-package0-null-feasibility-v1/noise-sensitivity-b"
    )
    observed = {
        "primary_grid_sha256": hashlib.sha256(grid_bytes).hexdigest(),
        "noise_a_sha256": hashlib.sha256(noise_a_bytes).hexdigest(),
        "noise_b_sha256": hashlib.sha256(noise_b_bytes).hexdigest(),
    }
    if observed != {
        "primary_grid_sha256": PRIMARY_GRID_SHA256,
        "noise_a_sha256": NOISE_A_SHA256,
        "noise_b_sha256": NOISE_B_SHA256,
    }:
        raise RuntimeError("frozen_null_feasibility_input_digest_mismatch")
    if derived_a != NOISE_A_INTEGER_MATRIX or derived_b != NOISE_B_INTEGER_MATRIX:
        raise RuntimeError("published_noise_derivation_mismatch")
    return observed


def _epoch_utc(minutes: float) -> Time:
    return (
        Time(REFERENCE_UTC.replace(tzinfo=None), scale="utc")
        + TimeDelta(minutes * 60, format="sec")
    ).tai


def _retarded_sun_direction(
    reception_tai: Time, observer_position: np.ndarray, assets: DynamicsAssets
) -> tuple[np.ndarray, Time, np.ndarray, np.ndarray]:
    reception_tdb = assets.tdb_from_tai(reception_tai)
    emission = reception_tdb - TimeDelta(500.0, format="sec")
    sun_position = sun_velocity = None
    for _ in range(12):
        sun_position, sun_velocity = assets.body_state(10, emission)
        relative = sun_position - observer_position
        updated = reception_tdb - TimeDelta(float(np.linalg.norm(relative)) / C_KM_S, format="sec")
        if abs(float((updated - emission).to_value(u.s))) <= 1e-6:
            emission = updated
            sun_position, sun_velocity = assets.body_state(10, emission)
            relative = sun_position - observer_position
            direction = relative / np.linalg.norm(relative)
            return direction, emission, sun_position, sun_velocity
        emission = updated
    raise RuntimeError("retarded_sun_geometry_failed")


def _ecliptic_pole_icrs() -> np.ndarray:
    # ERFA's IAU 2006 matrix maps GCRS/ICRS Cartesian components to the mean ecliptic of date.
    # Its transpose maps the ecliptic north unit vector back to the pinned J2000 equatorial axes.
    matrix = np.asarray(erfa.ecm06(2000.0, 0.0), dtype=np.float64)
    pole = matrix.T @ np.array([0.0, 0.0, 1.0])
    return pole / np.linalg.norm(pole)


def _rodrigues(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    return (
        vector * math.cos(angle)
        + np.cross(axis, vector) * math.sin(angle)
        + axis * float(axis @ vector) * (1.0 - math.cos(angle))
    )


def _radial_interval(
    observer_velocity: np.ndarray,
    rho_km: float,
    direction: np.ndarray,
    direction_rate_s: np.ndarray,
    sun_velocity: np.ndarray,
    relative_position_km: np.ndarray,
    gm_sun_km3_s2: float,
) -> tuple[float | None, float | None, str | None, tuple[float, float, float]]:
    b = observer_velocity + rho_km * direction_rate_s - sun_velocity
    d = direction + sun_velocity / C_KM_S
    h = 2.0 * gm_sun_km3_s2 / float(np.linalg.norm(relative_position_km))
    qa = float(d @ d) - h / C_KM_S**2
    qb = 2.0 * float(b @ d) + 2.0 * h / C_KM_S
    qc = float(b @ b) - h
    if qc >= 0:
        return None, None, "zero_radial_speed_not_heliocentrically_bound", (qa, qb, qc)
    if abs(qa) <= np.finfo(float).eps * max(1.0, abs(qb), abs(qc)):
        if qb == 0.0:
            return None, None, "radial_energy_interval_undefined", (qa, qb, qc)
        root = -qc / qb
        if qb > 0:
            return None, root, "inward_radial_edge_unbounded", (qa, qb, qc)
        return root, None, "outward_radial_edge_unbounded", (qa, qb, qc)
    discriminant = qb * qb - 4.0 * qa * qc
    if not math.isfinite(discriminant) or discriminant <= 0.0:
        return None, None, "radial_energy_roots_invalid", (qa, qb, qc)
    square = math.sqrt(discriminant)
    roots = sorted(((-qb - square) / (2.0 * qa), (-qb + square) / (2.0 * qa)))
    low, high = roots
    if qa > 0.0 and low < 0.0 < high:
        return low, high, None, (qa, qb, qc)
    if qa < 0.0 and low > 0.0:
        return None, low, "inward_radial_edge_unbounded", (qa, qb, qc)
    if qa < 0.0 and high < 0.0:
        return high, None, "outward_radial_edge_unbounded", (qa, qb, qc)
    return None, None, "radial_energy_interval_not_connected_to_zero", (qa, qb, qc)


def generate_truth(cell: TruthCell, assets: DynamicsAssets) -> TruthGeneration:
    reference_tai = _epoch_utc(0.0)
    observer_position, observer_velocity, reference_tdb = assets.observer_state(reference_tai)
    sun_direction, sun_emission, _, _ = _retarded_sun_direction(
        reference_tai, observer_position, assets
    )
    pole = _ecliptic_pole_icrs()
    projected_sun = sun_direction - float(sun_direction @ pole) * pole
    projected_norm = float(np.linalg.norm(projected_sun))
    if not math.isfinite(projected_norm) or projected_norm <= 0.0:
        return TruthGeneration(cell, False, "sun_projection_degenerate", None, {})
    projected_sun /= projected_norm
    direction = _rodrigues(projected_sun, pole, math.radians(TEMPLATE_ROTATION_DEG[cell.geometry]))
    direction /= np.linalg.norm(direction)
    omega = math.radians(float(cell.rate_deg_day)) / 86400.0
    direction_rate = omega * np.cross(pole, direction)
    rho_km = float(cell.distance_au) * AU_KM
    emission_tdb = reference_tdb - TimeDelta(rho_km / C_KM_S, format="sec")
    object_position = observer_position + rho_km * direction
    sun_position, sun_velocity = assets.body_state(10, emission_tdb)
    relative_position = object_position - sun_position
    inward_edge, outward_edge, interval_reason, polynomial = _radial_interval(
        observer_velocity,
        rho_km,
        direction,
        direction_rate,
        sun_velocity,
        relative_position,
        assets.gm_km3_s2[10],
    )
    radial_speeds = {
        "inward": None if inward_edge is None else 0.5 * inward_edge,
        "zero": 0.0,
        "outward": None if outward_edge is None else 0.5 * outward_edge,
    }
    if interval_reason == "zero_radial_speed_not_heliocentrically_bound":
        invalid_reason = interval_reason
    else:
        invalid_reason = None
    radial_speed = radial_speeds[cell.radial_class]
    if radial_speed is None:
        invalid_reason = interval_reason or f"{cell.radial_class}_radial_edge_unavailable"
    if invalid_reason:
        return TruthGeneration(
            cell,
            False,
            invalid_reason,
            None,
            {
                "reference_tai": [float(reference_tai.jd1), float(reference_tai.jd2)],
                "reference_tdb": [float(reference_tdb.jd1), float(reference_tdb.jd2)],
                "emission_tdb": [float(emission_tdb.jd1), float(emission_tdb.jd2)],
                "sun_emission_tdb": [float(sun_emission.jd1), float(sun_emission.jd2)],
                "direction_icrs": direction.tolist(),
                "direction_rate_icrs_s": direction_rate.tolist(),
                "radial_roots_km_s": [inward_edge, outward_edge],
                "radial_energy_polynomial": list(polynomial),
                "reason": invalid_reason,
            },
        )
    if radial_speed >= C_KM_S:
        return TruthGeneration(cell, False, "radial_speed_reaches_light_speed_pole", None, {})
    object_velocity = (observer_velocity + rho_km * direction_rate + radial_speed * direction) / (
        1.0 - radial_speed / C_KM_S
    )
    state = PhysicalState(object_position, object_velocity, emission_tdb)
    geocentric_distance, hill_radius, heliocentric_energy = earth_hill_and_energy(
        state, emission_tdb, assets
    )
    hill_clearance = geocentric_distance - hill_radius
    energy_margin = -heliocentric_energy
    if not (hill_clearance > 0.0 and energy_margin > 0.0):
        return TruthGeneration(
            cell,
            False,
            "truth_state_failed_independent_bound_or_hill_check",
            None,
            {
                "radial_roots_km_s": [inward_edge, outward_edge],
                "chosen_radial_speed_km_s": radial_speed,
                "hill_clearance_km": hill_clearance,
                "bound_energy_margin_km2_s2": energy_margin,
                "radial_energy_polynomial": list(polynomial),
            },
        )
    observation_epochs = tuple(_epoch_utc(minutes) for minutes in ORIGINAL_MINUTES)
    try:
        propagation = propagate(
            state,
            tuple(assets.tdb_from_tai(epoch) for epoch in observation_epochs),
            assets,
            with_sensitivity=False,
        )
        directions = []
        for epoch in observation_epochs:
            observer = assets.observer_state(epoch)[0]
            predicted = predict_observation(propagation, epoch, observer, assets)
            directions.append(predicted.unit_icrs)
    except Exception as error:  # noqa: BLE001 - generator failures are typed invalid truths
        return TruthGeneration(
            cell,
            False,
            f"truth_observation_model_invalid:{type(error).__name__}",
            None,
            {
                "radial_roots_km_s": [inward_edge, outward_edge],
                "chosen_radial_speed_km_s": radial_speed,
                "hill_clearance_km": hill_clearance,
                "bound_energy_margin_km2_s2": energy_margin,
                "radial_energy_polynomial": list(polynomial),
            },
        )
    sun_vector = sun_direction
    elongation = math.degrees(math.acos(float(np.clip(sun_vector @ direction, -1.0, 1.0))))
    truth_record = {
        "reference_tai": [float(reference_tai.jd1), float(reference_tai.jd2)],
        "reference_tdb": [float(reference_tdb.jd1), float(reference_tdb.jd2)],
        "emission_tdb": [float(emission_tdb.jd1), float(emission_tdb.jd2)],
        "sun_emission_tdb": [float(sun_emission.jd1), float(sun_emission.jd2)],
        "direction_icrs": direction.tolist(),
        "direction_rate_icrs_s": direction_rate.tolist(),
        "distance_km": rho_km,
        "rate_deg_day": float(cell.rate_deg_day),
        "solar_elongation_deg": elongation,
        "radial_class": cell.radial_class,
        "radial_roots_km_s": [inward_edge, outward_edge],
        "chosen_radial_speed_km_s": float(radial_speed),
        "hill_clearance_km": hill_clearance,
        "bound_energy_margin_km2_s2": energy_margin,
        "radial_energy_polynomial": list(polynomial),
        "state_sha256": canonical_sha256(
            {
                "position_barycentric_km": state.position_barycentric_km.tolist(),
                "velocity_barycentric_km_s": state.velocity_barycentric_km_s.tolist(),
                "epoch_tdb": [float(state.epoch_tdb.jd1), float(state.epoch_tdb.jd2)],
            }
        ),
    }
    return TruthGeneration(cell, True, None, state, truth_record, tuple(directions))


def measured_astrometry(
    truth: TruthGeneration,
    noise_id: str,
    integer_matrix: tuple[tuple[int, int], ...],
) -> AstrometryBatch:
    if not truth.valid or truth.state is None or len(truth.directions_icrs) != 4:
        raise ValueError("invalid_truth_cannot_generate_measurement_batch")
    epochs = tuple(_epoch_utc(minutes) for minutes in ORIGINAL_MINUTES)
    standardized = np.asarray(integer_matrix, dtype=np.float64) * 1e-12
    noise_arcsec = standardized * 0.25
    ra, dec = [], []
    for direction, (east_arcsec, north_arcsec) in zip(
        truth.directions_icrs, noise_arcsec, strict=True
    ):
        _, east, north = _direction_and_basis(
            float(math.atan2(direction[1], direction[0]) % (2 * math.pi)),
            float(math.asin(direction[2])),
        )
        perturbed = direction + ARCSEC_RAD * (east_arcsec * east + north_arcsec * north)
        perturbed /= np.linalg.norm(perturbed)
        ra.append(float(math.atan2(perturbed[1], perturbed[0]) % (2 * math.pi)))
        dec.append(float(math.asin(np.clip(perturbed[2], -1.0, 1.0))))
    covariance = np.eye(8, dtype=np.float64) * (0.25**2)
    parent = canonical_sha256(
        {
            "truth_cell_id": truth.cell.cell_id,
            "noise_id": noise_id,
            "tai": [[float(epoch.jd1), float(epoch.jd2)] for epoch in epochs],
            "ra_rad": ra,
            "dec_rad": dec,
            "covariance_arcsec2": covariance.tolist(),
            "noise_integer_matrix": [list(row) for row in integer_matrix],
        }
    )
    exposure_ids = tuple(f"{truth.cell.cell_id}:{noise_id}:original:{i:02d}" for i in range(4))
    return AstrometryBatch(
        epochs,
        np.asarray(ra, dtype=np.float64),
        np.asarray(dec, dtype=np.float64),
        covariance,
        exposure_ids,
        parent,
        original_exposure_ids=exposure_ids,
    )
