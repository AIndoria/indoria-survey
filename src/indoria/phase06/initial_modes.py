"""Per-mode propagation of the retained initial (range/rate cell) ensemble.

Every retained supported initial fit is one mode with its own conditional 4x4 covariance
C_m=(J^T J)^-1 in the fitted chart (physical units). This module propagates each mode to
arbitrary epochs in the local east/north tangent frame:

* central p_m(t): the mode's own fitted state, retarded observation direction, mapped through
  the caller's tangent chart (the same chart used for the outward-union slot centres);
* linear Sigma_m(t) = J_p C_m J_p^T with J_p the validated STM times the analytic retarded
  observation Jacobian times the analytic 6x4 chart-state Jacobian;
* nonlinear check: the spec's nine sigma points (centre and +/-3 columns of the deterministic
  4x4 Cholesky root in the fitted chart). The outward scale follows the Stage-II convention
  and never shrinks the linear ellipse.

A mode whose covariance is unavailable, or whose propagation or sigma point fails, is kept and
flagged unavailable for the affected mode-epochs; nothing is dropped or invented.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import numpy as np
from astropy.time import Time

from indoria.phase06.batched import integrate_batched
from indoria.phase06.contracts import SchemaError, canonical_sha256
from indoria.phase06.ephemeris import AU_KM, C_KM_S, DynamicsAssets
from indoria.phase06.physical import (
    ARCSEC_RAD,
    Attributable,
    _direction_and_basis,
    chart_state_and_jacobian,
    predict_observation,
    propagate,
)
from indoria.phase06.physical_ensemble import RetainedCell

NUMERICAL_TOLERANCE_ARCSEC = 0.01


@dataclass(frozen=True)
class InitialModePrediction:
    mode_ids: tuple[str, ...]
    mode_status: tuple[str, ...]
    epochs_tai: tuple[Time, ...]
    centers_arcsec: np.ndarray  # [mode, slot, 2] absolute tangent east/north
    linear_covariance_arcsec2: np.ndarray  # [mode, slot, 2, 2]
    covariance_arcsec2: np.ndarray  # [mode, slot, 2, 2], outward-scaled (>= linear)
    outward_scale: np.ndarray  # [mode, slot]
    available: np.ndarray  # [mode, slot] bool
    cpu_seconds: float

    @property
    def digest(self) -> str:
        return canonical_sha256(
            {
                "mode_ids": list(self.mode_ids),
                "status": list(self.mode_status),
                "centers": np.nan_to_num(self.centers_arcsec).reshape(-1).tolist(),
                "covariance": np.nan_to_num(self.covariance_arcsec2).reshape(-1).tolist(),
                "available": self.available.reshape(-1).astype(int).tolist(),
            }
        )


def _sigma_offsets(root: np.ndarray) -> np.ndarray:
    offsets = []
    for column in range(root.shape[1]):
        offsets.extend((3.0 * root[:, column], -3.0 * root[:, column]))
    return np.asarray(offsets)


def _propagate_one_mode(
    cell: RetainedCell,
    attributable: Attributable,
    epochs_tai: tuple[Time, ...],
    assets: DynamicsAssets,
    tangent_chart,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return centres, linear cov, scaled cov, scale and availability for one mode."""
    n_epochs = len(epochs_tai)
    centers = np.full((n_epochs, 2), np.nan)
    linear = np.full((n_epochs, 2, 2), np.nan)
    scaled = np.full((n_epochs, 2, 2), np.nan)
    scale = np.full(n_epochs, np.nan)
    available = np.zeros(n_epochs, dtype=bool)
    covariance = np.asarray(cell.covariance, dtype=np.float64)
    covariance = (covariance + covariance.T) / 2.0
    root = np.linalg.cholesky(covariance)
    parameters = np.asarray(cell.chart_parameters, dtype=np.float64)
    _, chart_jacobian = chart_state_and_jacobian(
        attributable, parameters, cell.range_au, cell.range_rate_km_s, assets
    )
    offsets = _sigma_offsets(root)  # 8 points
    sigma_states = [
        chart_state_and_jacobian(
            attributable, parameters + offset, cell.range_au, cell.range_rate_km_s, assets
        )[0]
        for offset in offsets
    ]
    state = cell.state
    tdb_epochs = tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai)
    central = propagate(state, tdb_epochs, assets)
    count = len(sigma_states)
    sigma_positions = np.asarray([s.position_barycentric_km for s in sigma_states])
    sigma_velocities = np.asarray([s.velocity_barycentric_km_s for s in sigma_states])
    reception_offsets = np.asarray(
        [(epoch - state.epoch_tdb).to_value(u.s) for epoch in tdb_epochs], dtype=np.float64
    )
    span = float(np.max(np.abs(reception_offsets), initial=0.0))
    range_bound = (
        np.linalg.norm(sigma_positions, axis=1)
        + np.linalg.norm(sigma_velocities, axis=1) * span
        + 2.0 * AU_KM
    )
    light_guard = range_bound / C_KM_S + 120.0
    lower = min(float(reception_offsets.min()), 0.0) - light_guard
    upper = np.full(count, max(float(reception_offsets.max()), 0.0) + 1.0)
    batched = integrate_batched(
        sigma_positions,
        sigma_velocities,
        np.full(count, float(state.epoch_tdb.jd1)),
        np.full(count, float(state.epoch_tdb.jd2)),
        None,
        lower,
        upper,
        assets,
    )
    fallback = set(batched.fallback_indices)
    fallback_props = {}
    for index in sorted(fallback):
        fallback_props[index] = propagate(
            sigma_states[index], tdb_epochs, assets, with_sensitivity=False
        )
    fallback_mask = np.asarray([i in fallback for i in range(count)], dtype=bool)

    def positions_at(seconds: np.ndarray) -> np.ndarray:
        safe = np.where(fallback_mask, 0.0, seconds)
        sampled, _ = batched.sample(safe, allow_fallback=True)
        positions = sampled[:, :3] * AU_KM
        for index in sorted(fallback):
            positions[index] = fallback_props[index].sample(float(seconds[index]))[0]
        return positions

    tolerance_rad = NUMERICAL_TOLERANCE_ARCSEC * ARCSEC_RAD
    for slot, epoch in enumerate(epochs_tai):
        try:
            observer = assets.observer_state(epoch)[0]
            prediction = predict_observation(central, epoch, observer, assets)
            _, east, north = _direction_and_basis(prediction.ra_rad, prediction.dec_rad)
            jacobian_state = np.vstack(
                [
                    east @ prediction.jacobian_unit_wrt_initial_state,
                    north @ prediction.jacobian_unit_wrt_initial_state,
                ]
            )
            jacobian_chart = jacobian_state @ chart_jacobian
            angular = jacobian_chart @ covariance @ jacobian_chart.T
            angular = (angular + angular.T) / 2.0
            inverse = np.linalg.inv(angular)
            reception = reception_offsets[slot]
            emissions = (
                reception
                - np.linalg.norm(
                    positions_at(np.full(count, reception)) - observer[None, :], axis=1
                )
                / C_KM_S
            )
            for _ in range(12):
                updated = (
                    reception
                    - np.linalg.norm(positions_at(emissions) - observer[None, :], axis=1) / C_KM_S
                )
                done = np.abs(updated - emissions) <= 1e-6
                emissions = updated
                if done.all():
                    break
            else:
                raise SchemaError("sigma_light_time_failed_to_converge")
            directions = positions_at(emissions) - observer[None, :]
            directions /= np.linalg.norm(directions, axis=1)[:, None]
            outward = 1.0
            for direction in directions:
                denominator = float(direction @ prediction.unit_icrs)
                if denominator <= 0:
                    raise SchemaError("sigma_point_outside_local_angular_chart")
                displacement = np.asarray(
                    [direction @ east / denominator, direction @ north / denominator]
                )
                norm = float(np.linalg.norm(displacement))
                radius = math.sqrt(max(float(displacement @ inverse @ displacement), 0.0))
                boundary = 3.0 * norm / radius if radius > 0 else math.inf
                if norm - boundary > tolerance_rad:
                    outward = max(outward, radius / 3.0)
            center = tangent_chart(prediction.ra_rad, prediction.dec_rad)
            if not (np.isfinite(center).all() and np.isfinite(angular).all()):
                raise SchemaError("non_finite_prediction")
        except (SchemaError, np.linalg.LinAlgError, RuntimeError, ValueError):
            continue
        centers[slot] = center
        linear[slot] = angular / ARCSEC_RAD**2
        scaled[slot] = angular * outward**2 / ARCSEC_RAD**2
        scale[slot] = outward
        available[slot] = True
    return centers, linear, scaled, scale, available


def propagate_initial_modes(
    cells: tuple[RetainedCell, ...],
    attributable: Attributable,
    epochs_tai: tuple[Time, ...],
    assets: DynamicsAssets,
    tangent_chart,
    *,
    id_prefix: str = "",
) -> InitialModePrediction:
    """Propagate every retained initial mode; ordering is (range_index, rate_index)."""
    start = time.process_time()
    ordered = tuple(sorted(cells, key=lambda c: (c.range_index, c.rate_index)))
    n, s = len(ordered), len(epochs_tai)
    centers = np.full((n, s, 2), np.nan)
    linear = np.full((n, s, 2, 2), np.nan)
    scaled = np.full((n, s, 2, 2), np.nan)
    scale = np.full((n, s), np.nan)
    available = np.zeros((n, s), dtype=bool)
    status: list[str] = []
    for index, cell in enumerate(ordered):
        if (
            cell.covariance_status != "ok"
            or cell.covariance is None
            or cell.chart_parameters is None
        ):
            status.append("covariance_unavailable")
            continue
        try:
            c, lin, sc, sca, av = _propagate_one_mode(
                cell, attributable, epochs_tai, assets, tangent_chart
            )
        except (SchemaError, np.linalg.LinAlgError, RuntimeError, ValueError) as error:
            status.append(f"propagation_failed:{type(error).__name__}")
            continue
        centers[index], linear[index], scaled[index], scale[index], available[index] = (
            c,
            lin,
            sc,
            sca,
            av,
        )
        status.append("ok" if av.all() else "partial_unavailable")
    return InitialModePrediction(
        tuple(id_prefix + cell.mode_id for cell in ordered),
        tuple(status),
        tuple(epochs_tai),
        centers,
        linear,
        scaled,
        scale,
        available,
        time.process_time() - start,
    )


def mode_summary(prediction: InitialModePrediction) -> dict[str, Any]:
    return {
        "modes": len(prediction.mode_ids),
        "mode_status_counts": {
            key: prediction.mode_status.count(key) for key in sorted(set(prediction.mode_status))
        },
        "unavailable_mode_epochs": int((~prediction.available).sum()),
        "digest": prediction.digest,
        "cpu_seconds": prediction.cpu_seconds,
    }


def common_mode_compatibility(
    prediction_centers_arcsec: np.ndarray,
    prediction_covariances_arcsec2: np.ndarray,
    available: np.ndarray,
    source_slots: tuple[int, ...],
    measured_arcsec: np.ndarray,
    measurement_sigma_arcsec: np.ndarray,
    *,
    limit: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-mode Stage-I link compatibility (same gate as ``modes_consistent_with_measurements``).

    Member k, measured at ``measured_arcsec[k]`` in the image of slot ``k``, is gated against the
    mode's own prediction from ``source_slots[k]`` (identity for the target, the permutation
    image in null replay): Mahalanobis radius of (x_k - p_m) under Sigma_m + sigma_k^2 I must be
    <= ``limit``. A mode-epoch that is unavailable is incompatible. Returns
    ``(member_pass[mode, member], compatible[mode])``.
    """
    n = prediction_centers_arcsec.shape[0]
    passed = np.zeros((n, len(source_slots)), dtype=bool)
    for k, source in enumerate(source_slots):
        residual = np.asarray(measured_arcsec[k])[None, :] - prediction_centers_arcsec[:, source]
        area = prediction_covariances_arcsec2[:, source] + float(
            measurement_sigma_arcsec[k]
        ) ** 2 * np.eye(2)
        a, b, c = area[:, 0, 0], area[:, 0, 1], area[:, 1, 1]
        determinant = a * c - b * b
        with np.errstate(invalid="ignore", divide="ignore"):
            radius = np.sqrt(
                (
                    c * residual[:, 0] ** 2
                    - 2 * b * residual[:, 0] * residual[:, 1]
                    + a * residual[:, 1] ** 2
                )
                / determinant
            )
        passed[:, k] = available[:, source] & np.isfinite(radius) & (radius <= limit)
    return passed, passed.all(axis=1) if passed.shape[1] else np.zeros(n, dtype=bool)
