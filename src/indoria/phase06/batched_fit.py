"""Batched four-parameter initial and six-state Stage-I physical refits."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
from astropy.time import Time
from numba.typed import List as _TypedList

from indoria.phase06 import compiled as _compiled
from indoria.phase06.batched import integrate_batched
from indoria.phase06.contracts import SchemaError
from indoria.phase06.ephemeris import AU_KM, C_KM_S, DynamicsAssets
from indoria.phase06.physical import (
    ARCSEC_RAD,
    AstrometryBatch,
    Attributable,
    FitRecord,
    PhysicalState,
    _chart_seed_parameters,
    _evaluate_initial_parameters,
    _evaluate_stage1_parameters,
    _gnomonic_residual_and_jacobian,
    _marginal_epoch_chi2,
    _mode_covariance,
    _numerical_floor_converged,
    _original_joint_chi2,
    _physical_derivative,
    _project_stage1_scaled,
    _projected_stage1_gradient,
    _stage1_physical_from_scaled,
    _stage1_residual_gate_ambiguities,
    _stage1_scaled_bounds,
    _state_from_stage1_parameters,
    _state_range_and_rate,
    _validate_batch,
    _whitened_measurements,
    chart_state_and_jacobian,
    earth_hill_and_energy,
)

BATCH_FORMATION_POLICY = (
    "all supplied cells form the initial batch in original index order; each LM iteration "
    "evaluates the active cells (not converged, not failed, attempts below the cap) in original "
    "index order as one batch; the augmented re-check batch is the accepted-state-only subset in "
    "original index order; an exception batch is retried as singletons in index order; the "
    "refinement bucket step is set by the maximum required span of the cells active in the "
    "bucket; no cell reordering, neighbour reuse or warm start"
)


@dataclass(frozen=True)
class BatchedFitWork:
    records: tuple[FitRecord, ...]
    active_cell_indices: tuple[int, ...]
    shared_operations: tuple[dict[str, float | int | str], ...]
    elapsed_cpu_seconds: float
    fallback_cell_indices: tuple[int, ...]
    fallback_cpu_seconds_by_cell: dict[int, float] = field(default_factory=dict)
    fallback_calls_by_cell: dict[int, int] = field(default_factory=dict)
    fallback_failure_types_by_cell: dict[int, tuple[str, ...]] = field(default_factory=dict)
    batch_composition_digest: str = ""
    maximum_batch_size: int = 0
    batch_formation_policy: str = ""


def _time_offsets(
    epochs: tuple[Time, ...], states: list[PhysicalState], assets: DynamicsAssets
) -> np.ndarray:
    reception_tdb = tuple(assets.tdb_from_tai(epoch) for epoch in epochs)
    reception_first = np.asarray([float(epoch.jd1) for epoch in reception_tdb])
    reception_second = np.asarray([float(epoch.jd2) for epoch in reception_tdb])
    state_first = np.asarray([float(state.epoch_tdb.jd1) for state in states])
    state_second = np.asarray([float(state.epoch_tdb.jd2) for state in states])
    return (
        (reception_first[None, :] - state_first[:, None])
        + (reception_second[None, :] - state_second[:, None])
    ) * 86400.0


def _predict_batch_numpy(
    batch: AstrometryBatch,
    epochs: tuple[Time, ...],
    states: list[PhysicalState],
    sensitivities_scaled: np.ndarray | None,
    assets: DynamicsAssets,
    observed: tuple[np.ndarray, ...],
    base_step_seconds: float = 21600.0,
    minimum_factors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, int, np.ndarray, tuple[int, ...], dict[int, str]]:
    """Return measured-frame residuals and q-Jacobians for an active batch."""
    count = len(states)
    parameter_count = 0 if sensitivities_scaled is None else int(sensitivities_scaled.shape[2])
    offsets = _time_offsets(epochs, states, assets)
    # Match the scalar oracle's certified, trajectory-specific emission
    # interval. The global SPK cache still spans the authorized 50-au domain;
    # an individual fit integrates only a conservative bound for its own
    # barycentric state and observation span.
    spans = np.max(np.abs(offsets), axis=1)
    positions_km = np.asarray([state.position_barycentric_km for state in states])
    velocities_km_s = np.asarray([state.velocity_barycentric_km_s for state in states])
    range_bound_km = (
        np.linalg.norm(positions_km, axis=1)
        + np.linalg.norm(velocities_km_s, axis=1) * spans
        + 2.0 * AU_KM
    )
    light_margin_seconds = range_bound_km / C_KM_S + 120.0
    low = offsets.min(axis=1) - light_margin_seconds
    high = offsets.max(axis=1) + 1.0
    origins = [state.epoch_tdb for state in states]
    propagation = integrate_batched(
        np.asarray([state.position_barycentric_km for state in states]),
        np.asarray([state.velocity_barycentric_km_s for state in states]),
        np.asarray([float(epoch.jd1) for epoch in origins]),
        np.asarray([float(epoch.jd2) for epoch in origins]),
        sensitivities_scaled,
        low,
        high,
        assets,
        base_step_seconds=base_step_seconds,
        minimum_factors=minimum_factors,
    )
    fallback = propagation.fallback_indices
    fallback_set = set(fallback)
    raw_residual = np.full((count, 2 * len(epochs)), np.nan, dtype=np.float64)
    raw_jacobian = np.full((count, 2 * len(epochs), parameter_count), np.nan, dtype=np.float64)
    directions, east, north, _chol, sorted_epochs = observed
    light_iterations = 0
    successful = np.asarray(
        [index for index in range(count) if index not in fallback_set], dtype=int
    )

    for observation_index, epoch in enumerate(sorted_epochs):
        observer_pos, _, _ = assets.observer_state(epoch)
        reception_offset = offsets[:, observation_index]
        reception_sample_times = np.where(
            np.isin(np.arange(count), successful), reception_offset, 0.0
        )
        reception_states, _ = propagation.sample(reception_sample_times, allow_fallback=True)
        reception_positions = reception_states[:, :3] * AU_KM
        initial_range = np.linalg.norm(reception_positions - observer_pos[None, :], axis=1)
        emission = np.where(
            np.isin(np.arange(count), successful),
            reception_offset - initial_range / C_KM_S,
            reception_offset,
        )
        converged = np.zeros(count, dtype=bool)
        iterations = np.zeros(count, dtype=np.int64)
        for iteration in range(1, 13):
            position_scaled, _ = propagation.sample(emission, allow_fallback=True)
            position = position_scaled[:, :3] * AU_KM
            relative = position - observer_pos[None, :]
            distance = np.linalg.norm(relative, axis=1)
            valid = np.isfinite(distance) & (distance > 0.0)
            direction = np.zeros_like(relative)
            direction[valid] = relative[valid] / distance[valid, None]
            updated = reception_offset - distance / C_KM_S
            newly = (
                valid
                & ~converged
                & (np.abs(updated - emission) <= 1e-6)
                & np.asarray([index not in fallback_set for index in range(count)])
            )
            iterations[~converged & valid] = iteration
            emission[newly] = updated[newly]
            converged |= newly
            emission[~converged & valid] = updated[~converged & valid]
            if np.all(converged | np.asarray([index in fallback_set for index in range(count)])):
                break
        failed_light = (~converged) & np.asarray(
            [index not in fallback_set for index in range(count)]
        )
        if np.any(failed_light):
            raise SchemaError("light_time_failed_to_converge_in_batched_fit")
        if len(successful):
            position_scaled, sensitivity_scaled = propagation.sample(emission, allow_fallback=True)
            position = position_scaled[:, :3] * AU_KM
            velocity = position_scaled[:, 3:6] * 30.0
            relative = position - observer_pos[None, :]
            distance = np.linalg.norm(relative, axis=1)
            unit = relative / distance[:, None]
            final_update = offsets[:, observation_index] - distance / C_KM_S
            if np.any(np.abs(final_update[successful] - emission[successful]) > 1e-6):
                raise SchemaError("light_time_final_equation_not_converged")
            sensitivity_position = sensitivity_scaled[:, :3, :] * AU_KM
            denominator = C_KM_S + np.einsum("ni,ni->n", unit, velocity)
            if (
                np.any(denominator[successful] <= 0.0)
                or not np.isfinite(denominator[successful]).all()
            ):
                raise SchemaError("light_time_jacobian_denominator_invalid")
            d_emission = -np.einsum("ni,nip->np", unit, sensitivity_position) / denominator[:, None]
            retarded_sensitivity = (
                sensitivity_position + velocity[:, :, None] * d_emission[:, None, :]
            )
            projection = np.eye(3)[None, :, :] - unit[:, :, None] * unit[:, None, :]
            direction_jacobian = (
                np.einsum("nij,njp->nip", projection, retarded_sensitivity)
                / distance[:, None, None]
            )
            for index in successful:
                if not np.isfinite(unit[index]).all():
                    raise SchemaError("light_time_range_invalid")
                coords, jac = _gnomonic_residual_and_jacobian(
                    unit[index],
                    direction_jacobian[index],
                    directions[observation_index],
                    east[observation_index],
                    north[observation_index],
                )
                raw_residual[index, 2 * observation_index : 2 * observation_index + 2] = coords
                raw_jacobian[index, 2 * observation_index : 2 * observation_index + 2] = jac
        light_iterations += int(iterations[successful].sum())

    return _finish_prediction(
        batch,
        len(epochs),
        states,
        assets,
        observed,
        propagation,
        raw_residual,
        raw_jacobian,
        successful,
        light_iterations,
        parameter_count,
    )


_RECEPTION_CACHE: dict[int, tuple] = {}
_OBSERVER_CACHE: dict[int, tuple] = {}
_CACHE_LIMIT = 64


def _reception_jd(
    epochs: tuple[Time, ...], assets: DynamicsAssets
) -> tuple[np.ndarray, np.ndarray]:
    """Fit invariant: reception-TDB parts for a frozen epoch tuple (identity-keyed, ref held)."""
    hit = _RECEPTION_CACHE.get(id(epochs))
    if hit is not None and hit[0] is epochs and hit[1] is assets:
        return hit[2], hit[3]
    reception_tdb = tuple(assets.tdb_from_tai(epoch) for epoch in epochs)
    first = np.asarray([float(epoch.jd1) for epoch in reception_tdb])
    second = np.asarray([float(epoch.jd2) for epoch in reception_tdb])
    if len(_RECEPTION_CACHE) >= _CACHE_LIMIT:
        _RECEPTION_CACHE.clear()
    _RECEPTION_CACHE[id(epochs)] = (epochs, assets, first, second)
    return first, second


def _observer_positions(sorted_epochs: tuple[Time, ...], assets: DynamicsAssets) -> np.ndarray:
    """Fit invariant: observer barycentric positions at frozen reception epochs."""
    hit = _OBSERVER_CACHE.get(id(sorted_epochs))
    if hit is not None and hit[0] is sorted_epochs and hit[1] is assets:
        return hit[2]
    positions = np.ascontiguousarray(
        np.asarray([assets.observer_state(epoch)[0] for epoch in sorted_epochs], dtype=np.float64)
    )
    if len(_OBSERVER_CACHE) >= _CACHE_LIMIT:
        _OBSERVER_CACHE.clear()
    _OBSERVER_CACHE[id(sorted_epochs)] = (sorted_epochs, assets, positions)
    return positions


def _predict_batch(
    batch: AstrometryBatch,
    epochs: tuple[Time, ...],
    states: list[PhysicalState],
    sensitivities_scaled: np.ndarray | None,
    assets: DynamicsAssets,
    observed: tuple[np.ndarray, ...],
    base_step_seconds: float = 21600.0,
    minimum_factors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, int, np.ndarray, tuple[int, ...], dict[int, str]]:
    """A4: residuals and q-Jacobians through the compiled observation-model kernel.

    The integration (A1), batch formation, whitening, fallback routing and every control
    decision are exactly those of ``_predict_batch_numpy``; a kernel failure is replayed
    through the reference implementation so the typed exception is the validated one.
    """
    if _compiled.reference_mode():
        return _predict_batch_numpy(
            batch,
            epochs,
            states,
            sensitivities_scaled,
            assets,
            observed,
            base_step_seconds,
            minimum_factors,
        )
    count = len(states)
    parameter_count = 0 if sensitivities_scaled is None else int(sensitivities_scaled.shape[2])
    reception_first, reception_second = _reception_jd(epochs, assets)
    origins = [state.epoch_tdb for state in states]
    state_first = np.asarray([float(epoch.jd1) for epoch in origins])
    state_second = np.asarray([float(epoch.jd2) for epoch in origins])
    offsets = (
        (reception_first[None, :] - state_first[:, None])
        + (reception_second[None, :] - state_second[:, None])
    ) * 86400.0
    spans = np.max(np.abs(offsets), axis=1)
    positions_km = np.asarray([state.position_barycentric_km for state in states])
    velocities_km_s = np.asarray([state.velocity_barycentric_km_s for state in states])
    range_bound_km = (
        np.linalg.norm(positions_km, axis=1)
        + np.linalg.norm(velocities_km_s, axis=1) * spans
        + 2.0 * AU_KM
    )
    light_margin_seconds = range_bound_km / C_KM_S + 120.0
    low = offsets.min(axis=1) - light_margin_seconds
    high = offsets.max(axis=1) + 1.0
    propagation = integrate_batched(
        positions_km,
        velocities_km_s,
        state_first,
        state_second,
        sensitivities_scaled,
        low,
        high,
        assets,
        base_step_seconds=base_step_seconds,
        minimum_factors=minimum_factors,
    )
    fallback = propagation.fallback_indices
    directions, east, north, _chol, sorted_epochs = observed
    fallback_mask = np.zeros(count, dtype=np.bool_)
    if fallback:
        fallback_mask[np.asarray(fallback, dtype=np.int64)] = True
    successful_mask = ~fallback_mask
    successful = np.flatnonzero(successful_mask)
    if not len(successful):
        # Every trajectory is a scalar-oracle fallback: nothing for the kernel to evaluate.
        return _finish_prediction(
            batch,
            len(epochs),
            states,
            assets,
            observed,
            propagation,
            np.full((count, 2 * len(sorted_epochs)), np.nan, dtype=np.float64),
            np.full((count, 2 * len(sorted_epochs), parameter_count), np.nan, dtype=np.float64),
            successful,
            0,
            parameter_count,
        )
    width = 6 + 6 * parameter_count
    dense_y0 = _TypedList()
    dense_polynomial = _TypedList()
    step_seconds: list[float] = []
    step_counts: list[int] = []
    forward_bucket = np.full(count, -1, dtype=np.int64)
    forward_row = np.zeros(count, dtype=np.int64)
    forward_coverage = np.zeros(count, dtype=np.float64)
    backward_bucket = np.full(count, -1, dtype=np.int64)
    backward_row = np.zeros(count, dtype=np.int64)
    backward_coverage = np.zeros(count, dtype=np.float64)
    for buckets, target in (
        (propagation.forward, (forward_bucket, forward_row, forward_coverage)),
        (propagation.backward, (backward_bucket, backward_row, backward_coverage)),
    ):
        for bucket in buckets:
            if bucket.dense_y0 is None or bucket.dense_polynomial is None:
                return _predict_batch_numpy(
                    batch,
                    epochs,
                    states,
                    sensitivities_scaled,
                    assets,
                    observed,
                    base_step_seconds,
                    minimum_factors,
                )
            ordinal = len(step_seconds)
            dense_y0.append(bucket.dense_y0)
            dense_polynomial.append(bucket.dense_polynomial)
            step_seconds.append(bucket.step_seconds)
            step_counts.append(len(bucket.steps))
            target[0][bucket.indices] = ordinal
            target[1][bucket.indices] = bucket.dense_rows
            target[2][bucket.indices] = bucket.coverage
    if not step_seconds:  # a typed list needs a concrete element type
        dense_y0.append(np.zeros((1, 1, width)))
        dense_polynomial.append(np.zeros((1, 7, 1, width)))
        step_seconds.append(1.0)
        step_counts.append(1)
    raw_residual = np.full((count, 2 * len(sorted_epochs)), np.nan, dtype=np.float64)
    raw_jacobian = np.full(
        (count, 2 * len(sorted_epochs), parameter_count), np.nan, dtype=np.float64
    )
    code, _observation_index, light_iterations = _compiled.predict_observations(
        np.ascontiguousarray(offsets),
        successful_mask,
        fallback_mask,
        _observer_positions(sorted_epochs, assets),
        np.ascontiguousarray(directions, dtype=np.float64),
        np.ascontiguousarray(east, dtype=np.float64),
        np.ascontiguousarray(north, dtype=np.float64),
        np.ascontiguousarray(propagation.initial_values),
        forward_bucket,
        forward_row,
        forward_coverage,
        backward_bucket,
        backward_row,
        backward_coverage,
        dense_y0,
        dense_polynomial,
        np.asarray(step_seconds, dtype=np.float64),
        np.asarray(step_counts, dtype=np.int64),
        parameter_count,
        raw_residual,
        raw_jacobian,
    )
    if code:
        # Reproduce the validated typed exception through the reference implementation.
        _predict_batch_numpy(
            batch,
            epochs,
            states,
            sensitivities_scaled,
            assets,
            observed,
            base_step_seconds,
            minimum_factors,
        )
        raise SchemaError(_compiled.OBSERVATION_MESSAGES[int(code)])
    return _finish_prediction(
        batch,
        len(epochs),
        states,
        assets,
        observed,
        propagation,
        raw_residual,
        raw_jacobian,
        successful,
        int(light_iterations),
        parameter_count,
    )


def _batched_physical_derivative(state: PhysicalState, assets: DynamicsAssets) -> np.ndarray:
    """A3: compiled ``_physical_derivative`` for the batched path (scalar oracle unchanged)."""
    if not _compiled.reference_mode():
        derivative = _compiled.physical_derivative_vector(
            float(state.epoch_tdb.jd1),
            float(state.epoch_tdb.jd2),
            state.position_barycentric_km,
            state.velocity_barycentric_km_s,
            assets,
        )
        if derivative is not None:
            return derivative
    return _physical_derivative(state, assets)  # reference value, or the validated typed failure


def _finish_prediction(
    batch: AstrometryBatch,
    epoch_count: int,
    states: list[PhysicalState],
    assets: DynamicsAssets,
    observed: tuple[np.ndarray, ...],
    propagation,
    raw_residual: np.ndarray,
    raw_jacobian: np.ndarray,
    successful: np.ndarray,
    light_iterations: int,
    parameter_count: int,
) -> tuple[np.ndarray, np.ndarray, int, int, int, np.ndarray, tuple[int, ...], dict[int, str]]:
    """Whitening, scalar-oracle fallback and the return tuple (shared by both paths)."""
    chol = observed[3]
    fallback = propagation.fallback_indices
    # The batch covariance is shared by cells; solve all right-hand sides in
    # one triangular solve while retaining the full cross-exposure terms.
    whitened = np.full_like(raw_residual, np.nan)
    whitened_jacobian = np.full_like(raw_jacobian, np.nan)
    if len(successful):
        whitened[successful] = np.linalg.solve(chol, raw_residual[successful].T).T
        if parameter_count:
            right = raw_jacobian[successful].transpose(1, 0, 2).reshape(2 * epoch_count, -1)
            solved = np.linalg.solve(chol, right)
            whitened_jacobian[successful] = solved.reshape(
                2 * epoch_count, len(successful), parameter_count
            ).transpose(1, 0, 2)

    # Any trajectory that exhausted the fixed-step schedule uses the corrected
    # scalar DOP853 oracle. Its values replace that row in the joint batch.
    scalar_rhs_calls = 0
    scalar_integrations = 0
    scalar_light_iterations = 0
    fallback_failures: dict[int, str] = {}
    fallback_cpu: dict[int, float] = {}
    for index in fallback:
        fallback_started = time.process_time()
        try:
            if not bool(getattr(batch, "_phase06_is_stage1", False)):
                parameters = _initial_parameters_for_state(states[index], batch, assets)
                # The caller supplies the exact parameter vector below via a private
                # temporary attribute on the batch evaluator's closure.
                parameters = getattr(batch, "_phase06_fallback_parameters", {}).get(
                    index, parameters
                )
                scalar_observed = (observed[4], observed[0], observed[1], observed[2], observed[3])
                scalar = _evaluate_initial_parameters(
                    batch,
                    batch._phase06_attributable,
                    parameters,
                    float(batch._phase06_ranges[index]),
                    float(batch._phase06_rates[index]),
                    assets,
                    scalar_observed,
                    state_only=parameter_count == 0,
                )
            else:
                parameters = getattr(batch, "_phase06_fallback_parameters", {})[index]
                scalar_observed = (observed[4], observed[0], observed[1], observed[2], observed[3])
                scalar = _evaluate_stage1_parameters(
                    batch,
                    batch._phase06_attributable,
                    parameters,
                    assets,
                    scalar_observed,
                    state_only=parameter_count == 0,
                )
        except (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
            fallback_failures[index] = f"initial_evaluation:{type(error).__name__}:{error}"
            fallback_cpu[index] = time.process_time() - fallback_started
            continue
        fallback_cpu[index] = time.process_time() - fallback_started
        scalar_rhs_calls += int(scalar[4])
        scalar_integrations += int(scalar[5])
        scalar_light_iterations += int(scalar[6])
        whitened[index] = scalar[0]
        if parameter_count:
            whitened_jacobian[index] = (
                scalar[1] * np.asarray(batch._phase06_parameter_scale)[None, :]
            )
        raw_residual[index] = scalar[3]
    try:
        # Direct per-trajectory scalar-fallback CPU, read by the caller (None attribute on
        # frozen batch objects simply means no direct charge is available).
        batch._phase06_fallback_cpu = fallback_cpu
    except AttributeError:
        pass
    return (
        whitened,
        whitened_jacobian,
        propagation.rhs_calls + scalar_rhs_calls,
        sum(propagation.refinement_counts.values()) + scalar_integrations,
        light_iterations + scalar_light_iterations,
        propagation.selected_factors,
        fallback,
        fallback_failures,
    )


def _initial_parameters_for_state(
    state: PhysicalState, batch: AstrometryBatch, assets: DynamicsAssets
) -> np.ndarray:
    # Only used if a caller omitted the exact fallback vector; normal fit
    # evaluations attach it before entering _predict_batch.
    return np.zeros(4, dtype=np.float64)


def _normalize_sensitivity(jacobian: np.ndarray, scale: np.ndarray) -> np.ndarray:
    physical_scale = np.asarray([1.0 / AU_KM] * 3 + [1.0 / 30.0] * 3)
    return physical_scale[None, :, None] * jacobian * scale[None, None, :]


def _fit_batched(
    batch: AstrometryBatch,
    attributable: Attributable,
    assets: DynamicsAssets,
    ranges: np.ndarray,
    rates: np.ndarray,
    *,
    relative_rank_cutoff: float,
    stage1: bool,
    seed_states: tuple[PhysicalState, ...] | None = None,
    base_step_seconds: float = 21600.0,
    numerical_floor_delta_r: float | None = None,
    numerical_floor_objective_margin: float = 0.0,
    numerical_floor_deltaJ_j_absolute_l2: np.ndarray | None = None,
    max_steps: int = 25,
) -> BatchedFitWork:
    """Shared bounded LM implementation; inputs stay in original row order."""
    fit_cpu_start = time.process_time()
    n = len(ranges)
    if n == 0 or rates.shape != (n,) or ranges.shape != (n,):
        raise SchemaError("batched_fit_cell_shape_invalid")
    ra, dec, covariance, order = _validate_batch(batch)
    sorted_ids = np.asarray(batch.exposure_ids, dtype=object)[order]
    original_mask = np.isin(sorted_ids, np.asarray(batch.original_exposure_ids, dtype=object))
    original_positions = np.flatnonzero(original_mask)
    stage1_positions = np.flatnonzero(~original_mask)
    directions, east, north, chol, epochs = _whitened_measurements(
        batch, ra, dec, covariance, order
    )
    observed = (directions, east, north, chol, epochs)
    if stage1:
        if len(batch.original_exposure_ids) != 4 or seed_states is None or len(seed_states) != n:
            raise SchemaError("stage1_original_exposure_identity_required")
        parameters0 = np.asarray(
            [_chart_seed_parameters(seed, attributable, assets) for seed in seed_states],
            dtype=np.float64,
        )
        parameter_scale = np.asarray(
            [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0]
        )
    else:
        parameters0 = np.broadcast_to(attributable.chart_parameters, (n, 4)).copy()
        parameter_scale = np.asarray(
            [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0]
        )

    p = len(parameter_scale)
    if numerical_floor_deltaJ_j_absolute_l2 is not None:
        numerical_floor_deltaJ_j_absolute_l2 = np.asarray(
            numerical_floor_deltaJ_j_absolute_l2, dtype=np.float64
        )
        if (
            numerical_floor_deltaJ_j_absolute_l2.shape != (p,)
            or not np.isfinite(numerical_floor_deltaJ_j_absolute_l2).all()
            or np.any(numerical_floor_deltaJ_j_absolute_l2 < 0.0)
        ):
            raise SchemaError("stage1_numerical_jacobian_error_bounds_invalid")
    q_lower = np.full((n, p), -np.inf, dtype=np.float64)
    q_upper = np.full((n, p), np.inf, dtype=np.float64)
    if stage1:
        for index in range(n):
            q_lower[index], q_upper[index] = _stage1_scaled_bounds(
                parameters0[index], parameter_scale
            )

    def project_q(index: int, value: np.ndarray) -> np.ndarray:
        projected = np.array(value, dtype=np.float64, copy=True)
        if stage1:
            projected = _project_stage1_scaled(projected, q_lower[index], q_upper[index])
        return projected

    def projected_gradient_row(
        index: int, value: np.ndarray, gradient_value: np.ndarray
    ) -> np.ndarray:
        if stage1:
            return _projected_stage1_gradient(
                value, gradient_value, parameters0[index], parameter_scale
            )
        return np.array(gradient_value, dtype=np.float64, copy=True)

    # Python dataclasses are frozen; a local dict carries immutable fit inputs
    # to the rare scalar fallback without changing the public observation API.
    class _FitBatch:
        pass

    fit_batch = _FitBatch()
    fit_batch.__dict__.update(batch.__dict__)
    fit_batch._phase06_attributable = attributable
    fit_batch._phase06_ranges = ranges
    fit_batch._phase06_rates = rates
    fit_batch._phase06_parameter_scale = parameter_scale
    fit_batch._phase06_is_stage1 = stage1

    counters = np.zeros((n, 4), dtype=np.float64)  # CPU, RHS, integrations, light time
    shared_operations: list[dict[str, float | int | str]] = []
    fallback_cells: set[int] = set()
    fallback_cpu_by_cell: dict[int, float] = {}
    fallback_calls_by_cell: dict[int, int] = {}
    fallback_failure_types: dict[int, list[str]] = {}
    initial_evaluation_failures: dict[int, str] = {}
    trial_evaluation_failures: dict[int, str] = {}
    first_evaluation = True
    cell_factors = np.ones(n, dtype=np.int64)

    def evaluate_impl(
        indices: np.ndarray,
        q_values: np.ndarray,
        *,
        with_jacobian: bool,
        minimum_factors: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[PhysicalState], np.ndarray, dict[int, str]]:
        nonlocal first_evaluation
        states: list[PhysicalState] = []
        jacobians: list[np.ndarray] = []
        actual_parameters: list[np.ndarray] = []
        for local, index in enumerate(indices):
            parameters = (
                _stage1_physical_from_scaled(q_values[local], parameters0[index], parameter_scale)
                if stage1
                else parameters0[index] + q_values[local] * parameter_scale
            )
            actual_parameters.append(parameters)
            if stage1:
                state, jacobian, epoch_derivative = _state_from_stage1_parameters(
                    attributable, parameters, assets
                )
                jacobian -= np.outer(_batched_physical_derivative(state, assets), epoch_derivative)
            else:
                state, jacobian = chart_state_and_jacobian(
                    attributable, parameters, float(ranges[index]), float(rates[index]), assets
                )
            states.append(state)
            jacobians.append(jacobian)
        sens = (
            _normalize_sensitivity(np.asarray(jacobians), parameter_scale)
            if with_jacobian
            else None
        )
        fit_batch._phase06_fallback_parameters = {
            local: actual_parameters[local] for local in range(len(indices))
        }
        fit_batch._phase06_ranges = ranges[indices]
        fit_batch._phase06_rates = rates[indices]
        fit_batch._phase06_fallback_cpu = {}
        start = time.process_time()
        (
            residual,
            jacobian,
            rhs_calls,
            integrations,
            light,
            selected_factors,
            fallback,
            fallback_failures,
        ) = _predict_batch(
            fit_batch,
            epochs,
            states,
            sens,
            assets,
            observed,
            base_step_seconds,
            minimum_factors,
        )
        if first_evaluation:
            first_evaluation = False
        cpu = time.process_time() - start
        fallback_cells.update(int(indices[index]) for index in fallback)
        direct_fallback = {
            int(local): float(seconds)
            for local, seconds in getattr(fit_batch, "_phase06_fallback_cpu", {}).items()
            if int(local) in {int(item) for item in fallback}
        }
        direct_total = min(sum(direct_fallback.values()), cpu)
        for local, seconds in direct_fallback.items():
            cell = int(indices[local])
            fallback_cpu_by_cell[cell] = fallback_cpu_by_cell.get(cell, 0.0) + seconds
            fallback_calls_by_cell[cell] = fallback_calls_by_cell.get(cell, 0) + 1
            reason = fallback_failures.get(local)
            if reason is not None:
                fallback_failure_types.setdefault(cell, []).append(reason)
        shared_operations.append(
            {
                "operation": (
                    "batched_stage1_augmented_evaluation"
                    if stage1 and with_jacobian
                    else "batched_initial_augmented_evaluation"
                    if with_jacobian
                    else "batched_stage1_state_only_trial"
                    if stage1
                    else "batched_initial_state_only_trial"
                ),
                "active_cell_indices": ",".join(str(int(index)) for index in indices),
                "cpu_seconds": cpu,
                "fallback_cpu_seconds": direct_total,
                "fallback_cell_indices": ",".join(
                    str(int(indices[local])) for local in sorted(direct_fallback)
                ),
                "rhs_calls": rhs_calls,
                "integration_attempts": integrations,
                "light_time_iterations": light,
            }
        )
        if len(indices):
            # Shared batched CPU is split over the participating active cells; scalar-fallback
            # CPU is charged directly to the triggering cell.
            counters[indices, 0] += (cpu - direct_total) / len(indices)
            measured = sum(direct_fallback.values())
            for local, seconds in direct_fallback.items():
                # direct_total is clamped to cpu, so attribution always reconciles to cpu.
                counters[int(indices[local]), 0] += seconds * (direct_total / measured)
            counters[indices, 1] += rhs_calls / len(indices)
            counters[indices, 2] += integrations / len(indices)
            counters[indices, 3] += light / len(indices)
        failures = {int(indices[local]): reason for local, reason in fallback_failures.items()}
        return residual, jacobian, states, selected_factors, failures

    def evaluate(
        indices: np.ndarray,
        q_values: np.ndarray,
        *,
        with_jacobian: bool,
        minimum_factors: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[PhysicalState | None], np.ndarray, dict[int, str]]:
        """Evaluate a batch, isolating a bad trajectory by retrying singletons."""
        requested = (
            cell_factors[indices].copy()
            if minimum_factors is None
            else np.asarray(minimum_factors, dtype=np.int64)
        )
        batch_start_cpu = time.process_time()
        try:
            residual, jacobian, states, factors, failures = evaluate_impl(
                indices, q_values, with_jacobian=with_jacobian, minimum_factors=requested
            )
            return residual, jacobian, states, factors, failures
        except (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError) as batch_error:
            failed_batch_cpu = time.process_time() - batch_start_cpu
            if len(indices):
                counters[indices, 0] += failed_batch_cpu / len(indices)
                shared_operations.append(
                    {
                        "operation": "batch_exception_isolation_probe",
                        "active_cell_indices": ",".join(str(int(index)) for index in indices),
                        "cpu_seconds": failed_batch_cpu,
                        "rhs_calls": 0,
                        "integration_attempts": 0,
                        "light_time_iterations": 0,
                    }
                )
            if len(indices) == 1:
                stage = "initial_evaluation" if first_evaluation else "evaluation"
                reason = f"{stage}:{type(batch_error).__name__}:{batch_error}"
                return (
                    np.full((1, 2 * len(epochs)), np.nan),
                    np.full((1, 2 * len(epochs), p), np.nan),
                    [None],
                    requested.copy(),
                    {int(indices[0]): reason},
                )
            residual = np.full((len(indices), 2 * len(epochs)), np.nan)
            jacobian = np.full((len(indices), 2 * len(epochs), p), np.nan)
            states: list[PhysicalState | None] = [None] * len(indices)
            factors = requested.copy()
            failures: dict[int, str] = {}
            for local, index in enumerate(indices):
                try:
                    one_r, one_j, one_s, one_f, one_failures = evaluate_impl(
                        np.asarray([index], dtype=int),
                        q_values[local : local + 1],
                        with_jacobian=with_jacobian,
                        minimum_factors=requested[local : local + 1],
                    )
                    residual[local], jacobian[local], states[local], factors[local] = (
                        one_r[0],
                        one_j[0],
                        one_s[0],
                        one_f[0],
                    )
                    failures.update(one_failures)
                except (
                    SchemaError,
                    FloatingPointError,
                    ValueError,
                    np.linalg.LinAlgError,
                ) as error:
                    failures[int(index)] = f"{type(error).__name__}:{error}"
            return residual, jacobian, states, factors, failures

    q = np.zeros((n, p), dtype=np.float64)
    attempted = np.zeros(n, dtype=np.int64)
    accepted = np.zeros(n, dtype=np.int64)
    damping = np.full(n, 1e-3, dtype=np.float64)
    failed = np.zeros(n, dtype=bool)
    converged = np.zeros(n, dtype=bool)
    convergence = np.full(n, "ordinary", dtype=object)
    current_r, current_j, current_states, current_factors, initial_failures = evaluate(
        np.arange(n, dtype=int), q, with_jacobian=True
    )
    cell_factors[:] = current_factors
    initial_evaluation_failures.update(initial_failures)
    initial_valid = np.isfinite(current_r).all(axis=1) & np.isfinite(current_j).all(axis=(1, 2))
    failed = ~initial_valid
    for index in np.flatnonzero(failed):
        initial_evaluation_failures.setdefault(
            int(index), "initial_evaluation:nonfinite_or_unprojectable_batch_result"
        )
    objective = np.full(n, math.inf, dtype=np.float64)
    objective[initial_valid] = np.einsum(
        "ni,ni->n", current_r[initial_valid], current_r[initial_valid]
    )
    gradient = np.zeros((n, p), dtype=np.float64)
    gradient[initial_valid] = np.einsum(
        "nip,ni->np", current_j[initial_valid], current_r[initial_valid]
    )
    projected_gradient = np.zeros_like(gradient)
    for index in np.flatnonzero(initial_valid):
        projected_gradient[index] = projected_gradient_row(index, q[index], gradient[index])
    converged = initial_valid & (np.linalg.norm(projected_gradient, ord=np.inf, axis=1) <= 1e-6)

    while np.any(~(converged | failed) & (attempted < max_steps)):
        active = np.flatnonzero(~(converged | failed) & (attempted < max_steps))
        trial_q = np.empty((len(active), p), dtype=np.float64)
        step_norms = np.empty(len(active), dtype=np.float64)
        for local, index in enumerate(active):
            jac = current_j[index]
            scale = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
            augmented = np.vstack((jac, math.sqrt(damping[index]) * np.diag(scale)))
            target = np.concatenate((-current_r[index], np.zeros(p)))
            step, *_ = np.linalg.lstsq(augmented, target, rcond=None)
            trial_q[local] = project_q(index, q[index] + step)
            step_norms[local] = np.linalg.norm(trial_q[local] - q[index])
            attempted[index] += 1
        try:
            trial_r, _unused_trial_j, trial_states, trial_factors, trial_failures = evaluate(
                active,
                trial_q,
                with_jacobian=False,
                minimum_factors=cell_factors[active],
            )
            trial_evaluation_failures.update(trial_failures)
            trial_objective = np.einsum("ni,ni->n", trial_r, trial_r)
        except (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError):
            trial_r = np.full((len(active), current_r.shape[1]), np.nan)
            trial_objective = np.full(len(active), math.inf)
            trial_states = []
        candidate_trials: list[tuple[int, int]] = []
        for local, index in enumerate(active):
            if (
                math.isfinite(float(trial_objective[local]))
                and trial_objective[local] < objective[index]
            ):
                candidate_trials.append((local, int(index)))
            else:
                floor_candidate = False
                if (
                    numerical_floor_delta_r is not None
                    and math.isfinite(numerical_floor_delta_r)
                    and numerical_floor_delta_r >= 0.0
                    and math.isfinite(numerical_floor_objective_margin)
                    and numerical_floor_objective_margin >= 0.0
                    and math.isfinite(float(trial_objective[local]))
                    and trial_states
                ):
                    delta = float(numerical_floor_delta_r)
                    ambiguity = 2.0 * np.linalg.norm(current_r[index]) * delta + delta * delta
                    increase = float(trial_objective[local] - objective[index])
                    stage1_floor_ready = (
                        stage1
                        and numerical_floor_deltaJ_j_absolute_l2 is not None
                        and trial_states[local] is not None
                    )
                    if 0.0 <= increase <= ambiguity + numerical_floor_objective_margin and (
                        not stage1 or stage1_floor_ready
                    ):
                        candidate_trials.append((local, int(index)))
                        floor_candidate = True
                if not floor_candidate:
                    damping[index] = min(damping[index] * 10.0, 1e12)

        if candidate_trials:
            candidate_active = np.asarray([index for _, index in candidate_trials], dtype=int)
            candidate_q = np.asarray([trial_q[local] for local, _ in candidate_trials])
            candidate_minimum_factors = np.asarray(
                [
                    max(int(cell_factors[index]), int(trial_factors[local]))
                    for local, index in candidate_trials
                ],
                dtype=np.int64,
            )
            try:
                (
                    candidate_r,
                    candidate_j,
                    candidate_states,
                    candidate_factors,
                    candidate_failures,
                ) = evaluate(
                    candidate_active,
                    candidate_q,
                    with_jacobian=True,
                    minimum_factors=candidate_minimum_factors,
                )
                trial_evaluation_failures.update(candidate_failures)
            except (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError):
                candidate_r = np.full((len(candidate_active), current_r.shape[1]), np.nan)
                candidate_j = np.full((len(candidate_active), current_j.shape[1], p), np.nan)
                candidate_states = [None] * len(candidate_active)
                candidate_factors = cell_factors[candidate_active].copy()
            for candidate, (local, index) in enumerate(candidate_trials):
                if (
                    not np.isfinite(candidate_r[candidate]).all()
                    or not np.isfinite(candidate_j[candidate]).all()
                ):
                    damping[index] = min(damping[index] * 10.0, 1e12)
                    continue
                common_factor = max(
                    int(cell_factors[index]),
                    int(trial_factors[local]),
                    int(candidate_factors[candidate]),
                )
                if common_factor > cell_factors[index]:
                    stable = False
                    for _schedule_attempt in range(6):
                        one_index = np.asarray([index], dtype=int)
                        cur_r, cur_j, cur_states, cur_factors, cur_failures = evaluate(
                            one_index,
                            q[index : index + 1],
                            with_jacobian=True,
                            minimum_factors=np.asarray([common_factor]),
                        )
                        cand_r, cand_j, cand_states, cand_factors, cand_failures = evaluate(
                            one_index,
                            trial_q[local : local + 1],
                            with_jacobian=True,
                            minimum_factors=np.asarray([common_factor]),
                        )
                        trial_evaluation_failures.update(cur_failures)
                        trial_evaluation_failures.update(cand_failures)
                        if (
                            not np.isfinite(cur_r[0]).all()
                            or not np.isfinite(cur_j[0]).all()
                            or not np.isfinite(cand_r[0]).all()
                            or not np.isfinite(cand_j[0]).all()
                        ):
                            break
                        next_factor = max(common_factor, int(cur_factors[0]), int(cand_factors[0]))
                        if next_factor == common_factor:
                            current_r[index] = cur_r[0]
                            current_j[index] = cur_j[0]
                            current_states[index] = cur_states[0]
                            objective[index] = float(cur_r[0] @ cur_r[0])
                            cell_factors[index] = common_factor
                            candidate_r[candidate] = cand_r[0]
                            candidate_j[candidate] = cand_j[0]
                            candidate_states[candidate] = cand_states[0]
                            candidate_factors[candidate] = common_factor
                            stable = True
                            break
                        common_factor = next_factor
                    if not stable:
                        damping[index] = min(damping[index] * 10.0, 1e12)
                        continue
                actual_objective = float(candidate_r[candidate] @ candidate_r[candidate])
                improvement = (objective[index] - actual_objective) / max(objective[index], 1.0)
                state = candidate_states[candidate]
                floor_enabled = (
                    numerical_floor_delta_r is not None
                    and math.isfinite(numerical_floor_delta_r)
                    and numerical_floor_delta_r >= 0.0
                    and math.isfinite(numerical_floor_objective_margin)
                    and numerical_floor_objective_margin >= 0.0
                    and (not stage1 or numerical_floor_deltaJ_j_absolute_l2 is not None)
                    and isinstance(state, PhysicalState)
                    # Stage I tests either sign; the initial family only nondecreasing trials.
                    and (stage1 or actual_objective >= objective[index])
                )
                if floor_enabled and _numerical_floor_converged(
                    (current_r[index],),
                    (candidate_r[candidate], candidate_j[candidate], state),
                    trial_q[local],
                    float(objective[index]),
                    actual_objective,
                    p,
                    float(numerical_floor_delta_r),
                    numerical_floor_objective_margin,
                    numerical_floor_deltaJ_j_absolute_l2,
                    stage1,
                    relative_rank_cutoff,
                    lambda value, grad, _index=index: projected_gradient_row(_index, value, grad),
                ):
                    q[index] = trial_q[local]
                    current_r[index] = candidate_r[candidate]
                    current_j[index] = candidate_j[candidate]
                    current_states[index] = state
                    objective[index] = actual_objective
                    cell_factors[index] = max(cell_factors[index], candidate_factors[candidate])
                    accepted[index] += 1
                    converged[index] = True
                    convergence[index] = "converged_numerical_floor"
                elif actual_objective < objective[index]:
                    q[index] = trial_q[local]
                    current_r[index] = candidate_r[candidate]
                    current_j[index] = candidate_j[candidate]
                    current_states[index] = state
                    objective[index] = actual_objective
                    cell_factors[index] = max(cell_factors[index], candidate_factors[candidate])
                    accepted[index] += 1
                    damping[index] = max(damping[index] / 3.0, 1e-12)
                    grad = current_j[index].T @ current_r[index]
                    grad_projected = projected_gradient_row(index, q[index], grad)
                    if np.linalg.norm(grad_projected, ord=np.inf) <= 1e-6 or (
                        improvement <= 1e-9 and step_norms[local] <= 1e-6
                    ):
                        converged[index] = True
                else:
                    damping[index] = min(damping[index] * 10.0, 1e12)
    failed |= ~converged
    # Final independent residual/Jacobian evaluation for every converged cell.
    final_indices = np.flatnonzero(converged)
    final_r = current_r.copy()
    final_j = current_j.copy()
    if len(final_indices):
        fr, fj, states, _final_factors, final_failures = evaluate(
            final_indices, q[final_indices], with_jacobian=True
        )
        trial_evaluation_failures.update(final_failures)
        final_r[final_indices], final_j[final_indices] = fr, fj
        for local, index in enumerate(final_indices):
            current_states[index] = states[local]

    records: list[FitRecord] = []
    for index in range(n):
        if failed[index]:
            initial_failure = initial_evaluation_failures.get(index)
            if initial_failure is not None:
                records.append(
                    FitRecord(
                        "rejected",
                        None,
                        q[index],
                        np.empty(0),
                        None,
                        None,
                        0,
                        np.empty(0),
                        0,
                        0,
                        round(counters[index, 1]),
                        round(counters[index, 2]),
                        round(counters[index, 3]),
                        initial_failure,
                        convergence[index],
                    )
                )
                continue
            # The terminal disposition is the solver's, exactly as in the scalar path; a
            # transient trial exception that was rejected and damped stays diagnostic.
            failure_name = "iteration_limit" if accepted[index] else "no_accepted_step"
            records.append(
                FitRecord(
                    "rejected",
                    None,
                    q[index],
                    # A terminally failed optimizer has no completed fitted solution; the
                    # last iterate is not authoritative output (scalar-path contract).
                    np.empty(0),
                    None,
                    None,
                    0,
                    np.empty(0),
                    int(attempted[index]),
                    int(accepted[index]),
                    round(counters[index, 1]),
                    round(counters[index, 2]),
                    round(counters[index, 3]),
                    failure_name,
                    convergence[index],
                    None,
                    trial_evaluation_failures.get(index),
                )
            )
            continue
        state = current_states[index]
        residual = final_r[index]
        jacobian = final_j[index]
        covariance_mode, rank, singular = _mode_covariance(
            jacobian, parameter_scale, relative_rank_cutoff=relative_rank_cutoff
        )
        rho_geo, hill, energy = earth_hill_and_energy(state, state.epoch_tdb, assets)
        raw = chol @ residual
        gate_ambiguities = (
            _stage1_residual_gate_ambiguities(
                residual,
                chol,
                original_positions,
                stage1_positions,
                numerical_floor_delta_r if stage1 else None,
                numerical_floor_objective_margin,
            )
            if stage1
            else []
        )
        if rank != p:
            status, reason = (
                "insufficient",
                "unconstrained_stage1_direction" if stage1 else "unconstrained_angular_direction",
            )
        elif stage1 and not (
            0.01 <= _state_range_and_rate(state, attributable.t0_tai, assets)[0] <= 50.0
            and -80.0 <= _state_range_and_rate(state, attributable.t0_tai, assets)[1] <= 80.0
        ):
            status, reason = "excluded", "closed_range_rate_bounds"
        elif rho_geo <= hill:
            status, reason = "excluded", "inside_earth_hill_radius_at_e0"
        elif energy >= 0:
            status, reason = "excluded", "unbound_heliocentric_energy_at_e0"
        elif gate_ambiguities:
            status, reason = "insufficient", "numerically_ambiguous_scientific_threshold"
        elif (
            stage1
            and _original_joint_chi2(
                raw[
                    np.ravel(np.column_stack((2 * original_positions, 2 * original_positions + 1)))
                ],
                covariance[
                    np.ix_(
                        np.ravel(
                            np.column_stack((2 * original_positions, 2 * original_positions + 1))
                        ),
                        np.ravel(
                            np.column_stack((2 * original_positions, 2 * original_positions + 1))
                        ),
                    )
                ],
                4,
            )
            > 18.47
        ):
            status, reason = "rejected", "stage1_original_joint_chi2_gate"
        elif not stage1 and float(residual @ residual) > 18.47:
            status, reason = "rejected", "original_joint_chi2_gate"
        elif np.any(
            _marginal_epoch_chi2(
                (
                    raw[
                        np.ravel(
                            np.column_stack((2 * original_positions, 2 * original_positions + 1))
                        )
                    ]
                    if stage1
                    else raw
                ),
                (
                    covariance[
                        np.ix_(
                            np.ravel(
                                np.column_stack(
                                    (2 * original_positions, 2 * original_positions + 1)
                                )
                            ),
                            np.ravel(
                                np.column_stack(
                                    (2 * original_positions, 2 * original_positions + 1)
                                )
                            ),
                        )
                    ]
                    if stage1
                    else covariance
                ),
            )
            > 9.0
        ):
            status, reason = "rejected", "original_member_standardized_radial_gate"
        elif stage1 and np.any(
            np.asarray(
                [
                    float(
                        raw[2 * exposure_index : 2 * exposure_index + 2]
                        @ np.linalg.solve(
                            covariance[
                                2 * exposure_index : 2 * exposure_index + 2,
                                2 * exposure_index : 2 * exposure_index + 2,
                            ],
                            raw[2 * exposure_index : 2 * exposure_index + 2],
                        )
                    )
                    for exposure_index in stage1_positions
                ]
            )
            > 9.21034
        ):
            status, reason = "rejected", "stage1_per_exposure_compatibility_gate"
        else:
            status, reason = "supported", None
        records.append(
            FitRecord(
                status,
                state,
                q[index],
                residual,
                float(residual @ residual),
                covariance_mode,
                rank,
                singular,
                int(attempted[index]),
                int(accepted[index]),
                round(counters[index, 1]),
                round(counters[index, 2]),
                round(counters[index, 3]),
                reason,
                convergence[index],
                jacobian.copy(),
            )
        )
    composition = "\n".join(
        f"{operation['operation']}|{operation['active_cell_indices']}"
        for operation in shared_operations
    )
    return BatchedFitWork(
        tuple(records),
        tuple(range(n)),
        tuple(shared_operations),
        time.process_time() - fit_cpu_start,
        tuple(sorted(fallback_cells)),
        dict(fallback_cpu_by_cell),
        dict(fallback_calls_by_cell),
        {cell: tuple(reasons) for cell, reasons in fallback_failure_types.items()},
        hashlib.sha256(composition.encode()).hexdigest(),
        max(
            (
                len(str(op["active_cell_indices"]).split(","))
                for op in shared_operations
                if op["active_cell_indices"]
            ),
            default=0,
        ),
        BATCH_FORMATION_POLICY,
    )


def fit_initial_range_row(
    batch: AstrometryBatch,
    attributable: Attributable,
    range_au: float,
    range_rates_km_s: np.ndarray,
    assets: DynamicsAssets,
    *,
    relative_rank_cutoff: float,
    base_step_seconds: float = 21600.0,
    numerical_floor_delta_r: float | None = None,
    numerical_floor_objective_margin: float = 0.0,
) -> BatchedFitWork:
    rates = np.asarray(range_rates_km_s, dtype=np.float64)
    ranges = np.full(len(rates), float(range_au), dtype=np.float64)
    return _fit_batched(
        batch,
        attributable,
        assets,
        ranges,
        rates,
        relative_rank_cutoff=relative_rank_cutoff,
        stage1=False,
        base_step_seconds=base_step_seconds,
        numerical_floor_delta_r=numerical_floor_delta_r,
        numerical_floor_objective_margin=numerical_floor_objective_margin,
    )


def fit_stage1_batch(
    batch: AstrometryBatch,
    attributable: Attributable,
    seed_states: tuple[PhysicalState, ...],
    assets: DynamicsAssets,
    *,
    relative_rank_cutoff: float,
    max_steps: int = 25,
    numerical_floor_delta_r_stage1: float | None = None,
    numerical_floor_objective_margin_stage1: float = 0.0,
    numerical_floor_deltaJ_j_absolute_l2: np.ndarray | None = None,
) -> BatchedFitWork:
    """Refit each supplied Stage-I seed at its own range-informed epoch."""
    ranges = np.empty(len(seed_states), dtype=np.float64)
    rates = np.empty(len(seed_states), dtype=np.float64)
    observer_pos, observer_vel, _ = assets.observer_state(attributable.t0_tai)
    for index, state in enumerate(seed_states):
        delta = state.position_barycentric_km - observer_pos
        distance = float(np.linalg.norm(delta))
        direction = delta / distance
        radial = float((state.velocity_barycentric_km_s - observer_vel) @ direction)
        ranges[index] = distance / AU_KM
        rates[index] = radial / (1.0 + float(observer_vel @ direction) / C_KM_S + radial / C_KM_S)
    return _fit_batched(
        batch,
        attributable,
        assets,
        ranges,
        rates,
        relative_rank_cutoff=relative_rank_cutoff,
        stage1=True,
        seed_states=seed_states,
        max_steps=max_steps,
        numerical_floor_delta_r=numerical_floor_delta_r_stage1,
        numerical_floor_objective_margin=numerical_floor_objective_margin_stage1,
        numerical_floor_deltaJ_j_absolute_l2=numerical_floor_deltaJ_j_absolute_l2,
    )
