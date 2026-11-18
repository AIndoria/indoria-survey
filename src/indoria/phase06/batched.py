"""Deterministic NumPy DOP853 propagation for ordered Phase 06 batches.

The coefficient arrays are taken from the pinned SciPy DOP853 implementation.
Every trajectory is checked independently for state and sensitivity accuracy;
trajectories that fail a bucket are replayed from their original state at the
next frozen refinement factor.  Scalar-oracle fallback remains the caller's
responsibility and is exposed as an explicit failure list.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate._ivp import dop853_coefficients as _dop

from indoria.phase06 import compiled as _compiled
from indoria.phase06.contracts import SchemaError
from indoria.phase06.ephemeris import AU_KM, SECONDS_PER_DAY, DynamicsAssets

BODY_FORCE_ORDER = (10, 1, 2, 399, 301, 4, 5, 6, 7, 8)
_STATE_ATOL = np.asarray([1e-3 / AU_KM] * 3 + [1e-8 / 30.0] * 3, dtype=np.float64)
_IDENTITY3 = np.eye(3, dtype=np.float64)


def coefficient_identity() -> dict[str, object]:
    """Return a replay identity for the exact DOP853 coefficient tables."""
    names = ("A", "B", "C", "D", "E3", "E5")
    payload = {
        name: {
            "dtype": np.asarray(getattr(_dop, name)).dtype.str,
            "shape": list(np.asarray(getattr(_dop, name)).shape),
            "values": np.asarray(getattr(_dop, name), dtype="<f8").tobytes().hex(),
        }
        for name in names
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {
        "source": "scipy.integrate._ivp.dop853_coefficients",
        "scipy_version": __import__("scipy").__version__,
        "arrays": names,
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _rhs_batch(
    seconds: float,
    values: np.ndarray,
    epoch_jd1: np.ndarray,
    epoch_jd2: np.ndarray,
    assets: DynamicsAssets,
    parameter_count: int,
) -> np.ndarray:
    count = len(values)
    position = values[:, :3] * AU_KM
    jd2 = epoch_jd2 + seconds / SECONDS_PER_DAY
    body_positions = assets.body_positions_packed(BODY_FORCE_ORDER, epoch_jd1, jd2)
    displacement = body_positions - position[:, None, :]
    distance2 = np.einsum("nbi,nbi->nb", displacement, displacement)
    if not np.isfinite(distance2).all() or np.any(distance2 < 1e-6):
        raise FloatingPointError("physical_singularity")
    inverse_r3 = distance2**-1.5
    gm = np.asarray([assets.gm_km3_s2[body] for body in BODY_FORCE_ORDER], dtype=np.float64)
    acceleration = np.einsum("b,nb,nbi->ni", gm, inverse_r3, displacement)
    derivative = np.empty_like(values)
    derivative[:, :3] = values[:, 3:6] * (30.0 / AU_KM)
    derivative[:, 3:6] = acceleration / 30.0
    if parameter_count:
        inverse_r5 = inverse_r3 / distance2
        outer = np.einsum("nbi,nbj->nbij", displacement, displacement)
        tidal_terms = (
            3.0 * outer * inverse_r5[:, :, None, None]
            - _IDENTITY3[None, None, :, :] * inverse_r3[:, :, None, None]
        )
        tidal = np.einsum("b,nbij->nij", gm, tidal_terms)
        system = np.zeros((count, 6, 6), dtype=np.float64)
        system[:, :3, 3:] = _IDENTITY3[None, :, :] * (30.0 / AU_KM)
        system[:, 3:, :3] = tidal * (AU_KM / 30.0)
        sensitivity = values[:, 6:].reshape(count, 6, parameter_count)
        derivative[:, 6:] = np.einsum("nij,njp->nip", system, sensitivity).reshape(
            count, 6 * parameter_count
        )
    return derivative


def _dopri_step(
    values: np.ndarray,
    t: float,
    h: float,
    jd1: np.ndarray,
    jd2: np.ndarray,
    assets: DynamicsAssets,
    parameter_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, width = values.shape
    stages = np.empty((13, n, width), dtype=np.float64)
    stages[0] = _rhs_batch(t, values, jd1, jd2, assets, parameter_count)
    for stage in range(1, 12):
        increment = np.einsum("j,jnd->nd", _dop.A[stage, :stage], stages[:stage])
        trial = values + h * increment
        stages[stage] = _rhs_batch(t + _dop.C[stage] * h, trial, jd1, jd2, assets, parameter_count)
    next_values = values + h * np.einsum("j,jnd->nd", _dop.B, stages[:12])
    stages[12] = _rhs_batch(t + h, next_values, jd1, jd2, assets, parameter_count)
    err5 = h * np.einsum("j,jnd->nd", _dop.E5, stages)
    err3 = h * np.einsum("j,jnd->nd", _dop.E3, stages)
    denominator = np.hypot(np.abs(err5), 0.1 * np.abs(err3))
    correction = np.divide(
        np.abs(err5), denominator, out=np.zeros_like(err5), where=denominator > 0
    )
    error = err5 * correction
    return next_values, stages, error


def _control_norm(
    error: np.ndarray, start: np.ndarray, end: np.ndarray, atol: np.ndarray
) -> np.ndarray:
    scale = atol[None, :] + 1e-11 * np.maximum(np.abs(start), np.abs(end))
    z = error / scale
    rms = np.sqrt(np.mean(z * z, axis=1))
    maximum = np.max(np.abs(z), axis=1) / 3.0
    return np.maximum(rms, maximum)


@dataclass(frozen=True)
class _DenseStep:
    t0: float
    h: float
    y0: np.ndarray
    polynomial: np.ndarray

    def sample(self, seconds: np.ndarray, rows: np.ndarray) -> np.ndarray:
        x = ((seconds - self.t0) / self.h)[:, None]
        y0 = self.y0[rows]
        value = np.zeros_like(y0)
        for index, coefficient in enumerate(self.polynomial[:, rows][::-1]):
            value += coefficient
            value *= x if index % 2 == 0 else 1.0 - x
        return y0 + value


@dataclass(frozen=True)
class _DenseBucket:
    indices: np.ndarray
    steps: tuple[_DenseStep, ...]
    coverage: np.ndarray
    factor: int
    dense_rows: np.ndarray
    # Compiled-path dense arrays (shared by all keep-subsets of the bucket); None for the
    # NumPy reference path.
    dense_y0: np.ndarray | None = None
    dense_polynomial: np.ndarray | None = None
    step_seconds: float = 0.0


@dataclass(frozen=True)
class BatchedBucketEvidence:
    direction: str
    factor: int
    cell_indices: tuple[int, ...]
    failed_indices: tuple[int, ...]
    maximum_state_error_by_cell: tuple[float, ...]
    maximum_sensitivity_error_by_cell: tuple[float, ...]


@dataclass(frozen=True)
class BatchedPropagation:
    """Dense solutions grouped by deterministic refinement bucket."""

    count: int
    parameter_count: int
    initial_values: np.ndarray
    forward: tuple[_DenseBucket, ...]
    backward: tuple[_DenseBucket, ...]
    rhs_calls: int
    refinement_counts: dict[int, int]
    fallback_indices: tuple[int, ...]
    selected_factors: np.ndarray
    base_step_seconds: float
    bucket_history: tuple[BatchedBucketEvidence, ...]

    def sample(
        self, seconds_by_trajectory: np.ndarray, *, allow_fallback: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        seconds = np.asarray(seconds_by_trajectory, dtype=np.float64)
        if seconds.shape != (self.count,) or not np.isfinite(seconds).all():
            raise SchemaError("batched_propagation_sample_shape_invalid")
        width = 6 + 6 * self.parameter_count
        values = np.full((self.count, width), np.nan, dtype=np.float64)
        used = np.zeros(self.count, dtype=bool)
        at_origin = seconds == 0.0
        values[at_origin] = self.initial_values[at_origin]
        used[at_origin] = True
        for buckets, direction in ((self.forward, 1), (self.backward, -1)):
            for bucket in buckets:
                local_times = seconds[bucket.indices]
                direction_mask = local_times > 0 if direction > 0 else local_times < 0
                if not np.any(direction_mask):
                    continue
                selected = np.flatnonzero(direction_mask)
                global_indices = bucket.indices[selected]
                targets = local_times[selected]
                if np.any(np.abs(targets) > bucket.coverage[selected] + 1e-9):
                    raise SchemaError("physical_propagation_extrapolation_forbidden")
                interval = np.floor(np.abs(targets) / abs(bucket.steps[0].h)).astype(int)
                interval = np.clip(interval, 0, len(bucket.steps) - 1)
                for step_index in np.unique(interval):
                    local = np.flatnonzero(interval == step_index)
                    step = bucket.steps[int(step_index)]
                    sampled = step.sample(targets[local], bucket.dense_rows[selected[local]])
                    values[global_indices[local]] = sampled
                used[global_indices] = True
        missing = ~used
        if allow_fallback and self.fallback_indices:
            missing[np.asarray(self.fallback_indices, dtype=np.int64)] = False
        if np.any(missing) or not np.isfinite(values[used]).all():
            raise SchemaError("physical_propagation_direction_not_available")
        return values[:, :6], values[:, 6:].reshape(self.count, 6, self.parameter_count)


def _integrate_bucket_numpy(
    y0: np.ndarray,
    indices: np.ndarray,
    jd1: np.ndarray,
    jd2: np.ndarray,
    spans: np.ndarray,
    assets: DynamicsAssets,
    parameter_count: int,
    factor: int,
    base_step_seconds: float,
) -> tuple[_DenseBucket, np.ndarray, int, np.ndarray, np.ndarray]:
    local_y = np.ascontiguousarray(y0[indices])
    local_jd1, local_jd2 = jd1[indices], jd2[indices]
    required = np.abs(spans[indices])
    duration = float(required.max(initial=0.0))
    if duration == 0.0:
        empty = _DenseBucket(indices, (), required, factor, np.arange(len(indices)))
        zeros = np.zeros(len(indices), dtype=np.float64)
        return empty, np.zeros(len(indices), dtype=bool), 0, zeros, zeros
    base_steps = max(1, math.ceil(duration / base_step_seconds))
    step_count = base_steps * factor
    h = math.copysign(duration / step_count, float(spans[indices][np.argmax(required)]))
    # A bucket contains only one integration direction.
    if np.any(spans[indices] * h < -1e-12):
        raise SchemaError("batched_direction_bucket_mixed_sign")
    steps: list[_DenseStep] = []
    failing = np.zeros(len(indices), dtype=bool)
    maximum_state_error = np.zeros(len(indices), dtype=np.float64)
    maximum_sensitivity_error = np.zeros(len(indices), dtype=np.float64)
    rhs_calls = 0
    current = local_y
    for step_index in range(step_count):
        t0 = step_index * h
        next_values, stages, error = _dopri_step(
            current, t0, h, local_jd1, local_jd2, assets, parameter_count
        )
        rhs_calls += 13 * len(indices)
        state_error = _control_norm(error[:, :6], current[:, :6], next_values[:, :6], _STATE_ATOL)
        maximum_state_error = np.maximum(maximum_state_error, state_error)
        accepted = state_error <= 1.0
        if parameter_count:
            sens_error = _control_norm(
                error[:, 6:],
                current[:, 6:],
                next_values[:, 6:],
                np.full(6 * parameter_count, 1e-12, dtype=np.float64),
            )
            maximum_sensitivity_error = np.maximum(maximum_sensitivity_error, sens_error)
            accepted &= sens_error <= 1.0
        failing |= ~accepted
        # Dense DOP853 extension uses the pinned 3 extra stages and polynomial.
        extended = np.empty((16, len(indices), current.shape[1]), dtype=np.float64)
        extended[:13] = stages
        for stage in range(13, 16):
            increment = np.einsum("j,jnd->nd", _dop.A[stage, :stage], extended[:stage])
            trial = current + h * increment
            extended[stage] = _rhs_batch(
                t0 + _dop.C[stage] * h, trial, local_jd1, local_jd2, assets, parameter_count
            )
        rhs_calls += 3 * len(indices)
        delta = next_values - current
        polynomial = np.empty((7, len(indices), current.shape[1]), dtype=np.float64)
        polynomial[0] = delta
        polynomial[1] = h * stages[0] - delta
        polynomial[2] = 2.0 * delta - h * (stages[12] + stages[0])
        polynomial[3:] = h * np.einsum("ij,jnd->ind", _dop.D, extended)
        steps.append(_DenseStep(t0, h, current.copy(), polynomial))
        current = next_values
    return (
        _DenseBucket(indices, tuple(steps), required, factor, np.arange(len(indices))),
        failing,
        rhs_calls,
        maximum_state_error,
        maximum_sensitivity_error,
    )


def _integrate_bucket(
    y0: np.ndarray,
    indices: np.ndarray,
    jd1: np.ndarray,
    jd2: np.ndarray,
    spans: np.ndarray,
    assets: DynamicsAssets,
    parameter_count: int,
    factor: int,
    base_step_seconds: float,
) -> tuple[_DenseBucket, np.ndarray, int, np.ndarray, np.ndarray]:
    """A1: compiled fixed-step bucket; identical orchestration and typed failures."""
    if _compiled.reference_mode():
        return _integrate_bucket_numpy(
            y0, indices, jd1, jd2, spans, assets, parameter_count, factor, base_step_seconds
        )
    local_y = np.ascontiguousarray(y0[indices])
    required = np.abs(spans[indices])
    duration = float(required.max(initial=0.0))
    if duration == 0.0:
        empty = _DenseBucket(indices, (), required, factor, np.arange(len(indices)))
        zeros = np.zeros(len(indices), dtype=np.float64)
        return empty, np.zeros(len(indices), dtype=bool), 0, zeros, zeros
    base_steps = max(1, math.ceil(duration / base_step_seconds))
    step_count = base_steps * factor
    h = math.copysign(duration / step_count, float(spans[indices][np.argmax(required)]))
    if np.any(spans[indices] * h < -1e-12):
        raise SchemaError("batched_direction_bucket_mixed_sign")
    coefs, meta, gm = _compiled.pack_assets(assets)
    dense_y0, polynomial, failing, max_state, max_sensitivity, status = _compiled.integrate_bucket(
        local_y,
        np.ascontiguousarray(jd1[indices]),
        np.ascontiguousarray(jd2[indices]),
        h,
        step_count,
        parameter_count,
        coefs,
        meta,
        gm,
        _compiled.BODY_SEGMENTS,
        _STATE_ATOL,
        _compiled.A,
        _compiled.B,
        _compiled.C,
        _compiled.D,
        _compiled.E3,
        _compiled.E5,
    )
    if np.any(status):
        # Reproduce the validated typed exception through the reference implementation.
        _integrate_bucket_numpy(
            y0, indices, jd1, jd2, spans, assets, parameter_count, factor, base_step_seconds
        )
        raise SchemaError(f"compiled_dynamics_failure_not_reproduced:{int(status.max())}")
    steps = tuple(
        _DenseStep(index * h, h, dense_y0[index], polynomial[index]) for index in range(step_count)
    )
    return (
        _DenseBucket(
            indices,
            steps,
            required,
            factor,
            np.arange(len(indices)),
            dense_y0,
            polynomial,
            float(h),
        ),
        failing,
        16 * step_count * len(indices),
        max_state,
        max_sensitivity,
    )


def integrate_batched(
    position_km: np.ndarray,
    velocity_km_s: np.ndarray,
    epoch_jd1: np.ndarray,
    epoch_jd2: np.ndarray,
    sensitivities_scaled: np.ndarray | None,
    minimum_seconds: np.ndarray,
    maximum_seconds: np.ndarray,
    assets: DynamicsAssets,
    *,
    base_step_seconds: float = 21600.0,
    minimum_factors: np.ndarray | None = None,
) -> BatchedPropagation:
    """Integrate ordered trajectories and their optional 6×P sensitivities.

    ``epoch_jd1/jd2`` are TDB origins and spans certify the requested dense
    output interval relative to each trajectory's own origin.  Refinement
    factors 1,2,4,8,16 and original index order are fixed by contract.
    Cells still failing factor 16 are returned in ``fallback_indices`` for the
    caller to send through corrected scalar DOP853.
    """
    position = np.asarray(position_km, dtype=np.float64)
    velocity = np.asarray(velocity_km_s, dtype=np.float64)
    jd1 = np.asarray(epoch_jd1, dtype=np.float64)
    jd2 = np.asarray(epoch_jd2, dtype=np.float64)
    low = np.asarray(minimum_seconds, dtype=np.float64)
    high = np.asarray(maximum_seconds, dtype=np.float64)
    count = len(position)
    if (
        position.shape != (count, 3)
        or velocity.shape != (count, 3)
        or jd1.shape != (count,)
        or jd2.shape != (count,)
        or low.shape != (count,)
        or high.shape != (count,)
        or count == 0
        or not math.isfinite(base_step_seconds)
        or base_step_seconds <= 0
        or base_step_seconds > 21600.0
        or not all(np.isfinite(x).all() for x in (position, velocity, jd1, jd2, low, high))
        or np.any(low > 0)
        or np.any(high < 0)
        or np.any(low > high)
    ):
        raise SchemaError("batched_propagation_inputs_invalid")
    parameter_count = (
        0 if sensitivities_scaled is None else int(np.asarray(sensitivities_scaled).shape[2])
    )
    if sensitivities_scaled is not None:
        sensitivities = np.asarray(sensitivities_scaled, dtype=np.float64)
        if (
            sensitivities.shape != (count, 6, parameter_count)
            or parameter_count not in (4, 6)
            or not np.isfinite(sensitivities).all()
        ):
            raise SchemaError("batched_sensitivity_shape_invalid")
    else:
        sensitivities = np.empty((count, 6, 0), dtype=np.float64)
    required_factors = (
        np.ones(count, dtype=np.int64)
        if minimum_factors is None
        else np.asarray(minimum_factors, dtype=np.int64)
    )
    if required_factors.shape != (count,) or np.any(
        ~np.isin(required_factors, np.asarray([1, 2, 4, 8, 16]))
    ):
        raise SchemaError("batched_minimum_refinement_factors_invalid")
    y0 = np.concatenate(
        (position / AU_KM, velocity / 30.0, sensitivities.reshape(count, -1)), axis=1
    )
    forward_buckets: list[_DenseBucket] = []
    backward_buckets: list[_DenseBucket] = []
    refinement_counts = {factor: 0 for factor in (1, 2, 4, 8, 16)}
    rhs_calls = 0
    fallback: set[int] = set()
    selected_factors = np.ones(count, dtype=np.int64)
    bucket_history: list[BatchedBucketEvidence] = []
    for direction, spans, buckets in ((1, high, forward_buckets), (-1, low, backward_buckets)):
        pending = np.flatnonzero(spans > 1e-12 if direction > 0 else spans < -1e-12)
        if not len(pending):
            continue
        for factor in (1, 2, 4, 8, 16):
            active = pending[required_factors[pending] <= factor]
            if not len(active):
                continue
            bucket, failed, calls, state_error, sensitivity_error = _integrate_bucket(
                y0,
                active,
                jd1,
                jd2,
                spans,
                assets,
                parameter_count,
                factor,
                base_step_seconds,
            )
            rhs_calls += calls
            refinement_counts[factor] += len(active)
            bucket_history.append(
                BatchedBucketEvidence(
                    "forward" if direction > 0 else "backward",
                    factor,
                    tuple(int(value) for value in active),
                    tuple(int(value) for value in active[failed]),
                    tuple(float(value) for value in state_error),
                    tuple(float(value) for value in sensitivity_error),
                )
            )
            passed = ~failed
            if np.any(passed):
                keep = np.flatnonzero(passed)
                buckets.append(
                    _DenseBucket(
                        bucket.indices[keep],
                        bucket.steps,
                        bucket.coverage[keep],
                        factor,
                        bucket.dense_rows[keep],
                        bucket.dense_y0,
                        bucket.dense_polynomial,
                        bucket.step_seconds,
                    )
                )
                selected_factors[active[passed]] = np.maximum(
                    selected_factors[active[passed]], factor
                )
            pending = np.setdiff1d(pending, active[passed], assume_unique=True)
        fallback.update(int(index) for index in pending)
        selected_factors[list(pending)] = 16
    return BatchedPropagation(
        count,
        parameter_count,
        y0,
        tuple(forward_buckets),
        tuple(backward_buckets),
        rhs_calls,
        refinement_counts,
        tuple(sorted(fallback)),
        selected_factors,
        float(base_step_seconds),
        tuple(bucket_history),
    )
