"""Production heliocentric short-arc fit primitives for Phase 06 Package 0.

The public functions operate only on measured angular astrometry and frozen
offline dynamics assets.  There is deliberately no image, catalog, or network
interface here.  Finite differences are implemented only in the validation
helper; the fitter uses an integrated state-transition matrix.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.time import Time, TimeDelta
from scipy.integrate import solve_ivp

from indoria.phase06 import compiled as _compiled
from indoria.phase06.contracts import IsolationError, SchemaError
from indoria.phase06.ephemeris import AU_KM, C_KM_S, SECONDS_PER_DAY, DynamicsAssets

ARCSEC_RAD = math.pi / (180.0 * 3600.0)
EARTH_HILL_GM_RATIO = None  # populated from the pinned GM table at each call
FIT_TOLERANCES = {"rtol": 1e-11, "atol_position_km": 1e-3, "atol_velocity_km_s": 1e-8}
BODY_FORCE_ORDER = (10, 1, 2, 399, 301, 4, 5, 6, 7, 8)


@dataclass(frozen=True)
class AstrometryBatch:
    """Four or more independently measured ICRS directions with covariance."""

    tai_epochs: tuple[Time, ...]
    ra_rad: np.ndarray
    dec_rad: np.ndarray
    covariance_arcsec2: np.ndarray
    exposure_ids: tuple[str, ...]
    parent_sha256: str
    astrometric_convention: str = "icrs_topocentric_astrometric"
    original_exposure_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Attributable:
    t0_tai: Time
    t0_tdb: Time
    chart_center_icrs: np.ndarray
    east_icrs: np.ndarray
    north_icrs: np.ndarray
    u_icrs: np.ndarray
    udot_icrs_s: np.ndarray
    chart_parameters: np.ndarray  # east,north [rad], east_rate,north_rate [rad/s]
    covariance_chart: np.ndarray
    fit_residual_chart_rad: np.ndarray
    covariance_rank: int


@dataclass(frozen=True)
class PhysicalState:
    position_barycentric_km: np.ndarray
    velocity_barycentric_km_s: np.ndarray
    epoch_tdb: Time


@dataclass(frozen=True)
class Propagation:
    state: PhysicalState
    forward: object | None
    backward: object | None
    rhs_calls: int
    integration_count: int
    has_sensitivity: bool = True

    def sample(self, seconds_from_epoch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if seconds_from_epoch == 0:
            return (
                self.state.position_barycentric_km,
                self.state.velocity_barycentric_km_s,
                np.eye(6),
            )
        solution = self.forward if seconds_from_epoch > 0 else self.backward
        if solution is None or solution.sol is None:
            raise SchemaError("physical_propagation_direction_not_available")
        if (
            min(solution.t[0], solution.t[-1]) > seconds_from_epoch
            or max(solution.t[0], solution.t[-1]) < seconds_from_epoch
        ):
            raise SchemaError("physical_propagation_extrapolation_forbidden")
        value = np.asarray(solution.sol(seconds_from_epoch), dtype=np.float64)
        position = value[:3] * AU_KM
        velocity = value[3:6] * 30.0
        if not self.has_sensitivity:
            return position, velocity, np.zeros((6, 6), dtype=np.float64)
        phi_scaled = value[6:].reshape(6, 6)
        scale = np.diag([1 / AU_KM] * 3 + [1 / 30.0] * 3)
        phi_physical = np.linalg.solve(scale, phi_scaled @ scale)
        return position, velocity, phi_physical


@dataclass(frozen=True)
class ObservationPrediction:
    unit_icrs: np.ndarray
    ra_rad: float
    dec_rad: float
    jacobian_unit_wrt_initial_state: np.ndarray
    emission_offset_seconds: float
    light_time_iterations: int


@dataclass(frozen=True)
class FitRecord:
    status: str
    state: PhysicalState | None
    parameters_scaled: np.ndarray
    residual_whitened: np.ndarray
    chi2: float | None
    covariance: np.ndarray | None
    rank: int
    singular_values: np.ndarray
    attempted_steps: int
    accepted_steps: int
    rhs_calls: int
    integrations: int
    light_time_iterations: int
    failure: str | None
    convergence: str = "ordinary"
    jacobian: np.ndarray | None = None
    # Diagnostic history only: the last transient trial-evaluation exception that was
    # rejected and damped. It never overrides the terminal solver disposition.
    transient_trial_failure: str | None = None


@dataclass(frozen=True)
class PredictionEnvelopeSample:
    epoch_tai: Time
    center_ra_rad: float
    center_dec_rad: float
    covariance_east_north_rad2: np.ndarray
    maximum_sigma_point_mahalanobis_radius: float
    outward_scale: float
    # Trajectory data at the retarded emission epochs of the central mode and the twelve sigma
    # points (index 0 is the central mode); consumed only by the certified between-sample bound.
    trajectory_speed_km_s: tuple[float, ...] = ()
    trajectory_range_km: tuple[float, ...] = ()
    trajectory_position_offset_km: tuple[float, ...] = ()
    trajectory_velocity_offset_km_s: tuple[float, ...] = ()
    trajectory_body_distance_km: np.ndarray | None = None
    observer_speed_km_s: float = 0.0
    sigma_point_edge_occupancy: float = 0.0
    sigma_point_failed_count: int = 0


@dataclass(frozen=True)
class PredictionEnvelopeWork:
    samples: tuple[PredictionEnvelopeSample, ...]
    status: str
    rhs_calls: int
    integrations: int
    light_time_iterations: int
    sigma_point_count: int
    containment_claim: str


def _validate_batch(
    batch: AstrometryBatch,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(batch.tai_epochs)
    ra = np.asarray(batch.ra_rad, dtype=np.float64)
    dec = np.asarray(batch.dec_rad, dtype=np.float64)
    covariance = np.asarray(batch.covariance_arcsec2, dtype=np.float64)
    if (
        n < 4
        or len(batch.exposure_ids) != n
        or len(set(batch.exposure_ids)) != n
        or any(
            not isinstance(epoch, Time) or not epoch.isscalar or epoch.scale != "tai"
            for epoch in batch.tai_epochs
        )
        or ra.shape != (n,)
        or dec.shape != (n,)
        or not np.isfinite(ra).all()
        or not np.isfinite(dec).all()
        or np.any((ra < 0) | (ra >= 2 * math.pi))
        or np.any((dec < -math.pi / 2) | (dec > math.pi / 2))
        or covariance.shape not in ((2 * n, 2 * n), (n, 2, n, 2))
        or batch.astrometric_convention != "icrs_topocentric_astrometric"
        or len(batch.parent_sha256) != 64
    ):
        raise SchemaError("astrometry_batch_schema_invalid")
    if covariance.shape == (n, 2, n, 2):
        covariance = covariance.reshape(2 * n, 2 * n)
    covariance = covariance * ARCSEC_RAD**2
    if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-25):
        raise SchemaError("astrometry_covariance_not_symmetric")
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise SchemaError("astrometry_covariance_not_positive_definite") from error
    epochs = np.asarray([float(epoch.tai.jd1) + float(epoch.tai.jd2) for epoch in batch.tai_epochs])
    order = np.argsort(epochs, kind="stable")
    return (
        ra[order],
        dec[order],
        covariance[
            np.ix_(
                np.ravel(np.column_stack((2 * order, 2 * order + 1))),
                np.ravel(np.column_stack((2 * order, 2 * order + 1))),
            )
        ],
        order,
    )


def _direction_and_basis(ra: float, dec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cdec = math.cos(dec)
    direction = np.array([cdec * math.cos(ra), cdec * math.sin(ra), math.sin(dec)])
    east = np.array([-math.sin(ra), math.cos(ra), 0.0])
    north = np.cross(direction, east)
    return direction, east, north


def build_attributable(batch: AstrometryBatch, assets: DynamicsAssets) -> Attributable:
    """Fit a covariance-aware four-parameter tangent-plane attributable."""
    ra, dec, input_cov, order = _validate_batch(batch)
    original = np.asarray(batch.tai_epochs, dtype=object)[order]
    vectors, local_bases = [], []
    for a, d in zip(ra, dec, strict=True):
        vec, east, north = _direction_and_basis(float(a), float(d))
        vectors.append(vec)
        local_bases.append((east, north))
    center = np.sum(vectors, axis=0)
    norm_center = np.linalg.norm(center)
    if not math.isfinite(norm_center) or norm_center < 1e-12:
        raise SchemaError("attributable_chart_center_degenerate")
    center /= norm_center
    pole = np.array([0.0, 0.0, 1.0])
    east0 = np.cross(pole, center)
    if np.linalg.norm(east0) < 1e-10:
        east0 = np.cross(np.array([1.0, 0.0, 0.0]), center)
    east0 /= np.linalg.norm(east0)
    north0 = np.cross(center, east0)
    north0 /= np.linalg.norm(north0)
    # Stable median epoch: midpoint of the two central exact TAI instants.
    sorted_epochs = sorted(original, key=lambda value: (float(value.jd1), float(value.jd2)))
    t0_tai = (
        sorted_epochs[len(sorted_epochs) // 2 - 1]
        + (sorted_epochs[len(sorted_epochs) // 2] - sorted_epochs[len(sorted_epochs) // 2 - 1]) / 2
    )
    t0_tdb = assets.tdb_from_tai(t0_tai)
    positions = []
    chart_jacobians = []
    for direction, (east_i, north_i) in zip(vectors, local_bases, strict=True):
        denominator = float(direction @ center)
        if denominator <= 0.0:
            raise SchemaError("attributable_direction_outside_chart")
        numer_e = float(direction @ east0)
        numer_n = float(direction @ north0)
        positions.append([numer_e / denominator, numer_n / denominator])
        jac = np.empty((2, 2), dtype=np.float64)
        for col, derivative in enumerate((east_i, north_i)):
            dden = float(derivative @ center)
            jac[0, col] = (
                float(derivative @ east0) * denominator - numer_e * dden
            ) / denominator**2
            jac[1, col] = (
                float(derivative @ north0) * denominator - numer_n * dden
            ) / denominator**2
        chart_jacobians.append(jac)
    transformed_cov = np.zeros_like(input_cov)
    for i, ji in enumerate(chart_jacobians):
        for j, jj in enumerate(chart_jacobians):
            block = input_cov[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
            transformed_cov[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = ji @ block @ jj.T
    dt = np.asarray(
        [(assets.tdb_from_tai(epoch) - t0_tdb).to_value(u.s) for epoch in original],
        dtype=np.float64,
    )
    design = np.zeros((2 * len(dt), 4), dtype=np.float64)
    for i, elapsed in enumerate(dt):
        design[2 * i] = (1.0, 0.0, elapsed, 0.0)
        design[2 * i + 1] = (0.0, 1.0, 0.0, elapsed)
    values = np.asarray(positions, dtype=np.float64).reshape(-1)
    chol = np.linalg.cholesky(transformed_cov)
    whitened_design = np.linalg.solve(chol, design)
    whitened_values = np.linalg.solve(chol, values)
    q, r = np.linalg.qr(whitened_design, mode="reduced")
    singular = np.linalg.svd(r, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * 1e-12))
    if rank != 4:
        raise SchemaError("attributable_design_rank_deficient")
    parameters = np.linalg.solve(r, q.T @ whitened_values)
    covariance = np.linalg.inv(r) @ np.linalg.inv(r).T
    x, y, rate_east, rate_north = parameters
    chart_vector = center + x * east0 + y * north0
    chart_norm = np.linalg.norm(chart_vector)
    direction = chart_vector / chart_norm
    chart_velocity = rate_east * east0 + rate_north * north0
    direction_rate = (np.eye(3) - np.outer(direction, direction)) @ chart_velocity / chart_norm
    residuals = (design @ parameters - values).reshape(-1, 2)
    return Attributable(
        t0_tai=t0_tai,
        t0_tdb=t0_tdb,
        chart_center_icrs=center,
        east_icrs=east0,
        north_icrs=north0,
        u_icrs=direction,
        udot_icrs_s=direction_rate,
        chart_parameters=parameters,
        covariance_chart=covariance,
        fit_residual_chart_rad=residuals,
        covariance_rank=rank,
    )


def shared_earth_hill_radius_km(
    earth_sun_distance_km: float, gm_earth_km3_s2: float, gm_sun_km3_s2: float
) -> float:
    if not all(
        math.isfinite(x) and x > 0 for x in (earth_sun_distance_km, gm_earth_km3_s2, gm_sun_km3_s2)
    ):
        raise SchemaError("earth_hill_inputs_invalid")
    return earth_sun_distance_km * (gm_earth_km3_s2 / (3.0 * gm_sun_km3_s2)) ** (1.0 / 3.0)


def seed_state(
    attributable: Attributable,
    range_au: float,
    range_rate_km_s: float,
    assets: DynamicsAssets,
) -> PhysicalState:
    """Map a retarded topocentric (rho, rho-dot) seed into barycentric state."""
    if not (math.isfinite(range_au) and range_au > 0 and math.isfinite(range_rate_km_s)):
        raise SchemaError("range_seed_invalid")
    rho = range_au * AU_KM
    denominator = 1.0 - range_rate_km_s / C_KM_S
    if denominator <= 0.0:
        raise SchemaError("retarded_range_rate_denominator_invalid")
    observer_position, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
    position = observer_position + rho * attributable.u_icrs
    velocity = (
        observer_velocity + range_rate_km_s * attributable.u_icrs + rho * attributable.udot_icrs_s
    ) / denominator
    emission_epoch = attributable.t0_tdb - TimeDelta(rho / C_KM_S, format="sec")
    return PhysicalState(position, velocity, emission_epoch)


def chart_state_and_jacobian(
    attributable: Attributable,
    parameters: np.ndarray,
    range_au: float,
    range_rate_km_s: float,
    assets: DynamicsAssets,
) -> tuple[PhysicalState, np.ndarray]:
    """Initial four-parameter chart state and its analytic 6x4 seed Jacobian."""
    values = np.asarray(parameters, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise SchemaError("initial_chart_parameters_invalid")
    rho = range_au * AU_KM
    denominator = 1.0 - range_rate_km_s / C_KM_S
    if rho <= 0 or denominator <= 0:
        raise SchemaError("initial_range_rate_seed_invalid")
    center, east, north = (
        attributable.chart_center_icrs,
        attributable.east_icrs,
        attributable.north_icrs,
    )
    x, y, rate_east, rate_north = values
    chart = center + x * east + y * north
    chart_norm = float(np.linalg.norm(chart))
    unit = chart / chart_norm
    projection = np.eye(3) - np.outer(unit, unit)
    chart_velocity = rate_east * east + rate_north * north
    unit_rate = projection @ chart_velocity / chart_norm
    du_dx = projection @ east / chart_norm
    du_dy = projection @ north / chart_norm
    dnorm_dx = x / chart_norm
    dnorm_dy = y / chart_norm
    dproj_dx = -np.outer(du_dx, unit) - np.outer(unit, du_dx)
    dproj_dy = -np.outer(du_dy, unit) - np.outer(unit, du_dy)
    dudot_dx = (
        dproj_dx @ chart_velocity / chart_norm
        - projection @ chart_velocity * dnorm_dx / chart_norm**2
    )
    dudot_dy = (
        dproj_dy @ chart_velocity / chart_norm
        - projection @ chart_velocity * dnorm_dy / chart_norm**2
    )
    dudot_dre = projection @ east / chart_norm
    dudot_drn = projection @ north / chart_norm
    du = np.column_stack((du_dx, du_dy, np.zeros(3), np.zeros(3)))
    dudot = np.column_stack((dudot_dx, dudot_dy, dudot_dre, dudot_drn))
    observer_pos, observer_vel, _ = assets.observer_state(attributable.t0_tai)
    position = observer_pos + rho * unit
    velocity = (observer_vel + range_rate_km_s * unit + rho * unit_rate) / denominator
    state_jacobian = np.vstack((rho * du, (range_rate_km_s * du + rho * dudot) / denominator))
    state_epoch = attributable.t0_tdb - TimeDelta(rho / C_KM_S, format="sec")
    return PhysicalState(position, velocity, state_epoch), state_jacobian


def _rhs_factory(
    assets: DynamicsAssets,
    epoch: Time,
    *,
    perturbations: bool = True,
    fixed_sun_test_only: bool = False,
    with_sensitivity: bool = True,
) -> tuple[Callable, dict[str, int]]:
    epoch = epoch.tdb
    jd1, jd2 = float(epoch.jd1), float(epoch.jd2)
    counters = {"rhs": 0}
    mu = assets.gm_km3_s2
    bodies = BODY_FORCE_ORDER if perturbations else (10,)
    scale_pos, scale_vel = AU_KM, 30.0

    def rhs(seconds: float, y: np.ndarray) -> np.ndarray:
        counters["rhs"] += 1
        position = np.asarray(y[:3]) * scale_pos
        acceleration = np.zeros(3, dtype=np.float64)
        tidal = np.zeros((3, 3), dtype=np.float64)
        tdb_parts = (jd1, jd2 + seconds / SECONDS_PER_DAY)
        for body in bodies:
            q, _ = (
                (np.zeros(3), np.zeros(3))
                if fixed_sun_test_only and body == 10
                else assets.body_state(body, tdb_parts)
            )
            displacement = q - position
            r2 = float(displacement @ displacement)
            if not math.isfinite(r2) or r2 < 1e-6:
                raise FloatingPointError("physical_singularity")
            r = math.sqrt(r2)
            gm = mu[body]
            acceleration += gm * displacement / (r2 * r)
            tidal += gm * (3.0 * np.outer(displacement, displacement) / r**5 - np.eye(3) / r**3)
        result = np.empty_like(y)
        result[:3] = (scale_vel / scale_pos) * y[3:6]
        # The state variable is v / scale_vel, so its derivative is a / scale_vel.
        # Position scale belongs in the variational block below, where the
        # derivative is taken with respect to the scaled position coordinate.
        result[3:6] = acceleration / scale_vel
        if not with_sensitivity:
            return result
        a_scaled = np.zeros((6, 6), dtype=np.float64)
        a_scaled[:3, 3:] = np.eye(3) * (scale_vel / scale_pos)
        a_scaled[3:, :3] = tidal * scale_pos / scale_vel
        phi = y[6:].reshape(6, 6)
        result[6:] = (a_scaled @ phi).ravel()
        return result

    if _compiled.reference_mode() or not perturbations or fixed_sun_test_only:
        return rhs, counters

    # A2: the compiled scalar RHS (bitwise-compatible BLAS-routed variant). SciPy's adaptive
    # DOP853 controller is unchanged. A kernel failure is replayed through the Python RHS
    # above so that the validated typed exception is raised.
    packed = _compiled.pack_assets(assets)

    def compiled_rhs(seconds: float, y: np.ndarray) -> np.ndarray:
        counters["rhs"] += 1
        values = np.ascontiguousarray(y, dtype=np.float64)
        result = np.empty_like(values)
        status = _compiled.scalar_rhs_blas(
            float(seconds),
            values,
            jd1,
            jd2,
            packed[0],
            packed[1],
            packed[2],
            _compiled.BODY_SEGMENTS,
            with_sensitivity,
            result,
        )
        if status:
            counters["rhs"] -= 1
            return rhs(seconds, y)
        return result

    return compiled_rhs, counters


def _physical_derivative(state: PhysicalState, assets: DynamicsAssets) -> np.ndarray:
    """Return the unscaled Cartesian flow derivative at the state epoch."""
    acceleration = np.zeros(3, dtype=np.float64)
    for body in BODY_FORCE_ORDER:
        body_position, _ = assets.body_state(body, state.epoch_tdb)
        displacement = body_position - state.position_barycentric_km
        distance2 = float(displacement @ displacement)
        if not math.isfinite(distance2) or distance2 < 1e-6:
            raise SchemaError("physical_singularity")
        acceleration += assets.gm_km3_s2[body] * displacement / distance2**1.5
    return np.concatenate((state.velocity_barycentric_km_s, acceleration))


def propagate(
    state: PhysicalState,
    epochs_tdb: tuple[Time, ...],
    assets: DynamicsAssets,
    *,
    perturbations: bool = True,
    fixed_sun_test_only: bool = False,
    tolerance_factor: float = 1.0,
    max_step_seconds: float = 21600.0,
    with_sensitivity: bool = True,
) -> Propagation:
    """DOP853 state+STM propagation with dense output in both directions."""
    if not epochs_tdb or any(
        not isinstance(t, Time) or not t.isscalar or t.scale != "tdb" for t in epochs_tdb
    ):
        raise SchemaError("propagation_epochs_must_be_scalar_tdb")
    if tolerance_factor < 1 or max_step_seconds <= 0:
        raise SchemaError("propagation_tolerance_invalid")
    seconds = np.asarray([(t - state.epoch_tdb).to_value(u.s) for t in epochs_tdb])
    # Bound this trajectory's retarded interval from its barycentric state,
    # velocity and observation span. Two au cover the observer's SSB offset;
    # the frozen 120-second guard covers small fitted-state variation.
    span = float(np.max(np.abs(seconds), initial=0.0))
    range_bound_km = (
        float(np.linalg.norm(state.position_barycentric_km))
        + float(np.linalg.norm(state.velocity_barycentric_km_s)) * span
        + 2.0 * AU_KM
    )
    light_margin_seconds = range_bound_km / C_KM_S + 120.0
    low = float(np.min(seconds)) - light_margin_seconds
    high = float(np.max(seconds)) + 1.0
    if max(abs(low), abs(high)) > 100 * 365.25 * SECONDS_PER_DAY:
        raise SchemaError("propagation_interval_outside_frozen_domain")
    rhs, counters = _rhs_factory(
        assets,
        state.epoch_tdb,
        perturbations=perturbations,
        fixed_sun_test_only=fixed_sun_test_only,
        with_sensitivity=with_sensitivity,
    )
    initial_parts = [state.position_barycentric_km / AU_KM, state.velocity_barycentric_km_s / 30.0]
    if with_sensitivity:
        initial_parts.append(np.eye(6).ravel())
    initial = np.concatenate(initial_parts)
    absolute = np.array(
        [1e-3 / AU_KM] * 3 + [1e-8 / 30.0] * 3 + ([1e-12] * 36 if with_sensitivity else [])
    )
    rtol = 1e-11 / tolerance_factor
    atol = absolute / tolerance_factor
    kwargs = {
        "method": "DOP853",
        "rtol": rtol,
        "atol": atol,
        "max_step": max_step_seconds,
        "dense_output": True,
    }
    forward = None
    backward = None
    integrations = 0
    if high > 0:
        forward = solve_ivp(rhs, (0.0, high), initial, **kwargs)
        integrations += 1
        if not forward.success:
            raise SchemaError(f"physical_propagation_failed:{forward.message}")
    if low < 0:
        backward = solve_ivp(rhs, (0.0, low), initial, **kwargs)
        integrations += 1
        if not backward.success:
            raise SchemaError(f"physical_propagation_failed:{backward.message}")
    return Propagation(state, forward, backward, counters["rhs"], integrations, with_sensitivity)


def _gnomonic_residual_and_jacobian(
    predicted: np.ndarray,
    predicted_jac: np.ndarray,
    observed: np.ndarray,
    observed_east: np.ndarray,
    observed_north: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    den = float(predicted @ observed)
    if den <= 0.0:
        raise SchemaError("predicted_direction_outside_observation_chart")
    num = np.array([predicted @ observed_east, predicted @ observed_north])
    coords = num / den
    dden = observed @ predicted_jac
    dnum = np.vstack([observed_east @ predicted_jac, observed_north @ predicted_jac])
    jac = (dnum * den - num[:, None] * dden[None, :]) / den**2
    return coords, jac


def predict_observation(
    propagation: Propagation,
    reception_tai: Time,
    observer_position_km: np.ndarray,
    assets: DynamicsAssets,
) -> ObservationPrediction:
    """Retarded topocentric direction and analytic initial-state Jacobian."""
    if reception_tai.scale != "tai" or not reception_tai.isscalar:
        raise SchemaError("observation_reception_epoch_must_be_tai")
    reception_tdb = assets.tdb_from_tai(reception_tai)
    t_reception = float((reception_tdb - propagation.state.epoch_tdb).to_value(u.s))
    # Initialize fixed-point iteration from the range at reception. The
    # retarded-time equation itself remains exactly unchanged.
    reception_state = propagation.sample(t_reception)
    initial_range = float(
        np.linalg.norm(reception_state[0] - np.asarray(observer_position_km, dtype=np.float64))
    )
    emission = t_reception - initial_range / C_KM_S
    pos = vel = phi = None
    iterations = 0
    for iterations in range(1, 13):
        pos, vel, phi = propagation.sample(emission)
        relative = pos - np.asarray(observer_position_km, dtype=np.float64)
        distance = float(np.linalg.norm(relative))
        if not math.isfinite(distance) or distance <= 0:
            raise SchemaError("light_time_range_invalid")
        direction = relative / distance
        updated = t_reception - distance / C_KM_S
        if abs(updated - emission) <= 1e-6:
            emission = updated
            # Re-evaluate at final retarded epoch so the state and derivative
            # correspond to the converged equation, not the preceding iterate.
            pos, vel, phi = propagation.sample(emission)
            relative = pos - np.asarray(observer_position_km, dtype=np.float64)
            distance = float(np.linalg.norm(relative))
            direction = relative / distance
            final_update = t_reception - distance / C_KM_S
            if abs(final_update - emission) > 1e-6:
                raise SchemaError("light_time_final_equation_not_converged")
            break
        emission = updated
    else:
        raise SchemaError("light_time_failed_to_converge")
    if not getattr(propagation, "has_sensitivity", True):
        ra = math.atan2(direction[1], direction[0]) % (2.0 * math.pi)
        dec = math.asin(float(np.clip(direction[2], -1.0, 1.0)))
        return ObservationPrediction(direction, ra, dec, np.zeros((3, 6)), emission, iterations)
    denominator = C_KM_S + float(direction @ vel)
    if denominator <= 0 or not math.isfinite(denominator):
        raise SchemaError("light_time_jacobian_denominator_invalid")
    d_position = np.asarray(phi[:3, :], dtype=np.float64)
    d_emission = -(direction @ d_position) / denominator
    d_retarded_position = d_position + vel[:, None] * d_emission[None, :]
    d_direction = (np.eye(3) - np.outer(direction, direction)) @ d_retarded_position / distance
    ra = math.atan2(direction[1], direction[0]) % (2.0 * math.pi)
    dec = math.asin(float(np.clip(direction[2], -1.0, 1.0)))
    return ObservationPrediction(direction, ra, dec, d_direction, emission, iterations)


def _observation_bases(
    ra_rad: np.ndarray, dec_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    directions, east, north = [], [], []
    for ra, dec in zip(ra_rad, dec_rad, strict=True):
        d, e, n = _direction_and_basis(float(ra), float(dec))
        directions.append(d)
        east.append(e)
        north.append(n)
    return np.asarray(directions), np.asarray(east), np.asarray(north)


def _whitened_measurements(
    batch: AstrometryBatch,
    ra: np.ndarray,
    dec: np.ndarray,
    covariance: np.ndarray,
    order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    directions, east, north = _observation_bases(ra, dec)
    # Covariance is already ordered to the time-sorted batch and expressed in
    # the local observed east/north bases.  This is the exact tangent Jacobian
    # at zero residual; preserve all cross-exposure covariance terms.
    chol = np.linalg.cholesky(covariance)
    return directions, east, north, chol, np.asarray(batch.tai_epochs, dtype=object)[order]


def _state_range_and_rate(
    state: PhysicalState, t0_tai: Time, assets: DynamicsAssets
) -> tuple[float, float]:
    observer_pos, observer_vel, _ = assets.observer_state(t0_tai)
    relative = state.position_barycentric_km - observer_pos
    distance = float(np.linalg.norm(relative))
    unit = relative / distance
    relative_radial = float((state.velocity_barycentric_km_s - observer_vel) @ unit)
    observer_radial = float(observer_vel @ unit)
    range_rate = relative_radial / (1.0 + observer_radial / C_KM_S + relative_radial / C_KM_S)
    return distance / AU_KM, range_rate


def _stage1_scaled_bounds(
    parameters0: np.ndarray, parameter_scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact closed Stage-I bounds in the solver's scaled coordinates."""
    base = np.asarray(parameters0, dtype=np.float64)
    scale = np.asarray(parameter_scale, dtype=np.float64)
    if base.shape != (6,) or scale.shape != (6,) or np.any(scale <= 0.0):
        raise SchemaError("stage1_scaled_bounds_inputs_invalid")
    lower = np.full(6, -np.inf, dtype=np.float64)
    upper = np.full(6, np.inf, dtype=np.float64)
    lower[4] = (math.log(0.01) - base[4]) / scale[4]
    upper[4] = (math.log(50.0) - base[4]) / scale[4]
    lower[5] = (-80.0 - base[5]) / scale[5]
    upper[5] = (80.0 - base[5]) / scale[5]
    return lower, upper


def _project_stage1_scaled(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Project directly in scaled coordinates, preserving exact endpoints."""
    value = np.asarray(q, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if value.shape != (6,) or lo.shape != (6,) or hi.shape != (6,):
        raise SchemaError("stage1_scaled_projection_shape_invalid")
    projected = np.array(value, copy=True)
    projected[4:6] = np.minimum(np.maximum(projected[4:6], lo[4:6]), hi[4:6])
    return projected


def _stage1_physical_from_scaled(
    q: np.ndarray, parameters0: np.ndarray, parameter_scale: np.ndarray
) -> np.ndarray:
    """Map scaled parameters while restoring canonical exact bound values."""
    value = np.asarray(q, dtype=np.float64)
    base = np.asarray(parameters0, dtype=np.float64)
    scale = np.asarray(parameter_scale, dtype=np.float64)
    lower, upper = _stage1_scaled_bounds(base, scale)
    if value.shape != (6,):
        raise SchemaError("stage1_scaled_parameters_shape_invalid")
    physical = base + value * scale
    if value[4] == lower[4]:
        physical[4] = math.log(0.01)
    elif value[4] == upper[4]:
        physical[4] = math.log(50.0)
    if value[5] == lower[5]:
        physical[5] = -80.0
    elif value[5] == upper[5]:
        physical[5] = 80.0
    return physical


def _projected_stage1_gradient(
    q: np.ndarray,
    gradient: np.ndarray,
    parameters0: np.ndarray,
    parameter_scale: np.ndarray,
) -> np.ndarray:
    """Apply the frozen bound-active KKT projection to scaled Stage-I gradients."""
    value = np.asarray(q, dtype=np.float64)
    raw = np.asarray(gradient, dtype=np.float64)
    lower, upper = _stage1_scaled_bounds(parameters0, parameter_scale)
    if value.shape != (6,) or raw.shape != (6,):
        raise SchemaError("stage1_projected_gradient_shape_invalid")
    result = np.array(raw, copy=True)
    for column in (4, 5):
        epsilon = 8.0 * np.spacing(
            max(
                abs(float(value[column])), abs(float(lower[column])), abs(float(upper[column])), 1.0
            )
        )
        at_lower = value[column] <= lower[column] + epsilon
        at_upper = value[column] >= upper[column] - epsilon
        if (at_lower and result[column] >= 0.0) or (at_upper and result[column] <= 0.0):
            result[column] = 0.0
    return result


def _evaluate_initial_parameters(
    batch: AstrometryBatch,
    attributable: Attributable,
    parameters: np.ndarray,
    range_au: float,
    range_rate_km_s: float,
    assets: DynamicsAssets,
    obs: tuple[np.ndarray, ...],
    propagation_options: dict[str, float] | None = None,
    *,
    state_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, PhysicalState, np.ndarray, int, int, int]:
    state, state_jac = chart_state_and_jacobian(
        attributable, parameters, range_au, range_rate_km_s, assets
    )
    epochs_tai, directions, east, north, chol = obs
    propagation = propagate(
        state,
        tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai),
        assets,
        with_sensitivity=not state_only,
        **(propagation_options or {}),
    )
    raw_residual = np.zeros(2 * len(epochs_tai), dtype=np.float64)
    raw_jacobian = np.zeros((2 * len(epochs_tai), 4), dtype=np.float64)
    light_iterations = 0
    for index, epoch in enumerate(epochs_tai):
        observer_pos, _, _ = assets.observer_state(epoch)
        prediction = predict_observation(propagation, epoch, observer_pos, assets)
        coords, jac_state = _gnomonic_residual_and_jacobian(
            prediction.unit_icrs,
            prediction.jacobian_unit_wrt_initial_state,
            directions[index],
            east[index],
            north[index],
        )
        raw_residual[2 * index : 2 * index + 2] = coords
        raw_jacobian[2 * index : 2 * index + 2] = jac_state @ state_jac
        light_iterations += prediction.light_time_iterations
    return (
        np.linalg.solve(chol, raw_residual),
        np.linalg.solve(chol, raw_jacobian),
        state,
        raw_residual,
        propagation.rhs_calls,
        propagation.integration_count,
        light_iterations,
    )


def _numerical_floor_converged(
    current: tuple,
    trial: tuple,
    trial_parameters: np.ndarray,
    objective: float,
    trial_objective: float,
    parameter_count: int,
    delta_r: float,
    objective_margin: float,
    delta_j: np.ndarray | None,
    stage1: bool,
    relative_rank_cutoff: float,
    projected_gradient: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
) -> bool:
    """Frozen numerical-floor termination test for one trial point.

    Stage I accepts either sign of the objective difference within the ambiguity band;
    the initial family is only ever called for nondecreasing trials.
    """
    ambiguity = 2.0 * np.linalg.norm(current[0]) * delta_r + delta_r * delta_r
    band = ambiguity + objective_margin
    difference = trial_objective - objective
    state = trial[2]
    finite_state = (
        isinstance(state, PhysicalState)
        and np.isfinite(state.position_barycentric_km).all()
        and np.isfinite(state.velocity_barycentric_km_s).all()
    )
    trial_gradient = trial[1].T @ trial[0]
    singular = np.linalg.svd(trial[1], compute_uv=False)
    rank = (
        int(np.sum(singular / singular[0] >= relative_rank_cutoff))
        if len(singular) and singular[0] > 0.0
        else 0
    )
    if stage1:
        if not abs(difference) <= band:
            return False
        errors = np.asarray([] if delta_j is None else delta_j, dtype=np.float64)
        valid_delta_j = (
            errors.shape == (parameter_count,) and np.isfinite(errors).all() and np.all(errors >= 0)
        )
        if not valid_delta_j:
            return False
        projected = (
            trial_gradient
            if projected_gradient is None
            else projected_gradient(trial_parameters, trial_gradient)
        )
        gradient_error = np.linalg.norm(trial[1], axis=0) * delta_r + errors * (
            np.linalg.norm(trial[0]) + delta_r
        )
        return bool(
            finite_state
            and np.isfinite(trial[0]).all()
            and np.isfinite(trial[1]).all()
            and np.isfinite(projected).all()
            and np.all(np.abs(projected) <= np.maximum(1e-6, gradient_error))
        )
    return bool(
        0.0 <= difference <= band
        and finite_state
        and rank == parameter_count
        and np.isfinite(trial_gradient).all()
        and np.linalg.norm(trial_gradient, ord=np.inf) <= 1e-6
    )


def _lm_solve(
    evaluate: Callable[[np.ndarray], tuple],
    parameter_count: int,
    *,
    max_steps: int = 25,
    project: Callable[[np.ndarray], np.ndarray] | None = None,
    numerical_floor_delta_r: float | None = None,
    numerical_floor_objective_margin: float = 0.0,
    numerical_floor_delta_j: np.ndarray | None = None,
    stage1_numerical_floor: bool = False,
    relative_rank_cutoff: float | None = None,
    projected_gradient: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple, int, int, str | None]:
    parameters = np.zeros(parameter_count, dtype=np.float64)
    try:
        current = evaluate(parameters)
    except (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
        return parameters, (), 0, 0, f"initial_evaluation:{type(error).__name__}:{error}"
    damping = 1e-3
    accepted = 0
    attempted = 0
    objective = float(current[0] @ current[0])
    gradient = current[1].T @ current[0]
    gradient_test = (
        gradient if projected_gradient is None else projected_gradient(parameters, gradient)
    )
    if np.linalg.norm(gradient_test, ord=np.inf) <= 1e-6:
        return parameters, current, attempted, accepted, None
    converged = False
    while attempted < max_steps:
        residual, jacobian = current[0], current[1]
        try:
            np.linalg.svd(jacobian, compute_uv=False)
            scale = np.maximum(np.linalg.norm(jacobian, axis=0), 1e-12)
            augmented = np.vstack((jacobian, math.sqrt(damping) * np.diag(scale)))
            target = np.concatenate((-residual, np.zeros(parameter_count)))
            step, *_ = np.linalg.lstsq(augmented, target, rcond=None)
        except np.linalg.LinAlgError as error:
            return parameters, current, attempted, accepted, f"linear_solve:{error}"
        attempted += 1
        trial_parameters = parameters + step
        if project is not None:
            trial_parameters = np.asarray(project(trial_parameters), dtype=np.float64)
        try:
            trial = evaluate(trial_parameters)
            trial_objective = float(trial[0] @ trial[0])
        except (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError):
            trial_objective = math.inf
            trial = ()
        floor_candidate = (
            numerical_floor_delta_r is not None
            and relative_rank_cutoff is not None
            and math.isfinite(numerical_floor_delta_r)
            and numerical_floor_delta_r >= 0.0
            and math.isfinite(numerical_floor_objective_margin)
            and numerical_floor_objective_margin >= 0.0
            and math.isfinite(trial_objective)
            and bool(trial)
        )
        # Stage I evaluates the floor for either sign of the objective difference;
        # the initial family evaluates it only for nondecreasing trials.
        if (
            floor_candidate
            and (stage1_numerical_floor or trial_objective >= objective)
            and _numerical_floor_converged(
                current,
                trial,
                trial_parameters,
                objective,
                trial_objective,
                parameter_count,
                float(numerical_floor_delta_r),
                numerical_floor_objective_margin,
                numerical_floor_delta_j,
                stage1_numerical_floor,
                relative_rank_cutoff,
                projected_gradient,
            )
        ):
            parameters, current, objective = trial_parameters, trial, trial_objective
            accepted += 1
            return parameters, current, attempted, accepted, "converged_numerical_floor"
        if math.isfinite(trial_objective) and trial_objective < objective:
            relative_improvement = (objective - trial_objective) / max(objective, 1.0)
            parameters, current, objective = trial_parameters, trial, trial_objective
            accepted += 1
            damping = max(damping / 3.0, 1e-12)
            gradient = current[1].T @ current[0]
            gradient_test = (
                gradient if projected_gradient is None else projected_gradient(parameters, gradient)
            )
            if np.linalg.norm(gradient_test, ord=np.inf) <= 1e-6 or (
                relative_improvement <= 1e-9 and np.linalg.norm(step) <= 1e-6
            ):
                converged = True
                break
        else:
            damping = min(damping * 10.0, 1e12)
    if not converged:
        return (
            parameters,
            current,
            attempted,
            accepted,
            "iteration_limit" if accepted else "no_accepted_step",
        )
    if not accepted and attempted:
        return parameters, current, attempted, accepted, "no_accepted_step"
    return parameters, current, attempted, accepted, None


def _marginal_epoch_chi2(raw_residual: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    n = len(raw_residual) // 2
    result = np.empty(n, dtype=np.float64)
    for index in range(n):
        block = covariance[2 * index : 2 * index + 2, 2 * index : 2 * index + 2]
        r = raw_residual[2 * index : 2 * index + 2]
        result[index] = float(r @ np.linalg.solve(block, r))
    return result


def _original_joint_chi2(raw_residual: np.ndarray, covariance: np.ndarray, count: int) -> float:
    r = raw_residual[: 2 * count]
    c = covariance[: 2 * count, : 2 * count]
    return float(r @ np.linalg.solve(c, r))


def _stage1_residual_gate_ambiguities(
    residual_whitened: np.ndarray,
    cholesky: np.ndarray,
    original_positions: np.ndarray,
    stage1_positions: np.ndarray,
    delta_r: float | None,
    objective_margin: float,
) -> list[dict[str, float | str]]:
    """Conservatively identify Stage-I residual gates within numerical error."""
    if delta_r is None:
        return []
    delta = float(delta_r)
    if not math.isfinite(delta) or delta < 0.0 or not math.isfinite(objective_margin):
        raise SchemaError("stage1_residual_error_bound_invalid")
    residual = np.asarray(residual_whitened, dtype=np.float64)
    lower = np.asarray(cholesky, dtype=np.float64)
    if residual.shape != (lower.shape[0],) or lower.shape != (len(residual), len(residual)):
        raise SchemaError("stage1_residual_gate_inputs_invalid")
    raw = lower @ residual
    original_coordinates = np.ravel(
        np.column_stack(
            (2 * np.asarray(original_positions), 2 * np.asarray(original_positions) + 1)
        )
    )
    original_covariance = lower @ lower.T
    original_covariance = original_covariance[np.ix_(original_coordinates, original_coordinates)]
    original_chol = np.linalg.cholesky(original_covariance)
    original_residual = np.linalg.solve(original_chol, raw[original_coordinates])
    original_map = np.linalg.solve(original_chol, lower[original_coordinates, :])
    original_error = float(np.linalg.norm(original_map, ord=2) * delta)
    original_chi2 = float(original_residual @ original_residual)
    original_epsilon = (
        2.0 * float(np.linalg.norm(original_residual)) * original_error
        + original_error**2
        + objective_margin
    )
    ambiguities: list[dict[str, float | str]] = []
    if abs(18.47 - original_chi2) <= original_epsilon:
        ambiguities.append(
            {
                "gate": "stage1_original_joint_chi2",
                "distance_to_threshold": abs(18.47 - original_chi2),
                "uncertainty_bound": original_epsilon,
            }
        )
    covariance = lower @ lower.T
    for label, positions, threshold in (
        ("original_member", np.asarray(original_positions), 9.0),
        ("stage1_exposure", np.asarray(stage1_positions), 9.21034),
    ):
        for position in positions:
            coords = np.asarray([2 * int(position), 2 * int(position) + 1])
            marginal_chol = np.linalg.cholesky(covariance[np.ix_(coords, coords)])
            whitened = np.linalg.solve(marginal_chol, raw[coords])
            transform = np.linalg.solve(marginal_chol, lower[coords, :])
            error = float(np.linalg.norm(transform, ord=2) * delta)
            chi2 = float(whitened @ whitened)
            epsilon = 2.0 * float(np.linalg.norm(whitened)) * error + error**2 + objective_margin
            if abs(threshold - chi2) <= epsilon:
                ambiguities.append(
                    {
                        "gate": f"{label}_{int(position)}_chi2",
                        "distance_to_threshold": abs(threshold - chi2),
                        "uncertainty_bound": epsilon,
                    }
                )
    return ambiguities


def _chart_seed_parameters(
    seed: PhysicalState, attributable: Attributable, assets: DynamicsAssets
) -> np.ndarray:
    """Recover the admissible-region coordinates represented by a fitted seed."""
    observer_pos, observer_vel, _ = assets.observer_state(attributable.t0_tai)
    relative = seed.position_barycentric_km - observer_pos
    rho = float(np.linalg.norm(relative))
    if not math.isfinite(rho) or rho <= 0:
        raise SchemaError("stage1_seed_range_invalid")
    direction = relative / rho
    object_radial = float(seed.velocity_barycentric_km_s @ direction)
    range_rate = float((object_radial - observer_vel @ direction) / (1.0 + object_radial / C_KM_S))
    center = attributable.chart_center_icrs
    denominator = float(direction @ center)
    if denominator <= 0:
        raise SchemaError("stage1_seed_outside_attributable_chart")
    x = float(direction @ attributable.east_icrs) / denominator
    y = float(direction @ attributable.north_icrs) / denominator
    direction_rate = (
        seed.velocity_barycentric_km_s * (1.0 - range_rate / C_KM_S)
        - observer_vel
        - range_rate * direction
    ) / rho
    rate_east = (
        float(direction_rate @ attributable.east_icrs) * denominator
        - float(direction @ attributable.east_icrs) * float(direction_rate @ center)
    ) / denominator**2
    rate_north = (
        float(direction_rate @ attributable.north_icrs) * denominator
        - float(direction @ attributable.north_icrs) * float(direction_rate @ center)
    ) / denominator**2
    range_au = rho / AU_KM
    # Inverting a state created at an inclusive range/range-rate endpoint can
    # miss that endpoint by a few floating-point ULPs. Snap only that
    # round-trip noise back to the exact closed boundary; larger excursions
    # remain an out-of-domain seed.
    range_lower, range_upper = 0.01, 50.0
    range_rate_lower, range_rate_upper = -80.0, 80.0
    if range_au < range_lower and range_lower - range_au <= 64 * math.ulp(range_lower):
        range_au = range_lower
    elif range_au > range_upper and range_au - range_upper <= 64 * math.ulp(range_upper):
        range_au = range_upper
    if range_rate < range_rate_lower and range_rate_lower - range_rate <= 64 * math.ulp(
        range_rate_lower
    ):
        range_rate = range_rate_lower
    elif range_rate > range_rate_upper and range_rate - range_rate_upper <= 64 * math.ulp(
        range_rate_upper
    ):
        range_rate = range_rate_upper
    if not (
        range_lower <= range_au <= range_upper
        and range_rate_lower <= range_rate <= range_rate_upper
    ):
        raise SchemaError("stage1_seed_outside_closed_range_bounds")
    return np.asarray([x, y, rate_east, rate_north, math.log(range_au), range_rate])


def _state_from_stage1_parameters(
    attributable: Attributable, parameters: np.ndarray, assets: DynamicsAssets
) -> tuple[PhysicalState, np.ndarray, np.ndarray]:
    """Build state and analytic parameter/epoch derivatives for Stage I."""
    values = np.asarray(parameters, dtype=np.float64)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise SchemaError("stage1_parameters_invalid")
    x, y, rate_e, rate_n, log_rho, range_rate = map(float, values)
    if not (math.log(0.01) <= log_rho <= math.log(50.0) and -80.0 <= range_rate <= 80.0):
        raise SchemaError("stage1_closed_range_bounds")
    rho_au = math.exp(log_rho)
    state, angular_jac = chart_state_and_jacobian(
        attributable, values[:4], rho_au, range_rate, assets
    )
    rho = rho_au * AU_KM
    center, east, north = (
        attributable.chart_center_icrs,
        attributable.east_icrs,
        attributable.north_icrs,
    )
    chart = center + x * east + y * north
    chart_norm = float(np.linalg.norm(chart))
    unit = chart / chart_norm
    chart_velocity = rate_e * east + rate_n * north
    projection = np.eye(3) - np.outer(unit, unit)
    unit_rate = projection @ chart_velocity / chart_norm
    _, observer_velocity, _ = assets.observer_state(attributable.t0_tai)
    denominator = 1.0 - range_rate / C_KM_S
    numerator = observer_velocity + range_rate * unit + rho * unit_rate
    jacobian = np.zeros((6, 6), dtype=np.float64)
    jacobian[:, :4] = angular_jac
    jacobian[:3, 4] = rho * unit
    jacobian[3:, 4] = rho * unit_rate / denominator
    jacobian[3:, 5] = unit / denominator + numerator / (C_KM_S * denominator**2)
    epoch_derivative = np.zeros(6, dtype=np.float64)
    epoch_derivative[4] = -rho / C_KM_S
    return state, jacobian, epoch_derivative


def _evaluate_stage1_parameters(
    batch: AstrometryBatch,
    attributable: Attributable,
    parameters: np.ndarray,
    assets: DynamicsAssets,
    obs: tuple[np.ndarray, ...],
    propagation_options: dict[str, float] | None = None,
    *,
    state_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, PhysicalState, np.ndarray, int, int, int]:
    state, initial_jacobian, epoch_derivative = _state_from_stage1_parameters(
        attributable, parameters, assets
    )
    initial_jacobian -= np.outer(_physical_derivative(state, assets), epoch_derivative)
    epochs_tai, directions, east, north, chol = obs
    propagation = propagate(
        state,
        tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai),
        assets,
        with_sensitivity=not state_only,
        **(propagation_options or {}),
    )
    raw_residual = np.zeros(2 * len(epochs_tai), dtype=np.float64)
    raw_jacobian = np.zeros((2 * len(epochs_tai), 6), dtype=np.float64)
    light_iterations = 0
    for index, epoch in enumerate(epochs_tai):
        observer_pos, _, _ = assets.observer_state(epoch)
        prediction = predict_observation(propagation, epoch, observer_pos, assets)
        coords, jac_state = _gnomonic_residual_and_jacobian(
            prediction.unit_icrs,
            prediction.jacobian_unit_wrt_initial_state,
            directions[index],
            east[index],
            north[index],
        )
        raw_residual[2 * index : 2 * index + 2] = coords
        raw_jacobian[2 * index : 2 * index + 2] = jac_state @ initial_jacobian
        light_iterations += prediction.light_time_iterations
    return (
        np.linalg.solve(chol, raw_residual),
        np.linalg.solve(chol, raw_jacobian),
        state,
        raw_residual,
        propagation.rhs_calls,
        propagation.integration_count,
        light_iterations,
    )


def _mode_covariance(
    jacobian: np.ndarray, step_scales: np.ndarray, *, relative_rank_cutoff: float
) -> tuple[np.ndarray | None, int, np.ndarray]:
    if not math.isfinite(relative_rank_cutoff) or relative_rank_cutoff <= 0:
        raise SchemaError("validated_rank_threshold_required")
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    if not len(singular) or singular[0] <= 0:
        return None, 0, singular
    rank = int(np.sum(singular / singular[0] >= relative_rank_cutoff))
    if rank != jacobian.shape[1]:
        return None, rank, singular
    inverse = (vt.T / singular**2) @ vt
    covariance = step_scales[:, None] * inverse * step_scales[None, :]
    return covariance, rank, singular


def fit_initial_range_cell(
    batch: AstrometryBatch,
    attributable: Attributable,
    range_au: float,
    range_rate_km_s: float,
    assets: DynamicsAssets,
    *,
    relative_rank_cutoff: float,
    tolerance_factor: float = 1.0,
    max_step_seconds: float = 21600.0,
    numerical_floor_delta_r: float | None = None,
    numerical_floor_objective_margin: float = 0.0,
) -> FitRecord:
    """Fit four attributable variables at one fixed admissible-range cell."""
    ra, dec, covariance, order = _validate_batch(batch)
    obs_dirs, obs_east, obs_north = _observation_bases(ra, dec)
    sorted_epochs = tuple(np.asarray(batch.tai_epochs, dtype=object)[order])
    chol = np.linalg.cholesky(covariance)
    obs = (sorted_epochs, obs_dirs, obs_east, obs_north, chol)
    parameter_scale = np.array([ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0])
    base = attributable.chart_parameters.copy()
    cumulative = {"rhs": 0, "integrations": 0, "light": 0}

    def evaluate(q: np.ndarray) -> tuple:
        result = _evaluate_initial_parameters(
            batch,
            attributable,
            base + q * parameter_scale,
            range_au,
            range_rate_km_s,
            assets,
            obs,
            {"tolerance_factor": tolerance_factor, "max_step_seconds": max_step_seconds},
        )
        cumulative["rhs"] += result[4]
        cumulative["integrations"] += result[5]
        cumulative["light"] += result[6]
        return result[0], result[1] * parameter_scale[None, :], result[2], result[3]

    q, current, attempted, accepted, failure = _lm_solve(
        evaluate,
        4,
        numerical_floor_delta_r=numerical_floor_delta_r,
        numerical_floor_objective_margin=numerical_floor_objective_margin,
        relative_rank_cutoff=relative_rank_cutoff,
    )
    convergence = "ordinary"
    if failure == "converged_numerical_floor":
        convergence, failure = "converged_numerical_floor", None
    if failure or not current:
        return FitRecord(
            "rejected",
            None,
            q,
            np.empty(0),
            None,
            None,
            0,
            np.empty(0),
            attempted,
            accepted,
            cumulative["rhs"],
            cumulative["integrations"],
            cumulative["light"],
            failure,
        )
    # The final accepted solution is independently re-evaluated and charged.
    current = evaluate(q)
    residual, jacobian, state, raw_residual = current
    covariance_mode, rank, singular = _mode_covariance(
        jacobian, parameter_scale, relative_rank_cutoff=relative_rank_cutoff
    )
    rho_geo, hill, energy = earth_hill_and_energy(state, state.epoch_tdb, assets)
    if rank != 4:
        status, failure = "insufficient", "unconstrained_angular_direction"
    elif rho_geo <= hill:
        status, failure = "excluded", "inside_earth_hill_radius_at_e0"
    elif energy >= 0:
        status, failure = "excluded", "unbound_heliocentric_energy_at_e0"
    elif float(residual @ residual) > 18.47:
        status, failure = "rejected", "original_joint_chi2_gate"
    elif np.any(_marginal_epoch_chi2(raw_residual, covariance) > 9.0):
        status, failure = "rejected", "original_member_standardized_radial_gate"
    else:
        status, failure = "supported", None
    return FitRecord(
        status,
        state,
        q,
        residual,
        float(residual @ residual),
        covariance_mode,
        rank,
        singular,
        attempted,
        accepted,
        cumulative["rhs"],
        cumulative["integrations"],
        cumulative["light"],
        failure,
        convergence,
        jacobian.copy(),
    )


def fit_stage1_seed(
    batch: AstrometryBatch,
    seed: PhysicalState,
    assets: DynamicsAssets,
    *,
    relative_rank_cutoff: float,
    max_steps: int = 25,
    tolerance_factor: float = 1.0,
    max_step_seconds: float = 21600.0,
    numerical_floor_delta_r_stage1: float | None = None,
    numerical_floor_objective_margin_stage1: float = 0.0,
    numerical_floor_deltaJ_j_absolute_l2: np.ndarray | None = None,
) -> FitRecord:
    """Refit angular state, log range, and range rate for a measured Stage-I link."""
    ra, dec, covariance, order = _validate_batch(batch)
    if len(batch.original_exposure_ids) != 4 or not set(batch.original_exposure_ids).issubset(
        batch.exposure_ids
    ):
        raise SchemaError("stage1_original_exposure_identity_required")
    sorted_ids = np.asarray(batch.exposure_ids, dtype=object)[order]
    original_mask = np.isin(sorted_ids, np.asarray(batch.original_exposure_ids, dtype=object))
    if int(original_mask.sum()) != 4 or int((~original_mask).sum()) < 1:
        raise SchemaError("stage1_requires_four_original_and_new_measurements")
    obs_dirs, obs_east, obs_north = _observation_bases(ra, dec)
    sorted_epochs = tuple(np.asarray(batch.tai_epochs, dtype=object)[order])
    chol = np.linalg.cholesky(covariance)
    obs = (sorted_epochs, obs_dirs, obs_east, obs_north, chol)
    raw_covariance = np.asarray(batch.covariance_arcsec2, dtype=np.float64)
    if raw_covariance.shape == (len(batch.tai_epochs), 2, len(batch.tai_epochs), 2):
        raw_covariance = raw_covariance.reshape(
            2 * len(batch.tai_epochs), 2 * len(batch.tai_epochs)
        )
    raw_ids = np.asarray(batch.exposure_ids, dtype=object)
    original_indices = np.asarray(
        [int(np.flatnonzero(raw_ids == name)[0]) for name in batch.original_exposure_ids],
        dtype=int,
    )
    original_coords = np.ravel(np.column_stack((2 * original_indices, 2 * original_indices + 1)))
    original_batch = AstrometryBatch(
        tai_epochs=tuple(np.asarray(batch.tai_epochs, dtype=object)[original_indices]),
        ra_rad=np.asarray(batch.ra_rad)[original_indices],
        dec_rad=np.asarray(batch.dec_rad)[original_indices],
        covariance_arcsec2=raw_covariance[np.ix_(original_coords, original_coords)],
        exposure_ids=tuple(batch.exposure_ids[index] for index in original_indices),
        parent_sha256=batch.parent_sha256,
        astrometric_convention=batch.astrometric_convention,
        original_exposure_ids=batch.original_exposure_ids,
    )
    attributable = build_attributable(original_batch, assets)
    parameters0 = _chart_seed_parameters(seed, attributable, assets)
    parameter_scale = np.asarray(
        [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0]
    )
    if numerical_floor_deltaJ_j_absolute_l2 is not None:
        numerical_floor_deltaJ_j_absolute_l2 = np.asarray(
            numerical_floor_deltaJ_j_absolute_l2, dtype=np.float64
        )
        if (
            numerical_floor_deltaJ_j_absolute_l2.shape != (6,)
            or not np.isfinite(numerical_floor_deltaJ_j_absolute_l2).all()
            or np.any(numerical_floor_deltaJ_j_absolute_l2 < 0.0)
        ):
            raise SchemaError("stage1_numerical_jacobian_error_bounds_invalid")
    cumulative = {"rhs": 0, "integrations": 0, "light": 0}
    q_lower, q_upper = _stage1_scaled_bounds(parameters0, parameter_scale)

    def evaluate(q: np.ndarray) -> tuple:
        values = _stage1_physical_from_scaled(q, parameters0, parameter_scale)
        result = _evaluate_stage1_parameters(
            batch,
            attributable,
            values,
            assets,
            obs,
            {"tolerance_factor": tolerance_factor, "max_step_seconds": max_step_seconds},
        )
        cumulative["rhs"] += result[4]
        cumulative["integrations"] += result[5]
        cumulative["light"] += result[6]
        return result[0], result[1] * parameter_scale[None, :], result[2], result[3]

    def project(q: np.ndarray) -> np.ndarray:
        # Project in the solver's scaled coordinate directly. Evaluation below
        # maps exact bound coordinates to canonical physical endpoints.
        return _project_stage1_scaled(q, q_lower, q_upper)

    def projected_gradient(q: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        return _projected_stage1_gradient(q, gradient, parameters0, parameter_scale)

    q, current, attempted, accepted, convergence_result = _lm_solve(
        evaluate,
        6,
        max_steps=max_steps,
        project=project,
        projected_gradient=projected_gradient,
        numerical_floor_delta_r=numerical_floor_delta_r_stage1,
        numerical_floor_objective_margin=numerical_floor_objective_margin_stage1,
        numerical_floor_delta_j=numerical_floor_deltaJ_j_absolute_l2,
        stage1_numerical_floor=True,
        relative_rank_cutoff=relative_rank_cutoff,
    )
    convergence = (
        "converged_numerical_floor"
        if convergence_result == "converged_numerical_floor"
        else "ordinary"
    )
    failure = None if convergence_result == "converged_numerical_floor" else convergence_result
    if failure or not current:
        return FitRecord(
            "rejected",
            None,
            q,
            np.empty(0),
            None,
            None,
            0,
            np.empty(0),
            attempted,
            accepted,
            cumulative["rhs"],
            cumulative["integrations"],
            cumulative["light"],
            failure,
        )
    current = evaluate(q)
    residual, jacobian, state, raw_residual = current
    covariance_mode, rank, singular = _mode_covariance(
        jacobian, parameter_scale, relative_rank_cutoff=relative_rank_cutoff
    )
    rho_geo, hill, energy = earth_hill_and_energy(state, state.epoch_tdb, assets)
    original_positions = np.flatnonzero(original_mask)
    original_coordinate_indices = np.ravel(
        np.column_stack((2 * original_positions, 2 * original_positions + 1))
    )
    original_covariance = covariance[
        np.ix_(original_coordinate_indices, original_coordinate_indices)
    ]
    original_residual = raw_residual[original_coordinate_indices]
    original_member_chi2 = _marginal_epoch_chi2(original_residual, original_covariance)
    stage1_positions = np.flatnonzero(~original_mask)
    stage1_chi2 = np.asarray(
        [
            float(
                raw_residual[2 * index : 2 * index + 2]
                @ np.linalg.solve(
                    covariance[2 * index : 2 * index + 2, 2 * index : 2 * index + 2],
                    raw_residual[2 * index : 2 * index + 2],
                )
            )
            for index in stage1_positions
        ]
    )
    rho, rate = _state_range_and_rate(state, attributable.t0_tai, assets)
    gate_ambiguities = _stage1_residual_gate_ambiguities(
        residual,
        chol,
        original_positions,
        stage1_positions,
        numerical_floor_delta_r_stage1,
        numerical_floor_objective_margin_stage1,
    )
    if rank != 6:
        status, failure = "insufficient", "unconstrained_stage1_direction"
    elif not (0.01 <= rho <= 50.0 and -80.0 <= rate <= 80.0):
        status, failure = "excluded", "closed_range_rate_bounds"
    elif rho_geo <= hill:
        status, failure = "excluded", "inside_earth_hill_radius_at_e0"
    elif energy >= 0:
        status, failure = "excluded", "unbound_heliocentric_energy_at_e0"
    elif gate_ambiguities:
        status, failure = "insufficient", "numerically_ambiguous_scientific_threshold"
    elif _original_joint_chi2(original_residual, original_covariance, 4) > 18.47:
        status, failure = "rejected", "stage1_original_joint_chi2_gate"
    elif np.any(original_member_chi2 > 9.0):
        status, failure = "rejected", "original_member_standardized_radial_gate"
    elif np.any(stage1_chi2 > 9.21034):
        status, failure = "rejected", "stage1_per_exposure_compatibility_gate"
    else:
        status, failure = "supported", None
    return FitRecord(
        status,
        state,
        q,
        residual,
        float(residual @ residual),
        covariance_mode,
        rank,
        singular,
        attempted,
        accepted,
        cumulative["rhs"],
        cumulative["integrations"],
        cumulative["light"],
        failure,
        convergence,
        jacobian.copy(),
    )


def fit_seed(
    batch: AstrometryBatch,
    seed: PhysicalState | tuple[Attributable, float, float],
    assets: DynamicsAssets,
    *,
    fit_radial: bool,
    relative_rank_cutoff: float,
) -> FitRecord:
    if fit_radial:
        if isinstance(seed, tuple):
            seed_state = seed_state_fn(*seed, assets)
        else:
            seed_state = seed
        return fit_stage1_seed(batch, seed_state, assets, relative_rank_cutoff=relative_rank_cutoff)
    if not isinstance(seed, tuple) or len(seed) != 3:
        raise SchemaError("initial_fit_requires_attributable_range_and_rate")
    return fit_initial_range_cell(
        batch, seed[0], seed[1], seed[2], assets, relative_rank_cutoff=relative_rank_cutoff
    )


# Avoid shadowing the public seed_state name in fit_seed's tuple dispatch.
seed_state_fn = seed_state


def earth_hill_and_energy(
    state: PhysicalState, epoch_tdb: Time, assets: DynamicsAssets
) -> tuple[float, float, float]:
    """Return geocentric distance, Hill radius and heliocentric specific energy at e0."""
    object_pos = state.position_barycentric_km
    object_vel = state.velocity_barycentric_km_s
    earth_pos, _ = assets.body_state(399, epoch_tdb)
    sun_pos, sun_vel = assets.body_state(10, epoch_tdb)
    earth_sun = np.linalg.norm(earth_pos - sun_pos)
    rho_geo = np.linalg.norm(object_pos - earth_pos)
    hill = shared_earth_hill_radius_km(earth_sun, assets.gm_km3_s2[399], assets.gm_km3_s2[10])
    r = object_pos - sun_pos
    v = object_vel - sun_vel
    energy = 0.5 * float(v @ v) - assets.gm_km3_s2[10] / float(np.linalg.norm(r))
    return float(rho_geo), float(hill), energy


def validate_analytic_state_jacobian(
    state: PhysicalState,
    reception_epochs_tai: tuple[Time, ...],
    assets: DynamicsAssets,
    *,
    position_steps_km: tuple[float, ...] = (
        1e2,
        3e2,
        1e3,
        3e3,
        1e4,
        3e4,
        1e5,
        3e5,
        1e6,
        3e6,
        1e7,
        3e7,
        1e8,
        3e8,
    ),
    velocity_steps_km_s: tuple[float, ...] = (
        1e-5,
        3e-5,
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2,
        3e-2,
        1e-1,
        3e-1,
        1.0,
        3.0,
        10.0,
        30.0,
        100.0,
        300.0,
        1e3,
        3e3,
    ),
    tolerance_factor: float = 10.0,
    max_step_seconds: float = 10_800.0,
) -> dict[str, object]:
    """Validate Cartesian STM columns with independent physical step families.

    Stencil states are validation probes of the smooth observation map. They
    deliberately do not pass the production orbit admissibility gates.
    """
    options = {"tolerance_factor": tolerance_factor, "max_step_seconds": max_step_seconds}
    tdb_epochs = tuple(assets.tdb_from_tai(t) for t in reception_epochs_tai)

    def analytic_for(opts: dict[str, float]) -> np.ndarray:
        prop = propagate(state, tdb_epochs, assets, **opts)
        return np.stack(
            [
                predict_observation(
                    prop, tai, assets.observer_state(tai)[0], assets
                ).jacobian_unit_wrt_initial_state
                for tai in reception_epochs_tai
            ]
        ).reshape(-1, 6)

    analytic = analytic_for(options)
    ordinary = analytic_for({})
    integration_delta = float(
        np.linalg.norm(analytic - ordinary, ord=2)
        / max(float(np.linalg.norm(analytic, ord=2)), np.finfo(float).tiny)
    )
    base = np.concatenate((state.position_barycentric_km, state.velocity_barycentric_km_s))
    base_prop = propagate(state, tdb_epochs, assets, with_sensitivity=False, **options)
    base_dirs = [
        predict_observation(base_prop, tai, assets.observer_state(tai)[0], assets).unit_icrs
        for tai in reception_epochs_tai
    ]

    def evaluate(column: int, offset: float) -> tuple[np.ndarray | None, str | None]:
        trial = base.copy()
        trial[column] += offset
        perturbed = PhysicalState(trial[:3], trial[3:], state.epoch_tdb)
        try:
            prop = propagate(perturbed, tdb_epochs, assets, with_sensitivity=False, **options)
            values = []
            for tai, base_dir in zip(reception_epochs_tai, base_dirs, strict=True):
                direction = predict_observation(
                    prop, tai, assets.observer_state(tai)[0], assets
                ).unit_icrs
                if not np.isfinite(direction).all() or float(direction @ base_dir) <= 0.0:
                    return None, "observation_chart_branch_exit"
                values.append(direction)
            result = np.concatenate(values)
            if not np.isfinite(result).all():
                return None, "nonfinite_observation"
            return result, None
        except (SchemaError, IsolationError, ValueError, FloatingPointError) as error:
            return None, f"{type(error).__name__}:{error}"

    column_records: list[dict[str, object]] = []
    selected = np.empty_like(analytic)
    floors: list[float] = []
    all_measured = True
    for column in range(6):
        family = position_steps_km if column < 3 else velocity_steps_km_s
        steps = tuple(float(step) for step in family)
        if len(steps) < 5 or any(not math.isfinite(step) or step <= 0 for step in steps):
            raise SchemaError("cartesian_jacobian_step_family_invalid")
        if any(b <= a for a, b in itertools.pairwise(steps)):
            raise SchemaError("cartesian_jacobian_steps_not_increasing")
        d4: list[np.ndarray | None] = []
        d2: list[np.ndarray | None] = []
        rows: list[dict[str, object]] = [
            {"step": h, "d4": None, "d2": None, "model_valid": False} for h in steps
        ]
        invalid: list[dict[str, object]] = []
        for step_index, h in enumerate(steps):
            sample: dict[float, np.ndarray] = {}
            reason = None
            for multiplier in (-2.0, -1.0, 1.0, 2.0):
                value, failure = evaluate(column, multiplier * h)
                if failure:
                    reason = failure
                    break
                assert value is not None
                sample[multiplier] = value
            if reason is not None:
                d4.append(None)
                d2.append(None)
                invalid.append({"step": h, "reason": reason})
                rows[step_index]["invalid_reason"] = reason
                continue
            fourth = (sample[-2.0] - 8 * sample[-1.0] + 8 * sample[1.0] - sample[2.0]) / (12 * h)
            second = (sample[1.0] - sample[-1.0]) / (2 * h)
            if not np.isfinite(fourth).all() or not np.isfinite(second).all():
                d4.append(None)
                d2.append(None)
                invalid.append({"step": h, "reason": "nonfinite_derivative"})
                rows[step_index]["invalid_reason"] = "nonfinite_derivative"
                continue
            d4.append(fourth)
            d2.append(second)
            ac = analytic[:, column]
            norm = float(np.linalg.norm(ac))
            err4 = float(np.linalg.norm(ac - fourth))
            err2 = float(np.linalg.norm(ac - second))
            rows[step_index].update(
                {
                    "d4": fourth.tolist(),
                    "d2": second.tolist(),
                    "absolute_l2_error_d4": err4,
                    "absolute_l2_error_d2": err2,
                    "relative_column_error_d4": err4 / norm if norm > 1e-20 else None,
                    "relative_column_error_d2": err2 / norm if norm > 1e-20 else None,
                    "analytic_column_l2": norm,
                    "model_valid": True,
                }
            )
        d4_self = [
            None if a is None or b is None else float(np.linalg.norm(a - b))
            for a, b in itertools.pairwise(d4)
        ]
        d2_self = [
            None if a is None or b is None else float(np.linalg.norm(a - b))
            for a, b in itertools.pairwise(d2)
        ]
        for i, row in enumerate(rows):
            row["adjacent_d4_self_difference_to_next"] = d4_self[i] if i < len(d4_self) else None
            row["adjacent_d2_self_difference_to_next"] = d2_self[i] if i < len(d2_self) else None
        valid = [i for i, v in enumerate(d4) if v is not None]
        if len(valid) < 5:
            all_measured = False
            column_records.append(
                {
                    "column_index": column,
                    "status": "oracle_unresolved",
                    "sweep": rows,
                    "invalid_points": invalid,
                }
            )
            continue
        errors = [float(np.linalg.norm(analytic[:, column] - d4[i])) for i in valid]
        best_local = int(np.argmin(errors))
        best = valid[best_local]
        left_pairs = [
            (valid[i], valid[i + 1]) for i in range(best_local) if valid[i + 1] == valid[i] + 1
        ]
        right_pairs = [
            (valid[i], valid[i + 1])
            for i in range(best_local, len(valid) - 1)
            if valid[i + 1] == valid[i] + 1
        ]

        def pair_slope(
            seq: list[np.ndarray | None],
            pair: tuple[int, int],
            step_values: tuple[float, ...],
            column_index: int,
        ) -> float | None:
            i, j = pair
            a, b = seq[i], seq[j]
            if a is None or b is None:
                return None
            ea = float(np.linalg.norm(analytic[:, column_index] - a))
            eb = float(np.linalg.norm(analytic[:, column_index] - b))
            return (
                math.log(eb / ea) / math.log(step_values[j] / step_values[i])
                if min(ea, eb) > 0
                else None
            )

        d4_left = [
            v for pair in left_pairs if (v := pair_slope(d4, pair, steps, column)) is not None
        ]
        d4_right = [
            v for pair in right_pairs if (v := pair_slope(d4, pair, steps, column)) is not None
        ]
        d2_right = [
            v for pair in right_pairs if (v := pair_slope(d2, pair, steps, column)) is not None
        ]
        roundoff = any(v < -0.5 for v in d4_left)
        d4_growth = any(2.5 <= v <= 5.5 for v in d4_right)
        d2_growth = any(1.0 <= v <= 3.5 for v in d2_right)
        self_min = min((v for v in d4_self if v is not None), default=math.inf)
        self_small = any(v is not None and v > self_min for v in d4_self[:best])
        self_large = any(v is not None and v > self_min for v in d4_self[best:])
        resolved = (
            best not in (valid[0], valid[-1])
            and roundoff
            and d4_growth
            and d2_growth
            and self_small
            and self_large
        )
        all_measured &= resolved
        ac = analytic[:, column]
        anorm = float(np.linalg.norm(ac))
        err = errors[best_local]
        neighbor_errors = [
            float(np.linalg.norm(ac - d4[i]))
            for i in (best - 1, best + 1)
            if 0 <= i < len(d4) and d4[i] is not None
        ]
        col_floor = (
            err
            + max((abs(v - err) for v in neighbor_errors), default=err)
            + integration_delta * anorm
        )
        floors.append(col_floor)
        selected[:, column] = d4[best]
        column_records.append(
            {
                "column_index": column,
                "coordinate": ("x", "y", "z", "vx", "vy", "vz")[column],
                "step_unit": "km" if column < 3 else "km/s",
                "status": "measured" if resolved else "oracle_unresolved",
                "step_family": list(steps),
                "best_step": steps[best],
                "absolute_l2_error_at_minimum": err,
                "relative_column_error_at_minimum": err / anorm if anorm > 1e-20 else None,
                "analytic_column_l2": anorm,
                "deltaJ_absolute_l2_diagnostic": col_floor,
                "roundoff_branch_observed": roundoff,
                "fourth_order_truncation_observed": d4_growth,
                "second_order_truncation_observed": d2_growth,
                "self_convergence_both_sides": self_small and self_large,
                "d4_self_differences": d4_self,
                "d2_self_differences": d2_self,
                "d4_roundoff_slopes": d4_left,
                "d4_truncation_slopes": d4_right,
                "d2_truncation_slopes": d2_right,
                "sweep": rows,
                "invalid_points": invalid,
            }
        )
    spectral = float(
        np.linalg.norm(analytic - selected, ord=2)
        / max(float(np.linalg.norm(analytic, ord=2)), np.finfo(float).tiny)
    )
    if not all_measured:
        return {
            "status": "oracle_unresolved",
            "columns": column_records,
            "assembled_column_matrix_relative_error_diagnostic": spectral,
            "ordinary_to_tight_integration_delta": integration_delta,
            "rank_floor_frozen": False,
        }
    floor = (
        float(np.linalg.norm(analytic - selected, ord=2))
        + float(np.linalg.norm(floors))
        + integration_delta * float(np.linalg.norm(analytic, ord=2))
    ) / max(float(np.linalg.norm(analytic, ord=2)), np.finfo(float).tiny)
    return {
        "status": "measured",
        "columns": column_records,
        "assembled_column_matrix_relative_error_diagnostic": spectral,
        "relative_spectral_error_floor": floor,
        "rank_cutoff_minimum_factor": 1000.0,
        "rank_cutoff_minimum": 1000.0 * floor,
        "ordinary_to_tight_integration_delta": integration_delta,
        "rank_floor_frozen": True,
    }


def validate_stage1_refit_jacobian(
    batch: AstrometryBatch,
    seed: PhysicalState,
    assets: DynamicsAssets,
    *,
    scaled_steps: tuple[float, ...] = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4),
    tolerance_factor: float = 10.0,
    max_step_seconds: float = 10_800.0,
) -> dict[str, object]:
    """Validate the full seeded-stage parameter chain against finite differences."""
    if len(batch.original_exposure_ids) != 4:
        raise SchemaError("stage1_original_exposure_identity_required")
    raw_covariance = np.asarray(batch.covariance_arcsec2, dtype=np.float64)
    if raw_covariance.shape == (len(batch.tai_epochs), 2, len(batch.tai_epochs), 2):
        raw_covariance = raw_covariance.reshape(
            2 * len(batch.tai_epochs), 2 * len(batch.tai_epochs)
        )
    raw_ids = np.asarray(batch.exposure_ids, dtype=object)
    original_indices = np.asarray(
        [int(np.flatnonzero(raw_ids == name)[0]) for name in batch.original_exposure_ids],
        dtype=int,
    )
    original_coordinates = np.ravel(
        np.column_stack((2 * original_indices, 2 * original_indices + 1))
    )
    original = AstrometryBatch(
        tai_epochs=tuple(np.asarray(batch.tai_epochs, dtype=object)[original_indices]),
        ra_rad=np.asarray(batch.ra_rad)[original_indices],
        dec_rad=np.asarray(batch.dec_rad)[original_indices],
        covariance_arcsec2=raw_covariance[np.ix_(original_coordinates, original_coordinates)],
        exposure_ids=tuple(batch.exposure_ids[index] for index in original_indices),
        parent_sha256=batch.parent_sha256,
        astrometric_convention=batch.astrometric_convention,
        original_exposure_ids=batch.original_exposure_ids,
    )
    attributable = build_attributable(original, assets)
    parameters = _chart_seed_parameters(seed, attributable, assets)
    scales = np.asarray(
        [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0]
    )
    ra, dec, covariance, order = _validate_batch(batch)
    sorted_epochs = tuple(np.asarray(batch.tai_epochs, dtype=object)[order])
    obs_dirs, obs_east, obs_north = _observation_bases(ra, dec)
    obs = (sorted_epochs, obs_dirs, obs_east, obs_north, np.linalg.cholesky(covariance))
    options = {"tolerance_factor": tolerance_factor, "max_step_seconds": max_step_seconds}
    baseline = _evaluate_stage1_parameters(batch, attributable, parameters, assets, obs, options)
    analytic = baseline[1] * scales[None, :]
    ordinary = _evaluate_stage1_parameters(batch, attributable, parameters, assets, obs)
    ordinary_jacobian = ordinary[1] * scales[None, :]
    integration_delta = float(
        np.linalg.norm(analytic - ordinary_jacobian, ord=2)
        / max(np.linalg.norm(analytic, ord=2), np.finfo(float).tiny)
    )
    lower_bounds = np.full(6, -math.inf, dtype=np.float64)
    upper_bounds = np.full(6, math.inf, dtype=np.float64)
    lower_bounds[4] = math.log(0.01)
    upper_bounds[4] = math.log(50.0)
    lower_bounds[5] = -80.0
    upper_bounds[5] = 80.0
    sweep: list[dict[str, object]] = []
    numeric_columns: list[list[np.ndarray]] = [[] for _ in range(6)]
    second_order_checks: list[list[float]] = [[] for _ in range(6)]
    second_order_errors: list[float] = []
    for step in scaled_steps:
        numeric = np.empty_like(analytic)
        second_numeric = np.empty_like(analytic)
        difference_schemes: list[str] = []
        for column in range(6):
            h = step * scales[column]
            can_center = (
                parameters[column] - 2 * h >= lower_bounds[column]
                and parameters[column] + 2 * h <= upper_bounds[column]
            )
            direction = 1.0 if parameters[column] + 4 * h <= upper_bounds[column] else -1.0
            if not can_center and (
                parameters[column] + direction * 4 * h > upper_bounds[column]
                or parameters[column] + direction * 4 * h < lower_bounds[column]
            ):
                direction = -direction
            values = []
            for multiple in (-2, -1, 1, 2) if can_center else (0, 1, 2, 3, 4):
                delta = np.zeros(6)
                delta[column] = (multiple if can_center else direction * multiple) * h
                perturbed_parameters = parameters + delta
                if np.any(perturbed_parameters < lower_bounds) or np.any(
                    perturbed_parameters > upper_bounds
                ):
                    raise SchemaError("stage1_jacobian_oracle_step_outside_closed_bounds")
                values.append(
                    _evaluate_stage1_parameters(
                        batch,
                        attributable,
                        perturbed_parameters,
                        assets,
                        obs,
                        options,
                        state_only=True,
                    )[0]
                )
            if can_center:
                derivative = (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step)
                second = (values[2] - values[1]) / (2 * step)
                difference_schemes.append("fourth_order_centered")
            else:
                derivative = (
                    direction
                    * (
                        -25 * values[0]
                        + 48 * values[1]
                        - 36 * values[2]
                        + 16 * values[3]
                        - 3 * values[4]
                    )
                    / (12 * step)
                )
                second = direction * (-3 * values[0] + 4 * values[1] - values[2]) / (2 * step)
                difference_schemes.append("fourth_order_one_sided_closed_bound")
            numeric[:, column] = derivative
            second_numeric[:, column] = second
            numeric_columns[column].append(derivative)
            second_order_checks[column].append(float(np.linalg.norm(derivative - second)))
        error = float(
            np.linalg.norm(analytic - numeric, ord=2)
            / max(np.linalg.norm(analytic, ord=2), np.finfo(float).tiny)
        )
        second_error = float(
            np.linalg.norm(analytic - second_numeric, ord=2)
            / max(np.linalg.norm(analytic, ord=2), np.finfo(float).tiny)
        )
        second_order_errors.append(second_error)
        sweep.append(
            {
                "scaled_step": step,
                "relative_spectral_error": error,
                "second_order_relative_spectral_error": second_error,
                "difference_schemes": difference_schemes,
            }
        )
    errors = [float(row["relative_spectral_error"]) for row in sweep]
    best_index = int(np.argmin(errors))
    ascending = sorted(sweep, key=lambda row: float(row["scaled_step"]))

    def sweep_slopes(key: str) -> list[float]:
        slopes = []
        for left, right in itertools.pairwise(ascending):
            h_left, h_right = float(left["scaled_step"]), float(right["scaled_step"])
            e_left, e_right = float(left[key]), float(right[key])
            if e_left > 0.0 and e_right > 0.0 and h_right > h_left:
                slopes.append(math.log(e_right / e_left) / math.log(h_right / h_left))
        return slopes

    fourth_order_slopes = sweep_slopes("relative_spectral_error")
    second_order_slopes = sweep_slopes("second_order_relative_spectral_error")
    expected_fourth_order = any(2.5 <= slope <= 5.5 for slope in fourth_order_slopes)
    expected_second_order = any(1.0 <= slope <= 3.5 for slope in second_order_slopes)
    if best_index in (0, len(errors) - 1) or not (
        errors[best_index - 1] > errors[best_index] and errors[best_index + 1] > errors[best_index]
    ):
        return {
            "status": "oracle_unresolved",
            "sweep": sweep,
            "fourth_order_truncation_slopes": fourth_order_slopes,
            "second_order_truncation_slopes": second_order_slopes,
            "expected_fourth_order_observed": expected_fourth_order,
            "expected_second_order_observed": expected_second_order,
            "second_order_crosscheck_l2": second_order_checks,
            "ordinary_to_tight_integration_delta": integration_delta,
        }
    adjacent = [
        errors[index] for index in (best_index - 1, best_index + 1) if 0 <= index < len(errors)
    ]
    finite_difference_margin = (
        min(abs(value - errors[best_index]) for value in adjacent)
        if adjacent
        else errors[best_index]
    )
    column_bounds = []
    for column in range(6):
        sequence = numeric_columns[column]
        selected = sequence[best_index]
        column_error = float(np.linalg.norm(analytic[:, column] - selected))
        neighbors = [
            float(np.linalg.norm(analytic[:, column] - sequence[i]))
            for i in (best_index - 1, best_index + 1)
        ]
        column_bounds.append(
            column_error
            + max(abs(v - column_error) for v in neighbors)
            + integration_delta * float(np.linalg.norm(analytic[:, column]))
        )
    floor = errors[best_index] + finite_difference_margin + integration_delta
    return {
        "status": (
            "measured" if expected_fourth_order and expected_second_order else "oracle_unresolved"
        ),
        "relative_spectral_error_floor": floor,
        "rank_cutoff_minimum": 1000.0 * floor,
        "minimum_fd_discrepancy": errors[best_index],
        "finite_difference_step_margin": finite_difference_margin,
        "fourth_order_truncation_slopes": fourth_order_slopes,
        "second_order_truncation_slopes": second_order_slopes,
        "expected_fourth_order_observed": expected_fourth_order,
        "expected_second_order_observed": expected_second_order,
        "interior_minimum_index": best_index,
        "interior_plateau_width_within_2x_minimum": sum(
            value <= 2.0 * errors[best_index] for value in errors
        ),
        "ordinary_to_tight_integration_delta": integration_delta,
        "analytic_jacobian_column_l2": np.linalg.norm(analytic, axis=0).tolist(),
        "baseline_residual_l2": float(np.linalg.norm(baseline[0])),
        "sweep": sweep,
        "deltaJ_j_absolute_l2": column_bounds,
        "second_order_crosscheck_l2": second_order_checks,
    }


def initial_mode_state_covariance(
    attributable: Attributable,
    parameters: np.ndarray,
    range_au: float,
    range_rate_km_s: float,
    covariance_parameters: np.ndarray,
    assets: DynamicsAssets,
) -> tuple[PhysicalState, np.ndarray]:
    """Map a fixed-range four-parameter covariance to Cartesian state."""
    state, jacobian = chart_state_and_jacobian(
        attributable, parameters, range_au, range_rate_km_s, assets
    )
    covariance = np.asarray(covariance_parameters, dtype=np.float64)
    if covariance.shape != (4, 4) or not np.isfinite(covariance).all():
        raise SchemaError("initial_mode_covariance_invalid")
    result = jacobian @ covariance @ jacobian.T
    return state, (result + result.T) / 2.0


def stage1_mode_state_covariance(
    attributable: Attributable,
    parameters: np.ndarray,
    covariance_parameters: np.ndarray,
    assets: DynamicsAssets,
) -> tuple[PhysicalState, np.ndarray]:
    """Map the full Stage-I covariance to one fixed Cartesian epoch."""
    state, jacobian, epoch_derivative = _state_from_stage1_parameters(
        attributable, parameters, assets
    )
    jacobian -= np.outer(_physical_derivative(state, assets), epoch_derivative)
    covariance = np.asarray(covariance_parameters, dtype=np.float64)
    if covariance.shape != (6, 6) or not np.isfinite(covariance).all():
        raise SchemaError("stage1_mode_covariance_invalid")
    result = jacobian @ covariance @ jacobian.T
    return state, (result + result.T) / 2.0


def propagate_sigma_point_envelope(
    state: PhysicalState,
    covariance_state: np.ndarray,
    epochs_tai: tuple[Time, ...],
    assets: DynamicsAssets,
    *,
    numerical_tolerance_arcsec: float = 0.01,
) -> PredictionEnvelopeWork:
    """Measure nonlinear 13-point prediction spread without claiming continuum coverage."""
    covariance = np.asarray(covariance_state, dtype=np.float64)
    if (
        covariance.shape != (6, 6)
        or not np.isfinite(covariance).all()
        or not epochs_tai
        or any(epoch.scale != "tai" or not epoch.isscalar for epoch in epochs_tai)
        or not math.isfinite(numerical_tolerance_arcsec)
        or numerical_tolerance_arcsec <= 0
    ):
        raise SchemaError("prediction_envelope_input_invalid")
    covariance = (covariance + covariance.T) / 2.0
    try:
        root = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise SchemaError("prediction_envelope_covariance_not_positive_definite") from error
    offsets = [np.zeros(6)]
    for column in range(6):
        offsets.extend((3.0 * root[:, column], -3.0 * root[:, column]))
    offsets_array = np.asarray(offsets)
    central_propagation = propagate(
        state, tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai), assets
    )
    central_predictions: list[ObservationPrediction] = []
    observer_positions: list[np.ndarray] = []
    for epoch in epochs_tai:
        observer, _, _ = assets.observer_state(epoch)
        observer_positions.append(observer)
        central_predictions.append(
            predict_observation(central_propagation, epoch, observer, assets)
        )
    sigma_directions_by_epoch: list[list[np.ndarray]] = []
    envelope_trajectory_data: list[tuple] = []
    rhs_calls = central_propagation.rhs_calls
    integrations = central_propagation.integration_count
    light_iterations = sum(item.light_time_iterations for item in central_predictions)
    # The twelve nonlinear sigma trajectories need positions only. Integrate
    # them together with the production fixed-step DOP853 kernel; keep the
    # central mode on the scalar sensitivity path above for linear covariance.
    from indoria.phase06.batched import integrate_batched

    sigma_positions = state.position_barycentric_km[None, :] + offsets_array[1:, :3]
    sigma_velocities = state.velocity_barycentric_km_s[None, :] + offsets_array[1:, 3:]
    sigma_epochs = tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai)
    reception_offsets = np.asarray(
        [(epoch - state.epoch_tdb).to_value(u.s) for epoch in sigma_epochs], dtype=np.float64
    )
    sigma_span = float(np.max(np.abs(reception_offsets), initial=0.0))
    # Each sigma trajectory receives its own certified light-time margin; the
    # global SPK cache remains separately validated over the complete domain.
    range_bound = (
        np.linalg.norm(sigma_positions, axis=1)
        + np.linalg.norm(sigma_velocities, axis=1) * sigma_span
        + 2.0 * AU_KM
    )
    light_guard = range_bound / C_KM_S + 120.0
    lower = reception_offsets.min() - light_guard
    upper = np.full(12, float(reception_offsets.max() + 1.0))
    origins = np.full(12, float(state.epoch_tdb.jd1))
    origin_fractions = np.full(12, float(state.epoch_tdb.jd2))
    batched_sigma = integrate_batched(
        sigma_positions,
        sigma_velocities,
        origins,
        origin_fractions,
        None,
        lower,
        upper,
        assets,
    )
    rhs_calls += batched_sigma.rhs_calls
    integrations += sum(
        len(bucket.indices) for bucket in (*batched_sigma.forward, *batched_sigma.backward)
    )
    # Cells which fail the bounded fixed-step schedule use the scalar adaptive
    # state-only reference, preserving every sigma point.
    fallback_set = set(batched_sigma.fallback_indices)
    fallback_props = {}
    for sigma_index in sorted(fallback_set):
        fallback_state = PhysicalState(
            sigma_positions[sigma_index], sigma_velocities[sigma_index], state.epoch_tdb
        )
        fallback_props[sigma_index] = propagate(
            fallback_state, sigma_epochs, assets, with_sensitivity=False
        )
        rhs_calls += fallback_props[sigma_index].rhs_calls
        integrations += fallback_props[sigma_index].integration_count
    for epoch_index, (epoch, observer) in enumerate(
        zip(epochs_tai, observer_positions, strict=True)
    ):
        reception = reception_offsets[epoch_index]
        fallback_mask = np.asarray([index in fallback_set for index in range(12)], dtype=bool)

        def sigma_states_at(
            seconds: np.ndarray, _fallback_mask: np.ndarray = fallback_mask
        ) -> tuple[np.ndarray, np.ndarray]:
            safe_seconds = np.where(_fallback_mask, 0.0, seconds)
            scaled, _ = batched_sigma.sample(safe_seconds, allow_fallback=True)
            positions = scaled[:, :3] * AU_KM
            velocities = scaled[:, 3:6] * 30.0
            for sigma_index in sorted(fallback_set):
                fallback_sample = fallback_props[sigma_index].sample(float(seconds[sigma_index]))
                positions[sigma_index] = fallback_sample[0]
                velocities[sigma_index] = fallback_sample[1]
            return positions, velocities

        def sigma_positions_at(
            seconds: np.ndarray, _fallback_mask: np.ndarray = fallback_mask
        ) -> np.ndarray:
            return sigma_states_at(seconds, _fallback_mask)[0]

        reception_states = sigma_positions_at(np.full(12, reception))
        initial_ranges = np.linalg.norm(reception_states - observer[None, :], axis=1)
        emissions = reception - initial_ranges / C_KM_S
        for iteration in range(1, 13):
            positions = sigma_positions_at(emissions)
            relative = positions - observer[None, :]
            distances = np.linalg.norm(relative, axis=1)
            updated = reception - distances / C_KM_S
            done = np.abs(updated - emissions) <= 1e-6
            light_iterations += iteration
            emissions = updated
            if done.all():
                break
        else:
            raise SchemaError("sigma_light_time_failed_to_converge")
        final_positions, final_velocities = sigma_states_at(emissions)
        directions = final_positions - observer[None, :]
        ranges_sigma = np.linalg.norm(directions, axis=1)
        directions /= ranges_sigma[:, None]
        sigma_directions_by_epoch.append([item for item in directions])
        # Central trajectory at its own emission epoch, then body distances for all 13.
        central_emission = central_predictions[epoch_index].emission_offset_seconds
        central_position, central_velocity, _stm = central_propagation.sample(central_emission)
        all_positions = np.vstack((central_position[None, :], final_positions))
        all_velocities = np.vstack((central_velocity[None, :], final_velocities))
        all_emissions = np.concatenate(([central_emission], emissions))
        body_jd2 = float(state.epoch_tdb.jd2) + all_emissions / SECONDS_PER_DAY
        body_positions = assets.body_positions_packed(
            BODY_FORCE_ORDER,
            np.full(len(all_emissions), float(state.epoch_tdb.jd1)),
            body_jd2,
        )
        body_distance = np.linalg.norm(body_positions - all_positions[:, None, :], axis=2)
        observer_velocity = assets.observer_state(epoch)[1]
        envelope_trajectory_data.append(
            (
                np.linalg.norm(all_velocities, axis=1),
                np.concatenate(([np.linalg.norm(central_position - observer)], ranges_sigma)),
                np.linalg.norm(all_positions - central_position[None, :], axis=1),
                np.linalg.norm(all_velocities - central_velocity[None, :], axis=1),
                body_distance,
                float(np.linalg.norm(observer_velocity)),
            )
        )

    samples: list[PredictionEnvelopeSample] = []
    any_outside = False
    tolerance_rad = numerical_tolerance_arcsec * ARCSEC_RAD
    for index, (epoch, center) in enumerate(zip(epochs_tai, central_predictions, strict=True)):
        _, east, north = _direction_and_basis(center.ra_rad, center.dec_rad)
        jacobian = np.vstack(
            [
                east @ center.jacobian_unit_wrt_initial_state,
                north @ center.jacobian_unit_wrt_initial_state,
            ]
        )
        angular_covariance = jacobian @ covariance @ jacobian.T
        angular_covariance = (angular_covariance + angular_covariance.T) / 2.0
        try:
            inverse = np.linalg.inv(angular_covariance)
        except np.linalg.LinAlgError as error:
            raise SchemaError("prediction_angular_covariance_singular") from error
        maximum_radius = 0.0
        outward_scale = 1.0
        edge_points = 0
        for direction in sigma_directions_by_epoch[index]:
            denominator = float(direction @ center.unit_icrs)
            if denominator <= 0:
                raise SchemaError("sigma_point_outside_local_angular_chart")
            displacement = np.asarray(
                [direction @ east / denominator, direction @ north / denominator]
            )
            norm = float(np.linalg.norm(displacement))
            radius2 = float(displacement @ inverse @ displacement)
            radius = math.sqrt(max(radius2, 0.0))
            maximum_radius = max(maximum_radius, radius)
            boundary = 3.0 * norm / radius if radius > 0 else math.inf
            gap = norm - boundary
            if radius >= 0.99 * 3.0:
                edge_points += 1  # sigma point at (or beyond) the linear 3-sigma edge
            if gap > tolerance_rad:
                any_outside = True
                outward_scale = max(outward_scale, radius / 3.0)
        samples.append(
            PredictionEnvelopeSample(
                epoch_tai=epoch,
                center_ra_rad=center.ra_rad,
                center_dec_rad=center.dec_rad,
                covariance_east_north_rad2=angular_covariance * outward_scale**2,
                maximum_sigma_point_mahalanobis_radius=maximum_radius,
                outward_scale=outward_scale,
                trajectory_speed_km_s=tuple(float(v) for v in envelope_trajectory_data[index][0]),
                trajectory_range_km=tuple(float(v) for v in envelope_trajectory_data[index][1]),
                trajectory_position_offset_km=tuple(
                    float(v) for v in envelope_trajectory_data[index][2]
                ),
                trajectory_velocity_offset_km_s=tuple(
                    float(v) for v in envelope_trajectory_data[index][3]
                ),
                trajectory_body_distance_km=envelope_trajectory_data[index][4],
                observer_speed_km_s=envelope_trajectory_data[index][5],
                sigma_point_edge_occupancy=edge_points / len(sigma_directions_by_epoch[index]),
                sigma_point_failed_count=0,
            )
        )
    return PredictionEnvelopeWork(
        samples=tuple(samples),
        status="nonlinear_sigma_points_require_outward_expansion"
        if any_outside
        else "linear_ellipse_contains_sigma_points",
        rhs_calls=rhs_calls,
        integrations=integrations,
        light_time_iterations=light_iterations,
        sigma_point_count=len(offsets_array),
        containment_claim="deterministic 13-point check only; continuous and intersample containment still require a certified bound",
    )
