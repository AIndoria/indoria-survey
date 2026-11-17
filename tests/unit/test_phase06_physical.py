from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

import indoria.phase06.batched_fit as batched_fit_module
import indoria.phase06.physical as physical_module
from indoria.phase06.batched import coefficient_identity, integrate_batched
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
    validate_i41_site_erfa,
    validate_testpo,
)
from indoria.phase06.physical import (
    AstrometryBatch,
    Attributable,
    PhysicalState,
    _chart_seed_parameters,
    _direction_and_basis,
    _lm_solve,
    _project_stage1_scaled,
    _projected_stage1_gradient,
    _stage1_physical_from_scaled,
    _stage1_scaled_bounds,
    build_attributable,
    chart_state_and_jacobian,
    fit_initial_range_cell,
    fit_stage1_seed,
    predict_observation,
    propagate,
    propagate_sigma_point_envelope,
    seed_state,
    validate_analytic_state_jacobian,
    validate_stage1_refit_jacobian,
)

ROOT = Path(__file__).parents[2]
ASSET_MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"


@pytest.fixture(scope="module")
def dynamics():
    if not ASSET_MANIFEST.is_file():
        pytest.skip("private pinned Phase-06 reference assets are not installed")
    return open_dynamics_assets(ASSET_MANIFEST, ROOT)


def _synthetic_state(dynamics, tai: Time, radius_au: float = 3.2) -> PhysicalState:
    sun_position, sun_velocity = dynamics.body_state(10, dynamics.tdb_from_tai(tai))
    radial = np.asarray([0.82, 0.53, 0.21], dtype=np.float64)
    radial /= np.linalg.norm(radial)
    transverse = np.cross([0.0, 0.0, 1.0], radial)
    transverse /= np.linalg.norm(transverse)
    radius = radius_au * AU_KM
    speed = math.sqrt(dynamics.gm_km3_s2[10] / radius)
    return PhysicalState(
        sun_position + radius * radial,
        sun_velocity + speed * transverse,
        dynamics.tdb_from_tai(tai),
    )


def _synthetic_batch(dynamics, *, with_stage1: bool = False):
    t0 = Time("2026-09-15T00:00:00", scale="tai")
    original_times = tuple(
        t0 + TimeDelta(minutes * 60.0, format="sec") for minutes in (-22.5, -7.5, 7.5, 22.5)
    )
    epochs = original_times + (
        (Time("2026-09-16T00:00:00", scale="tai"), Time("2026-09-16T00:15:00", scale="tai"))
        if with_stage1
        else ()
    )
    state = _synthetic_state(dynamics, t0)
    propagation = propagate(
        state, tuple(dynamics.tdb_from_tai(epoch) for epoch in epochs), dynamics
    )
    ra, dec = [], []
    for epoch in epochs:
        observer, _, _ = dynamics.observer_state(epoch)
        predicted = predict_observation(propagation, epoch, observer, dynamics)
        ra.append(predicted.ra_rad)
        dec.append(predicted.dec_rad)
    names = tuple(f"synthetic-{index}" for index in range(len(epochs)))
    covariance = np.eye(2 * len(epochs), dtype=np.float64) * 0.2**2
    batch = AstrometryBatch(
        tai_epochs=epochs,
        ra_rad=np.asarray(ra),
        dec_rad=np.asarray(dec),
        covariance_arcsec2=covariance,
        exposure_ids=names,
        parent_sha256="0" * 64,
        original_exposure_ids=names[:4],
    )
    return t0, original_times, state, batch


def test_de440s_cached_evaluator_direct_jplephem_and_testpo_parity(dynamics):
    epochs = (
        Time("2026-09-14T00:00:00", scale="tai"),
        Time("2026-09-15T00:00:00", scale="tai"),
        Time("2026-09-16T00:00:00", scale="tai"),
    )
    max_position = 0.0
    max_velocity = 0.0
    for epoch in epochs:
        tdb = dynamics.tdb_from_tai(epoch)
        for body in (1, 2, 4, 5, 6, 7, 8, 10, 301, 399):
            cached = dynamics.body_state(body, tdb)
            direct = dynamics.direct_body_state(body, tdb)
            max_position = max(max_position, float(np.linalg.norm(cached[0] - direct[0])))
            max_velocity = max(max_velocity, float(np.linalg.norm(cached[1] - direct[1])))
    assert max_position <= 1.0  # km units converted below to the approved metre threshold
    assert max_position * 1000.0 <= 1.0
    assert max_velocity * 1000.0 <= 1e-3
    assert (
        validate_testpo(ROOT / "data/reference/phase06-dynamics/raw/testpo.440", dynamics)["status"]
        == "passed"
    )


def test_pinned_i41_site_state_uses_offline_eop_and_erfa_oracle(dynamics):
    epoch = Time("2026-09-15T00:00:00", scale="tai")
    result = validate_i41_site_erfa(epoch, dynamics)
    assert result["position_error_m"] <= 1.0
    assert result["velocity_error_m_s"] <= 1e-3
    topocentric = dynamics.tdb_from_tai(epoch)
    geocentric = epoch.tdb
    assert abs((topocentric - geocentric).to_value("sec")) < 0.01
    assert dynamics.observer_state(epoch)[0].shape == (3,)


def test_packed_body_position_api_matches_cached_and_direct_evaluators(dynamics):
    epochs = tuple(
        dynamics.tdb_from_tai(Time(f"2026-09-{day:02d}T00:00:00", scale="tai"))
        for day in (14, 15, 16)
    )
    first = np.asarray([float(epoch.jd1) for epoch in epochs])
    second = np.asarray([float(epoch.jd2) for epoch in epochs])
    bodies = (10, 1, 2, 399, 301, 4, 5, 6, 7, 8)
    packed = dynamics.body_positions_packed(bodies, first, second)
    assert packed.shape == (3, len(bodies), 3)
    for row, epoch in enumerate(epochs):
        for col, body in enumerate(bodies):
            cached = dynamics.body_state(body, epoch)[0]
            direct = dynamics.direct_body_state(body, epoch)[0]
            assert np.linalg.norm(packed[row, col] - cached) <= 1e-3
            assert np.linalg.norm(packed[row, col] - direct) <= 1e-3


def test_batched_dop853_dense_state_and_reduced_sensitivity_match_scalar(dynamics):
    identity = coefficient_identity()
    assert identity["source"] == "scipy.integrate._ivp.dop853_coefficients"
    assert identity["sha256"] == "b6d7212d9b5faa6eb208d1d4cbeb5bd3b636637ad0757d6a4a8459a251ae1833"
    t0 = Time("2026-09-15T00:00:00", scale="tai")
    origins = tuple(
        dynamics.tdb_from_tai(t0 + TimeDelta(offset, format="sec"))
        for offset in (-120.0, 0.0, 240.0)
    )
    states = tuple(
        _synthetic_state(dynamics, t0 + TimeDelta(offset, format="sec"))
        for offset in (-120.0, 0.0, 240.0)
    )
    targets = np.asarray([-850.0, 0.0, 3600.0])
    low = np.asarray([-1000.0, 0.0, -500.0])
    high = np.asarray([2500.0, 2000.0, 5000.0])
    sensitivities = np.broadcast_to(np.eye(6), (3, 6, 6)).copy()
    batched = integrate_batched(
        np.asarray([state.position_barycentric_km for state in states]),
        np.asarray([state.velocity_barycentric_km_s for state in states]),
        np.asarray([float(epoch.jd1) for epoch in origins]),
        np.asarray([float(epoch.jd2) for epoch in origins]),
        sensitivities,
        low,
        high,
        dynamics,
    )
    assert not batched.fallback_indices
    assert all(not item.failed_indices for item in batched.bucket_history)
    sampled_state, sampled_sensitivity = batched.sample(targets)
    replay = integrate_batched(
        np.asarray([state.position_barycentric_km for state in states]),
        np.asarray([state.velocity_barycentric_km_s for state in states]),
        np.asarray([float(epoch.jd1) for epoch in origins]),
        np.asarray([float(epoch.jd2) for epoch in origins]),
        sensitivities,
        low,
        high,
        dynamics,
    )
    replay_state, replay_sensitivity = replay.sample(targets)
    assert sampled_state.tobytes() == replay_state.tobytes()
    assert sampled_sensitivity.tobytes() == replay_sensitivity.tobytes()
    state_only = integrate_batched(
        np.asarray([state.position_barycentric_km for state in states]),
        np.asarray([state.velocity_barycentric_km_s for state in states]),
        np.asarray([float(epoch.jd1) for epoch in origins]),
        np.asarray([float(epoch.jd2) for epoch in origins]),
        None,
        low,
        high,
        dynamics,
    )
    state_only_values, _ = state_only.sample(targets)
    assert np.max(np.abs(sampled_state - state_only_values)) <= 1e-10
    physical_scale = np.diag([1.0 / AU_KM] * 3 + [1.0 / 30.0] * 3)
    inverse_scale = np.linalg.inv(physical_scale)
    for index, state in enumerate(states):
        scalar = propagate(
            state,
            (state.epoch_tdb + TimeDelta(float(targets[index]), format="sec"),),
            dynamics,
        )
        expected_position, expected_velocity, expected_phi = scalar.sample(float(targets[index]))
        assert np.linalg.norm(sampled_state[index, :3] * AU_KM - expected_position) <= 0.01
        assert np.linalg.norm(sampled_state[index, 3:6] * 30.0 - expected_velocity) <= 1e-7
        expected_scaled = physical_scale @ expected_phi @ inverse_scale
        assert np.linalg.norm(sampled_sensitivity[index] - expected_scaled, ord=2) <= 1e-7


def test_batched_initial_fit_matches_scalar_full_gate_result(dynamics):
    _t0, _original_times, _truth_state, batch = _synthetic_batch(dynamics)
    attributable = build_attributable(batch, dynamics)
    range_au = 3.2
    rates = np.asarray([-1.0, 0.0, 1.0])
    scalar = tuple(
        fit_initial_range_cell(
            batch,
            attributable,
            range_au,
            float(rate),
            dynamics,
            relative_rank_cutoff=1e-12,
        )
        for rate in rates
    )
    batched = fit_initial_range_row(
        batch,
        attributable,
        range_au,
        rates,
        dynamics,
        relative_rank_cutoff=1e-12,
    )
    assert tuple(record.status for record in batched.records) == tuple(
        record.status for record in scalar
    )
    for actual, expected in zip(batched.records, scalar, strict=True):
        if actual.chi2 is not None and expected.chi2 is not None:
            assert actual.chi2 == pytest.approx(expected.chi2, abs=1e-6)
        np.testing.assert_allclose(
            actual.residual_whitened, expected.residual_whitened, rtol=0, atol=1e-6
        )
        if actual.covariance is not None and expected.covariance is not None:
            np.testing.assert_allclose(
                actual.covariance, expected.covariance, rtol=1e-6, atol=1e-12
            )


def test_batched_stage1_refits_use_per_seed_epochs_and_match_scalar(dynamics):
    _t0, _original_times, _truth_state, batch = _synthetic_batch(dynamics, with_stage1=True)
    original_batch = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original_batch, dynamics)
    seeds = (
        seed_state(attributable, 3.1, -0.5, dynamics),
        seed_state(attributable, 3.3, 0.75, dynamics),
    )
    scalar = tuple(
        fit_stage1_seed(batch, seed, dynamics, relative_rank_cutoff=1e-12) for seed in seeds
    )
    batched = fit_stage1_batch(
        batch,
        attributable,
        seeds,
        dynamics,
        relative_rank_cutoff=1e-12,
    )
    assert tuple(record.status for record in batched.records) == tuple(
        record.status for record in scalar
    )
    for actual, expected in zip(batched.records, scalar, strict=True):
        if actual.chi2 is not None and expected.chi2 is not None:
            assert actual.chi2 == pytest.approx(expected.chi2, abs=1e-6)
        np.testing.assert_allclose(
            actual.residual_whitened, expected.residual_whitened, rtol=0, atol=1e-6
        )
        if actual.covariance is not None and expected.covariance is not None:
            np.testing.assert_allclose(
                actual.covariance, expected.covariance, rtol=1e-6, atol=1e-12
            )


def test_scalar_fallback_reorders_prepared_observations_for_both_fit_modes(dynamics, monkeypatch):
    _t0, _original_times, _truth_state, original = _synthetic_batch(dynamics)
    attributable = build_attributable(original, dynamics)
    state = seed_state(attributable, 3.2, 0.0, dynamics)
    ra, dec, covariance, order = batched_fit_module._validate_batch(original)
    directions, east, north, chol, epochs = batched_fit_module._whitened_measurements(
        original, ra, dec, covariance, order
    )
    observed = (directions, east, north, chol, epochs)
    captured = []

    class ForcedFallback:
        def __init__(self):
            self.fallback_indices = (0,)
            self.refinement_counts = {}
            self.rhs_calls = 0
            self.forward = ()
            self.backward = ()
            self.selected_factors = np.ones(1, dtype=np.int64)

        @staticmethod
        def sample(seconds, *, allow_fallback=False):
            assert allow_fallback
            width = np.asarray(seconds).shape[0]
            return np.full((width, 6), np.nan), np.full((width, 6, 6), np.nan)

    monkeypatch.setattr(
        batched_fit_module, "integrate_batched", lambda *args, **kwargs: ForcedFallback()
    )

    def initial_fallback(
        _batch, _attributable, _parameters, _range, _rate, _assets, obs, *, state_only=False
    ):
        captured.append(obs)
        return (
            np.zeros(8),
            np.zeros((8, 4)),
            state,
            np.zeros(8),
            0,
            0,
            0,
        )

    monkeypatch.setattr(batched_fit_module, "_evaluate_initial_parameters", initial_fallback)
    initial_batch = SimpleNamespace(
        _phase06_fallback_parameters={0: attributable.chart_parameters},
        _phase06_ranges=np.asarray([3.2]),
        _phase06_rates=np.asarray([0.0]),
        _phase06_parameter_scale=np.ones(4),
        _phase06_attributable=attributable,
    )
    batched_fit_module._predict_batch(
        initial_batch,
        original.tai_epochs,
        [state],
        np.zeros((1, 6, 4)),
        dynamics,
        observed,
    )
    assert len(captured) == 1
    assert tuple(item.scale for item in captured[0][0]) == ("tai",) * 4
    assert captured[0][1].shape == (4, 3)

    captured.clear()

    def stage1_fallback(_batch, _attributable, _parameters, _assets, obs, *, state_only=False):
        captured.append(obs)
        return (
            np.zeros(8),
            np.zeros((8, 6)),
            state,
            np.zeros(8),
            0,
            0,
            0,
        )

    monkeypatch.setattr(batched_fit_module, "_evaluate_stage1_parameters", stage1_fallback)
    stage1_batch = SimpleNamespace(
        _phase06_fallback_parameters={0: np.zeros(6)},
        _phase06_parameter_scale=np.ones(6),
        _phase06_attributable=attributable,
        _phase06_is_stage1=True,
    )
    batched_fit_module._predict_batch(
        stage1_batch,
        original.tai_epochs,
        [state],
        np.zeros((1, 6, 6)),
        dynamics,
        observed,
    )
    assert len(captured) == 1
    assert tuple(item.scale for item in captured[0][0]) == ("tai",) * 4
    assert captured[0][1].shape == (4, 3)


def test_batched_state_only_sigma_envelope_matches_scalar_oracle(dynamics):
    t0 = Time("2026-09-15T00:00:00", scale="tai")
    state = _synthetic_state(dynamics, t0)
    covariance = np.diag([1e4, 1e4, 1e4, 1e-4, 1e-4, 1e-4])
    epochs = tuple(t0 + TimeDelta(seconds, format="sec") for seconds in (-3600.0, 0.0, 3600.0))
    actual = propagate_sigma_point_envelope(state, covariance, epochs, dynamics)
    offsets = [np.zeros(6)]
    root = np.linalg.cholesky(covariance)
    for column in range(6):
        offsets.extend((3.0 * root[:, column], -3.0 * root[:, column]))
    sigma_states = [
        PhysicalState(
            state.position_barycentric_km + offset[:3],
            state.velocity_barycentric_km_s + offset[3:],
            state.epoch_tdb,
        )
        for offset in offsets[1:]
    ]
    central = propagate(state, tuple(dynamics.tdb_from_tai(epoch) for epoch in epochs), dynamics)
    scalar = [
        propagate(
            sigma_state,
            tuple(dynamics.tdb_from_tai(epoch) for epoch in epochs),
            dynamics,
            with_sensitivity=False,
        )
        for sigma_state in sigma_states
    ]
    for sample_index, epoch in enumerate(epochs):
        observer, _, _ = dynamics.observer_state(epoch)
        center = predict_observation(central, epoch, observer, dynamics)
        _, east_basis, north_basis = _direction_and_basis(center.ra_rad, center.dec_rad)
        jacobian = np.vstack(
            [
                east_basis @ center.jacobian_unit_wrt_initial_state,
                north_basis @ center.jacobian_unit_wrt_initial_state,
            ]
        )
        angular_covariance = jacobian @ covariance @ jacobian.T
        inverse = np.linalg.inv(angular_covariance)
        maximum_radius = 0.0
        outward_scale = 1.0
        for propagation in scalar:
            prediction = predict_observation(propagation, epoch, observer, dynamics)
            denominator = float(prediction.unit_icrs @ center.unit_icrs)
            displacement = np.asarray(
                [
                    prediction.unit_icrs @ east_basis / denominator,
                    prediction.unit_icrs @ north_basis / denominator,
                ]
            )
            radius = math.sqrt(max(float(displacement @ inverse @ displacement), 0.0))
            maximum_radius = max(maximum_radius, radius)
            norm = float(np.linalg.norm(displacement))
            boundary = 3.0 * norm / radius if radius > 0.0 else math.inf
            if norm - boundary > 0.01 * (math.pi / (180.0 * 3600.0)):
                outward_scale = max(outward_scale, radius / 3.0)
        assert actual.samples[sample_index].maximum_sigma_point_mahalanobis_radius == pytest.approx(
            maximum_radius, rel=2e-8, abs=2e-8
        )
        np.testing.assert_allclose(
            actual.samples[sample_index].covariance_east_north_rad2,
            angular_covariance * outward_scale**2,
            rtol=2e-8,
            atol=1e-28,
        )


def test_initial_fit_numerical_floor_accepts_only_ambiguity_bounded_trial():
    state = PhysicalState(
        np.asarray([1.0, 2.0, 3.0]), np.asarray([0.1, 0.2, 0.3]), Time("2026-09-15", scale="tdb")
    )

    def bounded_evaluation(parameters):
        if parameters[0] == 0.0:
            jacobian = np.asarray([[1.0]])
        else:
            jacobian = np.asarray([[1e-8]])
        return np.asarray([1.0]), jacobian, state, np.asarray([0.0])

    result = _lm_solve(
        bounded_evaluation,
        1,
        numerical_floor_delta_r=1e-3,
        numerical_floor_objective_margin=0.0,
        relative_rank_cutoff=1e-12,
    )
    parameters, residual, attempted, accepted, convergence = result
    assert convergence == "converged_numerical_floor"
    assert parameters[0] != 0.0
    assert residual[0][0] == 1.0
    assert attempted == accepted == 1

    def unbounded_evaluation(parameters):
        if parameters[0] == 0.0:
            residual_value = 1.0
            jacobian = 1.0
        else:
            residual_value = 1.1
            jacobian = 1e-8
        return np.asarray([residual_value]), np.asarray([[jacobian]]), state, np.asarray([0.0])

    _, _, failed_attempts, failed_accepts, failed = _lm_solve(
        unbounded_evaluation,
        1,
        numerical_floor_delta_r=1e-3,
        numerical_floor_objective_margin=0.0,
        relative_rank_cutoff=1e-12,
    )
    assert failed == "no_accepted_step"
    assert failed_attempts == 25
    assert failed_accepts == 0


def test_attributable_handles_ra_wrap_and_full_covariance(dynamics):
    t0 = Time("2026-09-15T00:00:00", scale="tai")
    epochs = tuple(t0 + TimeDelta(seconds, format="sec") for seconds in (0, 300, 600, 900))
    ra = np.deg2rad(np.asarray([359.9998, 359.9999, 0.0001, 0.0002]))
    dec = np.deg2rad(np.asarray([2.0, 2.00002, 2.00004, 2.00006]))
    covariance = np.eye(8) * 0.15**2
    covariance[0, 2] = covariance[2, 0] = 0.002
    batch = AstrometryBatch(
        epochs,
        ra,
        dec,
        covariance,
        tuple(f"ra-wrap-{index}" for index in range(4)),
        "1" * 64,
    )
    attributable = build_attributable(batch, dynamics)
    assert attributable.chart_center_icrs[0] > 0.99
    assert abs(attributable.chart_center_icrs[1]) < 1e-5
    assert attributable.covariance_rank == 4
    assert np.linalg.eigvalsh(attributable.covariance_chart).min() > 0.0
    assert np.linalg.norm(attributable.u_icrs) == pytest.approx(1.0)


def test_attributable_remains_finite_near_icrs_pole(dynamics):
    t0 = Time("2026-09-15T00:00:00", scale="tai")
    epochs = tuple(
        t0 + TimeDelta(float(value), format="sec") for value in (-1350.0, -450.0, 450.0, 1350.0)
    )
    batch = AstrometryBatch(
        tai_epochs=epochs,
        ra_rad=np.deg2rad(np.asarray([359.9, 359.98, 0.02, 0.1])),
        dec_rad=np.deg2rad(np.asarray([89.99990, 89.99995, 89.99999, 89.99997])),
        covariance_arcsec2=np.eye(8, dtype=np.float64) * 0.2**2,
        exposure_ids=tuple(f"pole-{index}" for index in range(4)),
        parent_sha256="1" * 64,
    )
    attributable = build_attributable(batch, dynamics)
    assert np.isfinite(attributable.chart_center_icrs).all()
    assert np.isfinite(attributable.chart_parameters).all()
    assert np.linalg.norm(attributable.u_icrs) == pytest.approx(1.0, abs=1e-14)
    assert attributable.covariance_rank == 4


def test_retarded_seed_mapping_round_trip(dynamics):
    tai = Time("2026-09-15T00:00:00", scale="tai")
    tdb = dynamics.tdb_from_tai(tai)
    observer, observer_velocity, _ = dynamics.observer_state(tai)
    direction, east, north = _direction_and_basis(1.1, -0.2)
    rho = 2.4 * AU_KM
    radial_rate = 12.5
    tangent_rate = -3.0e-8 * east + 1.2e-8 * north
    denominator = 1.0 - radial_rate / C_KM_S
    state = PhysicalState(
        observer + rho * direction,
        (observer_velocity + radial_rate * direction + rho * tangent_rate) / denominator,
        tdb - TimeDelta(rho / C_KM_S, format="sec"),
    )
    attributable = Attributable(
        t0_tai=tai,
        t0_tdb=tdb,
        chart_center_icrs=direction,
        east_icrs=east,
        north_icrs=north,
        u_icrs=direction,
        udot_icrs_s=tangent_rate,
        chart_parameters=np.asarray([0.0, 0.0, tangent_rate @ east, tangent_rate @ north]),
        covariance_chart=np.eye(4),
        fit_residual_chart_rad=np.zeros((4, 2)),
        covariance_rank=4,
    )
    mapped = seed_state(attributable, 2.4, radial_rate, dynamics)
    assert np.linalg.norm(mapped.position_barycentric_km - state.position_barycentric_km) < 1e-6
    assert (
        np.linalg.norm(mapped.velocity_barycentric_km_s - state.velocity_barycentric_km_s) < 1e-10
    )
    recovered = _chart_seed_parameters(mapped, attributable, dynamics)
    assert math.exp(recovered[4]) == pytest.approx(2.4, abs=1e-10)
    assert recovered[5] == pytest.approx(radial_rate, abs=1e-8)
    remapped, _ = chart_state_and_jacobian(
        attributable, recovered[:4], math.exp(recovered[4]), recovered[5], dynamics
    )
    assert np.linalg.norm(remapped.position_barycentric_km - state.position_barycentric_km) < 1e-6


def _stumpff(z: float) -> tuple[float, float]:
    if abs(z) < 1e-7:
        return (
            0.5 - z / 24.0 + z**2 / 720.0 - z**3 / 40320.0,
            1.0 / 6.0 - z / 120.0 + z**2 / 5040.0 - z**3 / 362880.0,
        )
    if z > 0:
        root = math.sqrt(z)
        return (1.0 - math.cos(root)) / z, (root - math.sin(root)) / root**3
    root = math.sqrt(-z)
    return (math.cosh(root) - 1.0) / -z, (math.sinh(root) - root) / root**3


def _universal_two_body(position, velocity, mu: float, seconds: float):
    r0 = float(np.linalg.norm(position))
    speed2 = float(velocity @ velocity)
    radial0 = float(position @ velocity) / r0
    alpha = 2.0 / r0 - speed2 / mu
    chi = (
        math.sqrt(mu) * abs(alpha) * seconds if abs(alpha) > 1e-10 else math.sqrt(mu) * seconds / r0
    )
    for _ in range(50):
        z = alpha * chi**2
        c, s = _stumpff(z)
        f = (
            r0 * radial0 / math.sqrt(mu) * chi**2 * c
            + (1.0 - alpha * r0) * chi**3 * s
            + r0 * chi
            - math.sqrt(mu) * seconds
        )
        derivative = (
            r0 * radial0 / math.sqrt(mu) * chi * (1.0 - z * s)
            + (1.0 - alpha * r0) * chi**2 * c
            + r0
        )
        step = f / derivative
        chi -= step
        if abs(step) <= 1e-12 * max(1.0, abs(chi)):
            break
    else:
        raise AssertionError("universal-variable reference did not converge")
    z = alpha * chi**2
    c, s = _stumpff(z)
    f_lagrange = 1.0 - chi**2 / r0 * c
    g_lagrange = seconds - chi**3 / math.sqrt(mu) * s
    result_position = f_lagrange * position + g_lagrange * velocity
    r = float(np.linalg.norm(result_position))
    fdot = math.sqrt(mu) / (r * r0) * (alpha * chi**3 * s - chi)
    gdot = 1.0 - chi**2 / r * c
    result_velocity = fdot * position + gdot * velocity
    return result_position, result_velocity


def test_production_sun_only_path_matches_universal_kepler_reference(dynamics):
    epoch = Time("2026-09-15T00:00:00", scale="tai")
    tdb = dynamics.tdb_from_tai(epoch)
    position = np.asarray([1.3 * AU_KM, 0.2 * AU_KM, 0.1 * AU_KM])
    velocity = np.asarray([-4.0, 27.0, 2.5])
    state = PhysicalState(position, velocity, tdb)
    for seconds in (-86_400.0, -3600.0, 3600.0, 86_400.0):
        propagated = propagate(
            state,
            (tdb + TimeDelta(seconds, format="sec"),),
            dynamics,
            perturbations=False,
            fixed_sun_test_only=True,
        )
        actual_position, actual_velocity, _ = propagated.sample(seconds)
        expected_position, expected_velocity = _universal_two_body(
            position, velocity, dynamics.gm_km3_s2[10], seconds
        )
        assert np.linalg.norm(actual_position - expected_position) < 0.01
        assert np.linalg.norm(actual_velocity - expected_velocity) < 1e-7


def test_light_time_matches_uniform_linear_closed_form(dynamics):
    receive = Time("2026-09-15T00:00:00", scale="tai")
    epoch = dynamics.tdb_from_tai(receive)
    observer = np.asarray([1.0e6, -2.0e6, 3.0e6])
    object_at_receive = np.asarray([2.0e8, 3.0e8, -5.0e7])
    velocity = np.asarray([18.0, -8.0, 3.0])
    displacement = object_at_receive - observer
    aa = C_KM_S**2 - float(velocity @ velocity)
    bb = 2.0 * float(displacement @ velocity)
    cc = -float(displacement @ displacement)
    delay = (-bb + math.sqrt(bb**2 - 4.0 * aa * cc)) / (2.0 * aa)

    class LinearPropagation:
        state = PhysicalState(object_at_receive, velocity, epoch)

        @staticmethod
        def sample(seconds_from_epoch):
            position_at_time = object_at_receive + velocity * seconds_from_epoch
            phi = np.eye(6)
            phi[:3, 3:] = np.eye(3) * seconds_from_epoch
            return position_at_time, velocity, phi

    result = predict_observation(LinearPropagation(), receive, observer, dynamics)
    expected_vector = displacement - velocity * delay
    expected_direction = expected_vector / np.linalg.norm(expected_vector)
    assert result.emission_offset_seconds == pytest.approx(-delay, abs=1e-6)
    assert np.linalg.norm(result.unit_icrs - expected_direction) < 1e-13


def test_synthetic_initial_and_stage1_physical_refits_share_production_path(dynamics):
    _, _, _planted_state_for_assertion_only, batch = _synthetic_batch(dynamics, with_stage1=True)
    original = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original, dynamics)
    # This predeclared cell is deliberately independent of the hidden planted
    # state.  The latter remains available only for assertion-layer checks.
    initial = fit_initial_range_cell(
        original,
        attributable,
        2.0,
        -20.0,
        dynamics,
        relative_rank_cutoff=1e-6,
    )
    assert initial.status == "supported"
    assert initial.accepted_steps > 0
    stage1 = fit_stage1_seed(batch, initial.state, dynamics, relative_rank_cutoff=1e-6)
    assert stage1.status == "supported"
    assert stage1.accepted_steps > 0
    assert stage1.rank == 6
    assert stage1.chi2 is not None and stage1.chi2 < 1e-10
    jacobian_check = validate_stage1_refit_jacobian(batch, initial.state, dynamics)
    assert jacobian_check["status"] == "measured"
    assert jacobian_check["relative_spectral_error_floor"] < 1e-5
    assert len(jacobian_check["analytic_jacobian_column_l2"]) == 6
    assert all(value > 0.0 for value in jacobian_check["analytic_jacobian_column_l2"])
    assert math.isfinite(jacobian_check["baseline_residual_l2"])


def test_stage1_jacobian_oracle_uses_one_sided_steps_near_closed_bounds(dynamics):
    _, _, _, batch = _synthetic_batch(dynamics, with_stage1=True)
    original = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original, dynamics)
    seed = seed_state(attributable, 0.0100001, 79.999, dynamics)

    result = validate_stage1_refit_jacobian(batch, seed, dynamics, scaled_steps=(1e-2,))

    schemes = result["sweep"][0]["difference_schemes"]
    assert schemes[4] == "fourth_order_one_sided_closed_bound"
    assert schemes[5] == "fourth_order_one_sided_closed_bound"
    assert result["status"] == "oracle_unresolved"
    assert "deltaJ_j_absolute_l2" not in result


def test_stage1_seed_round_trip_preserves_inclusive_range_and_rate_bounds(dynamics):
    _, _, _, batch = _synthetic_batch(dynamics)
    attributable = build_attributable(batch, dynamics)

    for range_au, range_rate in (
        (0.01, -80.0),
        (0.01, 80.0),
        (50.0, -80.0),
        (50.0, 80.0),
    ):
        parameters = _chart_seed_parameters(
            seed_state(attributable, range_au, range_rate, dynamics), attributable, dynamics
        )
        assert parameters[4] == pytest.approx(math.log(range_au), abs=0.0)
        assert parameters[5] == range_rate


def test_stage1_scaled_projection_preserves_all_exact_closed_endpoints():
    scale = np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    parameters0 = np.asarray([0.0, 0.0, 0.0, 0.0, math.log(2.0), 0.0])
    lower, upper = _stage1_scaled_bounds(parameters0, scale)
    cases = (
        (4, lower[4] - 10.0, lower[4], math.log(0.01)),
        (4, upper[4] + 10.0, upper[4], math.log(50.0)),
        (5, lower[5] - 10.0, lower[5], -80.0),
        (5, upper[5] + 10.0, upper[5], 80.0),
    )
    for column, proposed, expected_scaled, expected_physical in cases:
        q = np.zeros(6)
        q[column] = proposed
        projected = _project_stage1_scaled(q, lower, upper)
        assert projected[column] == expected_scaled
        physical = _stage1_physical_from_scaled(projected, parameters0, scale)
        assert physical[column] == expected_physical


def test_stage1_projected_gradient_uses_closed_bound_kkt_signs():
    parameters0 = np.asarray([0.0, 0.0, 0.0, 0.0, math.log(2.0), 0.0])
    scale = np.ones(6)
    lower, upper = _stage1_scaled_bounds(parameters0, scale)
    for column, bound, outward, inward in (
        (4, lower[4], 1.0, -1.0),
        (4, upper[4], -1.0, 1.0),
        (5, lower[5], 1.0, -1.0),
        (5, upper[5], -1.0, 1.0),
    ):
        q = np.zeros(6)
        gradient = np.zeros(6)
        q[column] = bound
        gradient[column] = outward
        assert _projected_stage1_gradient(q, gradient, parameters0, scale)[column] == 0.0
        gradient[column] = inward
        assert _projected_stage1_gradient(q, gradient, parameters0, scale)[column] == inward


def test_batched_state_only_evaluation_uses_the_augmented_refinement_schedule(dynamics):
    _, _, _, batch = _synthetic_batch(dynamics)
    attributable = build_attributable(batch, dynamics)
    state, state_jacobian = chart_state_and_jacobian(
        attributable, attributable.chart_parameters, 2.0, -20.0, dynamics
    )
    parameter_scale = np.asarray(
        [
            math.pi / (180.0 * 3600.0),
            math.pi / (180.0 * 3600.0),
            math.pi / (180.0 * 3600.0) / 3600.0,
            math.pi / (180.0 * 3600.0) / 3600.0,
        ]
    )
    sensitivity = _normalize_sensitivity(state_jacobian[None, :, :], parameter_scale)
    ra, dec, covariance, order = batched_fit_module._validate_batch(batch)
    directions, east, north, cholesky, epochs = batched_fit_module._whitened_measurements(
        batch, ra, dec, covariance, order
    )
    observed = (directions, east, north, cholesky, epochs)
    augmented = _predict_batch(
        batch,
        epochs,
        [state],
        sensitivity,
        dynamics,
        observed,
        minimum_factors=np.asarray([4]),
    )[0][0]
    state_only = _predict_batch(
        batch,
        epochs,
        [state],
        None,
        dynamics,
        observed,
        minimum_factors=np.asarray([4]),
    )[0][0]
    assert np.array_equal(augmented, state_only)


def test_stage1_numerical_floor_can_terminate_before_rank_gate(dynamics, monkeypatch):
    _, _, planted_state, batch = _synthetic_batch(dynamics, with_stage1=True)
    original = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original, dynamics)
    base_parameters = _chart_seed_parameters(planted_state, attributable, dynamics)
    residual_at_current = np.zeros(12)
    residual_at_current[0] = 0.1
    residual_at_trial = residual_at_current.copy()
    residual_at_trial[0] += 1e-7
    raw_at_trial = np.eye(12) * 0.2 @ residual_at_trial
    raw_at_current = np.eye(12) * 0.2 @ residual_at_current
    current_jacobian = np.zeros((12, 6))
    current_jacobian[0, 4] = 1.0
    trial_jacobian = np.zeros((12, 6))

    def controlled_evaluation(_batch, _attributable, parameters, _assets, _obs, *_args, **_kwargs):
        if np.array_equal(np.asarray(parameters), base_parameters):
            return (
                residual_at_current.copy(),
                current_jacobian.copy(),
                planted_state,
                raw_at_current.copy(),
                0,
                0,
                0,
            )
        return (
            residual_at_trial.copy(),
            trial_jacobian.copy(),
            planted_state,
            raw_at_trial.copy(),
            0,
            0,
            0,
        )

    monkeypatch.setattr(
        "indoria.phase06.physical._evaluate_stage1_parameters", controlled_evaluation
    )
    record = fit_stage1_seed(
        batch,
        planted_state,
        dynamics,
        relative_rank_cutoff=1e-6,
        numerical_floor_delta_r_stage1=1e-6,
        numerical_floor_objective_margin_stage1=0.0,
        numerical_floor_deltaJ_j_absolute_l2=np.zeros(6),
    )
    assert record.convergence == "converged_numerical_floor"
    assert record.attempted_steps == 1
    assert record.rank < 6
    assert record.status == "insufficient"
    assert record.failure == "unconstrained_stage1_direction"


def test_scalar_lm_uses_projected_gradient_at_active_stage1_bound():
    calls = []

    def evaluate(parameters):
        calls.append(parameters.copy())
        return np.asarray([1.0]), np.asarray([[1.0]])

    solution = _lm_solve(
        evaluate,
        1,
        stage1_numerical_floor=True,
        projected_gradient=lambda _parameters, _gradient: np.zeros(1),
    )
    assert solution[2:] == (0, 0, None)
    assert len(calls) == 1


def test_stage1_batch_preserves_typed_seed_failure_without_losing_other_seed(dynamics):
    _, _, planted_state, batch = _synthetic_batch(dynamics, with_stage1=True)
    original = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original, dynamics)
    invalid_seed = seed_state(attributable, 0.01, -80.0, dynamics)
    scalar_invalid = fit_stage1_seed(batch, invalid_seed, dynamics, relative_rank_cutoff=1e-6)

    work = fit_stage1_batch(
        batch,
        attributable,
        (invalid_seed, planted_state),
        dynamics,
        relative_rank_cutoff=1e-6,
    )

    invalid, valid = work.records
    assert invalid.status == scalar_invalid.status == "rejected"
    assert invalid.failure == scalar_invalid.failure
    assert (
        invalid.failure
        == "initial_evaluation:SchemaError:predicted_direction_outside_observation_chart"
    )
    assert valid.status == "supported"
    assert valid.rank == 6
    assert work.fallback_cell_indices == (0,)
    scalar_valid = fit_stage1_seed(batch, planted_state, dynamics, relative_rank_cutoff=1e-6)
    assert valid.attempted_steps == scalar_valid.attempted_steps
    assert valid.accepted_steps == scalar_valid.accepted_steps


def test_stm_observation_jacobian_matches_finite_difference_oracle(dynamics):
    t0, epochs, state, _ = _synthetic_batch(dynamics)
    result = validate_analytic_state_jacobian(state, epochs, dynamics)
    assert result["status"] in {"measured", "oracle_unresolved"}
    assert len(result["columns"]) == 6
    assert min(row["absolute_l2_error_at_minimum"] for row in result["columns"]) < 1e-5
    if result["status"] == "measured":
        assert result["relative_spectral_error_floor"] > 0.0
        assert all(row["roundoff_branch_observed"] for row in result["columns"])
        assert all(row["fourth_order_truncation_observed"] for row in result["columns"])
        assert all(row["second_order_truncation_observed"] for row in result["columns"])
        assert result["rank_cutoff_minimum"] == pytest.approx(
            1000.0 * result["relative_spectral_error_floor"]
        )
    else:
        assert "relative_spectral_error_floor" not in result
    assert t0.scale == "tai"


def test_cartesian_oracle_rejects_endpoint_only_column_sweep(dynamics):
    _, epochs, state, _ = _synthetic_batch(dynamics)
    result = validate_analytic_state_jacobian(
        state,
        epochs,
        dynamics,
        position_steps_km=(1e2, 2e2, 3e2, 4e2, 5e2),
        velocity_steps_km_s=(1e-5, 2e-5, 3e-5, 4e-5, 5e-5),
    )
    assert result["status"] == "oracle_unresolved"
    assert "relative_spectral_error_floor" not in result
    assert not result["rank_floor_frozen"]


def test_cartesian_oracle_records_model_invalid_stencil_points(dynamics, monkeypatch):
    _, epochs, state, _ = _synthetic_batch(dynamics)
    original_propagate = physical_module.propagate
    invalid_offset_km = 1e2

    def selectively_invalid(trial_state, requested_epochs, assets, **kwargs):
        dx = trial_state.position_barycentric_km[0] - state.position_barycentric_km[0]
        if math.isclose(float(dx), invalid_offset_km, rel_tol=0.0, abs_tol=1e-6):
            raise physical_module.SchemaError("synthetic_stencil_outside_model")
        return original_propagate(trial_state, requested_epochs, assets, **kwargs)

    monkeypatch.setattr(physical_module, "propagate", selectively_invalid)
    result = validate_analytic_state_jacobian(
        state,
        epochs,
        dynamics,
        position_steps_km=(1e2, 3e2, 1e3, 3e3, 1e4),
        velocity_steps_km_s=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3),
    )
    first_column = result["columns"][0]
    invalid_row = next(row for row in first_column["sweep"] if row["step"] == 1e2)
    assert invalid_row["model_valid"] is False
    assert invalid_row["d4"] is None
    assert invalid_row["invalid_reason"] == "SchemaError:synthetic_stencil_outside_model"
    assert first_column["invalid_points"] == [
        {"step": 1e2, "reason": "SchemaError:synthetic_stencil_outside_model"}
    ]


def test_scalar_state_only_observation_matches_augmented_path(dynamics):
    _, epochs, state, _ = _synthetic_batch(dynamics)
    tdb_epochs = tuple(dynamics.tdb_from_tai(epoch) for epoch in epochs)
    augmented = propagate(state, tdb_epochs, dynamics)
    state_only = propagate(state, tdb_epochs, dynamics, with_sensitivity=False)
    for epoch in epochs:
        observer, _, _ = dynamics.observer_state(epoch)
        full_prediction = predict_observation(augmented, epoch, observer, dynamics)
        state_prediction = predict_observation(state_only, epoch, observer, dynamics)
        assert np.linalg.norm(full_prediction.unit_icrs - state_prediction.unit_icrs) < 1e-12
        assert not np.any(state_prediction.jacobian_unit_wrt_initial_state)


_FLOOR_STATE = PhysicalState(
    np.asarray([1.0, 2.0, 3.0]), np.asarray([0.1, 0.2, 0.3]), Time("2026-09-15", scale="tdb")
)


def _controlled_one_parameter(trial_residual, trial_jacobian, *, current_jacobian=1.0, current=1.0):
    def evaluate(parameters):
        if parameters[0] == 0.0:
            return (
                np.asarray([current]),
                np.asarray([[current_jacobian]]),
                _FLOOR_STATE,
                np.asarray([0.0]),
            )
        return (
            np.asarray([trial_residual]),
            np.asarray([[trial_jacobian]]),
            _FLOOR_STATE,
            np.asarray([0.0]),
        )

    return evaluate


def _stage1_lm(evaluate, **kwargs):
    return _lm_solve(
        evaluate,
        1,
        stage1_numerical_floor=True,
        numerical_floor_delta_r=1e-3,
        numerical_floor_objective_margin=0.0,
        numerical_floor_delta_j=np.zeros(1),
        relative_rank_cutoff=1e-12,
        **kwargs,
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_stage1_floor_applies_to_either_sign_of_tiny_objective_difference(sign):
    evaluate = _controlled_one_parameter(1.0 + sign * 1e-9, 1e-8)
    parameters, current, attempted, accepted, convergence = _stage1_lm(evaluate)
    assert convergence == "converged_numerical_floor"
    assert attempted == accepted == 1
    assert parameters[0] != 0.0
    assert current[0][0] == 1.0 + sign * 1e-9


def test_stage1_floor_failure_keeps_strict_decrease_ordinary_accepted():
    evaluate = _controlled_one_parameter(1.0 - 1e-9, 1.0)
    _, _, attempted, accepted, convergence = _stage1_lm(evaluate, max_steps=1)
    assert (attempted, accepted, convergence) == (1, 1, "iteration_limit")


def test_stage1_floor_failure_rejects_and_damps_nondecrease():
    evaluate = _controlled_one_parameter(1.0 + 1e-9, 1.0)
    _, _, attempted, accepted, convergence = _stage1_lm(evaluate, max_steps=3)
    assert (attempted, accepted, convergence) == (3, 0, "no_accepted_step")


def test_stage1_floor_does_not_apply_beyond_ambiguity_band():
    evaluate = _controlled_one_parameter(0.5, 1e-8)
    _, _, attempted, accepted, convergence = _stage1_lm(evaluate, max_steps=1)
    # A decrease beyond the ambiguity band is ordinary: accepted and converged by the
    # ordinary gradient rule, never labelled as a numerical-floor outcome.
    assert (attempted, accepted, convergence) == (1, 1, None)


def test_stage1_floor_support_keeps_ordinary_small_step_convergence():
    # Gradient (1e-4) exceeds both 1e-6 and the floor bound, the objective change is
    # ambiguous but a strict decrease, and the accepted step is tiny: the ordinary
    # relative-improvement/small-step rule must still terminate the fit.
    evaluate = _controlled_one_parameter(0.9999e-7, 1e3, current_jacobian=1e3, current=1e-7)
    result = _lm_solve(
        evaluate,
        1,
        stage1_numerical_floor=True,
        numerical_floor_delta_r=1e-12,
        numerical_floor_objective_margin=0.0,
        numerical_floor_delta_j=np.zeros(1),
        relative_rank_cutoff=1e-12,
    )
    assert result[2:] == (1, 1, None)


def test_batched_and_scalar_share_the_floor_helper():
    from indoria.phase06.physical import _numerical_floor_converged

    def call(trial_residual, trial_jacobian, stage1):
        return _numerical_floor_converged(
            (np.asarray([1.0]),),
            (np.asarray([trial_residual]), np.asarray([[trial_jacobian]]), _FLOOR_STATE),
            np.asarray([0.5]),
            1.0,
            trial_residual**2,
            1,
            1e-3,
            0.0,
            np.zeros(1),
            stage1,
            1e-12,
            None,
        )

    assert call(1.0 + 1e-9, 1e-8, True)
    assert call(1.0 - 1e-9, 1e-8, True)
    assert not call(1.0 - 1e-9, 1.0, True)
    assert not call(0.5, 1e-8, True)
    assert call(1.0 + 1e-9, 1e-8, False)
    assert not call(1.0 - 1e-9, 1e-8, False)
    assert batched_fit_module._numerical_floor_converged is _numerical_floor_converged


def _batched_stage1_controlled(dynamics, monkeypatch, *, current, trial, current_j, trial_j, **fit):
    """Drive the batched Stage-I loop with controlled residual/Jacobian responses."""
    _, _, planted_state, batch = _synthetic_batch(dynamics, with_stage1=True)
    original = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original, dynamics)
    calls = {"count": 0}

    def predict(_batch, _epochs, states, sensitivities, *_args, **_kwargs):
        first = calls["count"] == 0
        calls["count"] += 1
        residual = np.zeros((len(states), 12))
        residual[:, 0] = current if first else trial
        jacobian = np.zeros((len(states), 12, 6))
        jacobian[:, 0, 4] = (current_j if first else trial_j) if sensitivities is not None else 0.0
        return (
            residual,
            jacobian,
            0,
            0,
            0,
            np.ones(len(states), dtype=np.int64),
            (),
            {},
        )

    monkeypatch.setattr(batched_fit_module, "_predict_batch", predict)
    work = fit_stage1_batch(
        batch,
        attributable,
        (planted_state,),
        dynamics,
        relative_rank_cutoff=1e-6,
        numerical_floor_deltaJ_j_absolute_l2=np.zeros(6),
        **fit,
    )
    return work.records[0]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_batched_stage1_floor_applies_to_either_sign(dynamics, monkeypatch, sign):
    record = _batched_stage1_controlled(
        dynamics,
        monkeypatch,
        current=0.1,
        trial=0.1 + sign * 1e-7,
        current_j=1.0,
        trial_j=0.0,
        numerical_floor_delta_r_stage1=1e-6,
    )
    assert record.convergence == "converged_numerical_floor"
    assert record.attempted_steps == record.accepted_steps == 1


def test_batched_stage1_floor_failure_decrease_accepted_nondecrease_damped(dynamics, monkeypatch):
    decrease = _batched_stage1_controlled(
        dynamics,
        monkeypatch,
        current=0.1,
        trial=0.1 - 1e-7,
        current_j=1.0,
        trial_j=1.0,
        numerical_floor_delta_r_stage1=1e-6,
        max_steps=1,
    )
    assert (decrease.attempted_steps, decrease.accepted_steps) == (1, 1)
    assert decrease.failure == "iteration_limit"
    increase = _batched_stage1_controlled(
        dynamics,
        monkeypatch,
        current=0.1,
        trial=0.1 + 1e-7,
        current_j=1.0,
        trial_j=1.0,
        numerical_floor_delta_r_stage1=1e-6,
        max_steps=3,
    )
    assert (increase.attempted_steps, increase.accepted_steps) == (3, 0)
    assert increase.failure == "no_accepted_step"


def test_batched_stage1_floor_support_keeps_ordinary_small_step_convergence(dynamics, monkeypatch):
    record = _batched_stage1_controlled(
        dynamics,
        monkeypatch,
        current=1e-7,
        trial=0.9999e-7,
        current_j=1e3,
        trial_j=1e3,
        numerical_floor_delta_r_stage1=1e-12,
    )
    assert record.convergence == "ordinary"
    assert (record.attempted_steps, record.accepted_steps) == (1, 1)


def test_batched_transient_trial_failure_does_not_override_terminal_iteration_limit(
    dynamics, monkeypatch
):
    """A rejected, damped trial exception is diagnostic, not the terminal fit failure."""
    name = "predicted_direction_outside_observation_chart"
    _, _, planted_state, batch = _synthetic_batch(dynamics, with_stage1=True)
    original = AstrometryBatch(
        batch.tai_epochs[:4],
        batch.ra_rad[:4],
        batch.dec_rad[:4],
        batch.covariance_arcsec2[:8, :8],
        batch.exposure_ids[:4],
        batch.parent_sha256,
        original_exposure_ids=batch.exposure_ids[:4],
    )
    attributable = build_attributable(original, dynamics)
    state = {"calls": 0, "mode": 0}

    def predict(_batch, _epochs, states, sensitivities, *_args, **_kwargs):
        count = len(states)
        failures: dict = {}
        if sensitivities is None:
            call = state["calls"]
            state["calls"] += 1
            # The initial evaluation carries a Jacobian. State-only trials: 0 is an accepted
            # decrease, 1 raises the typed failure, the rest are nondecreases.
            level = 0.5
            state["mode"] = 1 if call == 1 else 0
            if call == 1:
                failures = {0: name}
        else:
            level = 1.0 if state["calls"] == 0 else 0.5
        residual = np.zeros((count, 12))
        residual[:, 0] = np.nan if state["mode"] == 1 and sensitivities is None else level
        jacobian = np.zeros((count, 12, 6))
        jacobian[:, 0, 4] = 1.0 if sensitivities is not None else 0.0
        return residual, jacobian, 0, 0, 0, np.ones(count, dtype=np.int64), (), failures

    monkeypatch.setattr(batched_fit_module, "_predict_batch", predict)
    record = fit_stage1_batch(
        batch,
        attributable,
        (planted_state,),
        dynamics,
        relative_rank_cutoff=1e-6,
        numerical_floor_deltaJ_j_absolute_l2=np.zeros(6),
        max_steps=5,
    ).records[0]
    assert record.failure == "iteration_limit"
    assert record.transient_trial_failure == name
    _assert_no_authoritative_fit_output(record)
    assert record.attempted_steps == 5 and record.accepted_steps >= 1
    assert record.rhs_calls >= 0 and record.integrations >= 0


def _assert_no_authoritative_fit_output(record):
    assert record.status == "rejected"
    assert record.state is None
    assert record.residual_whitened.size == 0
    assert record.chi2 is None
    assert record.covariance is None
    assert record.rank == 0
    assert record.singular_values.size == 0
    assert record.jacobian is None
    assert record.parameters_scaled.shape == (6,)


def test_batched_iteration_limit_failed_record_matches_scalar_failed_contract(
    dynamics, monkeypatch
):
    record = _batched_stage1_controlled(
        dynamics,
        monkeypatch,
        current=0.1,
        trial=0.1 - 1e-7,
        current_j=1.0,
        trial_j=1.0,
        numerical_floor_delta_r_stage1=1e-6,
        max_steps=1,
    )
    assert record.failure == "iteration_limit"
    assert (record.attempted_steps, record.accepted_steps) == (1, 1)
    _assert_no_authoritative_fit_output(record)


def test_batched_no_accepted_step_failed_record_has_same_failed_output_semantics(
    dynamics, monkeypatch
):
    record = _batched_stage1_controlled(
        dynamics,
        monkeypatch,
        current=0.1,
        trial=0.1 + 1.0,
        current_j=1.0,
        trial_j=1.0,
        max_steps=2,
    )
    assert record.failure == "no_accepted_step"
    assert (record.attempted_steps, record.accepted_steps) == (2, 0)
    _assert_no_authoritative_fit_output(record)
