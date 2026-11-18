"""Prediction-envelope semantics: certified containment, bounds, unions and comparisons."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from indoria.phase06 import envelope as env
from indoria.phase06.ephemeris import AU_KM, open_dynamics_assets
from indoria.phase06.physical import PhysicalState, propagate_sigma_point_envelope

ROOT = Path(__file__).resolve().parents[2]
ASSET_MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"
BODY_ORDER = (10, 1, 2, 399, 301, 4, 5, 6, 7, 8)
HOUR = 3600.0


@pytest.fixture(scope="module")
def dynamics():
    if not ASSET_MANIFEST.is_file():
        pytest.skip("private pinned Phase-06 reference assets are not installed")
    return open_dynamics_assets(ASSET_MANIFEST, ROOT)


@pytest.fixture(scope="module")
def mode(dynamics):
    t0 = Time("2026-09-15T00:00:00", scale="tai")
    sun, sun_velocity = dynamics.body_state(10, dynamics.tdb_from_tai(t0))
    radial = np.asarray([0.82, 0.53, 0.21])
    radial /= np.linalg.norm(radial)
    transverse = np.cross([0.0, 0.0, 1.0], radial)
    transverse /= np.linalg.norm(transverse)
    radius = 3.2 * AU_KM
    state = PhysicalState(
        sun + radius * radial,
        sun_velocity + math.sqrt(dynamics.gm_km3_s2[10] / radius) * transverse,
        dynamics.tdb_from_tai(t0),
    )
    covariance = np.diag([3e4] * 3 + [3e-4] * 3) ** 2
    hourly = tuple(t0 + TimeDelta(h * HOUR, format="sec") for h in range(-4, 5))
    fine = tuple(t0 + TimeDelta(m * 600.0, format="sec") for m in range(-24, 25))
    gm = np.asarray([dynamics.gm_km3_s2[b] for b in BODY_ORDER])
    return {
        "state": state,
        "covariance": covariance,
        "hourly": propagate_sigma_point_envelope(state, covariance, hourly, dynamics),
        "fine": propagate_sigma_point_envelope(state, covariance, fine, dynamics),
        "gm": gm,
    }


def test_samples_record_trajectory_data_edge_occupancy_and_never_shrink_linear(mode):
    work = mode["hourly"]
    for sample in work.samples:
        assert len(sample.trajectory_speed_km_s) == 13
        assert sample.trajectory_body_distance_km.shape == (13, 10)
        assert 0.0 <= sample.sigma_point_edge_occupancy <= 1.0
        assert sample.outward_scale >= 1.0  # the linear 3-sigma contribution is never shrunk
        assert sample.observer_speed_km_s > 20.0


def test_between_sample_margin_contains_every_fine_sample(mode):
    parts = env.block_caps(mode["hourly"], mode["gm"], HOUR, 0, 8)
    assert parts["reasons"] == []
    fine_samples = mode["fine"].samples
    worst_ratio = 0.0
    for index, fine in enumerate(fine_samples):
        hours = (index - 24) * 600.0 / HOUR
        nearest = round(hours) + 4
        nearest = min(max(nearest, 0), 8)
        separation = env.angular_separation(
            fine.center_ra_rad,
            fine.center_dec_rad,
            float(parts["ra"][nearest]),
            float(parts["dec"][nearest]),
        )
        eigen = float(np.linalg.eigvalsh(fine.covariance_east_north_rad2)[-1])
        needed = separation + 3.0 * math.sqrt(eigen)
        assert needed <= float(parts["caps"][nearest]), (index, needed, parts["caps"][nearest])
        worst_ratio = max(worst_ratio, needed / float(parts["caps"][nearest]))
    assert 0.0 < worst_ratio <= 1.0


def test_mode_block_envelope_is_certified_outward_and_contains_each_cap(mode):
    block = env.mode_block_envelope(mode["hourly"], mode["gm"], HOUR, 0, 8)
    assert block.status == "certified" and block.rectangle is not None
    assert block.maximum_between_sample_margin_rad > 0.0
    rectangle = block.rectangle
    for sample in mode["hourly"].samples:
        offset = float(env._wrap(sample.center_ra_rad - rectangle.ra_reference_rad))
        assert rectangle.ra_offset_min_rad < offset < rectangle.ra_offset_max_rad
        assert rectangle.dec_min_rad < sample.center_dec_rad < rectangle.dec_max_rad
    assert block.area_sr > 0.0 and block.sample_count == 9


def test_uncertifiable_or_nonfinite_blocks_are_insufficient_never_guessed(mode):
    work = mode["hourly"]
    close = dataclasses.replace(
        work.samples[3], trajectory_body_distance_km=np.full((13, 10), 10.0)
    )
    bad = dataclasses.replace(work, samples=(*work.samples[:3], close, *work.samples[4:]))
    block = env.mode_block_envelope(bad, mode["gm"], HOUR, 0, 8)
    assert block.status == "insufficient" and block.rectangle is None
    assert any("force_body_distance_not_certifiable" in r for r in block.reasons)
    nan_sample = dataclasses.replace(
        work.samples[2], covariance_east_north_rad2=np.full((2, 2), np.nan)
    )
    bad = dataclasses.replace(work, samples=(*work.samples[:2], nan_sample, *work.samples[3:]))
    assert env.mode_block_envelope(bad, mode["gm"], HOUR, 0, 8).status == "insufficient"
    missing = dataclasses.replace(work.samples[1], trajectory_body_distance_km=None)
    bad = dataclasses.replace(work, samples=(work.samples[0], missing, *work.samples[2:]))
    assert env.mode_block_envelope(bad, mode["gm"], HOUR, 0, 8).status == "insufficient"


def test_envelope_wider_than_two_degrees_is_unavailable_not_squeezed(mode):
    work = mode["hourly"]
    huge = tuple(
        dataclasses.replace(s, covariance_east_north_rad2=np.eye(2) * math.radians(1.5) ** 2 / 9.0)
        for s in work.samples
    )
    block = env.mode_block_envelope(dataclasses.replace(work, samples=huge), mode["gm"], HOUR, 0, 8)
    assert block.status == "unavailable" and "envelope_exceeds_2_degrees" in block.reasons
    assert block.rectangle.sky_width_rad > env.MAXIMUM_ENVELOPE_WIDTH_RAD


def test_wrap_safe_rectangle_across_right_ascension_zero():
    ra = np.radians([359.9, 0.1, 0.0])
    dec = np.radians([10.0, 10.0, 10.0])
    rectangle, reason = env.bound_caps(ra, dec, np.radians([0.05, 0.05, 0.05]))
    assert reason is None
    assert math.degrees(rectangle.ra_width_rad) < 0.5  # not ~360 degrees
    for value in ra:
        offset = float(env._wrap(value - rectangle.ra_reference_rad))
        assert rectangle.ra_offset_min_rad <= offset <= rectangle.ra_offset_max_rad


def test_polar_and_invalid_caps_are_not_certifiable():
    rectangle, reason = env.bound_caps(np.asarray([0.0]), np.radians([89.99]), np.radians([0.05]))
    assert rectangle is None and reason == "envelope_cap_reaches_pole"
    assert env.bound_caps(np.asarray([0.0]), np.asarray([0.0]), np.asarray([-1.0]))[0] is None
    assert env.bound_caps(np.asarray([np.nan]), np.asarray([0.0]), np.asarray([0.1]))[0] is None
    far = env.bound_caps(np.radians([0.0, 120.0, 240.0]), np.zeros(3), np.radians([0.1] * 3))
    assert far[0] is None


def _block(rectangle, status="certified"):
    return env.BlockEnvelope(status, rectangle, edge_occupancy=0.1, sample_count=3)


def test_union_is_outward_and_a_single_insufficient_mode_blocks_certification():
    a, _ = env.bound_caps(np.radians([10.0]), np.radians([5.0]), np.radians([0.1]))
    b, _ = env.bound_caps(np.radians([10.2]), np.radians([5.1]), np.radians([0.1]))
    union = env.union_modes([_block(a), _block(b)])
    assert union.status == "certified"
    assert union.area_sr >= max(a.area_sr, b.area_sr)
    for member in (a, b):
        assert union.rectangle.dec_min_rad <= member.dec_min_rad
        assert union.rectangle.dec_max_rad >= member.dec_max_rad
    blocked = env.union_modes([_block(a), env.BlockEnvelope("insufficient", None, ("x",))])
    assert blocked.status == "insufficient"
    assert env.union_modes([]).status == "insufficient"
    far, _ = env.bound_caps(np.radians([20.0]), np.radians([5.0]), np.radians([0.1]))
    assert env.union_modes([_block(a), _block(far)]).status == "unavailable"


def test_grid_discreteness_margin_is_conservative_and_flags_boundaries():
    margin = env.grid_discreteness_margin(np.asarray([1e-5, 2e-5, 6e-5]))
    assert margin.margin_rad >= 6e-5 * 3.0 and not margin.boundary_uncertainty_unresolved
    flagged = env.grid_discreteness_margin(np.asarray([1e-5, 2e-5]), 2, 1)
    assert flagged.boundary_uncertainty_unresolved
    assert flagged.reasons == ("boundary_uncertainty_cannot_be_excluded",)
    assert env.grid_discreteness_margin(np.asarray([])).margin_rad == math.inf
    assert env.grid_discreteness_margin(np.asarray([np.nan])).margin_rad == math.inf


def test_coarse_fine_ten_percent_rule_and_empty_handling():
    assert env.coarse_fine_comparison(1.0, 1.09)["status"] == "resolved"
    over = env.coarse_fine_comparison(1.0, 1.2)
    assert over["status"] == "unresolved"
    assert "coarse_fine_area_difference_exceeds_10_percent" in over["reasons"]
    assert env.coarse_fine_comparison(None, None)["status"] == "resolved"
    mismatch = env.coarse_fine_comparison(0.0, 1.0)
    assert mismatch["status"] == "unresolved" and "empty_nonempty_mismatch" in mismatch["reasons"]
    uncovered = env.coarse_fine_comparison(1.0, 1.0, fine_modes_materially_uncovered=True)
    assert uncovered["status"] == "unresolved"


def _rect(half_deg):
    rectangle, _ = env.bound_caps(
        np.asarray([1.0]), np.asarray([0.2]), np.asarray([math.radians(half_deg)])
    )
    return _block(rectangle)


def test_original_versus_stage2_requires_strict_narrowing_beyond_numerics():
    original = [_rect(0.5), _rect(0.5), _rect(0.5)]
    narrower = [_rect(0.5), _rect(0.4), _rect(0.5)]
    result = env.compare_original_to_stage2(original, narrower)
    assert result.narrowed and result.strictly_smaller_blocks == 1 and result.not_larger_everywhere
    assert not env.compare_original_to_stage2(original, original).narrowed
    larger = [_rect(0.5), _rect(0.4), _rect(0.6)]
    result = env.compare_original_to_stage2(original, larger)
    assert not result.narrowed and not result.not_larger_everywhere
    unresolved = [_rect(0.5), env.BlockEnvelope("insufficient", None), _rect(0.4)]
    result = env.compare_original_to_stage2(original, unresolved)
    assert not result.narrowed and result.unresolved_blocks == (1,)
    assert not env.compare_original_to_stage2(original, original[:2]).narrowed
    # a change below the numerical uncertainty is not "strictly smaller"
    tiny = _rect(0.5 - 1e-9)
    assert not env.compare_original_to_stage2([_rect(0.5)], [tiny]).narrowed


def test_semantic_validation_assembles_per_semantic_status_and_never_hardcodes_completeness(
    mode, dynamics
):
    from indoria.phase06 import envelope_validation as validation

    gm = mode["gm"]
    synthetic = validation.synthetic_semantic_checks()
    population = validation.population_checks([mode["hourly"]] * 3, gm, [(0, 6), (2, 8)])
    containment = [validation.fine_sample_containment(mode["hourly"], mode["fine"], gm, 4)]
    cases = validation.uncertifiable_cases(mode["hourly"], gm)
    semantics = validation.assemble_semantics(synthetic, population, containment, cases)
    assert all(item["implemented"] and item["validated"] for item in semantics.values())
    # A failed containment check must leave the between-sample semantic unvalidated.
    failing = validation.assemble_semantics(
        synthetic, population, [{"checked": 3, "contained": False}], cases
    )
    assert failing["certified_between_sample_containment"]["validated"] is False
    assert (
        failing["cross_mode_union"]["validated"] is True
    )  # independent semantics are judged independently


def test_cross_mode_union_validation_requires_certified_members(mode):
    from indoria.phase06 import envelope_validation as validation

    gm = mode["gm"]
    synthetic = validation.synthetic_semantic_checks()
    good = validation.population_checks([mode["hourly"]] * 2, gm, [(0, 6)])
    containment = [validation.fine_sample_containment(mode["hourly"], mode["fine"], gm, 4)]
    cases = validation.uncertifiable_cases(mode["hourly"], gm)
    work = mode["hourly"]
    bad_sample = dataclasses.replace(
        work.samples[2], trajectory_body_distance_km=np.full((13, 10), 10.0)
    )
    bad = dataclasses.replace(work, samples=(*work.samples[:2], bad_sample, *work.samples[3:]))
    mixed = validation.population_checks([work, bad], gm, [(0, 6)])
    assert mixed["union_status_counts"] == {"insufficient": 1}  # never promoted
    assert validation.certifiable_mode_flags(mixed) == [True, False]
    # With no certified union at all, cross-mode union is not validated (never vacuously true).
    semantics = validation.assemble_semantics(synthetic, mixed, containment, cases, None)
    assert semantics["cross_mode_union"]["validated"] is False
    semantics = validation.assemble_semantics(synthetic, mixed, containment, cases, good)
    assert semantics["cross_mode_union"]["validated"] is True


def test_union_containment_is_checked_for_unavailable_unions_and_ra_wrap(mode):
    from indoria.phase06 import envelope_validation as validation

    # A union wider than 2 degrees is "unavailable" but still carries an outward rectangle whose
    # containment of every member (declination and wrap-safe RA) is a geometric property.
    work = mode["hourly"]
    wide = tuple(
        dataclasses.replace(s, covariance_east_north_rad2=np.eye(2) * math.radians(0.6) ** 2 / 9.0)
        for s in work.samples
    )
    moved = tuple(dataclasses.replace(s, center_ra_rad=s.center_ra_rad + 0.08) for s in wide)
    population = validation.population_checks(
        [dataclasses.replace(work, samples=wide), dataclasses.replace(work, samples=moved)],
        mode["gm"],
        [(0, 8)],
    )
    assert population["union_status_counts"] == {"unavailable": 1}
    assert population["unions_with_rectangle"] == 1
    assert population["unions_contain_members"] and population["union_area_monotone"]
    near_zero, _ = env.bound_caps(np.radians([359.95]), np.radians([3.0]), np.radians([0.1]))
    other, _ = env.bound_caps(np.radians([0.05]), np.radians([3.0]), np.radians([0.1]))
    union, _ = env.union_rectangles([near_zero, other])
    assert validation._rectangle_contains(union, near_zero)
    assert validation._rectangle_contains(union, other)
    assert not validation._rectangle_contains(near_zero, union)
