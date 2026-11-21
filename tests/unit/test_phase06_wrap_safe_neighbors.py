"""Wrap-safe Stage-I search union: neighbor displacement and family-union centre/reach.

The chart east coordinate lives on a branch. Equivalent geometry represented on different
branches (or shifted by full turns) must give identical scientific results; ordinary geometry
must be unchanged; genuinely large or unresolved families must still fail closed.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np

from indoria.phase06.envelope import chart_displacement_arcsec, unwrap_chart_branch
from indoria.phase06.physical_ensemble import _original_family_slot_union_from_prediction
from tests.unit.test_phase06_search_union import _four_cell_fixture

DEG = 3600.0
TURN = 360.0 * DEG
ORDINARY = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))


def _straddling(lon_deg: float = 180.0, spec=ORDINARY):
    """The ordinary family translated in east so it straddles the longitude branch cut."""
    return tuple((lon_deg * DEG + x - 0.5, y) for x, y in spec)


def _reduce(centers):
    """The same points as the chart would store them, each reduced to [-180, 180) degrees."""
    return tuple(
        ((x + 0.5 * TURN) % TURN - 0.5 * TURN if abs(x) > 0.5 * TURN else x, y) for x, y in centers
    )


def _slot(centers, **kwargs):
    ensemble, prediction = _four_cell_fixture(centers=centers, **kwargs)
    union = _original_family_slot_union_from_prediction(ensemble, prediction)
    return union, union["slots"][0]


def _scientific(slot):
    return {
        key: slot[key]
        for key in (
            "status",
            "radius_arcsec",
            "minimum_diameter_lower_bound_arcsec",
            "grid_discreteness_components_arcsec",
            "boundary_uncertainty_components_arcsec",
            "chart_distortion_factor",
            "containment_min_margin_arcsec",
            "reasons",
        )
    }


def _close(first, second, tol=1e-6):
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_close(first[k], second[k]) for k in first)
    if isinstance(first, float) or isinstance(second, float):
        return (
            first is not None
            and second is not None
            and math.isclose(first, second, rel_tol=tol, abs_tol=tol)
        )
    return first == second


# ----- neighbor displacement ---------------------------------------------------------------


def test_ordinary_displacement_is_bit_identical_to_plain_difference():
    for a, b in (((0.0, 0.0), (3.0, 4.0)), ((120.0, -900.0), (-35.5, 1800.0))):
        assert chart_displacement_arcsec(a, b) == float(np.linalg.norm(np.asarray(a) - b))
    # |d_east| of exactly half a turn is unchanged (not an ordinary-geometry wrap).
    assert chart_displacement_arcsec((-90.0 * DEG, 0.0), (90.0 * DEG, 0.0)) == 180.0 * DEG


def test_branch_crossing_displacement_equals_continuous_branch_displacement():
    across = chart_displacement_arcsec((179.9999 * DEG, 12.0), (-179.9999 * DEG, 19.0))
    continuous = chart_displacement_arcsec((179.9999 * DEG, 12.0), (180.0001 * DEG, 19.0))
    expected = math.hypot(0.0002 * DEG, 7.0)
    assert math.isclose(across, continuous, rel_tol=1e-9)
    assert math.isclose(across, expected, rel_tol=1e-9)
    assert across < 1.0 * DEG  # not ~360 degrees
    assert chart_displacement_arcsec((-179.9999 * DEG, 19.0), (179.9999 * DEG, 12.0)) == across


def test_displacement_representation_invariant_to_full_turns():
    a, b = (179.9999 * DEG, 5.0), (-179.9999 * DEG, 9.0)
    reference = chart_displacement_arcsec(a, b)
    for ka, kb in itertools.product((-2, -1, 0, 1, 2), repeat=2):
        got = chart_displacement_arcsec((a[0] + ka * TURN, a[1]), (b[0] + kb * TURN, b[1]))
        assert math.isclose(got, reference, rel_tol=1e-9, abs_tol=1e-6)


def test_genuine_large_separation_remains_large():
    assert chart_displacement_arcsec((0.0, 0.0), (90.0 * DEG, 0.0)) == 90.0 * DEG
    assert chart_displacement_arcsec((0.0, 0.0), (180.0 * DEG, 0.0)) == 180.0 * DEG
    assert math.isclose(
        chart_displacement_arcsec((100.0 * DEG, 0.0), (-100.0 * DEG, 0.0)), 160.0 * DEG
    )


def test_no_latitude_cutoff_and_invalid_data_fails_closed():
    # No arbitrary latitude threshold: a high-latitude adjacent pair is an ordinary finite value.
    high = chart_displacement_arcsec((0.0, 80.0 * DEG), (1.0 * DEG, 80.0 * DEG))
    assert high == float(np.linalg.norm([1.0 * DEG, 0.0]))
    # Only mathematically invalid chart points fail closed.
    assert chart_displacement_arcsec((0.0, 91.0 * DEG), (0.0, 0.0)) == math.inf
    assert chart_displacement_arcsec((math.nan, 0.0), (0.0, 0.0)) == math.inf
    assert chart_displacement_arcsec((0.0, 0.0), (math.inf, 0.0)) == math.inf
    assert chart_displacement_arcsec((0.0, 0.0, 1.0), (0.0, 0.0)) == math.inf


# ----- canonical branch ---------------------------------------------------------------------


def test_unwrap_is_identity_for_ordinary_families():
    east = np.asarray([-10.0 * DEG, 0.25, 3.0, 40.0 * DEG])
    assert np.array_equal(unwrap_chart_branch(east), east)


def test_unwrap_places_straddling_family_on_one_continuous_branch():
    east = np.asarray([179.9999 * DEG, -179.9999 * DEG, 179.99995 * DEG, -179.99995 * DEG])
    out = unwrap_chart_branch(east)
    assert np.ptp(out) < 0.001 * DEG  # compact, not ~360 degrees
    assert (out > 179.0 * DEG).all()  # continuous branch around +180


def test_unwrap_invariant_to_full_turns_and_keeps_nonfinite():
    base = np.asarray([179.9999 * DEG, -179.9999 * DEG, 3.0])
    reference = unwrap_chart_branch(np.asarray([179.9999 * DEG, -179.9999 * DEG]))
    for shifts in itertools.product((-1, 0, 1), repeat=2):
        east = base[:2] + TURN * np.asarray(shifts)
        assert np.allclose(unwrap_chart_branch(east), reference, rtol=0.0, atol=1e-6)
    with_nan = unwrap_chart_branch(np.asarray([1.0, math.nan, 5.0]))
    assert math.isnan(with_nan[1]) and with_nan[0] == 1.0 and with_nan[2] == 5.0


# ----- family union -------------------------------------------------------------------------


def test_union_ordinary_geometry_unchanged():
    union, slot = _slot(ORDINARY)
    assert union["status"] == "certified"
    assert slot["grid_discreteness_components_arcsec"]["range"] > 0.0
    assert slot["boundary_uncertainty_components_arcsec"]["range"] == 1.0
    # Ordinary centre is the plain bounding-box centre; nothing is shifted off its branch.
    assert slot["center_arcsec"] == [0.5, 0.5]


def test_branch_straddling_family_union_equals_same_family_away_from_branch():
    _, away = _slot(ORDINARY)
    for lon in (180.0, -180.0):
        union, straddling = _slot(_straddling(lon))
        assert straddling["status"] == "certified" and union["within_two_degree_corridor"]
        assert _close(_scientific(straddling), _scientific(away))
        # Same centre, translated by the same amount (reported on the continuous branch).
        assert math.isclose(
            (straddling["center_arcsec"][0] - 180.0 * DEG) % TURN, 0.5 % TURN, abs_tol=1e-6
        ) or math.isclose(straddling["center_arcsec"][0] % TURN, (180.0 * DEG) % TURN, abs_tol=1.0)
        assert straddling["center_arcsec"][1] == away["center_arcsec"][1]
        assert _close(
            straddling["boundary_uncertainty_margin_arcsec"],
            away["boundary_uncertainty_margin_arcsec"],
        )
        assert _close(
            straddling["grid_discreteness_margin_arcsec"], away["grid_discreteness_margin_arcsec"]
        )


def test_compact_branch_crossing_family_has_no_360_degree_false_extent():
    # Stored exactly as the chart returns it: points either side of the +-180 degree cut.
    centers = _reduce(_straddling(180.0))
    assert max(c[0] for c in centers) - min(c[0] for c in centers) > 359.0 * DEG
    union, slot = _slot(centers)
    assert union["status"] == "certified"
    assert slot["radius_arcsec"] < 30.0
    assert union["max_diameter_arcsec"] < 60.0
    assert slot["grid_discreteness_margin_arcsec"] < 30.0
    assert slot["boundary_uncertainty_margin_arcsec"] < 30.0
    assert slot["minimum_diameter_lower_bound_arcsec"] < 60.0
    for mode in slot["per_mode_certificates"]:
        assert abs(mode["center_arcsec"][0] - slot["center_arcsec"][0]) < 5.0


def test_union_invariant_to_full_turn_representation_of_any_point():
    _, away = _slot(ORDINARY)
    base = _straddling(180.0)
    for shifts in itertools.product((-1, 0, 1), repeat=4):
        centers = tuple((x + k * TURN, y) for (x, y), k in zip(base, shifts, strict=True))
        _, slot = _slot(centers)
        assert slot["status"] == "certified"
        assert _close(_scientific(slot), _scientific(away))


def test_genuinely_large_family_over_two_degrees_stays_unavailable():
    big = ((-4000.0, 0.0), (4000.0, 0.0), (-4000.0, 8.0), (4000.0, 8.0))  # 2.2 degrees wide
    away_union, away = _slot(big)
    assert away_union["status"] == "unavailable"
    assert not away_union["within_two_degree_corridor"]
    assert away["minimum_diameter_lower_bound_arcsec"] > 7200.0
    shifted = tuple((x + 180.0 * DEG, y) for x, y in big)
    for centers in (shifted, _reduce(shifted)):
        union, slot = _slot(centers)
        assert union["status"] == "unavailable"
        assert not union["within_two_degree_corridor"]
        assert slot["status"] == "unavailable"
        assert math.isclose(
            slot["minimum_diameter_lower_bound_arcsec"],
            away["minimum_diameter_lower_bound_arcsec"],
            rel_tol=1e-9,
        )


def test_family_spanning_the_branch_widely_is_unavailable_not_squeezed():
    spread = ((0.0, 0.0), (170.0 * DEG, 0.0), (-170.0 * DEG, 0.0), (-120.0 * DEG, 0.0))
    union, slot = _slot(spread)
    assert union["status"] == "unavailable"
    assert slot["minimum_diameter_lower_bound_arcsec"] > 7200.0


def test_missing_neighbor_semantics_preserved_across_branch():
    # Isolated retained cells: no adjacent neighbor on either axis (N19-like unresolved case).
    indices = ((10, 10), (30, 30), (50, 50), (70, 70))
    spec = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))
    results = []
    for centers in (spec, _straddling(180.0, spec), _reduce(_straddling(180.0, spec))):
        _, slot = _slot(centers, indices=indices)
        results.append(slot)
        assert slot["status"] == "insufficient"
        assert "grid_range_neighbors_uncertifiable" in slot["reasons"]
        assert "grid_rate_neighbors_uncertifiable" in slot["reasons"]
        assert slot["radius_arcsec"] is None
    assert results[0]["reasons"] == results[1]["reasons"] == results[2]["reasons"]


def test_unavailable_mode_still_fails_closed_across_branch():
    available = np.asarray([[True], [True], [True], [False]])
    for centers in (ORDINARY, _reduce(_straddling(180.0))):
        union, slot = _slot(centers, available=available)
        assert union["status"] == "insufficient"
        assert "retained_mode_prediction_unavailable" in slot["reasons"]


def test_covariance_and_nonlinear_terms_unchanged_by_branch():
    scales = (1.0, 1.0, 1.0, 1.25)
    ensemble, prediction = _four_cell_fixture(centers=_reduce(_straddling(180.0)), scales=scales)
    before = {
        name: np.array(getattr(prediction, name))
        for name in (
            "centers_arcsec",
            "linear_covariance_arcsec2",
            "covariance_arcsec2",
            "outward_scale",
        )
    }
    union = _original_family_slot_union_from_prediction(ensemble, prediction)
    for name, value in before.items():
        assert np.array_equal(getattr(prediction, name), value)  # inputs never mutated
    _, away = _slot(ORDINARY, scales=scales)
    got = union["slots"][0]["per_mode_certificates"]
    ref = away["per_mode_certificates"]
    for mine, theirs in zip(got, ref, strict=True):
        for key in (
            "linear_covariance_arcsec2",
            "outward_covariance_arcsec2",
            "nonlinear_outward_scale",
            "three_sigma_semimajor_arcsec",
            "fine_grid_index",
        ):
            assert mine[key] == theirs[key]
        assert math.isclose(
            mine["signed_containment_margin_arcsec"],
            theirs["signed_containment_margin_arcsec"],
            rel_tol=1e-9,
            abs_tol=1e-6,
        )


def test_slots_of_one_date_share_one_continuous_branch():
    ensemble, prediction = _four_cell_fixture(centers=_reduce(_straddling(180.0)))
    # A second slot whose points are stored on the other side of the cut.
    other = np.array(prediction.centers_arcsec)
    other[..., 0] = other[..., 0] + 2.0  # drifts across the cut within the night
    prediction = SimpleNamespace(
        **{
            **vars(prediction),
            "epochs_tai": (None, None),
            "centers_arcsec": np.concatenate([prediction.centers_arcsec, other], axis=1),
            "linear_covariance_arcsec2": np.repeat(prediction.linear_covariance_arcsec2, 2, axis=1),
            "covariance_arcsec2": np.repeat(prediction.covariance_arcsec2, 2, axis=1),
            "outward_scale": np.repeat(prediction.outward_scale, 2, axis=1),
            "available": np.repeat(prediction.available, 2, axis=1),
        }
    )
    union = _original_family_slot_union_from_prediction(ensemble, prediction)
    first, second = union["slots"]
    assert union["status"] == "certified"
    assert abs(first["center_arcsec"][0] - second["center_arcsec"][0]) < 10.0
