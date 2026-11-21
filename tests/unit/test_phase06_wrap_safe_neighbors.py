"""Wrap-safe adjacent/boundary angular differences for the Stage-I search union."""

from __future__ import annotations

import math

import numpy as np

from indoria.phase06.envelope import chart_displacement_arcsec
from indoria.phase06.physical_ensemble import _original_family_slot_union_from_prediction
from tests.unit.test_phase06_search_union import _four_cell_fixture

DEG = 3600.0


def test_ordinary_geometry_equals_plain_euclidean_difference():
    for a, b in (((0.0, 0.0), (3.0, 4.0)), ((120.0, -900.0), (-35.5, 1800.0))):
        expected = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
        assert chart_displacement_arcsec(a, b) == expected


def test_branch_crossing_pair_is_a_small_displacement_not_360_degrees():
    a = (179.9999 * DEG, 0.0)
    b = (-179.9999 * DEG, 0.0)
    assert abs(a[0] - b[0]) > 359.0 * DEG  # the defect: plain subtraction
    assert math.isclose(chart_displacement_arcsec(a, b), 0.0002 * DEG, rel_tol=1e-6)
    assert chart_displacement_arcsec(a, b) == chart_displacement_arcsec(b, a)


def test_branch_crossing_with_latitude_offset_is_exact_in_chart_units():
    a = (179.9999 * DEG, 10.0)
    b = (-179.9999 * DEG, 14.0)
    assert math.isclose(
        chart_displacement_arcsec(a, b), math.hypot(0.0002 * DEG, 4.0), rel_tol=1e-9
    )


def test_conversion_never_below_spherical_distance_and_is_certified():
    # Chart metric <= sphere/cos(lat): chart displacement >= spherical distance, and the
    # primitive never exceeds the certified d/cos(phi_cap) bound.
    from indoria.phase06.envelope import ARCSEC_RAD, angular_separation

    a, b = (100.0, 5000.0), (-3000.0, 5600.0)
    d = angular_separation(
        a[0] * ARCSEC_RAD, a[1] * ARCSEC_RAD, b[0] * ARCSEC_RAD, b[1] * ARCSEC_RAD
    )
    got = chart_displacement_arcsec(a, b) * ARCSEC_RAD
    assert got >= d * (1.0 - 1e-12)
    assert got <= d / math.cos(5600.0 * ARCSEC_RAD + d) * (1.0 + 1e-9)


def test_fails_closed_near_poles_and_for_invalid_data():
    assert chart_displacement_arcsec((0.0, 80.0 * DEG), (1.0 * DEG, 80.0 * DEG)) == math.inf
    assert (
        chart_displacement_arcsec((170.0 * DEG, 89.9 * DEG), (-170.0 * DEG, 89.9 * DEG)) == math.inf
    )
    assert chart_displacement_arcsec((0.0, 91.0 * DEG), (0.0, 0.0)) == math.inf
    assert chart_displacement_arcsec((math.nan, 0.0), (0.0, 0.0)) == math.inf
    assert chart_displacement_arcsec((0.0, 0.0), (math.inf, 0.0)) == math.inf
    assert chart_displacement_arcsec((0.0, 0.0, 1.0), (0.0, 0.0)) == math.inf


def test_union_ordinary_geometry_unchanged():
    ensemble, prediction = _four_cell_fixture()
    union = _original_family_slot_union_from_prediction(ensemble, prediction)
    slot = union["slots"][0]
    assert union["status"] == "certified"
    assert slot["grid_discreteness_components_arcsec"]["range"] > 0.0
    assert slot["boundary_uncertainty_components_arcsec"]["range"] == 1.0


def test_union_neighbor_terms_small_across_branch_and_union_fails_closed():
    shift = 179.9995 * DEG
    centers = ((shift, 0.0), (-shift, 0.0), (shift, 1.0), (-shift, 1.0))
    ensemble, prediction = _four_cell_fixture(centers=centers)
    slot = _original_family_slot_union_from_prediction(ensemble, prediction)["slots"][0]
    # Adjacent displacements are ~1.8 arcsec, never ~360 degrees.
    assert slot["boundary_uncertainty_margin_arcsec"] < 10.0
    assert slot["grid_discreteness_margin_arcsec"] < 100.0
    # The coordinate-based union itself is not branch-aware: it must not certify.
    assert slot["status"] != "certified"


def test_union_boundary_neighbor_uncertifiable_fails_closed():
    # Pole-adjacent chart latitude: neighbor conversion cannot be certified.
    lat = 85.0 * DEG
    centers = ((0.0, lat), (1.0, lat), (0.0, lat + 1.0), (1.0, lat + 1.0))
    ensemble, prediction = _four_cell_fixture(centers=centers)
    slot = _original_family_slot_union_from_prediction(ensemble, prediction)["slots"][0]
    assert slot["status"] == "insufficient"
