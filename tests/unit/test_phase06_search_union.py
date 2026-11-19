"""Adversarial tests for the original-family per-mode Stage-I search union."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from indoria.phase06.physical_ensemble import (
    OriginalEnsemble,
    ResolutionScreen,
    RetainedCell,
    _original_family_slot_union_from_prediction,
)


def _inputs(indices, centers, covariances, *, n=256, available=None, scales=None):
    order = sorted(range(len(indices)), key=lambda k: tuple(indices[k]))
    indices = tuple(indices[k] for k in order)
    centers = np.asarray(centers, dtype=np.float64)[order]
    covariances = np.asarray(covariances, dtype=np.float64)[order]
    cells = tuple(
        RetainedCell(i, j, 0.1, 0.0, 1.0, 4, None, np.eye(4), np.zeros(4), "ok") for i, j in indices
    )
    screen = ResolutionScreen(
        n,
        n * n,
        {},
        0.0,
        len(cells),
        cells,
        "a" * 64,
        0.0,
        0,
        "b" * 64,
    )
    ensemble = OriginalEnsemble(None, "c" * 64, {n: screen}, {})
    centers = centers[:, None, :]
    covariance = covariances[:, None, :, :]
    if available is None:
        available = np.ones((len(cells), 1), dtype=bool)
    available = np.asarray(available, dtype=bool)[order]
    if scales is None:
        scales = np.ones((len(cells), 1), dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64).reshape(len(cells), 1)[order]
    scaled_covariance = covariance * scales[:, :, None, None] ** 2
    prediction = SimpleNamespace(
        mode_ids=tuple(cell.mode_id for cell in cells),
        epochs_tai=(None,),
        centers_arcsec=centers,
        linear_covariance_arcsec2=covariance,
        covariance_arcsec2=scaled_covariance,
        outward_scale=scales,
        available=available,
        digest="d" * 64,
    )
    return ensemble, prediction


def _four_cell_fixture(*, centers=None, covariances=None, indices=None, n=256, **kwargs):
    if indices is None:
        indices = ((10, 10), (11, 10), (10, 11), (11, 11))
    if centers is None:
        centers = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    if covariances is None:
        angle = np.deg2rad(37.0)
        rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        off_axis = rotation @ np.diag([2.0**2, 5.0**2]) @ rotation.T
        covariances = np.stack([np.eye(2), np.eye(2), np.eye(2), off_axis])
    return _inputs(indices, centers, covariances, n=n, **kwargs)


def test_union_contains_complete_off_axis_per_mode_three_sigma_regions():
    ensemble, prediction = _four_cell_fixture()
    union = _original_family_slot_union_from_prediction(ensemble, prediction)
    assert union["status"] == "certified"
    slot = union["slots"][0]
    assert slot["grid_discreteness_margin_arcsec"] > 0.0
    assert slot["boundary_uncertainty_margin_arcsec"] > 0.0
    assert slot["per_mode_certificate_sha256"]
    assert slot["containment_min_margin_arcsec"] > 0.0
    assert len(slot["per_mode_certificates"]) == 4
    old_center = np.asarray([0.5, 0.5])
    old_central_radius = max(
        np.linalg.norm(np.asarray(point) - old_center)
        for point in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    )
    old_union_radius = old_central_radius + 2.0 + 0.75
    for mode in slot["per_mode_certificates"]:
        assert mode["signed_containment_margin_arcsec"] >= 0.0
        covariance = np.asarray(mode["outward_covariance_arcsec2"])
        semimajor = 3.0 * np.sqrt(np.linalg.eigvalsh(covariance)[-1])
        distance = np.linalg.norm(
            np.asarray(mode["center_arcsec"]) - np.asarray(slot["center_arcsec"])
        )
        assert slot["radius_arcsec"] >= distance + semimajor
    assert (
        max(
            np.linalg.norm(np.asarray(mode["center_arcsec"]) - old_center)
            + 3.0 * np.sqrt(np.linalg.eigvalsh(np.asarray(mode["outward_covariance_arcsec2"]))[-1])
            for mode in slot["per_mode_certificates"]
        )
        > old_union_radius
    )


def test_union_digest_is_deterministic_and_grid_terms_are_separate():
    ensemble, prediction = _four_cell_fixture(scales=(1.0, 1.0, 1.0, 1.25))
    first = _original_family_slot_union_from_prediction(ensemble, prediction)
    second = _original_family_slot_union_from_prediction(ensemble, prediction)
    assert first["digest"] == second["digest"]
    slot = first["slots"][0]
    assert slot["grid_discreteness_components_arcsec"] == {
        "range": slot["grid_discreteness_components_arcsec"]["range"],
        "rate": slot["grid_discreteness_components_arcsec"]["rate"],
    }
    assert slot["measurement_padding_arcsec"] == 0.75
    assert all(mode["nonlinear_outward_scale"] >= 1.0 for mode in slot["per_mode_certificates"])


def test_physical_grid_boundary_is_included_with_one_sided_dilation_and_missing_covariance_fails_closed():
    boundary, boundary_prediction = _four_cell_fixture(indices=((0, 10), (1, 10), (0, 11), (1, 11)))
    result = _original_family_slot_union_from_prediction(boundary, boundary_prediction)
    assert result["status"] == "certified"
    slot = result["slots"][0]
    assert slot["physical_grid_boundary_cells"] == 2
    assert slot["physical_grid_boundary_faces"]["range"] == ["low"]
    assert slot["boundary_uncertainty_components_arcsec"]["range"] > 0.0
    assert len(slot["per_mode_certificates"]) == 4

    missing, missing_prediction = _four_cell_fixture(
        available=np.asarray([[True], [True], [True], [False]])
    )
    result = _original_family_slot_union_from_prediction(missing, missing_prediction)
    assert result["status"] == "insufficient"
    assert "retained_mode_prediction_unavailable" in result["slots"][0]["reasons"]


def test_union_over_two_degrees_is_unavailable_not_squeezed():
    centers = ((-4000.0, -4000.0), (4000.0, -4000.0), (-4000.0, 4000.0), (4000.0, 4000.0))
    ensemble, prediction = _four_cell_fixture(centers=centers)
    result = _original_family_slot_union_from_prediction(ensemble, prediction)
    assert result["status"] == "unavailable"
    assert not result["within_two_degree_corridor"]
    assert result["slots"][0]["minimum_diameter_lower_bound_arcsec"] > 7200.0
    assert result["slots"][0]["status"] == "unavailable"


def test_spherical_offsets_keep_union_coordinates_local_across_ra_wrap():
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    origin = SkyCoord(ra=359.9999 * u.deg, dec=5.0 * u.deg, frame="icrs")
    points = [
        SkyCoord(ra=359.999 * u.deg, dec=5.0 * u.deg, frame="icrs"),
        SkyCoord(ra=0.001 * u.deg, dec=5.0 * u.deg, frame="icrs"),
    ]
    offsets = np.asarray(
        [
            [east.to_value(u.arcsec), north.to_value(u.arcsec)]
            for east, north in (origin.spherical_offsets_to(point) for point in points)
        ]
    )
    assert np.isfinite(offsets).all()
    assert np.linalg.norm(offsets[1] - offsets[0]) < 10.0
