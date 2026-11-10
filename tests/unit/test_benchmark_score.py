import numpy as np
import pytest

from indoria.benchmark.score import (
    _assign_tracklets,
    _maximum_cardinality_minimum_distance,
    _velocity_residual_matrix,
    _weighted_truth_velocity,
    angular_separation_arcsec,
    match_detections,
    recovery,
)


def test_spherical_matching_handles_ra_wrap_and_one_to_one():
    r = match_detections([{"ra_deg": 359.9998, "dec_deg": 0}], [{"ra_deg": 0.0002, "dec_deg": 0}])
    assert len(r["matches"]) == 1 and 1.4 < r["matches"][0]["separation_arcsec"] < 1.5
    assert angular_separation_arcsec(10, 70, 10.0001, 70) < 0.2


def test_unique_assignment_and_unmatched_accounting():
    t = [{"ra_deg": 1, "dec_deg": 0}, {"ra_deg": 2, "dec_deg": 0}]
    c = [{"ra_deg": 1.0001, "dec_deg": 0}]
    r = match_detections(t, c, radius_arcsec=1)
    assert len(r["matches"]) == 1 and len(r["unmatched_truth"]) == 1


def test_no_astrometric_match_and_no_tracklet_recovery_are_preserved():
    result = match_detections(
        [{"ra_deg": 1.0, "dec_deg": 0.0}],
        [{"ra_deg": 2.0, "dec_deg": 0.0}],
        radius_arcsec=2.0,
    )
    assert result["matches"] == []
    assert result["unmatched_truth"] == [0]
    assert result["unmatched_candidates"] == [0]
    assert not recovery([], exposure_count=6, span_minutes=50.0)


def test_recovery_needs_four_truth_members_and_span():
    rows = [{"truth_match": True, "exposure_id": str(i)} for i in range(4)]
    assert recovery(rows, 4, 20)
    assert not recovery(rows[:3], 4, 30)


def test_velocity_residual_matrix_has_stable_empty_single_and_multiple_shapes():
    empty = _velocity_residual_matrix([])
    assert empty.shape == (0, 2)

    one = _velocity_residual_matrix([{"velocity_residual_east_north_arcsec_min": [3.0, 4.0]}])
    assert one.shape == (1, 2)
    np.testing.assert_array_equal(one, [[3.0, 4.0]])

    many = _velocity_residual_matrix(
        [
            {"velocity_residual_east_north_arcsec_min": [3.0, 4.0]},
            {"velocity_residual_east_north_arcsec_min": [-1.0, 2.0]},
            {"velocity_residual_east_north_arcsec_min": None},
        ]
    )
    assert many.shape == (2, 2)
    np.testing.assert_array_equal(many, [[3.0, 4.0], [-1.0, 2.0]])
    expected_rms = np.sqrt(np.mean(np.sum(many**2, axis=1)))
    assert expected_rms == np.sqrt((25.0 + 5.0) / 2.0)


@pytest.mark.parametrize("value", ([1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], [1.0, np.nan]))
def test_velocity_residual_matrix_rejects_malformed_or_nonfinite_vectors(value):
    with pytest.raises(ValueError, match="velocity residual must be"):
        _velocity_residual_matrix([{"velocity_residual_east_north_arcsec_min": value}])


def test_zero_velocity_residual_is_preserved_as_zero_vector():
    result = _velocity_residual_matrix([{"velocity_residual_east_north_arcsec_min": [0.0, 0.0]}])
    assert result.shape == (1, 2)
    np.testing.assert_array_equal(result, [[0.0, 0.0]])
    assert np.sqrt(np.mean(np.sum(result**2, axis=1))) == 0.0


def test_detection_assignment_maximizes_valid_edge_count_before_distance():
    # A raw-distance Hungarian assignment could choose one very close edge and
    # one just-outside edge (total 1.01) instead of two valid 0.99 edges (1.98).
    # The actual valid-edge graph admits a cardinality-two assignment.
    valid = np.array([[True, True], [False, True]])
    distance = np.array([[0.99, 0.0], [1.01, 0.99]])
    rows, cols = _maximum_cardinality_minimum_distance(valid, distance, 1.0)
    assert sum(j < 2 and valid[i, j] for i, j in zip(rows, cols, strict=True)) == 2
    assert set(zip(rows.tolist(), cols.tolist(), strict=True)) == {(0, 0), (1, 1)}


def test_tracklet_assignment_credits_each_tracklet_to_at_most_one_truth():
    edges = {
        ("truth-a", "tracklet-1"): {"matched_members": 6, "residual_cost_arcsec2": 1.0},
        ("truth-b", "tracklet-1"): {"matched_members": 5, "residual_cost_arcsec2": 0.01},
        ("truth-b", "tracklet-2"): {"matched_members": 4, "residual_cost_arcsec2": 0.2},
    }
    assignment = _assign_tracklets(["truth-a", "truth-b"], edges)
    assert assignment == {"truth-a": "tracklet-1", "truth-b": "tracklet-2"}
    assert len(set(assignment.values())) == len(assignment)


def test_truth_velocity_uses_weighted_fit_at_requested_tangent_origin():
    rows = []
    for i, (time_min, east_arcsec, sigma) in enumerate(
        [(0, 0.0, 0.02), (10, 1.0, 0.02), (20, 2.0, 0.02), (30, 5.0, 1.0)]
    ):
        rows.append(
            {
                "time_tai_mjd": 60000.0 + time_min / 1440.0,
                "truth": {
                    "ra_deg": east_arcsec / 3600.0,
                    "dec_deg": 0.0,
                    "ellipse_major_3sigma_arcsec": sigma * 3,
                    "ellipse_minor_3sigma_arcsec": sigma * 3,
                    "ellipse_theta_deg": 0.0,
                },
            }
        )
    fit = _weighted_truth_velocity(rows, (0.0, 0.0))
    assert fit["status"] == "success"
    assert fit["fit_method"] == "generalized_least_squares_formal_truth_covariance"
    assert abs(fit["velocity_east_north_arcsec_min"][0] - 0.1) < 0.01
    assert fit["tangent_origin_icrs_deg"] == [0.0, 0.0]
    assert len(fit["curvature_residuals_east_north_arcsec"]) == 4
