from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from indoria.phase06.geometry import NullMode
from indoria.phase06.null_feasibility_study import (
    _binding_mode_boundary_ledger,
    _classify,
    _noise_pair_comparison,
    _recount_matches_selector,
    _roster,
)
from indoria.phase06.null_feasibility_truth import (
    NOISE_B_CELLS,
    NOISE_B_INTEGER_MATRIX,
    NOISE_B_SHA256,
    ordered_primary_grid,
    verify_frozen_inputs,
)


def _certified_geometry():
    return {
        "dates": {
            date: {
                "union": {"status": "certified", "within_two_degree_corridor": True},
                "metadata": {"calibration_passed": True},
            }
            for date in ("2026-09-14", "2026-09-16")
        }
    }


def _complete_record(*, q=1.1, valid=10, status="time_permutation"):
    return {
        "identity": {"status": "complete"},
        "truth": {"validity": "valid"},
        "fits": {"256": {"covariance_status_counts": {"ok": 5, "unavailable": 0}}},
        "geometry": _certified_geometry(),
        "null": {
            "null_mode": status,
            "production_valid_time_permutation_count": valid,
            "translated_placement_count": 0,
            "support_only_combined_count": 12,
            "minimum_Q_m_overall": q,
            "recount_matches": True,
            "binding_mode": {
                "boundary_ledger": {"status": "resolved", "boundary_class": "interior"},
                "binding_mode_blocks_every_supported_mapping": True,
            },
        },
    }


def test_study_grid_noise_and_roster_are_frozen():
    assert verify_frozen_inputs() == {
        "primary_grid_sha256": "2f7e609ebfd6ae37e5d1f6ce0ffcd85c26df525a026b766dd41669be1d8fe4a9",
        "noise_a_sha256": "6e08f6c29b89c689ff43b1b606b2c99be7c151753b4909ed1959696a5b9feb68",
        "noise_b_sha256": NOISE_B_SHA256,
    }
    assert [cell.cell_id for cell in ordered_primary_grid()] == [f"N{i:02d}" for i in range(1, 37)]
    roster = _roster()
    assert len(roster) == 44
    assert [cell.cell_id for cell, noise in roster[-8:] if noise == "B"] == list(NOISE_B_CELLS)
    assert all(noise == "A" for _, noise in roster[:36])
    assert tuple(map(tuple, NOISE_B_INTEGER_MATRIX)) == (
        (484760245676, -1002313904286),
        (2247208226706, 860555686174),
        (-68848914144, 312026427210),
        (-153496696359, -183201444696),
    )


def test_classification_enforces_complete_geometry_and_covariance():
    assert _classify(_complete_record()) == "robust-pass"

    structural = _complete_record(q=0.90, valid=0, status="stop")
    structural["null"]["binding_mode"]["boundary_ledger"]["status"] = "unresolved"
    assert _classify(structural) == "threshold/other"

    structural["null"]["binding_mode"]["boundary_ledger"]["status"] = "resolved"
    structural["fits"]["256"]["covariance_status_counts"]["unavailable"] = 1
    assert _classify(structural) == "threshold/other"


def test_noise_comparison_handles_missing_q_and_detects_boundary_change():
    a = _complete_record(q=0.94, valid=9, status="stop")
    b = _complete_record(q=0.96, valid=9, status="stop")
    a["null"]["minimum_Q_m_overall"] = None
    result = _noise_pair_comparison(a, b)
    assert result["material_change"] is False
    assert result["comparable"] is False
    assert result["delta_Q_absolute"] is None

    a["null"]["minimum_Q_m_overall"] = 0.94
    result = _noise_pair_comparison(a, b)
    assert result["material_change"] is True
    assert result["predicates"]["Q_le_0_95_boundary_changed"] is True


def test_noise_pair_requires_identical_frozen_truth():
    a = _complete_record()
    b = _complete_record()
    a["truth"]["state_sha256"] = "a" * 64
    b["truth"]["state_sha256"] = "b" * 64
    result = _noise_pair_comparison(a, b)
    assert result["comparable"] is False
    assert result["predicates"] == {"frozen_truth_identity_mismatch": True}


def test_recount_must_match_even_when_translated_controls_win():
    selector = SimpleNamespace(mode=NullMode.TRANSLATED, permutation_trials=())
    assert not _recount_matches_selector(selector, {"production_recount_matches": False})


def test_permutation_selector_ids_must_match_independent_recount():
    selector = SimpleNamespace(
        mode=NullMode.TIME_PERMUTATION,
        permutation_trials=(SimpleNamespace(trial_id="trial-a"),),
    )
    assert _recount_matches_selector(
        selector,
        {"production_recount_matches": True, "production_recount_trial_ids": ["trial-a"]},
    )
    assert not _recount_matches_selector(
        selector,
        {"production_recount_matches": True, "production_recount_trial_ids": ["trial-b"]},
    )


def test_boundary_ledger_marks_unqueried_physical_grid_exterior_unresolved():
    retained = np.zeros((3, 3), dtype=bool)
    retained[0, 1] = True
    retained[1, 1] = True
    retained[0, 0] = True
    retained[0, 2] = True
    statuses = tuple("rejected" for _ in range(9))
    failures = tuple("original_joint_chi2_gate" for _ in range(9))
    screen = SimpleNamespace(
        resolution=3,
        retained_mask=retained,
        diagnostic_chi2=np.full((3, 3), 30.0),
        diagnostic_ranks=np.full((3, 3), 4),
        diagnostic_statuses=statuses,
        diagnostic_failures=failures,
        chi2_min=0.0,
        retained=(),
    )
    ensemble = SimpleNamespace(fine=screen)
    cell = SimpleNamespace(range_index=0, rate_index=1)
    result = _binding_mode_boundary_ledger(ensemble, cell)
    assert result["status"] == "unresolved"
    assert result["boundary_class"] == "low_range"
    assert result["missing_neighbor_coverage_affects_causal_attribution"] is True
    assert any(row["status"] == "outside_frozen_grid" for row in result["unresolved_neighbors"])


def test_numerical_or_fit_exclusion_does_not_resolve_boundary_neighbor():
    retained = np.zeros((3, 3), dtype=bool)
    retained[1, 1] = True
    statuses = ["supported"] * 9
    failures = [None] * 9
    statuses[2 * 3 + 1] = "insufficient"
    failures[2 * 3 + 1] = "unconstrained_angular_direction"
    screen = SimpleNamespace(
        resolution=3,
        retained_mask=retained,
        diagnostic_chi2=np.zeros((3, 3)),
        diagnostic_ranks=np.full((3, 3), 3),
        diagnostic_statuses=tuple(statuses),
        diagnostic_failures=tuple(failures),
        chi2_min=0.0,
        retained=(),
    )
    result = _binding_mode_boundary_ledger(
        SimpleNamespace(fine=screen), SimpleNamespace(range_index=1, rate_index=1)
    )
    assert result["status"] == "unresolved"
    assert any(
        row.get("reason") == "fit_or_numerical_exclusion_not_causally_resolved"
        for row in result["unresolved_neighbors"]
    )
