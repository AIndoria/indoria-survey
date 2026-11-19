"""Geometry-only null diagnosis uses the production validity predicates."""

from __future__ import annotations

from indoria.phase06.geometry import Rect, SlotPrediction, build_time_permutation_trials
from indoria.phase06.null_geometry import diagnose_permutation_geometry


def _slots(step_arcsec: float, sigma: float, half_width_deg: float) -> tuple[SlotPrediction, ...]:
    support = Rect(-half_width_deg, half_width_deg, -half_width_deg, half_width_deg)
    return tuple(
        SlotPrediction(
            f"2026-09-14-{i:02d}", 7.5 + 15.0 * i, step_arcsec * i, 0.0, sigma, 2.0, 0.4, support
        )
        for i in range(6)
    )


def test_overlap_dominated_case_has_no_valid_derangement():
    slots = _slots(6.0, 70.0, 0.4)  # 30" across the night against a 210" acceptance radius
    result = diagnose_permutation_geometry(slots, 2.5)
    counts = result["derangement_classification"]
    assert counts["valid"] == 0
    assert counts["uncertainty_overlap_or_small_motion_only"] == 265
    assert sum(counts.values()) == 265


def test_classification_agrees_with_production_trial_builder():
    slots = _slots(100.0, 10.0, 0.4)
    counts = diagnose_permutation_geometry(slots, 2.5)["derangement_classification"]
    trials = build_time_permutation_trials(
        {"2026-09-14": slots}, queue_digest="0" * 64, psf_fwhm_arcsec=2.5, retain=1000
    )
    assert len(trials) == counts["valid"] > 0


def test_support_only_failures_are_separated():
    slots = _slots(100.0, 10.0, 0.05)  # support +/-180" cannot hold 500" of track
    counts = diagnose_permutation_geometry(slots, 2.5)["derangement_classification"]
    assert counts["support_only"] + counts["both"] > 0
    assert counts["valid"] < 265
