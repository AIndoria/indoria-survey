"""Geometry-only diagnosis of the Stage-I null-control rule.

Everything here consumes sealed predictions and sealed support rectangles only. It never
reads pixels, truth or fit outcomes, and it never changes the approved rule: the validity
predicates are the production ones in :mod:`indoria.phase06.geometry`.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

from .geometry import (
    Rect,
    SlotPrediction,
    _enumerate_translated_offsets,
    _permutation_is_effective,
    _permutation_supported,
)

MINIMUM_PAIR_SPAN_MINUTES = 15.0


def _pairwise_displacements(slots: tuple[SlotPrediction, ...]) -> list[float]:
    return [
        math.hypot(a.x_arcsec - b.x_arcsec, a.y_arcsec - b.y_arcsec)
        for a, b in itertools.combinations(slots, 2)
    ]


def _failure_class(
    slots: tuple[SlotPrediction, ...],
    permutation: tuple[int, ...],
    psf_fwhm_arcsec: float,
) -> str:
    supported = _permutation_supported(slots, permutation)
    effective = _permutation_is_effective(slots, permutation, psf_fwhm_arcsec)
    if supported and effective:
        return "valid"
    if supported:
        return "uncertainty_overlap_or_small_motion_only"
    if effective:
        return "support_only"
    return "both"


def _derangements(count: int) -> list[tuple[int, ...]]:
    return [
        permutation
        for permutation in itertools.permutations(range(count))
        if all(destination != source for destination, source in enumerate(permutation))
    ]


def diagnose_permutation_geometry(
    slots: tuple[SlotPrediction, ...], psf_fwhm_arcsec: float
) -> dict[str, Any]:
    """Classify every derangement of one date's sealed slots under the production rule."""

    counts = {
        "valid": 0,
        "uncertainty_overlap_or_small_motion_only": 0,
        "support_only": 0,
        "both": 0,
    }
    for permutation in _derangements(len(slots)):
        counts[_failure_class(slots, permutation, psf_fwhm_arcsec)] += 1
    displacements = _pairwise_displacements(slots)
    # Minimum displacement the rule needs for one reassigned slot to count as effective.
    required = [max(2.0, psf_fwhm_arcsec, 3.0 * slot.sigma_arcsec) for slot in slots]
    # Of the pairs separated by >= 15 minutes, the largest displacement actually available.
    spanning = [
        math.hypot(a.x_arcsec - b.x_arcsec, a.y_arcsec - b.y_arcsec)
        for a, b in itertools.combinations(slots, 2)
        if abs(a.utc_minutes - b.utc_minutes) >= MINIMUM_PAIR_SPAN_MINUTES
    ]
    return {
        "slots": [
            {
                "slot_id": slot.slot_id,
                "utc_minutes": slot.utc_minutes,
                "center_arcsec": [round(slot.x_arcsec, 3), round(slot.y_arcsec, 3)],
                "three_sigma_acceptance_radius_arcsec": round(3.0 * slot.sigma_arcsec, 3),
                "required_displacement_arcsec": round(required[index], 3),
            }
            for index, slot in enumerate(slots)
        ],
        "total_within_night_displacement_arcsec": round(
            math.hypot(
                slots[-1].x_arcsec - slots[0].x_arcsec, slots[-1].y_arcsec - slots[0].y_arcsec
            ),
            3,
        ),
        "maximum_pairwise_slot_displacement_arcsec": round(max(displacements), 3),
        "maximum_displacement_among_pairs_spanning_15_minutes_arcsec": round(max(spanning), 3),
        "minimum_displacement_required_by_rule_arcsec": round(min(required), 3),
        "maximum_displacement_required_by_rule_arcsec": round(max(required), 3),
        "derangement_count": sum(counts.values()),
        "derangement_classification": counts,
    }


def translated_count(
    target_corridor: Rect, support_by_exposure: dict[str, Rect], *, retain: int = 20
) -> int:
    return _enumerate_translated_offsets(target_corridor, support_by_exposure, retain=retain)[1]


def diagnose_stage1_null_geometry(
    slots_by_date: dict[str, tuple[SlotPrediction, ...]],
    *,
    psf_fwhm_arcsec: float,
    target_corridor_as_used: Rect,
    narrow_prediction_corridor: Rect,
    local_support_by_exposure: dict[str, Rect],
    full_support_by_exposure: dict[str, Rect],
) -> dict[str, Any]:
    """Local-support versus full-product-support counterfactual, plus per-date geometry."""

    def with_support(support_by_exposure: dict[str, Rect]) -> dict[str, tuple[SlotPrediction, ...]]:
        return {
            date: tuple(
                SlotPrediction(
                    slot.slot_id,
                    slot.utc_minutes,
                    slot.x_arcsec,
                    slot.y_arcsec,
                    slot.sigma_arcsec,
                    slot.trail_x_arcsec,
                    slot.trail_y_arcsec,
                    support_by_exposure[slot.slot_id],
                )
                for slot in slots
            )
            for date, slots in slots_by_date.items()
        }

    local_slots = with_support(local_support_by_exposure)
    full_slots = with_support(full_support_by_exposure)
    per_date = {}
    for date in sorted(slots_by_date):
        per_date[date] = {
            "local_512_support": diagnose_permutation_geometry(local_slots[date], psf_fwhm_arcsec),
            "full_product_support": diagnose_permutation_geometry(
                full_slots[date], psf_fwhm_arcsec
            ),
        }

    def joint_valid(slots: dict[str, tuple[SlotPrediction, ...]], key: str) -> int:
        product = 1
        for date in sorted(slots):
            product *= per_date[date][key]["derangement_classification"]["valid"]
        return product

    return {
        "psf_fwhm_arcsec": psf_fwhm_arcsec,
        "per_date": per_date,
        "joint_valid_derangement_tuples_before_deduplication": {
            "local_512_support": joint_valid(local_slots, "local_512_support"),
            "full_product_support": joint_valid(full_slots, "full_product_support"),
        },
        "translated_placement_counts": {
            "as_used_2_degree_target_corridor_local_support": translated_count(
                target_corridor_as_used, local_support_by_exposure
            ),
            "as_used_2_degree_target_corridor_full_product_support": translated_count(
                target_corridor_as_used, full_support_by_exposure
            ),
            "counterfactual_prediction_bounding_corridor_local_support": translated_count(
                narrow_prediction_corridor, local_support_by_exposure
            ),
            "counterfactual_prediction_bounding_corridor_full_product_support": translated_count(
                narrow_prediction_corridor, full_support_by_exposure
            ),
        },
        "counterfactual_note": (
            "Diagnostic only. The as-used rows apply the production 2-degree target corridor; "
            "the prediction-bounding rows show what the frozen lattice would admit if the "
            "corridor were the sealed prediction extent. Full support is each product's actual "
            "synthetic detector WCS footprint; no padded pixels are assumed valid."
        ),
    }
