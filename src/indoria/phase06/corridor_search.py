"""Whole-corridor-set search, controls and narrowing for the amended Package-0 fixture.

A corridor set is one logical search operation. Every cap (64 maxima per exposure, 100,000
hypotheses per stage, K=2) is global across leaves; hypotheses and links are deduplicated by
scientific identity without corridor labels; a link needs one common physical mode; null controls
apply one transformation to the complete set and a single unsupported leaf disqualifies the
mapping; narrowing compares complete certified unions.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from indoria.phase06 import feasibility
from indoria.phase06.contracts import ProvenanceError, SchemaError, canonical_sha256
from indoria.phase06.corridor_set import (
    CorridorSet,
    rectangle_area_deg2,
)
from indoria.phase06.feasibility import (
    HYPOTHESIS_CAP,
    MAXIMA_CAP,
    Peak,
    SearchResult,
    SyntheticNight,
    _leave_one_out,
    run_night_search,
)
from indoria.phase06.geometry import (
    LATTICE_INDEX_MAX,
    LATTICE_INDEX_MIN,
    LATTICE_STEP_ARCSEC,
    EnsembleBundle,
    NullMode,
    NullModeDecision,
    Rect,
    SlotPrediction,
    TimePermutationTrial,
    _arcsec_to_deg,
    _permutation_supported,
    build_time_permutation_trials,
    effectiveness_table,
    ensemble_permutation_effective,
    lattice_offsets,
)

MAX_ALTERNATIVES = feasibility.MAX_ALTERNATIVES


# ------------------------------------------------------------------------------------------------
# Global maxima / hypotheses / links
# ------------------------------------------------------------------------------------------------
def peak_identity(peak: Peak) -> tuple[float, float]:
    return (round(float(peak.x), 6), round(float(peak.y), 6))


def reconcile_peaks(
    peaks_by_leaf: Sequence[Sequence[Peak]], *, cap: int = MAXIMA_CAP
) -> tuple[tuple[Peak, ...], int, bool]:
    """Deduplicate one exposure's peaks across leaves *before* the 64-maxima cap."""
    unique: dict[tuple[float, float], Peak] = {}
    for leaf_peaks in peaks_by_leaf:
        for peak in leaf_peaks:
            key = peak_identity(peak)
            if key not in unique or peak.snr > unique[key].snr:
                unique[key] = peak
    ordered = sorted(unique.values(), key=lambda peak: (-peak.snr, peak.y, peak.x))
    return tuple(ordered[:cap]), len(ordered), len(ordered) > cap


def link_identity(link: dict[str, Any]) -> tuple:
    """Scientific identity of a link: members and the peak chosen in each member (no leaf label)."""
    return (
        tuple(link.get("member_shutter_ids", ())),
        tuple((round(float(x), 6), round(float(y), 6)) for x, y in link.get("member_peak_xy", ())),
        str(link.get("hypothesis_id", "")),
    )


def deduplicate_links(
    links_by_leaf: Sequence[tuple[str, Sequence[dict[str, Any]]]],
) -> tuple[dict[str, Any], ...]:
    """Deduplicate links by member identities, keeping provenance of every contributing leaf."""
    merged: dict[tuple, dict[str, Any]] = {}
    for leaf_id, links in links_by_leaf:
        for link in links:
            key = link_identity(link)
            if key not in merged:
                merged[key] = {**link, "contributing_leaves": []}
            merged[key]["contributing_leaves"].append(leaf_id)
    ordered = sorted(
        merged.values(),
        key=lambda link: (
            tuple(link.get("member_shutter_ids", ())),
            str(link.get("hypothesis_id")),
        ),
    )
    return tuple(
        {**link, "contributing_leaves": sorted(set(link["contributing_leaves"]))}
        for link in ordered
    )


@dataclass(frozen=True)
class LinkFragment:
    leaf_id: str
    shutter_id: str
    utc_minutes: float
    peak_xy: tuple[float, float]
    modes: frozenset[str]


def join_link_fragments(fragments: Sequence[LinkFragment], *, minimum_span_minutes: float = 15.0):
    """Join corridor-local fragments only through one common physical mode.

    Fragments with disjoint mode sets (for example from different leaves) can never form a
    link, however their positions line up. The link modes are the intersection of all members.
    """
    by_mode: dict[str, list[LinkFragment]] = {}
    for fragment in fragments:
        for mode in fragment.modes:
            by_mode.setdefault(mode, []).append(fragment)
    links: dict[tuple, dict[str, Any]] = {}
    for mode, members in sorted(by_mode.items()):
        by_shutter: dict[str, LinkFragment] = {}
        for member in sorted(members, key=lambda m: (m.utc_minutes, m.leaf_id, m.peak_xy)):
            by_shutter.setdefault(member.shutter_id, member)
        ordered = sorted(by_shutter.values(), key=lambda m: m.utc_minutes)
        span = ordered[-1].utc_minutes - ordered[0].utc_minutes if ordered else 0.0
        if len(ordered) < 2 or span < minimum_span_minutes:
            continue
        key = tuple((m.shutter_id, m.peak_xy) for m in ordered)
        common = frozenset.intersection(*(m.modes for m in ordered))
        links[key] = {
            "member_shutter_ids": [m.shutter_id for m in ordered],
            "member_peak_xy": [m.peak_xy for m in ordered],
            "common_modes": sorted(common),
            "contributing_leaves": sorted({m.leaf_id for m in ordered}),
            "hypothesis_id": "common_mode",
        }
    return tuple(links[key] for key in sorted(links))


def global_k(links: Sequence[dict[str, Any]], k: int = MAX_ALTERNATIVES) -> dict[str, Any]:
    """K applies to the deduplicated global link set, never per leaf."""
    unique = deduplicate_links([("global", links)])
    return {
        "links": unique,
        "k": k,
        "status": "ambiguous_overflow" if len(unique) > k else "within_k",
    }


# ------------------------------------------------------------------------------------------------
# Whole-set search over one night
# ------------------------------------------------------------------------------------------------
def run_corridor_set_search(
    night: SyntheticNight,
    leaf_predictions: Sequence[tuple[str, tuple[SlotPrediction, ...]]],
    *,
    hypothesis_offsets_arcsec: tuple[tuple[str, float, float], ...] = (("unresolved", 0.0, 0.0),),
    exposure_indices: tuple[int, ...] | None = None,
    available_exposure_indices: tuple[int, ...] | None = None,
    reused_differences: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[SearchResult, dict[str, Any]]:
    """One logical search over every leaf: shared difference maps, global caps and dedup.

    The leave-one-out maps and per-exposure peaks are computed once (canonical exposure/pixel
    identity processed once); leaves differ only in which predicted regions they match. Maxima,
    hypotheses and K are charged globally, not per leaf.
    """
    if not leaf_predictions:
        raise SchemaError("a corridor-set search requires at least one leaf")
    selected = (
        tuple(range(len(night.times_minutes))) if exposure_indices is None else exposure_indices
    )
    available = selected if available_exposure_indices is None else available_exposure_indices
    reused = _leave_one_out(night, available) if reused_differences is None else reused_differences
    per_leaf: list[tuple[str, SearchResult]] = []
    for leaf_id, predictions in leaf_predictions:
        per_leaf.append(
            (
                leaf_id,
                run_night_search(
                    night,
                    predictions,
                    hypothesis_offsets_arcsec=hypothesis_offsets_arcsec,
                    exposure_indices=selected,
                    available_exposure_indices=available,
                    reused_differences=reused,
                    record_member_peaks=True,
                ),
            )
        )
    peaks_per_exposure = []
    maxima = []
    overflow_exposures = []
    for position, frame in enumerate(selected):
        peaks, count, overflow = reconcile_peaks(
            [r.peaks_per_exposure[position] for _, r in per_leaf]
        )
        peaks_per_exposure.append(peaks)
        maxima.append(count)
        if overflow:
            overflow_exposures.append(frame)
    # The hypothesis ledger is a property of the reconciled peaks, charged once for the set.
    pair_candidates = 0
    counts = [len(peaks) for peaks in peaks_per_exposure]
    for _ in hypothesis_offsets_arcsec:
        pair_candidates += sum(
            counts[i] * counts[j]
            for i, j in itertools.combinations(range(len(selected)), 2)
            if abs(night.times_minutes[selected[i]] - night.times_minutes[selected[j]]) >= 15
        )
    links = deduplicate_links([(leaf_id, result.links) for leaf_id, result in per_leaf])
    censored = sorted({frame for _, result in per_leaf for frame in result.censored_exposures})
    overflow = bool(overflow_exposures) or pair_candidates > HYPOTHESIS_CAP
    first = per_leaf[0][1]
    merged = SearchResult(
        complete=not overflow,
        links=links,
        peaks_per_exposure=tuple(peaks_per_exposure),
        templates_attempted=first.templates_attempted,
        maxima_per_exposure=tuple(maxima),
        hypotheses_evaluated=pair_candidates,
        overflow_exposures=tuple(overflow_exposures),
        censored_exposures=tuple(censored),
        static_raw_snr=first.static_raw_snr,
        static_difference_snr=first.static_difference_snr,
    )
    provenance = {
        "leaves": [leaf_id for leaf_id, _ in per_leaf],
        "per_leaf_link_counts": {leaf_id: len(result.links) for leaf_id, result in per_leaf},
        "per_leaf_censored_exposures": {
            leaf_id: list(result.censored_exposures) for leaf_id, result in per_leaf
        },
        "global_hypotheses_evaluated": pair_candidates,
        "global_maxima_per_exposure": list(maxima),
        "caps": {
            "maxima_per_exposure": MAXIMA_CAP,
            "hypotheses": HYPOTHESIS_CAP,
            "k": MAX_ALTERNATIVES,
        },
        "caps_multiplied_by_leaf_count": False,
        "canonical_pixels_processed_once": True,
    }
    return merged, provenance


# ------------------------------------------------------------------------------------------------
# Whole-set null controls
# ------------------------------------------------------------------------------------------------
def translated_offsets_for_set(
    target_leaf_rects: Sequence[Rect],
    supports_by_exposure: dict[str, Rect],
    *,
    already_used_arcsec: tuple[tuple[float, float], ...] = (),
    minimum_separation_arcsec: float = 0.0,
    retain: int = 20,
) -> tuple[tuple[tuple[float, float], ...], int]:
    """One translation of the complete leaf set; every shifted leaf must be supported everywhere.

    With one leaf this is identical to the approved single-corridor enumeration. A shifted set is
    rejected if *any* shifted leaf overlaps *any* target leaf, is unsupported in *any* exposure, or
    overlaps a previously retained shifted set.
    """
    rects = tuple(target_leaf_rects)
    if (
        not rects
        or any(not isinstance(rect, Rect) for rect in rects)
        or not supports_by_exposure
        or any(not isinstance(v, Rect) for v in supports_by_exposure.values())
        or type(retain) is not int
        or retain <= 0
    ):
        raise SchemaError(
            "whole-set translated-control geometry requires leaves, supports and a cap"
        )
    if (LATTICE_INDEX_MIN, LATTICE_INDEX_MAX, LATTICE_STEP_ARCSEC) != (-120, 120, 30.0):
        raise ProvenanceError("approved translated lattice definition changed")
    candidates: list[tuple[float, float, tuple[Rect, ...]]] = []
    for ix, iy in lattice_offsets():
        dx, dy = ix * LATTICE_STEP_ARCSEC, iy * LATTICE_STEP_ARCSEC
        if ix == 0 and iy == 0:
            continue
        shifted = tuple(rect.translated(dx / 3600.0, dy / 3600.0) for rect in rects)
        if any(rect.overlaps(other) for rect in rects for other in shifted):
            continue
        if any(
            math.hypot(dx - old_x, dy - old_y) < minimum_separation_arcsec
            for old_x, old_y in already_used_arcsec
        ):
            continue
        if not all(
            support.contains(leaf) for support in supports_by_exposure.values() for leaf in shifted
        ):
            continue
        if any(
            leaf.overlaps(rect.translated(*_arcsec_to_deg(*offset)))
            for offset in already_used_arcsec
            for leaf in shifted
            for rect in rects
        ):
            continue
        candidates.append((dx, dy, shifted))
    candidates.sort(key=lambda item: (item[0] ** 2 + item[1] ** 2, item[0], item[1]))
    selected: list[tuple[float, float]] = []
    accepted: list[tuple[Rect, ...]] = []
    for dx, dy, shifted in candidates:
        if any(a.overlaps(b) for previous in accepted for a in shifted for b in previous):
            continue
        selected.append((dx, dy))
        accepted.append(shifted)
        if len(selected) == retain:
            break
    return tuple(selected), len(selected)


def whole_set_bundle(leaf_bundles: Sequence[EnsembleBundle]) -> EnsembleBundle:
    """Concatenate every leaf's modes: effectiveness stays universal over the complete family."""
    first = leaf_bundles[0]
    for bundle in leaf_bundles[1:]:
        if bundle.slot_ids != first.slot_ids or bundle.utc_minutes != first.utc_minutes:
            raise ProvenanceError("corridor-set leaf bundles do not share the sealed slots")
    modes = tuple(mode for b in leaf_bundles for mode in b.mode_ids)
    return EnsembleBundle(
        modes,
        first.slot_ids,
        first.utc_minutes,
        np.concatenate([b.centers_arcsec for b in leaf_bundles], axis=0),
        np.concatenate([b.covariances_arcsec2 for b in leaf_bundles], axis=0),
        np.concatenate([b.available for b in leaf_bundles], axis=0),
        first.supports,
    )


def permutation_supported_for_set(
    leaf_slots: Sequence[tuple[SlotPrediction, ...]], permutation: tuple[int, ...]
) -> bool:
    """A whole-bundle permutation qualifies only if every leaf's reassigned region is supported."""
    return all(_permutation_supported(slots, permutation) for slots in leaf_slots)


def select_whole_set_null_mode(
    *,
    target_leaf_rects: Sequence[Rect],
    support_by_exposure: dict[str, Rect],
    leaf_slots_by_date: dict[str, Sequence[tuple[SlotPrediction, ...]]],
    leaf_bundles_by_date: dict[str, Sequence[EnsembleBundle]],
    queue_digest: str,
    psf_fwhm_arcsec: float,
    already_used_arcsec: tuple[tuple[float, float], ...] = (),
    minimum_separation_arcsec: float = 0.0,
) -> NullModeDecision:
    """Mapping-level target/null equivalence for a corridor set (translated, then permutation)."""
    translated, count = translated_offsets_for_set(
        target_leaf_rects,
        support_by_exposure,
        already_used_arcsec=already_used_arcsec,
        minimum_separation_arcsec=minimum_separation_arcsec,
    )
    trials: tuple[TimePermutationTrial, ...] = ()
    stop_reason = None
    if count >= 10:
        mode = NullMode.TRANSLATED
    else:
        dates = sorted(leaf_slots_by_date)
        representative = {date: leaf_slots_by_date[date][0] for date in dates}
        ensembles = {date: whole_set_bundle(leaf_bundles_by_date[date]) for date in dates}
        trials = build_time_permutation_trials(
            representative,
            queue_digest=queue_digest,
            psf_fwhm_arcsec=psf_fwhm_arcsec,
            retain=20,
            ensembles=ensembles,
            support_predicate=lambda date, permutation: permutation_supported_for_set(
                leaf_slots_by_date[date], permutation
            ),
        )
        if len(trials) >= 10:
            mode = NullMode.TIME_PERMUTATION
        else:
            mode = NullMode.STOP
            stop_reason = "fewer_than_ten_valid_translated_and_time_permutation_trials"
    payload = {
        "mode": mode.value,
        "target_leaf_rects": [rect.as_json() for rect in target_leaf_rects],
        "support_by_exposure": {k: v.as_json() for k, v in sorted(support_by_exposure.items())},
        "translated_offsets_arcsec": [list(value) for value in translated],
        "permutation_trial_ids": [trial.trial_id for trial in trials],
        "stop_reason": stop_reason,
        "whole_set": True,
    }
    return NullModeDecision(
        mode=mode,
        translated_offsets_arcsec=translated,
        permutation_trials=trials,
        decision_sha256=canonical_sha256(payload),
        translated_feasible_count=count,
        valid_permutation_count=len(trials),
        stop_reason=stop_reason,
    )


def whole_set_permutation_effective(
    leaf_bundles: Sequence[EnsembleBundle], permutation: tuple[int, ...], psf_fwhm_arcsec: float
) -> bool:
    bundle = whole_set_bundle(leaf_bundles)
    table = effectiveness_table(bundle, psf_fwhm_arcsec, 0.25)
    return ensemble_permutation_effective(bundle, permutation, psf_fwhm_arcsec, table=table)


# ------------------------------------------------------------------------------------------------
# Stage II representation and narrowing
# ------------------------------------------------------------------------------------------------
def stage2_representation(
    single_corridor_certified: bool,
    corridor_set: CorridorSet | None,
) -> dict[str, Any]:
    """Keep the single-corridor path whenever it certifies; otherwise require a complete set."""
    if single_corridor_certified:
        return {"representation": "single_corridor", "status": "certified", "reasons": []}
    if corridor_set is None:
        return {
            "representation": "corridor_set",
            "status": "unavailable",
            "reasons": ["stage2_family_lacks_verified_physical_grid_mapping"],
        }
    return {
        "representation": "corridor_set",
        "status": "certified" if corridor_set.all_leaves_certified() else "unavailable",
        "reasons": list(corridor_set.reasons or corridor_set.set_reasons),
    }


def complete_union_area_deg2(corridor_set: CorridorSet) -> float | None:
    """Deduplicated metadata-rectangle union area, only for a complete certified set."""
    if not corridor_set.all_leaves_certified():
        return None
    return rectangle_area_deg2([leaf.metadata_rectangle for leaf in corridor_set.leaves])


def compare_complete_unions(
    before: Sequence[CorridorSet | float | None],
    after: Sequence[CorridorSet | float | None],
    *,
    relative_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Narrowing on the same governed block domain using complete certified unions only.

    Entries are corridor sets or (for an unpartitioned single-corridor block) a certified area in
    square degrees. Any missing or partial union leaves the block unresolved: a favourable leaf
    cannot establish narrowing and no leaf is ever omitted.
    """
    if len(before) != len(after) or not before:
        raise SchemaError("narrowing requires the same non-empty governed block domain")
    strictly, unresolved, larger = 0, [], 0
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        old_area = complete_union_area_deg2(old) if isinstance(old, CorridorSet) else old
        new_area = complete_union_area_deg2(new) if isinstance(new, CorridorSet) else new
        if old_area is None or new_area is None:
            unresolved.append(index)
            continue
        slack = relative_tolerance * max(old_area, new_area)
        if new_area < old_area - slack:
            strictly += 1
        elif new_area > old_area + slack:
            larger += 1
    narrowed = not unresolved and strictly >= 1 and larger == 0
    reasons = []
    if unresolved:
        reasons.append("partial_or_uncertifiable_union_cannot_establish_narrowing")
    return {
        "narrowed": narrowed,
        "strictly_smaller_blocks": strictly,
        "larger_blocks": larger,
        "unresolved_blocks": unresolved,
        "reasons": reasons,
    }
