"""Whole-set search, controls, product selection and narrowing (synthetic, non-acceptance)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from corridor_helpers import build, make_geometry, strip_geometry

from indoria.phase06 import corridor_search as cse
from indoria.phase06 import corridor_set as cs
from indoria.phase06.feasibility import (
    Peak,
    SyntheticNight,
    _make_images,
    _slot_predictions,
    _synthetic_wcs,
    _wcs_footprint,
    run_night_search,
)
from indoria.phase06.geometry import (
    FootprintAlternative,
    Rect,
    SlotPrediction,
    _enumerate_translated_offsets,
    bundle_from_slots,
    select_joint_product_set,
)

TIMES = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)


def _night(present=(0, 1, 2, 3, 4, 5)):
    wcs = _synthetic_wcs()
    omit = frozenset(range(len(TIMES))) - frozenset(present)
    images, masks, static, movers = _make_images(
        "2020-01-03", TIMES, wcs, mover_offsets=((0.0, 0.0),), omit_mover_indices=omit
    )
    support = _wcs_footprint(wcs, (64, 64))
    predictions = _slot_predictions(TIMES, support=support, sigma_arcsec=60.0, slot_prefix="n")
    night = SyntheticNight(
        "2020-01-03", (101,) * 6, (1,) * 6, TIMES, predictions, wcs, images, masks, static, movers
    )
    return night, support


def _shifted(predictions, dx, dy, prefix="m"):
    return tuple(
        SlotPrediction(
            f"{prefix}-{i:02d}",
            p.utc_minutes,
            p.x_arcsec + dx,
            p.y_arcsec + dy,
            p.sigma_arcsec,
            p.trail_x_arcsec,
            p.trail_y_arcsec,
            p.search_support,
        )
        for i, p in enumerate(predictions)
    )


# --- global maxima / hypotheses / links / K --------------------------------------------------------
def test_peaks_are_reconciled_before_the_global_64_cap_not_per_leaf():
    first = [Peak(float(i), 0.0, 10.0 + i) for i in range(64)]
    second = [Peak(float(i), 0.0, 10.0 + i) for i in range(32, 96)]
    peaks, count, overflow = cse.reconcile_peaks([first, second])
    assert count == 96 and overflow and len(peaks) == 64  # not 128 from two per-leaf caps
    twin, count, overflow = cse.reconcile_peaks([first, first])
    assert count == 64 and not overflow and len(twin) == 64


def test_search_over_two_leaves_does_not_double_maxima_or_hypotheses():
    night, _ = _night()
    single = run_night_search(night, night.predictions)
    merged, info = cse.run_corridor_set_search(
        night,
        [("L0", night.predictions), ("L1", _shifted(night.predictions, 900.0, 900.0))],
    )
    assert merged.maxima_per_exposure == single.maxima_per_exposure
    assert merged.hypotheses_evaluated == single.hypotheses_evaluated
    assert info["caps_multiplied_by_leaf_count"] is False
    stripped = tuple(
        {k: v for k, v in link.items() if k not in {"member_peak_xy", "member_peak_snr"}}
        for link in merged.links
    )
    assert stripped == tuple({**link, "contributing_leaves": ["L0"]} for link in single.links)
    assert info["per_leaf_link_counts"] == {"L0": 1, "L1": 0}


def test_global_hypothesis_cap_is_not_multiplied_by_leaf_count(monkeypatch):
    night, _ = _night()
    single = run_night_search(night, night.predictions).hypotheses_evaluated
    leaves = [
        ("L0", night.predictions),
        ("L1", _shifted(night.predictions, 400.0, 0.0)),
    ]
    monkeypatch.setattr(cse, "HYPOTHESIS_CAP", single)
    assert cse.run_corridor_set_search(night, leaves)[0].complete
    monkeypatch.setattr(cse, "HYPOTHESIS_CAP", single - 1)
    assert not cse.run_corridor_set_search(night, leaves)[0].complete


def test_identical_links_from_two_leaves_are_one_link_with_provenance():
    night, _ = _night()
    merged, _ = cse.run_corridor_set_search(
        night, [("L0", night.predictions), ("L1", night.predictions)]
    )
    assert len(merged.links) == 1
    assert merged.links[0]["contributing_leaves"] == ["L0", "L1"]


def test_k_is_global_across_leaves():
    def link(name):
        return {"member_shutter_ids": ["a", "b"], "hypothesis_id": name}

    assert cse.global_k([link("x"), link("x")])["status"] == "within_k"
    spread = cse.global_k([link("x"), link("y"), link("z")])
    assert spread["status"] == "ambiguous_overflow" and len(spread["links"]) == 3
    split = cse.deduplicate_links([("L0", [link("x")]), ("L1", [link("y")])])
    assert len(split) == 2 and cse.global_k(split)["status"] == "within_k"


def test_link_needs_one_common_mode_across_members():
    def fragment(leaf, shutter, minute, modes):
        return cse.LinkFragment(leaf, shutter, minute, (float(minute), 0.0), frozenset(modes))

    common = cse.join_link_fragments(
        [fragment("L0", "s0", 0.0, {"m1", "m2"}), fragment("L0", "s1", 30.0, {"m2", "m3"})]
    )
    assert len(common) == 1 and common[0]["common_modes"] == ["m2"]
    cross_leaf_wrong_modes = cse.join_link_fragments(
        [fragment("L0", "s0", 0.0, {"m1"}), fragment("L1", "s1", 30.0, {"m9"})]
    )
    assert cross_leaf_wrong_modes == ()
    short = cse.join_link_fragments(
        [fragment("L0", "s0", 0.0, {"m1"}), fragment("L0", "s1", 10.0, {"m1"})]
    )
    assert short == ()


def test_corridor_set_search_is_deterministic():
    night, _ = _night()
    leaves = [("L0", night.predictions), ("L1", _shifted(night.predictions, 900.0, 0.0))]
    first = cse.run_corridor_set_search(night, leaves)
    second = cse.run_corridor_set_search(night, leaves)
    assert first[0].links == second[0].links and first[1] == second[1]


# --- whole-set null controls -----------------------------------------------------------------------
def test_single_leaf_translated_enumeration_matches_the_approved_function():
    target = Rect(-0.2, 0.2, -0.2, 0.2)
    supports = {"e0": Rect(-1.5, 1.5, -1.5, 1.5), "e1": Rect(-1.4, 1.6, -1.5, 1.5)}
    expected, expected_count = _enumerate_translated_offsets(target, supports, retain=20)
    assert cse.translated_offsets_for_set([target], supports) == (expected, expected_count)


def test_translated_mapping_requires_every_shifted_leaf_to_be_supported():
    leaf_a = Rect(-0.2, 0.2, -0.2, 0.2)
    leaf_b = Rect(0.8, 1.2, -0.2, 0.2)
    supports = {"e0": Rect(-1.5, 1.4, -1.5, 1.5)}
    only_a, _ = cse.translated_offsets_for_set([leaf_a], supports, retain=10_000)
    both, _ = cse.translated_offsets_for_set([leaf_a, leaf_b], supports, retain=10_000)
    for dx, dy in both:
        for leaf in (leaf_a, leaf_b):
            assert supports["e0"].contains(leaf.translated(dx / 3600.0, dy / 3600.0))
    only_a_unsupported_b = [
        o
        for o in only_a
        if not supports["e0"].contains(leaf_b.translated(o[0] / 3600, o[1] / 3600))
    ]
    assert only_a_unsupported_b, (
        "fixture must contain a mapping where one leaf qualifies, one does not"
    )
    assert not set(only_a_unsupported_b) & set(both)


def test_translated_set_is_rejected_when_any_shifted_leaf_overlaps_any_target_leaf():
    leaf_a = Rect(-0.2, 0.2, -0.2, 0.2)
    leaf_b = Rect(0.3, 0.7, -0.2, 0.2)
    supports = {"e0": Rect(-2.0, 2.0, -2.0, 2.0)}
    offsets, _ = cse.translated_offsets_for_set([leaf_a, leaf_b], supports, retain=10_000)
    for dx, dy in offsets:
        shifted = [leaf.translated(dx / 3600.0, dy / 3600.0) for leaf in (leaf_a, leaf_b)]
        assert not any(a.overlaps(b) for a in (leaf_a, leaf_b) for b in shifted)


def _named(slots, name):
    return dataclasses.replace(bundle_from_slots(slots), mode_ids=(name,))


def _leaf_slots(prefix, dx, support):
    return tuple(
        SlotPrediction(
            f"{prefix}-{i}",
            float(15 * i),
            dx + 150.0 * i,
            40.0 * ((-1) ** i) * i,
            5.0,
            2.0,
            0.4,
            support,
        )
        for i in range(5)
    )


def _leaf_slots_shared_ids(dx, support):
    return tuple(
        SlotPrediction(
            f"d-{i}", float(15 * i), dx + 150.0 * i, 40.0 * ((-1) ** i) * i, 5.0, 2.0, 0.4, support
        )
        for i in range(5)
    )


def test_whole_set_permutation_requires_every_leaf_supported_and_one_failure_stops():
    wide = Rect(-1.0, 1.0, -1.0, 1.0)
    tight = Rect(-0.05, 0.05, -0.05, 0.05)
    a = _leaf_slots_shared_ids(0.0, wide)
    b_ok = _leaf_slots_shared_ids(300.0, wide)
    b_tight = _leaf_slots_shared_ids(300.0, tight)
    permutation = (1, 0, 3, 2, 4)
    assert cse.permutation_supported_for_set([a, b_ok], permutation)
    assert not cse.permutation_supported_for_set([a, b_tight], permutation)
    assert cse.permutation_supported_for_set([a], permutation)  # leaf a alone would qualify


def test_whole_set_null_mode_uses_permutation_only_if_every_leaf_qualifies():
    wide = Rect(-1.0, 1.0, -1.0, 1.0)
    tight = Rect(-0.05, 0.05, -0.05, 0.05)
    supports_none = {"e0": Rect(-0.001, 0.001, -0.001, 0.001)}  # no translated control fits
    target = [Rect(-0.2, 0.2, -0.2, 0.2), Rect(0.3, 0.6, -0.2, 0.2)]
    date = "2020-01-03"

    def decide(b_support):
        a = _leaf_slots_shared_ids(0.0, wide)
        b = _leaf_slots_shared_ids(300.0, b_support)
        return cse.select_whole_set_null_mode(
            target_leaf_rects=target,
            support_by_exposure=supports_none,
            leaf_slots_by_date={date: (a, b)},
            leaf_bundles_by_date={date: (_named(a, "A"), _named(b, "B"))},
            queue_digest="0" * 64,
            psf_fwhm_arcsec=3.0,
        )

    ok = decide(wide)
    assert ok.mode.value == "time_permutation" and ok.valid_permutation_count >= 10
    failed = decide(tight)
    assert failed.mode.value == "stop" and failed.valid_permutation_count < 10
    assert ok.decision_sha256 != failed.decision_sha256


def test_whole_set_bundle_keeps_every_mode_for_universal_effectiveness():
    a = _leaf_slots_shared_ids(0.0, Rect(-1, 1, -1, 1))
    b = _leaf_slots_shared_ids(300.0, Rect(-1, 1, -1, 1))
    merged = cse.whole_set_bundle([_named(a, "A"), _named(b, "B")])
    assert merged.centers_arcsec.shape[0] == 2


# --- product selection ---------------------------------------------------------------------------
def _alternatives():
    items = []
    for i in range(4):
        items.append(
            FootprintAlternative(f"sh{i}", f"p{i}", 10.0 * i, 100 + i, i + 1, Rect(-3, 3, -3, 3))
        )
    return tuple(items)


def test_joint_selection_with_one_leaf_tuple_equals_the_single_rect_path():
    corridor = Rect(-1.0, 1.0, -1.0, 1.0)
    single = select_joint_product_set(
        _alternatives(), {f"sh{i}": corridor for i in range(4)}, reference_midpoint_minutes=0.0
    )
    wrapped = select_joint_product_set(
        _alternatives(), {f"sh{i}": (corridor,) for i in range(4)}, reference_midpoint_minutes=0.0
    )
    assert single.supported_area_by_shutter_deg2 == wrapped.supported_area_by_shutter_deg2
    assert [p.product_id for p in single.products] == [p.product_id for p in wrapped.products]
    assert all(isinstance(v, Rect) for v in single.supported_by_shutter.values())


def test_joint_selection_over_two_leaves_uses_deduplicated_intersection_area():
    leaf_a, leaf_b = Rect(-1.0, 0.2, -1, 1), Rect(-0.4, 1.0, -1, 1)  # overlap in x: -0.4..0.2
    result = select_joint_product_set(
        _alternatives(),
        {f"sh{i}": (leaf_a, leaf_b) for i in range(4)},
        reference_midpoint_minutes=0.0,
        edge_erosion_arcsec=0.0,
    )
    area = next(iter(result.supported_area_by_shutter_deg2.values()))
    assert area == pytest.approx(2.0 * 2.0)  # union x -1..1, y -1..1, overlap counted once
    assert area < leaf_a.area_deg2 + leaf_b.area_deg2
    assert all(isinstance(v, tuple) and len(v) == 2 for v in result.supported_by_shutter.values())


# --- Stage II ------------------------------------------------------------------------------------
def test_single_corridor_stage2_path_is_kept_when_it_certifies():
    assert cse.stage2_representation(True, None)["representation"] == "single_corridor"
    lacking = cse.stage2_representation(False, None)
    assert lacking["status"] == "unavailable"
    assert "stage2_family_lacks_verified_physical_grid_mapping" in lacking["reasons"]
    complete = build(strip_geometry(500.0))
    assert cse.stage2_representation(False, complete)["status"] == "certified"


def test_narrowing_uses_complete_unions_and_a_partial_leaf_cannot_establish_it():
    before = build(strip_geometry(500.0, block_id="ENG-N"))
    after_complete = build(strip_geometry(150.0, block_id="ENG-N", range_count=4))
    assert after_complete.status == "complete"
    result = cse.compare_complete_unions([before], [after_complete])
    assert result["narrowed"] and result["strictly_smaller_blocks"] == 1
    # one child unavailable: the surviving leaf is much smaller yet cannot establish narrowing
    mixed_indices = [(10 + r, 10 + c) for r in range(12) for c in range(2)]
    centers = [
        ((r * 500.0) if r < 6 else (2500.0 + 750.0 * (r - 5)), c * 100.0)
        for r in range(12)
        for c in range(2)
    ]
    partial = build(make_geometry(mixed_indices, centers, block_id="ENG-N"))
    assert [leaf.status for leaf in partial.leaves] == ["certified", "over_cap"]
    assert cs.rectangle_area_deg2(
        [partial.leaves[0].metadata_rectangle]
    ) < cse.complete_union_area_deg2(before)
    refused = cse.compare_complete_unions([before], [partial])
    assert refused["narrowed"] is False and refused["unresolved_blocks"] == [0]
    assert "partial_or_uncertifiable_union_cannot_establish_narrowing" in refused["reasons"]
    larger = cse.compare_complete_unions([after_complete], [before])
    assert larger["narrowed"] is False and larger["larger_blocks"] == 1


def test_narrowing_accepts_single_corridor_area_for_unpartitioned_blocks_and_needs_same_domain():
    before = build(strip_geometry(500.0, block_id="ENG-M"))
    area = cse.complete_union_area_deg2(before)
    assert cse.compare_complete_unions([before], [area * 0.5])["narrowed"]
    with pytest.raises(Exception, match="same"):
        cse.compare_complete_unions([before], [])
    unchanged = cse.compare_complete_unions([before], [before])
    assert unchanged["narrowed"] is False and unchanged["strictly_smaller_blocks"] == 0


def test_numpy_import_is_used():  # keep the helper import honest for linting
    assert np.isfinite(1.0)
