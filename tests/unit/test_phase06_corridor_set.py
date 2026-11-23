"""Engineering regressions for the bounded multi-corridor representation (synthetic geometry)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from corridor_helpers import CHART, IDENTITY, build, make_geometry, strip_geometry
from test_phase06_search_union import _four_cell_fixture

from indoria.phase06 import corridor_set as cs
from indoria.phase06.physical_ensemble import _original_family_slot_union_from_prediction

SPLIT = 500.0  # root over cap, halves certify
WIDE = 900.0  # halves still over cap


def _leaf(corridor_set, ordinal):
    return corridor_set.leaves[ordinal]


# --- one-split algorithm -------------------------------------------------------------------------
def test_root_under_cap_is_one_leaf_and_matches_existing_union_semantics():
    ensemble, prediction = _four_cell_fixture()
    existing = _original_family_slot_union_from_prediction(ensemble, prediction)["slots"][0]
    geometry = cs.family_geometry_from_prediction(ensemble, prediction, "ENG-EQ")
    result = build(geometry)
    assert result.status == "complete" and len(result.leaves) == 1
    assert result.partition["split_attempted"] is False
    slot = result.leaves[0].slots[0]
    assert slot["radius_arcsec"] == pytest.approx(existing["radius_arcsec"], rel=1e-12)
    assert slot["grid_discreteness_margin_arcsec"] == pytest.approx(
        existing["grid_discreteness_margin_arcsec"], rel=1e-12
    )
    assert slot["boundary_uncertainty_margin_arcsec"] == pytest.approx(
        existing["boundary_uncertainty_margin_arcsec"], rel=1e-12
    )
    assert result.leaves[0].owned_mode_ids == tuple(geometry.mode_ids)


def test_root_over_cap_range_split_is_deterministic_lower_first():
    result = build(strip_geometry(SPLIT))
    assert result.status == "complete" and len(result.leaves) == 2
    assert result.partition["axis"] == "range" and result.partition["cut"] == 15
    lower, upper = result.leaves
    assert lower.ordinal == 0 and upper.ordinal == 1
    assert {i[0] for i in lower.owned_grid_indices} == set(range(10, 16))
    assert {i[0] for i in upper.owned_grid_indices} == set(range(16, 22))
    assert result.partition["second_split_attempted"] is False
    assert result.partition["alternate_cut_attempted"] is False


def test_root_over_cap_rate_split_when_rate_axis_is_longer():
    indices = [(10 + r, 10 + c) for r in range(2) for c in range(12)]
    centers = [(r * 100.0, c * SPLIT) for r in range(2) for c in range(12)]
    result = build(make_geometry(indices, centers))
    assert result.partition["axis"] == "rate" and result.partition["cut"] == 15
    assert [leaf.status for leaf in result.leaves] == ["certified", "certified"]


def test_equal_span_tie_breaks_to_range_and_midpoint_is_lower():
    plan = cs.plan_split([(10, 10), (20, 20)])
    assert plan["axis"] == "range" and plan["tie_break"] == "range"
    assert plan["cut"] == 15 and plan["lower_positions"] == [0] and plan["upper_positions"] == [1]
    odd = cs.plan_split([(10, 10), (21, 10)])
    assert odd["cut"] == 15  # floor((10+21)/2); midpoint index 15 is owned by lower
    owners = cs.plan_split([(10, 1), (15, 1), (16, 1), (21, 1)])
    assert owners["lower_positions"] == [0, 1] and owners["upper_positions"] == [2, 3]


def test_sparse_occupied_indices_use_occupied_extent_only():
    plan = cs.plan_split([(10, 5), (11, 5), (30, 5), (10, 6), (11, 6), (30, 6)])
    assert plan["cut"] == 20
    assert plan["lower_positions"] == [0, 1, 3, 4] and plan["upper_positions"] == [2, 5]


def test_single_index_family_has_an_empty_child_and_is_not_split():
    plan = cs.plan_split([(5, 5)])
    assert plan["lower_count"] == 1 and plan["upper_count"] == 0
    geometry = make_geometry([(5, 5)], [(0.0, 0.0)])
    result = build(geometry)
    assert result.partition["split_attempted"] is False
    assert len(result.leaves) == 1 and result.status == "unavailable"
    assert result.leaves[0].owned_mode_ids == geometry.mode_ids


def test_child_still_over_cap_is_unavailable_retained_and_not_split_again():
    geometry = strip_geometry(WIDE)
    result = build(geometry)
    assert result.status == "incomplete" and len(result.leaves) == 2
    assert all(leaf.status == "over_cap" for leaf in result.leaves)
    assert result.partition["second_split_attempted"] is False
    assert result.membership() == tuple(sorted(geometry.mode_ids))
    assert len(result.leaves) <= cs.MAX_LEAVES_PER_BLOCK


def test_uncertifiable_root_does_not_trigger_a_split():
    geometry = strip_geometry(
        SPLIT, available=np.ones((24, 1), bool) & ~(np.arange(24) == 3)[:, None]
    )
    result = build(geometry)
    assert result.partition["split_attempted"] is False
    assert result.status == "unavailable" and len(result.leaves) == 1
    assert "retained_mode_prediction_unavailable" in result.reasons
    assert result.membership() == tuple(sorted(geometry.mode_ids))


def test_split_decision_never_depends_on_certification_results():
    first = cs.plan_split(strip_geometry(SPLIT).grid_indices)
    second = cs.plan_split(strip_geometry(WIDE).grid_indices)
    assert {k: first[k] for k in ("axis", "cut")} == {k: second[k] for k in ("axis", "cut")}


# --- cross-cut and boundary semantics --------------------------------------------------------------
def _cut_gap_geometry(extra=800.0):
    indices, centers = [], []
    for r in range(12):
        for c in range(2):
            indices.append((10 + r, 10 + c))
            east = r * SPLIT + (extra if r >= 6 else 0.0)
            centers.append((east, c * 100.0))
    return make_geometry(indices, centers)


def test_cross_cut_neighbour_is_charged_to_both_leaves():
    result = build(_cut_gap_geometry())
    lower, upper = result.leaves
    pair = ("range", "i:015:010", "i:016:010")
    assert pair in lower.charged_pairs and pair in upper.charged_pairs
    assert any(
        c.lower_mode_id == "i:015:010" and c.upper_mode_id == "i:016:010" for c in lower.cross_cut
    )
    for leaf in result.leaves:
        slot = leaf.slots[0]
        assert slot["grid_discreteness_components_arcsec"]["range"] >= SPLIT + 800.0
    assert result.assignment_evidence["pairs_not_charged_to_every_incident_leaf"] == 0
    assert result.assignment_evidence["cross_cut_pairs"] == 2


def test_artificial_cut_creates_no_boundary_allowance_but_true_edges_do():
    result = build(_cut_gap_geometry())
    lower, _upper = result.leaves
    for leaf in result.leaves:
        slot = leaf.slots[0]
        # True retained-family edge displacement is SPLIT; the cut gap (1300) must not appear.
        assert slot["boundary_uncertainty_components_arcsec"]["range"] == pytest.approx(SPLIT)
        assert slot["physical_grid_boundary_mode_ids"] == []
    assert lower.slots[0]["boundary_uncertainty_components_arcsec"]["rate"] == pytest.approx(100.0)


def test_physical_domain_edge_is_still_a_boundary_in_a_leaf():
    indices = [(r, c) for r in range(12) for c in range(10, 12)]
    centers = [(r * SPLIT, c * 100.0) for r in range(12) for c in range(10, 12)]
    result = build(make_geometry(indices, centers))
    lower = result.leaves[0]
    assert "i:000:010" in lower.slots[0]["physical_grid_boundary_mode_ids"]
    assert lower.slots[0]["physical_grid_boundary_faces"]["range"] == ["low"]
    assert result.leaves[1].slots[0]["physical_grid_boundary_mode_ids"] == []
    assert result.assignment_evidence["physical_boundary_extensions_assigned"]


def test_growth_factor_comes_from_the_full_original_line():
    indices = [(10 + r, 10 + c) for r in range(12) for c in range(2)]
    east = np.cumsum([0.0] + [300.0] * 5 + [300.0] + [330.0] * 5)  # growth lives in the upper half
    centers = [(east[r], c * 100.0) for r in range(12) for c in range(2)]
    geometry = make_geometry(indices, centers)
    root_like = cs._slot_grid(geometry, 0, {i: k for k, i in enumerate(geometry.grid_indices)})
    assert max(root_like.growth["range"].values()) == pytest.approx(1.1)
    result = build(geometry)  # root under cap here: confirm both paths agree on growth rule
    assert result.leaves[0].slots[0]["grid_discreteness_components_arcsec"][
        "range"
    ] == pytest.approx(330.0 * 1.1, rel=1e-9)


def test_combined_axis_pairs_abutting_cut_are_charged_and_contained():
    result = build(strip_geometry(SPLIT))
    for leaf in result.leaves:
        axes = {axis for axis, _a, _b in leaf.charged_pairs}
        assert axes == {"range", "rate"}
        assert leaf.slots[0]["containment_min_margin_arcsec"] >= 0.0
    assert result.assignment_evidence["all_assigned_and_enclosed"]


def test_every_mode_is_assigned_exactly_once_and_membership_reconstructs_from_record():
    geometry = strip_geometry(SPLIT)
    record = build(geometry).as_record()
    assert cs.reconstruct_membership(record) == tuple(sorted(geometry.mode_ids))
    assert record["assignment_evidence"]["modes_assigned_exactly_once"]
    assert record["digest"] == build(geometry).as_record()["digest"]  # deterministic replay


def test_splitting_never_increases_any_leaf_allowance():
    result = build(strip_geometry(SPLIT))
    root = result.root.slots[0]
    for leaf in result.leaves:
        slot = leaf.slots[0]
        assert (
            slot["grid_discreteness_margin_arcsec"] <= root["minimum_diameter_lower_bound_arcsec"]
        )
        assert slot["radius_arcsec"] * 2.0 <= cs.CORRIDOR_DISK_CAP_ARCSEC
    assert result.root.status == "over_cap"


# --- local caps ------------------------------------------------------------------------------------
def test_per_leaf_disk_cap_and_rectangle_cap_both_apply():
    result = build(strip_geometry(SPLIT))
    for leaf in result.leaves:
        assert leaf.local_cap_evidence["max_disk_diameter_arcsec"] <= 7200.0
        assert leaf.local_cap_evidence["rectangle_sky_width_deg"] <= 2.0
        assert leaf.local_cap_evidence["rectangle_height_deg"] <= 2.0
    # disk passes at every slot but the time-block rectangle exceeds 2 degrees
    moving = strip_geometry(40.0, range_count=2, slots=2, sigma=100.0)
    moved = moving.points_arcsec.copy()
    moved[:, 1, 0] += 6400.0
    geometry = make_geometry(list(moving.grid_indices), moved, sigma=100.0)
    over = build(geometry)
    assert all(slot["status"] == "certified" for slot in over.root.slots)
    assert over.root.status == "over_cap"
    assert "leaf_metadata_rectangle_exceeds_local_cap" in over.root.reasons


def test_rectangle_is_rounded_outward_and_contains_the_disk():
    leaf = build(strip_geometry(SPLIT)).leaves[0]
    rectangle = leaf.metadata_rectangle
    slot = leaf.slots[0]
    east_deg = (slot["center_arcsec"][0] - slot["radius_arcsec"]) / 3600.0
    ra_min = (120.0 + east_deg) % 360.0
    assert rectangle.ra_min_units * cs.RECT_ROUNDING_DEG <= ra_min + 1e-9
    top = -10.0 + (slot["center_arcsec"][1] + slot["radius_arcsec"]) / 3600.0
    assert rectangle.dec_max_units * cs.RECT_ROUNDING_DEG >= top - 1e-9


# --- area ------------------------------------------------------------------------------------------
R1 = 3600.0


def _area_deg2(discs):
    return cs.union_of_discs_area_arcsec2(discs) / 3600.0**2


def test_disc_union_area_disjoint_overlap_identical_nested_and_exact_boundary():
    assert _area_deg2([(0, 0, R1), (9000, 0, R1)]) == pytest.approx(2 * math.pi)
    assert _area_deg2([(0, 0, R1), (0, 0, R1)]) == pytest.approx(math.pi)
    assert _area_deg2([(0, 0, R1), (10, 5, 100)]) == pytest.approx(math.pi)
    d = 3600.0
    lens = 2 * R1**2 * math.acos(d / (2 * R1)) - (d / 2) * math.sqrt(4 * R1**2 - d**2)
    expected = (2 * math.pi * R1**2 - lens) / 3600.0**2
    assert _area_deg2([(0, 0, R1), (d, 0, R1)]) == pytest.approx(expected, rel=1e-12)
    assert _area_deg2([(0, 0, R1), (1.0, 0.0, R1)]) == pytest.approx(math.pi, rel=1e-3)
    assert _area_deg2([(0, 0, R1)]) <= math.pi * (1 + 1e-12)  # exact boundary: cap radius


def test_disc_union_is_invariant_across_ra_wrap():
    plain = _area_deg2([(0.0, 0.0, 2000.0), (1500.0, 800.0, 1800.0)])
    wrapped = _area_deg2([(1296000.0 - 10.0, 0.0, 2000.0), (1296000.0 + 1490.0, 800.0, 1800.0)])
    assert wrapped == pytest.approx(plain, rel=1e-12)
    wrapped_neg = _area_deg2([(-10.0, 0.0, 2000.0), (1296000.0 + 1490.0, 800.0, 1800.0)])
    assert wrapped_neg == pytest.approx(plain, rel=1e-12)


def test_disc_union_matches_monte_carlo_for_three_overlapping_discs():
    discs = [(0.0, 0.0, 2000.0), (1500.0, 500.0, 1800.0), (700.0, -1400.0, 1500.0)]
    rng = np.random.default_rng(12345)
    pts = rng.uniform(-4000, 4000, size=(400_000, 2))
    inside = np.zeros(len(pts), bool)
    for x, y, r in discs:
        inside |= (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2 <= r * r
    estimate = inside.mean() * 8000.0**2
    assert cs.union_of_discs_area_arcsec2(discs) == pytest.approx(estimate, rel=0.01)


def test_rectangle_union_area_dedupes_overlap_and_wraps():
    a = cs.RectKey(1_000_000, 20_000, -100_000, -80_000)
    b = cs.RectKey(1_010_000, 20_000, -100_000, -80_000)
    single = cs.rectangle_area_deg2([a])
    both = cs.rectangle_area_deg2([a, b])
    assert single < both < 2 * single
    assert cs.rectangle_area_deg2([a, a]) == pytest.approx(single)
    far = cs.RectKey(3_590_000, 20_000, -100_000, -80_000)  # crosses RA = 360
    near = cs.RectKey(3_599_000 + 1000 - 1_000, 20_000, -100_000, -80_000)
    assert cs.rectangle_area_deg2([far, near]) < 2 * cs.rectangle_area_deg2([far])


def test_search_area_cap_over_limit_marks_set_unavailable_with_retained_membership():
    first = build(strip_geometry(SPLIT, block_id="ENG-A"))
    far_geometry = strip_geometry(SPLIT, block_id="ENG-B")
    far_geometry = make_geometry(
        list(far_geometry.grid_indices),
        far_geometry.points_arcsec + np.array([40000.0, 0.0]),
        block_id="ENG-B",
    )
    second = build(far_geometry)
    solo = cs.apply_area_limits(first)
    assert solo.status == "complete" and solo.set_area_certificate["within_limits"]
    big = cs.apply_area_limits(
        first,
        (second,),
        {0: [(0.0, 0.0, 3600.0), (30000.0, 0.0, 3600.0)]},
    )
    assert not big.set_area_certificate["within_limits"]
    assert "search_area_exceeds_pi_deg2" in big.set_reasons
    assert big.status == "incomplete" and big.membership() == first.membership()


def test_block_metadata_union_cap_is_4_square_degrees():
    result = build(strip_geometry(SPLIT))
    certificate = cs.block_metadata_area_certificate(result)
    assert certificate["union_area_deg2"] <= 4.0 and certificate["within_limits"]
    far = cs.RectKey(1_000_000, 20_000, -100_000, -80_000)
    wide = cs.RectKey(1_030_000, 20_000, -100_000, -80_000)
    assert cs.rectangle_area_deg2([far, wide]) > 0.0


def test_aggregate_area_is_never_above_the_single_root_disk_after_a_split():
    result = build(strip_geometry(SPLIT))
    area = cs.search_area_certificate((result,))["max_union_area_deg2"]
    assert area <= math.pi * (1 + 1e-12)


# --- request plan ----------------------------------------------------------------------------------
def _inputs(sets, window="W0"):
    return [cs.BlockRequestInput(s, window) for s in sets]


def test_two_leaf_block_fits_stage_two_reserve_and_uses_two_slots():
    plan = cs.plan_stage_requests("stage2", _inputs([build(strip_geometry(SPLIT))]))
    assert plan.status == "sealed" and len(plan.requests) == 2 and plan.reserve == 4


def test_complete_plan_over_reserve_is_budget_limited_without_choosing_a_subset():
    sets = [build(strip_geometry(SPLIT, block_id=f"ENG-S{i}")) for i in range(3)]
    shifted = []
    for index, item in enumerate(sets):
        geometry = strip_geometry(SPLIT, block_id=f"ENG-S{index}")
        geometry = make_geometry(
            list(geometry.grid_indices),
            geometry.points_arcsec + np.array([20000.0 * index, 0.0]),
            block_id=f"ENG-S{index}",
        )
        shifted.append(build(geometry))
    plan = cs.plan_stage_requests(
        "stage2", [cs.BlockRequestInput(s, f"W{i}") for i, s in enumerate(shifted)]
    )
    assert plan.status == "budget_limited"
    assert "stage_ibe_reserve_exceeded_by_complete_plan" in plan.reasons
    assert len(plan.required_leaf_ids) == 6  # all leaves still listed: none dropped, none chosen
    assert plan.searched is False


def test_stage_one_enforces_fourteen_requests():
    sets = []
    for index in range(8):
        geometry = strip_geometry(SPLIT, block_id=f"ENG-T{index}")
        sets.append(
            build(
                make_geometry(
                    list(geometry.grid_indices),
                    geometry.points_arcsec + np.array([0.0, 100.0 * index]),
                    block_id=f"ENG-T{index}",
                )
            )
        )
    plan = cs.plan_stage_requests(
        "stage1", [cs.BlockRequestInput(s, f"W{i}") for i, s in enumerate(sets)]
    )
    assert plan.reserve == 14 and len(plan.requests) == 16
    assert plan.status == "budget_limited"
    fit = cs.plan_stage_requests(
        "stage1", [cs.BlockRequestInput(s, f"W{i}") for i, s in enumerate(sets[:7])]
    )
    assert fit.status == "sealed" and len(fit.requests) == 14


def test_identical_canonical_requests_share_one_slot_and_time_filter_differences_do_not():
    result = build(strip_geometry(SPLIT))
    twin = build(strip_geometry(SPLIT, block_id="ENG-TWIN"))
    shared = cs.plan_stage_requests("stage1", _inputs([result, twin], "SAME"))
    assert len(shared.requests) == 2 and all(len(v) == 2 for v in shared.owners.values())
    different = cs.plan_stage_requests(
        "stage1", [cs.BlockRequestInput(result, "W0"), cs.BlockRequestInput(twin, "W1")]
    )
    assert len(different.requests) == 4
    filtered = cs.plan_stage_requests(
        "stage1",
        [cs.BlockRequestInput(result, "W0", ("g",)), cs.BlockRequestInput(twin, "W0", ("r",))],
    )
    assert len(filtered.requests) == 4


def test_unavailable_blocks_reserve_nothing_and_are_reported_incomplete():
    ok = build(strip_geometry(SPLIT))
    bad = build(strip_geometry(SPLIT, block_id="ENG-BAD", available=np.zeros((24, 1), bool)))
    plan = cs.plan_stage_requests("stage1", _inputs([ok, bad]))
    assert len(plan.requests) == 2 and plan.incomplete_blocks == ("ENG-BAD",)


def test_plan_digest_is_deterministic_and_logical_limits_apply():
    result = build(strip_geometry(SPLIT))
    one = cs.plan_stage_requests("stage2", _inputs([result]))
    two = cs.plan_stage_requests("stage2", _inputs([result]))
    assert one.digest() == two.digest()
    limited = cs.plan_stage_requests("stage2", _inputs([result]), logical_requests_remaining=1)
    assert limited.status == "budget_limited"
    assert "logical_request_limit_exceeded_by_complete_plan" in limited.reasons
    attempts = cs.plan_stage_requests("stage2", _inputs([result]), attempts_remaining=3)
    assert "attempt_limit_exceeded_by_complete_plan" in attempts.reasons


# --- completeness gate -----------------------------------------------------------------------------
def test_pass_is_impossible_when_one_required_leaf_is_unavailable_even_if_mover_is_searched():
    partial = build(strip_geometry(WIDE))  # both children over cap -> incomplete
    plan = cs.plan_stage_requests("stage1", _inputs([partial]))
    gate = cs.positive_fixture_completeness([partial], plan, [])
    assert gate["pass_permitted"] is False
    assert any("over_local_cap" in reason for reason in gate["reasons"])


def test_mixed_one_searchable_child_and_one_unavailable_child_cannot_pass():
    indices = [(10 + r, 10 + c) for r in range(12) for c in range(2)]
    centers = []
    for r in range(12):
        for c in range(2):
            centers.append(((r * SPLIT) if r < 6 else (5 * SPLIT + 750.0 * (r - 5)), c * 100.0))
    mixed = build(make_geometry(indices, centers))
    assert [leaf.status for leaf in mixed.leaves] == ["certified", "over_cap"]
    plan = cs.plan_stage_requests("stage1", _inputs([mixed]))
    searched = [mixed.leaves[0].leaf_id]  # the planted engineering mover is in the searchable child
    gate = cs.positive_fixture_completeness([mixed], plan, searched)
    assert gate["pass_permitted"] is False and not gate["complete"]


def test_complete_certified_planned_and_searched_set_is_permitted():
    result = cs.apply_area_limits(build(strip_geometry(SPLIT)))
    plan = cs.plan_stage_requests("stage1", _inputs([result]))
    gate = cs.positive_fixture_completeness(
        [result], plan, [leaf.leaf_id for leaf in result.leaves]
    )
    assert gate["pass_permitted"] and gate["reasons"] == []
    omitted = cs.positive_fixture_completeness([result], plan, [result.leaves[0].leaf_id])
    assert omitted["pass_permitted"] is False
    over_budget = cs.plan_stage_requests("stage1", _inputs([result]), reserve=1)
    assert cs.positive_fixture_completeness([result], over_budget, [])["pass_permitted"] is False
    assert cs.positive_fixture_completeness([result], None, [])["pass_permitted"] is False


# --- arming guard ----------------------------------------------------------------------------------
def test_sealed_acceptance_family_is_refused_without_the_new_reviewer_approval():
    geometry = strip_geometry(SPLIT)
    for approval in (
        None,
        "",
        "not-a-hash",
        "0" * 64,
        cs.SEALED_TRUTH_STATE_SHA256,
        cs.AMENDMENT_SHA256,
    ):
        with pytest.raises(cs.CorridorAcceptanceNotAuthorized):
            cs.build_corridor_set(
                geometry,
                CHART,
                identity=cs.acceptance_identity(),
                amended_reviewer_approval_sha256=approval,
            )


def test_acceptance_look_alike_identities_are_refused_too():
    geometry = strip_geometry(SPLIT)
    for identity in (
        cs.FamilyIdentity("engineering", "unprefixed-label"),
        cs.FamilyIdentity(
            "engineering", cs.ENGINEERING_IDENTITY_PREFIX + "x", cs.SEALED_TRUTH_STATE_SHA256
        ),
        cs.FamilyIdentity(
            "engineering",
            cs.ENGINEERING_IDENTITY_PREFIX + "x",
            measurement_table_sha256=cs.SEALED_MEASUREMENT_TABLE_SHA256,
        ),
        cs.FamilyIdentity(
            "engineering",
            cs.ENGINEERING_IDENTITY_PREFIX + "x",
            orientation="east",
            proposal_index=1,
        ),
    ):
        with pytest.raises(cs.CorridorAcceptanceNotAuthorized):
            cs.build_corridor_set(geometry, CHART, identity=identity)


def test_engineering_identity_is_distinct_and_computes_without_approval():
    assert IDENTITY.label.startswith(cs.ENGINEERING_IDENTITY_PREFIX)
    assert not IDENTITY.is_sealed_acceptance_family()
    assert build(strip_geometry(SPLIT)).status == "complete"


def test_production_sky_offset_chart_gives_a_rectangle_containing_the_chart_disk_and_wraps_ra():
    for origin in ((250.0, -24.0), (359.95, 5.0)):
        chart = cs.SkyOffsetChart(origin)
        geometry = strip_geometry(SPLIT)
        result = cs.build_corridor_set(geometry, chart, identity=IDENTITY)
        assert result.status == "complete"
        for leaf in result.leaves:
            slot = leaf.slots[0]
            ra, dec = chart.to_sky(
                np.array([slot["center_arcsec"][0]]), np.array([slot["center_arcsec"][1]])
            )
            rect = leaf.metadata_rectangle
            low = rect.ra_min_units * cs.RECT_ROUNDING_DEG
            high = low + rect.ra_width_deg
            centre_ra = math.degrees(float(ra[0])) % 360.0
            assert (low <= centre_ra <= high) or (low <= centre_ra + 360.0 <= high)
            assert rect.dec_min_units * cs.RECT_ROUNDING_DEG <= math.degrees(float(dec[0]))
            assert rect.dec_max_units * cs.RECT_ROUNDING_DEG >= math.degrees(float(dec[0]))
