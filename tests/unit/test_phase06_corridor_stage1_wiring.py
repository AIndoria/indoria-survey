"""Stage-I corridor evaluation of the sequential core (synthetic, non-acceptance geometry).

The evaluation returns the sealed corridor-set / request-plan context that the search consumes;
multi-leaf and partially unavailable blocks are ordinary supported inputs (never an infrastructure
stop), and only an over-budget plan or a stage with nothing searchable is a typed coverage HOLD.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_phase06_search_union import _inputs

from indoria.phase06 import mosaic_fixture as mf
from indoria.phase06.corridor_set import (
    CorridorAcceptanceNotAuthorized,
    acceptance_identity,
    engineering_identity,
)

CONTEXT = mf.CorridorContext(engineering_identity("stage1-wiring-synthetic"), None)


def _family(spacing, *, rows=12, rate_rows=2):
    indices = [(10 + r, 10 + c) for r in range(rows) for c in range(rate_rows)]
    centers = [(r * spacing, c * 100.0) for r in range(rows) for c in range(rate_rows)]
    covariances = np.stack([np.eye(2)] * len(indices))
    ensemble, prediction = _inputs(indices, centers, covariances)
    return ensemble, (None, None, None, prediction, None)


def _evaluate(spacings, context=CONTEXT):
    ensemble = None
    families = []
    for index, spacing in enumerate(spacings):
        ensemble, family = _family(spacing)
        families.append((f"2030-01-0{index + 1}", family))
    return mf._evaluate_stage1_corridor_sets(context, ensemble, (250.0, -24.0), tuple(families), {})


def test_single_leaf_stage1_blocks_continue_on_the_unchanged_path():
    plan = _evaluate([300.0, 300.0])
    assert plan.evidence["complete_blocks"] == ["2030-01-01", "2030-01-02"]
    assert plan.plan.status == "sealed" and plan.evidence["stage1_requests"] == 2
    assert all(len(plan.sets[date].leaves) == 1 and plan.complete(date) for date in plan.sets)


def test_complete_multi_leaf_block_is_an_ordinary_searchable_input():
    plan = _evaluate([500.0, 300.0])
    first, second = plan.sets["2030-01-01"], plan.sets["2030-01-02"]
    assert len(first.leaves) == 2 and plan.complete("2030-01-01") and plan.searchable("2030-01-01")
    assert len(second.leaves) == 1 and plan.complete("2030-01-02")
    assert plan.plan.status == "sealed"
    # both leaves of the split block are in the one sealed plan, lower before upper
    assert plan.plan.required_leaf_ids[:2] == tuple(leaf.leaf_id for leaf in first.leaves)


def test_nothing_searchable_is_a_typed_coverage_hold_with_every_leaf_retained():
    with pytest.raises(mf.PhysicalRefitHold) as caught:
        _evaluate([900.0, 900.0])
    hold = caught.value
    assert hold.reason == "stage1_corridor_set_coverage_incomplete"
    record = hold.evidence["corridor_evidence"]["corridor_sets"]["2030-01-01"]
    assert len(record["leaves"]) == 2 and record["partition"]["second_split_attempted"] is False
    assert sum(len(leaf["owned_mode_ids"]) for leaf in record["leaves"]) == 24
    assert "no_complete_stage1_corridor_set" in hold.evidence["coverage_reasons"]


def test_unavailable_block_keeps_its_typed_status_beside_a_complete_one():
    plan = _evaluate([300.0, 900.0])
    assert plan.complete("2030-01-01") and not plan.searchable("2030-01-02")
    unavailable = plan.sets["2030-01-02"]
    assert not unavailable.all_leaves_certified()
    assert sum(len(leaf.owned_mode_ids) for leaf in unavailable.leaves) == 24  # membership kept
    assert plan.evidence["searchable_blocks"] == ["2030-01-01"]
    assert plan.plan.required_leaf_ids and all(
        leaf_id.startswith("stage1:2030-01-01") for leaf_id in plan.plan.required_leaf_ids
    )  # unavailable blocks reserve nothing


def test_area_limit_overflow_makes_the_block_unavailable_and_reserve_nothing():
    plan = _evaluate([300.0, 600.0])
    overflowed = plan.sets["2030-01-02"]
    assert all(leaf.certified for leaf in overflowed.leaves)  # both leaves certify locally ...
    assert overflowed.set_reasons  # ... but the global area limit makes the block unavailable
    assert not plan.searchable("2030-01-02") and not plan.complete("2030-01-02")
    assert plan.evidence["searchable_blocks"] == ["2030-01-01"]
    assert all(leaf_id.startswith("stage1:2030-01-01") for leaf_id in plan.plan.required_leaf_ids)


def test_over_budget_plan_is_a_typed_hold_and_never_selects_a_subset(monkeypatch):
    import indoria.phase06.corridor_set as cs

    monkeypatch.setattr(cs, "STAGE_I_IBE_RESERVE", 1)
    monkeypatch.setattr(
        "indoria.phase06.corridor_set.plan_stage_requests.__defaults__",
        plan_stage_requests_defaults(cs),
    )
    with pytest.raises(mf.PhysicalRefitHold) as caught:
        _evaluate([500.0, 500.0])
    assert caught.value.reason == "stage1_corridor_set_coverage_incomplete"
    assert (
        "stage_ibe_reserve_exceeded_by_complete_plan" in caught.value.evidence["coverage_reasons"]
    )


def plan_stage_requests_defaults(cs):
    """The reserve is resolved at call time; keep the other defaults unchanged."""
    return cs.plan_stage_requests.__defaults__


def test_acceptance_context_without_the_amended_approval_never_reaches_a_leaf():
    context = mf.CorridorContext(acceptance_identity(), None)
    with pytest.raises(CorridorAcceptanceNotAuthorized):
        _evaluate([300.0], context)
