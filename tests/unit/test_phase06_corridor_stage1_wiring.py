"""Stage-I corridor evaluation wired into the sequential core (synthetic, non-acceptance)."""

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
    evidence = _evaluate([300.0, 300.0])
    assert evidence["complete_dates"] == ["2030-01-01", "2030-01-02"]
    assert evidence["stage1_request_plan_status"] == "sealed" and evidence["stage1_requests"] == 2


def test_complete_multi_leaf_block_stops_as_not_wired_not_as_a_disposition():
    with pytest.raises(mf.MultiCorridorSearchNotWired):
        _evaluate([500.0, 300.0])


def test_no_complete_opportunity_is_a_typed_coverage_hold_with_every_leaf_retained():
    with pytest.raises(mf.PhysicalRefitHold) as caught:
        _evaluate([900.0, 900.0])
    hold = caught.value
    assert hold.reason == "stage1_corridor_set_coverage_incomplete"
    record = hold.evidence["corridor_evidence"]["corridor_sets"]["2030-01-01"]
    assert len(record["leaves"]) == 2 and record["partition"]["second_split_attempted"] is False
    assert sum(len(leaf["owned_mode_ids"]) for leaf in record["leaves"]) == 24
    assert "no_complete_stage1_corridor_set" in hold.evidence["coverage_reasons"]


def test_one_complete_date_with_one_incomplete_date_is_not_silently_searched():
    with pytest.raises(mf.MultiCorridorSearchNotWired):
        _evaluate([300.0, 900.0])


def test_acceptance_context_without_the_amended_approval_never_reaches_a_leaf():
    context = mf.CorridorContext(acceptance_identity(), None)
    with pytest.raises(CorridorAcceptanceNotAuthorized):
        _evaluate([300.0], context)
