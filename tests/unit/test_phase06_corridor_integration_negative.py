"""Negative integration: a planted engineering mover may be recoverable while a required leaf is not.

Same engineering scene and identity as the positive integration module (never the sealed family).
``PASS_PACKAGE_0_FEASIBILITY`` must be impossible whenever a leaf required at the selected Stage-I
opportunity is uncertified/unavailable or unsupported, however the mover fares in another leaf.
"""

from __future__ import annotations

import pytest
from corridor_integration_helpers import run_engineering, write_receipt

from indoria.phase06 import mosaic_fixture as mf

PASS = "PASS_PACKAGE_0_FEASIBILITY"
TYPED_COVERAGE_REASONS = {
    "selected_stage1_opportunity_incomplete_physical_family_coverage",
    "stage1_no_qualifying_opportunity_under_corridor_set_coverage",
}


@pytest.fixture(scope="module")
def assets():
    return mf.open_package0_assets()


@pytest.fixture(scope="module")
def module_patch():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture(scope="module")
def unavailable_leaf_scene(assets, module_patch):
    """Every Stage-I block splits; only the lower child certifies (the upper child is over cap)."""
    report, hook = run_engineering(
        assets, module_patch, stage1="lower_child_only", stage2=False,
        name="negative-unavailable-leaf",
    )  # fmt: skip
    write_receipt("scene-negative-unavailable-leaf", report, hook)
    return report, hook


@pytest.fixture(scope="module")
def unsupported_leaf_scene(assets, module_patch):
    """Both leaves certify, but the second leaf's predicted region has no pixel support."""
    original = mf._leaf_slot_predictions
    seen: dict[str, int] = {}

    def displaced(date, local_times, discs, nominal, supports):
        ordinal = seen.get(date, 0)
        seen[date] = ordinal + 1
        if ordinal == 1:  # the second sealed leaf: move its search discs off the products
            discs = tuple((e + 36_000.0, n, r) for e, n, r in discs)
        return original(date, local_times, discs, nominal, supports)

    module_patch.setattr(mf, "_leaf_slot_predictions", displaced)
    report, hook = run_engineering(
        assets, module_patch, stage1="both_children", stage2=False,
        name="negative-unsupported-leaf",
    )  # fmt: skip
    module_patch.setattr(mf, "_leaf_slot_predictions", original)
    write_receipt("scene-negative-unsupported-leaf", report, hook)
    return report, hook


def test_unavailable_required_leaf_makes_pass_impossible(unavailable_leaf_scene):
    report, hook = unavailable_leaf_scene
    assert hook.windows["stage1"] is not None
    assert report["status"] == "HOLD"
    assert report.get("review_disposition") != PASS
    assert report["reason"] in TYPED_COVERAGE_REASONS
    if report["reason"] == "selected_stage1_opportunity_incomplete_physical_family_coverage":
        reasons = report["stage1_completeness"]["reasons"]
        assert any(reason.endswith(":over_local_cap") for reason in reasons)
        assert report["stage1_completeness"]["pass_permitted"] is False


def test_unavailable_leaf_membership_is_retained_and_nothing_is_reserved_for_it(
    unavailable_leaf_scene,
):
    report, _ = unavailable_leaf_scene
    sets = report["corridor_evidence"]["corridor_sets"]
    for corridor_set in sets.values():
        assert len(corridor_set["leaves"]) == 2
        assert sum(len(leaf["owned_mode_ids"]) for leaf in corridor_set["leaves"]) == len(
            {mode for leaf in corridor_set["leaves"] for mode in leaf["owned_mode_ids"]}
        )
        statuses = [leaf["status"] for leaf in corridor_set["leaves"]]
        assert "over_cap" in statuses
    plan_requests = report["corridor_evidence"]["stage1_requests"]
    certified = sum(leaf["status"] == "certified" for s in sets.values() for leaf in s["leaves"])
    assert plan_requests <= certified  # unavailable leaves reserve no request


def test_unsupported_required_leaf_makes_pass_impossible(unsupported_leaf_scene):
    report, _ = unsupported_leaf_scene
    assert report["status"] == "HOLD"
    assert report.get("review_disposition") != PASS
    assert report["reason"] in TYPED_COVERAGE_REASONS
    coverage = report["stage1_coverage"]["searched_dates"]
    censored = [
        frames
        for date in coverage.values()
        for leaf_id, frames in date["leaf_censored_exposures"].items()
        if leaf_id.endswith(":L1")
    ]
    # the displaced leaf of the two-leaf block was censored in every exposure (never searched)
    assert any(frames == [0, 1, 2, 3, 4, 5] for frames in censored)
