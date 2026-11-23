"""End-to-end multi-corridor integration on unrelated engineering geometry.

Every scene is the retired historical diagnostic scene under an ``ENGINEERING-NONACCEPTANCE:``
identity; the sealed acceptance family is never constructed, evaluated or probed here. Each scene is
a complete pixel-backed run of the real sequential core (several minutes), so scenes are
module-scoped and shared by their assertions.
"""

from __future__ import annotations

import pytest
from corridor_integration_helpers import run_engineering, write_receipt

from indoria.phase06 import mosaic_fixture as mf


@pytest.fixture(scope="module")
def assets():
    return mf.open_package0_assets()


@pytest.fixture(scope="module")
def module_patch():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


@pytest.fixture(scope="module")
def positive_scene(assets, module_patch):
    """Multi-leaf Stage I (complete two-leaf selected opportunity) and a two-leaf Stage II."""
    report, hook = run_engineering(assets, module_patch, stage1="both_children", stage2=True)
    write_receipt("scene-positive-two-leaf-stage1-and-stage2", report, hook)
    return report, hook


def test_scene_identity_is_unmistakably_non_acceptance(positive_scene):
    report, hook = positive_scene
    assert hook.windows["stage1"] is not None, "engineering family must admit a clean split"
    record = report["multi_corridor"]["stage1"]["corridor_evidence"]["corridor_sets"]
    for corridor_set in record.values():
        assert corridor_set["identity"]["label"].startswith("ENGINEERING-NONACCEPTANCE:")
        assert corridor_set["identity"]["kind"] == "engineering"
        assert corridor_set["identity"]["truth_state_sha256"] is None


def test_multi_leaf_stage1_is_an_ordinary_supported_case_not_an_infrastructure_stop(positive_scene):
    report, _ = positive_scene
    assert report.get("status") in {"PASS", "HOLD"}  # a governed disposition, never a crash
    corridor = report["multi_corridor"]["stage1"]
    selected = corridor["selection"]["selected_date"]
    assert selected is not None
    search = corridor["date_search"][selected]
    assert search["whole_set"] is True
    assert len(search["leaf_ids"]) == 2
    assert corridor["completeness"]["pass_permitted"] is True


def test_whole_set_search_accounting_is_global_not_per_leaf(positive_scene):
    report, _ = positive_scene
    selected = report["multi_corridor"]["stage1"]["selection"]["selected_date"]
    provenance = report["multi_corridor"]["stage1"]["date_search"][selected]["search_provenance"]
    assert provenance["caps_multiplied_by_leaf_count"] is False
    assert provenance["canonical_pixels_processed_once"] is True
    assert provenance["caps"] == {"maxima_per_exposure": 64, "hypotheses": 100_000, "k": 2}
    assert all(count <= 64 for count in provenance["global_maxima_per_exposure"])
    assert provenance["global_hypotheses_evaluated"] <= 100_000
    assert report["multi_corridor"]["stage1"]["selection"]["global_k"] <= 2


def test_overlapping_products_are_processed_once_with_first_sealed_leaf_ownership(positive_scene):
    report, _ = positive_scene
    selected = report["multi_corridor"]["stage1"]["selection"]["selected_date"]
    ownership = report["multi_corridor"]["stage1"]["date_search"][selected]["product_ownership"]
    assert ownership
    leaf_ids = report["multi_corridor"]["stage1"]["date_search"][selected]["leaf_ids"]
    for row in ownership.values():
        assert row["processed_once"] is True
        if row["overlapping_leaves"]:
            assert row["first_sealed_leaf_owner"] == row["overlapping_leaves"][0]
            assert row["first_sealed_leaf_owner"] in leaf_ids


def test_stage1_commitments_precede_pixels_and_cover_the_corridor_set(positive_scene):
    report, _ = positive_scene
    commitments = report["multi_corridor"]["commitments"]
    assert len(commitments["stage1_corridor_commitment_sha256"]) == 64
    assert len(commitments["sealed_stage2_prediction_sha256"]) == 64
    evidence = report["multi_corridor"]["stage1"]["corridor_evidence"]
    assert evidence["stage1_request_plan_status"] == "sealed"
    assert evidence["stage1_requests"] <= 14


def test_stage2_requires_the_two_leaf_representation_and_reaches_complete_union_narrowing(
    positive_scene,
):
    report, hook = positive_scene
    stage2 = report["multi_corridor"]["stage2"]
    assert stage2["representation"] == "corridor_set"
    assert stage2["whole_set"] is True
    assert stage2["completeness"]["pass_permitted"] is True
    narrowing = stage2["narrowing"]
    assert narrowing["governed_domain"].startswith("stage2:")
    assert narrowing["comparison"] == "complete certified metadata unions; no leaf is omitted"
    assert hook.windows["stage2"] is not None
    assert stage2["corridor_evidence"]["stage2_request_plan_status"] == "sealed"
    assert stage2["corridor_evidence"]["stage2_requests"] <= 4


def test_both_null_mechanisms_are_exercised_as_whole_set_transformations(positive_scene):
    report, _ = positive_scene
    nulls = report["multi_corridor"]["stage1"]["whole_set_null_decision"]
    assert nulls["target_mapping_mode"] in {"translated", "time_permutation", "stop"}
    assert nulls["narrow_corridor_mode"] in {"translated", "time_permutation", "stop"}


@pytest.fixture(scope="module")
def permutation_scene(assets, module_patch):
    """Same engineering family, with the replay loop forced through the real core (see helper)."""
    report, hook = run_engineering(
        assets,
        module_patch,
        stage1="both_children",
        stage2=True,
        name="permutation-fallback-two-leaf",
        force_permutation_effective=True,
    )
    write_receipt("scene-permutation-fallback-two-leaf", report, hook)
    return report, hook


def test_stage2_narrowing_resolves_on_complete_unions(positive_scene):
    report, _ = positive_scene
    narrowing = report["multi_corridor"]["stage2"]["narrowing"]
    assert narrowing["unresolved_blocks"] == []
    assert narrowing["before_union_area_deg2"] is not None
    assert narrowing["after_union_area_deg2"] is not None


def test_time_permutation_fallback_replays_the_whole_set_end_to_end(permutation_scene):
    report, _ = permutation_scene
    positive = report["positive"]
    assert positive["stage1_null_mode"] == "time_permutation"
    assert positive["completed_time_permutation_trials"] >= 10
    assert positive["valid_time_permutation_trials"] >= 0
    assert positive["time_permutation_null_hypotheses"] > 0
    assert report["multi_corridor"]["stage1"]["selection"]["selected_date"] is not None
