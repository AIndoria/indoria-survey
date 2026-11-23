"""Amended freeze package: complete pins and no sealed-case corridor results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from indoria.phase06 import acceptance_truth as at
from indoria.phase06 import amended_freeze as af
from indoria.phase06 import corridor_set as cs

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def package(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the sealed case must not be evaluated while preparing the freeze")

    for name in ("select_orientation", "proposal_parameters", "select_acceptance_truth",
                 "measurement_noise_matrix", "stream_seed", "scene_layout"):  # fmt: skip
        monkeypatch.setattr(at, name, boom)
    monkeypatch.setattr(cs, "build_corridor_set", boom)
    return af.build_amended_freeze_package(
        ROOT,
        implementation_commit="0" * 40,
        tree_clean=True,
        amendment_commit=cs.AMENDMENT_COMMIT,
        amendment_sha256=cs.AMENDMENT_SHA256,
        prior_freeze_file_sha256="e" * 64,
        prior_freeze_canonical_sha256="f" * 64,
        prior_acceptance_receipt_sha256="d" * 64,
        assets_manifest_sha256="a" * 64,
        uv_lock_sha256="b" * 64,
        engineering_evidence={"note": "engineering only"},
    )


def test_amended_freeze_states_every_required_false_confirmation(package):
    assert package["confirmations"] == {
        "sealed_acceptance_leaves_computed": False,
        "sealed_acceptance_request_plan_computed": False,
        "sealed_acceptance_area_result_computed": False,
        "amended_acceptance_execution_started": False,
        "candidate_a_accessed": False,
        "sealed_truth_reevaluated": False,
    }


def test_amended_freeze_pins_amendment_sealed_identities_and_rules(package):
    assert package["governing_records"]["amendment_sha256"] == cs.AMENDMENT_SHA256
    assert package["governing_records"]["amendment_commit"] == cs.AMENDMENT_COMMIT
    reuse = package["sealed_identities_to_reuse_exactly"]
    assert reuse["truth_state_sha256"] == cs.SEALED_TRUTH_STATE_SHA256
    assert reuse["measurement_table_sha256"] == cs.SEALED_MEASUREMENT_TABLE_SHA256
    assert reuse["orientation"] == "east" and reuse["accepted_proposal"] == 1
    assert reuse["new_truth_selection_authorized"] is False
    for key in (
        "corridor_algorithm", "grid_neighbour_and_cross_cut_semantics", "boundary_semantics",
        "local_certification_rules", "area_rules", "request_plan", "overlap_ownership_and_dedup",
        "global_search_semantics", "whole_set_null_semantics", "stage2_semantics",
        "package0_completeness_gate", "acceptance_case_arming_rule", "resource_limits",
        "fixture_wiring", "evidence_schema", "package_sha256",
    ):  # fmt: skip
        assert key in package, key
    assert package["corridor_algorithm"]["max_leaves_per_block"] == 2
    assert package["request_plan"]["stage1_ibe_reserve"] == 14
    assert package["request_plan"]["stage2_ibe_reserve"] == 4
    assert package["area_rules"]["search_area_cap_deg2"] == pytest.approx(3.141592653589793)
    assert package["area_rules"]["block_metadata_union_cap_deg2"] == 4.0


def test_amended_freeze_contains_no_sealed_case_leaf_results(package):
    text = json.dumps(package)
    for forbidden in (
        '"owned_mode_ids"',
        '"leaves": [',
        "stage1:20",
        '"complete_dates"',
        '"slots": [',
    ):
        assert forbidden not in text
    status = package["fixture_wiring"]["integration_status"]
    assert status["multi_corridor_search_not_wired_exception_exists"] is False
    for key in (
        "stage1_whole_set_target_search", "joint_product_selection", "whole_set_controls",
        "global_accounting", "stage2_partition_search_narrowing", "required_leaf_completeness_gate",
    ):  # fmt: skip
        assert status[key].startswith("wired")
    assert "MultiCorridorSearchNotWired" not in text
    assert not hasattr(__import__("indoria.phase06.mosaic_fixture", fromlist=["x"]),
                       "MultiCorridorSearchNotWired")  # fmt: skip


def test_amended_freeze_is_deterministic_and_resource_limits_are_unchanged(package):
    again = af.build_amended_freeze_package(
        ROOT, implementation_commit="0" * 40, tree_clean=True, amendment_commit=cs.AMENDMENT_COMMIT,
        amendment_sha256=cs.AMENDMENT_SHA256, prior_freeze_file_sha256="e" * 64,
        prior_freeze_canonical_sha256="f" * 64, prior_acceptance_receipt_sha256="d" * 64,
        assets_manifest_sha256="a" * 64, uv_lock_sha256="b" * 64,
        engineering_evidence={"note": "engineering only"},
    )  # fmt: skip
    assert again["package_sha256"] == package["package_sha256"]
    limits = package["resource_limits"]
    assert limits["scientific_workers"] == 1 and limits["swap_bytes"] == 0
    assert limits["aggregate_process_tree_rss_bytes"] == 4 * 1024**3
    assert limits["cpu_hours"] == 12 and limits["incremental_disk_bytes"] == 16 * 1024**3
