"""Freeze package: complete identities and no evaluation of the committed acceptance seed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from indoria.phase06 import acceptance_freeze as freeze
from indoria.phase06 import acceptance_truth as at

ROOT = Path(__file__).resolve().parents[2]
AMENDMENT = "6be44dd35ae9c5e19a5898eccfa4de5eb1c3bf915e398c067fc961e0a4eded5e"
CLOSURE = "455df19af85eadb0e2d1bd6132192492f088b342f54cb3a62e3d97fa0ccb18cd"


@pytest.fixture
def package(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the committed seed must not be evaluated while preparing the freeze")

    for name in ("select_orientation", "proposal_parameters", "select_acceptance_truth",
                 "measurement_noise_matrix", "stream_seed", "scene_layout"):  # fmt: skip
        monkeypatch.setattr(at, name, boom)
    return freeze.build_freeze_package(
        ROOT,
        amendment_sha256=AMENDMENT,
        closure_record_sha256=CLOSURE,
        planning_commit="68ac532fcd4c28dfac5ea9430ec2ec532e76ab70",
    )


def test_freeze_package_never_evaluates_the_acceptance_seed(package):
    seed = package["truth_generator"]["seed_commitment"]
    assert seed["identity"] == AMENDMENT and seed["evaluated"] is False
    assert seed["orientation_derived"] is False and seed["proposals_derived"] is False
    assert "orientation" not in json.dumps(package["truth_generator"]["seed_commitment"]).replace(
        "orientation_derived", ""
    )
    assert package["confirmations"] == {
        "acceptance_seed_evaluated": False,
        "orientation_derived": False,
        "proposals_derived": False,
        "candidate_a_accessed": False,
        "final_fixture_executed": False,
    }


def test_freeze_package_carries_every_required_identity(package):
    for key in (
        "implementation", "governing_records", "dependency_lock_sha256", "assets", "cadence",
        "product_representation", "calibration", "support_derivation", "truth_generator",
        "chronology", "target_search_rules", "null_rules", "acceptance_and_hold_rules",
        "resource_limits", "output_evidence_schema", "negative_variants", "package_sha256",
    ):  # fmt: skip
        assert key in package, key
    assert package["governing_records"]["fixture_amendment_sha256"] == AMENDMENT
    assert package["governing_records"]["corrected_replay_closure_sha256"] == CLOSURE
    assert package["product_representation"]["mode"] == "monolithic"
    assert package["product_representation"]["tiling"] is None
    assert package["product_representation"]["native_shape_yx"] == [3072, 3080]
    assert package["resource_limits"]["aggregate_process_tree_rss_bytes"] == 4 * 1024**3
    assert package["resource_limits"]["original_grid_states"] == 245_760
    assert len(package["dependency_lock_sha256"]) == 64
    assert len(package["negative_variants"]) == 9


def test_freeze_package_is_deterministic(package):
    again = freeze.build_freeze_package(
        ROOT, amendment_sha256=AMENDMENT, closure_record_sha256=CLOSURE,
        planning_commit="68ac532fcd4c28dfac5ea9430ec2ec532e76ab70",
    )  # fmt: skip
    assert again["package_sha256"] == package["package_sha256"]


def test_freeze_package_pins_the_dedicated_acceptance_entrypoint(package):
    entry = package["acceptance_and_hold_rules"]["acceptance_entrypoint"]
    assert entry["function"] == "run_full_product_acceptance_fixture"
    assert entry["historical_mover_fallback"] is False
    assert entry["scene_origin"] == "SceneLayout.boresight_ra_dec_deg"
    for key in ("source_sha256", "scene_builder_sha256", "sequential_core_sha256",
                "physical_truth_module_sha256"):  # fmt: skip
        assert len(entry[key]) == 64
