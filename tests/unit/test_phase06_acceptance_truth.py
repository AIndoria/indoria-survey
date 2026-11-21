"""Prospective truth recipe: determinism, decoding rules and the freeze guard (toy identities only)."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest

from indoria.phase06 import acceptance_truth as at

TOY_A = "toy-identity-a-not-the-acceptance-seed"
TOY_B = "toy-identity-b-not-the-acceptance-seed"


def _digest(identity, suffix):
    return hashlib.sha256(f"{at.RECIPE_ID}/{identity}/{suffix}".encode()).digest()


def test_orientation_follows_the_committed_byte_decoding_rule():
    for identity in (TOY_A, TOY_B, "toy-3", "toy-4", "toy-5"):
        got = at.select_orientation(identity)
        digest = _digest(identity, "orientation/0")
        byte = next(value for value in digest if value < 255)
        assert got["decoded_byte"] == byte and got["counter"] == 0
        assert got["orientation"] == ("opposition", "east", "west")[byte % 3]
        assert got["digest_sha256"] == digest.hex()


def test_orientation_covers_all_three_values_across_toy_identities():
    seen = {at.select_orientation(f"toy-{k}")["orientation"] for k in range(40)}
    assert seen == {"opposition", "east", "west"}


def test_proposal_variates_follow_the_open_unit_affine_rule_and_stay_in_domain():
    for index in range(at.PROPOSAL_COUNT):
        got = at.proposal_parameters(TOY_A, index)
        digest = _digest(TOY_A, f"proposal/{index}")
        u1 = ((int.from_bytes(digest[:8], "big") >> 12) + 0.5) / 2**52
        u2 = ((int.from_bytes(digest[8:16], "big") >> 12) + 0.5) / 2**52
        assert 0.0 < u1 < 1.0 and 0.0 < u2 < 1.0
        assert got["distance_au"] == pytest.approx(0.10 + 0.10 * u1, rel=0, abs=1e-15)
        assert got["rate_deg_day"] == pytest.approx(0.40 + 0.40 * u2, rel=0, abs=1e-15)
        assert 0.10 < got["distance_au"] < 0.20 and 0.40 < got["rate_deg_day"] < 0.80
        radial = _digest(TOY_A, f"radial/{index}/0")
        byte = next(value for value in radial if value < 255)
        assert got["radial_class"] == ("inward", "zero", "outward")[byte % 3]
    with pytest.raises(ValueError):
        at.proposal_parameters(TOY_A, 32)


def test_streams_are_distinct_and_deterministic():
    seeds = {
        name: at.stream_seed(TOY_A, name) for name in ("image", "measurement", "mask", "reference")
    }
    assert len(set(seeds.values())) == 4
    assert seeds == {name: at.stream_seed(TOY_A, name) for name in seeds}
    assert at.stream_seed(TOY_B, "image") != seeds["image"]
    with pytest.raises(ValueError):
        at.stream_seed(TOY_A, "other")


def test_committed_acceptance_seed_cannot_be_evaluated_without_reviewer_approval():
    real = at.ACCEPTANCE_AMENDMENT_SHA256
    assert real == "6be44dd35ae9c5e19a5898eccfa4de5eb1c3bf915e398c067fc961e0a4eded5e"
    for call in (
        lambda: at.select_orientation(real),
        lambda: at.proposal_parameters(real, 0),
        lambda: at.measurement_noise_matrix(real),
        lambda: at.select_acceptance_truth(real, assets=None),
    ):
        with pytest.raises(at.AcceptanceSeedNotAuthorized):
            call()
    for bad in ("", "x" * 64, "A" * 64, "a" * 63):
        with pytest.raises(at.AcceptanceSeedNotAuthorized):
            at.select_orientation(real, reviewer_approval_sha256=bad)


def test_selector_has_no_access_to_search_fit_support_or_null_machinery():
    tree = ast.parse(Path(at.__file__).read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]
    forbidden = (
        "physical_ensemble", "batched", "geometry", "full_product", "chronology", "envelope",
        "null_geometry", "initial_modes", "parents", "relocation", "feasibility",
    )  # fmt: skip
    for node in imports:
        leaf = node.module.split(".")[-1]
        if leaf == "null_feasibility_truth":  # the frozen truth-only generator
            continue
        if leaf == "mosaic_fixture":  # raw-geometry helpers only; no search or support call
            assert {alias.name for alias in node.names} == {
                "_fixture_footprint_alternatives", "_offset_from_origin",
            }  # fmt: skip
            continue
        assert not any(part in leaf for part in forbidden), node.module
    source = Path(at.__file__).read_text()
    for token in ("run_night_search", "QualifiedSupport", "fit_gaia", "select_stage1_null_mode"):
        assert token not in source


def test_predicates_in_force_are_exactly_the_permitted_pre_search_set():
    assert at.PREDICATES_IN_FORCE == (
        "declared_domain",
        "finite_bound_model_valid",
        "earth_hill_and_bound_energy",
        "raw_detector_footprint_at_required_epochs",
    )
    epochs = at.required_epochs_minutes()
    assert epochs["original"] == (-30.0, -15.0, 30.0, 45.0)
    assert set(epochs) == {
        "original", "stage1_-1d", "stage1_+1d", "stage2_candidate_+46h", "stage2_candidate_-46h",
    }  # fmt: skip


def test_toy_selection_is_deterministic_and_records_typed_rejections():
    from indoria.phase06.mosaic_fixture import open_package0_assets

    assets = open_package0_assets()
    first = at.select_acceptance_truth(TOY_A, assets)
    again = at.select_acceptance_truth(TOY_A, assets)
    assert first.record() == again.record()
    assert first.status in {"selected", "HOLD"}
    assert first.amendment_sha256 == TOY_A
    for row in first.rejections:
        assert isinstance(row["reason"], str) and row["reason"]
    if first.status == "selected":
        assert first.truth is not None and first.truth.valid
        assert first.accepted_index == len(first.rejections) or first.accepted_index >= len(
            first.rejections
        )
        assert 0.10 < first.parameters["distance_au"] < 0.20
    else:
        assert len(first.rejections) == at.PROPOSAL_COUNT and first.accepted_index is None
