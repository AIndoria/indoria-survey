from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from indoria.benchmark.config import load_config
from indoria.benchmark.discovery import DiscoveryContractError
from indoria.benchmark.discovery_client import CampaignBudget, DiscoveryRequestError
from indoria.benchmark.ibe_tranche2 import (
    CONFIG_SHA256,
    END_INDEX,
    MAX_NEW_IBE,
    ORIGINAL_PLAN_COMMIT,
    ORIGINAL_PLAN_SHA256,
    PLAN_COMMIT,
    PLAN_SHA256,
    START_INDEX,
    TOTAL_IBE_CAP,
    validate_frozen_pool_sampling_roles,
    validate_ibe_tranche2_attestation,
    validate_ibe_tranche2_binding,
)
from indoria.benchmark.schemas import canonical_sha256, seal_record, validate_record

PROJECT = Path(__file__).resolve().parents[2]


def _config():
    return load_config(PROJECT / "configs/phase03/object-aware.toml", PROJECT)


def _parent(path: str, *, manifest: bool = False) -> dict:
    value = {"path": path, "sha256": "a" * 64, "size_bytes": 1}
    if manifest:
        value["manifest_sha256"] = "b" * 64
    return value


def _seal_local(value: dict) -> dict:
    body = dict(value)
    body["record_id"] = "sha256:" + canonical_sha256(body)
    return body


def _binding():
    parents = {
        name: _parent(f"parents/{name}.json", manifest=name == "ibe_commitment")
        for name in (
            "pool_freeze",
            "pool_record",
            "pool_commitment",
            "most_source_corpus",
            "most_binding",
            "most_attestation",
            "ibe_commitment",
            "ibe_attestation",
            "previous_discovery",
            "r6_inventory",
            "budget",
        )
    }
    return _seal_local(
        {
            "schema_name": "phase03_ibe_tranche2_execution_binding",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "success",
            "plan_sha256": PLAN_SHA256,
            "plan_commit": PLAN_COMMIT,
            "original_plan_sha256": ORIGINAL_PLAN_SHA256,
            "original_plan_commit": ORIGINAL_PLAN_COMMIT,
            "authorized_code_head": "1" * 40,
            "code_dirty": False,
            "config_sha256": CONFIG_SHA256,
            "frozen_scientific_config_sha256": CONFIG_SHA256,
            "pool_scientific_sha256": "130268cbef067d0862fc9a21e7c42ec186b2bfd2a3d718566579c50d0fc129ea",
            "parents": parents,
            "cumulative_resource_baseline": {
                "logical_requests": {
                    "sbdb": 2,
                    "most": 128,
                    "most_table": 0,
                    "ibe": 128,
                    "horizons": 10,
                },
                "total_logical_requests": 268,
                "attempts": 268,
                "source_response_bytes": 12367449,
                "archive_product_attempts": 35,
                "archive_product_bytes": 568129120,
                "unique_exposure_pairs": 11,
                "unique_product_identities": 19,
                "active_seconds": 3674.1151343870442,
            },
            "authorized_ibe_queue": {
                "start_index_inclusive": 128,
                "end_index_exclusive": 384,
                "max_new_logical_requests": 256,
                "cumulative_ibe_total_cap": 384,
                "prior_ibe_requests": 128,
                "prohibited_indices": [0, 128],
                "first_forbidden_index": 384,
            },
            "no_new_sbdb_or_most_requests": True,
            "no_prior_ibe_repeat": True,
            "no_pool_or_group_substitution": True,
            "r6_eligible_rows_preserved": 2,
            "reason": "reviewer_authorized_single_ibe_continuation_tranche",
        }
    )


def test_authorized_ibe_tranche_only_raises_cumulative_cap_to_384(tmp_path):
    config = _config()
    budget = CampaignBudget(tmp_path, config, ibe_tranche2_authorized=True)
    try:
        budget.state["logical_requests"]["ibe"] = 128
        for index in range(MAX_NEW_IBE):
            budget.reserve(
                f"tranche2-{index}",
                "ibe",
                "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
                [],
                1,
            )
        assert budget.state["logical_requests"]["ibe"] == TOTAL_IBE_CAP
        with pytest.raises(DiscoveryRequestError, match="ibe_logical_request_cap"):
            budget.reserve(
                "forbidden-384",
                "ibe",
                "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
                [],
                1,
            )
    finally:
        budget.close()


def test_ordinary_budget_keeps_the_original_ibe_cap(tmp_path):
    config = _config()
    budget = CampaignBudget(tmp_path, config)
    try:
        budget.state["logical_requests"]["ibe"] = 128
        with pytest.raises(DiscoveryRequestError, match="ibe_logical_request_cap"):
            budget.reserve(
                "unauthorized-tranche-request",
                "ibe",
                "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
                [],
                1,
            )
    finally:
        budget.close()


def test_authorized_tranche_binding_is_fixed_to_queue_128_through_383():
    binding = _binding()
    assert START_INDEX == 128
    assert END_INDEX == 384
    assert MAX_NEW_IBE == 256
    assert validate_ibe_tranche2_binding(binding) is binding

    changed = dict(binding)
    changed["authorized_ibe_queue"] = {
        **binding["authorized_ibe_queue"],
        "end_index_exclusive": 385,
    }
    changed.pop("record_id")
    changed = _seal_local(changed)
    with pytest.raises(DiscoveryContractError):
        validate_ibe_tranche2_binding(changed)


def test_binding_validates_every_parent_and_rejects_unknown_ledger_fields():
    binding = _binding()
    changed = dict(binding)
    changed["parents"] = {key: dict(value) for key, value in binding["parents"].items()}
    changed["parents"]["pool_freeze"]["sha256"] = "not-a-sha256"
    changed.pop("record_id")
    changed = _seal_local(changed)
    with pytest.raises(DiscoveryContractError, match="parent_invalid"):
        validate_ibe_tranche2_binding(changed)

    changed = dict(binding)
    changed["cumulative_resource_baseline"] = {
        **binding["cumulative_resource_baseline"],
        "unreviewed_field": 1,
    }
    changed.pop("record_id")
    changed = _seal_local(changed)
    with pytest.raises(DiscoveryContractError, match="resource_baseline_invalid"):
        validate_ibe_tranche2_binding(changed)


def test_push_attestation_accepts_a_git_commit_sha_and_binds_its_parents():
    binding = _binding()
    commit = "c" * 40
    attestation = _seal_local(
        {
            "schema_name": "phase03_ibe_tranche2_execution_attestation",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "verified_pushed",
            "binding_sha256": "b" * 64,
            "binding_path": "reports/evidence/phase03/ibe-tranche2-execution-binding.json",
            "binding_commit": commit,
            "code_head": binding["authorized_code_head"],
            "plan_sha256": PLAN_SHA256,
            "remote_ref": "refs/heads/main",
            "remote_head": commit,
            "binding_commit_is_ancestor": True,
            "repository_private": True,
        }
    )
    assert validate_ibe_tranche2_attestation(binding, attestation) is attestation


def test_frozen_pool_validation_allows_disjoint_neo_supplement_roles():
    objects = []
    for h_bin in ("H_lt_10", "H_10_14", "H_14_18", "H_18_22"):
        for index in range(12):
            objects.append({"sampling_roles": [h_bin], "neo": "Y" if h_bin == "H_18_22" else "N"})
    objects.extend({"sampling_roles": ["neo_additional"], "neo": "Y"} for _ in range(16))

    summary = validate_frozen_pool_sampling_roles({"objects": objects})

    assert summary == {
        "primary_h_bin_counts": {
            "H_10_14": 12,
            "H_14_18": 12,
            "H_18_22": 12,
            "H_lt_10": 12,
        },
        "neo_supplement_count": 16,
        "selected_neo_count": 28,
    }


def test_frozen_pool_validation_rejects_non_neo_supplement_and_wrong_bin_counts():
    objects = [
        {"sampling_roles": [h_bin], "neo": "N"}
        for h_bin in ("H_lt_10", "H_10_14", "H_14_18", "H_18_22")
        for _ in range(12)
    ]
    objects.extend({"sampling_roles": ["neo_additional"], "neo": "N"} for _ in range(16))

    with pytest.raises(DiscoveryContractError, match="pool_primary_h_bin_invalid"):
        validate_frozen_pool_sampling_roles({"objects": objects})


def test_cumulative_discovery_schema_enforces_the_fixed_queue_indices():
    def artifact(kind):
        return {
            "path": "evidence.json",
            "sha256": "a" * 64,
            "size_bytes": 1,
            "kind": kind,
            "media_type": "application/json",
        }

    record = seal_record(
        {
            "schema_name": "benchmark_discovery",
            "schema_version": 4,
            "campaign_id": "phase03-object-aware-v1",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "plan_sha256": "b" * 64,
            "status": "success",
            "pool_freeze": artifact("object_pool_freeze"),
            "pool_commitment": artifact("phase03_commitment"),
            "most_source_corpus": artifact("phase03_corrected_most_discovery"),
            "execution_binding": artifact("most_corpus_execution_binding"),
            "execution_attestation": artifact("most_corpus_execution_attestation"),
            "ibe_source_corpus": artifact("phase03_ibe_response_corpus_commitment"),
            "ibe_source_corpus_attestation": artifact("phase03_source_corpus_push_attestation"),
            "discovery_execution_binding": artifact("phase03_ibe_tranche2_execution_binding"),
            "discovery_execution_attestation": artifact(
                "phase03_ibe_tranche2_execution_attestation"
            ),
            "previous_discovery": artifact("benchmark_discovery"),
            "previous_inventory": artifact("benchmark_inventory"),
            "tranche2_binding": artifact("phase03_ibe_tranche2_execution_binding"),
            "tranche2_attestation": artifact("phase03_ibe_tranche2_execution_attestation"),
            "tranche2": {
                "start_index_inclusive": 128,
                "end_index_exclusive": 384,
                "max_new_ibe_requests": 256,
                "new_ibe_requests": 256,
                "queried_groups": 256,
                "logical_requests_issued": 256,
                "complete_groups": 256,
                "failed_groups": 0,
                "unqueried_after_resource_stop": 0,
                "first_tranche_horizon_screened": 5,
                "new_horizon_screened": 91,
                "cumulative_horizon_screened": 96,
                "stopped_by": None,
            },
            "exposure_exclusion_list": artifact("phase03_exposure_exclusion_list"),
            "exposure_exclusion_identity_count": 1,
            "exposure_exclusion_identity_set_sha256": "c" * 64,
            "code_head": "d" * 40,
            "config_sha256": "e" * 64,
            "source_documentation": [],
            "population": {},
            "requests": [],
            "groups": [
                {
                    "queue_index": index,
                    **(
                        {"tranche": "tranche2"}
                        if 128 <= index < 384
                        else {"tranche": "not_authorized"}
                        if index >= 384
                        else {}
                    ),
                }
                for index in range(5054)
            ],
            "proposals": [
                {"queue_index": 0, "tranche_origin": "tranche1"},
                {"queue_index": 128, "tranche_origin": "tranche2"},
                {"queue_index": 384, "tranche_origin": "not_authorized"},
            ],
            "resources": {},
            "inventory_complete": True,
            "stop_reason": None,
        }
    )
    assert (
        validate_record(record, "benchmark_discovery")["tranche2"]["start_index_inclusive"] == 128
    )
    malformed = dict(record)
    malformed["groups"] = list(record["groups"])
    malformed["groups"][128] = {"queue_index": 129}
    malformed.pop("record_id")
    malformed["record_id"] = "sha256:" + canonical_sha256(malformed)
    with pytest.raises(ValueError, match="queue identity"):
        validate_record(malformed, "benchmark_discovery")

    malformed = dict(record)
    malformed["proposals"] = [dict(item) for item in record["proposals"]]
    malformed["proposals"][1]["tranche_origin"] = "tranche1"
    malformed.pop("record_id")
    malformed["record_id"] = "sha256:" + canonical_sha256(malformed)
    with pytest.raises(ValueError, match="proposal tranche provenance"):
        validate_record(malformed, "benchmark_discovery")
