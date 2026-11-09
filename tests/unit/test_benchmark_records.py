import hashlib
from datetime import UTC, datetime

import pytest

from indoria.benchmark.bundle import freeze_outputs, verify_blind_payload
from indoria.benchmark.schemas import (
    canonical_sha256,
    seal_record,
    validate_record,
    verify_artifact,
)


def _artifact(kind: str, digest: str) -> dict:
    return {
        "path": f"{kind}.json",
        "sha256": digest * 64,
        "size_bytes": 1,
        "kind": kind,
        "media_type": "application/json",
    }


def test_cadence_first_freeze_schema_requires_frozen_diversity_gate():
    cases = [
        {
            "case_id": f"case-{index}",
            "window_id": f"window-{index}",
            "bundle": _artifact("blind_bundle", "a"),
            "truth": _artifact("benchmark_truth", "b"),
            "object_number": index + 1,
            "strata": ["bright_clean" if index < 2 else f"stratum-{index}"],
        }
        for index in range(8)
    ]
    freeze = seal_record(
        {
            "schema_name": "benchmark_freeze",
            "schema_version": 5,
            "status": "success",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "plan_id": "phase-03",
            "plan_sha256": "c" * 64,
            "curation_mode": "cadence_first_v1",
            "cadence_population_freeze": _artifact("phase03_cadence_first_population_freeze", "d"),
            "cadence_population_commitment": _artifact(
                "phase03_cadence_first_population_commitment", "e"
            ),
            "inventory": _artifact("phase03_cadence_first_inventory", "f"),
            "code_head": "1" * 40,
            "code_dirty": False,
            "source_inventory": {},
            "environment": {},
            "config_sha256": "2" * 64,
            "engine_config_sha256": "3" * 64,
            "cases": cases,
            "truth_sha256": "4" * 64,
            "input_sha256": "5" * 64,
            "minimums_met": True,
            "selection_counts": {
                "cases": 8,
                "objects": 6,
                "windows": 6,
                "nights": 4,
                "primary_strata": ["bright_clean", "faint", "slow"],
                "bright_clean_cases": 2,
            },
            "resource_counters": {},
        }
    )
    assert validate_record(freeze, "benchmark_freeze")["schema_version"] == 5
    with pytest.raises(ValueError, match="minimum diversity"):
        seal_record(
            {
                key: value
                for key, value in {
                    **freeze,
                    "selection_counts": {**freeze["selection_counts"], "nights": 3},
                }.items()
                if key != "record_id"
            }
        )


def test_cadence_first_freeze_commitment_uses_shared_verified_schema():
    commitment = seal_record(
        {
            "schema_name": "phase03_commitment",
            "schema_version": 1,
            "campaign_id": "phase03-cadence-first-v1",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "status": "verified_pushed",
            "freeze_kind": "benchmark_freeze",
            "freeze_sha256": "a" * 64,
            "plan_sha256": "b" * 64,
            "code_head": "c" * 40,
            "planning_commit_sha": "d" * 40,
            "planning_path": "records/PHASE-03-CADENCE-FIRST-FREEZE-B.json",
            "planning_file_sha256": "e" * 64,
            "planning_remote_ref": "refs/heads/main",
            "planning_remote_head": "d" * 40,
            "repository_private": True,
        }
    )
    assert validate_record(commitment, "phase03_commitment")["campaign_id"] == (
        "phase03-cadence-first-v1"
    )


def test_phase03_schema_rejects_missing_and_unknown_fields():
    base = seal_record(
        {
            "schema_name": "benchmark_scores",
            "schema_version": 1,
            "status": "success",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "input_freeze_artifact": {
                "path": "input.json",
                "sha256": "c" * 64,
                "size_bytes": 1,
                "kind": "benchmark_freeze",
                "media_type": "application/json",
            },
            "output_freeze_artifact": {
                "path": "output.json",
                "sha256": "d" * 64,
                "size_bytes": 1,
                "kind": "candidate_output_freeze",
                "media_type": "application/json",
            },
            "output_commitment_attestation_artifact": {
                "path": "commitment.json",
                "sha256": "e" * 64,
                "size_bytes": 1,
                "kind": "phase03_output_commitment_attestation",
                "media_type": "application/json",
            },
            "input_freeze_sha256": "a" * 64,
            "output_freeze_sha256": "b" * 64,
            "denominators": {},
            "metrics": {},
            "metrics_by_stratum": {},
            "metrics_by_object": {},
            "failures": [],
            "case_scores": [],
            "limitations": [],
        }
    )
    assert validate_record(base)["schema_name"] == "benchmark_scores"
    with pytest.raises(ValueError):
        validate_record({**base, "oops": 1})
    with pytest.raises(ValueError):
        validate_record({k: v for k, v in base.items() if k != "failures"})


def test_freeze_a_binding_uses_its_own_schema_fields():
    artifact = {
        "path": "equivalence.json",
        "sha256": "a" * 64,
        "size_bytes": 10,
        "kind": "phase03_pool_equivalence_proof",
        "media_type": "application/json",
    }
    binding = seal_record(
        {
            "schema_name": "freeze_a_execution_binding",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "success",
            "predecessor_freeze_sha256": "b" * 64,
            "predecessor_pool_sha256": "c" * 64,
            "predecessor_commitment_sha256": "d" * 64,
            "predecessor_planning_commit_sha": "1" * 40,
            "sbdb_info_sha256": "e" * 64,
            "sbdb_snapshot_sha256": "f" * 64,
            "original_plan_sha256": "0" * 64,
            "original_plan_commit": "2" * 40,
            "amended_plan_sha256": "3" * 64,
            "amended_plan_commit": "4" * 40,
            "original_config_sha256": "5" * 64,
            "scientific_pool_sha256": "6" * 64,
            "equivalence_proof_sha256": artifact["sha256"],
            "equivalence_proof_artifact": artifact,
            "authorized_code_head": "7" * 40,
            "membership_order_unchanged": True,
            "reason": "authorized_pre_discovery_execution_code_rebind",
        }
    )
    assert validate_record(binding, "freeze_a_execution_binding") == binding


def test_discovery_execution_binding_is_strict_and_preserves_source_ledger():
    failed_discovery = {
        "path": "data/derived/failed-discovery.json",
        "sha256": "8282f80704099217665098c0ac320d6e1b2a871268d3406b632279d9b2bb6f5b",
        "size_bytes": 10,
        "kind": "benchmark_discovery",
        "media_type": "application/json",
    }
    corrected_discovery = {
        "path": "data/derived/corrected-discovery.json",
        "sha256": "b" * 64,
        "size_bytes": 20,
        "kind": "benchmark_discovery",
        "media_type": "application/json",
    }
    binding = seal_record(
        {
            "schema_name": "discovery_execution_binding",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "success",
            "target_code_repository": "AIndoria/indoria-survey",
            "predecessor_freeze_sha256": "c" * 64,
            "predecessor_freeze_a_binding_sha256": "d" * 64,
            "predecessor_most_corpus_binding_sha256": "e" * 64,
            "predecessor_most_corpus_attestation_sha256": "f" * 64,
            "most_corpus_commitment_sha256": "0" * 64,
            "most_corpus_manifest_sha256": "1" * 64,
            "ibe_corpus_commitment_sha256": "2" * 64,
            "ibe_corpus_manifest_sha256": "3" * 64,
            "ibe_corpus_commitment_commit": "4" * 40,
            "ibe_corpus_attestation_sha256": "5" * 64,
            "ibe_corpus_attestation_commit": "6" * 40,
            "failed_discovery_artifact": failed_discovery,
            "corrected_discovery_artifact": corrected_discovery,
            "pool_scientific_sha256": "7" * 64,
            "config_sha256": "8" * 64,
            "original_plan_sha256": "d" * 64,
            "original_plan_commit": "e" * 40,
            "plan_sha256": "9" * 64,
            "plan_commit": "a" * 40,
            "discovery_code_head": "b" * 40,
            "authorized_code_head": "c" * 40,
            "source_requests_unchanged": True,
            "offline_reparse_only": True,
            "cumulative_source_ledger": {
                "sbdb_requests": 2,
                "most_requests": 128,
                "most_table_requests": 0,
                "ibe_requests": 128,
                "horizons_requests": 0,
                "total_logical_requests": 258,
                "attempts": 258,
                "response_bytes": 12295879,
                "active_seconds": 3382.1,
                "archive_products": 0,
                "archive_product_bytes": 0,
            },
            "reason": "sealed_ibe_evidence_reparsed_after_provenance_adapter_defect",
        }
    )

    assert validate_record(binding, "discovery_execution_binding") == binding
    successor = {
        **binding,
        "schema_version": 2,
        "predecessor_discovery_binding_sha256": "d" * 64,
        "predecessor_discovery_attestation_sha256": "e" * 64,
        "predecessor_discovery_binding_commit": "f" * 40,
        "predecessor_discovery_code_head": "0" * 40,
        "reason": "current_head_most_binding_verification_call_corrected_after_no_request_failure",
    }
    successor = seal_record(successor)
    assert validate_record(successor, "discovery_execution_binding") == successor
    second_successor_reason = seal_record(
        {
            **successor,
            "reason": "curation_source_corpus_payload_key_corrected_after_no_request_failure",
        }
    )
    assert validate_record(second_successor_reason, "discovery_execution_binding")

    endpoint_successor = seal_record(
        {
            **successor,
            "schema_version": 3,
            "horizons_failure_corpus_path": "reports/evidence/phase03/failure-corpus.json",
            "horizons_failure_corpus_file_sha256": "1" * 64,
            "horizons_failure_corpus_manifest_sha256": "2" * 64,
            "horizons_failure_corpus_commit": "3" * 40,
            "horizons_failure_request_count": 5,
            "cumulative_source_ledger": {
                **successor["cumulative_source_ledger"],
                "horizons_requests": 5,
                "total_logical_requests": 263,
                "attempts": 263,
                "response_bytes": 12296609,
                "active_seconds": 3387.4028078910196,
            },
            "reason": "horizons_endpoint_corrected_after_sealed_http_404_corpus",
        }
    )
    assert validate_record(endpoint_successor, "discovery_execution_binding")

    curation_successor = seal_record(
        {
            **endpoint_successor,
            "schema_version": 4,
            "source_execution_corpus_path": "reports/evidence/phase03/source-corpus.json",
            "source_execution_corpus_file_sha256": "6" * 64,
            "source_execution_corpus_manifest_sha256": "7" * 64,
            "source_execution_corpus_commit": "8" * 40,
            "source_execution_request_count": 1,
            "failed_curation_artifact": {
                "path": "runs/failed-inventory.json",
                "sha256": "9" * 64,
                "size_bytes": 25,
                "kind": "benchmark_inventory",
                "media_type": "application/json",
            },
            "cumulative_source_ledger": {
                **endpoint_successor["cumulative_source_ledger"],
                "horizons_requests": 6,
                "total_logical_requests": 264,
                "attempts": 264,
                "response_bytes": 12311322,
                "active_seconds": 3400.064211458084,
                "archive_products": 1,
                "archive_product_bytes": 37872380,
            },
            "reason": "archive_client_cleanup_fixed_after_sealed_source_attempt",
        }
    )
    assert validate_record(curation_successor, "discovery_execution_binding")

    post_serialization_successor = seal_record(
        {
            **curation_successor,
            "schema_version": 5,
            "offline_reparse_only": False,
            "curation_attempt_corpus_path": (
                "reports/evidence/phase03/curation-attempt-corpus.json"
            ),
            "curation_attempt_corpus_file_sha256": "a" * 64,
            "curation_attempt_corpus_manifest_sha256": "b" * 64,
            "curation_attempt_corpus_commit": "c" * 40,
            "curation_attempt_horizons_request_count": 4,
            "predecessor_curation_binding_sha256": "d" * 64,
            "predecessor_curation_binding_commit": "aa33302999d874c58aed8ae258200943435b4727",
            "predecessor_curation_attestation_sha256": "e" * 64,
            "predecessor_curation_attestation_commit": "c163bd7363790fa13612c48e4a7a54b2ad232bd1",
            "cumulative_source_ledger": {
                **curation_successor["cumulative_source_ledger"],
                "horizons_requests": 10,
                "total_logical_requests": 268,
                "attempts": 268,
                "response_bytes": 12367449,
                "active_seconds": 3517.4349938820815,
                "archive_products": 8,
                "archive_product_bytes": 378745130,
            },
            "reason": "json_serialization_fixed_after_sealed_curation_attempt",
        }
    )
    assert validate_record(post_serialization_successor, "discovery_execution_binding")

    invalid_post_serialization_successor = {
        **post_serialization_successor,
        "curation_attempt_corpus_path": "../untrusted.json",
    }
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_post_serialization_successor)

    invalid_post_serialization_ledger = {
        **post_serialization_successor,
        "cumulative_source_ledger": dict(post_serialization_successor["cumulative_source_ledger"]),
    }
    invalid_post_serialization_ledger["cumulative_source_ledger"]["horizons_requests"] = 9
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_post_serialization_ledger)

    metadata_parent_successor = seal_record(
        {
            **post_serialization_successor,
            "schema_version": 6,
            "curation_attempt_r3_v8_corpus_path": (
                "reports/evidence/phase03/curation-attempt-r3-v8.json"
            ),
            "curation_attempt_r3_v8_corpus_file_sha256": "f" * 64,
            "curation_attempt_r3_v8_corpus_manifest_sha256": "0" * 64,
            "curation_attempt_r3_v8_corpus_commit": "1" * 40,
            "predecessor_execution_binding_v8_sha256": "2" * 64,
            "predecessor_execution_binding_v8_commit": "ed5544a4eb87990f9d4b205cc0f2378df4a57830",
            "predecessor_execution_attestation_v8_sha256": "3" * 64,
            "predecessor_execution_attestation_v8_commit": "58dcb50af8ba0904a4b6896ac2fbe1957e2bbcd9",
            "curation_attempt_r3_v8_inventory_artifact": {
                "path": "runs/inventory.json",
                "sha256": "4" * 64,
                "size_bytes": 100,
                "kind": "benchmark_inventory",
                "media_type": "application/json",
            },
            "curation_attempt_r3_v8_budget_artifact": {
                "path": "data/campaign-budget.json",
                "sha256": "5" * 64,
                "size_bytes": 200,
                "kind": "phase03_campaign_budget",
                "media_type": "application/json",
            },
            "cumulative_source_ledger": {
                **post_serialization_successor["cumulative_source_ledger"],
                "horizons_requests": 10,
                "total_logical_requests": 268,
                "attempts": 268,
                "response_bytes": 12367449,
                "active_seconds": 3537.9441704900237,
                "archive_products": 8,
                "archive_product_bytes": 378745700,
            },
            "reason": "metadata_parent_record_normalized_after_sealed_curation_failure",
        }
    )
    assert validate_record(metadata_parent_successor, "discovery_execution_binding")

    invalid_metadata_parent_path = {
        **metadata_parent_successor,
        "curation_attempt_r3_v8_corpus_path": "../escape.json",
    }
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_metadata_parent_path)

    r4_inventory_artifact = {
        "path": "runs/phase03/object-aware-v1/inventory-r4.json",
        "sha256": "6" * 64,
        "size_bytes": 300,
        "kind": "benchmark_inventory",
        "media_type": "application/json",
    }
    r4_budget_artifact = {
        "path": "data/derived/phase03-object-aware-v1/campaign-budget.json",
        "sha256": "7" * 64,
        "size_bytes": 400,
        "kind": "phase03_campaign_budget",
        "media_type": "application/json",
    }
    product_evidence_successor = seal_record(
        {
            **metadata_parent_successor,
            "schema_version": 7,
            "offline_reparse_only": False,
            "curation_attempt_r4_v9_corpus_path": (
                "reports/evidence/phase03/curation-attempt-r4-v9-corpus-commitment.json"
            ),
            "curation_attempt_r4_v9_corpus_file_sha256": "8" * 64,
            "curation_attempt_r4_v9_corpus_manifest_sha256": "9" * 64,
            "curation_attempt_r4_v9_corpus_commit": "a" * 40,
            "predecessor_execution_binding_v9_sha256": "b" * 64,
            "predecessor_execution_binding_v9_commit": "66fc76e183457fb00022ace5b5abd153f905d84a",
            "predecessor_execution_attestation_v9_sha256": "c" * 64,
            "predecessor_execution_attestation_v9_commit": "5d51555066bb01db10d0a1729386fa47acc531ec",
            "curation_attempt_r4_inventory_artifact": r4_inventory_artifact,
            "curation_attempt_r4_budget_artifact": r4_budget_artifact,
            "failed_curation_artifact": r4_inventory_artifact,
            "cumulative_source_ledger": {
                **metadata_parent_successor["cumulative_source_ledger"],
                "active_seconds": 3621.7517130940687,
                "archive_products": 11,
                "archive_product_bytes": 568129120,
            },
            "reason": "phase02_artifact_evidence_projection_fixed_after_sealed_curation_failure",
        }
    )
    assert validate_record(product_evidence_successor, "discovery_execution_binding")

    invalid_product_evidence_path = {
        **product_evidence_successor,
        "curation_attempt_r4_v9_corpus_path": "../escape.json",
    }
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_product_evidence_path)

    invalid_product_evidence_ledger = {
        **product_evidence_successor,
        "cumulative_source_ledger": dict(product_evidence_successor["cumulative_source_ledger"]),
    }
    invalid_product_evidence_ledger["cumulative_source_ledger"]["archive_products"] = 12
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_product_evidence_ledger)

    r5_inventory_artifact = {
        "path": "runs/phase03/object-aware-v1/inventory-r5.json",
        "sha256": "a" * 64,
        "size_bytes": 500,
        "kind": "benchmark_inventory",
        "media_type": "application/json",
    }
    r5_budget_artifact = {
        "path": "data/derived/phase03-object-aware-v1/campaign-budget-r5-v10.json",
        "sha256": "b" * 64,
        "size_bytes": 600,
        "kind": "phase03_campaign_budget",
        "media_type": "application/json",
    }
    request_projection_successor = seal_record(
        {
            **product_evidence_successor,
            "schema_version": 8,
            "curation_attempt_r5_v10_corpus_path": (
                "reports/evidence/phase03/curation-attempt-r5-v10-corpus-commitment.json"
            ),
            "curation_attempt_r5_v10_corpus_file_sha256": "c" * 64,
            "curation_attempt_r5_v10_corpus_manifest_sha256": "d" * 64,
            "curation_attempt_r5_v10_corpus_commit": "e" * 40,
            "predecessor_execution_binding_v10_sha256": "f" * 64,
            "predecessor_execution_binding_v10_commit": "ad7a8a345427a17f62602e562a741a2f031ca4b2",
            "predecessor_execution_attestation_v10_sha256": "1" * 64,
            "predecessor_execution_attestation_v10_commit": "a50d1db7fc4e9f3df9cc75a5f0eaa971480f20fb",
            "curation_attempt_r5_inventory_artifact": r5_inventory_artifact,
            "curation_attempt_r5_budget_artifact": r5_budget_artifact,
            "failed_curation_artifact": r5_inventory_artifact,
            "cumulative_source_ledger": {
                **product_evidence_successor["cumulative_source_ledger"],
                "active_seconds": 3621.9361742560286,
            },
            "reason": "phase02_archive_request_evidence_projection_fixed_after_sealed_r5_curation_failure",
        }
    )
    assert validate_record(request_projection_successor, "discovery_execution_binding")

    invalid_r5_artifact_link = {
        **request_projection_successor,
        "failed_curation_artifact": r5_inventory_artifact | {"sha256": "2" * 64},
    }
    with pytest.raises(ValueError, match="r5 failed curation artifact identity mismatch"):
        seal_record(invalid_r5_artifact_link)

    invalid_successor = {
        **successor,
        "predecessor_discovery_binding_sha256": "not-a-hash",
    }
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_successor)

    invalid_ledger = {
        **binding,
        "cumulative_source_ledger": dict(binding["cumulative_source_ledger"]),
    }
    invalid_ledger["cumulative_source_ledger"]["most_requests"] = 127
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_ledger)

    invalid_head = {**binding, "authorized_code_head": "not-a-commit"}
    with pytest.raises(ValueError, match="discovery execution binding is invalid"):
        seal_record(invalid_head)


def test_most_corpus_binding_requires_contained_planning_paths():
    artifact = {
        "path": "discovery.json",
        "sha256": "a" * 64,
        "size_bytes": 10,
        "kind": "phase03_corrected_most_discovery",
        "media_type": "application/json",
    }
    binding = {
        "schema_name": "most_corpus_execution_binding",
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "campaign_id": "phase03-object-aware-v1",
        "status": "success",
        "predecessor_freeze_sha256": "b" * 64,
        "predecessor_pool_sha256": "c" * 64,
        "predecessor_pool_commitment_sha256": "d" * 64,
        "predecessor_pool_commitment_commit": "1" * 40,
        "predecessor_pool_commitment_path": "reports/evidence/phase03/pool.json",
        "predecessor_freeze_a_binding_sha256": "e" * 64,
        "predecessor_freeze_a_binding_commit": "2" * 40,
        "predecessor_freeze_a_binding_path": "reports/evidence/phase03/freeze-a-binding.json",
        "predecessor_freeze_a_attestation_sha256": "f" * 64,
        "predecessor_freeze_a_attestation_commit": "3" * 40,
        "predecessor_freeze_a_attestation_path": "reports/evidence/phase03/freeze-a-attestation.json",
        "scientific_pool_sha256": "0" * 64,
        "source_corpus_commitment_sha256": "4" * 64,
        "source_corpus_commitment_commit": "5" * 40,
        "source_corpus_commitment_path": "reports/evidence/phase03/corpus.json",
        "source_corpus_manifest_sha256": "6" * 64,
        "sbdb_info_sha256": "7" * 64,
        "sbdb_snapshot_sha256": "8" * 64,
        "historical_discovery_sha256": "9" * 64,
        "corrected_discovery_artifact": artifact,
        "original_plan_sha256": "a" * 64,
        "original_plan_commit": "a" * 40,
        "amended_plan_sha256": "b" * 64,
        "amended_plan_commit": "b" * 40,
        "original_config_sha256": "c" * 64,
        "target_code_repository": "AIndoria/indoria-survey",
        "authorized_code_head": "c" * 40,
        "source_requests_unchanged": True,
        "pool_membership_order_unchanged": True,
        "cumulative_source_ledger": {
            "sbdb_requests": 2,
            "most_requests": 128,
            "total_logical_requests": 130,
            "attempts": 130,
            "response_bytes": 12263577,
            "active_seconds": 1639.807637793012,
            "ibe_requests_before_binding": 0,
            "horizons_requests_before_binding": 0,
            "archive_products_before_binding": 0,
        },
        "reason": "authorized_pre_freeze_b_immutable_most_parser_correction",
    }
    assert validate_record(seal_record(binding), "most_corpus_execution_binding")
    invalid = dict(binding)
    invalid["predecessor_freeze_a_binding_path"] = "../outside.json"
    with pytest.raises(ValueError):
        seal_record(invalid)


def test_inventory_schema_preserves_uncertain_budget_carryover_accounting():
    artifact = {
        "path": "carryover.json",
        "sha256": "a" * 64,
        "size_bytes": 1,
        "kind": "phase03_budget_carryover",
        "media_type": "application/json",
    }
    record = seal_record(
        {
            "schema_name": "benchmark_inventory",
            "schema_version": 1,
            "plan_id": "phase-03",
            "plan_sha256": "b" * 64,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "status": "incomplete",
            "census": {**artifact, "kind": "phase02_census"},
            "selection_policy": {},
            "groups_examined": 0,
            "windows": [],
            "truth_requests": [],
            "budget_carryover": {
                "artifact": artifact,
                "truth_requests_consumed": 3,
                "truth_requests_lower_bound": 2,
                "truth_requests_exact": False,
                "truth_request_accounting": {
                    "prepared_windows": 1,
                    "skybot_calls_lower_bound": 1,
                    "horizons_error_responses_lower_bound": 1,
                    "interrupted_horizons_call_possible": True,
                    "additional_logical_requests_upper_bound": 3,
                    "method": "test accounting",
                },
                "truth_elapsed_seconds_consumed": 4.0,
                "elapsed_charge_is_upper_bound": True,
                "acquisition_elapsed_seconds_consumed": 4.0,
                "unique_product_pairs_consumed": 0,
                "product_bytes_consumed": 0,
                "product_pairs": [],
                "previous_cache_reused_products": [],
                "truth_response_blobs": [],
                "limitations": ["synthetic test evidence"],
            },
            "exclusions": [],
            "resource_summary": {},
        }
    )

    assert validate_record(record)["budget_carryover"]["truth_requests_lower_bound"] == 2

    invalid = {**record, "budget_carryover": {**record["budget_carryover"]}}
    invalid["budget_carryover"]["truth_request_accounting"] = {
        **invalid["budget_carryover"]["truth_request_accounting"],
        "additional_logical_requests_upper_bound": 4,
    }
    with pytest.raises(ValueError, match="request accounting"):
        seal_record(invalid)


def test_truth_schema_accepts_and_checks_prediction_timestamps():
    stamp = "2018-08-03T07:37:25.000Z"
    record = {
        "schema_name": "benchmark_truth",
        "schema_version": 1,
        "case_id": "case-1",
        "window_id": "window-1",
        "object_number": 12345,
        "observer": "I41",
        "observer_metadata": {"synthetic": True},
        "coordinate_frame": "ICRF",
        "time_scale": "UTC",
        "exposures": [
            {
                "exposure_id": f"exposure-{index}",
                "midpoint_utc": stamp,
                "midpoint_prediction": {
                    "time_utc": stamp,
                    "ra_deg": 12.0,
                    "dec_deg": -3.0,
                },
            }
            for index in range(4)
        ],
        "sources": [{"source": "synthetic test evidence"}],
        "eligibility": {},
        "strata": [],
    }

    assert seal_record(record)["schema_name"] == "benchmark_truth"

    missing_observer_evidence = {**record, "observer_metadata": {}}
    with pytest.raises(ValueError, match="I41 authoritative observer evidence"):
        seal_record(missing_observer_evidence)

    mismatched = {**record, "exposures": [dict(exposure) for exposure in record["exposures"]]}
    mismatched["exposures"][0]["midpoint_prediction"] = {
        **mismatched["exposures"][0]["midpoint_prediction"],
        "time_utc": "2018-08-03T07:37:25.010Z",
    }
    with pytest.raises(ValueError, match="prediction timestamp"):
        seal_record(mismatched)


def test_artifact_hash_size_and_containment(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{}")
    d = {
        "path": "x.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
        "size_bytes": 2,
        "kind": "test",
        "media_type": "application/json",
    }
    assert verify_artifact(tmp_path, d) == p
    with pytest.raises(ValueError):
        verify_artifact(tmp_path, {**d, "path": "../x.json"})


def test_artifact_verifier_rejects_symlink_even_when_target_is_inside_root(tmp_path):
    target = tmp_path / "real.json"
    target.write_text("{}")
    link = tmp_path / "alias.json"
    link.symlink_to(target)
    artifact = {
        "path": "alias.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
        "size_bytes": 2,
        "kind": "test",
        "media_type": "application/json",
    }

    with pytest.raises(ValueError, match="symlinked"):
        verify_artifact(tmp_path, artifact)


def test_truth_fields_denied_and_output_freeze_sealed(tmp_path):
    with pytest.raises(ValueError):
        verify_blind_payload({"case_id": "abc", "object_number": 12})
    artifacts = {}
    for name in ("bundle.json", "result.json", "candidates.json", "tracklets.json"):
        path = tmp_path / name
        path.write_text("{}\n")
        artifacts[name] = path
    record = freeze_outputs(
        tmp_path,
        [
            {
                "case_id": "neutral-1",
                "status": "success",
                "failure_code": None,
                "elapsed_seconds": 1.0,
                "bundle_path": "bundle.json",
                "result_path": "result.json",
                "scientific_outputs": [
                    {"path": "candidates.json", "kind": "candidates"},
                    {"path": "tracklets.json", "kind": "tracklets"},
                ],
            }
        ],
        input_freeze_sha256="a" * 64,
        code_head="b" * 40,
    )
    assert record["aggregate_sha256"] == canonical_sha256(
        {"cases": record["cases"], "outputs": record["outputs"]}
    )


def test_target_identifying_fits_header_is_rejected(tmp_path):
    from astropy.io import fits

    from indoria.benchmark.bundle import verify_blind_fits_headers

    path = tmp_path / "target.fits"
    hdu = fits.PrimaryHDU(data=[[1.0]])
    hdu.header["TARGETID"] = "12345"
    hdu.writeto(path)
    with pytest.raises(ValueError, match="target-identifying"):
        verify_blind_fits_headers(path)
