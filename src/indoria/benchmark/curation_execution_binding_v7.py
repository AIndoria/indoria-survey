"""Successor binding for the sealed r4 artifact-provenance correction."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.config import load_config
from indoria.benchmark.corpus_binding import verify_most_corpus_binding
from indoria.benchmark.discovery import DiscoveryContractError
from indoria.benchmark.discovery_binding import (
    AMENDED_PLAN_COMMIT,
    AMENDED_PLAN_SHA256,
    BUDGET_PATH,
    CORRECTED_DISCOVERY_PATH,
    IBE_ATTESTATION_PATH,
    IBE_COMMITMENT_PATH,
    MOST_ATTESTATION_PATH,
    MOST_BINDING_PATH,
    ORIGINAL_CONFIG_SHA256,
    ORIGINAL_PLAN_COMMIT,
    ORIGINAL_PLAN_SHA256,
    POOL_FREEZE_PATH,
    POOL_RECORD_PATH,
    POOL_SCIENTIFIC_SHA256,
)
from indoria.benchmark.ibe_corpus import verify_ibe_response_corpus
from indoria.benchmark.schemas import canonical_sha256, seal_record, validate_record
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

ATTEMPT_R4_LOCAL_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/curation-attempt-r4-v9-corpus-commitment.json"
)
ATTEMPT_R4_PLANNING_PATH = "reports/evidence/phase03/curation-attempt-r4-v9-corpus-commitment.json"
ATTEMPT_R4_FILE_SHA256 = "937c9bba4af283d3fb70283b62e6b18e94848d77792f7c5e19b12079acfe1d6a"
ATTEMPT_R4_MANIFEST_SHA256 = "d61708fede06d8fdfd1e0ae5f85a49399a1e34e5f5a0704aa0781e91a5bc894e"
ATTEMPT_R4_COMMIT = "00b0d28697b52bc8dc95c2e0dadd525a8db9dc38"
ATTEMPT_R4_INVENTORY_PATH = Path(
    "runs/phase03/object-aware-v1/inventory-horizons-corrected-r4-v9.json"
)
ATTEMPT_R4_INVENTORY_SHA256 = "2a51a192e32bfac920ef02716ae66eb4cbb13bf9b6c9799d537aa41f29a15049"
ATTEMPT_R4_BUDGET_SHA256 = "fe7f28a58a6e8e9712ed8d27014eb2d9a2ceb82051d2da183c99fad3c63cd4d5"
PREDECESSOR_BINDING_V9_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v9.json"
)
PREDECESSOR_ATTESTATION_V9_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v9.json"
)
PREDECESSOR_BINDING_V9_SHA256 = "da7370dc06cac090fbd0f2295bac4b1deee6e85fa903a9ebadf01e9f86c14983"
PREDECESSOR_BINDING_V9_COMMIT = "66fc76e183457fb00022ace5b5abd153f905d84a"
PREDECESSOR_ATTESTATION_V9_SHA256 = (
    "41ea39f8318bd00a1a7697dca4b2512e16ce928314d806f6d136b5ecb0af323d"
)
PREDECESSOR_ATTESTATION_V9_COMMIT = "66fc76e183457fb00022ace5b5abd153f905d84a"
BINDING_V10_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v10.json"
)
ATTESTATION_V10_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v10.json"
)
PLANNING_BINDING_V10_PATH = "reports/evidence/phase03/discovery-execution-binding-v10.json"
PLANNING_ATTEMPT_R4_PATH = ATTEMPT_R4_PLANNING_PATH


def _contained(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise DiscoveryContractError("curation_binding_artifact_path_unsafe")
    resolved = (root / path).resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _artifact(root: Path, path: Path, kind: str) -> dict:
    resolved = (root / path).resolve(strict=True)
    resolved.relative_to(root)
    digest, size = sha256_file(resolved)
    return {
        "path": path.as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": kind,
        "media_type": "application/json",
    }


def _ledger(budget: dict) -> dict:
    logical = budget.get("logical_requests")
    if not isinstance(logical, dict):
        raise DiscoveryContractError("curation_r4_budget_logical_requests_invalid")
    return {
        "sbdb_requests": logical.get("sbdb"),
        "most_requests": logical.get("most"),
        "most_table_requests": logical.get("most_table"),
        "ibe_requests": logical.get("ibe"),
        "horizons_requests": logical.get("horizons"),
        "total_logical_requests": sum(logical.values()),
        "attempts": budget.get("attempts_charged"),
        "response_bytes": budget.get("response_bytes_charged"),
        "active_seconds": budget.get("active_seconds_charged"),
        "archive_products": len(budget.get("archive_product_pairs", [])),
        "archive_product_bytes": budget.get("archive_product_bytes_charged"),
    }


def _validate_r4_corpus(root: Path, corpus_path: Path, budget: dict) -> tuple[dict, dict]:
    path = corpus_path.resolve(strict=True)
    path.relative_to(root)
    envelope = json.loads(path.read_text("utf-8"))
    manifest = envelope.get("manifest")
    if (
        not isinstance(manifest, dict)
        or sha256_file(path)[0] != ATTEMPT_R4_FILE_SHA256
        or envelope.get("canonical_manifest_sha256") != ATTEMPT_R4_MANIFEST_SHA256
        or canonical_sha256(manifest) != ATTEMPT_R4_MANIFEST_SHA256
        or manifest.get("schema_name") != "phase03_pre_freeze_curation_attempt_source_corpus"
        or manifest.get("schema_version") != 3
        or manifest.get("status")
        != "sealed_before_class_a_phase02_artifact_evidence_projection_correction"
        or manifest.get("campaign_id") != "phase03-object-aware-v1"
        or manifest.get("plan_id") != "phase-03"
        or manifest.get("plan_sha256") != AMENDED_PLAN_SHA256
        or manifest.get("plan_commit") != AMENDED_PLAN_COMMIT
        or manifest.get("code_head") != "002f287f65a2e60cc54dae27e59b19f013b0d82e"
        or manifest.get("config_sha256") != ORIGINAL_CONFIG_SHA256
        or manifest.get("pool_scientific_sha256") != POOL_SCIENTIFIC_SHA256
        or manifest.get("no_new_sbdb_most_most_table_ibe_horizons_skybot_requests") is not True
        or manifest.get("no_source_query_identity_or_parameter_change") is not True
        or manifest.get(
            "no_detector_stationary_suppression_linker_candidate_ranking_or_recovery_executed"
        )
        is not True
        or manifest.get(
            "no_freeze_b_blind_execution_candidate_output_freeze_truth_reveal_or_scoring"
        )
        is not True
        or manifest.get("no_raw_fits_committed") is not True
    ):
        raise DiscoveryContractError("curation_attempt_r4_v9_corpus_identity_invalid")

    inventory_artifact = manifest.get("curation_output", {})
    inventory_path = _contained(root, inventory_artifact.get("path", ""))
    inventory = validate_record(
        json.loads(inventory_path.read_text("utf-8")), "benchmark_inventory"
    )
    if (
        inventory_artifact.get("path") != ATTEMPT_R4_INVENTORY_PATH.as_posix()
        or sha256_file(inventory_path)
        != (ATTEMPT_R4_INVENTORY_SHA256, inventory_artifact.get("size_bytes"))
        or inventory_artifact.get("sha256") != ATTEMPT_R4_INVENTORY_SHA256
        or inventory.get("status") != "incomplete"
        or inventory.get("truth_records") != []
        or inventory.get("selection_policy", {}).get("selection", {}).get("minimums_met")
        is not False
        or inventory.get("resource_counters", {}).get("blind_wall_seconds") != 0.0
    ):
        raise DiscoveryContractError("curation_attempt_r4_v9_inventory_mismatch")

    budget_artifact = manifest.get("campaign_budget_artifact", {})
    budget_path = _contained(root, budget_artifact.get("path", ""))
    if (
        budget_artifact.get("path") != BUDGET_PATH.as_posix()
        or sha256_file(budget_path) != (ATTEMPT_R4_BUDGET_SHA256, budget_artifact.get("size_bytes"))
        or budget_artifact.get("sha256") != ATTEMPT_R4_BUDGET_SHA256
        or json.loads(budget_path.read_text("utf-8")) != budget
    ):
        raise DiscoveryContractError("curation_attempt_r4_v9_budget_mismatch")

    ledger = _ledger(budget)
    if manifest.get("cumulative_source_ledger") != {
        "logical_requests": budget["logical_requests"],
        "total_logical_requests": ledger["total_logical_requests"],
        "attempts": ledger["attempts"],
        "response_bytes": ledger["response_bytes"],
        "active_seconds": ledger["active_seconds"],
    } or ledger != {
        "sbdb_requests": 2,
        "most_requests": 128,
        "most_table_requests": 0,
        "ibe_requests": 128,
        "horizons_requests": 10,
        "total_logical_requests": 268,
        "attempts": 268,
        "response_bytes": 12367449,
        "active_seconds": 3621.7517130940687,
        "archive_products": 11,
        "archive_product_bytes": 568129120,
    }:
        raise DiscoveryContractError("curation_attempt_r4_v9_cumulative_ledger_mismatch")

    archive = manifest.get("archive_ledger")
    if archive != {
        "product_attempts_before": 26,
        "product_attempts": 35,
        "product_attempts_delta": 9,
        "product_bytes_before": 378745700,
        "product_bytes": 568129120,
        "product_bytes_delta": 189383420,
        "unique_pairs_before": 8,
        "unique_pairs": 11,
        "unique_product_identities_before": 13,
        "unique_product_identities": 19,
    }:
        raise DiscoveryContractError("curation_attempt_r4_v9_archive_ledger_mismatch")

    product_records = manifest.get("new_product_response_artifacts")
    if not isinstance(product_records, list) or not product_records:
        raise DiscoveryContractError("curation_attempt_r4_v9_product_records_missing")
    seen_keys: set[str] = set()
    observed_attempts = observed_bytes = 0
    current_identities = set(budget.get("archive_product_identities", []))
    for item in product_records:
        if not isinstance(item, dict):
            raise DiscoveryContractError("curation_attempt_r4_v9_product_record_invalid")
        cache_descriptor = item.get("cache_index", {})
        cache_path = _contained(root, cache_descriptor.get("path", ""))
        if (
            sha256_file(cache_path)
            != (cache_descriptor.get("sha256"), cache_descriptor.get("size_bytes"))
            or item.get("request_key") in seen_keys
            or item.get("status") != 200
            or item.get("media_type") != "application/fits"
        ):
            raise DiscoveryContractError("curation_attempt_r4_v9_cache_index_identity_invalid")
        seen_keys.add(item["request_key"])
        cache = json.loads(cache_path.read_text("utf-8"))
        identity = item.get("identity")
        expected_identity = json.dumps(identity, separators=(",", ":"), ensure_ascii=False)
        if (
            not isinstance(identity, list)
            or len(identity) != 6
            or identity[5] not in {"science", "mask"}
            or item["request_key"] != cache.get("request_key")
            or item["request_key"] != cache_descriptor["path"].split("/")[-1][:-5]
            or item["request_url"] != cache.get("request_url")
            or item["artifact_sha256"] != cache.get("sha256")
            or item["size_bytes"] != cache.get("size_bytes")
            or item["attempts"] != cache.get("attempts")
            or item["response_headers"] != cache.get("response_headers")
            or item["retrieved_at_utc"] != cache.get("retrieved_at_utc")
            or expected_identity not in current_identities
        ):
            raise DiscoveryContractError("curation_attempt_r4_v9_product_lineage_invalid")
        product_path = _contained(root, cache.get("path", ""))
        if sha256_file(product_path) != (item["artifact_sha256"], item["size_bytes"]):
            raise DiscoveryContractError("curation_attempt_r4_v9_product_content_mismatch")
        attempts = item.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise DiscoveryContractError("curation_attempt_r4_v9_attempts_missing")
        observed_attempts += len(attempts)
        observed_bytes += item["size_bytes"]
        observed_bytes += sum(
            attempt.get("bytes", 0)
            for attempt in attempts
            if isinstance(attempt, dict) and attempt.get("status") != 200
        )
    if observed_attempts != 9 or observed_bytes != 189383420:
        raise DiscoveryContractError("curation_attempt_r4_v9_transfer_accounting_mismatch")

    return manifest, ledger


def create_curation_execution_binding_v7(
    root: Path,
    *,
    curation_attempt_corpus_path: Path,
    output_path: Path | None = None,
) -> dict:
    """Create a clean-code successor binding after validating sealed r4 evidence."""
    root = root.resolve()
    output_path = (output_path or root / BINDING_V10_PATH).resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("curation_binding_v7_requires_clean_code_head")
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("curation_binding_v7_config_identity_mismatch")

    external_corpus = curation_attempt_corpus_path.resolve(strict=True)
    if sha256_file(external_corpus)[0] != ATTEMPT_R4_FILE_SHA256:
        raise DiscoveryContractError("curation_attempt_r4_v9_file_digest_mismatch")
    local_corpus = root / ATTEMPT_R4_LOCAL_PATH
    local_corpus.parent.mkdir(parents=True, exist_ok=True)
    if local_corpus.exists() and sha256_file(local_corpus)[0] != ATTEMPT_R4_FILE_SHA256:
        raise DiscoveryContractError("curation_attempt_r4_v9_local_corpus_conflict")
    if not local_corpus.exists():
        shutil.copyfile(external_corpus, local_corpus)

    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    corpus_manifest, ledger = _validate_r4_corpus(root, local_corpus, budget)
    predecessor_path = root / PREDECESSOR_BINDING_V9_PATH
    predecessor_attestation_path = root / PREDECESSOR_ATTESTATION_V9_PATH
    predecessor = validate_record(
        json.loads(predecessor_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(predecessor_path)[0] != PREDECESSOR_BINDING_V9_SHA256
        or sha256_file(predecessor_attestation_path)[0] != PREDECESSOR_ATTESTATION_V9_SHA256
        or predecessor["schema_version"] != 6
        or predecessor["authorized_code_head"] != "002f287f65a2e60cc54dae27e59b19f013b0d82e"
        or predecessor_attestation["binding_commit"] != PREDECESSOR_ATTESTATION_V9_COMMIT
        or predecessor_attestation["code_head"] != predecessor["authorized_code_head"]
        or predecessor_attestation["remote_head"] != PREDECESSOR_ATTESTATION_V9_COMMIT
        or corpus_manifest.get("execution_binding_v9", {}).get("sha256")
        != PREDECESSOR_BINDING_V9_SHA256
        or corpus_manifest.get("execution_binding_v9", {}).get("planning_commit")
        != PREDECESSOR_BINDING_V9_COMMIT
        or corpus_manifest.get("execution_attestation_v9", {}).get("sha256")
        != PREDECESSOR_ATTESTATION_V9_SHA256
        or corpus_manifest.get("execution_attestation_v9", {}).get("planning_commit")
        != PREDECESSOR_ATTESTATION_V9_COMMIT
    ):
        raise DiscoveryContractError("curation_binding_v9_predecessor_mismatch")
    if (
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                predecessor["authorized_code_head"],
                source["git_head"],
            ],
            cwd=root,
            check=False,
            capture_output=True,
        ).returncode
        != 0
    ):
        raise DiscoveryContractError("curation_binding_v9_code_not_ancestor")

    discovery_path = root / CORRECTED_DISCOVERY_PATH
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    if (
        discovery.get("schema_version") != 3
        or discovery.get("status") != "success"
        or discovery.get("inventory_complete") is not True
        or discovery.get("config_sha256") != config.sha256
        or discovery.get("code_head") != predecessor["discovery_code_head"]
        or predecessor["corrected_discovery_artifact"]["sha256"] != sha256_file(discovery_path)[0]
        or len(discovery.get("requests", [])) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
        or predecessor["cumulative_source_ledger"]
        != {
            "sbdb_requests": 2,
            "most_requests": 128,
            "most_table_requests": 0,
            "ibe_requests": 128,
            "horizons_requests": 10,
            "total_logical_requests": 268,
            "attempts": 268,
            "response_bytes": 12367449,
            "active_seconds": 3537.9441704900237,
            "archive_products": 8,
            "archive_product_bytes": 378745700,
        }
    ):
        raise DiscoveryContractError("curation_binding_v9_discovery_or_ledger_mismatch")

    pool_freeze = validate_record(
        json.loads((root / POOL_FREEZE_PATH).read_text("utf-8")), "object_pool_freeze"
    )
    pool = validate_record(
        json.loads((root / POOL_RECORD_PATH).read_text("utf-8")), "benchmark_object_pool"
    )
    pool_science = {"objects": pool["objects"], "population": pool["sampling"]["population"]}
    if (
        len(pool["objects"]) != 64
        or pool_freeze["selected_object_count"] != 64
        or pool_freeze["selected_neo_count"] != 28
        or canonical_sha256(pool_science) != POOL_SCIENTIFIC_SHA256
        or sha256_file(root / POOL_FREEZE_PATH)[0] != predecessor["predecessor_freeze_sha256"]
    ):
        raise DiscoveryContractError("curation_binding_v7_pool_identity_mismatch")

    verify_most_corpus_binding(
        root,
        root / MOST_BINDING_PATH,
        root / MOST_ATTESTATION_PATH,
        config_sha256=config.sha256,
        code_head=source["git_head"],
        allow_descendant_code=True,
    )
    verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=ledger,
    )

    inventory_artifact = _artifact(root, ATTEMPT_R4_INVENTORY_PATH, "benchmark_inventory")
    budget_artifact = _artifact(root, BUDGET_PATH, "phase03_campaign_budget")
    if (
        inventory_artifact["sha256"] != ATTEMPT_R4_INVENTORY_SHA256
        or budget_artifact["sha256"] != ATTEMPT_R4_BUDGET_SHA256
        or corpus_manifest.get("curation_output", {}).get("sha256") != inventory_artifact["sha256"]
    ):
        raise DiscoveryContractError("curation_binding_v7_attempt_artifact_mismatch")

    record = dict(predecessor)
    record.pop("record_id", None)
    record.update(
        {
            "schema_version": 7,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "authorized_code_head": source["git_head"],
            "failed_curation_artifact": inventory_artifact,
            "cumulative_source_ledger": ledger,
            "reason": "phase02_artifact_evidence_projection_fixed_after_sealed_curation_failure",
            "curation_attempt_r4_v9_corpus_path": PLANNING_ATTEMPT_R4_PATH,
            "curation_attempt_r4_v9_corpus_file_sha256": ATTEMPT_R4_FILE_SHA256,
            "curation_attempt_r4_v9_corpus_manifest_sha256": ATTEMPT_R4_MANIFEST_SHA256,
            "curation_attempt_r4_v9_corpus_commit": ATTEMPT_R4_COMMIT,
            "predecessor_execution_binding_v9_sha256": PREDECESSOR_BINDING_V9_SHA256,
            "predecessor_execution_binding_v9_commit": PREDECESSOR_BINDING_V9_COMMIT,
            "predecessor_execution_attestation_v9_sha256": PREDECESSOR_ATTESTATION_V9_SHA256,
            "predecessor_execution_attestation_v9_commit": PREDECESSOR_ATTESTATION_V9_COMMIT,
            "curation_attempt_r4_inventory_artifact": inventory_artifact,
            "curation_attempt_r4_budget_artifact": budget_artifact,
        }
    )
    binding = seal_record(record)
    encoded = (
        json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.read_bytes() != encoded:
        raise DiscoveryContractError("curation_binding_v7_immutable_conflict")
    if not output_path.exists():
        atomic_json(output_path, binding)
    return binding


def verify_discovery_execution_binding_v7(
    root: Path,
    discovery_path: Path,
    binding_path: Path,
    attestation_path: Path,
    *,
    config_sha256: str,
    code_head: str,
) -> tuple[dict, dict]:
    """Verify the pushed v10 binding and exact sealed r4 campaign state."""
    root = root.resolve()
    for path in (discovery_path, binding_path, attestation_path):
        path = path.resolve(strict=True)
        path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] != code_head:
        raise DiscoveryContractError("curation_binding_v7_requires_clean_code_head")
    binding = validate_record(
        json.loads(binding_path.read_text("utf-8")), "discovery_execution_binding"
    )
    attestation = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "discovery_execution_attestation"
    )
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    _manifest, ledger = _validate_r4_corpus(root, root / ATTEMPT_R4_LOCAL_PATH, budget)
    predecessor_path = root / PREDECESSOR_BINDING_V9_PATH
    predecessor_attestation_path = root / PREDECESSOR_ATTESTATION_V9_PATH
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    if (
        binding["schema_version"] != 7
        or binding["authorized_code_head"] != code_head
        or binding["config_sha256"] != config_sha256
        or config.sha256 != ORIGINAL_CONFIG_SHA256
        or binding["plan_sha256"] != AMENDED_PLAN_SHA256
        or binding["plan_commit"] != AMENDED_PLAN_COMMIT
        or binding["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or binding["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or binding["curation_attempt_r4_v9_corpus_path"] != PLANNING_ATTEMPT_R4_PATH
        or binding["curation_attempt_r4_v9_corpus_file_sha256"] != ATTEMPT_R4_FILE_SHA256
        or binding["curation_attempt_r4_v9_corpus_manifest_sha256"] != ATTEMPT_R4_MANIFEST_SHA256
        or binding["curation_attempt_r4_v9_corpus_commit"] != ATTEMPT_R4_COMMIT
        or binding["predecessor_execution_binding_v9_sha256"] != PREDECESSOR_BINDING_V9_SHA256
        or binding["predecessor_execution_binding_v9_commit"] != PREDECESSOR_BINDING_V9_COMMIT
        or binding["predecessor_execution_attestation_v9_sha256"]
        != PREDECESSOR_ATTESTATION_V9_SHA256
        or binding["predecessor_execution_attestation_v9_commit"]
        != PREDECESSOR_ATTESTATION_V9_COMMIT
        or binding["cumulative_source_ledger"] != ledger
        or binding["failed_curation_artifact"]["sha256"] != ATTEMPT_R4_INVENTORY_SHA256
        or binding["curation_attempt_r4_inventory_artifact"]["sha256"]
        != ATTEMPT_R4_INVENTORY_SHA256
        or binding["curation_attempt_r4_budget_artifact"]["sha256"] != ATTEMPT_R4_BUDGET_SHA256
        or attestation["binding_sha256"] != sha256_file(binding_path)[0]
        or attestation["code_head"] != code_head
        or attestation["plan_sha256"] != AMENDED_PLAN_SHA256
        or attestation["binding_path"] != PLANNING_BINDING_V10_PATH
        or attestation["remote_ref"] != "refs/heads/main"
        or attestation["repository_private"] is not True
        or sha256_file(predecessor_path)[0] != PREDECESSOR_BINDING_V9_SHA256
        or sha256_file(predecessor_attestation_path)[0] != PREDECESSOR_ATTESTATION_V9_SHA256
        or discovery["schema_version"] != 3
        or discovery["status"] != "success"
        or discovery["inventory_complete"] is not True
        or discovery["plan_sha256"] != ORIGINAL_PLAN_SHA256
        or discovery["config_sha256"] != config_sha256
        or binding["discovery_code_head"] != discovery["code_head"]
        or binding["corrected_discovery_artifact"]["path"]
        != discovery_path.relative_to(root).as_posix()
        or binding["corrected_discovery_artifact"]["sha256"] != sha256_file(discovery_path)[0]
        or len(discovery["requests"]) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
    ):
        raise DiscoveryContractError("curation_binding_v7_identity_invalid")
    verify_most_corpus_binding(
        root,
        root / MOST_BINDING_PATH,
        root / MOST_ATTESTATION_PATH,
        config_sha256=config_sha256,
        code_head=code_head,
        allow_descendant_code=True,
    )
    verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=ledger,
    )
    return binding, attestation
