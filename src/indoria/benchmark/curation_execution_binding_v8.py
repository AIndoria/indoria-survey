"""Successor execution binding for the sealed r5 curation attempt."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.config import load_config
from indoria.benchmark.corpus_binding import (
    ORIGINAL_CONFIG_SHA256,
    ORIGINAL_PLAN_COMMIT,
    ORIGINAL_PLAN_SHA256,
    POOL_FREEZE_PATH,
    POOL_RECORD_PATH,
    POOL_SCIENTIFIC_SHA256,
    verify_most_corpus_binding,
)
from indoria.benchmark.curation_execution_binding_v7 import (
    ATTESTATION_V10_PATH,
    BINDING_V10_PATH,
    CORRECTED_DISCOVERY_PATH,
    IBE_ATTESTATION_PATH,
    IBE_COMMITMENT_PATH,
    MOST_ATTESTATION_PATH,
    MOST_BINDING_PATH,
    _artifact,
    _ledger,
)
from indoria.benchmark.discovery import DiscoveryContractError
from indoria.benchmark.ibe_corpus import verify_ibe_response_corpus
from indoria.benchmark.schemas import canonical_sha256, seal_record, validate_record
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PLAN_SHA256 = "0b3dca123a21634e75553e3fe9463451a7e00bd8e5125bcb2d182c4c83a5f8a2"
PLAN_COMMIT = "fae11ff91bf3622e02ab004cb7975fc512ba7bc9"
R4_CORPUS_SHA256 = "937c9bba4af283d3fb70283b62e6b18e94848d77792f7c5e19b12079acfe1d6a"
R5_CORPUS_PATH = "reports/evidence/phase03/curation-attempt-r5-v10-corpus-commitment.json"
R5_CORPUS_SHA256 = "6fde7a2a823d09e45ebee4c091406f53f4d3f4bbcbf9d54e46352ea7bafa90f2"
R5_MANIFEST_SHA256 = "545b430d3a52ea2ed8376b7bf23f09b049fef2b9aec27bbd09b86665e405542b"
R5_CORPUS_COMMIT = "f952f5414f00efe4aae95c6b73c49f40475d2af5"
R5_INVENTORY_PATH = Path("runs/phase03/object-aware-v1/inventory-horizons-corrected-r5-v10.json")
R5_INVENTORY_SHA256 = "83eade6517fba0139d702cab53878d643fc65f30603889064cafc084d68f164a"
R5_BUDGET_SHA256 = "6194584458afd510f0ad1036604edae8a7b1bbf6934c2912aa3c7139ed6805a7"
R5_BUDGET_SIZE = 711306
R5_BUDGET_SNAPSHOT_PATH = Path("data/derived/phase03-object-aware-v1/campaign-budget-r5-v10.json")
V10_BINDING_SHA256 = "408850c097bf5b008e35018d36c23b49b1342be89b93f8f4d9901d4275ddbd96"
V10_BINDING_COMMIT = "ad7a8a345427a17f62602e562a741a2f031ca4b2"
V10_ATTESTATION_SHA256 = "46a8c633be8c43e39eaa3b6fd9dea27492a0c2204261abffcad2fc05752b6240"
V10_ATTESTATION_COMMIT = "a50d1db7fc4e9f3df9cc75a5f0eaa971480f20fb"
BINDING_V11_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v11.json"
)
ATTESTATION_V11_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v11.json"
)
PLANNING_BINDING_V11_PATH = "reports/evidence/phase03/discovery-execution-binding-v11.json"
LOCAL_R5_CORPUS_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/curation-attempt-r5-v10-corpus-commitment.json"
)


def _safe(root: Path, path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts or "\\" in path:
        raise DiscoveryContractError("curation_r5_path_invalid")
    resolved = (root / candidate).resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _ledger_at_least(current: dict, baseline: dict) -> bool:
    now = _ledger(current)
    return all(
        now[key] >= baseline[key]
        for key in (
            "total_logical_requests",
            "attempts",
            "response_bytes",
            "active_seconds",
            "archive_products",
            "archive_product_bytes",
        )
    ) and all(
        now[key] == baseline[key]
        for key in (
            "sbdb_requests",
            "most_requests",
            "most_table_requests",
            "ibe_requests",
        )
    )


def _validate_r5_corpus(
    root: Path,
    corpus_path: Path,
    *,
    budget_snapshot_path: Path,
    current_budget: dict,
    require_current_equals_snapshot: bool,
) -> tuple[dict, dict, dict]:
    corpus_path = corpus_path.resolve(strict=True)
    corpus_path.relative_to(root)
    envelope = json.loads(corpus_path.read_text("utf-8"))
    manifest = envelope.get("manifest")
    if (
        not isinstance(manifest, dict)
        or sha256_file(corpus_path)[0] != R5_CORPUS_SHA256
        or envelope.get("canonical_manifest_sha256") != R5_MANIFEST_SHA256
        or canonical_sha256(manifest) != R5_MANIFEST_SHA256
        or manifest.get("schema_name") != "phase03_pre_freeze_curation_attempt_source_corpus"
        or manifest.get("schema_version") != 4
        or manifest.get("campaign_id") != "phase03-object-aware-v1"
        or manifest.get("plan_id") != "phase-03"
        or manifest.get("plan_sha256") != PLAN_SHA256
        or manifest.get("plan_commit") != PLAN_COMMIT
        or manifest.get("code_head") != "8c5158bc6c06117dda48ee0b284c2c506ae6968e"
        or manifest.get("config_sha256") != ORIGINAL_CONFIG_SHA256
        or manifest.get("pool_scientific_sha256") != POOL_SCIENTIFIC_SHA256
        or manifest.get("predecessor_attempt_r4_v9", {}).get("file_sha256") != R4_CORPUS_SHA256
        or manifest.get("predecessor_attempt_r4_v9", {}).get("planning_commit")
        != "00b0d28697b52bc8dc95c2e0dadd525a8db9dc38"
        or manifest.get("execution_binding_v10", {}).get("sha256") != V10_BINDING_SHA256
        or manifest.get("execution_binding_v10", {}).get("planning_commit") != V10_BINDING_COMMIT
        or manifest.get("no_new_external_requests") is not True
        or manifest.get("no_new_response_bytes") is not True
        or manifest.get("no_source_parameters_or_membership_changed") is not True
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
        raise DiscoveryContractError("curation_attempt_r5_v10_corpus_identity_invalid")

    inventory_descriptor = manifest.get("curation_output", {})
    inventory_path = _safe(root, inventory_descriptor.get("path", ""))
    inventory = validate_record(
        json.loads(inventory_path.read_text("utf-8")), "benchmark_inventory"
    )
    if (
        inventory_descriptor.get("path") != R5_INVENTORY_PATH.as_posix()
        or inventory_descriptor.get("sha256") != R5_INVENTORY_SHA256
        or sha256_file(inventory_path)
        != (R5_INVENTORY_SHA256, inventory_descriptor.get("size_bytes"))
        or inventory.get("status") != "incomplete"
        or inventory.get("truth_records") != []
        or inventory.get("selection_policy", {}).get("candidate_inventory_stop_reason") != "'url'"
        or inventory.get("selection_policy", {}).get("detection_results_consulted") is not False
        or inventory.get("resource_counters", {}).get("source_attempts") != 268
        or inventory.get("resource_counters", {}).get("archive_product_attempts") != 35
    ):
        raise DiscoveryContractError("curation_attempt_r5_v10_inventory_mismatch")

    snapshot = budget_snapshot_path.resolve(strict=True)
    snapshot.relative_to(root)
    snapshot_hash, snapshot_size = sha256_file(snapshot)
    source_budget = manifest.get("campaign_budget_artifact", {})
    if (
        snapshot_hash != R5_BUDGET_SHA256
        or snapshot_size != R5_BUDGET_SIZE
        or source_budget.get("sha256") != R5_BUDGET_SHA256
        or source_budget.get("size_bytes") != R5_BUDGET_SIZE
        or source_budget.get("path") != "data/derived/phase03-object-aware-v1/campaign-budget.json"
    ):
        raise DiscoveryContractError("curation_attempt_r5_v10_budget_snapshot_mismatch")
    baseline_budget = json.loads(snapshot.read_text("utf-8"))
    if baseline_budget != current_budget and require_current_equals_snapshot:
        raise DiscoveryContractError(
            "curation_attempt_r5_v10_current_budget_changed_before_binding"
        )
    if (
        baseline_budget.get("archive_product_attempts_charged") != 35
        or len(baseline_budget.get("archive_product_identities", [])) != 19
    ):
        raise DiscoveryContractError("curation_attempt_r5_v10_archive_ledger_mismatch")

    expected_ledger = {
        "logical_requests": {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128, "horizons": 10},
        "total_logical_requests": 268,
        "attempts": 268,
        "response_bytes": 12367449,
        "active_seconds": 3621.9361742560286,
        "archive_product_attempts": 35,
        "archive_product_bytes": 568129120,
        "unique_product_pairs": 11,
        "unique_product_identities": 19,
    }
    if manifest.get("cumulative_source_ledger") != expected_ledger:
        raise DiscoveryContractError("curation_attempt_r5_v10_source_ledger_mismatch")
    observed = _ledger(baseline_budget)
    baseline_view = {
        "sbdb_requests": 2,
        "most_requests": 128,
        "most_table_requests": 0,
        "ibe_requests": 128,
        "horizons_requests": 10,
        "total_logical_requests": 268,
        "attempts": 268,
        "response_bytes": 12367449,
        "active_seconds": 3621.9361742560286,
        "archive_products": 11,
        "archive_product_bytes": 568129120,
    }
    if (
        observed != baseline_view
        or not _ledger_at_least(current_budget, observed)
        or current_budget.get("archive_product_attempts_charged") < 35
        or len(current_budget.get("archive_product_identities", [])) < 19
    ):
        raise DiscoveryContractError("curation_attempt_r5_v10_budget_ledger_mismatch")
    if not manifest.get("post_r4_resource_delta") == {
        "logical_requests": 0,
        "attempts": 0,
        "response_bytes": 0,
        "archive_product_attempts": 0,
        "archive_product_bytes": 0,
        "unique_product_pairs": 0,
        "unique_product_identities": 0,
        "active_seconds": 0.1844611619599,
    }:
        raise DiscoveryContractError("curation_attempt_r5_v10_delta_invalid")
    return manifest, baseline_budget, inventory


def create_curation_execution_binding_v8(
    root: Path,
    *,
    curation_attempt_corpus_path: Path,
    output_path: Path | None = None,
) -> dict:
    """Create the v11 execution binding after validating sealed r5 evidence."""
    root = root.resolve()
    output_path = (output_path or root / BINDING_V11_PATH).resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("curation_binding_v8_requires_clean_code_head")
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("curation_binding_v8_config_identity_mismatch")

    external_corpus = curation_attempt_corpus_path.resolve(strict=True)
    if sha256_file(external_corpus)[0] != R5_CORPUS_SHA256:
        raise DiscoveryContractError("curation_attempt_r5_v10_file_digest_mismatch")
    local_corpus = root / LOCAL_R5_CORPUS_PATH
    local_corpus.parent.mkdir(parents=True, exist_ok=True)
    if local_corpus.exists() and sha256_file(local_corpus)[0] != R5_CORPUS_SHA256:
        raise DiscoveryContractError("curation_attempt_r5_v10_local_corpus_conflict")
    if not local_corpus.exists():
        shutil.copyfile(external_corpus, local_corpus)

    current_budget_path = root / "data/derived/phase03-object-aware-v1/campaign-budget.json"
    current_budget = json.loads(current_budget_path.read_text("utf-8"))
    budget_snapshot_path = root / R5_BUDGET_SNAPSHOT_PATH
    budget_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    if budget_snapshot_path.exists():
        if sha256_file(budget_snapshot_path)[0] != R5_BUDGET_SHA256:
            raise DiscoveryContractError("curation_attempt_r5_v10_budget_snapshot_conflict")
    else:
        if sha256_file(current_budget_path)[0] != R5_BUDGET_SHA256:
            raise DiscoveryContractError("curation_attempt_r5_v10_budget_not_current")
        shutil.copyfile(current_budget_path, budget_snapshot_path)
    corpus_manifest, baseline_budget, inventory = _validate_r5_corpus(
        root,
        local_corpus,
        budget_snapshot_path=budget_snapshot_path,
        current_budget=current_budget,
        require_current_equals_snapshot=True,
    )

    predecessor_path = root / BINDING_V10_PATH
    predecessor_attestation_path = root / ATTESTATION_V10_PATH
    predecessor = validate_record(
        json.loads(predecessor_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(predecessor_path)[0] != V10_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != V10_ATTESTATION_SHA256
        or predecessor["schema_version"] != 7
        or predecessor["authorized_code_head"] != "8c5158bc6c06117dda48ee0b284c2c506ae6968e"
        or predecessor_attestation["binding_sha256"] != V10_BINDING_SHA256
        or predecessor_attestation["binding_commit"] != V10_BINDING_COMMIT
        or predecessor_attestation["remote_head"] != V10_BINDING_COMMIT
        or predecessor_attestation["code_head"] != predecessor["authorized_code_head"]
        or predecessor_attestation["repository_private"] is not True
        or corpus_manifest.get("execution_binding_v10", {}).get("sha256") != V10_BINDING_SHA256
        or corpus_manifest.get("execution_binding_v10", {}).get("planning_commit")
        != V10_BINDING_COMMIT
        or predecessor["curation_attempt_r4_v9_corpus_file_sha256"] != R4_CORPUS_SHA256
        or predecessor["cumulative_source_ledger"]["total_logical_requests"] != 268
    ):
        raise DiscoveryContractError("curation_binding_v10_predecessor_mismatch")
    if inventory["discovery_execution_binding"]["sha256"] != V10_BINDING_SHA256:
        raise DiscoveryContractError("curation_attempt_r5_v10_binding_parent_mismatch")
    if not _is_ancestor(root, predecessor["authorized_code_head"], source["git_head"]):
        raise DiscoveryContractError("curation_binding_v10_code_not_ancestor")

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
    ):
        raise DiscoveryContractError("curation_binding_v10_discovery_mismatch")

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
        raise DiscoveryContractError("curation_binding_v8_pool_identity_mismatch")

    current_ledger = _ledger(current_budget)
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
        budget_state=current_budget,
        later_campaign_ledger=current_ledger,
    )

    inventory_artifact = _artifact(root, R5_INVENTORY_PATH, "benchmark_inventory")
    budget_artifact = _artifact(root, R5_BUDGET_SNAPSHOT_PATH, "phase03_campaign_budget")
    if (
        inventory_artifact["sha256"] != R5_INVENTORY_SHA256
        or budget_artifact["sha256"] != R5_BUDGET_SHA256
        or corpus_manifest.get("curation_output", {}).get("sha256") != R5_INVENTORY_SHA256
    ):
        raise DiscoveryContractError("curation_binding_v8_attempt_artifact_mismatch")

    ledger = _ledger(baseline_budget)
    record = dict(predecessor)
    record.pop("record_id", None)
    record.update(
        {
            "schema_version": 8,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "authorized_code_head": source["git_head"],
            "failed_curation_artifact": inventory_artifact,
            "cumulative_source_ledger": ledger,
            "reason": "phase02_archive_request_evidence_projection_fixed_after_sealed_r5_curation_failure",
            "curation_attempt_r5_v10_corpus_path": R5_CORPUS_PATH,
            "curation_attempt_r5_v10_corpus_file_sha256": R5_CORPUS_SHA256,
            "curation_attempt_r5_v10_corpus_manifest_sha256": R5_MANIFEST_SHA256,
            "curation_attempt_r5_v10_corpus_commit": R5_CORPUS_COMMIT,
            "predecessor_execution_binding_v10_sha256": V10_BINDING_SHA256,
            "predecessor_execution_binding_v10_commit": V10_BINDING_COMMIT,
            "predecessor_execution_attestation_v10_sha256": V10_ATTESTATION_SHA256,
            "predecessor_execution_attestation_v10_commit": V10_ATTESTATION_COMMIT,
            "curation_attempt_r5_inventory_artifact": inventory_artifact,
            "curation_attempt_r5_budget_artifact": budget_artifact,
        }
    )
    binding = seal_record(record)
    encoded = (
        json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.read_bytes() != encoded:
        raise DiscoveryContractError("curation_binding_v8_immutable_conflict")
    if not output_path.exists():
        atomic_json(output_path, binding)
    return binding


def _is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    import subprocess

    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=root,
            check=False,
            capture_output=True,
        ).returncode
        == 0
    )


def verify_discovery_execution_binding_v8(
    root: Path,
    discovery_path: Path,
    binding_path: Path,
    attestation_path: Path,
    *,
    config_sha256: str,
    code_head: str,
) -> tuple[dict, dict]:
    """Verify the pushed v11 binding and immutable r5 baseline."""
    root = root.resolve()
    for path in (discovery_path, binding_path, attestation_path):
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] != code_head:
        raise DiscoveryContractError("curation_binding_v8_requires_clean_code_head")
    binding = validate_record(
        json.loads(binding_path.read_text("utf-8")), "discovery_execution_binding"
    )
    attestation = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "discovery_execution_attestation"
    )
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    current_budget = json.loads(
        (root / "data/derived/phase03-object-aware-v1/campaign-budget.json").read_text("utf-8")
    )
    snapshot_path = root / R5_BUDGET_SNAPSHOT_PATH
    manifest, baseline_budget, _inventory = _validate_r5_corpus(
        root,
        root / LOCAL_R5_CORPUS_PATH,
        budget_snapshot_path=snapshot_path,
        current_budget=current_budget,
        require_current_equals_snapshot=False,
    )
    predecessor_path = root / BINDING_V10_PATH
    predecessor_attestation_path = root / ATTESTATION_V10_PATH
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    current_ledger = _ledger(current_budget)
    if (
        binding["schema_version"] != 8
        or binding["authorized_code_head"] != code_head
        or binding["config_sha256"] != config_sha256
        or config.sha256 != ORIGINAL_CONFIG_SHA256
        or binding["plan_sha256"] != PLAN_SHA256
        or binding["plan_commit"] != PLAN_COMMIT
        or binding["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or binding["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or binding["curation_attempt_r5_v10_corpus_path"] != R5_CORPUS_PATH
        or binding["curation_attempt_r5_v10_corpus_file_sha256"] != R5_CORPUS_SHA256
        or binding["curation_attempt_r5_v10_corpus_manifest_sha256"] != R5_MANIFEST_SHA256
        or binding["curation_attempt_r5_v10_corpus_commit"] != R5_CORPUS_COMMIT
        or binding["predecessor_execution_binding_v10_sha256"] != V10_BINDING_SHA256
        or binding["predecessor_execution_binding_v10_commit"] != V10_BINDING_COMMIT
        or binding["predecessor_execution_attestation_v10_sha256"] != V10_ATTESTATION_SHA256
        or binding["predecessor_execution_attestation_v10_commit"] != V10_ATTESTATION_COMMIT
        or binding["cumulative_source_ledger"] != _ledger(baseline_budget)
        or binding["curation_attempt_r5_inventory_artifact"]["sha256"] != R5_INVENTORY_SHA256
        or binding["failed_curation_artifact"] != binding["curation_attempt_r5_inventory_artifact"]
        or binding["curation_attempt_r5_budget_artifact"]["sha256"] != R5_BUDGET_SHA256
        or not _ledger_at_least(current_budget, binding["cumulative_source_ledger"])
        or sha256_file(predecessor_path)[0] != V10_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != V10_ATTESTATION_SHA256
        or attestation["binding_sha256"] != sha256_file(binding_path)[0]
        or attestation["code_head"] != code_head
        or attestation["plan_sha256"] != PLAN_SHA256
        or attestation["binding_path"] != PLANNING_BINDING_V11_PATH
        or attestation["remote_ref"] != "refs/heads/main"
        or attestation["repository_private"] is not True
        or discovery["schema_version"] != 3
        or discovery["status"] != "success"
        or discovery["inventory_complete"] is not True
        or discovery["plan_sha256"] != ORIGINAL_PLAN_SHA256
        or discovery["config_sha256"] != config_sha256
        or binding["discovery_code_head"] != discovery["code_head"]
        or binding["corrected_discovery_artifact"]["path"]
        != discovery_path.resolve().relative_to(root).as_posix()
        or binding["corrected_discovery_artifact"]["sha256"] != sha256_file(discovery_path)[0]
        or len(discovery["requests"]) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
        or manifest.get("execution_binding_v10", {}).get("sha256") != V10_BINDING_SHA256
        or current_ledger["sbdb_requests"] != 2
        or current_ledger["most_requests"] != 128
        or current_ledger["most_table_requests"] != 0
        or current_ledger["ibe_requests"] != 128
    ):
        raise DiscoveryContractError("curation_binding_v8_identity_invalid")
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
        budget_state=current_budget,
        later_campaign_ledger=current_ledger,
    )
    return binding, attestation
