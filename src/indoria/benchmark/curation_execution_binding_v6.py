"""Successor binding for the sealed metadata-parent curation correction."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.config import load_config
from indoria.benchmark.corpus_binding import verify_most_corpus_binding
from indoria.benchmark.curation_execution_binding import (
    ATTEMPT_CORPUS_FILE_SHA256,
    ATTEMPT_CORPUS_LOCAL_PATH,
    ATTEMPT_CORPUS_MANIFEST_SHA256,
    ATTESTATION_V8_PATH,
    BINDING_V8_PATH,
    _contained,
    _ledger_v5,
)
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

ATTEMPT2_LOCAL_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/curation-attempt-r3-v8-corpus-commitment.json"
)
ATTEMPT2_PLANNING_PATH = "reports/evidence/phase03/curation-attempt-r3-v8-corpus-commitment.json"
ATTEMPT2_FILE_SHA256 = "f49d105eba17fbdb5f0d0fdb9f7790d3911858b89bcee6d1bb45efc75dbb525d"
ATTEMPT2_MANIFEST_SHA256 = "5cf1d876b2916aeaaa57e5f7a9cf9557645df8212b94714a43704bfc67b8be66"
ATTEMPT2_COMMIT = "f086cb05f9d9fc3c2b60c8272b27da36172962fb"
ATTEMPT2_INVENTORY_PATH = Path(
    "runs/phase03/object-aware-v1/inventory-horizons-corrected-r3-v8.json"
)
ATTEMPT2_INVENTORY_SHA256 = "e5538cc0eb9b3087b8431927dbdf07d5a129a99ec02ddb4f12a0fd6d953bc23c"
ATTEMPT2_BUDGET_SHA256 = "a6e54d7e3cba8fedfc8ab5597e9204f182ca14f1fb8cbc21a684f771b8138c48"
ATTEMPT2_BINDING_SHA256 = "adc8fddb441028ea6e5c228f944e7a755a84e6a6bead3768c815fe787bfc6d67"
ATTEMPT2_BINDING_COMMIT = "ed5544a4eb87990f9d4b205cc0f2378df4a57830"
ATTEMPT2_ATTESTATION_SHA256 = "967bb67109f45dbe70a6b07c4f3c1854305f5627bbeca2d3de766c04791a8890"
ATTEMPT2_ATTESTATION_COMMIT = "58dcb50af8ba0904a4b6896ac2fbe1957e2bbcd9"
BINDING_V9_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v9.json"
)
ATTESTATION_V9_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v9.json"
)
PLANNING_BINDING_V9_PATH = "reports/evidence/phase03/discovery-execution-binding-v9.json"


def _current_ledger(budget: dict) -> dict:
    ledger = _ledger_v5(budget)
    expected = {
        "logical_requests": {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128, "horizons": 10},
        "attempts": 268,
        "response_bytes": 12367449,
        "active_seconds": 3537.9441704900237,
        "archive_product_attempts": 26,
        "archive_product_bytes": 378745700,
        "archive_products": 8,
    }
    if (
        budget.get("logical_requests") != expected["logical_requests"]
        or ledger["total_logical_requests"] != 268
        or ledger["attempts"] != expected["attempts"]
        or ledger["response_bytes"] != expected["response_bytes"]
        or ledger["active_seconds"] != expected["active_seconds"]
        or budget.get("archive_product_attempts_charged") != expected["archive_product_attempts"]
        or ledger["archive_product_bytes"] != expected["archive_product_bytes"]
        or ledger["archive_products"] != expected["archive_products"]
        or len(budget.get("archive_product_identities", [])) != 13
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_ledger_mismatch")
    return ledger


def _validate_attempt_corpus_v6(root: Path, corpus_path: Path, budget: dict) -> tuple[dict, dict]:
    path = corpus_path.resolve(strict=True)
    path.relative_to(root)
    envelope = json.loads(path.read_text("utf-8"))
    manifest = envelope.get("manifest")
    if (
        not isinstance(manifest, dict)
        or sha256_file(path)[0] != ATTEMPT2_FILE_SHA256
        or envelope.get("canonical_manifest_sha256") != ATTEMPT2_MANIFEST_SHA256
        or canonical_sha256(manifest) != ATTEMPT2_MANIFEST_SHA256
        or manifest.get("schema_name") != "phase03_pre_freeze_curation_attempt_source_corpus"
        or manifest.get("schema_version") != 2
        or manifest.get("status")
        != "sealed_before_class_a_metadata_record_normalization_correction"
        or manifest.get("campaign_id") != "phase03-object-aware-v1"
        or manifest.get("plan_sha256") != AMENDED_PLAN_SHA256
        or manifest.get("plan_commit") != AMENDED_PLAN_COMMIT
        or manifest.get("code_head") != "7617652ff85ce27d99dee693ef6554609eef4156"
        or manifest.get("config_sha256") != ORIGINAL_CONFIG_SHA256
        or manifest.get("pool_scientific_sha256") != POOL_SCIENTIFIC_SHA256
        or manifest.get("no_new_sbdb_most_ibe_horizons_skybot_requests") is not True
        or manifest.get("no_detector_linker_or_candidate_ranking_executed") is not True
        or manifest.get("no_freeze_b_or_blind_run_or_truth_reveal_or_scoring") is not True
        or manifest.get("no_product_or_query_identity_substitution") is not True
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_corpus_identity_invalid")

    budget_artifact = manifest.get("campaign_budget_artifact", {})
    budget_path = _contained(root, budget_artifact.get("path", ""))
    if (
        sha256_file(budget_path)[0] != ATTEMPT2_BUDGET_SHA256
        or sha256_file(budget_path)[0] != budget_artifact.get("sha256")
        or sha256_file(budget_path)[1] != budget_artifact.get("size_bytes")
        or json.loads(budget_path.read_text("utf-8")) != budget
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_budget_artifact_mismatch")

    ledger = _current_ledger(budget)
    if manifest.get("cumulative_ledger") != {
        "logical_requests": budget["logical_requests"],
        "total_logical_requests": ledger["total_logical_requests"],
        "attempts": ledger["attempts"],
        "source_response_bytes": ledger["response_bytes"],
        "active_seconds": ledger["active_seconds"],
        "archive_product_attempts": budget["archive_product_attempts_charged"],
        "archive_product_bytes": ledger["archive_product_bytes"],
        "archive_product_pairs": ledger["archive_products"],
        "archive_product_identities": len(budget["archive_product_identities"]),
    }:
        raise DiscoveryContractError("curation_attempt_r3_v8_manifest_ledger_mismatch")

    previous = json.loads((root / ATTEMPT_CORPUS_LOCAL_PATH).read_text("utf-8"))
    previous_manifest = previous.get("manifest")
    if (
        sha256_file(root / ATTEMPT_CORPUS_LOCAL_PATH)[0] != ATTEMPT_CORPUS_FILE_SHA256
        or previous.get("canonical_manifest_sha256") != ATTEMPT_CORPUS_MANIFEST_SHA256
        or canonical_sha256(previous_manifest) != ATTEMPT_CORPUS_MANIFEST_SHA256
        or manifest.get("predecessor_curation_attempt_corpus_file_sha256")
        != ATTEMPT_CORPUS_FILE_SHA256
        or manifest.get("predecessor_curation_attempt_corpus_manifest_sha256")
        != ATTEMPT_CORPUS_MANIFEST_SHA256
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_predecessor_corpus_mismatch")

    predecessor_binding_path = root / BINDING_V8_PATH
    predecessor_attestation_path = root / ATTESTATION_V8_PATH
    predecessor_binding = validate_record(
        json.loads(predecessor_binding_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(predecessor_binding_path)[0] != ATTEMPT2_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != ATTEMPT2_ATTESTATION_SHA256
        or predecessor_binding["schema_version"] != 5
        or predecessor_binding["authorized_code_head"] != "7617652ff85ce27d99dee693ef6554609eef4156"
        or predecessor_attestation["binding_commit"] != ATTEMPT2_BINDING_COMMIT
        or predecessor_attestation["code_head"] != predecessor_binding["authorized_code_head"]
        or manifest.get("predecessor_curation_execution_binding_sha256") != ATTEMPT2_BINDING_SHA256
        or manifest.get("predecessor_curation_execution_binding_planning_commit")
        != ATTEMPT2_BINDING_COMMIT
        or manifest.get("predecessor_curation_execution_attestation_sha256")
        != ATTEMPT2_ATTESTATION_SHA256
        or manifest.get("predecessor_curation_execution_attestation_planning_commit")
        != ATTEMPT2_ATTESTATION_COMMIT
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_predecessor_binding_mismatch")

    delta = manifest.get("new_archive_attempts_since_predecessor_seal")
    if (
        not isinstance(delta, list)
        or len(delta) != 1
        or delta[0].get("product_identity") != '["20181120543993",422,6,2,"zr","mask"]'
        or delta[0].get("request_url")
        != "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2018/1120/543993/ztf_20181120543993_000422_zr_c06_o_q2_mskimg.fits"
        or delta[0].get("attempt_count_from_cumulative_counter_delta") != 3
        or delta[0].get("aggregate_bytes_from_cumulative_counter_delta") != 570
        or delta[0].get("attempt_status_headers_and_body_hashes")
        != "not retained by the failed curation process; no response status or body hash inference"
        or delta[0].get("terminal_curation_failure")
        != "ArchiveError:archive_request_failed:HTTPStatusError"
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_archive_delta_invalid")

    inventory = manifest.get("inventory_artifact", {})
    inventory_path = _contained(root, inventory.get("path", ""))
    inventory_record = json.loads(inventory_path.read_text("utf-8"))
    if (
        inventory.get("path") != ATTEMPT2_INVENTORY_PATH.as_posix()
        or sha256_file(inventory_path) != (ATTEMPT2_INVENTORY_SHA256, inventory.get("size_bytes"))
        or inventory.get("sha256") != ATTEMPT2_INVENTORY_SHA256
        or inventory_record.get("schema_name") != "benchmark_inventory"
        or inventory_record.get("status") != "incomplete"
        or inventory_record.get("truth_records") != []
        or inventory_record.get("selection_policy", {}).get("selection", {}).get("minimums_met")
        is not False
        or len(inventory_record.get("inventory", [])) != 5062
    ):
        raise DiscoveryContractError("curation_attempt_r3_v8_inventory_mismatch")
    return manifest, ledger


def create_curation_execution_binding_v6(
    root: Path,
    *,
    curation_attempt_corpus_path: Path,
    output_path: Path | None = None,
) -> dict:
    """Bind the metadata-parent correction to sealed pre-Freeze-B evidence."""
    root = root.resolve()
    output_path = (output_path or root / BINDING_V9_PATH).resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("curation_binding_requires_clean_code_head")
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("curation_binding_config_identity_mismatch")

    source_path = curation_attempt_corpus_path.resolve(strict=True)
    if sha256_file(source_path)[0] != ATTEMPT2_FILE_SHA256:
        raise DiscoveryContractError("curation_attempt_r3_v8_file_digest_mismatch")
    local_source = root / ATTEMPT2_LOCAL_PATH
    local_source.parent.mkdir(parents=True, exist_ok=True)
    if local_source.exists() and sha256_file(local_source)[0] != ATTEMPT2_FILE_SHA256:
        raise DiscoveryContractError("curation_attempt_r3_v8_local_corpus_conflict")
    if not local_source.exists():
        shutil.copyfile(source_path, local_source)
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    corpus, ledger = _validate_attempt_corpus_v6(root, local_source, budget)

    discovery_path = root / CORRECTED_DISCOVERY_PATH
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    if (
        discovery.get("schema_version") != 3
        or discovery.get("status") != "success"
        or discovery.get("inventory_complete") is not True
        or len(discovery.get("requests", [])) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
        or discovery.get("config_sha256") != config.sha256
        or discovery.get("plan_sha256") != ORIGINAL_PLAN_SHA256
    ):
        raise DiscoveryContractError("curation_binding_discovery_artifact_invalid")
    ibe_ledger = dict(ledger)
    ibe_corpus, _ = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=ibe_ledger,
    )
    sealed_ibe = {item["request_key"]: item for item in ibe_corpus["requests"]}
    if set(sealed_ibe) != {item.get("request_key") for item in discovery["requests"]}:
        raise DiscoveryContractError("curation_binding_ibe_request_set_mismatch")
    for item in discovery["requests"]:
        sealed = sealed_ibe[item["request_key"]]
        if any(
            item.get(key) != expected
            for key, expected in (
                ("status", "cache_hit"),
                ("response_status", sealed["response_status"]),
                ("response_sha256", sealed["response_sha256"]),
                ("response_size_bytes", sealed["response_size_bytes"]),
                ("request_url", sealed["request_url"]),
                ("request_params", sealed["request_params"]),
            )
        ):
            raise DiscoveryContractError("curation_binding_ibe_response_lineage_mismatch")
    verify_most_corpus_binding(
        root,
        root / MOST_BINDING_PATH,
        root / MOST_ATTESTATION_PATH,
        config_sha256=config.sha256,
        code_head=source["git_head"],
        allow_descendant_code=True,
    )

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
    ):
        raise DiscoveryContractError("curation_binding_pool_identity_mismatch")

    predecessor_path = root / BINDING_V8_PATH
    predecessor_attestation_path = root / ATTESTATION_V8_PATH
    predecessor = validate_record(
        json.loads(predecessor_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(predecessor_path)[0] != ATTEMPT2_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != ATTEMPT2_ATTESTATION_SHA256
        or predecessor["authorized_code_head"] != "7617652ff85ce27d99dee693ef6554609eef4156"
        or predecessor_attestation["binding_commit"] != ATTEMPT2_BINDING_COMMIT
        or predecessor_attestation["code_head"] != predecessor["authorized_code_head"]
        or corpus.get("predecessor_curation_execution_binding_sha256") != ATTEMPT2_BINDING_SHA256
    ):
        raise DiscoveryContractError("curation_binding_v8_predecessor_mismatch")

    inventory_artifact = {
        "path": ATTEMPT2_INVENTORY_PATH.as_posix(),
        "sha256": ATTEMPT2_INVENTORY_SHA256,
        "size_bytes": (root / ATTEMPT2_INVENTORY_PATH).stat().st_size,
        "kind": "benchmark_inventory",
        "media_type": "application/json",
    }
    budget_artifact = {
        "path": BUDGET_PATH.as_posix(),
        "sha256": ATTEMPT2_BUDGET_SHA256,
        "size_bytes": (root / BUDGET_PATH).stat().st_size,
        "kind": "phase03_campaign_budget",
        "media_type": "application/json",
    }
    record = seal_record(
        {
            "schema_name": "discovery_execution_binding",
            "schema_version": 6,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "success",
            "target_code_repository": "AIndoria/indoria-survey",
            "predecessor_freeze_sha256": predecessor["predecessor_freeze_sha256"],
            "predecessor_freeze_a_binding_sha256": predecessor[
                "predecessor_freeze_a_binding_sha256"
            ],
            "predecessor_most_corpus_binding_sha256": predecessor[
                "predecessor_most_corpus_binding_sha256"
            ],
            "predecessor_most_corpus_attestation_sha256": predecessor[
                "predecessor_most_corpus_attestation_sha256"
            ],
            "most_corpus_commitment_sha256": predecessor["most_corpus_commitment_sha256"],
            "most_corpus_manifest_sha256": predecessor["most_corpus_manifest_sha256"],
            "ibe_corpus_commitment_sha256": predecessor["ibe_corpus_commitment_sha256"],
            "ibe_corpus_manifest_sha256": predecessor["ibe_corpus_manifest_sha256"],
            "ibe_corpus_commitment_commit": predecessor["ibe_corpus_commitment_commit"],
            "ibe_corpus_attestation_sha256": predecessor["ibe_corpus_attestation_sha256"],
            "ibe_corpus_attestation_commit": predecessor["ibe_corpus_attestation_commit"],
            "failed_discovery_artifact": predecessor["failed_discovery_artifact"],
            "corrected_discovery_artifact": {
                "path": discovery_path.relative_to(root).as_posix(),
                "sha256": sha256_file(discovery_path)[0],
                "size_bytes": discovery_path.stat().st_size,
                "kind": "benchmark_discovery",
                "media_type": "application/json",
            },
            "failed_curation_artifact": inventory_artifact,
            "pool_scientific_sha256": POOL_SCIENTIFIC_SHA256,
            "config_sha256": config.sha256,
            "original_plan_sha256": ORIGINAL_PLAN_SHA256,
            "original_plan_commit": ORIGINAL_PLAN_COMMIT,
            "plan_sha256": AMENDED_PLAN_SHA256,
            "plan_commit": AMENDED_PLAN_COMMIT,
            "discovery_code_head": discovery["code_head"],
            "authorized_code_head": source["git_head"],
            "source_requests_unchanged": True,
            "offline_reparse_only": False,
            "predecessor_discovery_binding_sha256": predecessor[
                "predecessor_discovery_binding_sha256"
            ],
            "predecessor_discovery_attestation_sha256": predecessor[
                "predecessor_discovery_attestation_sha256"
            ],
            "predecessor_discovery_binding_commit": predecessor[
                "predecessor_discovery_binding_commit"
            ],
            "predecessor_discovery_code_head": predecessor["predecessor_discovery_code_head"],
            "horizons_failure_corpus_path": predecessor["horizons_failure_corpus_path"],
            "horizons_failure_corpus_file_sha256": predecessor[
                "horizons_failure_corpus_file_sha256"
            ],
            "horizons_failure_corpus_manifest_sha256": predecessor[
                "horizons_failure_corpus_manifest_sha256"
            ],
            "horizons_failure_corpus_commit": predecessor["horizons_failure_corpus_commit"],
            "horizons_failure_request_count": predecessor["horizons_failure_request_count"],
            "source_execution_corpus_path": predecessor["source_execution_corpus_path"],
            "source_execution_corpus_file_sha256": predecessor[
                "source_execution_corpus_file_sha256"
            ],
            "source_execution_corpus_manifest_sha256": predecessor[
                "source_execution_corpus_manifest_sha256"
            ],
            "source_execution_corpus_commit": predecessor["source_execution_corpus_commit"],
            "source_execution_request_count": predecessor["source_execution_request_count"],
            "curation_attempt_corpus_path": predecessor["curation_attempt_corpus_path"],
            "curation_attempt_corpus_file_sha256": predecessor[
                "curation_attempt_corpus_file_sha256"
            ],
            "curation_attempt_corpus_manifest_sha256": predecessor[
                "curation_attempt_corpus_manifest_sha256"
            ],
            "curation_attempt_corpus_commit": predecessor["curation_attempt_corpus_commit"],
            "curation_attempt_horizons_request_count": predecessor[
                "curation_attempt_horizons_request_count"
            ],
            "predecessor_curation_binding_sha256": predecessor[
                "predecessor_curation_binding_sha256"
            ],
            "predecessor_curation_binding_commit": predecessor[
                "predecessor_curation_binding_commit"
            ],
            "predecessor_curation_attestation_sha256": predecessor[
                "predecessor_curation_attestation_sha256"
            ],
            "predecessor_curation_attestation_commit": predecessor[
                "predecessor_curation_attestation_commit"
            ],
            "curation_attempt_r3_v8_corpus_path": ATTEMPT2_PLANNING_PATH,
            "curation_attempt_r3_v8_corpus_file_sha256": ATTEMPT2_FILE_SHA256,
            "curation_attempt_r3_v8_corpus_manifest_sha256": ATTEMPT2_MANIFEST_SHA256,
            "curation_attempt_r3_v8_corpus_commit": ATTEMPT2_COMMIT,
            "predecessor_execution_binding_v8_sha256": ATTEMPT2_BINDING_SHA256,
            "predecessor_execution_binding_v8_commit": ATTEMPT2_BINDING_COMMIT,
            "predecessor_execution_attestation_v8_sha256": ATTEMPT2_ATTESTATION_SHA256,
            "predecessor_execution_attestation_v8_commit": ATTEMPT2_ATTESTATION_COMMIT,
            "curation_attempt_r3_v8_inventory_artifact": inventory_artifact,
            "curation_attempt_r3_v8_budget_artifact": budget_artifact,
            "cumulative_source_ledger": ledger,
            "reason": "metadata_parent_record_normalized_after_sealed_curation_failure",
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    if output_path.exists() and output_path.read_bytes() != encoded:
        raise DiscoveryContractError("curation_binding_immutable_conflict")
    if not output_path.exists():
        atomic_json(output_path, record)
    return record


def verify_discovery_execution_binding_v6(
    root: Path,
    discovery_path: Path,
    binding_path: Path,
    attestation_path: Path,
    *,
    config_sha256: str,
    code_head: str,
) -> tuple[dict, dict]:
    root = root.resolve()
    discovery_path = discovery_path.resolve(strict=True)
    binding_path = binding_path.resolve(strict=True)
    attestation_path = attestation_path.resolve(strict=True)
    for path in (discovery_path, binding_path, attestation_path):
        path.relative_to(root)
    source = source_identity(root)
    binding = validate_record(
        json.loads(binding_path.read_text("utf-8")), "discovery_execution_binding"
    )
    attestation = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "discovery_execution_attestation"
    )
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    corpus_path = _contained(root, ATTEMPT2_LOCAL_PATH.as_posix())
    _manifest, ledger = _validate_attempt_corpus_v6(root, corpus_path, budget)
    predecessor_path = root / BINDING_V8_PATH
    predecessor_attestation_path = root / ATTESTATION_V8_PATH
    if (
        binding["schema_version"] != 6
        or source["git_dirty"] is not False
        or source["git_head"] != code_head
        or binding["authorized_code_head"] != code_head
        or binding["config_sha256"] != config_sha256
        or config.sha256 != ORIGINAL_CONFIG_SHA256
        or binding["plan_sha256"] != AMENDED_PLAN_SHA256
        or binding["plan_commit"] != AMENDED_PLAN_COMMIT
        or binding["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or binding["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or binding["curation_attempt_r3_v8_corpus_path"] != ATTEMPT2_PLANNING_PATH
        or binding["curation_attempt_r3_v8_corpus_file_sha256"] != ATTEMPT2_FILE_SHA256
        or binding["curation_attempt_r3_v8_corpus_manifest_sha256"] != ATTEMPT2_MANIFEST_SHA256
        or binding["curation_attempt_r3_v8_corpus_commit"] != ATTEMPT2_COMMIT
        or binding["predecessor_execution_binding_v8_sha256"] != ATTEMPT2_BINDING_SHA256
        or binding["predecessor_execution_binding_v8_commit"] != ATTEMPT2_BINDING_COMMIT
        or binding["predecessor_execution_attestation_v8_sha256"] != ATTEMPT2_ATTESTATION_SHA256
        or binding["predecessor_execution_attestation_v8_commit"] != ATTEMPT2_ATTESTATION_COMMIT
        or binding["cumulative_source_ledger"] != ledger
        or binding["failed_curation_artifact"]["sha256"] != ATTEMPT2_INVENTORY_SHA256
        or binding["curation_attempt_r3_v8_inventory_artifact"]["sha256"]
        != ATTEMPT2_INVENTORY_SHA256
        or binding["curation_attempt_r3_v8_budget_artifact"]["sha256"] != ATTEMPT2_BUDGET_SHA256
        or attestation["binding_sha256"] != sha256_file(binding_path)[0]
        or attestation["code_head"] != code_head
        or attestation["plan_sha256"] != AMENDED_PLAN_SHA256
        or attestation["binding_path"] != PLANNING_BINDING_V9_PATH
        or attestation["remote_ref"] != "refs/heads/main"
        or attestation["repository_private"] is not True
        or sha256_file(predecessor_path)[0] != ATTEMPT2_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != ATTEMPT2_ATTESTATION_SHA256
    ):
        raise DiscoveryContractError("curation_binding_v6_identity_invalid")
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    if (
        discovery["schema_version"] != 3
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
        raise DiscoveryContractError("curation_binding_v6_discovery_mismatch")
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
