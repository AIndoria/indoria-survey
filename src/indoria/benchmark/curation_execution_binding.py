"""Successor binding for the sealed pre-Freeze-B curation correction."""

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
    HORIZONS_FAILURE_CORPUS_COMMIT,
    HORIZONS_FAILURE_CORPUS_FILE_SHA256,
    HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256,
    HORIZONS_FAILURE_CORPUS_PATH,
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

PREDECESSOR_BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v6.json"
)
PREDECESSOR_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v6.json"
)
BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v7.json"
)
ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v7.json"
)
SOURCE_CORPUS_LOCAL_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/horizons-correct-endpoint-and-anchor-attempt-corpus-commitment.json"
)
SOURCE_CORPUS_PLANNING_PATH = (
    "reports/evidence/phase03/horizons-correct-endpoint-and-anchor-attempt-corpus-commitment.json"
)
SOURCE_CORPUS_FILE_SHA256 = "27705a0a27ed5e44dee58a12f829ac18485aae3b303866690e242b4eee56167d"
SOURCE_CORPUS_MANIFEST_SHA256 = "de78b060fcb0322248916fb45f75c778c83cda837c7a2b4db3dbe5e4c16a8903"
SOURCE_CORPUS_COMMIT = "c3ce65ea7658245f2ac6afed5724271840edb98b"
PREDECESSOR_BINDING_SHA256 = "61d6f34e7a2fdab21a022b1db90582ab237c521fb5cbf0467a5741a342227cbc"
PREDECESSOR_BINDING_COMMIT = "baec09edacecf9ed074bac8e5e57bab8222bedda"
PREDECESSOR_ATTESTATION_SHA256 = "bf3c3584f2db7bf565cc7d216b21b77d1b909f979440e666b45514510b7fe075"
PREDECESSOR_ATTESTATION_COMMIT = "63e1684261d7fbf722a416e0a87d846259e87317"
PREDECESSOR_CODE_HEAD = "740b4aa71f8f46199689dde92a91cba3007b7004"
FAILED_CURATION_SHA256 = "7e471ff4ce153af78354a4e6133f409119ce30388347e9e9fb59d64f85b828a3"
FAILED_CURATION_PATH = Path("runs/phase03/object-aware-v1/inventory-horizons-corrected.json")
SCIENCE_CACHE_PATH = Path(
    "data/cache/c89cb2de096ed12083106e3ad64a4633eb022cc5ca443b7bd41194c6b87ece65.json"
)
SCIENCE_PRODUCT_PATH = Path(
    "data/raw/sha256/3613c9e62c2532d8b70f4d799d7bf41deaa3f227f3edebf93eda2121bae9e491/ztf_20181230077604_000340_zr_c16_o_q3_sciimg.fits"
)
PLANNING_BINDING_PATH = "reports/evidence/phase03/discovery-execution-binding-v7.json"

ATTEMPT_CORPUS_LOCAL_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/curation-attempt-serialization-failure-corpus-commitment.json"
)
ATTEMPT_CORPUS_PLANNING_PATH = (
    "reports/evidence/phase03/curation-attempt-serialization-failure-corpus-commitment.json"
)
ATTEMPT_CORPUS_FILE_SHA256 = "1ea73686cb36cf9ead74801869657f444aa754b9e3bffe26c2bfe7e270019d66"
ATTEMPT_CORPUS_MANIFEST_SHA256 = "82997e815bad51b6f6740f2b026c975bad3e5391112220baaf2e429609b29f8a"
ATTEMPT_CORPUS_COMMIT = "b3609c068e38a038efbec5279d354415983b1785"
PREDECESSOR_CURATION_BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v7.json"
)
PREDECESSOR_CURATION_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v7.json"
)
PREDECESSOR_CURATION_BINDING_SHA256 = (
    "7eadb9740b0872da4e8ee0b0128f3a6faab189ae6c07e84e92c49977fa890b8f"
)
PREDECESSOR_CURATION_BINDING_COMMIT = "aa33302999d874c58aed8ae258200943435b4727"
PREDECESSOR_CURATION_ATTESTATION_SHA256 = (
    "a6e29497ca102722129f25f12a3a5d933f252119cb0d674eff76149bfef35ab6"
)
PREDECESSOR_CURATION_ATTESTATION_COMMIT = "c163bd7363790fa13612c48e4a7a54b2ad232bd1"
BINDING_V8_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v8.json"
)
ATTESTATION_V8_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v8.json"
)
PLANNING_BINDING_V8_PATH = "reports/evidence/phase03/discovery-execution-binding-v8.json"


def _ledger_v5(budget: dict) -> dict:
    logical = budget["logical_requests"]
    return {
        "sbdb_requests": logical["sbdb"],
        "most_requests": logical["most"],
        "most_table_requests": logical["most_table"],
        "ibe_requests": logical["ibe"],
        "horizons_requests": logical["horizons"],
        "total_logical_requests": sum(logical.values()),
        "attempts": budget["attempts_charged"],
        "response_bytes": budget["response_bytes_charged"],
        "active_seconds": budget["active_seconds_charged"],
        "archive_products": len(budget["archive_product_pairs"]),
        "archive_product_bytes": budget["archive_product_bytes_charged"],
    }


def _validate_failed_inventory_v5(root: Path, failed_attempt: dict) -> None:
    failed_inventory = failed_attempt.get("prior_incomplete_inventory", {})
    failed_path = _contained(root, failed_inventory.get("path", ""))
    if (
        failed_attempt.get("attempted_output_exists") is not False
        or failed_attempt.get("exit_status") != "failed"
        or failed_attempt.get("error_type") != "TypeError"
        or failed_attempt.get("error_message") != "Object of type bool is not JSON serializable"
        or failed_inventory.get("status") != "preserved_unchanged"
        or failed_inventory.get("path") != FAILED_CURATION_PATH.as_posix()
        or sha256_file(failed_path)
        != (failed_inventory.get("sha256"), failed_inventory.get("size_bytes"))
        or failed_inventory.get("sha256") != FAILED_CURATION_SHA256
    ):
        raise DiscoveryContractError("curation_attempt_failed_inventory_mismatch")


def _validate_attempt_corpus_v5(root: Path, corpus_path: Path, budget: dict) -> tuple[dict, dict]:
    path = corpus_path.resolve(strict=True)
    path.relative_to(root)
    envelope = json.loads(path.read_text("utf-8"))
    manifest = envelope.get("manifest")
    if (
        not isinstance(manifest, dict)
        or sha256_file(path)[0] != ATTEMPT_CORPUS_FILE_SHA256
        or envelope.get("canonical_manifest_sha256") != ATTEMPT_CORPUS_MANIFEST_SHA256
        or canonical_sha256(manifest) != ATTEMPT_CORPUS_MANIFEST_SHA256
        or manifest.get("schema_name") != "phase03_pre_freeze_curation_attempt_source_corpus"
        or manifest.get("schema_version") != 1
        or manifest.get("status") != "sealed_before_class_a_json_serialization_correction"
        or manifest.get("campaign_id") != "phase03-object-aware-v1"
        or manifest.get("plan_sha256") != AMENDED_PLAN_SHA256
        or manifest.get("plan_commit") != AMENDED_PLAN_COMMIT
        or manifest.get("code_head") != "fc3c0cd1dfadc373d2746cb0c980e8afdfbe0815"
        or manifest.get("config_sha256") != ORIGINAL_CONFIG_SHA256
        or manifest.get("pool_scientific_sha256") != POOL_SCIENTIFIC_SHA256
        or manifest.get("no_source_requery_during_seal") is not True
        or manifest.get("no_detector_or_blind_candidate_execution") is not True
        or manifest.get("no_truth_reveal_or_scoring") is not True
        or manifest.get("raw_product_bytes_committed") is not False
        or manifest.get("no_detector_or_linker_outcomes_used") is not True
    ):
        raise DiscoveryContractError("curation_attempt_corpus_identity_invalid")

    budget_artifact = manifest.get("campaign_budget_artifact", {})
    budget_path = _contained(root, budget_artifact.get("path", ""))
    if (
        sha256_file(budget_path)[0] != budget_artifact.get("sha256")
        or sha256_file(budget_path)[1] != budget_artifact.get("size_bytes")
        or json.loads(budget_path.read_text("utf-8")) != budget
    ):
        raise DiscoveryContractError("curation_attempt_budget_artifact_mismatch")

    expected_ledger = manifest.get("cumulative_ledger", {})
    ledger = _ledger_v5(budget)
    expected = {
        "logical_requests": {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128, "horizons": 10},
        "attempts": 268,
        "source_response_bytes": 12367449,
        "active_seconds": 3517.4349938820815,
        "archive_product_attempts": 23,
        "archive_product_bytes": 378745130,
        "archive_product_pairs": 8,
    }
    if (
        budget.get("logical_requests") != expected["logical_requests"]
        or ledger["total_logical_requests"] != 268
        or ledger["attempts"] != expected["attempts"]
        or ledger["response_bytes"] != expected["source_response_bytes"]
        or ledger["active_seconds"] != expected["active_seconds"]
        or budget.get("archive_product_attempts_charged") != expected["archive_product_attempts"]
        or ledger["archive_product_bytes"] != expected["archive_product_bytes"]
        or ledger["archive_products"] != expected["archive_product_pairs"]
        or expected_ledger.get("logical_requests") != expected["logical_requests"]
        or expected_ledger.get("attempts") != expected["attempts"]
        or expected_ledger.get("source_response_bytes") != expected["source_response_bytes"]
        or expected_ledger.get("active_seconds") != expected["active_seconds"]
        or expected_ledger.get("archive_product_attempts") != expected["archive_product_attempts"]
        or expected_ledger.get("archive_product_bytes") != expected["archive_product_bytes"]
    ):
        raise DiscoveryContractError("curation_attempt_campaign_ledger_mismatch")

    request_ids = set()
    source_bytes = 0
    requests = manifest.get("new_horizons_requests")
    if not isinstance(requests, list) or len(requests) != 4:
        raise DiscoveryContractError("curation_attempt_horizons_count_invalid")
    for item in requests:
        rid = item.get("request_id")
        observed = budget.get("requests", {}).get(rid)
        if rid in request_ids or not isinstance(observed, dict):
            raise DiscoveryContractError("curation_attempt_horizons_request_identity_invalid")
        request_ids.add(rid)
        for key in (
            "service",
            "status",
            "response_status",
            "request_url",
            "request_params",
            "request_headers",
            "response_headers",
            "attempts",
            "response_artifacts",
            "response_sha256",
            "response_size_bytes",
            "retrieved_at_utc",
        ):
            if item.get(key) != observed.get(key):
                raise DiscoveryContractError("curation_attempt_horizons_request_mismatch")
        artifact = item["response_artifacts"][0]
        response = _contained(root, artifact["path"])
        if (
            item["request_url"] != "https://ssd.jpl.nasa.gov/api/horizons.api"
            or item["response_status"] != 200
            or item["status"] != "success"
            or sha256_file(response) != (artifact["sha256"], artifact["size_bytes"])
        ):
            raise DiscoveryContractError("curation_attempt_horizons_response_integrity_error")
        source_bytes += artifact["size_bytes"]
    if source_bytes != 56127:
        raise DiscoveryContractError("curation_attempt_horizons_bytes_mismatch")

    products = manifest.get("new_archive_products")
    if not isinstance(products, list) or len(products) != 12:
        raise DiscoveryContractError("curation_attempt_product_count_invalid")
    product_ids = set()
    pair_ids = set()
    product_attempts = 0
    product_bytes = 0
    missing_records = []
    for item in products:
        identity = item.get("product_identity")
        pair = item.get("pair_identity")
        if identity in product_ids or pair not in budget["archive_product_pairs"]:
            raise DiscoveryContractError("curation_attempt_product_identity_invalid")
        product_ids.add(identity)
        pair_ids.add(pair)
        if item.get("status") == "success":
            cache_path = _contained(root, item["request_cache_path"])
            cache = json.loads(cache_path.read_text("utf-8"))
            artifact = item["product_artifact"]
            product_path = _contained(root, artifact["path"])
            if (
                sha256_file(cache_path)[0] != item["request_cache_sha256"]
                or cache.get("request_key") != item.get("request_key")
                or cache.get("request_url") != item.get("request_url")
                or cache.get("status") != 200
                or cache.get("attempts") != item.get("attempts")
                or cache.get("bytes_received") != item.get("bytes_received")
                or sha256_file(product_path) != (artifact["sha256"], artifact["size_bytes"])
                or cache.get("sha256") != artifact["sha256"]
                or cache.get("size_bytes") != artifact["size_bytes"]
            ):
                raise DiscoveryContractError("curation_attempt_product_integrity_error")
            product_attempts += len(item["attempts"])
            product_bytes += item["bytes_received"]
        elif item.get("status") == "attempted_but_no_cache_or_product_artifact_persisted":
            missing_records.append(item)
            product_attempts += item.get("attempt_count_inferred_from_reconciled_campaign_total", 0)
            product_bytes += item.get(
                "aggregate_attempt_bytes_inferred_from_reconciled_campaign_total", 0
            )
        else:
            raise DiscoveryContractError("curation_attempt_product_status_invalid")
    if (
        len(missing_records) != 1
        or missing_records[0].get("product_identity") != '["20181120543993",422,6,2,"zr","mask"]'
        or missing_records[0].get("attempt_count_inferred_from_reconciled_campaign_total") != 3
        or missing_records[0].get("aggregate_attempt_bytes_inferred_from_reconciled_campaign_total")
        != 570
        or len(pair_ids) != 7
        or product_attempts != 20
        or product_bytes != 340872750
    ):
        raise DiscoveryContractError("curation_attempt_product_totals_mismatch")

    prior_corpus = json.loads((root / SOURCE_CORPUS_LOCAL_PATH).read_text("utf-8"))
    prior_ledger = prior_corpus["cumulative_source_ledger"]
    expected_pairs = set(prior_ledger["archive_product_pairs"]) | pair_ids
    expected_products = set(prior_ledger["archive_product_identities"]) | product_ids
    if (
        set(budget["archive_product_pairs"]) != expected_pairs
        or set(budget["archive_product_identities"]) != expected_products
    ):
        raise DiscoveryContractError("curation_attempt_archive_identity_set_mismatch")
    _validate_failed_inventory_v5(root, manifest.get("failed_curation_attempt", {}))
    return manifest, ledger


def _contained(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise DiscoveryContractError("curation_binding_path_invalid")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise DiscoveryContractError("curation_binding_symlink_rejected")
    resolved = current.resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _budget_ledger(root: Path) -> tuple[dict, dict]:
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    ledger = {
        "sbdb_requests": budget["logical_requests"]["sbdb"],
        "most_requests": budget["logical_requests"]["most"],
        "most_table_requests": budget["logical_requests"]["most_table"],
        "ibe_requests": budget["logical_requests"]["ibe"],
        "horizons_requests": budget["logical_requests"]["horizons"],
        "total_logical_requests": sum(budget["logical_requests"].values()),
        "attempts": budget["attempts_charged"],
        "response_bytes": budget["response_bytes_charged"],
        "active_seconds": budget["active_seconds_charged"],
        "archive_products": len(budget["archive_product_pairs"]),
        "archive_product_bytes": budget["archive_product_bytes_charged"],
    }
    if (
        ledger
        != {
            "sbdb_requests": 2,
            "most_requests": 128,
            "most_table_requests": 0,
            "ibe_requests": 128,
            "horizons_requests": 6,
            "total_logical_requests": 264,
            "attempts": 264,
            "response_bytes": 12311322,
            "active_seconds": ledger["active_seconds"],
            "archive_products": 1,
            "archive_product_bytes": 37872380,
        }
        or ledger["active_seconds"] < 3400
    ):
        raise DiscoveryContractError("curation_binding_campaign_ledger_mismatch")
    return budget, ledger


def _read_source_corpus(root: Path, supplied_path: Path) -> dict:
    source_path = supplied_path.resolve(strict=True)
    raw = json.loads(source_path.read_text("utf-8"))
    manifest = dict(raw)
    manifest_hash = manifest.pop("canonical_manifest_sha256", None)
    if (
        sha256_file(source_path)[0] != SOURCE_CORPUS_FILE_SHA256
        or manifest_hash != SOURCE_CORPUS_MANIFEST_SHA256
        or canonical_sha256(manifest) != SOURCE_CORPUS_MANIFEST_SHA256
        or raw.get("schema_name") != "phase03_pre_freeze_bounded_source_execution_corpus_commitment"
        or raw.get("schema_version") != 1
        or raw.get("status") != "sealed_before_class_a_archive_client_cleanup_correction"
        or raw.get("campaign_id") != "phase03-object-aware-v1"
        or raw.get("plan_sha256") != AMENDED_PLAN_SHA256
        or raw.get("plan_commit") != AMENDED_PLAN_COMMIT
        or raw.get("code_head") != PREDECESSOR_CODE_HEAD
        or raw.get("no_additional_sbdb_most_ibe_requests") is not True
        or raw.get("no_detector_or_blind_candidate_execution") is not True
        or raw.get("no_truth_reveal_or_scoring") is not True
        or raw.get("no_pool_or_proposal_substitution") is not True
        or raw.get("no_request_repeat") is not True
        or raw.get("predecessor_discovery_binding", {}).get("sha256") != PREDECESSOR_BINDING_SHA256
        or raw.get("predecessor_discovery_binding", {}).get("planning_commit")
        != PREDECESSOR_BINDING_COMMIT
        or raw.get("predecessor_discovery_attestation", {}).get("sha256")
        != PREDECESSOR_ATTESTATION_SHA256
        or raw.get("predecessor_discovery_attestation", {}).get("planning_commit")
        != PREDECESSOR_ATTESTATION_COMMIT
        or raw.get("predecessor_wrong_endpoint_corpus", {}).get("file_sha256")
        != HORIZONS_FAILURE_CORPUS_FILE_SHA256
        or raw.get("predecessor_wrong_endpoint_corpus", {}).get("manifest_sha256")
        != HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256
        or raw.get("predecessor_wrong_endpoint_corpus", {}).get("planning_commit")
        != HORIZONS_FAILURE_CORPUS_COMMIT
        or len(raw.get("new_horizons_requests", [])) != 1
        or len(raw.get("new_archive_products", [])) != 1
        or raw.get("failed_attempt_inventory", {}).get("sha256") != FAILED_CURATION_SHA256
    ):
        raise DiscoveryContractError("curation_binding_source_corpus_identity_mismatch")

    request = raw["new_horizons_requests"][0]
    request_artifact = request.get("response_artifacts", [{}])[0]
    if (
        request.get("request_url") != "https://ssd.jpl.nasa.gov/api/horizons.api"
        or request.get("status") != "success"
        or request.get("response_status") != 200
        or request.get("attempts_charged") != 1
        or request.get("response_sha256")
        != "94b4c2d850fd0456ab6a767502b66af2e2ce031c3a5c54b75c627de120f930db"
        or request.get("response_size_bytes") != 14713
        or request_artifact.get("sha256") != request.get("response_sha256")
        or request_artifact.get("size_bytes") != request.get("response_size_bytes")
    ):
        raise DiscoveryContractError("curation_binding_horizons_evidence_invalid")
    response_path = _contained(root, request_artifact["path"])
    if sha256_file(response_path) != (request_artifact["sha256"], request_artifact["size_bytes"]):
        raise DiscoveryContractError("curation_binding_horizons_body_mismatch")

    product = raw["new_archive_products"][0]
    cache_path = _contained(root, product["request_cache_path"])
    if sha256_file(cache_path)[0] != product["request_cache_sha256"]:
        raise DiscoveryContractError("curation_binding_product_cache_mismatch")
    cache = json.loads(cache_path.read_text("utf-8"))
    product_artifact = product.get("product_artifact", {})
    product_path = _contained(root, product_artifact.get("path", ""))
    if (
        cache.get("request_key") != product.get("request_key")
        or cache.get("status") != 200
        or cache.get("attempts") != product.get("attempts")
        or cache.get("bytes_received") != product.get("bytes_received")
        or product.get("product_identity") != '["20181230077604",340,16,3,"zr","science"]'
        or product.get("pair_identity") != '["20181230077604",340,16,3,"zr"]'
        or cache.get("sha256") != product_artifact.get("sha256")
        or cache.get("size_bytes") != product_artifact.get("size_bytes")
        or sha256_file(product_path)
        != (product_artifact.get("sha256"), product_artifact.get("size_bytes"))
    ):
        raise DiscoveryContractError("curation_binding_product_evidence_invalid")
    failed_inventory = raw["failed_attempt_inventory"]
    inventory_path = _contained(root, failed_inventory["path"])
    if sha256_file(inventory_path) != (failed_inventory["sha256"], failed_inventory["size_bytes"]):
        raise DiscoveryContractError("curation_binding_failed_inventory_mismatch")
    return raw


def _expected_corpus_ledger(corpus: dict) -> dict:
    ledger = corpus["cumulative_source_ledger"]
    return {
        "sbdb_requests": ledger["sbdb_requests"],
        "most_requests": ledger["most_requests"],
        "most_table_requests": ledger["most_table_requests"],
        "ibe_requests": ledger["ibe_requests"],
        "horizons_requests": ledger["horizons_requests"],
        "total_logical_requests": ledger["total_logical_requests"],
        "attempts": ledger["attempts"],
        "response_bytes": ledger["source_response_bytes"],
        "active_seconds": ledger["active_seconds"],
        "archive_products": len(ledger["archive_product_pairs"]),
        "archive_product_bytes": ledger["archive_product_bytes"],
    }


def _horizons_request_id(budget: dict, corpus: dict) -> str:
    sealed = corpus["new_horizons_requests"][0]
    matches = [
        request_id
        for request_id, observed in budget["requests"].items()
        if observed.get("service") == "horizons"
        and observed.get("request_url") == sealed.get("request_url")
        and observed.get("request_params") == sealed.get("request_params")
        and observed.get("response_status") == sealed.get("response_status")
        and observed.get("status") == sealed.get("status")
        and observed.get("attempts") == sealed.get("attempts")
        and observed.get("response_artifacts") == sealed.get("response_artifacts")
    ]
    if len(matches) != 1:
        raise DiscoveryContractError("curation_binding_horizons_request_lineage_mismatch")
    return matches[0]


def create_curation_execution_binding(
    root: Path,
    *,
    source_execution_corpus_path: Path,
    output_path: Path | None = None,
) -> dict:
    root = root.resolve()
    output_path = (output_path or root / BINDING_PATH).resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("curation_binding_requires_clean_code_head")
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("curation_binding_config_identity_mismatch")
    predecessor_path = root / PREDECESSOR_BINDING_PATH
    predecessor_attestation_path = root / PREDECESSOR_ATTESTATION_PATH
    predecessor = validate_record(
        json.loads(predecessor_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(predecessor_path)[0] != PREDECESSOR_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != PREDECESSOR_ATTESTATION_SHA256
        or predecessor["schema_version"] != 3
        or predecessor["authorized_code_head"] != PREDECESSOR_CODE_HEAD
        or predecessor_attestation["binding_commit"] != PREDECESSOR_BINDING_COMMIT
        or predecessor_attestation["code_head"] != PREDECESSOR_CODE_HEAD
    ):
        raise DiscoveryContractError("curation_binding_predecessor_identity_mismatch")

    corpus = _read_source_corpus(root, source_execution_corpus_path)
    source_local_path = root / SOURCE_CORPUS_LOCAL_PATH
    source_local_path.parent.mkdir(parents=True, exist_ok=True)
    if source_local_path.exists():
        if sha256_file(source_local_path)[0] != SOURCE_CORPUS_FILE_SHA256:
            raise DiscoveryContractError("curation_binding_local_source_corpus_conflict")
    else:
        shutil.copyfile(source_execution_corpus_path, source_local_path)
    budget, ledger = _budget_ledger(root)
    if ledger != _expected_corpus_ledger(corpus):
        raise DiscoveryContractError("curation_binding_source_corpus_ledger_mismatch")
    horizons_request_id = _horizons_request_id(budget, corpus)
    if not horizons_request_id:
        raise DiscoveryContractError("curation_binding_horizons_request_lineage_mismatch")
    discovery_path = root / CORRECTED_DISCOVERY_PATH
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    if (
        discovery.get("schema_version") != 3
        or discovery.get("status") != "success"
        or discovery.get("inventory_complete") is not True
        or len(discovery.get("requests", [])) != 128
        or any(row.get("status") != "cache_hit" for row in discovery["requests"])
    ):
        raise DiscoveryContractError("curation_binding_discovery_artifact_invalid")
    ibe_ledger = {
        "sbdb_requests": ledger["sbdb_requests"],
        "most_requests": ledger["most_requests"],
        "most_table_requests": ledger["most_table_requests"],
        "ibe_requests": ledger["ibe_requests"],
        "horizons_requests": ledger["horizons_requests"],
        "total_logical_requests": ledger["total_logical_requests"],
        "attempts": ledger["attempts"],
        "response_bytes": ledger["response_bytes"],
        "active_seconds": ledger["active_seconds"],
        "archive_products": ledger["archive_products"],
        "archive_product_bytes": ledger["archive_product_bytes"],
    }
    ibe_corpus, _ = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=ibe_ledger,
    )
    sealed_ibe = {row["request_key"]: row for row in ibe_corpus["requests"]}
    if set(sealed_ibe) != {row.get("request_key") for row in discovery["requests"]}:
        raise DiscoveryContractError("curation_binding_ibe_request_set_mismatch")
    for row in discovery["requests"]:
        sealed = sealed_ibe[row["request_key"]]
        if any(
            row.get(key) != expected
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
    freeze = validate_record(
        json.loads((root / POOL_FREEZE_PATH).read_text("utf-8")), "object_pool_freeze"
    )
    pool = validate_record(
        json.loads((root / POOL_RECORD_PATH).read_text("utf-8")), "benchmark_object_pool"
    )
    if (
        len(pool["objects"]) != 64
        or freeze["selected_object_count"] != 64
        or freeze["selected_neo_count"] != 28
        or discovery["plan_sha256"] != ORIGINAL_PLAN_SHA256
        or discovery["config_sha256"] != config.sha256
        or discovery["pool_freeze"]["sha256"] != sha256_file(root / POOL_FREEZE_PATH)[0]
        or POOL_SCIENTIFIC_SHA256
        != "130268cbef067d0862fc9a21e7c42ec186b2bfd2a3d718566579c50d0fc129ea"
    ):
        raise DiscoveryContractError("curation_binding_pool_or_discovery_mismatch")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", discovery["code_head"], source["git_head"]],
        cwd=root,
        check=False,
        capture_output=True,
    ).returncode:
        raise DiscoveryContractError("curation_binding_discovery_code_not_ancestor")

    record = seal_record(
        {
            "schema_name": "discovery_execution_binding",
            "schema_version": 4,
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
                "path": CORRECTED_DISCOVERY_PATH.as_posix(),
                "sha256": sha256_file(discovery_path)[0],
                "size_bytes": discovery_path.stat().st_size,
                "kind": "benchmark_discovery",
                "media_type": "application/json",
            },
            "failed_curation_artifact": {
                "path": corpus["failed_attempt_inventory"]["path"],
                "sha256": corpus["failed_attempt_inventory"]["sha256"],
                "size_bytes": corpus["failed_attempt_inventory"]["size_bytes"],
                "kind": "benchmark_inventory",
                "media_type": "application/json",
            },
            "pool_scientific_sha256": POOL_SCIENTIFIC_SHA256,
            "config_sha256": config.sha256,
            "original_plan_sha256": ORIGINAL_PLAN_SHA256,
            "original_plan_commit": ORIGINAL_PLAN_COMMIT,
            "plan_sha256": AMENDED_PLAN_SHA256,
            "plan_commit": AMENDED_PLAN_COMMIT,
            "discovery_code_head": discovery["code_head"],
            "authorized_code_head": source["git_head"],
            "source_requests_unchanged": True,
            "offline_reparse_only": True,
            "predecessor_discovery_binding_sha256": PREDECESSOR_BINDING_SHA256,
            "predecessor_discovery_attestation_sha256": PREDECESSOR_ATTESTATION_SHA256,
            "predecessor_discovery_binding_commit": PREDECESSOR_BINDING_COMMIT,
            "predecessor_discovery_code_head": PREDECESSOR_CODE_HEAD,
            "horizons_failure_corpus_path": HORIZONS_FAILURE_CORPUS_PATH,
            "horizons_failure_corpus_file_sha256": HORIZONS_FAILURE_CORPUS_FILE_SHA256,
            "horizons_failure_corpus_manifest_sha256": HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256,
            "horizons_failure_corpus_commit": HORIZONS_FAILURE_CORPUS_COMMIT,
            "horizons_failure_request_count": 5,
            "source_execution_corpus_path": SOURCE_CORPUS_PLANNING_PATH,
            "source_execution_corpus_file_sha256": SOURCE_CORPUS_FILE_SHA256,
            "source_execution_corpus_manifest_sha256": SOURCE_CORPUS_MANIFEST_SHA256,
            "source_execution_corpus_commit": SOURCE_CORPUS_COMMIT,
            "source_execution_request_count": 1,
            "cumulative_source_ledger": ledger,
            "reason": "archive_client_cleanup_fixed_after_sealed_source_attempt",
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        output_path.exists()
        and output_path.read_bytes()
        != (
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
    ):
        raise DiscoveryContractError("curation_binding_immutable_conflict")
    if not output_path.exists():
        atomic_json(output_path, record)
    return record


def verify_discovery_execution_binding_v4(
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
    budget, ledger = _budget_ledger(root)
    corpus = _read_source_corpus(root, root / SOURCE_CORPUS_LOCAL_PATH)
    expected_ledger = _expected_corpus_ledger(corpus)
    if ledger != expected_ledger:
        raise DiscoveryContractError("curation_binding_campaign_ledger_mismatch")
    _horizons_request_id(budget, corpus)
    if (
        binding.get("schema_version") != 4
        or source["git_dirty"] is not False
        or source["git_head"] != code_head
        or binding["authorized_code_head"] != code_head
        or binding["config_sha256"] != config_sha256
        or config.sha256 != ORIGINAL_CONFIG_SHA256
        or binding["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or binding["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or binding["plan_sha256"] != AMENDED_PLAN_SHA256
        or binding["plan_commit"] != AMENDED_PLAN_COMMIT
        or binding["source_execution_corpus_path"] != SOURCE_CORPUS_PLANNING_PATH
        or binding["source_execution_corpus_file_sha256"] != SOURCE_CORPUS_FILE_SHA256
        or binding["source_execution_corpus_manifest_sha256"] != SOURCE_CORPUS_MANIFEST_SHA256
        or binding["source_execution_corpus_commit"] != SOURCE_CORPUS_COMMIT
        or binding["predecessor_discovery_binding_sha256"] != PREDECESSOR_BINDING_SHA256
        or binding["predecessor_discovery_attestation_sha256"] != PREDECESSOR_ATTESTATION_SHA256
        or binding["predecessor_discovery_binding_commit"] != PREDECESSOR_BINDING_COMMIT
        or binding["predecessor_discovery_code_head"] != PREDECESSOR_CODE_HEAD
        or binding["horizons_failure_corpus_file_sha256"] != HORIZONS_FAILURE_CORPUS_FILE_SHA256
        or binding["horizons_failure_corpus_manifest_sha256"]
        != HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256
        or binding["horizons_failure_corpus_commit"] != HORIZONS_FAILURE_CORPUS_COMMIT
        or binding["horizons_failure_request_count"] != 5
        or binding["corrected_discovery_artifact"]["sha256"] != sha256_file(discovery_path)[0]
        or binding["failed_curation_artifact"]["sha256"] != FAILED_CURATION_SHA256
        or attestation["binding_sha256"] != sha256_file(binding_path)[0]
        or attestation["code_head"] != code_head
        or attestation["plan_sha256"] != AMENDED_PLAN_SHA256
        or attestation["binding_path"] != PLANNING_BINDING_PATH
        or attestation["remote_ref"] != "refs/heads/main"
        or attestation["repository_private"] is not True
    ):
        raise DiscoveryContractError("curation_binding_identity_or_attestation_invalid")

    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    if (
        discovery.get("schema_version") != 3
        or discovery.get("status") != "success"
        or discovery.get("inventory_complete") is not True
        or discovery.get("config_sha256") != config_sha256
        or discovery.get("plan_sha256") != ORIGINAL_PLAN_SHA256
        or binding["discovery_code_head"] != discovery["code_head"]
        or binding["corrected_discovery_artifact"]["path"]
        != discovery_path.relative_to(root).as_posix()
        or len(discovery.get("requests", [])) != 128
        or any(row.get("status") != "cache_hit" for row in discovery["requests"])
    ):
        raise DiscoveryContractError("curation_binding_discovery_mismatch")
    if binding["cumulative_source_ledger"] != ledger:
        raise DiscoveryContractError("curation_binding_source_ledger_mismatch")
    predecessor = validate_record(
        json.loads((root / PREDECESSOR_BINDING_PATH).read_text("utf-8")),
        "discovery_execution_binding",
    )
    predecessor_attestation = validate_record(
        json.loads((root / PREDECESSOR_ATTESTATION_PATH).read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(root / PREDECESSOR_BINDING_PATH)[0] != PREDECESSOR_BINDING_SHA256
        or sha256_file(root / PREDECESSOR_ATTESTATION_PATH)[0] != PREDECESSOR_ATTESTATION_SHA256
        or predecessor["authorized_code_head"] != PREDECESSOR_CODE_HEAD
        or predecessor_attestation["binding_commit"] != PREDECESSOR_BINDING_COMMIT
    ):
        raise DiscoveryContractError("curation_binding_predecessor_mismatch")
    ibe_ledger = {
        "sbdb_requests": ledger["sbdb_requests"],
        "most_requests": ledger["most_requests"],
        "most_table_requests": ledger["most_table_requests"],
        "ibe_requests": ledger["ibe_requests"],
        "horizons_requests": ledger["horizons_requests"],
        "total_logical_requests": ledger["total_logical_requests"],
        "attempts": ledger["attempts"],
        "response_bytes": ledger["response_bytes"],
        "active_seconds": ledger["active_seconds"],
        "archive_products": ledger["archive_products"],
        "archive_product_bytes": ledger["archive_product_bytes"],
    }
    ibe_corpus, _ = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=ibe_ledger,
    )
    sealed_ibe = {row["request_key"]: row for row in ibe_corpus["requests"]}
    if set(sealed_ibe) != {row.get("request_key") for row in discovery["requests"]}:
        raise DiscoveryContractError("curation_binding_ibe_request_set_mismatch")
    for row in discovery["requests"]:
        sealed = sealed_ibe[row["request_key"]]
        if any(
            row.get(key) != expected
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
        config_sha256=config_sha256,
        code_head=code_head,
        allow_descendant_code=True,
    )
    return binding, attestation


def create_curation_execution_binding_v5(
    root: Path,
    *,
    curation_attempt_corpus_path: Path,
    output_path: Path | None = None,
) -> dict:
    """Bind sealed failed-curation evidence to the corrected clean code head."""
    root = root.resolve()
    output_path = (output_path or root / BINDING_V8_PATH).resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("curation_binding_requires_clean_code_head")
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("curation_binding_config_identity_mismatch")

    source_path = curation_attempt_corpus_path.resolve(strict=True)
    if sha256_file(source_path)[0] != ATTEMPT_CORPUS_FILE_SHA256:
        raise DiscoveryContractError("curation_attempt_corpus_file_digest_mismatch")
    local_source = root / ATTEMPT_CORPUS_LOCAL_PATH
    local_source.parent.mkdir(parents=True, exist_ok=True)
    if local_source.exists() and sha256_file(local_source)[0] != ATTEMPT_CORPUS_FILE_SHA256:
        raise DiscoveryContractError("curation_attempt_local_corpus_conflict")
    if not local_source.exists():
        shutil.copyfile(source_path, local_source)

    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    corpus, ledger = _validate_attempt_corpus_v5(root, local_source, budget)
    predecessor_path = root / PREDECESSOR_CURATION_BINDING_PATH
    predecessor_attestation_path = root / PREDECESSOR_CURATION_ATTESTATION_PATH
    predecessor = validate_record(
        json.loads(predecessor_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        sha256_file(predecessor_path)[0] != PREDECESSOR_CURATION_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != PREDECESSOR_CURATION_ATTESTATION_SHA256
        or predecessor["schema_version"] != 4
        or predecessor["authorized_code_head"] != "fc3c0cd1dfadc373d2746cb0c980e8afdfbe0815"
        or predecessor_attestation["binding_commit"] != PREDECESSOR_CURATION_BINDING_COMMIT
        or predecessor_attestation["code_head"] != predecessor["authorized_code_head"]
        or corpus.get("predecessor_curation_binding_sha256") != PREDECESSOR_CURATION_BINDING_SHA256
        or corpus.get("predecessor_curation_binding_plan_commit")
        != PREDECESSOR_CURATION_BINDING_COMMIT
        or corpus.get("predecessor_curation_binding_attestation_sha256")
        != PREDECESSOR_CURATION_ATTESTATION_SHA256
    ):
        raise DiscoveryContractError("curation_attempt_predecessor_binding_mismatch")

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
    ibe_ledger = {
        **ledger,
        "archive_products": ledger["archive_products"],
    }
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
    pool_science = {
        "objects": pool["objects"],
        "population": pool["sampling"]["population"],
    }
    if (
        len(pool["objects"]) != 64
        or pool_freeze["selected_object_count"] != 64
        or pool_freeze["selected_neo_count"] != 28
        or pool_freeze["pool_record_sha256"]
        != "2ce7bc059ec7ed1b1cc0c658a329d0a882069cc11a361a12bf65000af512d785"
        or sum(item["neo"] == "Y" for item in pool["objects"]) != 28
        or canonical_sha256(pool_science) != POOL_SCIENTIFIC_SHA256
    ):
        raise DiscoveryContractError("curation_binding_pool_identity_mismatch")

    record = seal_record(
        {
            "schema_name": "discovery_execution_binding",
            "schema_version": 5,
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
            "corrected_discovery_artifact": predecessor["corrected_discovery_artifact"],
            "failed_curation_artifact": predecessor["failed_curation_artifact"],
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
            "curation_attempt_corpus_path": ATTEMPT_CORPUS_PLANNING_PATH,
            "curation_attempt_corpus_file_sha256": ATTEMPT_CORPUS_FILE_SHA256,
            "curation_attempt_corpus_manifest_sha256": ATTEMPT_CORPUS_MANIFEST_SHA256,
            "curation_attempt_corpus_commit": ATTEMPT_CORPUS_COMMIT,
            "curation_attempt_horizons_request_count": 4,
            "predecessor_curation_binding_sha256": PREDECESSOR_CURATION_BINDING_SHA256,
            "predecessor_curation_binding_commit": PREDECESSOR_CURATION_BINDING_COMMIT,
            "predecessor_curation_attestation_sha256": PREDECESSOR_CURATION_ATTESTATION_SHA256,
            "predecessor_curation_attestation_commit": PREDECESSOR_CURATION_ATTESTATION_COMMIT,
            "cumulative_source_ledger": ledger,
            "reason": "json_serialization_fixed_after_sealed_curation_attempt",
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


def verify_discovery_execution_binding_v5(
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
    ledger = _ledger_v5(budget)
    corpus_path = _contained(root, ATTEMPT_CORPUS_LOCAL_PATH.as_posix())
    _corpus, verified_ledger = _validate_attempt_corpus_v5(root, corpus_path, budget)
    predecessor_path = root / PREDECESSOR_CURATION_BINDING_PATH
    predecessor_attestation_path = root / PREDECESSOR_CURATION_ATTESTATION_PATH
    predecessor = validate_record(
        json.loads(predecessor_path.read_text("utf-8")), "discovery_execution_binding"
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    if (
        binding["schema_version"] != 5
        or source["git_dirty"] is not False
        or source["git_head"] != code_head
        or binding["authorized_code_head"] != code_head
        or binding["config_sha256"] != config_sha256
        or config.sha256 != ORIGINAL_CONFIG_SHA256
        or binding["plan_sha256"] != AMENDED_PLAN_SHA256
        or binding["plan_commit"] != AMENDED_PLAN_COMMIT
        or binding["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or binding["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or binding["curation_attempt_corpus_path"] != ATTEMPT_CORPUS_PLANNING_PATH
        or binding["curation_attempt_corpus_file_sha256"] != ATTEMPT_CORPUS_FILE_SHA256
        or binding["curation_attempt_corpus_manifest_sha256"] != ATTEMPT_CORPUS_MANIFEST_SHA256
        or binding["curation_attempt_corpus_commit"] != ATTEMPT_CORPUS_COMMIT
        or binding["predecessor_curation_binding_sha256"] != PREDECESSOR_CURATION_BINDING_SHA256
        or binding["predecessor_curation_binding_commit"] != PREDECESSOR_CURATION_BINDING_COMMIT
        or binding["predecessor_curation_attestation_sha256"]
        != PREDECESSOR_CURATION_ATTESTATION_SHA256
        or binding["predecessor_curation_attestation_commit"]
        != PREDECESSOR_CURATION_ATTESTATION_COMMIT
        or binding["cumulative_source_ledger"] != ledger
        or ledger != verified_ledger
        or binding["corrected_discovery_artifact"]["sha256"] != sha256_file(discovery_path)[0]
        or attestation["binding_sha256"] != sha256_file(binding_path)[0]
        or attestation["code_head"] != code_head
        or attestation["plan_sha256"] != AMENDED_PLAN_SHA256
        or attestation["binding_path"] != PLANNING_BINDING_V8_PATH
        or attestation["remote_ref"] != "refs/heads/main"
        or attestation["repository_private"] is not True
        or sha256_file(predecessor_path)[0] != PREDECESSOR_CURATION_BINDING_SHA256
        or sha256_file(predecessor_attestation_path)[0] != PREDECESSOR_CURATION_ATTESTATION_SHA256
        or predecessor_attestation["binding_commit"] != PREDECESSOR_CURATION_BINDING_COMMIT
        or predecessor["schema_version"] != 4
        or predecessor["authorized_code_head"] != "fc3c0cd1dfadc373d2746cb0c980e8afdfbe0815"
    ):
        raise DiscoveryContractError("curation_binding_v5_identity_invalid")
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
        or len(discovery["requests"]) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
    ):
        raise DiscoveryContractError("curation_binding_v5_discovery_mismatch")
    verify_most_corpus_binding(
        root,
        root / MOST_BINDING_PATH,
        root / MOST_ATTESTATION_PATH,
        config_sha256=config_sha256,
        code_head=code_head,
        allow_descendant_code=True,
    )
    ibe_ledger = dict(ledger)
    ibe_corpus, _ = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=ibe_ledger,
    )
    if len(ibe_corpus["requests"]) != 128:
        raise DiscoveryContractError("curation_binding_v5_ibe_corpus_mismatch")
    return binding, attestation
