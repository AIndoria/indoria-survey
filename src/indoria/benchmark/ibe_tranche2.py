"""One-time Phase 03 IBE continuation for queue positions 128 through 383.

This module is intentionally tied to the reviewed tranche amendment and the
existing frozen campaign. It cannot refresh SBDB/MOST, re-query tranche one,
or inspect candidate-engine output.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from astropy.time import Time

from indoria.archive.irsa import parse_csv
from indoria.archive.observation_sets import iter_ordered_windows, observation_identity
from indoria.benchmark.discovery import (
    IBE_SEARCH_URL,
    DiscoveryContractError,
    _corrected_corpus_inputs,
    _ibe_archive_request_evidence,
    _median_midpoint_tai,
    _most_to_ibe_join,
    _round_robin_object_groups,
    _skipped_intervening,
    ibe_group_params,
)
from indoria.benchmark.discovery_client import (
    CampaignBudget,
    DiscoveryClient,
    DiscoveryRequestError,
)
from indoria.benchmark.exclusions import load_exposure_exclusions
from indoria.benchmark.schemas import seal_record, validate_record
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json

PLAN_SHA256 = "60f8a5c349629e1b5413254e3f3413afc4ec8614acec067ebc824baf7ecc895a"
PLAN_COMMIT = "9b1d4116a62412119121c7cf41097d831a16af24"
ORIGINAL_PLAN_SHA256 = "754439cb5fb184223b6f46d81883c63f0e591d8d7ed0d22840951d3765436869"
ORIGINAL_PLAN_COMMIT = "ebc0c1476c34451e4fb7464f9797bdaedb43a7ac"
CONFIG_SHA256 = "85e5dd7093f5adb2f22d211016dd20b0306bceb570f35cf142b6afa54aebce86"
PREVIOUS_DISCOVERY_SHA256 = "50ef18caab881fa3fde2886f2dd625b6f84d22fd4c78a3f3676ba6d5bd0ee6a7"
R6_INVENTORY_SHA256 = "51e023d5beee31d37184d9051392f5de4811217e0c21fa33b5454594699b587f"
POOL_FREEZE_SHA256 = "a9b896e30f5a292ae7c0e603955eac1703e2675b8f7e9199f8a2de922ab21ba1"
POOL_RECORD_SHA256 = "2ce7bc059ec7ed1b1cc0c658a329d0a882069cc11a361a12bf65000af512d785"
POOL_COMMITMENT_SHA256 = "d6cbe8e009c76d92fe64f083cc9ef38cf3e66cadda87460b04a8139e42f1faf0"
MOST_BINDING_SHA256 = "976e0707978ac7b9e83e7d96afc570ae92b1440d10cec577a0f89e87bac7cfe1"
MOST_ATTESTATION_SHA256 = "ffdbff4f224bf638f6a8c9c7db174e38a46104d10a6390bda86bc2be287a74e1"
IBE_COMMITMENT_SHA256 = "8b28627229b7e7a73789a82860efd9abc73a6416404f787bbb2a5e5a6e8240b6"
IBE_ATTESTATION_SHA256 = "689df8bee5a00122ef2bd10cae5515f47e0093386566caab157cd828fa549c79"
BASE_BUDGET_SHA256 = "e323e074a34c681b74650ed56910106d947669407b1b319374a98d09f5933007"
START_INDEX = 128
END_INDEX = 384
TOTAL_IBE_CAP = 384
MAX_NEW_IBE = 256

POOL_FREEZE_PATH = Path("data/derived/phase03-object-aware-v1/pool/object-pool-freeze.json")
POOL_RECORD_PATH = Path("data/derived/phase03-object-aware-v1/pool/benchmark-object-pool.json")
POOL_COMMITMENT_PATH = Path("data/derived/phase03-object-aware-v1/object-pool-commitment.json")
MOST_CORRECTED_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/corrected-most-parsed-discovery.json"
)
MOST_BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-binding.json"
)
MOST_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-attestation.json"
)
IBE_COMMITMENT_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/ibe-response-corpus-commitment.json"
)
IBE_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/ibe-response-corpus-attestation.json"
)
PREVIOUS_DISCOVERY_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/benchmark-discovery-corrected-offline-reparse-cli.json"
)
R6_INVENTORY_PATH = Path("runs/phase03/object-aware-v1/inventory-horizons-corrected-r6-v11.json")
BUDGET_PATH = Path("data/derived/phase03-object-aware-v1/campaign-budget.json")
BASE_BUDGET_PATH = Path("data/derived/phase03-object-aware-v1/campaign-budget-r6-v11.json")
BINDING_PATH = Path("data/derived/phase03-object-aware-v1/ibe-tranche2-execution-binding.json")
ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/ibe-tranche2-execution-attestation.json"
)
PLANNING_BINDING_PATH = "reports/evidence/phase03/ibe-tranche2-execution-binding.json"
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _artifact(root: Path, path: Path, kind: str) -> dict:
    digest, size = sha256_file(root / path)
    return {
        "path": path.as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": kind,
        "media_type": "application/json",
    }


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _seal_tranche2_record(value: dict) -> dict:
    record = dict(value)
    record["record_id"] = "sha256:" + _canonical_sha256(record)
    return record


def _valid_utc_timestamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == UTC.utcoffset(parsed)


def _load_json(root: Path, relative: Path) -> dict:
    path = root / relative
    if path.is_symlink():
        raise DiscoveryContractError("ibe_tranche2_symlink_rejected")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root)
    value = json.loads(resolved.read_text("utf-8"))
    if not isinstance(value, dict):
        raise DiscoveryContractError("ibe_tranche2_record_not_object")
    return value


def _resource_ledger(budget: dict) -> dict:
    logical = budget["logical_requests"]
    return {
        "logical_requests": dict(logical),
        "total_logical_requests": sum(logical.values()),
        "attempts": budget["attempts_charged"],
        "source_response_bytes": budget["response_bytes_charged"],
        "archive_product_attempts": budget["archive_product_attempts_charged"],
        "archive_product_bytes": budget["archive_product_bytes_charged"],
        "unique_exposure_pairs": len(budget["archive_product_pairs"]),
        "unique_product_identities": len(budget["archive_product_identities"]),
        "active_seconds": budget["active_seconds_charged"],
    }


def validate_frozen_pool_sampling_roles(pool: dict) -> dict:
    """Validate the frozen 48-bin + 16-NEO-supplement pool composition.

    NEO-supplement rows are intentionally selected in addition to (and outside
    of) the four primary H-bin strata, so they have only the
    ``neo_additional`` role. Requiring every selected object to carry an H-bin
    role would reject the approved pool rather than verify it.
    """
    objects = pool.get("objects") if isinstance(pool, dict) else None
    if not isinstance(objects, list) or len(objects) != 64:
        raise DiscoveryContractError("ibe_tranche2_frozen_pool_summary_mismatch")

    h_bins = {"H_lt_10", "H_10_14", "H_14_18", "H_18_22"}
    bin_counts: dict[str, int] = defaultdict(int)
    supplemental = 0
    selected_neos = 0
    for obj in objects:
        if not isinstance(obj, dict):
            raise DiscoveryContractError("ibe_tranche2_pool_sampling_roles_invalid")
        roles = obj.get("sampling_roles")
        if not isinstance(roles, list) or any(not isinstance(role, str) for role in roles):
            raise DiscoveryContractError("ibe_tranche2_pool_sampling_roles_invalid")
        primary_bins = [role for role in roles if role in h_bins]
        if len(primary_bins) == 1 and roles == primary_bins:
            bin_counts[primary_bins[0]] += 1
        elif roles == ["neo_additional"] and obj.get("neo") == "Y":
            supplemental += 1
        else:
            raise DiscoveryContractError("ibe_tranche2_pool_primary_h_bin_invalid")
        if obj.get("neo") == "Y":
            selected_neos += 1

    if (
        set(bin_counts) != h_bins
        or sorted(bin_counts.values()) != [12, 12, 12, 12]
        or supplemental != 16
        or selected_neos != 28
    ):
        raise DiscoveryContractError("ibe_tranche2_frozen_pool_hbin_mismatch")
    return {
        "primary_h_bin_counts": dict(sorted(bin_counts.items())),
        "neo_supplement_count": supplemental,
        "selected_neo_count": selected_neos,
    }


def build_ibe_tranche2_binding(root: Path, *, plan_commit: str = PLAN_COMMIT) -> dict:
    """Build the private pre-request binding after a clean code commit."""
    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False or not isinstance(source.get("git_head"), str):
        raise DiscoveryContractError("ibe_tranche2_binding_requires_clean_code")
    if plan_commit != PLAN_COMMIT:
        raise DiscoveryContractError("ibe_tranche2_plan_commit_mismatch")
    from indoria.benchmark.config import load_config

    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != CONFIG_SHA256:
        raise DiscoveryContractError("ibe_tranche2_frozen_config_mismatch")
    budget_path = root / BUDGET_PATH
    snapshot_path = root / BASE_BUDGET_PATH
    if (
        sha256_file(snapshot_path)[0] != BASE_BUDGET_SHA256
        or sha256_file(budget_path)[0] != BASE_BUDGET_SHA256
    ):
        raise DiscoveryContractError("ibe_tranche2_budget_baseline_mismatch")
    budget = _load_json(root, BUDGET_PATH)
    logical = budget.get("logical_requests", {})
    if (
        logical != {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128, "horizons": 10}
        or budget.get("attempts_charged") != 268
        or budget.get("response_bytes_charged") != 12367449
        or budget.get("archive_product_attempts_charged") != 35
        or budget.get("archive_product_bytes_charged") != 568129120
        or len(budget.get("archive_product_pairs", [])) != 11
        or len(budget.get("archive_product_identities", [])) != 19
    ):
        raise DiscoveryContractError("ibe_tranche2_resource_baseline_mismatch")
    required = {
        "pool_freeze": (POOL_FREEZE_PATH, POOL_FREEZE_SHA256),
        "pool_record": (POOL_RECORD_PATH, POOL_RECORD_SHA256),
        "pool_commitment": (POOL_COMMITMENT_PATH, POOL_COMMITMENT_SHA256),
        "most_source_corpus": (MOST_CORRECTED_PATH, None),
        "most_binding": (MOST_BINDING_PATH, MOST_BINDING_SHA256),
        "most_attestation": (MOST_ATTESTATION_PATH, MOST_ATTESTATION_SHA256),
        "ibe_commitment": (IBE_COMMITMENT_PATH, IBE_COMMITMENT_SHA256),
        "ibe_attestation": (IBE_ATTESTATION_PATH, IBE_ATTESTATION_SHA256),
        "previous_discovery": (PREVIOUS_DISCOVERY_PATH, PREVIOUS_DISCOVERY_SHA256),
        "r6_inventory": (R6_INVENTORY_PATH, R6_INVENTORY_SHA256),
        "budget": (BUDGET_PATH, BASE_BUDGET_SHA256),
    }
    artifacts = {}
    for name, (path, expected) in required.items():
        digest, size = sha256_file(root / path)
        if expected is not None and digest != expected:
            raise DiscoveryContractError(f"ibe_tranche2_{name}_digest_mismatch")
        artifacts[name] = {
            "path": path.as_posix(),
            "sha256": digest,
            "size_bytes": size,
        }
    ibe_commitment = _load_json(root, IBE_COMMITMENT_PATH)
    artifacts["ibe_commitment"]["manifest_sha256"] = ibe_commitment.get("canonical_manifest_sha256")
    record = _seal_tranche2_record(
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
            "authorized_code_head": source["git_head"],
            "code_dirty": False,
            "config_sha256": config.sha256,
            "frozen_scientific_config_sha256": config.sha256,
            "pool_scientific_sha256": "130268cbef067d0862fc9a21e7c42ec186b2bfd2a3d718566579c50d0fc129ea",
            "parents": artifacts,
            "cumulative_resource_baseline": _resource_ledger(budget),
            "authorized_ibe_queue": {
                "start_index_inclusive": START_INDEX,
                "end_index_exclusive": END_INDEX,
                "max_new_logical_requests": MAX_NEW_IBE,
                "cumulative_ibe_total_cap": TOTAL_IBE_CAP,
                "prior_ibe_requests": 128,
                "prohibited_indices": [0, START_INDEX],
                "first_forbidden_index": END_INDEX,
            },
            "no_new_sbdb_or_most_requests": True,
            "no_prior_ibe_repeat": True,
            "no_pool_or_group_substitution": True,
            "r6_eligible_rows_preserved": 2,
            "reason": "reviewer_authorized_single_ibe_continuation_tranche",
        }
    )
    validate_ibe_tranche2_binding(record)
    return record


def validate_ibe_tranche2_binding(value: dict) -> dict:
    required = {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "campaign_id",
        "status",
        "plan_sha256",
        "plan_commit",
        "original_plan_sha256",
        "original_plan_commit",
        "authorized_code_head",
        "code_dirty",
        "config_sha256",
        "frozen_scientific_config_sha256",
        "pool_scientific_sha256",
        "parents",
        "cumulative_resource_baseline",
        "authorized_ibe_queue",
        "no_new_sbdb_or_most_requests",
        "no_prior_ibe_repeat",
        "no_pool_or_group_substitution",
        "r6_eligible_rows_preserved",
        "reason",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value["schema_name"] != "phase03_ibe_tranche2_execution_binding"
        or value["schema_version"] != 1
        or not _valid_utc_timestamp(value["created_at_utc"])
        or value["campaign_id"] != "phase03-object-aware-v1"
        or value["status"] != "success"
        or value["plan_sha256"] != PLAN_SHA256
        or value["plan_commit"] != PLAN_COMMIT
        or value["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or value["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or value["code_dirty"] is not False
        or not isinstance(value["authorized_code_head"], str)
        or not re.fullmatch(r"[0-9a-f]{40,64}", value["authorized_code_head"])
        or value["config_sha256"] != CONFIG_SHA256
        or value["frozen_scientific_config_sha256"] != CONFIG_SHA256
        or value["pool_scientific_sha256"]
        != "130268cbef067d0862fc9a21e7c42ec186b2bfd2a3d718566579c50d0fc129ea"
        or value["authorized_ibe_queue"]
        != {
            "start_index_inclusive": 128,
            "end_index_exclusive": 384,
            "max_new_logical_requests": 256,
            "cumulative_ibe_total_cap": 384,
            "prior_ibe_requests": 128,
            "prohibited_indices": [0, 128],
            "first_forbidden_index": 384,
        }
        or value["no_new_sbdb_or_most_requests"] is not True
        or value["no_prior_ibe_repeat"] is not True
        or value["no_pool_or_group_substitution"] is not True
        or value["r6_eligible_rows_preserved"] != 2
        or not isinstance(value["parents"], dict)
        or not isinstance(value["cumulative_resource_baseline"], dict)
    ):
        raise DiscoveryContractError("ibe_tranche2_binding_schema_invalid")
    identity_body = dict(value)
    identity = identity_body.pop("record_id")
    if identity != "sha256:" + _canonical_sha256(identity_body):
        raise DiscoveryContractError("ibe_tranche2_binding_record_identity_invalid")
    expected_parent_names = {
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
    }
    if set(value["parents"]) != expected_parent_names:
        raise DiscoveryContractError("ibe_tranche2_binding_parent_set_invalid")
    for name, parent in value["parents"].items():
        required_parent_fields = {"path", "sha256", "size_bytes"}
        if name == "ibe_commitment":
            required_parent_fields.add("manifest_sha256")
        if (
            not isinstance(parent, dict)
            or set(parent) != required_parent_fields
            or not isinstance(parent.get("path"), str)
            or not parent["path"]
            or not isinstance(parent.get("sha256"), str)
            or not HASH_RE.fullmatch(parent["sha256"])
            or type(parent.get("size_bytes")) is not int
            or parent["size_bytes"] <= 0
            or (
                name == "ibe_commitment"
                and (
                    not isinstance(parent.get("manifest_sha256"), str)
                    or not HASH_RE.fullmatch(parent["manifest_sha256"])
                )
            )
        ):
            raise DiscoveryContractError("ibe_tranche2_binding_parent_invalid")
    ledger = value["cumulative_resource_baseline"]
    expected_ledger_fields = {
        "logical_requests",
        "total_logical_requests",
        "attempts",
        "source_response_bytes",
        "archive_product_attempts",
        "archive_product_bytes",
        "unique_exposure_pairs",
        "unique_product_identities",
        "active_seconds",
    }
    if (
        set(ledger) != expected_ledger_fields
        or ledger.get("logical_requests")
        != {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128, "horizons": 10}
        or ledger.get("total_logical_requests") != 268
        or ledger.get("attempts") != 268
        or ledger.get("source_response_bytes") != 12367449
        or ledger.get("archive_product_attempts") != 35
        or ledger.get("archive_product_bytes") != 568129120
        or ledger.get("unique_exposure_pairs") != 11
        or ledger.get("unique_product_identities") != 19
        or type(ledger.get("active_seconds")) not in (int, float)
        or not math.isfinite(ledger.get("active_seconds", math.nan))
        or ledger["active_seconds"] < 0
    ):
        raise DiscoveryContractError("ibe_tranche2_binding_resource_baseline_invalid")
    return value


def validate_ibe_tranche2_attestation(binding: dict, attestation: dict) -> dict:
    required = {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "campaign_id",
        "status",
        "binding_sha256",
        "binding_path",
        "binding_commit",
        "code_head",
        "plan_sha256",
        "remote_ref",
        "remote_head",
        "binding_commit_is_ancestor",
        "repository_private",
    }
    if (
        not isinstance(attestation, dict)
        or set(attestation) != required
        or attestation["schema_name"] != "phase03_ibe_tranche2_execution_attestation"
        or attestation["schema_version"] != 1
        or not _valid_utc_timestamp(attestation["created_at_utc"])
        or attestation["campaign_id"] != "phase03-object-aware-v1"
        or attestation["status"] != "verified_pushed"
        or attestation["binding_path"] != PLANNING_BINDING_PATH
        or attestation["code_head"] != binding["authorized_code_head"]
        or attestation["plan_sha256"] != PLAN_SHA256
        or attestation["remote_ref"] != "refs/heads/main"
        or attestation["remote_head"] != attestation["binding_commit"]
        or not isinstance(attestation["binding_commit"], str)
        or not re.fullmatch(r"[0-9a-f]{40,64}", attestation["binding_commit"])
        or attestation["binding_commit_is_ancestor"] is not True
        or attestation["repository_private"] is not True
    ):
        raise DiscoveryContractError("ibe_tranche2_push_attestation_invalid")
    identity_body = dict(attestation)
    identity = identity_body.pop("record_id")
    if identity != "sha256:" + _canonical_sha256(identity_body):
        raise DiscoveryContractError("ibe_tranche2_push_attestation_identity_invalid")
    return attestation


def install_ibe_tranche2_attestation(
    root: Path,
    planning_binding_path: Path,
    *,
    binding_commit: str,
) -> dict:
    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False or source.get("git_head") is None:
        raise DiscoveryContractError("ibe_tranche2_attestation_requires_clean_code")
    planning_binding_path = planning_binding_path.resolve(strict=True)
    binding = json.loads(planning_binding_path.read_text("utf-8"))
    validate_ibe_tranche2_binding(binding)
    if binding["authorized_code_head"] != source["git_head"]:
        raise DiscoveryContractError("ibe_tranche2_attestation_code_head_mismatch")
    binding_digest = sha256_file(planning_binding_path)[0]
    local_binding = root / BINDING_PATH
    local_binding.parent.mkdir(parents=True, exist_ok=True)
    if local_binding.exists() and sha256_file(local_binding)[0] != binding_digest:
        raise DiscoveryContractError("ibe_tranche2_local_binding_conflict")
    if not local_binding.exists():
        atomic_json(local_binding, binding)
    attestation = _seal_tranche2_record(
        {
            "schema_name": "phase03_ibe_tranche2_execution_attestation",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "verified_pushed",
            "binding_sha256": binding_digest,
            "binding_path": PLANNING_BINDING_PATH,
            "binding_commit": binding_commit,
            "code_head": source["git_head"],
            "plan_sha256": PLAN_SHA256,
            "remote_ref": "refs/heads/main",
            "remote_head": binding_commit,
            "binding_commit_is_ancestor": True,
            "repository_private": True,
        }
    )
    validate_ibe_tranche2_attestation(binding, attestation)
    local_attestation = root / ATTESTATION_PATH
    if local_attestation.exists():
        if (
            local_attestation.read_bytes()
            != (json.dumps(attestation, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ):
            raise DiscoveryContractError("ibe_tranche2_local_attestation_conflict")
    else:
        atomic_json(local_attestation, attestation)
    return {
        "binding_path": local_binding.relative_to(root).as_posix(),
        "binding_sha256": binding_digest,
        "attestation_path": local_attestation.relative_to(root).as_posix(),
        "attestation_sha256": sha256_file(local_attestation)[0],
    }


def _round_robin_groups(pool: dict, hits: list[dict]) -> tuple[list, dict, list]:
    deduplicated = {}
    for hit in hits:
        key = (
            hit["object_number"],
            hit["pid"],
            hit["filefracday"],
            hit["field"],
            hit["ccdid"],
            hit["qid"],
            hit["filtercode"],
            hit["hit_time_utc"],
        )
        deduplicated[key] = hit
    grouped_hits: dict[int, dict] = defaultdict(dict)
    for hit in deduplicated.values():
        group = (
            hit["field"],
            hit["ccdid"],
            hit["qid"],
            hit["filtercode"],
            hit["utc_night"],
        )
        grouped_hits[hit["object_number"]].setdefault(
            group,
            {"object_number": hit["object_number"], "physical_group": group, "hits": []},
        )["hits"].append(hit)
    per_object = _round_robin_object_groups(pool["objects"], grouped_hits)
    unique_groups = []
    parents: dict[tuple, list[dict]] = defaultdict(list)
    for item in per_object:
        group = item["physical_group"]
        parents[group].append(item)
        if group not in unique_groups:
            unique_groups.append(group)
    return unique_groups, parents, list(deduplicated.values())


def run_ibe_tranche2_discovery(
    root: Path,
    config,
    *,
    output_path: Path,
    transport=None,
) -> dict:
    """Query only queue indices 128..383 and write a cumulative discovery record."""
    root = root.resolve()
    source = source_identity(root)
    if (
        config.curation_mode != "object_aware_v1"
        or config.sha256 != CONFIG_SHA256
        or source.get("git_dirty") is not False
    ):
        raise DiscoveryContractError("ibe_tranche2_requires_frozen_clean_config")
    binding = _load_json(root, BINDING_PATH)
    attestation = _load_json(root, ATTESTATION_PATH)
    validate_ibe_tranche2_binding(binding)
    validate_ibe_tranche2_attestation(binding, attestation)
    binding_digest = sha256_file(root / BINDING_PATH)[0]
    if (
        source["git_head"] != binding["authorized_code_head"]
        or attestation["binding_sha256"] != binding_digest
        or attestation["remote_head"] != attestation["binding_commit"]
    ):
        raise DiscoveryContractError("ibe_tranche2_current_code_or_binding_mismatch")

    freeze = validate_record(_load_json(root, POOL_FREEZE_PATH), "object_pool_freeze")
    pool = validate_record(_load_json(root, POOL_RECORD_PATH), "benchmark_object_pool")
    validate_record(_load_json(root, POOL_COMMITMENT_PATH), "phase03_commitment")
    prior = validate_record(_load_json(root, PREVIOUS_DISCOVERY_PATH), "benchmark_discovery")
    r6 = validate_record(_load_json(root, R6_INVENTORY_PATH), "benchmark_inventory")
    old_budget = _load_json(root, BASE_BUDGET_PATH)
    current_budget = _load_json(root, BUDGET_PATH)
    expected_parent_paths = {
        "pool_freeze": POOL_FREEZE_PATH,
        "pool_record": POOL_RECORD_PATH,
        "pool_commitment": POOL_COMMITMENT_PATH,
        "most_source_corpus": MOST_CORRECTED_PATH,
        "most_binding": MOST_BINDING_PATH,
        "most_attestation": MOST_ATTESTATION_PATH,
        "ibe_commitment": IBE_COMMITMENT_PATH,
        "ibe_attestation": IBE_ATTESTATION_PATH,
        "previous_discovery": PREVIOUS_DISCOVERY_PATH,
        "r6_inventory": R6_INVENTORY_PATH,
        "budget": BUDGET_PATH,
    }
    for parent_name, parent in binding["parents"].items():
        if Path(parent["path"]) != expected_parent_paths[parent_name]:
            raise DiscoveryContractError(f"ibe_tranche2_binding_parent_path_mismatch:{parent_name}")
        parent_path = (
            _load_json(root, Path(parent["path"])) if parent["path"].endswith(".json") else None
        )
        resolved = (root / parent["path"]).resolve(strict=True)
        resolved.relative_to(root)
        if sha256_file(resolved) != (parent["sha256"], parent["size_bytes"]):
            raise DiscoveryContractError(
                f"ibe_tranche2_binding_parent_digest_mismatch:{parent_name}"
            )
        if parent_name == "ibe_commitment" and (
            parent_path is None
            or parent_path.get("canonical_manifest_sha256") != parent["manifest_sha256"]
        ):
            raise DiscoveryContractError("ibe_tranche2_binding_ibe_manifest_mismatch")
    if (
        sha256_file(root / POOL_FREEZE_PATH)[0] != POOL_FREEZE_SHA256
        or sha256_file(root / POOL_RECORD_PATH)[0] != POOL_RECORD_SHA256
        or sha256_file(root / POOL_COMMITMENT_PATH)[0] != POOL_COMMITMENT_SHA256
        or sha256_file(root / PREVIOUS_DISCOVERY_PATH)[0] != PREVIOUS_DISCOVERY_SHA256
        or sha256_file(root / R6_INVENTORY_PATH)[0] != R6_INVENTORY_SHA256
        or sha256_file(root / BASE_BUDGET_PATH)[0] != BASE_BUDGET_SHA256
        or sha256_file(root / BUDGET_PATH)[0] != BASE_BUDGET_SHA256
        or binding["parents"]["previous_discovery"]["sha256"] != PREVIOUS_DISCOVERY_SHA256
        or binding["parents"]["r6_inventory"]["sha256"] != R6_INVENTORY_SHA256
        or binding["parents"]["budget"]["sha256"] != BASE_BUDGET_SHA256
        or binding["parents"]["pool_freeze"]["sha256"] != POOL_FREEZE_SHA256
        or binding["parents"]["pool_record"]["sha256"] != POOL_RECORD_SHA256
        or binding["parents"]["pool_commitment"]["sha256"] != POOL_COMMITMENT_SHA256
        or binding["parents"]["most_binding"]["sha256"] != MOST_BINDING_SHA256
        or binding["parents"]["most_attestation"]["sha256"] != MOST_ATTESTATION_SHA256
        or binding["parents"]["ibe_commitment"]["sha256"] != IBE_COMMITMENT_SHA256
        or binding["parents"]["ibe_attestation"]["sha256"] != IBE_ATTESTATION_SHA256
        or prior["schema_version"] != 3
        or prior["status"] != "success"
        or prior["inventory_complete"] is not True
        or prior["plan_sha256"] != ORIGINAL_PLAN_SHA256
        or prior["config_sha256"] != CONFIG_SHA256
        or len(prior["groups"]) != 5054
        or len(prior["proposals"]) != 5060
        or r6["schema_version"] != 3
        or r6["status"] != "incomplete"
        or len(r6["truth_records"]) != 2
        or r6["selection_policy"]["horizons_proposals_considered"] != 5
        or current_budget != old_budget
        or current_budget["logical_requests"]
        != {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128, "horizons": 10}
        or current_budget["attempts_charged"] != 268
        or current_budget["response_bytes_charged"] != 12367449
        or current_budget["archive_product_attempts_charged"] != 35
        or current_budget["archive_product_bytes_charged"] != 568129120
        or len(current_budget["archive_product_pairs"]) != 11
        or len(current_budget["archive_product_identities"]) != 19
    ):
        raise DiscoveryContractError("ibe_tranche2_parent_or_budget_identity_mismatch")
    if (
        len(pool["objects"]) != 64
        or freeze["selected_object_count"] != 64
        or freeze["selected_neo_count"] != 28
    ):
        raise DiscoveryContractError("ibe_tranche2_frozen_pool_summary_mismatch")
    validate_frozen_pool_sampling_roles(pool)

    # Verify retained MOST and IBE source evidence before requests. This replays
    # local bytes only and does not touch the network.
    from indoria.benchmark.corpus_binding import verify_most_corpus_binding
    from indoria.benchmark.ibe_corpus import verify_ibe_response_corpus

    most_binding_path = root / MOST_BINDING_PATH
    most_attestation_path = root / MOST_ATTESTATION_PATH
    most_binding, _most_attestation, corrected_corpus = verify_most_corpus_binding(
        root,
        most_binding_path,
        most_attestation_path,
        config_sha256=config.sha256,
        code_head=source["git_head"],
        allow_descendant_code=True,
    )
    if (
        sha256_file(root / MOST_CORRECTED_PATH)[0]
        != binding["parents"]["most_source_corpus"]["sha256"]
        or most_binding["corrected_discovery_artifact"]["sha256"]
        != binding["parents"]["most_source_corpus"]["sha256"]
    ):
        raise DiscoveryContractError("ibe_tranche2_most_parent_mismatch")
    cumulative_ledger = {
        "sbdb_requests": 2,
        "most_requests": 128,
        "most_table_requests": 0,
        "ibe_requests": 128,
        "horizons_requests": 10,
        "total_logical_requests": 268,
        "attempts": 268,
        "response_bytes": 12367449,
        "active_seconds": current_budget["active_seconds_charged"],
        "archive_products": 11,
        "archive_product_bytes": 568129120,
    }
    ibe_corpus, _ibe_attestation = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=current_budget,
        later_campaign_ledger=cumulative_ledger,
    )
    if (
        ibe_corpus["canonical_manifest_sha256"]
        != binding["parents"]["ibe_commitment"]["manifest_sha256"]
    ):
        raise DiscoveryContractError("ibe_tranche2_prior_ibe_corpus_mismatch")

    hits, _most_statuses = _corrected_corpus_inputs(pool["objects"], corrected_corpus)
    unique_groups, group_parents, _dedup_hits = _round_robin_groups(pool, hits)
    if len(unique_groups) != 5054:
        raise DiscoveryContractError("ibe_tranche2_retained_queue_length_mismatch")
    if any(
        tuple(prior["groups"][index]["group"]) != tuple(unique_groups[index])
        or prior["groups"][index]["queue_index"] != index
        for index in range(5054)
    ):
        raise DiscoveryContractError("ibe_tranche2_retained_queue_identity_mismatch")
    if any(prior["groups"][index]["status"] != "complete" for index in range(128)):
        raise DiscoveryContractError("ibe_tranche2_first_tranche_not_complete")
    prior_selected = [
        proposal
        for proposal in prior["proposals"]
        if proposal.get("proposal_status") == "selected_for_horizons_screen"
        and proposal.get("status") == "proposal"
    ]
    if len(prior_selected) != 5:
        raise DiscoveryContractError("ibe_tranche2_first_tranche_proposal_count_mismatch")

    output_path = output_path.resolve()
    output_path.relative_to(root)
    if output_path.exists():
        raise DiscoveryContractError("ibe_tranche2_output_already_exists")
    budget = CampaignBudget(root, config, ibe_tranche2_authorized=True)
    client = DiscoveryClient(root, config, transport=transport, budget=budget)
    try:
        pool_rank = {item["number"]: item["hash_rank"] for item in pool["objects"]}
        prior_by_object_group = {
            (item.get("object_number"), tuple(item.get("physical_group", []))): item
            for item in prior["proposals"]
        }
        if len(prior_by_object_group) != len(prior["proposals"]):
            raise DiscoveryContractError("ibe_tranche2_prior_proposal_identity_duplicate")
        expected_object_groups = {
            (parent["object_number"], tuple(group))
            for group, parents in group_parents.items()
            for parent in parents
        }
        if set(prior_by_object_group) != expected_object_groups:
            raise DiscoveryContractError("ibe_tranche2_prior_proposal_domain_mismatch")
        request_keys_prior = {item.get("request_key") for item in prior["requests"]}
        expected_previous_group_keys = set()
        for group in unique_groups[:START_INDEX]:
            key = hashlib.sha256(
                json.dumps(
                    [IBE_SEARCH_URL, ibe_group_params(group)], separators=(",", ":")
                ).encode()
            ).hexdigest()
            expected_previous_group_keys.add(key)
        if not expected_previous_group_keys.issubset(request_keys_prior):
            raise DiscoveryContractError("ibe_tranche2_prior_request_lineage_incomplete")

        group_records = [dict(item) for item in prior["groups"]]
        new_proposals: dict[tuple[int, tuple], dict] = {}
        new_request_evidence = []
        stop_reason = None
        completed_groups = 0
        failed_groups = 0
        issued_requests = 0
        target_groups = unique_groups[START_INDEX:END_INDEX]
        excluded_exposures, _exclusion_artifact = load_exposure_exclusions(root, config)
        for queue_index, group in enumerate(target_groups, start=START_INDEX):
            params = ibe_group_params(group)
            request_key = hashlib.sha256(
                json.dumps(
                    [IBE_SEARCH_URL, params], ensure_ascii=False, separators=(",", ":")
                ).encode()
            ).hexdigest()
            if request_key in request_keys_prior or request_key in budget.state["requests"]:
                raise DiscoveryContractError("ibe_tranche2_would_repeat_prior_ibe_request")
            group_row = {
                "group": list(group),
                "queue_index": queue_index,
                "object_numbers": sorted(
                    (item["object_number"] for item in group_parents[group]),
                    key=lambda number: pool_rank[number],
                ),
                "status": "pending",
                "hit_count": sum(len(item["hits"]) for item in group_parents[group]),
                "tranche": "tranche2",
            }
            request_before = len(client.evidence)
            requests_before = budget.state["logical_requests"]["ibe"]
            try:
                budget.ensure_active()
                response_path, evidence = client.get(IBE_SEARCH_URL, params)
                if evidence.get("cache_hit") is True:
                    raise DiscoveryContractError("ibe_tranche2_new_group_unexpected_cache_hit")
                body = response_path.read_bytes()
                exposures = parse_csv(body)
                if len(exposures) >= config.raw["discovery"]["max_rows_per_response"]:
                    raise DiscoveryContractError("ibe_tranche2_group_row_limit_or_overflow")
                rows = [exposure.row for exposure in exposures]
                for row in rows:
                    row_group = (
                        int(row["field"]),
                        int(row["ccdid"]),
                        int(row["qid"]),
                        row["filtercode"],
                        Time(float(row["obsjd"]), format="jd", scale="utc")
                        .to_datetime(timezone=UTC)
                        .date()
                        .isoformat(),
                    )
                    if row_group != group:
                        raise DiscoveryContractError("ibe_tranche2_out_of_group_metadata_row")
                query_artifact = artifact_record(
                    response_path,
                    root,
                    kind="metadata_csv",
                    media_type="text/csv",
                    source_service="irsa_ztf",
                    request_url=IBE_SEARCH_URL,
                    request_params=dict(params),
                    retrieved_at_utc=evidence["retrieved_at_utc"],
                    request_evidence=_ibe_archive_request_evidence(evidence, params),
                )
                rows_by_pid: dict[tuple, list] = defaultdict(list)
                rows_by_fracday: dict[tuple, list] = defaultdict(list)
                for row in rows:
                    rows_by_pid[
                        (
                            int(row["pid"]),
                            int(row["field"]),
                            int(row["ccdid"]),
                            int(row["qid"]),
                            row["filtercode"],
                        )
                    ].append(row)
                    rows_by_fracday[
                        (
                            row["filefracday"],
                            int(row["field"]),
                            int(row["ccdid"]),
                            int(row["qid"]),
                            row["filtercode"],
                        )
                    ].append(row)
                for parent in group_parents[group]:
                    matches = []
                    failures = []
                    for hit in parent["hits"]:
                        try:
                            ibe_row = _most_to_ibe_join(hit, rows_by_pid, rows_by_fracday)
                            matches.append(
                                {
                                    "hit": hit,
                                    "product_identity": list(observation_identity(ibe_row)),
                                }
                            )
                        except DiscoveryContractError as error:
                            failures.append({"hit": hit, "reason": str(error)})
                    parent["matched_hits"] = matches
                    parent["join_failures"] = failures
                best_by_object = {
                    parent["object_number"]: {
                        "hit_times_tai": [
                            float(Time(item["hit"]["hit_time_utc"], scale="utc").tai.jd)
                            for item in parent["matched_hits"]
                        ],
                        "best": None,
                    }
                    for parent in group_parents[group]
                    if parent.get("matched_hits")
                }
                window_count = 0
                if best_by_object:
                    for accepted_order, window in enumerate(iter_ordered_windows(rows)):
                        window_count += 1
                        if window_count % 1000 == 0:
                            budget.ensure_active()
                        center = _median_midpoint_tai(window)
                        product_tuple = [list(observation_identity(row)) for row in window]
                        tie_tuple = tuple(
                            tuple(str(value) for value in row) for row in product_tuple
                        )
                        start_utc = (
                            Time(float(window[0]["obsjd"]), format="jd", scale="utc")
                            .to_datetime(timezone=UTC)
                            .isoformat()
                            .replace("+00:00", "Z")
                        )
                        for proposal_state in best_by_object.values():
                            distance = min(
                                abs(center - hit_time) * 1440.0
                                for hit_time in proposal_state["hit_times_tai"]
                            )
                            rank = (distance, accepted_order, tie_tuple)
                            if (
                                proposal_state["best"] is None
                                or rank < proposal_state["best"]["rank"]
                            ):
                                proposal_state["best"] = {
                                    "rank": rank,
                                    "window": window,
                                    "accepted_order": accepted_order,
                                    "distance_minutes": distance,
                                    "product_tuple": product_tuple,
                                    "window_start_utc": start_utc,
                                }
                for parent in group_parents[group]:
                    state = best_by_object.get(parent["object_number"])
                    best = None if state is None else state["best"]
                    row = {
                        "object_number": parent["object_number"],
                        "pool_hash_rank": pool_rank[parent["object_number"]],
                        "physical_group": list(group),
                        "queue_index": queue_index,
                        "most_hits": parent["hits"],
                        "most_ibe_joined_hits": parent.get("matched_hits", []),
                        "join_failures": parent.get("join_failures", []),
                        "cadence_window_count": window_count,
                        "status": "proposal"
                        if best is not None
                        else (
                            "no_cadence_window"
                            if parent.get("matched_hits")
                            else "no_exact_ibe_join"
                        ),
                        "tranche_origin": "tranche2",
                    }
                    if best is not None:
                        product_tuple = best["product_tuple"]
                        window_id = hashlib.sha256(
                            json.dumps(
                                product_tuple, sort_keys=True, separators=(",", ":")
                            ).encode()
                        ).hexdigest()[:24]
                        row.update(
                            {
                                "window_id": window_id,
                                "product_tuple": product_tuple,
                                "window_start_utc": best["window_start_utc"],
                                "ordered_rows": best["window"],
                                "ordering_distance_minutes": best["distance_minutes"],
                                "selected_accepted_order": best["accepted_order"],
                                "skipped_intervening": _skipped_intervening(best["window"], rows),
                                "metadata_artifact": {
                                    "path": query_artifact["relative_path"],
                                    "sha256": query_artifact["sha256"],
                                    "size_bytes": query_artifact["size_bytes"],
                                    "kind": "metadata_csv",
                                    "media_type": "text/csv",
                                },
                                "previous_exposure_overlaps": [
                                    identity
                                    for identity in product_tuple
                                    if tuple(str(value) for value in identity) in excluded_exposures
                                ],
                            }
                        )
                    else:
                        row["ordered_rows"] = []
                    new_proposals[(parent["object_number"], group)] = row
                group_row.update(
                    {
                        "status": "complete",
                        "ibe_request": evidence,
                        "metadata_artifact": {
                            "path": query_artifact["relative_path"],
                            "sha256": query_artifact["sha256"],
                            "size_bytes": query_artifact["size_bytes"],
                            "kind": "metadata_csv",
                            "media_type": "text/csv",
                        },
                        "metadata_record": query_artifact,
                        "row_count": len(rows),
                        "row_identities": [list(observation_identity(row)) for row in rows],
                    }
                )
                group_records[queue_index] = group_row
                completed_groups += 1
            except Exception as error:  # noqa: BLE001 - preserve every bounded terminal group outcome.
                # A terminal transport or parsing failure still consumes this
                # exact queue position. Count it only when the client reserved
                # the logical request in the cumulative ledger.
                failed_groups += 1
                group_row.update(
                    {
                        "status": "failed",
                        "failure": {"type": type(error).__name__, "reason": str(error)[:400]},
                        "request_evidence": client.evidence[request_before:],
                    }
                )
                group_records[queue_index] = group_row
                for parent in group_parents[group]:
                    new_proposals[(parent["object_number"], group)] = {
                        "object_number": parent["object_number"],
                        "pool_hash_rank": pool_rank[parent["object_number"]],
                        "physical_group": list(group),
                        "queue_index": queue_index,
                        "status": "ibe_group_failed",
                        "tranche_origin": "tranche2",
                        "failure": {"type": type(error).__name__, "reason": str(error)[:400]},
                    }
                if isinstance(error, DiscoveryContractError) or not isinstance(
                    error, (DiscoveryRequestError, OSError, ValueError)
                ):
                    stop_reason = f"source_contract_or_unexpected_failure:{type(error).__name__}"
                if budget.active_remaining <= 0 or budget.bytes_remaining <= 0:
                    stop_reason = "cumulative_source_time_or_byte_cap"
            finally:
                new_request_evidence.extend(client.evidence[request_before:])
                issued_requests += budget.state["logical_requests"]["ibe"] - requests_before
            if stop_reason is not None:
                break
            if budget.active_remaining <= 0 or budget.bytes_remaining <= 0:
                stop_reason = "cumulative_source_time_or_byte_cap"
                break
        # Preserve all unattempted tranche positions explicitly if a hard
        # cumulative resource cap stopped the serial queue.
        attempted_indices = {
            index
            for index in range(START_INDEX, END_INDEX)
            if group_records[index].get("tranche") == "tranche2"
        }
        for index in range(START_INDEX, END_INDEX):
            if index not in attempted_indices:
                group = unique_groups[index]
                group_records[index] = {
                    "group": list(group),
                    "queue_index": index,
                    "object_numbers": sorted(
                        (item["object_number"] for item in group_parents[group]),
                        key=lambda n: pool_rank[n],
                    ),
                    "status": "not_queried_after_cumulative_resource_stop",
                    "tranche": "tranche2",
                    "hit_count": sum(len(item["hits"]) for item in group_parents[group]),
                    "stop_reason": stop_reason or "tranche_interrupted",
                }
        for index in range(END_INDEX, len(unique_groups)):
            prior_group = group_records[index]
            if prior_group.get("status") != "complete":
                prior_group["status"] = "not_queried_after_authorized_tranche2_boundary"
                prior_group["tranche"] = "not_authorized"
        proposals = []
        selected_count = len(prior_selected)
        new_screen_count = 0
        for queue_item in _round_robin_object_groups(pool["objects"], group_parents):
            group = tuple(queue_item["physical_group"])
            obj = queue_item["object_number"]
            queue_index = unique_groups.index(group)
            proposal = dict(prior_by_object_group[(obj, group)])
            if START_INDEX <= queue_index < END_INDEX:
                proposal = dict(
                    new_proposals.get(
                        (obj, group),
                        {
                            "object_number": obj,
                            "pool_hash_rank": pool_rank[obj],
                            "physical_group": list(group),
                            "queue_index": queue_index,
                            "status": "not_queried_after_cumulative_resource_stop",
                            "tranche_origin": "tranche2",
                        },
                    )
                )
            proposal["proposal_index"] = len(proposals)
            proposal["queue_index"] = queue_index
            if queue_index < START_INDEX:
                proposal["tranche_origin"] = "tranche1"
                proposal["already_screened_tranche1"] = (
                    proposal.get("proposal_status") == "selected_for_horizons_screen"
                )
                if proposal["already_screened_tranche1"]:
                    proposal["proposal_status"] = "already_screened_tranche1"
            elif START_INDEX <= queue_index < END_INDEX:
                proposal["tranche_origin"] = "tranche2"
                if proposal.get("status") == "proposal":
                    if selected_count < int(config.raw["discovery"]["max_object_window_proposals"]):
                        proposal["proposal_status"] = "selected_for_horizons_screen"
                        selected_count += 1
                        new_screen_count += 1
                    else:
                        proposal["proposal_status"] = "not_examined_proposal_cap"
                else:
                    proposal["proposal_status"] = proposal.get("status")
            else:
                proposal["tranche_origin"] = "not_authorized"
                if proposal.get("status") == "not_processed_due_to_group_cap":
                    proposal["status"] = "not_queried_after_authorized_tranche2_boundary"
                    proposal["proposal_status"] = proposal["status"]
            proposal.pop("ordered_rows", None) if proposal.get("status") != "proposal" else None
            proposals.append(proposal)

        # Keep the original 128 request evidence immutable as a parent and append
        # only the newly executed request evidence.
        all_requests = [*prior["requests"], *new_request_evidence]
        complete_count = sum(group_records[i].get("status") == "complete" for i in range(END_INDEX))
        failed_count = sum(
            group_records[i].get("status") == "failed" for i in range(START_INDEX, END_INDEX)
        )
        unqueried_count = sum(
            group_records[i].get("status") == "not_queried_after_cumulative_resource_stop"
            for i in range(START_INDEX, END_INDEX)
        )
        total_group_terminal = all(
            group_records[i].get("status")
            in {
                "complete",
                "failed",
                "not_queried_after_cumulative_resource_stop",
            }
            for i in range(START_INDEX, END_INDEX)
        )
        inventory_complete = total_group_terminal
        status = "success" if total_group_terminal and stop_reason is None else "incomplete"
        active_seconds = budget.state["active_seconds_charged"] + (
            time.monotonic() - budget.run_started
        )
        artifact_parents = {
            "previous_discovery": _artifact(root, PREVIOUS_DISCOVERY_PATH, "benchmark_discovery"),
            "previous_inventory": _artifact(root, R6_INVENTORY_PATH, "benchmark_inventory"),
            "tranche2_binding": _artifact(
                root, BINDING_PATH, "phase03_ibe_tranche2_execution_binding"
            ),
            "tranche2_attestation": _artifact(
                root, ATTESTATION_PATH, "phase03_ibe_tranche2_execution_attestation"
            ),
        }
        record = seal_record(
            {
                "schema_name": "benchmark_discovery",
                "schema_version": 4,
                "campaign_id": "phase03-object-aware-v1",
                "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "plan_sha256": ORIGINAL_PLAN_SHA256,
                "status": status,
                "pool_freeze": prior["pool_freeze"],
                "pool_commitment": prior["pool_commitment"],
                "most_source_corpus": prior["most_source_corpus"],
                "execution_binding": prior["execution_binding"],
                "execution_attestation": prior["execution_attestation"],
                "ibe_source_corpus": prior["ibe_source_corpus"],
                "ibe_source_corpus_attestation": prior["ibe_source_corpus_attestation"],
                "discovery_execution_binding": artifact_parents["tranche2_binding"],
                "discovery_execution_attestation": artifact_parents["tranche2_attestation"],
                "previous_discovery": artifact_parents["previous_discovery"],
                "previous_inventory": artifact_parents["previous_inventory"],
                "tranche2_binding": artifact_parents["tranche2_binding"],
                "tranche2_attestation": artifact_parents["tranche2_attestation"],
                "tranche2": {
                    "start_index_inclusive": START_INDEX,
                    "end_index_exclusive": END_INDEX,
                    "queried_groups": completed_groups + failed_groups,
                    "logical_requests_issued": issued_requests,
                    "completed_groups": completed_groups,
                    "complete_groups": complete_count - 128,
                    "failed_groups": failed_count,
                    "failed_group_positions": failed_groups,
                    "unqueried_after_resource_stop": unqueried_count,
                    "max_new_ibe_requests": MAX_NEW_IBE,
                    "new_ibe_requests": budget.state["logical_requests"]["ibe"] - 128,
                    "first_tranche_horizon_screened": len(prior_selected),
                    "new_horizon_screened": new_screen_count,
                    "cumulative_horizon_screened": selected_count,
                    "stopped_by": stop_reason,
                },
                "exposure_exclusion_list": prior["exposure_exclusion_list"],
                "exposure_exclusion_identity_count": prior["exposure_exclusion_identity_count"],
                "exposure_exclusion_identity_set_sha256": prior[
                    "exposure_exclusion_identity_set_sha256"
                ],
                "code_head": source["git_head"],
                "config_sha256": config.sha256,
                "source_documentation": prior["source_documentation"],
                "population": {
                    **prior["population"],
                    "group_queries_completed": complete_count,
                    "object_window_proposal_count": sum(
                        item.get("status") == "proposal" for item in proposals
                    ),
                    "horizon_screen_limit": 96,
                },
                "requests": all_requests,
                "groups": group_records,
                "proposals": proposals,
                "resources": {
                    "logical_requests": dict(budget.state["logical_requests"]),
                    "attempts_charged": budget.state["attempts_charged"],
                    "source_response_bytes": budget.state["response_bytes_charged"],
                    "combined_active_seconds_so_far": active_seconds,
                    "unique_physical_groups_considered": len(unique_groups),
                    "unique_groups_queried": complete_count + failed_count,
                    "object_window_proposals_screenable": selected_count,
                },
                "inventory_complete": inventory_complete,
                "stop_reason": stop_reason,
            }
        )
        validate_record(record, "benchmark_discovery")
        atomic_json(output_path, record)
        return {
            "discovery": {
                "path": output_path.relative_to(root).as_posix(),
                "sha256": sha256_file(output_path)[0],
                "size_bytes": output_path.stat().st_size,
            },
            "status": status,
            "queue_start": START_INDEX,
            "queue_end_exclusive": END_INDEX,
            "new_ibe_requests": budget.state["logical_requests"]["ibe"] - 128,
            "queried_groups": completed_groups + failed_groups,
            "logical_requests_issued": issued_requests,
            "completed_groups": completed_groups,
            "complete_groups": complete_count - 128,
            "failed_groups": failed_count,
            "unqueried_after_resource_stop": unqueried_count,
            "new_horizon_screened": new_screen_count,
            "cumulative_horizon_screened": selected_count,
            "source_response_bytes": budget.state["response_bytes_charged"],
            "stop_reason": stop_reason,
        }
    finally:
        client.close()
        budget.close()
