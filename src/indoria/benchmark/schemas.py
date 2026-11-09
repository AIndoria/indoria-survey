"""Strict validators for versioned Phase 03 records."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.time import Time

SCHEMAS = {
    "benchmark_inventory": {
        "schema_name",
        "schema_version",
        "record_id",
        "plan_id",
        "plan_sha256",
        "created_at_utc",
        "status",
        "census",
        "selection_policy",
        "groups_examined",
        "windows",
        "truth_requests",
        "budget_carryover",
        "exclusions",
        "resource_summary",
    },
    "benchmark_object_pool": {
        "schema_name",
        "schema_version",
        "record_id",
        "campaign_id",
        "created_at_utc",
        "plan_sha256",
        "status",
        "exposure_exclusion_list",
        "source",
        "sampling",
        "objects",
        "code_head",
        "code_source_inventory",
        "environment",
    },
    "object_pool_freeze": {
        "schema_name",
        "schema_version",
        "record_id",
        "campaign_id",
        "created_at_utc",
        "status",
        "plan_sha256",
        "code_head",
        "config_sha256",
        "source_inventory_sha256",
        "pool_record_sha256",
        "pool_record",
        "snapshot_sha256",
        "source_bytes",
        "reported_total_count",
        "snapshot_rows_returned",
        "selected_object_count",
        "selected_neo_count",
        "minimums_met",
        "selected_objects",
        "population",
        "request_evidence",
        "exposure_exclusion_list",
        "exposure_exclusion_identity_count",
        "exposure_exclusion_identity_set_sha256",
    },
    "freeze_a_execution_binding": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "campaign_id",
        "status",
        "predecessor_freeze_sha256",
        "predecessor_pool_sha256",
        "predecessor_commitment_sha256",
        "predecessor_planning_commit_sha",
        "sbdb_info_sha256",
        "sbdb_snapshot_sha256",
        "original_plan_sha256",
        "original_plan_commit",
        "amended_plan_sha256",
        "amended_plan_commit",
        "original_config_sha256",
        "scientific_pool_sha256",
        "equivalence_proof_sha256",
        "equivalence_proof_artifact",
        "authorized_code_head",
        "membership_order_unchanged",
        "reason",
    },
    "freeze_a_execution_attestation": {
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
    },
    "most_corpus_execution_binding": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "campaign_id",
        "status",
        "predecessor_freeze_sha256",
        "predecessor_pool_sha256",
        "predecessor_pool_commitment_sha256",
        "predecessor_pool_commitment_commit",
        "predecessor_pool_commitment_path",
        "predecessor_freeze_a_binding_sha256",
        "predecessor_freeze_a_binding_commit",
        "predecessor_freeze_a_binding_path",
        "predecessor_freeze_a_attestation_sha256",
        "predecessor_freeze_a_attestation_commit",
        "predecessor_freeze_a_attestation_path",
        "scientific_pool_sha256",
        "source_corpus_commitment_sha256",
        "source_corpus_commitment_commit",
        "source_corpus_commitment_path",
        "source_corpus_manifest_sha256",
        "sbdb_info_sha256",
        "sbdb_snapshot_sha256",
        "historical_discovery_sha256",
        "corrected_discovery_artifact",
        "original_plan_sha256",
        "original_plan_commit",
        "amended_plan_sha256",
        "amended_plan_commit",
        "original_config_sha256",
        "target_code_repository",
        "authorized_code_head",
        "source_requests_unchanged",
        "pool_membership_order_unchanged",
        "cumulative_source_ledger",
        "reason",
    },
    "most_corpus_execution_attestation": {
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
    },
    "discovery_execution_binding": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "campaign_id",
        "status",
        "target_code_repository",
        "predecessor_freeze_sha256",
        "predecessor_freeze_a_binding_sha256",
        "predecessor_most_corpus_binding_sha256",
        "predecessor_most_corpus_attestation_sha256",
        "most_corpus_commitment_sha256",
        "most_corpus_manifest_sha256",
        "ibe_corpus_commitment_sha256",
        "ibe_corpus_manifest_sha256",
        "ibe_corpus_commitment_commit",
        "ibe_corpus_attestation_sha256",
        "ibe_corpus_attestation_commit",
        "failed_discovery_artifact",
        "corrected_discovery_artifact",
        "pool_scientific_sha256",
        "config_sha256",
        "original_plan_sha256",
        "original_plan_commit",
        "plan_sha256",
        "plan_commit",
        "discovery_code_head",
        "authorized_code_head",
        "source_requests_unchanged",
        "offline_reparse_only",
        "cumulative_source_ledger",
        "reason",
    },
    "discovery_execution_attestation": {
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
    },
    "benchmark_discovery": {
        "schema_name",
        "schema_version",
        "record_id",
        "campaign_id",
        "created_at_utc",
        "plan_sha256",
        "status",
        "pool_freeze",
        "pool_commitment",
        "exposure_exclusion_list",
        "exposure_exclusion_identity_count",
        "exposure_exclusion_identity_set_sha256",
        "code_head",
        "config_sha256",
        "source_documentation",
        "population",
        "requests",
        "groups",
        "proposals",
        "resources",
        "inventory_complete",
        "stop_reason",
    },
    "phase03_commitment": {
        "schema_name",
        "schema_version",
        "record_id",
        "campaign_id",
        "created_at_utc",
        "status",
        "freeze_kind",
        "freeze_sha256",
        "plan_sha256",
        "code_head",
        "planning_commit_sha",
        "planning_path",
        "planning_file_sha256",
        "planning_remote_ref",
        "planning_remote_head",
        "repository_private",
    },
    "benchmark_truth": {
        "schema_name",
        "schema_version",
        "record_id",
        "case_id",
        "window_id",
        "object_number",
        "observer",
        "observer_metadata",
        "coordinate_frame",
        "time_scale",
        "exposures",
        "sources",
        "eligibility",
        "strata",
    },
    "benchmark_freeze": {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "created_at_utc",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "environment",
        "config_sha256",
        "engine_config_sha256",
        "cases",
        "truth_sha256",
        "input_sha256",
        "minimums_met",
        "selection_counts",
    },
    "blind_bundle": {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "created_at_utc",
        "case_id",
        "observation_set",
        "config",
        "inputs",
        "engine_head",
        "engine_plan_sha256",
    },
    "candidate_output_freeze": {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "created_at_utc",
        "input_freeze_sha256",
        "code_head",
        "case_order",
        "cases",
        "outputs",
        "aggregate_sha256",
    },
    "phase03_output_commitment_attestation": {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "created_at_utc",
        "verified_by",
        "plan_id",
        "plan_sha256",
        "planning_ref",
        "planning_commit_sha",
        "planning_relative_path",
        "planning_file_sha256",
        "input_freeze_record_sha256",
        "output_freeze_record_sha256",
        "output_freeze_file_sha256",
        "code_head",
        "case_order_sha256",
    },
    "blind_case_result": {
        "schema_name",
        "schema_version",
        "record_id",
        "case_id",
        "status",
        "failure_code",
        "elapsed_seconds",
        "bundle_path",
        "scientific_outputs",
        "engine_result",
        "process",
        "result_path",
    },
    "benchmark_scores": {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "created_at_utc",
        "input_freeze_artifact",
        "output_freeze_artifact",
        "output_commitment_attestation_artifact",
        "input_freeze_sha256",
        "output_freeze_sha256",
        "denominators",
        "metrics",
        "metrics_by_stratum",
        "metrics_by_object",
        "failures",
        "case_scores",
        "limitations",
    },
}

SCHEMA_V2_FIELDS = {
    (
        "benchmark_discovery",
        2,
    ): SCHEMAS["benchmark_discovery"]
    | {
        "most_source_corpus",
        "execution_binding",
        "execution_attestation",
    },
    ("benchmark_inventory", 2): {
        "schema_name",
        "schema_version",
        "record_id",
        "plan_id",
        "plan_sha256",
        "created_at_utc",
        "status",
        "curation_mode",
        "pool_freeze",
        "discovery",
        "exposure_exclusion_list",
        "selection_policy",
        "inventory",
        "truth_records",
        "resource_counters",
        "source_inventory",
    },
    ("benchmark_freeze", 2): {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "created_at_utc",
        "plan_id",
        "plan_sha256",
        "curation_mode",
        "pool_freeze",
        "discovery",
        "exposure_exclusion_list",
        "code_head",
        "code_dirty",
        "source_inventory",
        "environment",
        "config_sha256",
        "engine_config_sha256",
        "cases",
        "truth_sha256",
        "input_sha256",
        "minimums_met",
        "selection_counts",
        "resource_counters",
    },
}
SCHEMA_V2_FIELDS["benchmark_discovery", 3] = SCHEMAS["benchmark_discovery"] | {
    "most_source_corpus",
    "execution_binding",
    "execution_attestation",
    "ibe_source_corpus",
    "ibe_source_corpus_attestation",
}
SCHEMA_V2_FIELDS["benchmark_discovery", 4] = SCHEMA_V2_FIELDS["benchmark_discovery", 3] | {
    "discovery_execution_binding",
    "discovery_execution_attestation",
    "previous_discovery",
    "previous_inventory",
    "tranche2_binding",
    "tranche2_attestation",
    "tranche2",
}
for _object_aware_schema in ("benchmark_inventory", "benchmark_freeze"):
    SCHEMA_V2_FIELDS[_object_aware_schema, 3] = SCHEMA_V2_FIELDS[_object_aware_schema, 2] | {
        "discovery_execution_binding",
        "discovery_execution_attestation",
    }
for _object_aware_schema in ("benchmark_inventory", "benchmark_freeze"):
    SCHEMA_V2_FIELDS[_object_aware_schema, 4] = SCHEMA_V2_FIELDS[_object_aware_schema, 3] | {
        "previous_inventory",
        "tranche_provenance",
    }
SCHEMA_V2_FIELDS["benchmark_freeze", 5] = SCHEMAS["benchmark_freeze"] | {
    "curation_mode",
    "cadence_population_freeze",
    "cadence_population_commitment",
    "inventory",
    "resource_counters",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 2] = SCHEMAS["discovery_execution_binding"] | {
    "predecessor_discovery_binding_sha256",
    "predecessor_discovery_attestation_sha256",
    "predecessor_discovery_binding_commit",
    "predecessor_discovery_code_head",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 3] = SCHEMA_V2_FIELDS[
    "discovery_execution_binding", 2
] | {
    "horizons_failure_corpus_path",
    "horizons_failure_corpus_file_sha256",
    "horizons_failure_corpus_manifest_sha256",
    "horizons_failure_corpus_commit",
    "horizons_failure_request_count",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 4] = SCHEMA_V2_FIELDS[
    "discovery_execution_binding", 3
] | {
    "source_execution_corpus_path",
    "source_execution_corpus_file_sha256",
    "source_execution_corpus_manifest_sha256",
    "source_execution_corpus_commit",
    "source_execution_request_count",
    "failed_curation_artifact",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 5] = SCHEMA_V2_FIELDS[
    "discovery_execution_binding", 4
] | {
    "curation_attempt_corpus_path",
    "curation_attempt_corpus_file_sha256",
    "curation_attempt_corpus_manifest_sha256",
    "curation_attempt_corpus_commit",
    "curation_attempt_horizons_request_count",
    "predecessor_curation_binding_sha256",
    "predecessor_curation_binding_commit",
    "predecessor_curation_attestation_sha256",
    "predecessor_curation_attestation_commit",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 6] = SCHEMA_V2_FIELDS[
    "discovery_execution_binding", 5
] | {
    "curation_attempt_r3_v8_corpus_path",
    "curation_attempt_r3_v8_corpus_file_sha256",
    "curation_attempt_r3_v8_corpus_manifest_sha256",
    "curation_attempt_r3_v8_corpus_commit",
    "predecessor_execution_binding_v8_sha256",
    "predecessor_execution_binding_v8_commit",
    "predecessor_execution_attestation_v8_sha256",
    "predecessor_execution_attestation_v8_commit",
    "curation_attempt_r3_v8_inventory_artifact",
    "curation_attempt_r3_v8_budget_artifact",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 7] = SCHEMA_V2_FIELDS[
    "discovery_execution_binding", 6
] | {
    "curation_attempt_r4_v9_corpus_path",
    "curation_attempt_r4_v9_corpus_file_sha256",
    "curation_attempt_r4_v9_corpus_manifest_sha256",
    "curation_attempt_r4_v9_corpus_commit",
    "predecessor_execution_binding_v9_sha256",
    "predecessor_execution_binding_v9_commit",
    "predecessor_execution_attestation_v9_sha256",
    "predecessor_execution_attestation_v9_commit",
    "curation_attempt_r4_inventory_artifact",
    "curation_attempt_r4_budget_artifact",
}
SCHEMA_V2_FIELDS["discovery_execution_binding", 8] = SCHEMA_V2_FIELDS[
    "discovery_execution_binding", 7
] | {
    "curation_attempt_r5_v10_corpus_path",
    "curation_attempt_r5_v10_corpus_file_sha256",
    "curation_attempt_r5_v10_corpus_manifest_sha256",
    "curation_attempt_r5_v10_corpus_commit",
    "predecessor_execution_binding_v10_sha256",
    "predecessor_execution_binding_v10_commit",
    "predecessor_execution_attestation_v10_sha256",
    "predecessor_execution_attestation_v10_commit",
    "curation_attempt_r5_inventory_artifact",
    "curation_attempt_r5_budget_artifact",
}
HASH = re.compile(r"^[0-9a-f]{64}$")


def _artifact(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {
        "path",
        "sha256",
        "size_bytes",
        "kind",
        "media_type",
    }:
        raise ValueError("invalid benchmark artifact descriptor")
    p = Path(value["path"])
    if (
        not isinstance(value["path"], str)
        or not value["path"]
        or "\\" in value["path"]
        or p.is_absolute()
        or ".." in p.parts
        or not HASH.fullmatch(value["sha256"])
        or type(value["size_bytes"]) is not int
        or value["size_bytes"] < 0
        or not all(isinstance(value[k], str) and value[k] for k in ("kind", "media_type"))
    ):
        raise ValueError("invalid benchmark artifact values")


def _walk_artifacts(value: Any):
    if isinstance(value, dict):
        if set(value) == {"path", "sha256", "size_bytes", "kind", "media_type"}:
            _artifact(value)
        for child in value.values():
            yield from _walk_artifacts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_artifacts(child)


def _validate_object_pool_rows(rows: list, *, freeze: bool = False) -> None:
    expected = (
        {
            "number",
            "spkid",
            "kind",
            "class",
            "H",
            "neo",
            "condition_code",
            "hash_rank",
            "sampling_roles",
        }
        if freeze
        else {
            "spkid",
            "number",
            "kind",
            "neo",
            "H",
            "condition_code",
            "class",
            "hash_rank",
            "sampling_roles",
        }
    )
    if not isinstance(rows, list):
        raise TypeError("object-pool rows are invalid")
    numbers = set()
    spkids = set()
    ranks = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != expected:
            raise ValueError("object-pool row fields are invalid")
        if (
            type(row["number"]) is not int
            or row["number"] <= 0
            or not isinstance(row["spkid"], str)
            or not row["spkid"]
            or row["neo"] not in ("Y", "N")
            or (freeze and row["kind"] != "an")
            or (freeze and row["class"] is not None and not isinstance(row["class"], str))
            or type(row["H"]) not in (int, float)
            or not math.isfinite(row["H"])
            or type(row["condition_code"]) is not int
            or not 0 <= row["condition_code"] <= 2
            or row["H"] > 22
            or not isinstance(row["hash_rank"], str)
            or not HASH.fullmatch(row["hash_rank"])
            or not isinstance(row["sampling_roles"], list)
            or not row["sampling_roles"]
            or any(not isinstance(role, str) or not role for role in row["sampling_roles"])
            or len(row["sampling_roles"]) != len(set(row["sampling_roles"]))
            or not set(row["sampling_roles"]).issubset(
                {"H_lt_10", "H_10_14", "H_14_18", "H_18_22", "neo_additional"}
            )
            or (
                not freeze
                and (
                    row["kind"] != "an"
                    or (row["class"] is not None and not isinstance(row["class"], str))
                )
            )
        ):
            raise ValueError("object-pool row value is invalid")
        expected_rank = hashlib.sha256(
            f"indoria-phase03-object-aware-v1|{row['number']}".encode("ascii")
        ).hexdigest()
        if row["hash_rank"] != expected_rank:
            raise ValueError("object-pool hash rank differs from the frozen seed")
        if row["number"] in numbers or row["spkid"] in spkids:
            raise ValueError("object-pool number/SPK identity is duplicated")
        numbers.add(row["number"])
        spkids.add(row["spkid"])
        ranks.append((row["hash_rank"], row["number"]))
    if ranks != sorted(ranks):
        raise ValueError("object-pool rows are not in deterministic hash order")


def _validate_object_freeze_case_fields(cases: Any) -> None:
    if not isinstance(cases, list):
        raise TypeError("frozen benchmark cases are invalid")
    case_ids = []
    for case in cases:
        if not isinstance(case, dict) or set(case) != {
            "case_id",
            "window_id",
            "bundle",
            "truth",
            "object_number",
            "strata",
        }:
            raise ValueError("invalid frozen benchmark case")
        if (
            not isinstance(case["case_id"], str)
            or not case["case_id"]
            or not isinstance(case["window_id"], str)
            or type(case["object_number"]) is not int
            or case["object_number"] <= 0
            or not isinstance(case["strata"], list)
            or any(not isinstance(tag, str) for tag in case["strata"])
        ):
            raise ValueError("invalid frozen case identity/strata")
        case_ids.append(case["case_id"])
        _artifact(case["bundle"])
        _artifact(case["truth"])
        if case["bundle"]["kind"] != "blind_bundle" or case["truth"]["kind"] != "benchmark_truth":
            raise ValueError("frozen case artifact kinds are invalid")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("duplicate case ID in benchmark freeze")


def _validate_object_aware_resource_counters(value: Any) -> None:
    expected = {
        "sbdb_requests",
        "most_requests",
        "most_metadata_requests",
        "ibe_requests",
        "horizons_requests",
        "skybot_requests",
        "source_attempts",
        "source_response_bytes",
        "archive_product_attempts",
        "archive_product_bytes",
        "unique_exposure_pairs",
        "science_product_identities",
        "mask_product_identities",
        "object_window_proposals",
        "anchor_wcs_windows",
        "full_windows",
        "combined_active_seconds",
        "blind_wall_seconds",
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("object-aware resource counter fields are invalid")
    for key, counter in value.items():
        if type(counter) not in (int, float) or not math.isfinite(counter) or counter < 0:
            raise ValueError("object-aware resource counter value is invalid")
        if (
            key not in {"combined_active_seconds", "blind_wall_seconds"}
            and type(counter) is not int
        ):
            raise ValueError("object-aware discrete resource counter is not integral")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validate_record(value: Any, family: str | None = None) -> dict:
    if not isinstance(value, dict):
        raise TypeError("record must be an object")
    name = value.get("schema_name")
    required = SCHEMAS.get(name)
    if required is None or (family is not None and name != family):
        raise ValueError("unknown Phase 03 record schema")
    version = value.get("schema_version")
    versioned_required = SCHEMA_V2_FIELDS.get((name, version), required)
    if set(value) != versioned_required:
        raise ValueError("missing or unknown schema fields")
    allowed_versions = {1} | {
        version for schema_name, version in SCHEMA_V2_FIELDS if schema_name == name
    }
    if version not in allowed_versions:
        raise ValueError("unsupported schema version")
    identity = value.get("record_id")
    if not isinstance(identity, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity):
        raise ValueError("invalid benchmark record identity")
    identity_body = dict(value)
    identity_body.pop("record_id")
    if identity != "sha256:" + canonical_sha256(identity_body):
        raise ValueError("benchmark record identity mismatch")
    _walk_artifacts(value)
    for k, v in value.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"nonfinite {k}")
    if name in {
        "benchmark_inventory",
        "benchmark_freeze",
        "candidate_output_freeze",
        "benchmark_scores",
    }:
        for key in ("plan_sha256",) if name in {"benchmark_inventory", "benchmark_freeze"} else ():
            if not isinstance(value[key], str) or not HASH.fullmatch(value[key]):
                raise ValueError("invalid PlanDoc digest")
    if name == "benchmark_object_pool":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] not in {"success", "incomplete"}
            or not HASH.fullmatch(value["plan_sha256"])
        ):
            raise ValueError("invalid object-pool identity/status")
        source = value["source"]
        _artifact(value["exposure_exclusion_list"])
        if value["exposure_exclusion_list"]["kind"] != "phase03_exposure_exclusion_list":
            raise ValueError("object-pool exclusion parent kind is invalid")
        if not isinstance(source, dict) or set(source) != {
            "service",
            "endpoint",
            "api_signature",
            "field_signature",
            "retrieved_at_utc",
            "field_request",
            "snapshot_request",
            "field_artifact",
            "snapshot_artifact",
            "field_names_and_units",
            "field_documentation_gaps",
            "snapshot_sha256",
        }:
            raise ValueError("object-pool source provenance is incomplete")
        if (
            source["service"] != "JPL SBDB Query API"
            or source["endpoint"] != "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
        ):
            raise ValueError("object-pool source endpoint is invalid")
        for key in ("retrieved_at_utc",):
            _utc(source[key])
        for key in ("field_artifact", "snapshot_artifact"):
            _artifact(source[key])
        required_fields = ["spkid", "pdes", "kind", "neo", "H", "condition_code", "class"]
        described_fields = {"spkid", "pdes", "neo", "H", "condition_code", "class"}
        expected_units = {
            "spkid": None,
            "pdes": None,
            "neo": "Y/N",
            "H": None,
            "condition_code": None,
            "class": None,
        }
        if (
            not isinstance(source["field_names_and_units"], dict)
            or set(source["field_names_and_units"]) != described_fields
            or any(
                source["field_names_and_units"][field] != expected_units[field]
                for field in described_fields
            )
            or source["field_documentation_gaps"] not in ([], ["kind"])
            or source["field_artifact"]["kind"] != "sbdb_field_response"
            or source["snapshot_artifact"]["kind"] != "sbdb_snapshot_response"
            or source["snapshot_artifact"]["size_bytes"] > 25 * 1024**2
            or not isinstance(source["field_request"], dict)
            or not isinstance(source["snapshot_request"], dict)
            or source["field_request"].get("request_params") != [["info", "field"]]
            or source["snapshot_request"].get("request_params")
            != [
                ["fields", ",".join(required_fields)],
                ["sb-kind", "a"],
                ["sb-ns", "n"],
                ["sort", "spkid"],
                ["limit", "100000"],
                ["full-prec", "true"],
            ]
        ):
            raise ValueError(
                "object-pool source fields or fixed query parameters differ from the plan"
            )
        if source["snapshot_sha256"] != source["snapshot_artifact"]["sha256"]:
            raise ValueError("object-pool snapshot digest mismatch")
        sampling = value["sampling"]
        if not isinstance(sampling, dict) or set(sampling) != {
            "hash_prefix",
            "hash_rank_rule",
            "h_bin_targets",
            "neo_additional_target",
            "population",
        }:
            raise ValueError("object-pool sampling provenance is incomplete")
        if (
            sampling["hash_prefix"] != "indoria-phase03-object-aware-v1|"
            or sampling["h_bin_targets"] != [12, 12, 12, 12]
            or sampling["neo_additional_target"] != 16
            or not isinstance(sampling["population"], dict)
            or not isinstance(value["objects"], list)
        ):
            raise ValueError("object-pool sampling values are invalid")
        _validate_object_pool_rows(value["objects"])
        if value["status"] == "success" and not sampling["population"].get("minimums_met"):
            raise ValueError("successful object-pool record does not meet minimums")
        if not isinstance(value["code_head"], str) or not re.fullmatch(
            r"[0-9a-f]{40,64}", value["code_head"]
        ):
            raise ValueError("object-pool code identity is invalid")
        if not isinstance(value["code_source_inventory"], dict) or not isinstance(
            value["environment"], dict
        ):
            raise ValueError("object-pool software provenance is incomplete")
    elif name == "object_pool_freeze":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] not in {"success", "incomplete"}
            or not isinstance(value["code_head"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["code_head"])
            or not all(
                HASH.fullmatch(value[key])
                for key in (
                    "plan_sha256",
                    "config_sha256",
                    "source_inventory_sha256",
                    "pool_record_sha256",
                    "snapshot_sha256",
                )
            )
        ):
            raise ValueError("object-pool freeze identity is invalid")
        _artifact(value["pool_record"])
        _artifact(value["exposure_exclusion_list"])
        if (
            value["pool_record"]["kind"] != "benchmark_object_pool"
            or value["pool_record"]["sha256"] != value["pool_record_sha256"]
        ):
            raise ValueError("object-pool freeze artifact identity mismatch")
        if (
            value["exposure_exclusion_list"]["kind"] != "phase03_exposure_exclusion_list"
            or type(value["exposure_exclusion_identity_count"]) is not int
            or value["exposure_exclusion_identity_count"] < 1
            or not HASH.fullmatch(value["exposure_exclusion_identity_set_sha256"])
        ):
            raise ValueError("object-pool freeze exclusion identity is invalid")
        for key in (
            "source_bytes",
            "reported_total_count",
            "snapshot_rows_returned",
            "selected_object_count",
            "selected_neo_count",
        ):
            if type(value[key]) is not int or value[key] < 0:
                raise ValueError("object-pool freeze counter is invalid")
        if (
            type(value["minimums_met"]) is not bool
            or not isinstance(value["selected_objects"], list)
            or not isinstance(value["population"], dict)
            or not isinstance(value["request_evidence"], list)
        ):
            raise ValueError("object-pool freeze evidence is incomplete")
        _validate_object_pool_rows(value["selected_objects"], freeze=True)
    elif name == "freeze_a_execution_binding":
        _utc(value["created_at_utc"])
        hashes = (
            "predecessor_freeze_sha256",
            "predecessor_pool_sha256",
            "predecessor_commitment_sha256",
            "sbdb_info_sha256",
            "sbdb_snapshot_sha256",
            "original_plan_sha256",
            "amended_plan_sha256",
            "original_config_sha256",
            "scientific_pool_sha256",
            "equivalence_proof_sha256",
        )
        commits = (
            "predecessor_planning_commit_sha",
            "original_plan_commit",
            "amended_plan_commit",
            "authorized_code_head",
        )
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] != "success"
            or any(not HASH.fullmatch(value[key]) for key in hashes)
            or any(
                not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{40,64}", value[key])
                for key in commits
            )
            or value["membership_order_unchanged"] is not True
            or value["reason"] != "authorized_pre_discovery_execution_code_rebind"
        ):
            raise ValueError("Freeze A execution binding is invalid")
        _artifact(value["equivalence_proof_artifact"])
        if value["equivalence_proof_artifact"]["sha256"] != value["equivalence_proof_sha256"]:
            raise ValueError("Freeze A equivalence proof artifact mismatch")
    elif name == "freeze_a_execution_attestation":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] != "verified_pushed"
            or not HASH.fullmatch(value["binding_sha256"])
            or not isinstance(value["binding_path"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["binding_commit"])
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["code_head"])
            or not HASH.fullmatch(value["plan_sha256"])
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["remote_head"])
            or value["remote_ref"] != "refs/heads/main"
            or value["binding_commit_is_ancestor"] is not True
            or value["repository_private"] is not True
        ):
            raise ValueError("Freeze A execution attestation is invalid")
    elif name == "most_corpus_execution_binding":
        _utc(value["created_at_utc"])
        hashes = (
            "predecessor_freeze_sha256",
            "predecessor_pool_sha256",
            "predecessor_pool_commitment_sha256",
            "source_corpus_commitment_sha256",
            "predecessor_freeze_a_binding_sha256",
            "predecessor_freeze_a_attestation_sha256",
            "scientific_pool_sha256",
            "source_corpus_manifest_sha256",
            "sbdb_info_sha256",
            "sbdb_snapshot_sha256",
            "historical_discovery_sha256",
            "original_plan_sha256",
            "amended_plan_sha256",
            "original_config_sha256",
        )
        commits = (
            "predecessor_pool_commitment_commit",
            "predecessor_freeze_a_binding_commit",
            "predecessor_freeze_a_attestation_commit",
            "source_corpus_commitment_commit",
            "original_plan_commit",
            "amended_plan_commit",
            "authorized_code_head",
        )
        planning_paths = (
            "predecessor_pool_commitment_path",
            "predecessor_freeze_a_binding_path",
            "predecessor_freeze_a_attestation_path",
            "source_corpus_commitment_path",
        )
        ledger = value["cumulative_source_ledger"]
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] != "success"
            or value["target_code_repository"] != "AIndoria/indoria-survey"
            or any(not HASH.fullmatch(value[key]) for key in hashes)
            or any(
                not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{40,64}", value[key])
                for key in commits
            )
            or any(
                not isinstance(value[key], str)
                or Path(value[key]).is_absolute()
                or ".." in Path(value[key]).parts
                for key in planning_paths
            )
            or value["source_requests_unchanged"] is not True
            or value["pool_membership_order_unchanged"] is not True
            or value["reason"] != "authorized_pre_freeze_b_immutable_most_parser_correction"
            or not isinstance(ledger, dict)
            or set(ledger)
            != {
                "sbdb_requests",
                "most_requests",
                "total_logical_requests",
                "attempts",
                "response_bytes",
                "active_seconds",
                "ibe_requests_before_binding",
                "horizons_requests_before_binding",
                "archive_products_before_binding",
            }
            or ledger.get("sbdb_requests") != 2
            or ledger.get("most_requests") != 128
            or ledger.get("total_logical_requests") != 130
            or ledger.get("attempts") != 130
            or ledger.get("response_bytes") != 12263577
            or ledger.get("ibe_requests_before_binding") != 0
            or ledger.get("horizons_requests_before_binding") != 0
            or ledger.get("archive_products_before_binding") != 0
            or type(ledger.get("active_seconds")) not in (int, float)
            or not math.isfinite(ledger["active_seconds"])
            or ledger["active_seconds"] < 1639.807637793012
        ):
            raise ValueError("MOST corpus execution binding is invalid")
        _artifact(value["corrected_discovery_artifact"])
        if value["corrected_discovery_artifact"]["kind"] != "phase03_corrected_most_discovery":
            raise ValueError("MOST corpus binding corrected artifact kind mismatch")
    elif name == "most_corpus_execution_attestation":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] != "verified_pushed"
            or not HASH.fullmatch(value["binding_sha256"])
            or not isinstance(value["binding_path"], str)
            or not value["binding_path"].startswith("reports/evidence/phase03/")
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["binding_commit"])
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["code_head"])
            or not HASH.fullmatch(value["plan_sha256"])
            or value["remote_ref"] != "refs/heads/main"
            or value["remote_head"] != value["binding_commit"]
            or value["binding_commit_is_ancestor"] is not True
            or value["repository_private"] is not True
        ):
            raise ValueError("MOST corpus execution attestation is invalid")
    elif name == "discovery_execution_binding":
        _utc(value["created_at_utc"])
        hashes = (
            "predecessor_freeze_sha256",
            "predecessor_freeze_a_binding_sha256",
            "predecessor_most_corpus_binding_sha256",
            "predecessor_most_corpus_attestation_sha256",
            "most_corpus_commitment_sha256",
            "most_corpus_manifest_sha256",
            "ibe_corpus_commitment_sha256",
            "ibe_corpus_manifest_sha256",
            "ibe_corpus_attestation_sha256",
            "pool_scientific_sha256",
            "config_sha256",
            "original_plan_sha256",
            "plan_sha256",
        )
        commits = (
            "original_plan_commit",
            "ibe_corpus_commitment_commit",
            "ibe_corpus_attestation_commit",
            "plan_commit",
            "authorized_code_head",
        )
        if version == 2:
            hashes += (
                "predecessor_discovery_binding_sha256",
                "predecessor_discovery_attestation_sha256",
            )
            commits += (
                "predecessor_discovery_binding_commit",
                "predecessor_discovery_code_head",
            )
        elif version in (3, 4, 5, 6, 7, 8):
            hashes += (
                "predecessor_discovery_binding_sha256",
                "predecessor_discovery_attestation_sha256",
                "horizons_failure_corpus_file_sha256",
                "horizons_failure_corpus_manifest_sha256",
            )
            commits += (
                "predecessor_discovery_binding_commit",
                "predecessor_discovery_code_head",
                "horizons_failure_corpus_commit",
            )
            if version in (4, 5, 6, 7, 8):
                hashes += (
                    "source_execution_corpus_file_sha256",
                    "source_execution_corpus_manifest_sha256",
                )
                commits += ("source_execution_corpus_commit",)
            if version in (5, 6, 7, 8):
                hashes += (
                    "curation_attempt_corpus_file_sha256",
                    "curation_attempt_corpus_manifest_sha256",
                    "predecessor_curation_binding_sha256",
                    "predecessor_curation_attestation_sha256",
                )
                commits += (
                    "curation_attempt_corpus_commit",
                    "predecessor_curation_binding_commit",
                    "predecessor_curation_attestation_commit",
                )
            if version in (6, 7, 8):
                hashes += (
                    "curation_attempt_r3_v8_corpus_file_sha256",
                    "curation_attempt_r3_v8_corpus_manifest_sha256",
                    "predecessor_execution_binding_v8_sha256",
                    "predecessor_execution_attestation_v8_sha256",
                )
                commits += (
                    "curation_attempt_r3_v8_corpus_commit",
                    "predecessor_execution_binding_v8_commit",
                    "predecessor_execution_attestation_v8_commit",
                )
            if version in (7, 8):
                hashes += (
                    "curation_attempt_r4_v9_corpus_file_sha256",
                    "curation_attempt_r4_v9_corpus_manifest_sha256",
                    "predecessor_execution_binding_v9_sha256",
                    "predecessor_execution_attestation_v9_sha256",
                )
                commits += (
                    "curation_attempt_r4_v9_corpus_commit",
                    "predecessor_execution_binding_v9_commit",
                    "predecessor_execution_attestation_v9_commit",
                )
            if version == 8:
                hashes += (
                    "curation_attempt_r5_v10_corpus_file_sha256",
                    "curation_attempt_r5_v10_corpus_manifest_sha256",
                    "predecessor_execution_binding_v10_sha256",
                    "predecessor_execution_attestation_v10_sha256",
                )
                commits += (
                    "curation_attempt_r5_v10_corpus_commit",
                    "predecessor_execution_binding_v10_commit",
                    "predecessor_execution_attestation_v10_commit",
                )
        ledger = value["cumulative_source_ledger"]
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] != "success"
            or value["target_code_repository"] != "AIndoria/indoria-survey"
            or any(not HASH.fullmatch(value[key]) for key in hashes)
            or any(
                not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{40,64}", value[key])
                for key in commits
            )
            or not isinstance(value["discovery_code_head"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["discovery_code_head"])
            or value["source_requests_unchanged"] is not True
            or value["offline_reparse_only"] is not (version not in (5, 6, 7, 8))
            or value["reason"]
            not in (
                {"sealed_ibe_evidence_reparsed_after_provenance_adapter_defect"}
                if version == 1
                else (
                    {
                        "current_head_most_binding_verification_call_corrected_after_no_request_failure",
                        "curation_source_corpus_payload_key_corrected_after_no_request_failure",
                    }
                    if version == 2
                    else (
                        {
                            "phase02_archive_request_evidence_projection_fixed_after_sealed_r5_curation_failure"
                        }
                        if version == 8
                        else (
                            {
                                "phase02_artifact_evidence_projection_fixed_after_sealed_curation_failure"
                            }
                            if version == 7
                            else (
                                {"metadata_parent_record_normalized_after_sealed_curation_failure"}
                                if version == 6
                                else (
                                    {"json_serialization_fixed_after_sealed_curation_attempt"}
                                    if version == 5
                                    else (
                                        {"horizons_endpoint_corrected_after_sealed_http_404_corpus"}
                                        if version == 3
                                        else {
                                            "archive_client_cleanup_fixed_after_sealed_source_attempt"
                                        }
                                    )
                                )
                            )
                        )
                    )
                )
            )
            or (
                version in (3, 4, 5, 6, 7, 8)
                and (
                    not isinstance(value["horizons_failure_corpus_path"], str)
                    or not value["horizons_failure_corpus_path"].startswith(
                        "reports/evidence/phase03/"
                    )
                    or Path(value["horizons_failure_corpus_path"]).is_absolute()
                    or ".." in Path(value["horizons_failure_corpus_path"]).parts
                    or value["horizons_failure_request_count"] != 5
                )
            )
            or (
                version in (4, 5, 6, 7, 8)
                and (
                    not isinstance(value["source_execution_corpus_path"], str)
                    or not value["source_execution_corpus_path"].startswith(
                        "reports/evidence/phase03/"
                    )
                    or Path(value["source_execution_corpus_path"]).is_absolute()
                    or ".." in Path(value["source_execution_corpus_path"]).parts
                    or value["source_execution_request_count"] != 1
                )
            )
            or (
                version in (5, 6, 7, 8)
                and (
                    not isinstance(value["curation_attempt_corpus_path"], str)
                    or not value["curation_attempt_corpus_path"].startswith(
                        "reports/evidence/phase03/"
                    )
                    or Path(value["curation_attempt_corpus_path"]).is_absolute()
                    or ".." in Path(value["curation_attempt_corpus_path"]).parts
                    or value["curation_attempt_horizons_request_count"] != 4
                    or value["predecessor_curation_binding_commit"]
                    != "aa33302999d874c58aed8ae258200943435b4727"
                    or value["predecessor_curation_attestation_commit"]
                    != "c163bd7363790fa13612c48e4a7a54b2ad232bd1"
                )
            )
            or (
                version in (6, 7, 8)
                and (
                    not isinstance(value["curation_attempt_r3_v8_corpus_path"], str)
                    or not value["curation_attempt_r3_v8_corpus_path"].startswith(
                        "reports/evidence/phase03/"
                    )
                    or "\\" in value["curation_attempt_r3_v8_corpus_path"]
                    or Path(value["curation_attempt_r3_v8_corpus_path"]).is_absolute()
                    or ".." in Path(value["curation_attempt_r3_v8_corpus_path"]).parts
                    or value["predecessor_execution_binding_v8_commit"]
                    != "ed5544a4eb87990f9d4b205cc0f2378df4a57830"
                    or value["predecessor_execution_attestation_v8_commit"]
                    != "58dcb50af8ba0904a4b6896ac2fbe1957e2bbcd9"
                    or not isinstance(value["curation_attempt_r3_v8_inventory_artifact"], dict)
                    or not isinstance(value["curation_attempt_r3_v8_budget_artifact"], dict)
                )
            )
            or (
                version in (7, 8)
                and (
                    not isinstance(value["curation_attempt_r4_v9_corpus_path"], str)
                    or not value["curation_attempt_r4_v9_corpus_path"].startswith(
                        "reports/evidence/phase03/"
                    )
                    or "\\" in value["curation_attempt_r4_v9_corpus_path"]
                    or Path(value["curation_attempt_r4_v9_corpus_path"]).is_absolute()
                    or ".." in Path(value["curation_attempt_r4_v9_corpus_path"]).parts
                    or value["predecessor_execution_binding_v9_commit"]
                    != "66fc76e183457fb00022ace5b5abd153f905d84a"
                    or value["predecessor_execution_attestation_v9_commit"]
                    != "5d51555066bb01db10d0a1729386fa47acc531ec"
                    or not isinstance(value["curation_attempt_r4_inventory_artifact"], dict)
                    or not isinstance(value["curation_attempt_r4_budget_artifact"], dict)
                )
            )
            or (
                version == 8
                and (
                    not isinstance(value["curation_attempt_r5_v10_corpus_path"], str)
                    or not value["curation_attempt_r5_v10_corpus_path"].startswith(
                        "reports/evidence/phase03/"
                    )
                    or "\\" in value["curation_attempt_r5_v10_corpus_path"]
                    or Path(value["curation_attempt_r5_v10_corpus_path"]).is_absolute()
                    or ".." in Path(value["curation_attempt_r5_v10_corpus_path"]).parts
                    or value["predecessor_execution_binding_v10_commit"]
                    != "ad7a8a345427a17f62602e562a741a2f031ca4b2"
                    or value["predecessor_execution_attestation_v10_commit"]
                    != "a50d1db7fc4e9f3df9cc75a5f0eaa971480f20fb"
                    or not isinstance(value["curation_attempt_r5_inventory_artifact"], dict)
                    or not isinstance(value["curation_attempt_r5_budget_artifact"], dict)
                )
            )
            or not isinstance(ledger, dict)
            or set(ledger)
            != {
                "sbdb_requests",
                "most_requests",
                "most_table_requests",
                "ibe_requests",
                "horizons_requests",
                "total_logical_requests",
                "attempts",
                "response_bytes",
                "active_seconds",
                "archive_products",
                "archive_product_bytes",
            }
            or ledger.get("sbdb_requests") != 2
            or ledger.get("most_requests") != 128
            or ledger.get("most_table_requests") != 0
            or ledger.get("ibe_requests") != 128
            or ledger.get("horizons_requests")
            != (10 if version in (5, 6, 7, 8) else 6 if version == 4 else 5 if version == 3 else 0)
            or ledger.get("total_logical_requests")
            != (
                268
                if version in (5, 6, 7, 8)
                else 264
                if version == 4
                else 263
                if version == 3
                else 258
            )
            or ledger.get("attempts")
            != (
                268
                if version in (5, 6, 7, 8)
                else 264
                if version == 4
                else 263
                if version == 3
                else 258
            )
            or ledger.get("response_bytes")
            != (
                12367449
                if version in (5, 6, 7, 8)
                else 12311322
                if version == 4
                else 12296609
                if version == 3
                else 12295879
            )
            or type(ledger.get("active_seconds")) not in (int, float)
            or not math.isfinite(ledger["active_seconds"])
            or ledger["active_seconds"]
            < (
                3621.9361742560286
                if version == 8
                else 3621.7517130940687
                if version == 7
                else 3537.9441704900237
                if version == 6
                else 3517.4349938820815
                if version == 5
                else 3400.0
                if version == 4
                else 3387.0
                if version == 3
                else 3382.0567272200715
            )
            or ledger.get("archive_products")
            != (11 if version in (7, 8) else 8 if version in (5, 6) else 1 if version == 4 else 0)
            or ledger.get("archive_product_bytes")
            != (
                568129120
                if version in (7, 8)
                else 378745700
                if version == 6
                else 378745130
                if version == 5
                else 37872380
                if version == 4
                else 0
            )
        ):
            raise ValueError("discovery execution binding is invalid")
        for key in (
            (
                "failed_discovery_artifact",
                "corrected_discovery_artifact",
                "failed_curation_artifact",
            )
            if version in (4, 5, 6, 7, 8)
            else ("failed_discovery_artifact", "corrected_discovery_artifact")
        ):
            _artifact(value[key])
        if version in (6, 7, 8):
            _artifact(value["curation_attempt_r3_v8_inventory_artifact"])
            _artifact(value["curation_attempt_r3_v8_budget_artifact"])
        if version in (7, 8):
            _artifact(value["curation_attempt_r4_inventory_artifact"])
            _artifact(value["curation_attempt_r4_budget_artifact"])
        if version == 8:
            _artifact(value["curation_attempt_r5_inventory_artifact"])
            _artifact(value["curation_attempt_r5_budget_artifact"])
            if value["failed_curation_artifact"] != value["curation_attempt_r5_inventory_artifact"]:
                raise ValueError("r5 failed curation artifact identity mismatch")
        if (
            value["failed_discovery_artifact"]["sha256"]
            != "8282f80704099217665098c0ac320d6e1b2a871268d3406b632279d9b2bb6f5b"
            or value["corrected_discovery_artifact"]["kind"] != "benchmark_discovery"
        ):
            raise ValueError("discovery execution binding artifact identity is invalid")
    elif name == "discovery_execution_attestation":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] != "verified_pushed"
            or not HASH.fullmatch(value["binding_sha256"])
            or not isinstance(value["binding_path"], str)
            or not value["binding_path"].startswith("reports/evidence/phase03/")
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["binding_commit"])
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["code_head"])
            or not HASH.fullmatch(value["plan_sha256"])
            or value["remote_ref"] != "refs/heads/main"
            or value["remote_head"] != value["binding_commit"]
            or value["binding_commit_is_ancestor"] is not True
            or value["repository_private"] is not True
        ):
            raise ValueError("discovery execution attestation is invalid")
    elif name == "benchmark_discovery":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"] != "phase03-object-aware-v1"
            or value["status"] not in {"success", "incomplete", "blocked"}
            or not HASH.fullmatch(value["plan_sha256"])
            or not isinstance(value["pool_freeze"], dict)
            or not isinstance(value["pool_commitment"], dict)
            or not isinstance(value["source_documentation"], list)
            or not isinstance(value["population"], dict)
            or not isinstance(value["requests"], list)
            or not isinstance(value["groups"], list)
            or not isinstance(value["proposals"], list)
            or not isinstance(value["resources"], dict)
            or type(value["inventory_complete"]) is not bool
            or (value["stop_reason"] is not None and not isinstance(value["stop_reason"], str))
        ):
            raise ValueError("benchmark discovery record is malformed")
        _artifact(value["pool_freeze"])
        _artifact(value["pool_commitment"])
        if value.get("schema_version") in {2, 3, 4}:
            for key in ("most_source_corpus", "execution_binding", "execution_attestation"):
                _artifact(value[key])
            if (
                value["most_source_corpus"]["kind"] != "phase03_corrected_most_discovery"
                or value["execution_binding"]["kind"] != "most_corpus_execution_binding"
                or value["execution_attestation"]["kind"] != "most_corpus_execution_attestation"
            ):
                raise ValueError("discovery source-corpus provenance parents are invalid")
        if value.get("schema_version") in {3, 4}:
            for key in ("ibe_source_corpus", "ibe_source_corpus_attestation"):
                _artifact(value[key])
            if (
                value["ibe_source_corpus"]["kind"] != "phase03_ibe_response_corpus_commitment"
                or value["ibe_source_corpus_attestation"]["kind"]
                != "phase03_source_corpus_push_attestation"
            ):
                raise ValueError("discovery IBE corpus provenance parents are invalid")
        if value.get("schema_version") == 4:
            for key, kind in (
                ("discovery_execution_binding", "phase03_ibe_tranche2_execution_binding"),
                ("discovery_execution_attestation", "phase03_ibe_tranche2_execution_attestation"),
                ("previous_discovery", "benchmark_discovery"),
                ("previous_inventory", "benchmark_inventory"),
                ("tranche2_binding", "phase03_ibe_tranche2_execution_binding"),
                ("tranche2_attestation", "phase03_ibe_tranche2_execution_attestation"),
            ):
                _artifact(value[key])
                if value[key]["kind"] != kind:
                    raise ValueError("benchmark discovery tranche provenance parent is invalid")
            tranche = value["tranche2"]
            if (
                not isinstance(tranche, dict)
                or tranche.get("start_index_inclusive") != 128
                or tranche.get("end_index_exclusive") != 384
                or tranche.get("max_new_ibe_requests") != 256
                or type(tranche.get("new_ibe_requests")) is not int
                or not 0 <= tranche["new_ibe_requests"] <= 256
                or type(tranche.get("queried_groups")) is not int
                or not 0 <= tranche["queried_groups"] <= 256
                or type(tranche.get("logical_requests_issued")) is not int
                or tranche["logical_requests_issued"] != tranche["new_ibe_requests"]
                or type(tranche.get("complete_groups")) is not int
                or type(tranche.get("failed_groups")) is not int
                or type(tranche.get("unqueried_after_resource_stop")) is not int
                or min(
                    tranche["complete_groups"],
                    tranche["failed_groups"],
                    tranche["unqueried_after_resource_stop"],
                )
                < 0
                or tranche["complete_groups"] + tranche["failed_groups"]
                != tranche["queried_groups"]
                or tranche["queried_groups"] + tranche["unqueried_after_resource_stop"] != 256
                or type(tranche.get("first_tranche_horizon_screened")) is not int
                or tranche["first_tranche_horizon_screened"] != 5
                or type(tranche.get("new_horizon_screened")) is not int
                or not 0 <= tranche["new_horizon_screened"] <= 91
                or type(tranche.get("cumulative_horizon_screened")) is not int
                or tranche["cumulative_horizon_screened"]
                != tranche["first_tranche_horizon_screened"] + tranche["new_horizon_screened"]
                or tranche["cumulative_horizon_screened"] > 96
            ):
                raise ValueError("benchmark discovery tranche summary is invalid")
            if len(value["groups"]) != 5054 or any(
                row.get("queue_index") != index for index, row in enumerate(value["groups"])
            ):
                raise ValueError("benchmark discovery tranche queue identity is invalid")
            if any(row.get("tranche") != "tranche2" for row in value["groups"][128:384]) or any(
                row.get("tranche") != "not_authorized" for row in value["groups"][384:]
            ):
                raise ValueError("benchmark discovery tranche scope is invalid")
            for proposal in value["proposals"]:
                index = proposal.get("queue_index")
                expected_origin = (
                    "tranche1"
                    if type(index) is int and index < 128
                    else "tranche2"
                    if type(index) is int and index < 384
                    else "not_authorized"
                )
                if proposal.get("tranche_origin") != expected_origin:
                    raise ValueError("benchmark discovery proposal tranche provenance is invalid")
        _artifact(value["exposure_exclusion_list"])
        if (
            value["exposure_exclusion_list"]["kind"] != "phase03_exposure_exclusion_list"
            or type(value["exposure_exclusion_identity_count"]) is not int
            or value["exposure_exclusion_identity_count"] < 1
            or not HASH.fullmatch(value["exposure_exclusion_identity_set_sha256"])
        ):
            raise ValueError("benchmark discovery exclusion identity is invalid")
        if value["pool_freeze"]["kind"] != "object_pool_freeze":
            raise ValueError("benchmark discovery parent is not a pool freeze")
        if value["pool_commitment"]["kind"] != "phase03_commitment":
            raise ValueError("benchmark discovery is missing its pool commitment")
        if (
            not HASH.fullmatch(value["config_sha256"])
            or not isinstance(value["code_head"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["code_head"])
        ):
            raise ValueError("benchmark discovery software identity is invalid")
        if any(
            not isinstance(item, dict)
            for key in ("source_documentation", "requests", "groups", "proposals")
            for item in value[key]
        ):
            raise ValueError("benchmark discovery entries must be objects")
    elif name == "phase03_commitment":
        _utc(value["created_at_utc"])
        if (
            value["campaign_id"]
            not in {
                "phase03-object-aware-v1",
                "phase03-cadence-first-v1",
            }
            or value["status"] != "verified_pushed"
            or value["freeze_kind"] not in {"object_pool_freeze", "benchmark_freeze"}
            or not all(
                HASH.fullmatch(value[key])
                for key in ("freeze_sha256", "plan_sha256", "planning_file_sha256")
            )
            or not isinstance(value["code_head"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["code_head"])
            or not isinstance(value["planning_commit_sha"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["planning_commit_sha"])
            or not isinstance(value["planning_remote_head"], str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", value["planning_remote_head"])
            or value["planning_remote_head"] != value["planning_commit_sha"]
            or not isinstance(value["planning_path"], str)
            or Path(value["planning_path"]).is_absolute()
            or ".." in Path(value["planning_path"]).parts
            or not isinstance(value["planning_remote_ref"], str)
            or not value["planning_remote_ref"].endswith("/main")
            or value["repository_private"] is not True
        ):
            raise ValueError("Phase 03 planning commitment is invalid or unverified")
    elif name == "benchmark_inventory" and version == 1:
        _utc(value["created_at_utc"])
        if value["plan_id"] != "phase-03" or value["status"] not in {"success", "incomplete"}:
            raise ValueError("invalid inventory identity/status")
        if type(value["groups_examined"]) is not int or value["groups_examined"] < 0:
            raise ValueError("invalid inventory group count")
        _artifact(value["census"])
        if not isinstance(value["selection_policy"], dict) or not isinstance(
            value["resource_summary"], dict
        ):
            raise ValueError("inventory policy/resource provenance is required")
        carryover = value["budget_carryover"]
        if not isinstance(carryover, dict) or set(carryover) != {
            "artifact",
            "truth_requests_consumed",
            "truth_requests_lower_bound",
            "truth_requests_exact",
            "truth_request_accounting",
            "truth_elapsed_seconds_consumed",
            "elapsed_charge_is_upper_bound",
            "acquisition_elapsed_seconds_consumed",
            "unique_product_pairs_consumed",
            "product_bytes_consumed",
            "product_pairs",
            "previous_cache_reused_products",
            "truth_response_blobs",
            "limitations",
        }:
            raise ValueError("inventory budget carryover evidence is incomplete")
        _artifact(carryover["artifact"])
        if carryover["artifact"]["kind"] != "phase03_budget_carryover":
            raise ValueError("inventory budget carryover artifact kind is invalid")
        for key in (
            "truth_requests_consumed",
            "unique_product_pairs_consumed",
            "product_bytes_consumed",
        ):
            if type(carryover[key]) is not int or carryover[key] < 0:
                raise ValueError("inventory budget carryover counter is invalid")
        lower_bound = carryover["truth_requests_lower_bound"]
        if lower_bound is not None and (
            type(lower_bound) is not int
            or not 0 <= lower_bound <= carryover["truth_requests_consumed"]
        ):
            raise ValueError("inventory budget carryover request lower bound is invalid")
        if type(carryover["truth_requests_exact"]) is not bool:
            raise ValueError("inventory budget carryover request exactness is invalid")
        if (
            carryover["truth_requests_exact"]
            and lower_bound is not None
            and lower_bound != carryover["truth_requests_consumed"]
        ):
            raise ValueError("exact inventory request count conflicts with its lower bound")
        accounting = carryover["truth_request_accounting"]
        if accounting is not None and (
            not isinstance(accounting, dict)
            or set(accounting)
            != {
                "prepared_windows",
                "skybot_calls_lower_bound",
                "horizons_error_responses_lower_bound",
                "interrupted_horizons_call_possible",
                "additional_logical_requests_upper_bound",
                "method",
            }
            or any(
                type(accounting[key]) is not int or accounting[key] < 0
                for key in (
                    "prepared_windows",
                    "skybot_calls_lower_bound",
                    "horizons_error_responses_lower_bound",
                    "additional_logical_requests_upper_bound",
                )
            )
            or accounting["additional_logical_requests_upper_bound"]
            > carryover["truth_requests_consumed"]
            or type(accounting["interrupted_horizons_call_possible"]) is not bool
            or not isinstance(accounting["method"], str)
            or not accounting["method"]
        ):
            raise ValueError("inventory budget carryover request accounting is invalid")
        if type(carryover["elapsed_charge_is_upper_bound"]) is not bool:
            raise ValueError("inventory budget carryover elapsed bound flag is invalid")
        for key in (
            "truth_elapsed_seconds_consumed",
            "acquisition_elapsed_seconds_consumed",
        ):
            if (
                type(carryover[key]) not in (int, float)
                or not math.isfinite(carryover[key])
                or carryover[key] < 0
            ):
                raise ValueError("inventory budget carryover time is invalid")
        if (
            not isinstance(carryover["product_pairs"], list)
            or not isinstance(carryover["previous_cache_reused_products"], list)
            or not isinstance(carryover["truth_response_blobs"], list)
            or not isinstance(carryover["limitations"], list)
        ):
            raise ValueError("inventory budget carryover collections are invalid")
        if (
            not isinstance(value["windows"], list)
            or not isinstance(value["truth_requests"], list)
            or not isinstance(value["exclusions"], list)
        ):
            raise ValueError("invalid inventory collections")
        if any(
            not isinstance(item, dict)
            for field in ("windows", "truth_requests", "exclusions")
            for item in value[field]
        ):
            raise ValueError("inventory entries must be objects")
    elif name == "benchmark_inventory" and version in {2, 3, 4}:
        _utc(value["created_at_utc"])
        if (
            value["plan_id"] != "phase-03"
            or value["curation_mode"] != "object_aware_v1"
            or value["status"] not in {"success", "incomplete", "blocked"}
        ):
            raise ValueError("invalid object-aware inventory identity/status")
        for key in ("pool_freeze", "discovery", "exposure_exclusion_list"):
            _artifact(value[key])
        if (
            value["pool_freeze"]["kind"] != "object_pool_freeze"
            or value["discovery"]["kind"] != "benchmark_discovery"
            or value["exposure_exclusion_list"]["kind"] != "phase03_exposure_exclusion_list"
        ):
            raise ValueError("object-aware inventory parent artifact kind is invalid")
        if (
            not isinstance(value["selection_policy"], dict)
            or not isinstance(value["inventory"], list)
            or not isinstance(value["truth_records"], list)
            or not isinstance(value["source_inventory"], dict)
            or not isinstance(value["resource_counters"], dict)
        ):
            raise ValueError("object-aware inventory provenance is incomplete")
        _validate_object_aware_resource_counters(value["resource_counters"])
        for artifact in value["truth_records"]:
            _artifact(artifact)
            if artifact["kind"] != "benchmark_truth":
                raise ValueError("object-aware inventory truth artifact kind is invalid")
        if any(not isinstance(item, dict) for item in value["inventory"]):
            raise ValueError("object-aware inventory rows must be objects")
        if version in {3, 4}:
            binding_kind = (
                "phase03_ibe_tranche2_execution_binding"
                if version == 4
                else "discovery_execution_binding"
            )
            attestation_kind = (
                "phase03_ibe_tranche2_execution_attestation"
                if version == 4
                else "discovery_execution_attestation"
            )
            for key, kind in (
                ("discovery_execution_binding", binding_kind),
                ("discovery_execution_attestation", attestation_kind),
            ):
                _artifact(value[key])
                if value[key]["kind"] != kind:
                    raise ValueError("object-aware inventory execution-binding parent is invalid")
        if version == 4:
            _artifact(value["previous_inventory"])
            if (
                value["previous_inventory"]["kind"] != "benchmark_inventory"
                or not isinstance(value["tranche_provenance"], dict)
                or value["tranche_provenance"].get("tranche1_queue") != [0, 127]
                or value["tranche_provenance"].get("tranche2_queue") != [128, 383]
                or value["tranche_provenance"].get("historical_r6_immutable") is not True
            ):
                raise ValueError("object-aware cumulative tranche provenance is invalid")
            for row in value["inventory"]:
                if row.get("tranche_origin") not in {"tranche1", "tranche2", "not_authorized"}:
                    raise ValueError("object-aware inventory row lacks tranche provenance")
                if "window" in row and row["tranche_origin"] == "not_authorized":
                    raise ValueError("unqueried physical window cannot be labeled prepared")
    elif name == "benchmark_truth":
        number = value["object_number"]
        if (
            type(number) is not int
            or number <= 0
            or value["observer"] != "I41"
            or not isinstance(value["window_id"], str)
            or not value["window_id"]
            or not isinstance(value["case_id"], str)
            or not value["case_id"]
        ):
            raise ValueError("invalid truth identity or observer")
        if (
            value["coordinate_frame"] != "ICRF"
            or value["time_scale"] != "UTC"
            or not isinstance(value["exposures"], list)
            or len(value["exposures"]) < 4
        ):
            raise ValueError("invalid truth frame or exposure list")
        if (
            not isinstance(value["observer_metadata"], dict)
            or not isinstance(value["eligibility"], dict)
            or not isinstance(value["strata"], list)
        ):
            raise ValueError("truth observer or eligibility evidence is incomplete")
        if value["observer_metadata"].get("synthetic") is not True:
            from indoria.benchmark.truth import (
                MPC_OBSCODES_DOCUMENTATION_URL,
                MPC_OBSCODES_URL,
            )

            observer = value["observer_metadata"]
            source = observer.get("authoritative_source")
            sidecar = source.get("evidence") if isinstance(source, dict) else None
            artifact = source.get("artifact") if isinstance(source, dict) else None
            if (
                not isinstance(source, dict)
                or not isinstance(sidecar, dict)
                or not isinstance(artifact, dict)
                or sidecar.get("source_uri") != MPC_OBSCODES_URL
                or sidecar.get("source_documentation_uri") != MPC_OBSCODES_DOCUMENTATION_URL
                or sidecar.get("request_method") != "GET"
                or sidecar.get("request_body") != {"obscode": "I41"}
                or sidecar.get("response_status") != 200
                or sidecar.get("response_url") != MPC_OBSCODES_URL
                or sidecar.get("media_type") != "application/json"
                or sidecar.get("sha256") != source.get("source_sha256")
                or sidecar.get("size_bytes") != source.get("source_size_bytes")
                or not isinstance(sidecar.get("response_headers"), dict)
                or artifact.get("sha256") != source.get("source_sha256")
                or artifact.get("size_bytes") != source.get("source_size_bytes")
                or artifact.get("kind") != "i41_observatory_code_source"
                or observer.get("mpc_code") != "I41"
                or not isinstance(observer.get("comparison"), dict)
                or not isinstance(observer.get("tolerances"), dict)
            ):
                raise ValueError("I41 authoritative observer evidence is missing or inconsistent")
            _artifact(artifact)
        if not isinstance(value["sources"], list) or not value["sources"]:
            raise ValueError("truth source provenance is required")
        exposure_ids = []
        allowed_exposure_keys = {
            "exposure_id",
            "start_utc",
            "midpoint_utc",
            "end_utc",
            "start_prediction",
            "midpoint_prediction",
            "end_prediction",
        }
        prediction_keys = {
            "time_utc",
            "ra_deg",
            "dec_deg",
            "predicted_v",
            "ra_3sigma_arcsec",
            "dec_3sigma_arcsec",
            "ellipse_major_3sigma_arcsec",
            "ellipse_minor_3sigma_arcsec",
            "ellipse_theta_deg",
            "ellipse_area_3sigma_arcsec2",
            "uncertainty_semantics",
            "coordinate_frame",
            "angular_units",
            "raw_row",
        }
        for exposure in value["exposures"]:
            if (
                not isinstance(exposure, dict)
                or not set(exposure).issubset(allowed_exposure_keys)
                or not {"exposure_id", "midpoint_prediction"}.issubset(exposure)
                or not isinstance(exposure["exposure_id"], str)
                or not exposure["exposure_id"]
            ):
                raise ValueError("invalid truth exposure record")
            exposure_ids.append(exposure["exposure_id"])
            for key in ("start_utc", "midpoint_utc", "end_utc"):
                if key in exposure:
                    _utc(exposure[key])
            for key in ("start_prediction", "midpoint_prediction", "end_prediction"):
                if key not in exposure:
                    continue
                prediction = exposure[key]
                if (
                    not isinstance(prediction, dict)
                    or not {"ra_deg", "dec_deg"}.issubset(prediction)
                    or not set(prediction).issubset(prediction_keys)
                ):
                    raise ValueError("invalid Horizons prediction fields")
                if "time_utc" in prediction:
                    _utc(prediction["time_utc"])
                    exposure_time_key = key.removesuffix("_prediction") + "_utc"
                    if exposure_time_key in exposure:
                        predicted_time = Time(
                            prediction["time_utc"].removesuffix("Z"), format="isot", scale="utc"
                        )
                        exposure_time = Time(
                            exposure[exposure_time_key].removesuffix("Z"),
                            format="isot",
                            scale="utc",
                        )
                        delta = abs((predicted_time.tai - exposure_time.tai).to_value(u.s))
                        if delta > 0.001:
                            raise ValueError("Horizons prediction timestamp mismatch")
                ra, dec = prediction["ra_deg"], prediction["dec_deg"]
                if (
                    type(ra) not in (int, float)
                    or type(dec) not in (int, float)
                    or not math.isfinite(float(ra))
                    or not math.isfinite(float(dec))
                    or not 0 <= float(ra) < 360
                    or not -90 <= float(dec) <= 90
                ):
                    raise ValueError("invalid Horizons coordinate")
                for field in (
                    "predicted_v",
                    "ra_3sigma_arcsec",
                    "dec_3sigma_arcsec",
                    "ellipse_major_3sigma_arcsec",
                    "ellipse_minor_3sigma_arcsec",
                    "ellipse_theta_deg",
                    "ellipse_area_3sigma_arcsec2",
                ):
                    scalar = prediction.get(field)
                    if scalar is not None and (
                        type(scalar) not in (int, float) or not math.isfinite(float(scalar))
                    ):
                        raise ValueError("invalid Horizons uncertainty/magnitude value")
            if exposure["midpoint_prediction"].get("coordinate_frame", "ICRF") != "ICRF":
                raise ValueError("truth prediction coordinate frame differs from ICRF")
        if len(exposure_ids) != len(set(exposure_ids)):
            raise ValueError("duplicate truth exposure identity")
    elif name == "benchmark_freeze" and version == 1:
        _utc(value["created_at_utc"])
        if (
            value["status"] != "success"
            or value["plan_id"] != "phase-03"
            or value["code_dirty"] is not False
            or not isinstance(value["cases"], list)
        ):
            raise ValueError("benchmark freeze must use clean code and list cases")
        if not isinstance(value["code_head"], str) or not re.fullmatch(
            r"[0-9a-f]{40,64}", value["code_head"]
        ):
            raise ValueError("benchmark freeze code identity invalid")
        for key in ("config_sha256", "engine_config_sha256", "truth_sha256", "input_sha256"):
            if not isinstance(value[key], str) or not HASH.fullmatch(value[key]):
                raise ValueError("benchmark freeze hash identity invalid")
        if (
            not isinstance(value["source_inventory"], dict)
            or not isinstance(value["environment"], dict)
            or not isinstance(value["selection_counts"], dict)
            or type(value["minimums_met"]) is not bool
        ):
            raise ValueError("benchmark freeze provenance is incomplete")
        case_ids = []
        for case in value["cases"]:
            if not isinstance(case, dict) or set(case) != {
                "case_id",
                "window_id",
                "bundle",
                "truth",
                "object_number",
                "strata",
            }:
                raise ValueError("invalid frozen benchmark case")
            if (
                not isinstance(case["case_id"], str)
                or not case["case_id"]
                or not isinstance(case["window_id"], str)
                or type(case["object_number"]) is not int
                or case["object_number"] <= 0
                or not isinstance(case["strata"], list)
                or any(not isinstance(tag, str) for tag in case["strata"])
            ):
                raise ValueError("invalid frozen case identity/strata")
            case_ids.append(case["case_id"])
            _artifact(case["bundle"])
            _artifact(case["truth"])
            if (
                case["bundle"]["kind"] != "blind_bundle"
                or case["truth"]["kind"] != "benchmark_truth"
            ):
                raise ValueError("frozen case artifact kinds are invalid")
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("duplicate case ID in benchmark freeze")
    elif name == "benchmark_freeze" and version == 5:
        _utc(value["created_at_utc"])
        if (
            value["status"] != "success"
            or value["plan_id"] != "phase-03"
            or value["curation_mode"] != "cadence_first_v1"
            or value["code_dirty"] is not False
            or value["minimums_met"] is not True
        ):
            raise ValueError("cadence-first input freeze must pass the minimum gate on clean code")
        for key, kind in (
            ("cadence_population_freeze", "phase03_cadence_first_population_freeze"),
            ("cadence_population_commitment", "phase03_cadence_first_population_commitment"),
            ("inventory", "phase03_cadence_first_inventory"),
        ):
            _artifact(value[key])
            if value[key]["kind"] != kind:
                raise ValueError("cadence-first freeze parent kind is invalid")
        for key in (
            "plan_sha256",
            "config_sha256",
            "engine_config_sha256",
            "truth_sha256",
            "input_sha256",
        ):
            if not isinstance(value[key], str) or not HASH.fullmatch(value[key]):
                raise ValueError("cadence-first freeze digest is invalid")
        if (
            not isinstance(value["source_inventory"], dict)
            or not isinstance(value["environment"], dict)
            or not isinstance(value["selection_counts"], dict)
            or not isinstance(value["resource_counters"], dict)
            or not isinstance(value["cases"], list)
        ):
            raise ValueError("cadence-first freeze provenance is incomplete")
        counts = value["selection_counts"]
        if (
            type(counts.get("cases")) is not int
            or counts["cases"] != len(value["cases"])
            or counts["cases"] < 8
            or counts["cases"] > 12
            or type(counts.get("objects")) is not int
            or counts["objects"] < 6
            or type(counts.get("windows")) is not int
            or counts["windows"] < 6
            or type(counts.get("nights")) is not int
            or counts["nights"] < 4
            or not isinstance(counts.get("primary_strata"), list)
            or any(not isinstance(tag, str) for tag in counts["primary_strata"])
            or len(set(counts["primary_strata"])) < 3
            or type(counts.get("bright_clean_cases")) is not int
            or counts["bright_clean_cases"] < 2
        ):
            raise ValueError("cadence-first freeze does not satisfy minimum diversity gates")
        case_ids = []
        for case in value["cases"]:
            if not isinstance(case, dict) or set(case) != {
                "case_id",
                "window_id",
                "bundle",
                "truth",
                "object_number",
                "strata",
            }:
                raise ValueError("invalid cadence-first frozen case")
            if (
                not isinstance(case["case_id"], str)
                or not case["case_id"]
                or not isinstance(case["window_id"], str)
                or type(case["object_number"]) is not int
                or case["object_number"] <= 0
                or not isinstance(case["strata"], list)
                or any(not isinstance(tag, str) for tag in case["strata"])
            ):
                raise ValueError("invalid cadence-first case identity")
            case_ids.append(case["case_id"])
            _artifact(case["bundle"])
            _artifact(case["truth"])
            if (
                case["bundle"]["kind"] != "blind_bundle"
                or case["truth"]["kind"] != "benchmark_truth"
            ):
                raise ValueError("cadence-first frozen case artifacts are invalid")
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("duplicate case ID in cadence-first freeze")
    elif name == "benchmark_freeze" and version in {2, 3, 4}:
        _utc(value["created_at_utc"])
        if (
            value["status"] != "success"
            or value["plan_id"] != "phase-03"
            or value["curation_mode"] != "object_aware_v1"
            or value["code_dirty"] is not False
            or type(value["minimums_met"]) is not bool
            or not value["minimums_met"]
        ):
            raise ValueError("object-aware input freeze must pass minimum gate on clean code")
        for key, kind in (
            ("pool_freeze", "object_pool_freeze"),
            ("discovery", "benchmark_discovery"),
            ("exposure_exclusion_list", "phase03_exposure_exclusion_list"),
        ):
            _artifact(value[key])
            if value[key]["kind"] != kind:
                raise ValueError("object-aware input freeze parent kind is invalid")
        if not isinstance(value["code_head"], str) or not re.fullmatch(
            r"[0-9a-f]{40,64}", value["code_head"]
        ):
            raise ValueError("object-aware freeze code identity is invalid")
        for key in (
            "plan_sha256",
            "config_sha256",
            "engine_config_sha256",
            "truth_sha256",
            "input_sha256",
        ):
            if not isinstance(value[key], str) or not HASH.fullmatch(value[key]):
                raise ValueError("object-aware freeze digest is invalid")
        if (
            not isinstance(value["source_inventory"], dict)
            or not isinstance(value["environment"], dict)
            or not isinstance(value["selection_counts"], dict)
        ):
            raise ValueError("object-aware freeze provenance is incomplete")
        _validate_object_aware_resource_counters(value["resource_counters"])
        _validate_object_freeze_case_fields(value["cases"])
        if version in {3, 4}:
            binding_kind = (
                "phase03_ibe_tranche2_execution_binding"
                if version == 4
                else "discovery_execution_binding"
            )
            attestation_kind = (
                "phase03_ibe_tranche2_execution_attestation"
                if version == 4
                else "discovery_execution_attestation"
            )
            for key, kind in (
                ("discovery_execution_binding", binding_kind),
                ("discovery_execution_attestation", attestation_kind),
            ):
                _artifact(value[key])
                if value[key]["kind"] != kind:
                    raise ValueError("object-aware freeze execution-binding parent is invalid")
        if version == 4:
            _artifact(value["previous_inventory"])
            if (
                value["previous_inventory"]["kind"] != "benchmark_inventory"
                or not isinstance(value["tranche_provenance"], dict)
                or value["tranche_provenance"].get("tranche1_queue") != [0, 127]
                or value["tranche_provenance"].get("tranche2_queue") != [128, 383]
                or value["tranche_provenance"].get("historical_r6_immutable") is not True
            ):
                raise ValueError("object-aware freeze tranche provenance is invalid")
    elif name == "blind_bundle":
        forbidden = {
            "object_number",
            "object_name",
            "designation",
            "predicted_position",
            "ephemeris",
            "truth_path",
            "difficulty_stratum",
        }

        def keys(node):
            if isinstance(node, dict):
                for key, child in node.items():
                    yield str(key).lower()
                    yield from keys(child)
            elif isinstance(node, list):
                for child in node:
                    yield from keys(child)

        if forbidden.intersection(keys(value)):
            raise ValueError("truth-bearing key in blind record")
        _utc(value["created_at_utc"])
        if (
            value["status"] != "success"
            or not isinstance(value["inputs"], list)
            or not value["inputs"]
        ):
            raise ValueError("blind bundle has no input inventory")
        if not isinstance(value["engine_head"], str) or not isinstance(
            value["engine_plan_sha256"], str
        ):
            raise ValueError("blind bundle engine identity invalid")
        for key in ("config", "observation_set"):
            path = Path(value[key])
            if (
                not isinstance(value[key], str)
                or not value[key]
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in value[key]
            ):
                raise ValueError("blind bundle relative path is invalid")
        if not isinstance(value["inputs"], list) or any(
            not isinstance(item, dict) for item in value["inputs"]
        ):
            raise ValueError("blind bundle input inventory is invalid")
        input_paths = []
        for item in value["inputs"]:
            _artifact(item)
            input_paths.append(item["path"])
        if len(input_paths) != len(set(input_paths)) or value["observation_set"] not in input_paths:
            raise ValueError("blind bundle input paths are duplicate or incomplete")
    elif name == "candidate_output_freeze":
        _utc(value["created_at_utc"])
        if value["status"] != "success" or not isinstance(value["case_order"], list):
            raise ValueError("output freeze status/order is invalid")
        if not HASH.fullmatch(value["input_freeze_sha256"]) or not HASH.fullmatch(
            value["aggregate_sha256"]
        ):
            raise ValueError("invalid output freeze digest")
        if not isinstance(value["outputs"], list) or not isinstance(value["cases"], list):
            raise ValueError("output freeze files must be a list")
        case_ids = [item.get("case_id") for item in value["cases"] if isinstance(item, dict)]
        if len(case_ids) != len(value["cases"]) or len(set(case_ids)) != len(case_ids):
            raise ValueError("output freeze case identities are invalid or duplicated")
        if case_ids != value["case_order"] or any(not isinstance(x, str) for x in case_ids):
            raise ValueError("output freeze order does not match case records")
        expected_case_fields = {
            "case_id",
            "status",
            "failure_code",
            "elapsed_seconds",
            "bundle",
            "result",
            "scientific_outputs",
        }
        for case in value["cases"]:
            if set(case) != expected_case_fields or case["status"] not in {"success", "failed"}:
                raise ValueError("malformed output freeze case record")
            if not isinstance(case["case_id"], str) or not case["case_id"]:
                raise ValueError("invalid output freeze case ID")
            if case["failure_code"] is not None and not isinstance(case["failure_code"], str):
                raise ValueError("invalid output freeze failure code")
            if (
                type(case["elapsed_seconds"]) not in (int, float)
                or not math.isfinite(case["elapsed_seconds"])
                or case["elapsed_seconds"] < 0
            ):
                raise ValueError("invalid output freeze case runtime")
            _artifact(case["bundle"])
            _artifact(case["result"])
            if not isinstance(case["scientific_outputs"], list):
                raise TypeError("invalid scientific output list")
            for artifact in case["scientific_outputs"]:
                _artifact(artifact)
            if case["status"] == "success" and (
                case["failure_code"] is not None or not case["scientific_outputs"]
            ):
                raise ValueError("successful output case lacks scientific artifacts")
            if case["status"] == "failed" and case["failure_code"] is None:
                raise ValueError("failed output case requires a failure code")
        for artifact in value["outputs"]:
            _artifact(artifact)
        if value["aggregate_sha256"] != canonical_sha256(
            {"cases": value["cases"], "outputs": value["outputs"]}
        ):
            raise ValueError("candidate output aggregate digest mismatch")
    elif name == "phase03_output_commitment_attestation":
        _utc(value["created_at_utc"])
        if (
            value["status"] != "coordinator_verified"
            or value["plan_id"] != "phase-03"
            or not isinstance(value["verified_by"], str)
            or not value["verified_by"].strip()
        ):
            raise ValueError("output commitment attestation status/plan is invalid")
        if value["planning_ref"] != "refs/heads/main":
            raise ValueError("output commitment must identify private planning main")
        if not HASH.fullmatch(value["plan_sha256"]):
            raise ValueError("output commitment PlanDoc digest is invalid")
        for key in (
            "input_freeze_record_sha256",
            "output_freeze_record_sha256",
            "output_freeze_file_sha256",
            "planning_file_sha256",
            "case_order_sha256",
        ):
            if not isinstance(value[key], str) or not HASH.fullmatch(value[key]):
                raise ValueError("output commitment digest is invalid")
        if value["planning_file_sha256"] != value["output_freeze_file_sha256"]:
            raise ValueError("committed planning file digest differs from output freeze")
        if not isinstance(value["planning_commit_sha"], str) or not re.fullmatch(
            r"[0-9a-f]{40,64}", value["planning_commit_sha"]
        ):
            raise ValueError("output commitment planning commit identity is invalid")
        if not isinstance(value["code_head"], str) or not re.fullmatch(
            r"[0-9a-f]{40,64}", value["code_head"]
        ):
            raise ValueError("output commitment code identity is invalid")
        if (
            not isinstance(value["planning_relative_path"], str)
            or not value["planning_relative_path"]
        ):
            raise ValueError("output commitment planning path is invalid")
        planning_path = Path(value["planning_relative_path"])
        if (
            planning_path.is_absolute()
            or ".." in planning_path.parts
            or "\\" in value["planning_relative_path"]
        ):
            raise ValueError("output commitment planning path is invalid")
    elif name == "blind_case_result":
        if (
            value["schema_version"] != 1
            or not isinstance(value["case_id"], str)
            or not value["case_id"]
        ):
            raise ValueError("blind case result identity is invalid")
        if value["status"] not in {"success", "failed"}:
            raise ValueError("blind case result status is invalid")
        if (value["status"] == "success") != (value["failure_code"] is None):
            raise ValueError("blind case result failure/status mismatch")
        if (
            type(value["elapsed_seconds"]) not in (int, float)
            or not math.isfinite(value["elapsed_seconds"])
            or value["elapsed_seconds"] < 0
        ):
            raise ValueError("blind case result runtime is invalid")
        for key in ("bundle_path", "result_path"):
            path = Path(value[key])
            if not isinstance(value[key], str) or path.is_absolute() or ".." in path.parts:
                raise ValueError("blind case result path is invalid")
        if not isinstance(value["scientific_outputs"], list) or any(
            not isinstance(x, dict)
            or set(x) != {"path", "kind", "media_type", "size_bytes", "sha256"}
            or type(x.get("size_bytes")) is not int
            or x["size_bytes"] < 0
            or not isinstance(x.get("sha256"), str)
            or not HASH.fullmatch(x["sha256"])
            for x in value["scientific_outputs"]
        ):
            raise ValueError("blind case scientific output inventory is invalid")
        if value["status"] == "success" and not isinstance(value["engine_result"], dict):
            raise ValueError("successful blind case lacks engine result")
        if (
            not isinstance(value["process"], dict)
            or value["process"].get("vault_mount") is not False
            or value["process"].get("network_namespace") != "unshared"
        ):
            raise ValueError("blind case isolation evidence is incomplete")
    elif name == "benchmark_scores":
        _utc(value["created_at_utc"])
        if value["status"] not in {"success", "incomplete"}:
            raise ValueError("score status is invalid")
        if not HASH.fullmatch(value["input_freeze_sha256"]) or not HASH.fullmatch(
            value["output_freeze_sha256"]
        ):
            raise ValueError("scores must link both freezes")
        _artifact(value["input_freeze_artifact"])
        _artifact(value["output_freeze_artifact"])
        _artifact(value["output_commitment_attestation_artifact"])
        if (
            value["input_freeze_artifact"]["kind"] != "benchmark_freeze"
            or value["output_freeze_artifact"]["kind"] != "candidate_output_freeze"
            or value["output_commitment_attestation_artifact"]["kind"]
            != "phase03_output_commitment_attestation"
        ):
            raise ValueError("score parent artifact kinds are invalid")
        if (
            not isinstance(value["denominators"], dict)
            or not isinstance(value["metrics"], dict)
            or not isinstance(value["metrics_by_stratum"], dict)
            or not isinstance(value["metrics_by_object"], dict)
            or not isinstance(value["failures"], list)
            or not isinstance(value["case_scores"], list)
            or not isinstance(value["limitations"], list)
        ):
            raise ValueError("invalid score collections")
        if any(type(v) is not int or v < 0 for v in value["denominators"].values()):
            raise ValueError("score denominators must be nonnegative integers")
        if any(
            v is not None and (type(v) not in (int, float) or not math.isfinite(float(v)))
            for v in value["metrics"].values()
        ):
            raise ValueError("score metrics must be finite or unavailable")
        for collection in (value["metrics_by_stratum"], value["metrics_by_object"]):
            if any(
                not isinstance(key, str) or not isinstance(item, dict)
                for key, item in collection.items()
            ):
                raise ValueError("invalid stratified score summary")
            for item in collection.values():
                if any(
                    type(v) is not int or v < 0
                    for k, v in item.items()
                    if k
                    in {
                        "object_windows",
                        "recovered_object_windows",
                        "truth_appearances",
                        "geometrically_usable_appearances",
                        "raw_detected_appearances",
                        "post_stationarity_detected_appearances",
                    }
                ):
                    raise ValueError("stratified score counts must be nonnegative integers")
                if any(
                    v is not None and (type(v) not in (int, float) or not math.isfinite(float(v)))
                    for k, v in item.items()
                    if k.endswith(("recovery", "completeness", "arcsec"))
                ):
                    raise ValueError("stratified score metrics must be finite or unavailable")
    return value


def _utc(value: Any) -> None:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("record timestamp must be explicit UTC")
    stamp = value.removesuffix("Z")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        try:
            Time(stamp, format="isot", scale="utc")
        except ValueError as error:
            raise ValueError("record timestamp must be explicit UTC") from error
        return
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError("record timestamp must be UTC")


def seal_record(value: dict) -> dict:
    record = dict(value)
    record.pop("record_id", None)
    record["record_id"] = "sha256:" + canonical_sha256(record)
    return validate_record(record)


def verify_artifact(root: Path, record: dict) -> Path:
    _artifact(record)
    p = Path(record["path"])
    if p.is_absolute() or ".." in p.parts or not record["path"]:
        raise ValueError("artifact path must be contained and relative")
    q = root.resolve()
    for part in p.parts:
        q = q / part
        if q.is_symlink():
            raise ValueError("artifact unavailable or symlinked")
    q = q.resolve()
    q.relative_to(root.resolve())
    if not q.is_file():
        raise ValueError("artifact unavailable or symlinked")
    h = hashlib.sha256(q.read_bytes()).hexdigest()
    if q.stat().st_size != record["size_bytes"] or h != record["sha256"]:
        raise ValueError("artifact integrity failure")
    return q
