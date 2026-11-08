"""Frozen SBDB population and deterministic numbered-asteroid sampling."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indoria.benchmark.config import BenchmarkConfig
from indoria.benchmark.discovery_client import SBDB_URL, DiscoveryClient
from indoria.benchmark.exclusions import load_exposure_exclusions
from indoria.benchmark.schemas import seal_record, validate_record
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

SBDB_FIELDS = ("spkid", "pdes", "kind", "neo", "H", "condition_code", "class")
H_BINS: tuple[tuple[str, float | None, float, bool, bool], ...] = (
    ("H_lt_10", None, 10.0, False, False),
    ("H_10_14", 10.0, 14.0, True, False),
    ("H_14_18", 14.0, 18.0, True, False),
    ("H_18_22", 18.0, 22.0, True, True),
)


class ObjectPoolError(ValueError):
    """A source or sampling-frame discrepancy that must stop this campaign."""


def _without_created_identity(record: dict) -> dict:
    value = dict(record)
    value.pop("record_id", None)
    value.pop("created_at_utc", None)
    return value


def _reseal_with_pool_artifact(freeze: dict, pool_path: Path) -> dict:
    value = dict(freeze)
    value.pop("record_id", None)
    pool_digest, pool_size = sha256_file(pool_path)
    value["pool_record_sha256"] = pool_digest
    value["pool_record"] = {
        "path": freeze["pool_record"]["path"],
        "sha256": pool_digest,
        "size_bytes": pool_size,
        "kind": "benchmark_object_pool",
        "media_type": "application/json",
    }
    return seal_record(value)


def _existing_object_pool(
    root: Path,
    config: BenchmarkConfig,
    source: dict,
    exposure_exclusion_list: dict,
    budget,
) -> dict | None:
    """Return a validated immutable Freeze A pair without refreshing SBDB."""
    directory = root / "data/derived/phase03-object-aware-v1/pool"
    pool_path = directory / "benchmark-object-pool.json"
    freeze_path = directory / "object-pool-freeze.json"
    if not pool_path.exists() and not freeze_path.exists():
        return None
    if not pool_path.is_file() or not freeze_path.is_file():
        raise ObjectPoolError("object_pool_freeze_parent_missing")
    pool = validate_record(json.loads(pool_path.read_text("utf-8")), "benchmark_object_pool")
    freeze = validate_record(json.loads(freeze_path.read_text("utf-8")), "object_pool_freeze")
    expected_config_sha = config.sha256
    if (
        pool["campaign_id"] != "phase03-object-aware-v1"
        or freeze["campaign_id"] != "phase03-object-aware-v1"
        or pool["plan_sha256"] != config.raw["plan"]["sha256"]
        or freeze["plan_sha256"] != config.raw["plan"]["sha256"]
        or freeze["config_sha256"] != expected_config_sha
        or pool["code_head"] != source["git_head"]
        or freeze["code_head"] != source["git_head"]
        or pool["code_source_inventory"] != source["source_inventory"]
        or pool["exposure_exclusion_list"] != exposure_exclusion_list
        or freeze["exposure_exclusion_list"] != exposure_exclusion_list
    ):
        raise ObjectPoolError("immutable_object_pool_provenance_conflict")
    if freeze["pool_record"]["path"] != pool_path.relative_to(root).as_posix():
        raise ObjectPoolError("object_pool_freeze_parent_path_mismatch")
    if sha256_file(pool_path) != (
        freeze["pool_record"]["sha256"],
        freeze["pool_record"]["size_bytes"],
    ):
        raise ObjectPoolError("object_pool_record_publication_mismatch")
    for artifact_key in ("field_artifact", "snapshot_artifact"):
        artifact = pool["source"][artifact_key]
        path = root / artifact["path"]
        if not path.is_file() or sha256_file(path) != (
            artifact["sha256"],
            artifact["size_bytes"],
        ):
            raise ObjectPoolError("object_pool_source_parent_integrity_error")
    if (
        pool["source"]["snapshot_sha256"] != freeze["snapshot_sha256"]
        or pool["sampling"]["population"] != freeze["population"]
        or len(pool["objects"]) != freeze["selected_object_count"]
        or not isinstance(freeze["minimums_met"], bool)
    ):
        raise ObjectPoolError("immutable_object_pool_parent_conflict")
    request_evidence = freeze["request_evidence"]
    if not isinstance(request_evidence, list) or len(request_evidence) != 2:
        raise ObjectPoolError("object_pool_request_evidence_invalid")
    expected_requests = {
        hashlib.sha256(
            json.dumps([SBDB_URL, params], ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(): params
        for params in (sbdb_info_params(), sbdb_data_params(config))
    }
    if budget.state["logical_requests"]["sbdb"] != 2:
        raise ObjectPoolError("campaign_budget_sbdb_request_count_conflict")
    for evidence in request_evidence:
        key = evidence.get("request_key")
        request = budget.request_record(key) if isinstance(key, str) else None
        params = expected_requests.get(key)
        if (
            request is None
            or request.get("status") != "success"
            or request.get("service") != "sbdb"
            or request.get("request_url") != SBDB_URL
            or request.get("request_params") != [list(pair) for pair in params]
            or evidence.get("response_sha256") != request.get("response_sha256")
            or evidence.get("response_path") != request.get("response_path")
        ):
            raise ObjectPoolError("campaign_budget_sbdb_request_evidence_conflict")
    if {item.get("request_key") for item in request_evidence} != set(expected_requests):
        raise ObjectPoolError("object_pool_request_identity_conflict")
    return {
        "pool_record": {
            "path": pool_path.relative_to(root).as_posix(),
            "sha256": sha256_file(pool_path)[0],
            "size_bytes": pool_path.stat().st_size,
        },
        "pool_freeze": {
            "path": freeze_path.relative_to(root).as_posix(),
            "sha256": sha256_file(freeze_path)[0],
            "size_bytes": freeze_path.stat().st_size,
        },
        "status": freeze["status"],
        "minimums_met": freeze["minimums_met"],
        "selected_objects": freeze["selected_object_count"],
        "selected_neo_objects": freeze["selected_neo_count"],
        "reported_total_count": freeze["reported_total_count"],
        "snapshot_rows": freeze["snapshot_rows_returned"],
        "request_evidence": freeze["request_evidence"],
        "resumed": True,
    }


def sbdb_info_params() -> list[tuple[str, str]]:
    return [("info", "field")]


def sbdb_data_params(config: BenchmarkConfig) -> list[tuple[str, str]]:
    pool = config.raw["object_pool"]
    return [
        ("fields", ",".join(SBDB_FIELDS)),
        ("sb-kind", "a"),
        ("sb-ns", "n"),
        ("sort", "spkid"),
        ("limit", str(pool["max_rows"])),
        ("full-prec", "true"),
    ]


def _decode_json(body: bytes, label: str) -> dict:
    if (
        not isinstance(body, bytes)
        or not body
        or body.lstrip().lower().startswith((b"<!doctype html", b"<html"))
    ):
        raise ObjectPoolError(f"sbdb_{label}_not_json")
    try:
        value = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ObjectPoolError(f"sbdb_{label}_json_invalid") from error
    if not isinstance(value, dict) or value.get("error"):
        raise ObjectPoolError(f"sbdb_{label}_error_response")
    signature = value.get("signature")
    if (
        not isinstance(signature, dict)
        or not isinstance(signature.get("source"), str)
        or "sbdb" not in signature["source"].casefold()
        or not isinstance(signature.get("version"), (str, int, float))
    ):
        raise ObjectPoolError(f"sbdb_{label}_signature_invalid")
    return value


def parse_sbdb_field_response(body: bytes) -> dict:
    value = _decode_json(body, "field")
    info = value.get("info")
    if not isinstance(info, dict) or not isinstance(info.get("field"), dict):
        raise ObjectPoolError("sbdb_field_description_missing")
    found: dict[str, Any] = {}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("name"), str):
                name = node["name"]
                units = node.get("units")
                if name in found and found[name] != units:
                    raise ObjectPoolError("sbdb_field_definition_conflict")
                found[name] = units
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(info["field"])
    missing = sorted(set(SBDB_FIELDS) - set(found))
    # The SBDB `info=field` response currently omits `kind`, although the
    # official field table defines it and the exact query response returns it.
    # Keep that source discrepancy explicit instead of inventing a descriptor.
    if missing not in ([], ["kind"]):
        raise ObjectPoolError("sbdb_required_fields_missing:" + ",".join(missing))
    expected_units = {
        "spkid": None,
        "pdes": None,
        "kind": None,
        "neo": "Y/N",
        "H": None,
        "condition_code": None,
        "class": None,
    }
    if any(found[name] != expected_units[name] for name in expected_units if name in found):
        raise ObjectPoolError("sbdb_unexpected_required_field_units")
    return {
        "signature": value["signature"],
        "fields": {name: found[name] for name in SBDB_FIELDS if name in found},
        "documented_fields_missing_from_info": missing,
    }


def _positive_integer(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.isdecimal():
        number = int(value)
        return number if number > 0 else None
    return None


def _finite_h(value: Any) -> float | None:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _condition_code(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return None


def parse_sbdb_snapshot(body: bytes, *, max_rows: int) -> dict:
    value = _decode_json(body, "data")
    fields = value.get("fields")
    if fields != list(SBDB_FIELDS):
        raise ObjectPoolError("sbdb_snapshot_fields_drift")
    rows = value.get("data")
    count = value.get("count")
    if type(count) not in (int, str):
        raise ObjectPoolError("sbdb_snapshot_total_count_missing")
    try:
        total_count = int(count)
    except (TypeError, ValueError) as error:
        raise ObjectPoolError("sbdb_snapshot_total_count_invalid") from error
    if total_count < 0 or total_count > 2**63 - 1:
        raise ObjectPoolError("sbdb_snapshot_total_count_invalid")
    if not isinstance(rows, list) or len(rows) > max_rows:
        raise ObjectPoolError("sbdb_snapshot_rows_invalid")
    expected_rows = min(total_count, max_rows)
    if len(rows) != expected_rows:
        raise ObjectPoolError("sbdb_snapshot_truncated_or_incomplete")
    parsed: list[dict] = []
    by_spkid: dict[str, dict] = {}
    by_number: dict[int, str] = {}
    duplicate_identical = 0
    for raw in rows:
        if isinstance(raw, dict):
            if set(raw) != set(SBDB_FIELDS):
                raise ObjectPoolError("sbdb_snapshot_row_fields_drift")
            row = [raw[name] for name in SBDB_FIELDS]
        elif isinstance(raw, list) and len(raw) == len(SBDB_FIELDS):
            row = raw
        else:
            raise ObjectPoolError("sbdb_snapshot_row_invalid")
        item = dict(zip(SBDB_FIELDS, row, strict=True))
        spkid = item["spkid"]
        if type(spkid) is int and spkid > 0:
            spkid = str(spkid)
        elif (
            isinstance(spkid, str)
            and spkid.isdecimal()
            and str(int(spkid)) == spkid
            and int(spkid) > 0
        ):
            pass
        else:
            raise ObjectPoolError("sbdb_snapshot_spkid_invalid")
        item["spkid"] = spkid
        prior = by_spkid.get(spkid)
        if prior is not None:
            if prior != item:
                raise ObjectPoolError("sbdb_snapshot_conflicting_spkid")
            duplicate_identical += 1
            continue
        number = _positive_integer(item["pdes"])
        if number is not None:
            previous_spkid = by_number.get(number)
            if previous_spkid is not None and previous_spkid != spkid:
                raise ObjectPoolError("sbdb_snapshot_ambiguous_number_mapping")
            by_number[number] = spkid
        by_spkid[spkid] = item
        parsed.append(item)
    if duplicate_identical:
        raise ObjectPoolError("sbdb_snapshot_duplicate_spkid_rows")
    if len(by_spkid) != expected_rows:
        raise ObjectPoolError("sbdb_snapshot_row_count_mismatch")
    return {
        "signature": value["signature"],
        "reported_total_count": total_count,
        "row_limit": max_rows,
        "rows_returned": len(parsed),
        "rows": parsed,
    }


def _hash_rank(number: int, prefix: str) -> str:
    return hashlib.sha256(f"{prefix}{number}".encode("ascii")).hexdigest()


def select_object_pool(snapshot: dict, config: BenchmarkConfig) -> dict:
    """Filter the complete bounded snapshot and apply the fixed H/NEO hash quotas."""
    rules = config.raw["object_pool"]
    eligible: list[dict] = []
    exclusion_counts: Counter[str] = Counter()
    for row in snapshot["rows"]:
        reasons = []
        number = _positive_integer(row["pdes"])
        h_value = _finite_h(row["H"])
        condition = _condition_code(row["condition_code"])
        if row["kind"] != "an":
            reasons.append("not_numbered_asteroid")
        if number is None:
            reasons.append("unresolved_or_non_numeric_primary_designation")
        if h_value is None:
            reasons.append("missing_or_invalid_absolute_magnitude")
        elif h_value > rules["eligible_max_h"]:
            reasons.append("absolute_magnitude_above_22")
        if condition is None or not 0 <= condition <= rules["max_condition_code"]:
            reasons.append("condition_code_outside_0_2")
        if row["neo"] not in ("Y", "N"):
            reasons.append("neo_flag_missing_or_invalid")
        if reasons:
            exclusion_counts.update(reasons)
            continue
        eligible.append(
            {
                "spkid": row["spkid"],
                "number": number,
                "kind": row["kind"],
                "neo": row["neo"],
                "H": h_value,
                "condition_code": condition,
                "class": row["class"],
                "hash_rank": _hash_rank(number, rules["hash_prefix"]),
            }
        )
    eligible.sort(key=lambda row: (row["hash_rank"], row["number"]))
    selected: dict[int, dict] = {}
    bin_counts = {}
    bin_shortfalls = {}
    targets = rules["h_bin_targets"]
    for index, (label, lower, upper, include_lower, include_upper) in enumerate(H_BINS):

        def in_bin(
            row: dict,
            *,
            bin_lower=lower,
            bin_upper=upper,
            bin_include_lower=include_lower,
            bin_include_upper=include_upper,
        ) -> bool:
            value = row["H"]
            lower_ok = bin_lower is None or (
                value >= bin_lower if bin_include_lower else value > bin_lower
            )
            upper_ok = value <= bin_upper if bin_include_upper else value < bin_upper
            return lower_ok and upper_ok

        members = [row for row in eligible if in_bin(row)]
        chosen = members[: targets[index]]
        for row in chosen:
            item = selected.setdefault(row["number"], {**row, "sampling_roles": []})
            item["sampling_roles"].append(label)
        bin_counts[label] = len(chosen)
        bin_shortfalls[label] = max(0, targets[index] - len(chosen))
    remaining_neo = [row for row in eligible if row["neo"] == "Y" and row["number"] not in selected]
    for row in remaining_neo[:16]:
        item = selected.setdefault(row["number"], {**row, "sampling_roles": []})
        item["sampling_roles"].append("neo_additional")
    pool = sorted(selected.values(), key=lambda row: (row["hash_rank"], row["number"]))
    neo_count = sum(row["neo"] == "Y" for row in pool)
    minimums_met = (
        len(pool) >= rules["min_selected_objects"] and neo_count >= rules["min_neo_objects"]
    )
    return {
        "objects": pool,
        "population": {
            "reported_total_count": snapshot["reported_total_count"],
            "row_limit": snapshot["row_limit"],
            "rows_returned": snapshot["rows_returned"],
            "sampled_rows": len(snapshot["rows"]),
            "eligible_rows": len(eligible),
            "excluded_rows": len(snapshot["rows"]) - len(eligible),
            "exclusion_counts": dict(sorted(exclusion_counts.items())),
            "h_bin_selected_counts": bin_counts,
            "h_bin_shortfalls": bin_shortfalls,
            "neo_selected_count": neo_count,
            "neo_additional_available": len(remaining_neo),
            "selected_count": len(pool),
            "minimums_met": minimums_met,
            "minimum_shortfalls": {
                "objects": max(0, rules["min_selected_objects"] - len(pool)),
                "neo_objects": max(0, rules["min_neo_objects"] - neo_count),
            },
            "sampling_frame_description": "first bounded SBDB numbered-asteroid result ordered by SPK-ID; not a complete-population claim",
        },
    }


def build_pool_records(
    *,
    root: Path,
    config: BenchmarkConfig,
    field_evidence: dict,
    data_evidence: dict,
    fields_artifact: dict,
    data_artifact: dict,
    code_head: str,
    code_source_inventory: dict,
    environment: dict,
    retrieved_at_utc: str,
    exposure_exclusion_list: dict,
) -> tuple[dict, dict]:
    """Persist strict compact pool/freeze records after raw SBDB bytes are saved."""
    field_path = root / fields_artifact["path"]
    data_path = root / data_artifact["path"]
    if sha256_file(field_path) != (fields_artifact["sha256"], fields_artifact["size_bytes"]):
        raise ObjectPoolError("sbdb_field_artifact_integrity_error")
    if sha256_file(data_path) != (data_artifact["sha256"], data_artifact["size_bytes"]):
        raise ObjectPoolError("sbdb_snapshot_artifact_integrity_error")
    info = parse_sbdb_field_response(field_path.read_bytes())
    snapshot = parse_sbdb_snapshot(
        data_path.read_bytes(), max_rows=config.raw["object_pool"]["max_rows"]
    )
    sampled = select_object_pool(snapshot, config)
    pool_record = seal_record(
        {
            "schema_name": "benchmark_object_pool",
            "schema_version": 1,
            "campaign_id": "phase03-object-aware-v1",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "plan_sha256": config.raw["plan"]["sha256"],
            "status": "success" if sampled["population"]["minimums_met"] else "incomplete",
            "exposure_exclusion_list": exposure_exclusion_list,
            "source": {
                "service": "JPL SBDB Query API",
                "endpoint": SBDB_URL,
                "api_signature": snapshot["signature"],
                "field_signature": info["signature"],
                "retrieved_at_utc": retrieved_at_utc,
                "field_request": field_evidence,
                "snapshot_request": data_evidence,
                "field_artifact": fields_artifact,
                "snapshot_artifact": data_artifact,
                "field_names_and_units": info["fields"],
                "field_documentation_gaps": info["documented_fields_missing_from_info"],
                "snapshot_sha256": data_artifact["sha256"],
            },
            "sampling": {
                "hash_prefix": config.raw["object_pool"]["hash_prefix"],
                "hash_rank_rule": "sha256(ASCII prefix + canonical decimal asteroid number); tie by numeric number",
                "h_bin_targets": config.raw["object_pool"]["h_bin_targets"],
                "neo_additional_target": 16,
                "population": sampled["population"],
            },
            "objects": sampled["objects"],
            "code_head": code_head,
            "code_source_inventory": code_source_inventory,
            "environment": environment,
        }
    )
    pool_bytes = (
        json.dumps(pool_record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")
    pool_digest = hashlib.sha256(pool_bytes).hexdigest()
    pool_record_path = "data/derived/phase03-object-aware-v1/pool/benchmark-object-pool.json"
    freeze_record = seal_record(
        {
            "schema_name": "object_pool_freeze",
            "schema_version": 1,
            "campaign_id": "phase03-object-aware-v1",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "status": pool_record["status"],
            "plan_sha256": config.raw["plan"]["sha256"],
            "code_head": code_head,
            "config_sha256": config.sha256,
            "source_inventory_sha256": hashlib.sha256(
                json.dumps(code_source_inventory, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "pool_record_sha256": pool_digest,
            "pool_record": {
                "path": pool_record_path,
                "sha256": pool_digest,
                "size_bytes": len(pool_bytes),
                "kind": "benchmark_object_pool",
                "media_type": "application/json",
            },
            "snapshot_sha256": data_artifact["sha256"],
            "source_bytes": fields_artifact["size_bytes"] + data_artifact["size_bytes"],
            "reported_total_count": sampled["population"]["reported_total_count"],
            "snapshot_rows_returned": sampled["population"]["rows_returned"],
            "selected_object_count": sampled["population"]["selected_count"],
            "selected_neo_count": sampled["population"]["neo_selected_count"],
            "minimums_met": sampled["population"]["minimums_met"],
            "selected_objects": [
                {
                    "number": row["number"],
                    "spkid": row["spkid"],
                    "kind": row["kind"],
                    "class": row["class"],
                    "H": row["H"],
                    "neo": row["neo"],
                    "condition_code": row["condition_code"],
                    "hash_rank": row["hash_rank"],
                    "sampling_roles": row["sampling_roles"],
                }
                for row in sampled["objects"]
            ],
            "population": sampled["population"],
            "request_evidence": [field_evidence, data_evidence],
            "exposure_exclusion_list": exposure_exclusion_list,
            "exposure_exclusion_identity_count": config.raw["exposure_exclusions"][
                "identity_count"
            ],
            "exposure_exclusion_identity_set_sha256": config.raw["exposure_exclusions"][
                "identity_set_sha256"
            ],
        }
    )
    return pool_record, freeze_record


def run_object_pool(
    root: Path,
    config: BenchmarkConfig,
    *,
    transport=None,
) -> dict:
    """Fetch the fixed two-request SBDB snapshot and publish Freeze A inputs."""
    root = root.resolve()
    if config.curation_mode != "object_aware_v1":
        raise ObjectPoolError("object_pool_requires_object_aware_config")
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise ObjectPoolError("object_pool_requires_clean_committed_code")
    phase02_config = root / config.raw["engine"]["config_path"]
    if sha256_file(phase02_config)[0] != config.raw["engine"]["config_sha256"]:
        raise ObjectPoolError("object_pool_engine_config_digest_mismatch")
    _, exposure_exclusion_list = load_exposure_exclusions(root, config)
    budget_path = root / "data/derived/phase03-object-aware-v1/campaign-budget.json"
    pool_directory = root / "data/derived/phase03-object-aware-v1/pool"
    if (
        (pool_directory / "benchmark-object-pool.json").exists()
        or (pool_directory / "object-pool-freeze.json").exists()
    ) and not budget_path.is_file():
        raise ObjectPoolError("campaign_budget_state_missing_with_immutable_pool")
    from indoria.benchmark.discovery_client import CampaignBudget

    budget = CampaignBudget(root, config)
    try:
        existing = _existing_object_pool(root, config, source, exposure_exclusion_list, budget)
        if existing is not None:
            return existing
        client = DiscoveryClient(root, config, transport=transport, budget=budget)
        try:
            info_path, info_evidence = client.get(SBDB_URL, sbdb_info_params())
            data_path, data_evidence = client.get(SBDB_URL, sbdb_data_params(config))
            if info_path is None or data_path is None:
                raise ObjectPoolError("sbdb_response_body_missing")
            fields_artifact = {
                "path": info_evidence["response_path"],
                "sha256": info_evidence["response_sha256"],
                "size_bytes": info_evidence["response_size_bytes"],
                "kind": "sbdb_field_response",
                "media_type": info_evidence["response_headers"]
                .get("content-type", "application/json")
                .split(";", 1)[0],
            }
            data_artifact = {
                "path": data_evidence["response_path"],
                "sha256": data_evidence["response_sha256"],
                "size_bytes": data_evidence["response_size_bytes"],
                "kind": "sbdb_snapshot_response",
                "media_type": data_evidence["response_headers"]
                .get("content-type", "application/json")
                .split(";", 1)[0],
            }
            # The pool builder verifies and parses these content-addressed responses.
            pool_record, freeze_record = build_pool_records(
                root=root,
                config=config,
                field_evidence=info_evidence,
                data_evidence=data_evidence,
                fields_artifact=fields_artifact,
                data_artifact=data_artifact,
                code_head=source["git_head"],
                code_source_inventory=source["source_inventory"],
                environment=environment_identity(root),
                retrieved_at_utc=max(
                    info_evidence["retrieved_at_utc"], data_evidence["retrieved_at_utc"]
                ),
                exposure_exclusion_list=exposure_exclusion_list,
            )
            directory = root / "data/derived/phase03-object-aware-v1/pool"
            directory.mkdir(parents=True, exist_ok=True)
            pool_path = directory / "benchmark-object-pool.json"
            freeze_path = directory / "object-pool-freeze.json"
            if freeze_path.exists() and not pool_path.exists():
                raise ObjectPoolError("object_pool_freeze_parent_missing")
            if pool_path.exists():
                existing_pool = validate_record(
                    json.loads(pool_path.read_text("utf-8")), "benchmark_object_pool"
                )
                if _without_created_identity(existing_pool) != _without_created_identity(
                    pool_record
                ):
                    raise ObjectPoolError("immutable_object_pool_conflict")
                pool_record = existing_pool
                freeze_record = _reseal_with_pool_artifact(freeze_record, pool_path)
            else:
                atomic_json(pool_path, pool_record)
            if sha256_file(pool_path) != (
                freeze_record["pool_record"]["sha256"],
                freeze_record["pool_record"]["size_bytes"],
            ):
                raise ObjectPoolError("object_pool_record_publication_mismatch")
            if freeze_path.exists():
                existing_freeze = validate_record(
                    json.loads(freeze_path.read_text("utf-8")), "object_pool_freeze"
                )
                if _without_created_identity(existing_freeze) != _without_created_identity(
                    freeze_record
                ):
                    raise ObjectPoolError("immutable_object_pool_freeze_conflict")
                freeze_record = existing_freeze
            else:
                atomic_json(freeze_path, freeze_record)
            return {
                "pool_record": {
                    "path": pool_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(pool_path)[0],
                    "size_bytes": pool_path.stat().st_size,
                },
                "pool_freeze": {
                    "path": freeze_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(freeze_path)[0],
                    "size_bytes": freeze_path.stat().st_size,
                },
                "status": freeze_record["status"],
                "minimums_met": freeze_record["minimums_met"],
                "selected_objects": freeze_record["selected_object_count"],
                "selected_neo_objects": freeze_record["selected_neo_count"],
                "reported_total_count": freeze_record["reported_total_count"],
                "snapshot_rows": freeze_record["snapshot_rows_returned"],
                "request_evidence": [info_evidence, data_evidence],
            }
        finally:
            client.close()
    finally:
        budget.close()
