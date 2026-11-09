"""Offline verification and binding for the frozen cadence-first population."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.cadence_first import (
    CAMPAIGN_ID,
    PLAN_COMMIT,
    PLAN_SHA256,
    RESPONSE_BYTE_CAP,
    ROSTER_QUERY_CAP,
    load_campaign_config,
    load_exclusions,
    load_roster,
    load_schema_evidence,
    metadata_query_params,
    roster_keys,
)
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

CAMPAIGN_ROOT = Path("data/derived/phase03-cadence-first-v1")
CORPUS_PATH = CAMPAIGN_ROOT / "ibe-corpus.json"
POPULATION_PATH = CAMPAIGN_ROOT / "cadence-population.json"
LEDGER_PATH = CAMPAIGN_ROOT / "campaign-budget.json"
SOURCE_COMMITMENT_PATH = CAMPAIGN_ROOT / "ibe-corpus-commitment.json"
HISTORICAL_FREEZE_PATH = CAMPAIGN_ROOT / "cadence-population-freeze.json"
FREEZE_PATH = CAMPAIGN_ROOT / "cadence-population-freeze-execution.json"
POPULATION_COMMITMENT_PATH = CAMPAIGN_ROOT / "population-commitment-execution.json"
RECONCILIATION_PATH = CAMPAIGN_ROOT / "campaign-budget-reconciliation.json"


class CadenceBindingError(ValueError):
    """The retained source corpus cannot be bound to the clean cadence code."""


def _read_json(path: Path, root: Path) -> tuple[dict, dict]:
    if path.is_symlink():
        raise CadenceBindingError("cadence_binding_symlink_rejected")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve())
    value = json.loads(resolved.read_text("utf-8"))
    if not isinstance(value, dict):
        raise CadenceBindingError("cadence_binding_record_not_object")
    digest, size = sha256_file(resolved)
    return value, {
        "path": resolved.relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
    }


def _artifact(root: Path, raw: dict, *, expected_kind: str | None = None) -> Path:
    if not isinstance(raw, dict) or set(raw) != {
        "path",
        "sha256",
        "size_bytes",
        "kind",
        "media_type",
    }:
        raise CadenceBindingError("cadence_binding_artifact_descriptor_invalid")
    if expected_kind is not None and raw["kind"] != expected_kind:
        raise CadenceBindingError("cadence_binding_artifact_kind_invalid")
    path = root / raw["path"]
    if path.is_symlink():
        raise CadenceBindingError("cadence_binding_artifact_symlink_rejected")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve())
    if sha256_file(resolved) != (raw["sha256"], raw["size_bytes"]):
        raise CadenceBindingError("cadence_binding_artifact_digest_mismatch")
    return resolved


def _request_param_map(row: dict) -> dict[str, str]:
    raw = row.get("request_params")
    if not isinstance(raw, list):
        raise CadenceBindingError("cadence_ibe_commitment_params_missing")
    try:
        result = {str(item[0]): str(item[1]) for item in raw}
    except (TypeError, IndexError) as error:
        raise CadenceBindingError("cadence_ibe_commitment_params_invalid") from error
    if len(result) != len(raw):
        raise CadenceBindingError("cadence_ibe_commitment_params_duplicate")
    return result


def _reconcile_budget(root: Path, ledger: dict, corpus: dict, ledger_artifact: dict) -> dict:
    start = ledger.get("active_run_started_utc")
    if start is None:
        if not isinstance(ledger.get("active_seconds_charged"), (int, float)):
            raise CadenceBindingError("cadence_campaign_active_time_invalid")
        return {
            "status": "no_interrupted_active_interval",
            "ledger_before": ledger_artifact,
            "active_seconds_before": float(ledger["active_seconds_charged"]),
            "active_seconds_added": 0.0,
            "active_seconds_after": float(ledger["active_seconds_charged"]),
        }
    try:
        parsed = datetime.fromisoformat(start)
        if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
            raise ValueError
        elapsed = max(0.0, (datetime.now(UTC) - parsed.astimezone(UTC)).total_seconds())
    except (TypeError, ValueError, AttributeError) as error:
        raise CadenceBindingError("cadence_campaign_active_start_invalid") from error
    active_before = float(ledger["active_seconds_charged"])
    # Conservatively charge from the persisted start through recovery. This
    # intentionally includes time after the response corpus was written.
    active_after = active_before + elapsed
    if active_after >= 12 * 3600:
        raise CadenceBindingError("cadence_campaign_active_time_cap_exhausted")
    ledger["active_seconds_charged"] = active_after
    ledger["active_run_started_utc"] = None
    atomic_json(root / LEDGER_PATH, ledger)
    updated_digest, updated_size = sha256_file(root / LEDGER_PATH)
    event = {
        "schema_name": "phase03_cadence_first_budget_reconciliation",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "reason": "metadata_cli_completed_and_sealed_outputs_before_client_close_attribute_error",
        "source_corpus_sha256": sha256_file(root / CORPUS_PATH)[0],
        "source_corpus_active_snapshot_seconds": corpus["budget"][
            "active_seconds_charged_before_close"
        ],
        "ledger_before": ledger_artifact,
        "ledger_after": {
            "path": LEDGER_PATH.as_posix(),
            "sha256": updated_digest,
            "size_bytes": updated_size,
        },
        "active_start_utc": start,
        "reconciled_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "prior_charged_seconds": active_before,
        "conservative_elapsed_seconds_added": elapsed,
        "active_seconds_after": active_after,
        "method": "charge full persisted active interval through offline recovery; do not undercount interruption",
    }
    atomic_json(root / RECONCILIATION_PATH, event)
    event_digest, event_size = sha256_file(root / RECONCILIATION_PATH)
    return {
        "status": "interrupted_interval_conservatively_charged",
        "ledger_before": ledger_artifact,
        "ledger_after": {
            "path": LEDGER_PATH.as_posix(),
            "sha256": updated_digest,
            "size_bytes": updated_size,
        },
        "reconciliation_event": {
            "path": RECONCILIATION_PATH.as_posix(),
            "sha256": event_digest,
            "size_bytes": event_size,
        },
        "active_seconds_before": active_before,
        "active_seconds_added": elapsed,
        "active_seconds_after": active_after,
    }


def freeze_cadence_population(
    root: Path,
    config_path: Path,
    *,
    source_commitment_path: Path = SOURCE_COMMITMENT_PATH,
) -> dict:
    """Verify retained IBE bytes and bind the unchanged truth-free population."""
    root = root.resolve()
    _config, config_sha = load_campaign_config(root, config_path)
    identity = source_identity(root)
    if identity.get("git_dirty") is not False or not isinstance(identity.get("git_head"), str):
        raise CadenceBindingError("cadence_freeze_requires_clean_code")
    if identity["git_head"] == "f43b32c7860dd7aa3054c1e8ffeff1646927c5f8":
        raise CadenceBindingError("cadence_freeze_requires_postcorrection_code")

    roster, roster_artifact = load_roster(root)
    exclusions, exclusions_artifact = load_exclusions(root)
    _schema, schema_artifact = load_schema_evidence(root)
    corpus, corpus_artifact = _read_json(root / CORPUS_PATH, root)
    population, population_artifact = _read_json(root / POPULATION_PATH, root)
    ledger, ledger_artifact = _read_json(root / LEDGER_PATH, root)
    source_commitment, source_commitment_artifact = _read_json(root / source_commitment_path, root)

    # A successor execution binding preserves the previously pushed cadence
    # population freeze as immutable scientific history.  The science membership
    # and order remain those of this exact population; only the clean consumer
    # code identity changes before any truth request.
    predecessor_freeze, predecessor_freeze_artifact = _read_json(
        root / HISTORICAL_FREEZE_PATH, root
    )
    predecessor_commitment, predecessor_commitment_artifact = _read_json(
        root / CAMPAIGN_ROOT / "population-commitment.json", root
    )
    if (
        predecessor_commitment.get("schema_name") != "phase03_cadence_first_population_commitment"
        or predecessor_commitment.get("campaign_id") != CAMPAIGN_ID
        or predecessor_commitment.get("private_remote_verified") is not True
        or predecessor_commitment.get("remote_head")
        != predecessor_commitment.get("commitment_commit")
        or predecessor_commitment.get("freeze_path") != HISTORICAL_FREEZE_PATH.as_posix()
        or predecessor_commitment.get("freeze_sha256") != predecessor_freeze_artifact["sha256"]
        or predecessor_freeze.get("cadence_population", {}).get("sha256")
        != population_artifact["sha256"]
        or predecessor_freeze.get("source_corpus", {}).get("sha256") != corpus_artifact["sha256"]
        or predecessor_freeze.get("truth_or_detector_outcomes_used") is not False
    ):
        raise CadenceBindingError("cadence_predecessor_population_binding_mismatch")

    source_ledger_parent = source_commitment.get("resource_ledger")
    if not isinstance(source_ledger_parent, dict) or not {
        "path",
        "sha256",
        "size_bytes",
    }.issubset(source_ledger_parent):
        raise CadenceBindingError("cadence_source_ledger_parent_invalid")
    source_ledger_descriptor = {
        key: source_ledger_parent[key] for key in ("path", "sha256", "size_bytes")
    }
    reconciliation = predecessor_freeze.get("budget_reconciliation")
    resource_ledger_binding = {
        "status": "source_parent_matches_current_ledger",
        "source_commitment_parent": source_ledger_parent,
        "current_ledger": ledger_artifact,
        "reconciliation_event": None,
    }
    if source_ledger_descriptor != ledger_artifact:
        reconciliation_event_path = root / RECONCILIATION_PATH
        reconciliation_event, reconciliation_event_artifact = _read_json(
            reconciliation_event_path, root
        )
        valid_reconciled_parent = (
            isinstance(reconciliation, dict)
            and reconciliation.get("status") == "interrupted_interval_conservatively_charged"
            and reconciliation.get("ledger_before") == source_ledger_descriptor
            and reconciliation.get("ledger_after") == ledger_artifact
            and reconciliation.get("reconciliation_event", {}).get("sha256")
            == reconciliation_event_artifact["sha256"]
            and reconciliation_event.get("schema_name")
            == "phase03_cadence_first_budget_reconciliation"
            and reconciliation_event.get("campaign_id") == CAMPAIGN_ID
            and reconciliation_event.get("ledger_before") == source_ledger_descriptor
            and reconciliation_event.get("ledger_after") == ledger_artifact
            and reconciliation_event.get("source_corpus_sha256") == corpus_artifact["sha256"]
            and reconciliation_event.get("method")
            == "charge full persisted active interval through offline recovery; do not undercount interruption"
            and ledger.get("active_run_started_utc") is None
            and ledger.get("ibe_logical_requests_charged")
            == source_commitment.get("resource_ledger", {}).get("ibe_logical_requests_charged")
            and ledger.get("source_response_bytes_charged")
            == source_commitment.get("resource_ledger", {}).get("source_response_bytes_charged")
            and ledger.get("active_seconds_charged")
            == reconciliation_event.get("active_seconds_after")
        )
        if not valid_reconciled_parent:
            raise CadenceBindingError("cadence_source_ledger_reconciliation_invalid")
        resource_ledger_binding = {
            "status": "previously_reconciled_interrupted_interval",
            "source_commitment_parent": source_ledger_parent,
            "current_ledger": ledger_artifact,
            "reconciliation_event": reconciliation_event_artifact,
        }

    if (
        source_commitment.get("schema_name") != "phase03_cadence_first_ibe_corpus_commitment"
        or source_commitment.get("schema_version") != 1
        or source_commitment.get("campaign_id") != CAMPAIGN_ID
        or source_commitment.get("plan")
        != {
            "path": "plans/PHASE-03-PLAN.md",
            "sha256": PLAN_SHA256,
            "containing_commit": PLAN_COMMIT,
        }
        or source_commitment.get("code_head") != corpus.get("code_head")
        or source_commitment.get("config_sha256") != config_sha
        or source_commitment.get("roster") != corpus.get("roster")
        or source_commitment.get("schema_observation") != corpus.get("schema_observation")
        or source_commitment.get("historical_exclusions") != corpus.get("historical_exclusions")
        or source_commitment.get("source_corpus", {}).get("sha256") != corpus_artifact["sha256"]
        or source_commitment.get("cadence_population", {}).get("sha256")
        != population_artifact["sha256"]
        or source_ledger_parent.get("path") != ledger_artifact["path"]
    ):
        raise CadenceBindingError("cadence_source_commitment_parent_mismatch")
    if (
        corpus.get("schema_name") != "phase03_cadence_first_ibe_source_corpus"
        or corpus.get("schema_version") != 1
        or corpus.get("campaign_id") != CAMPAIGN_ID
        or corpus.get("plan_sha256") != PLAN_SHA256
        or corpus.get("plan_containing_commit") != PLAN_COMMIT
        or corpus.get("code_dirty") is not False
        or corpus.get("config_sha256") != config_sha
        or corpus.get("inventory_complete") is not True
        or corpus.get("truth_or_detector_outputs_consulted") is not False
        or corpus.get("request_order")
        != [[key.utc_date, key.field_id] for key in roster_keys(roster)]
        or len(corpus.get("requests", [])) != ROSTER_QUERY_CAP
    ):
        raise CadenceBindingError("cadence_source_corpus_identity_or_completeness_invalid")

    sealed_requests = source_commitment.get("requests")
    if not isinstance(sealed_requests, list) or len(sealed_requests) != ROSTER_QUERY_CAP:
        raise CadenceBindingError("cadence_source_commitment_request_count_invalid")
    expected_requests = list(
        zip(roster_keys(roster), corpus["requests"], sealed_requests, strict=True)
    )
    for key, raw, sealed in expected_requests:
        params = _request_param_map(sealed)
        expected_params = metadata_query_params(
            key,
            next(
                (float(row["ra_deg"]), float(row["dec_deg"]))
                for row in roster["roster"]
                if str(row["utc_date"]) == key.utc_date and int(row["field_id"]) == key.field_id
            ),
        )
        if (
            (raw.get("utc_date"), int(raw.get("field_id"))) != (key.utc_date, key.field_id)
            or sealed.get("utc_date") != key.utc_date
            or sealed.get("field_id") != key.field_id
            or raw.get("status") != "complete_nonempty"
            or sealed.get("status") != "complete_nonempty"
            or raw.get("http_status") != 200
            or sealed.get("http_status") != 200
            or sealed.get("request_key") != raw.get("request_key")
            or sealed.get("request_key") != raw.get("request_evidence", {}).get("request_key")
            or params != expected_params
            or "programid" in params["WHERE"].lower()
            or "programid" in params["COLUMNS"].lower()
            or raw.get("response") != sealed.get("response")
        ):
            raise CadenceBindingError("cadence_source_request_scope_or_response_mismatch")
        _artifact(root, raw["response"], expected_kind="ibe_science_metadata_csv")

    if (
        population.get("schema_name") != "phase03_cadence_first_population"
        or population.get("schema_version") != 1
        or population.get("campaign_id") != CAMPAIGN_ID
        or population.get("plan_sha256") != PLAN_SHA256
        or population.get("truth_free") is not True
        or population.get("detector_outputs_consulted") is not False
        or population.get("roster_key_count") != ROSTER_QUERY_CAP
        or population.get("field_night_group_count") != 123
        or population.get("metadata_product_row_count") != corpus.get("parsed_row_count")
        or population.get("frozen_window_count") != len(population.get("frozen_windows", []))
        or population.get("source_corpus", {}).get("sha256") != corpus_artifact["sha256"]
        or population.get("roster", {}).get("sha256") != roster_artifact["sha256"]
        or population.get("exclusion_list", {}).get("sha256") != exclusions_artifact["sha256"]
        or population.get("source_schema", {}).get("sha256") != schema_artifact["sha256"]
    ):
        raise CadenceBindingError("cadence_population_freeze_fields_invalid")
    if len(exclusions) != source_commitment["cadence_population"].get(
        "historical_exclusion_identity_count", len(exclusions)
    ):
        raise CadenceBindingError("cadence_population_exclusion_identity_mismatch")
    for window in population["frozen_windows"]:
        if (
            window.get("status") != "scheduled"
            or len(window.get("ordered_exposure_ids", [])) != 6
            or not window.get("alternatives")
            or any(len(alt.get("product_identities", [])) != 6 for alt in window["alternatives"])
        ):
            raise CadenceBindingError("cadence_population_window_contract_invalid")

    if (
        ledger.get("schema_name") != "phase03_cadence_first_campaign_budget"
        or ledger.get("schema_version") != 1
        or ledger.get("campaign_id") != CAMPAIGN_ID
        or ledger.get("code_head") != corpus.get("code_head")
        or ledger.get("ibe_logical_requests_charged") != ROSTER_QUERY_CAP
        or ledger.get("source_response_bytes_charged")
        != corpus["budget"]["source_response_bytes_charged"]
        or ledger.get("source_response_bytes_charged") > RESPONSE_BYTE_CAP
        or set(ledger.get("requests", {}))
        != {row.get("request_key") for row in corpus.get("requests", [])}
        or any(
            ledger["requests"].get(row.get("request_key"), {}).get("status") != "complete_nonempty"
            for row in corpus.get("requests", [])
        )
    ):
        raise CadenceBindingError("cadence_metadata_budget_identity_invalid")
    reconciliation = _reconcile_budget(root, ledger, corpus, ledger_artifact)

    freeze = {
        "schema_name": "phase03_cadence_first_population_freeze",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "truth_free_frozen_waiting_for_private_remote_commitment",
        "plan_sha256": PLAN_SHA256,
        "plan_containing_commit": PLAN_COMMIT,
        "code_head": identity["git_head"],
        "source_acquisition_code_head": corpus["code_head"],
        "code_dirty": False,
        "config_sha256": config_sha,
        "source_corpus_commitment": {
            **source_commitment_artifact,
            "planning_commit": "c202f7a1d0ce78e810b50869561a2aaf9bf9a451",
        },
        "source_corpus": corpus_artifact,
        "cadence_population": population_artifact,
        "roster": roster_artifact,
        "schema_observation": schema_artifact,
        "historical_exclusions": exclusions_artifact,
        "budget_reconciliation": reconciliation,
        "resource_ledger_binding": resource_ledger_binding,
        "counters": {
            "ibe_logical_requests": ledger["ibe_logical_requests_charged"],
            "source_response_bytes": ledger["source_response_bytes_charged"],
            "active_seconds": ledger["active_seconds_charged"],
            "field_night_groups": population["field_night_group_count"],
            "scheduled_windows": population["frozen_window_count"],
            "detector_alternatives": source_commitment["cadence_population"][
                "detector_alternative_count"
            ],
        },
        "truth_or_detector_outcomes_used": False,
        "historical_object_aware_cases_included": False,
    }
    freeze["successor_binding"] = {
        "kind": "pre_truth_execution_binding",
        "reason": "cadence_membership_source_contract_corrected_without_changing_frozen_population",
        "predecessor_freeze": predecessor_freeze_artifact,
        "predecessor_commitment": predecessor_commitment_artifact,
        "predecessor_remote_head": predecessor_commitment["remote_head"],
        "scientific_population_unchanged": True,
        "population_sha256": population_artifact["sha256"],
    }
    successor_path = root / FREEZE_PATH
    if successor_path.exists():
        raise CadenceBindingError("cadence_successor_freeze_is_immutable")
    atomic_json(successor_path, freeze)
    digest, size = sha256_file(successor_path)
    return {
        "campaign_id": CAMPAIGN_ID,
        "status": freeze["status"],
        "freeze": {"path": FREEZE_PATH.as_posix(), "sha256": digest, "size_bytes": size},
        "plan_sha256": PLAN_SHA256,
        "code_head": identity["git_head"],
        "source_corpus_sha256": corpus_artifact["sha256"],
        "source_corpus_commitment_sha256": source_commitment_artifact["sha256"],
        "cadence_windows": population["frozen_window_count"],
        "cadence_alternatives": freeze["counters"]["detector_alternatives"],
        "ibe_requests": ledger["ibe_logical_requests_charged"],
        "archive_or_truth_requests": 0,
    }


def validate_private_population_commitment(
    root: Path, *, current_code_head: str, freeze_sha256: str
) -> dict:
    """Require a copied planning commitment before any truth-service call."""
    path = root / POPULATION_COMMITMENT_PATH
    value, artifact = _read_json(path, root)
    freeze, freeze_artifact = _read_json(root / FREEZE_PATH, root)
    if (
        value.get("schema_name") != "phase03_cadence_first_population_commitment"
        or value.get("schema_version") != 1
        or value.get("campaign_id") != CAMPAIGN_ID
        or value.get("plan_sha256") != PLAN_SHA256
        or value.get("plan_containing_commit") != PLAN_COMMIT
        or value.get("code_head") != current_code_head
        or freeze.get("code_head") != current_code_head
        or freeze_artifact["sha256"] != freeze_sha256
        or value.get("freeze_sha256") != freeze_sha256
        or value.get("private_remote_verified") is not True
        or value.get("commitment_commit") != value.get("remote_head")
        or not isinstance(value.get("commitment_commit"), str)
        or len(value["commitment_commit"]) != 40
    ):
        raise CadenceBindingError("cadence_population_lacks_verified_private_commitment")
    return {**value, "artifact": artifact}
