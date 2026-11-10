"""Bounded recovery of the original cadence-first archive preparation rows.

This module deliberately does not construct a new cadence/truth inventory.  It
seals the exact historical preparation selection and provides the separately
authorized one-product archive service canary.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.benchmark.cadence_binding import CAMPAIGN_ROOT, _read_json
from indoria.benchmark.cadence_execution import (
    ACTIVE_SECONDS_CAP,
    ARCHIVE_PRODUCT_CAP,
    MAX_EXPOSURE_PAIRS,
    MAX_PRODUCT_IDENTITIES,
    RESPONSE_BYTE_CAP,
    BudgetedTruthClient,
    CadenceExecutionBudget,
    _curate_truth_object,
    _load_source_population,
    _metadata_records_by_rows,
    _path_artifact,
    _request_key,
    _select_cadence_cases,
    _serialize_inventory_candidate,
    _sky_evidence_for_schedule,
    _truth_times,
    _utc_now,
    _write_immutable_json,
)
from indoria.benchmark.cadence_first import load_campaign_config
from indoria.benchmark.config import BenchmarkConfig
from indoria.benchmark.curate import (
    _crowding,
    _prepare_window,
    _utc,
)
from indoria.benchmark.schemas import canonical_sha256, seal_record
from indoria.benchmark.truth import (
    HorizonsObserverVerificationError,
    load_i41_observatory_source,
)
from indoria.benchmark.truth_client import TruthClient
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError, IntegrityError
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PLAN_SHA256 = "de4ee6d507355aa6182a90f49b655acf8ab014e3a8f4143083046702787fdc54"
PLAN_COMMIT = "fbe0d6434fe8a814203516713a19aa3b2bbf1003"
HISTORICAL_INVENTORY_SHA256 = "df974a06b36fb2b6dba6131b7a88ccc06d9d711bb7dbdfda6bcb8efa45007f35"
CADENCE_POPULATION_SHA256 = "4cf8c28e0fc0837b6c5d2cce7f48eb6f297b134920dc8b3803c3610ecf59c6ca"
RECOVERY_ROOT = CAMPAIGN_ROOT / "archive-recovery"
INVENTORY_PATH = CAMPAIGN_ROOT / "cadence-first-inventory.json"
QUEUE_PATH = CAMPAIGN_ROOT / "truth-preparation-queue.json"
EXECUTION_BUDGET_PATH = CAMPAIGN_ROOT / "execution-budget.json"
CORRECTED_PREP_ROOT = CAMPAIGN_ROOT / "corrected-preparation"
CONTINUATION_BINDING_PATH = RECOVERY_ROOT / "distinct-preparation" / "binding.json"
CONTINUATION_INVENTORY_PATH = RECOVERY_ROOT / "distinct-preparation" / "cumulative-inventory.json"
DISTINCT_PROGRESS_PATH = RECOVERY_ROOT / "distinct-preparation" / "progress.json"
PREVIOUS_RECOVERY_INVENTORY_PATH = RECOVERY_ROOT / "cumulative-inventory.json"
PREVIOUS_RECOVERY_PROGRESS_PATH = RECOVERY_ROOT / "progress.json"
PREVIOUS_CONTINUATION_BINDING_PATH = RECOVERY_ROOT / "continuation-binding.json"
CANARY_PATH = RECOVERY_ROOT / "canary.json"
CORRECTED_ID = "be15c619b34fb6551aeffcf80891e89912650935fa110a24d2b1d863b0351012"
POSITION_33_ID = "3248cb89d20bb0158cd7286c57064381aa4409d01654c960078ec3dbb430c1f7"


class CadenceArchiveRecoveryError(RuntimeError):
    """The immutable recovery selection or its acquisition authority is invalid."""


class _ExactHorizonsReuse:
    """Reuse any exact retained Horizons request before reserving a new one."""

    def __init__(self, budgeted: BudgetedTruthClient):
        self.budgeted = budgeted
        self.root = budgeted.budget.root
        self.current_operation_id = None

    def request(self, operation_id: str, url: str, params: list[tuple[str, str]]):
        self.current_operation_id = operation_id
        key = _request_key(url, params)
        matches = [
            operation
            for operation in self.budgeted.budget.state.get("operations", {}).values()
            if operation.get("service") == "horizons"
            and operation.get("request_key") == key
            and operation.get("status") == "complete"
        ]
        if matches:
            evidence_rows = [operation.get("request_evidence") for operation in matches]
            if any(not isinstance(evidence, dict) for evidence in evidence_rows):
                raise CadenceArchiveRecoveryError("exact_horizons_parent_evidence_missing")
            identities = {
                (
                    evidence.get("response_path"),
                    evidence.get("response_sha256"),
                    evidence.get("response_size_bytes"),
                )
                for evidence in evidence_rows
            }
            if len(identities) != 1:
                raise CadenceArchiveRecoveryError("exact_horizons_parent_conflict")
            evidence = evidence_rows[0]
            response_path = evidence.get("response_path")
            if not isinstance(response_path, str):
                raise CadenceArchiveRecoveryError("exact_horizons_response_path_missing")
            source_path = self.root / response_path
            if source_path.is_symlink():
                raise CadenceArchiveRecoveryError("exact_horizons_response_symlink_rejected")
            path = source_path.resolve(strict=True)
            path.relative_to(self.root.resolve())
            if sha256_file(path) != (
                evidence.get("response_sha256"),
                evidence.get("response_size_bytes"),
            ):
                raise CadenceArchiveRecoveryError("exact_horizons_response_hash_mismatch")
            return path, evidence
        return self.budgeted.request(operation_id, url, params)

    def get(self, url: str, params: list[tuple[str, str]]):
        operation_id = self.current_operation_id or f"horizons/{_request_key(url, params)}"
        return self.request(operation_id, url, params)


def _artifact(root: Path, path: Path) -> dict:
    digest, size = sha256_file(root / path)
    return {"path": path.as_posix(), "sha256": digest, "size_bytes": size}


def _load_json(root: Path, path: Path) -> tuple[dict, dict]:
    value, artifact = _read_json(root / path, root)
    if not isinstance(value, dict):
        raise CadenceArchiveRecoveryError("recovery_parent_is_not_an_object")
    return value, artifact


def _reuse_completed_window_crowding(
    root: Path,
    *,
    scope: dict,
    schedules: dict,
    rows_by_product: dict,
    source_info: dict,
    metadata_records: dict,
    phase00,
    phase02,
    caps: dict,
    prior_inventory: dict,
    curator_config: BenchmarkConfig,
) -> dict:
    """Recompute one historical window statistic from exact cached products only."""
    from indoria.benchmark.cadence_execution import (
        _cadence_group_key,
        _window_rows,
    )
    from indoria.benchmark.cadence_first import parse_metadata_csv

    queue_row = next(
        row for row in scope["selected_queue_rows"] if row["preparation_id"] == CORRECTED_ID
    )
    schedule = schedules.get(queue_row["schedule_id"])
    if schedule is None:
        raise CadenceArchiveRecoveryError("completed_preparation_schedule_missing")
    rows = _window_rows(schedule, queue_row["alternative"], rows_by_product)
    date, field_id, _filter = schedule["group"]
    metadata_request = next(
        row
        for row in source_info["corpus"]["requests"]
        if row["utc_date"] == date and int(row["field_id"]) == int(field_id)
    )
    caps["all_rows"] = parse_metadata_csv(
        (root / metadata_request["response"]["path"]).read_bytes(),
        _cadence_group_key(date, int(field_id)),
    )
    observation_set, prepared, quality = _prepare_window(
        root,
        rows,
        metadata_records,
        phase00,
        phase02,
        offline=True,
        transport=None,
        caps=caps,
    )
    previous, previous_artifact = _load_json(root, CORRECTED_PREP_ROOT / f"{CORRECTED_ID}.json")
    expected_observation_set = previous.get("observation_set")
    if not isinstance(expected_observation_set, dict):
        raise CadenceArchiveRecoveryError("completed_preparation_observation_parent_missing")
    if canonical_sha256(observation_set.get("exposures")) != canonical_sha256(
        expected_observation_set.get("exposures")
    ) or quality != previous.get("quality"):
        raise CadenceArchiveRecoveryError("completed_cached_preparation_semantics_changed")
    trajectories = []
    for stage in prior_inventory["stage_b"]:
        if stage.get("screen") is None or stage.get("schedule_id") != queue_row["schedule_id"]:
            continue
        if any(
            int(item["alternative"]["ccdid"]) == int(queue_row["alternative"]["ccdid"])
            and int(item["alternative"]["qid"]) == int(queue_row["alternative"]["qid"])
            for item in stage.get("geometry_alternatives", [])
        ):
            trajectories.append(stage["screen"]["midpoint_truth"])
    by_exposure = [[] for _ in prepared]
    for trajectory in trajectories:
        for index, truth_row in enumerate(trajectory):
            by_exposure[index].append(truth_row)
    crowding = _crowding(prepared, by_exposure, curator_config)
    del prepared
    return {
        "preparation_id": CORRECTED_ID,
        "window_id": queue_row["window_id"],
        "physical_window_id": queue_row["schedule_id"],
        "status": "historically_prepared_offline_crowding_reuse",
        "retried": False,
        "source_preparation": previous_artifact,
        "quality": quality,
        "crowding": crowding,
        "product_identities": queue_row["product_tuple"],
        "offline_cache_only": True,
    }


def _reconcile_proposal_outcomes(
    progress_rows: list[dict], selected_candidates: list[dict], prepared_records: dict
) -> list[dict]:
    """Retain durable proposal outcomes and account for unprocessed candidates."""
    outcomes = [outcome for row in progress_rows for outcome in row.get("proposal_outcomes", [])]
    recorded = {
        (row.get("queue_position"), row.get("preparation_id"), row.get("object_number"))
        for row in outcomes
    }
    for item in selected_candidates:
        key = (
            item["original_queue_position"],
            item["preparation_id"],
            item["object_number"],
        )
        if key in recorded:
            continue
        preparation = prepared_records.get(item["preparation_id"], {})
        status = preparation.get("status")
        if status == "preparation_failed":
            outcome_status = "preparation_failed_inherited"
        elif status in {
            "not_attempted_resource_cap",
            "not_attempted_after_resource_or_observer_stop",
        }:
            outcome_status = status
        else:
            outcome_status = "not_attempted_after_resource_or_observer_stop"
        outcomes.append(
            {
                "queue_position": item["original_queue_position"],
                "preparation_id": item["preparation_id"],
                "object_number": item["object_number"],
                "schedule_id": item["schedule_id"],
                "status": outcome_status,
                "failure": preparation.get("reason"),
            }
        )
        recorded.add(key)
    return outcomes


def derive_archive_recovery_binding(root: Path, config_path: Path) -> dict:
    """Describe and validate the exact 31-row recovery before any new request."""
    root = root.resolve()
    config, config_sha = load_campaign_config(root, config_path)
    source = source_identity(root)
    if source.get("git_dirty") is not False or not isinstance(source.get("git_head"), str):
        raise CadenceArchiveRecoveryError("archive_recovery_requires_clean_code")
    if (
        config["plan"]["sha256"]
        != "df91db7ec85fd465d7f32df3d99380fe1072d68e771c09b050f3671854c75fae"
    ):
        raise CadenceArchiveRecoveryError("historical_campaign_config_plan_identity_mismatch")

    source_info, _metadata_records, rows_by_product = _load_source_population(root)
    freeze = source_info["freeze"]
    if (
        sha256_file(source_info["population_path"])[0] != CADENCE_POPULATION_SHA256
        or freeze.get("plan_sha256") != config["plan"]["sha256"]
        or freeze.get("config_sha256") != config_sha
    ):
        raise CadenceArchiveRecoveryError("cadence_population_parent_mismatch")

    inventory, inventory_artifact = _load_json(root, INVENTORY_PATH)
    queue, queue_artifact = _load_json(root, QUEUE_PATH)
    budget, budget_artifact = _load_json(root, EXECUTION_BUDGET_PATH)
    if (
        inventory_artifact["sha256"] != HISTORICAL_INVENTORY_SHA256
        or inventory.get("status") != "availability_blocked"
        or inventory.get("minimums_met") is not False
        or queue.get("truth_or_detector_outcomes_used") is not False
        or queue.get("cadence_freeze_sha256") != source_info["freeze_artifact"]["sha256"]
        or budget.get("campaign_id") != "phase03-cadence-first-v1"
        or budget.get("active_run_started_utc") is not None
        or budget.get("plan_sha256") != config["plan"]["sha256"]
        or budget.get("config_sha256") != config_sha
        or budget.get("logical_requests") != {"ibe": 123, "skybot": 116, "horizons": 146}
        or budget.get("source_response_bytes_charged") != 535489938
        or budget.get("archive_product_attempts_charged") != 196
        or budget.get("archive_product_bytes_charged") != 1590755230
        or len(budget.get("archive_product_pairs", [])) != 49
        or len(budget.get("archive_product_identities", [])) != 82
        or budget.get("active_seconds_charged") < 22119.873394537008
    ):
        raise CadenceArchiveRecoveryError("historical_recovery_parent_or_budget_mismatch")

    queue_rows = queue.get("queue_rows")
    attempts = inventory.get("preparation_attempts")
    if not isinstance(queue_rows, list) or len(queue_rows) != 35 or not isinstance(attempts, list):
        raise CadenceArchiveRecoveryError("historical_preparation_queue_invalid")
    ordered_ids = []
    for row in queue_rows:
        preparation_id = row.get("preparation_id")
        if not isinstance(preparation_id, str):
            raise CadenceArchiveRecoveryError("historical_preparation_identity_missing")
        if preparation_id not in ordered_ids:
            ordered_ids.append(preparation_id)
    if len(ordered_ids) != 32:
        raise CadenceArchiveRecoveryError("historical_selected_preparation_count_mismatch")
    attempts_by_id = {row.get("preparation_id"): row for row in attempts}
    if set(attempts_by_id) != set(ordered_ids):
        raise CadenceArchiveRecoveryError("historical_attempt_set_mismatch")

    corrected_path = CORRECTED_PREP_ROOT / (
        "be15c619b34fb6551aeffcf80891e89912650935fa110a24d2b1d863b0351012-truth-review.json"
    )
    corrected, corrected_artifact = _load_json(root, corrected_path)
    if (
        corrected.get("historical_inventory_modified") is not False
        or corrected.get("new_archive_requests") != 0
        or corrected.get("new_Horizons_logical_requests") != 0
        or corrected.get("candidate_replacement_or_selection_performed") is not False
        or corrected.get("candidate", {}).get("geometrically_usable_midpoints") != 0
    ):
        raise CadenceArchiveRecoveryError("completed_preparation_correction_invalid")
    completed_id = "be15c619b34fb6551aeffcf80891e89912650935fa110a24d2b1d863b0351012"

    transport_failed = []
    for preparation_id in ordered_ids:
        attempt = attempts_by_id[preparation_id]
        if preparation_id == completed_id:
            continue
        reason = str(attempt.get("reason", ""))
        failures = attempt.get("transfer_failures")
        if not reason.startswith("archive_request_failed:") or not isinstance(failures, list):
            raise CadenceArchiveRecoveryError("selected_row_not_proven_terminal_archive_failure")
        if not failures or any(
            not isinstance(failure.get("attempts"), list)
            or not failure["attempts"]
            or not all(item.get("status") == 503 for item in failure["attempts"])
            for failure in failures
        ):
            raise CadenceArchiveRecoveryError("selected_row_failure_not_all_http_503")
        transport_failed.append(preparation_id)
    if len(transport_failed) != 31:
        raise CadenceArchiveRecoveryError("transport_failure_row_count_mismatch")

    first_failed = next(
        preparation_id for preparation_id in ordered_ids if preparation_id in set(transport_failed)
    )
    first_attempt = attempts_by_id[first_failed]
    first_failure = first_attempt["transfer_failures"][0]
    identity = tuple(str(value) for value in first_failure["row_identity"])
    product_kind = str(first_failure["product_kind"])
    product_row = rows_by_product.get(identity)
    if product_row is None or product_kind not in {"science", "mask"}:
        raise CadenceArchiveRecoveryError("first_503_product_identity_not_in_frozen_population")
    url = ScienceExposure(product_row).product_url_for(product_kind)

    # The one corrected row remains evidence in the new cumulative inventory,
    # but its files/truth are not fetched or processed again.
    selected_rows = [
        {
            "preparation_id": value,
            "position": index,
            "status": (
                "completed_geometry_ineligible" if value == completed_id else "terminal_http_503"
            ),
        }
        for index, value in enumerate(ordered_ids, start=1)
    ]
    return {
        "schema_name": "phase03_cadence_first_archive_recovery_binding",
        "schema_version": 1,
        "campaign_id": "phase03-cadence-first-v1",
        "plan": {
            "path": "plans/PHASE-03-PLAN.md",
            "sha256": PLAN_SHA256,
            "containing_commit": PLAN_COMMIT,
        },
        "code": {"repository": "AIndoria/indoria-survey", "clean_head": source["git_head"]},
        "predecessor": {
            "historical_inventory": {"path": INVENTORY_PATH.as_posix(), **inventory_artifact},
            "cadence_population_sha256": CADENCE_POPULATION_SHA256,
            "preparation_queue": queue_artifact,
            "execution_budget": budget_artifact,
            "completed_corrected_row": corrected_artifact,
        },
        "config_sha256": config_sha,
        "selection": {
            "selected_preparation_count": 32,
            "transport_failed_preparation_count": 31,
            "ordered_rows": selected_rows,
            "unauthorized_queue_positions": [33, 34, 35],
            "substitution": False,
        },
        "canary": {
            "preparation_id": first_failed,
            "product_identity": list(identity),
            "product_kind": product_kind,
            "url": url,
            "prior_attempt_statuses": [item["status"] for item in first_failure["attempts"]],
            "prior_attempt_count": len(first_failure["attempts"]),
        },
        "cumulative_baseline": {
            "ibe_logical_requests": 123,
            "skybot_logical_requests": 116,
            "horizons_logical_requests": 146,
            "source_response_bytes": 535489938,
            "archive_product_attempts": 196,
            "archive_product_bytes": 1590755230,
            "unique_exposure_pairs": 49,
            "unique_product_identities": 82,
            "active_seconds": float(budget["active_seconds_charged"]),
        },
        "truth_or_detector_outcomes_used_for_recovery_selection": False,
        "source_requests_added_by_binding": 0,
    }


def write_archive_recovery_binding(root: Path, config_path: Path, output_path: Path) -> dict:
    root = root.resolve()
    output = (root / output_path).resolve()
    output.relative_to(root)
    if output.exists() or output.is_symlink():
        raise CadenceArchiveRecoveryError("archive_recovery_binding_immutable")
    value = derive_archive_recovery_binding(root, config_path)
    atomic_json(output, value)
    return {"path": output.relative_to(root).as_posix(), "sha256": sha256_file(output)[0], **value}


def run_archive_recovery_canary(
    root: Path,
    config_path: Path,
    *,
    binding_path: Path,
    planning_commit: str,
    planning_binding_sha256: str,
    archive_transport=None,
) -> dict:
    """Run exactly the sealed first-product service canary once."""
    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False:
        raise CadenceArchiveRecoveryError("archive_recovery_canary_requires_clean_code")
    binding_path = binding_path.resolve(strict=True)
    binding_path.relative_to(root)
    binding, binding_artifact = _load_json(root, binding_path.relative_to(root))
    recomputed = derive_archive_recovery_binding(root, config_path)
    if (
        binding != recomputed
        or binding.get("plan", {}).get("sha256") != PLAN_SHA256
        or binding.get("plan", {}).get("containing_commit") != PLAN_COMMIT
        or binding.get("code", {}).get("clean_head") != source.get("git_head")
        or len(planning_commit) != 40
        or binding_artifact["sha256"] != planning_binding_sha256
    ):
        raise CadenceArchiveRecoveryError("remote_archive_recovery_binding_mismatch")
    state_path = root / RECOVERY_ROOT / "canary.json"
    if state_path.exists() or state_path.is_symlink():
        raise CadenceArchiveRecoveryError("archive_recovery_canary_already_attempted")

    source_info, _metadata, rows_by_product = _load_source_population(root)
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    _config, _config_sha = load_campaign_config(root, config_path)
    budget = CadenceExecutionBudget(root, source_info)
    canary = binding["canary"]
    if tuple(canary["product_identity"]) not in rows_by_product:
        budget.close()
        raise CadenceArchiveRecoveryError("canary_product_is_not_in_frozen_population")
    client = ArchiveClient(
        root,
        phase00.raw,
        phase00.cache,
        user_agent="indoria-survey/0.1.0 phase03 public ZTF acquisition",
        attempts=phase00.network["attempts"],
        interval=phase00.network["interval_seconds"],
        timeout=phase00.network["product_timeout_seconds"],
        max_bytes=phase00.network["max_product_bytes"],
        transport=archive_transport,
        request_start_gate=budget.wait_request_start,
        product_attempt_observer=lambda: budget.begin_archive_product_attempt(
            min(int(phase00.network["max_product_bytes"]), budget.archive_bytes_remaining)
        ),
        product_byte_observer=budget.add_archive_product_bytes,
        product_attempt_finished_observer=budget.finish_archive_product_attempt,
    )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    initial = {
        "schema_name": "phase03_cadence_first_archive_recovery_canary",
        "schema_version": 1,
        "status": "in_progress",
        "planning_binding_commit": planning_commit,
        "planning_binding_sha256": planning_binding_sha256,
        "code_head": source["git_head"],
        "binding_sha256": binding_artifact["sha256"],
        "canary": canary,
        "attempt_evidence": None,
    }
    atomic_json(state_path, initial)
    try:
        if budget.active_remaining <= 0 or budget.archive_bytes_remaining <= 0:
            raise CadenceArchiveRecoveryError("authorized_recovery_resource_cap_exhausted")
        path, digest, size = __import__("asyncio").run(
            client.get(
                canary["url"],
                offline=False,
                media_type="application/fits",
                kind="science_full" if canary["product_kind"] == "science" else "mask_full",
                max_bytes=min(phase00.network["max_product_bytes"], budget.archive_bytes_remaining),
            )
        )
        evidence = dict(client.last_evidence)
        final = {
            **initial,
            "status": "canary_success",
            "product": {
                "path": path.relative_to(root).as_posix(),
                "sha256": digest,
                "size_bytes": size,
            },
            "attempt_evidence": evidence,
        }
    except (ArchiveError, IntegrityError) as error:
        evidence = dict(client.last_evidence)
        statuses = [item.get("status") for item in evidence.get("attempts", [])]
        final = {
            **initial,
            "status": (
                "canary_terminal_http_503"
                if statuses and all(status == 503 for status in statuses)
                else "canary_failed"
            ),
            "failure": f"{type(error).__name__}:{str(error)[:500]}",
            "attempt_evidence": evidence,
        }
    finally:
        client = None
        budget.close()
    final["resource_totals"] = {
        "ibe_logical_requests": budget.state["logical_requests"]["ibe"],
        "skybot_logical_requests": budget.state["logical_requests"]["skybot"],
        "horizons_logical_requests": budget.state["logical_requests"]["horizons"],
        "source_response_bytes": budget.state["source_response_bytes_charged"],
        "archive_product_attempts": budget.state["archive_product_attempts_charged"],
        "archive_product_bytes": budget.state["archive_product_bytes_charged"],
        "unique_exposure_pairs": len(budget.state["archive_product_pairs"]),
        "unique_product_identities": len(budget.state["archive_product_identities"]),
        "active_seconds": budget.state["active_seconds_charged"],
    }
    atomic_json(state_path, final)
    final["artifact"] = {
        "path": state_path.relative_to(root).as_posix(),
        "sha256": sha256_file(state_path)[0],
    }
    return final


def _recovery_scope(root: Path, inventory: dict, queue: dict) -> dict:
    """Return the first 32 distinct preparation identities in frozen queue order."""
    queue_rows = queue.get("queue_rows")
    attempts = inventory.get("preparation_attempts")
    if not isinstance(queue_rows, list) or len(queue_rows) != 35 or not isinstance(attempts, list):
        raise CadenceArchiveRecoveryError("historical_preparation_queue_invalid")
    attempts_by_id = {row.get("preparation_id"): row for row in attempts}
    selected_ids = []
    first_position_by_id = {}
    for position, row in enumerate(queue_rows, start=1):
        preparation_id = row.get("preparation_id")
        if not isinstance(preparation_id, str):
            raise CadenceArchiveRecoveryError("historical_preparation_identity_missing")
        if preparation_id not in selected_ids:
            selected_ids.append(preparation_id)
            first_position_by_id[preparation_id] = position
        if len(selected_ids) == 32:
            break
    if len(selected_ids) != 32 or first_position_by_id.get(POSITION_33_ID) != 33:
        raise CadenceArchiveRecoveryError("first32_distinct_preparation_count_mismatch")
    if set(attempts_by_id) != {row.get("preparation_id") for row in queue_rows}:
        raise CadenceArchiveRecoveryError("historical_attempt_set_mismatch")
    recoverable = []
    for preparation_id in selected_ids:
        attempt = attempts_by_id.get(preparation_id)
        if not isinstance(attempt, dict):
            raise CadenceArchiveRecoveryError("selected_preparation_attempt_missing")
        if preparation_id == CORRECTED_ID:
            if attempt.get("status") != "preparation_failed":
                raise CadenceArchiveRecoveryError("completed_row_historical_attempt_mismatch")
            continue
        failures = attempt.get("transfer_failures")
        if (
            attempt.get("status") != "preparation_failed"
            or not str(attempt.get("reason", "")).startswith("archive_request_failed:")
            or not isinstance(failures, list)
            or not failures
            or any(
                not isinstance(failure.get("attempts"), list)
                or not failure["attempts"]
                or not all(item.get("status") == 503 for item in failure["attempts"])
                for failure in failures
            )
        ):
            raise CadenceArchiveRecoveryError("selected_row_not_proven_terminal_archive_failure")
        recoverable.append(preparation_id)
    if len(recoverable) != 31 or CORRECTED_ID not in selected_ids:
        raise CadenceArchiveRecoveryError("distinct32_authorized_recovery_row_count_mismatch")
    selected_set = set(selected_ids)
    selected_rows = [
        {
            **row,
            "queue_position": position,
            "first_queue_position": first_position_by_id[row["preparation_id"]],
        }
        for position, row in enumerate(queue_rows, start=1)
        if row["preparation_id"] in selected_set
    ]
    excluded = []
    for position, row in enumerate(queue_rows, start=1):
        if position <= 33:
            continue
        preparation_id = row["preparation_id"]
        excluded.append(
            {
                "queue_position": position,
                "preparation_id": preparation_id,
                "already_attempted_historically": preparation_id in attempts_by_id,
                "shares_first32_preparation": preparation_id in selected_set,
                "status": (
                    "shared_selected_preparation_no_new_preparation"
                    if preparation_id in selected_set
                    else "outside_distinct_preparation_cap"
                ),
            }
        )
    # Positions 34–35 may contribute candidate rows using already selected
    # preparation identities, but do not consume another preparation slot.
    if any(row["preparation_id"] not in selected_set for row in queue_rows[33:35]):
        raise CadenceArchiveRecoveryError("queue34_35_expected_duplicates_missing")
    return {
        "selected_queue_rows": selected_rows,
        "selected_preparation_ids": selected_ids,
        "first_queue_positions": [first_position_by_id[value] for value in selected_ids],
        "recoverable_preparation_ids": recoverable,
        "completed_preparation_id": CORRECTED_ID,
        "newly_authorized_position_33": POSITION_33_ID,
        "unauthorized_queue_rows": excluded,
    }


def derive_archive_recovery_continuation_binding(root: Path, config_path: Path) -> dict:
    """Bind the distinct-preparation completion to clean code and current ledger."""
    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False or not isinstance(source.get("git_head"), str):
        raise CadenceArchiveRecoveryError("archive_recovery_continuation_requires_clean_code")
    _config, config_sha = load_campaign_config(root, config_path)
    source_info, _metadata, _rows = _load_source_population(root)
    inventory, inventory_artifact = _load_json(root, INVENTORY_PATH)
    queue, queue_artifact = _load_json(root, QUEUE_PATH)
    budget, budget_artifact = _load_json(root, EXECUTION_BUDGET_PATH)
    original_binding, original_binding_artifact = _load_json(root, RECOVERY_ROOT / "binding.json")
    canary, canary_artifact = _load_json(root, CANARY_PATH)
    previous_binding, previous_binding_artifact = _load_json(
        root, PREVIOUS_CONTINUATION_BINDING_PATH
    )
    previous_result, previous_result_artifact = _load_json(root, PREVIOUS_RECOVERY_INVENTORY_PATH)
    previous_progress, previous_progress_artifact = _load_json(
        root, PREVIOUS_RECOVERY_PROGRESS_PATH
    )
    if (
        inventory_artifact["sha256"] != HISTORICAL_INVENTORY_SHA256
        or budget.get("active_run_started_utc") is not None
        or budget.get("campaign_id") != "phase03-cadence-first-v1"
        or budget.get("logical_requests") != {"ibe": 123, "skybot": 116, "horizons": 146}
        or budget.get("source_response_bytes_charged") != 535489938
        or previous_result_artifact["sha256"]
        != "a6e9d8817a238659be58db2f0680a475c1441297413e01b2d3854c738f43887d"
        or previous_result.get("minimum_evaluation", {}).get("minimums_met") is not False
        or previous_progress.get("status") != "recovery_complete"
        or previous_progress.get("binding_sha256") != previous_binding_artifact["sha256"]
        or previous_result.get("continuation_binding", {}).get("sha256")
        != previous_binding_artifact["sha256"]
        or previous_binding.get("code", {}).get("clean_head")
        != "4d8fb545b67e6e2790bd7100375c2436233f2c1b"
        or previous_binding.get("plan", {}).get("sha256")
        != "eaa0aff6869e683cfeb77c47b66c1dc158e6a1ba4fecc6b8cf5e92f153d65684"
        or budget.get("archive_product_attempts_charged") != 519
        or budget.get("archive_product_bytes_charged") != 10624200670
        or len(budget.get("archive_product_pairs", [])) != 188
        or len(budget.get("archive_product_identities", [])) != 375
        or budget.get("active_seconds_charged") < 23785.913997513006
        or canary.get("status") != "canary_success"
        or canary.get("code_head") != original_binding.get("code", {}).get("clean_head")
        or canary.get("binding_sha256") != original_binding_artifact["sha256"]
        or canary.get("resource_totals", {}).get("archive_product_attempts") != 197
        or canary.get("product", {}).get("sha256")
        != canary.get("attempt_evidence", {}).get("sha256")
    ):
        raise CadenceArchiveRecoveryError("archive_recovery_canary_or_budget_parent_mismatch")
    scope = _recovery_scope(root, inventory, queue)
    previous_completed = set(previous_progress.get("completed_preparation_attempts", []))
    if previous_completed != set(
        previous_result.get("selection_scope", {}).get("recovered_preparation_ids", [])
    ):
        raise CadenceArchiveRecoveryError("previous_recovery_progress_result_mismatch")
    return {
        "schema_name": "phase03_cadence_first_distinct_preparation_binding",
        "schema_version": 1,
        "campaign_id": "phase03-cadence-first-v1",
        "plan": {"sha256": PLAN_SHA256, "containing_commit": PLAN_COMMIT},
        "code": {"repository": "AIndoria/indoria-survey", "clean_head": source["git_head"]},
        "config_sha256": config_sha,
        "predecessors": {
            "original_recovery_binding": original_binding_artifact,
            "previous_continuation_binding": previous_binding_artifact,
            "previous_cumulative_inventory": previous_result_artifact,
            "previous_progress": previous_progress_artifact,
            "canary": canary_artifact,
            "historical_inventory": inventory_artifact,
            "preparation_queue": queue_artifact,
            "cadence_population_sha256": CADENCE_POPULATION_SHA256,
            "execution_budget": budget_artifact,
            "cadence_freeze": source_info["freeze_artifact"],
        },
        "scope": {
            "distinct_preparation_cap": 32,
            "first_occurrence_queue_positions": scope["first_queue_positions"],
            "selected_preparation_count": len(scope["selected_preparation_ids"]),
            "recoverable_failed_preparation_count": len(scope["recoverable_preparation_ids"]),
            "selected_preparation_ids": scope["selected_preparation_ids"],
            "recoverable_preparation_ids": scope["recoverable_preparation_ids"],
            "completed_row_not_retried": scope["completed_preparation_id"],
            "newly_authorized_position_33": scope["newly_authorized_position_33"],
            "queue_positions_34_35_duplicate_and_unprocessed": scope["unauthorized_queue_rows"],
            "object_or_window_substitution": False,
            "new_ibe_skybot_or_preliminary_horizons": 0,
        },
        "cumulative_baseline_after_canary": {
            "ibe_logical_requests": budget["logical_requests"]["ibe"],
            "skybot_logical_requests": budget["logical_requests"]["skybot"],
            "horizons_logical_requests": budget["logical_requests"]["horizons"],
            "source_response_bytes": budget["source_response_bytes_charged"],
            "archive_product_attempts": budget["archive_product_attempts_charged"],
            "archive_product_bytes": budget["archive_product_bytes_charged"],
            "unique_exposure_pairs": len(budget["archive_product_pairs"]),
            "unique_product_identities": len(budget["archive_product_identities"]),
            "active_seconds": budget["active_seconds_charged"],
        },
        "previous_recovery_result_sha256": previous_result_artifact["sha256"],
        "previous_recovery_progress_sha256": previous_progress_artifact["sha256"],
        "historical_inventory_immutable": True,
        "source_counters_not_reset": True,
    }


def write_archive_recovery_continuation_binding(
    root: Path, config_path: Path, output_path: Path
) -> dict:
    root = root.resolve()
    output = (root / output_path).resolve()
    output.relative_to(root)
    if output.exists() or output.is_symlink():
        raise CadenceArchiveRecoveryError("archive_recovery_continuation_binding_immutable")
    value = derive_archive_recovery_continuation_binding(root, config_path)
    atomic_json(output, value)
    return {"path": output.relative_to(root).as_posix(), "sha256": sha256_file(output)[0], **value}


def run_archive_recovery(
    root: Path,
    config_path: Path,
    *,
    binding_path: Path,
    planning_commit: str,
    planning_binding_sha256: str,
    archive_transport=None,
    truth_transport=None,
) -> dict:
    """Recover only failed preparations represented by first-32 queue rows."""
    from indoria.benchmark.cadence_execution import (
        _cadence_group_key,
        _window_rows,
    )
    from indoria.benchmark.cadence_first import parse_metadata_csv

    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False:
        raise CadenceArchiveRecoveryError("archive_recovery_requires_clean_code")
    binding_path = binding_path.resolve(strict=True)
    binding_path.relative_to(root)
    binding, binding_artifact = _load_json(root, binding_path.relative_to(root))
    recomputed = derive_archive_recovery_continuation_binding(root, config_path)
    if (
        binding != recomputed
        or binding.get("code", {}).get("clean_head") != source.get("git_head")
        or len(planning_commit) != 40
        or binding_artifact["sha256"] != planning_binding_sha256
    ):
        raise CadenceArchiveRecoveryError("remote_archive_recovery_continuation_binding_mismatch")
    inventory, _inventory_artifact = _load_json(root, INVENTORY_PATH)
    queue, _queue_artifact = _load_json(root, QUEUE_PATH)
    if (root / CONTINUATION_INVENTORY_PATH).exists():
        raise CadenceArchiveRecoveryError("archive_recovery_inventory_immutable")
    scope = _recovery_scope(root, inventory, queue)
    source_info, _metadata_records_unneeded, rows_by_product = _load_source_population(root)
    population = source_info["population"]
    schedules = {hashlib_schedule_id(row): row for row in population["frozen_windows"]}
    budget = CadenceExecutionBudget(root, source_info)
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    config, config_sha = load_campaign_config(root, config_path)
    phase02 = load_phase02_config(root / config["engine"]["config_path"], root)
    if phase02.source_sha256 != config["engine"]["config_sha256"]:
        budget.close()
        raise CadenceArchiveRecoveryError("accepted_phase02_engine_config_digest_mismatch")
    observer_bytes, observer_evidence = load_i41_observatory_source(root)
    metadata_records, row_parent = _metadata_records_by_rows(root, population)
    prior_inventory = json.loads((root / INVENTORY_PATH).read_text("utf-8"))
    stage_b_by_key = {
        (row.get("schedule_id"), int(row.get("object_number"))): row
        for row in prior_inventory["stage_b"]
    }
    selected_candidates = []
    for row in scope["selected_queue_rows"]:
        preparation_id = row["preparation_id"]
        if preparation_id == CORRECTED_ID:
            continue
        if preparation_id not in scope["recoverable_preparation_ids"]:
            continue
        preliminary = stage_b_by_key.get((row["schedule_id"], int(row["object_number"])))
        schedule = schedules.get(row["schedule_id"])
        if (
            preliminary is None
            or preliminary.get("status") != "preliminary_passed"
            or schedule is None
        ):
            budget.close()
            raise CadenceArchiveRecoveryError("selected_candidate_parent_missing_or_ineligible")
        rows = _window_rows(schedule, row["alternative"], rows_by_product)
        sky_evidence = _sky_evidence_for_schedule(
            None, budget, int(row["schedule_index"]), row["schedule_id"]
        )
        selected_candidates.append(
            {
                **row,
                "original_queue_position": row["first_queue_position"],
                "ordered_rows": rows,
                "schedule": schedule,
                "preliminary": preliminary,
                "sky_evidence": sky_evidence,
            }
        )
    prep_order = scope["recoverable_preparation_ids"]
    candidates_by_prep: dict[str, list[dict]] = {}
    for item in selected_candidates:
        candidates_by_prep.setdefault(item["preparation_id"], []).append(item)

    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    truth_raw = TruthClient(
        root,
        deadline_seconds=ACTIVE_SECONDS_CAP,
        timeout=float(config["network"]["timeout_seconds"]),
        max_bytes=int(config["network"]["truth_response_bytes"]),
        max_requests=1048,
        initial_request_count=(
            budget.state["logical_requests"]["skybot"]
            + budget.state["logical_requests"]["horizons"]
        ),
        initial_elapsed_seconds=float(budget.state["active_seconds_charged"]),
        transport=truth_transport,
    )
    budgeted_truth = BudgetedTruthClient(truth_raw, budget)
    truth = _ExactHorizonsReuse(budgeted_truth)
    curator_config = BenchmarkConfig(
        raw={
            "selection": {
                "minimum_speed_arcsec_min": config["selection"]["minimum_speed_arcsec_min"],
                "maximum_speed_arcsec_min": config["selection"]["maximum_speed_arcsec_min"],
                "minimum_usable_frames": config["selection"]["minimum_usable_frames"],
                "minimum_span_minutes": config["selection"]["minimum_span_minutes"],
                "central_roi_margin_px": config["selection"]["central_roi_margin_pixels"],
            }
        },
        path=root / config_path,
        sha256=config_sha,
    )
    pair_ids = {tuple(json.loads(value)) for value in budget.state["archive_product_pairs"]}
    product_ids = set()
    for value in budget.state["archive_product_identities"]:
        parsed = json.loads(value)
        product_ids.add((tuple(parsed[:-1]), parsed[-1]))
    transfer_failures, product_request_evidence, cache_reused = [], [], []
    caps = {
        "pair_identities": pair_ids,
        "max_unique_pairs": MAX_EXPOSURE_PAIRS,
        "product_identities": product_ids,
        "max_products": MAX_PRODUCT_IDENTITIES,
        "transferred_bytes": budget.state["archive_product_bytes_charged"],
        "transferred_bytes_this_run": 0,
        "product_cache_reused": cache_reused,
        "product_transfer_failures": transfer_failures,
        "product_request_evidence": product_request_evidence,
        "max_bytes": ARCHIVE_PRODUCT_CAP,
        "acquisition_started": time.monotonic(),
        "active_seconds": budget.active_remaining,
        "product_cache": {},
        "all_rows": [],
        "row_parent": row_parent,
        "selection_method": "cadence_first_predeclared_six_exposure_v1",
        "request_start_gate": budget.wait_request_start,
        "reserve_product_identity": budget.reserve_archive_product_identity,
        "product_attempt_observer": lambda: budget.begin_archive_product_attempt(
            min(int(phase00.network["max_product_bytes"]), budget.archive_bytes_remaining)
        ),
        "product_byte_observer": budget.add_archive_product_bytes,
        "product_attempt_finished_observer": budget.finish_archive_product_attempt,
        "unavailable_products": {},
    }
    initial_counts = {
        "ibe": budget.state["logical_requests"]["ibe"],
        "skybot": budget.state["logical_requests"]["skybot"],
        "horizons": budget.state["logical_requests"]["horizons"],
        "source_bytes": budget.state["source_response_bytes_charged"],
        "archive_attempts": budget.state["archive_product_attempts_charged"],
        "archive_bytes": budget.state["archive_product_bytes_charged"],
        "pairs": len(budget.state["archive_product_pairs"]),
        "products": len(budget.state["archive_product_identities"]),
        "active_seconds": budget.state["active_seconds_charged"],
    }
    recovery_started = time.monotonic()
    progress_path = root / DISTINCT_PROGRESS_PATH
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    if progress_path.exists():
        if progress_path.is_symlink():
            raise CadenceArchiveRecoveryError("archive_recovery_progress_symlink_rejected")
        progress = json.loads(progress_path.read_text("utf-8"))
        if (
            progress.get("schema_name") != "phase03_cadence_first_archive_recovery_progress"
            or progress.get("schema_version") != 1
            or progress.get("status") != "in_progress"
            or progress.get("binding_sha256") != binding_artifact["sha256"]
            or progress.get("original_inventory_sha256") != HISTORICAL_INVENTORY_SHA256
        ):
            raise CadenceArchiveRecoveryError("archive_recovery_progress_parent_mismatch")
    else:
        previous_progress, previous_progress_artifact = _load_json(
            root, PREVIOUS_RECOVERY_PROGRESS_PATH
        )
        if (
            previous_progress.get("status") != "recovery_complete"
            or len(previous_progress.get("completed_preparation_attempts", [])) != 30
            or previous_progress.get("binding_sha256")
            != binding["predecessors"]["previous_continuation_binding"]["sha256"]
        ):
            raise CadenceArchiveRecoveryError("previous_recovery_progress_not_reusable")
        progress = {
            "schema_name": "phase03_cadence_first_archive_recovery_progress",
            "schema_version": 1,
            "status": "in_progress",
            "binding_sha256": binding_artifact["sha256"],
            "original_inventory_sha256": HISTORICAL_INVENTORY_SHA256,
            "previous_progress": previous_progress_artifact,
            "completed_preparation_attempts": [],
            "rows": [],
            "updated_at_utc": _utc_now(),
        }
        atomic_json(progress_path, progress)
    completed_ids = set(progress.get("completed_preparation_attempts", []))
    prepared_records = {
        row["preparation_id"]: row["preparation_record"]
        for row in progress.get("rows", [])
        if isinstance(row, dict) and isinstance(row.get("preparation_record"), dict)
    }
    candidates_out = []
    windows_out = []
    proposal_outcomes = []
    for row in progress.get("rows", []):
        proposal_outcomes.extend(row.get("proposal_outcomes", []))
        if row.get("window_record") is not None:
            windows_out.append(row["window_record"])
        for candidate_data in row.get("candidate_records", []):
            candidate = dict(candidate_data)
            truth_artifact = candidate.get("truth_artifact")
            if not isinstance(truth_artifact, dict):
                raise CadenceArchiveRecoveryError("recovery_progress_candidate_truth_missing")
            candidate["truth_record"] = json.loads(
                (root / truth_artifact["path"]).read_text("utf-8")
            )
            candidates_out.append(candidate)

    # Include the already-prepared row in the all-prepared-window crowding
    # percentile using only exact cached products. It is not a new queue
    # attempt and contributes no new archive request or transferred bytes.
    try:
        if not any(row.get("preparation_id") == CORRECTED_ID for row in windows_out):
            windows_out.append(
                _reuse_completed_window_crowding(
                    root,
                    scope=scope,
                    schedules=schedules,
                    rows_by_product=rows_by_product,
                    source_info=source_info,
                    metadata_records=metadata_records,
                    phase00=phase00,
                    phase02=phase02,
                    caps=caps,
                    prior_inventory=prior_inventory,
                    curator_config=curator_config,
                )
            )
    except Exception:
        budget.close()
        raise
    halted_reason = None
    try:
        for prep_id in prep_order:
            if prep_id in completed_ids:
                continue
            if budget.active_remaining <= 0 or budget.archive_bytes_remaining <= 0:
                halted_reason = "campaign_resource_cap"
                prepared_records[prep_id] = {"status": "not_attempted_resource_cap"}
                continue
            prep_items = candidates_by_prep[prep_id]
            exemplar = prep_items[0]
            schedule = exemplar["schedule"]
            date, field_id, _filter = schedule["group"]
            request = next(
                row
                for row in source_info["corpus"]["requests"]
                if row["utc_date"] == date and int(row["field_id"]) == int(field_id)
            )
            metadata_path = root / request["response"]["path"]
            caps["all_rows"] = parse_metadata_csv(
                metadata_path.read_bytes(), _cadence_group_key(date, int(field_id))
            )
            before_failures = len(transfer_failures)
            try:
                observation_set, prepared, quality = _prepare_window(
                    root,
                    exemplar["ordered_rows"],
                    metadata_records,
                    phase00,
                    phase02,
                    offline=False,
                    transport=archive_transport,
                    caps=caps,
                )
                prepared_path = (
                    root / CAMPAIGN_ROOT / "archive-recovery" / "prepared" / f"{prep_id}.json"
                )
                _write_immutable_json(
                    prepared_path,
                    observation_set,
                    "recovery_observation_set_immutable_mismatch",
                )
                observation_artifact = _path_artifact(
                    root, prepared_path, "phase02_observation_set", "application/json"
                )
                prepared_records[prep_id] = {
                    "status": "prepared",
                    "observation_set": observation_artifact,
                    "quality": quality,
                    "product_transfer_failures": transfer_failures[before_failures:],
                }
                starts, mids, ends = _truth_times(prepared)
                for item in prep_items:
                    truth.current_operation_id = f"horizons-final/{prep_id}/{item['object_number']}"
                    try:
                        candidate, truth_record, truth_artifact, window_case = _curate_truth_object(
                            root,
                            item["ordered_rows"],
                            item["window_id"],
                            prepared,
                            starts,
                            mids,
                            ends,
                            {"number": int(item["object_number"])},
                            truth,
                            curator_config,
                            phase02,
                            root / CAMPAIGN_ROOT / "truth-vault",
                            observation_set,
                            item["sky_evidence"],
                            observer_bytes,
                            observer_evidence,
                        )
                        date = str(item["schedule"]["group"][0])
                        ccdid = int(item["alternative"]["ccdid"])
                        qid = int(item["alternative"]["qid"])
                        candidate.update(
                            {
                                "window_id": item["window_id"],
                                "physical_window_id": item["schedule_id"],
                                "product_tuple": item["product_tuple"],
                                "exposure_identities": item["exposure_identities"],
                                "detector_filter_night_group": [
                                    int(item["schedule"]["group"][1]),
                                    ccdid,
                                    qid,
                                    "zr",
                                    date,
                                ],
                                "utc_night": date,
                                "pool_hash_rank": f"{int(item['object_number']):010d}",
                                "alternative_rank": item["alternative_rank"],
                                "magnitude_bin": item["magnitude_bin"],
                                "truth_artifact": truth_artifact,
                                "observation_set": observation_artifact,
                                "crowded": False,
                                "strata": [],
                                "window_start_utc": _utc(starts[0]),
                                "preparation_id": prep_id,
                            }
                        )
                        candidate["truth_record"] = truth_record
                        candidate["inventory_window_case"] = window_case
                        candidate["recovery_queue_position"] = item["original_queue_position"]
                        candidate["eligibility"]["recovery_preparation_id"] = prep_id
                        candidates_out.append(candidate)
                        item["recovery_status"] = "final_truth_measured"
                    except Exception as error:  # noqa: BLE001 - each frozen proposal remains a denominator row.
                        item["recovery_status"] = "final_truth_failed"
                        item["recovery_failure"] = f"{type(error).__name__}:{str(error)[:500]}"
                        if isinstance(error, HorizonsObserverVerificationError):
                            halted_reason = "horizons_i41_observer_verification_failed"
                            break
                if halted_reason == "horizons_i41_observer_verification_failed":
                    del prepared
                    break
                all_mid_truth = []
                for stage in prior_inventory["stage_b"]:
                    if (
                        stage.get("screen") is None
                        or stage.get("schedule_id") != item["schedule_id"]
                    ):
                        continue
                    if any(
                        int(g["alternative"]["ccdid"]) == int(exemplar["alternative"]["ccdid"])
                        and int(g["alternative"]["qid"]) == int(exemplar["alternative"]["qid"])
                        for g in stage.get("geometry_alternatives", [])
                    ):
                        all_mid_truth.append(stage["screen"]["midpoint_truth"])
                by_exposure = [[] for _ in prepared]
                for trajectory in all_mid_truth:
                    for index, truth_row in enumerate(trajectory):
                        by_exposure[index].append(truth_row)
                crowding = _crowding(prepared, by_exposure, curator_config)
                windows_out.append(
                    {
                        "preparation_id": prep_id,
                        "window_id": exemplar["window_id"],
                        "physical_window_id": exemplar["schedule_id"],
                        "status": "prepared",
                        "quality": quality,
                        "crowding": crowding,
                        "observation_set": observation_artifact,
                        "product_identities": item["product_tuple"],
                    }
                )
                del prepared
            except Exception as error:  # noqa: BLE001 - transport and preparation failures are persisted per row.
                prepared_records[prep_id] = {
                    "status": "preparation_failed",
                    "reason": f"{type(error).__name__}:{str(error)[:500]}",
                    "product_transfer_failures": transfer_failures[before_failures:],
                }
                if (
                    "cap" in str(error)
                    or budget.active_remaining <= 0
                    or budget.archive_bytes_remaining <= 0
                ):
                    halted_reason = "campaign_resource_cap"
            progress["completed_preparation_attempts"].append(prep_id)
            completed_ids.add(prep_id)
            candidate_rows = [
                _serialize_inventory_candidate(candidate)
                | {"recovery_queue_position": candidate.get("recovery_queue_position")}
                for candidate in candidates_out
                if candidate["preparation_id"] == prep_id
            ]
            window_record = next(
                (row for row in windows_out if row["preparation_id"] == prep_id), None
            )
            progress["rows"].append(
                {
                    "preparation_id": prep_id,
                    "preparation_record": prepared_records[prep_id],
                    "candidate_records": candidate_rows,
                    "window_record": window_record,
                    "proposal_outcomes": [
                        {
                            "queue_position": item["original_queue_position"],
                            "preparation_id": prep_id,
                            "object_number": item["object_number"],
                            "schedule_id": item["schedule_id"],
                            "status": item.get(
                                "recovery_status",
                                "preparation_failed"
                                if prepared_records[prep_id]["status"] == "preparation_failed"
                                else "not_completed",
                            ),
                            "failure": item.get("recovery_failure"),
                        }
                        for item in candidates_by_prep[prep_id]
                    ],
                }
            )
            progress["updated_at_utc"] = _utc_now()
            atomic_json(progress_path, progress)
            if halted_reason:
                break
    finally:
        budgeted_truth.close()
        budget.close()

    crowd_values = [row["crowding"]["fraction"] for row in windows_out]
    crowd_cut = float(np.quantile(crowd_values, 0.75)) if crowd_values else None
    from indoria.benchmark.selection import assign_strata

    for candidate in candidates_out:
        matching = next(
            (row for row in windows_out if row["preparation_id"] == candidate["preparation_id"]),
            None,
        )
        fraction = matching["crowding"]["fraction"] if matching else None
        candidate["crowding_fraction"] = fraction
        candidate["crowding_fraction_window"] = fraction
        candidate["crowded"] = bool(
            crowd_cut is not None and fraction is not None and fraction >= crowd_cut
        )
        candidate["eligibility"]["crowding_window_fraction"] = fraction
        candidate["eligibility"]["crowding_upper_quartile_cut"] = crowd_cut
        candidate["eligibility"]["crowding_inventory_window_count"] = len(windows_out)
        if not candidate["eligibility"].get("reasons"):
            candidate["strata"] = list(assign_strata(candidate))
        candidate["truth_record"]["eligibility"] = candidate["eligibility"]
        candidate["truth_record"]["strata"] = candidate["strata"]
        sealed = seal_record(
            {key: value for key, value in candidate["truth_record"].items() if key != "record_id"}
        )
        truth_path = root / candidate["truth_artifact"]["path"]
        atomic_json(truth_path, sealed)
        candidate["truth_artifact"]["sha256"], candidate["truth_artifact"]["size_bytes"] = (
            sha256_file(truth_path)
        )
        candidate["truth_record"] = sealed

    eligible = [
        item
        for item in candidates_out
        if item.get("strata") and not item["eligibility"].get("reasons")
    ]
    selection = _select_cadence_cases(eligible, config["selection"])
    budget_snapshot, _budget_artifact = _load_json(root, EXECUTION_BUDGET_PATH)
    recovery_failed_ids = set(scope["recoverable_preparation_ids"]) - set(prepared_records)
    for prep_id in recovery_failed_ids:
        prepared_records[prep_id] = {"status": "not_attempted_after_resource_or_observer_stop"}
    proposal_outcomes = _reconcile_proposal_outcomes(
        progress.get("rows", []), selected_candidates, prepared_records
    )
    result = {
        "schema_name": "phase03_cadence_first_archive_recovery_inventory",
        "schema_version": 1,
        "campaign_id": "phase03-cadence-first-v1",
        "status": "recovery_complete"
        if not halted_reason
        else "recovery_stopped_at_resource_or_observer_limit",
        "stop_reason": halted_reason,
        "plan": {"sha256": PLAN_SHA256, "containing_commit": PLAN_COMMIT},
        "code_head": source["git_head"],
        "continuation_binding": {
            "path": CONTINUATION_BINDING_PATH.as_posix(),
            "sha256": binding_artifact["sha256"],
        },
        "historical_parents": {
            "inventory": {"path": INVENTORY_PATH.as_posix(), "sha256": HISTORICAL_INVENTORY_SHA256},
            "queue": _artifact(root, QUEUE_PATH),
            "cadence_population_sha256": CADENCE_POPULATION_SHA256,
            "original_recovery_binding": _artifact(root, RECOVERY_ROOT / "binding.json"),
            "canary": _artifact(root, CANARY_PATH),
            "corrected_completed_row": _artifact(
                root, CORRECTED_PREP_ROOT / f"{CORRECTED_ID}-truth-review.json"
            ),
        },
        "selection_scope": {
            "distinct_preparation_cap": 32,
            "first_occurrence_queue_positions": scope["first_queue_positions"],
            "selected_preparation_count": len(scope["selected_preparation_ids"]),
            "failed_preparation_ids_eligible_for_recovery": len(
                scope["recoverable_preparation_ids"]
            ),
            "recovered_preparation_ids": list(scope["recoverable_preparation_ids"]),
            "completed_row_not_retried": CORRECTED_ID,
            "newly_authorized_position_33": scope["newly_authorized_position_33"],
            "queue_positions_34_35_duplicate_and_unprocessed": scope["unauthorized_queue_rows"],
            "no_substitution": True,
            "detector_outputs_used": False,
        },
        "preparation_attempts": [
            {"preparation_id": key, **value} for key, value in prepared_records.items()
        ],
        "proposal_outcomes": sorted(
            proposal_outcomes,
            key=lambda row: (
                int(row["queue_position"]),
                str(row["preparation_id"]),
                int(row["object_number"]),
            ),
        ),
        "windows": windows_out,
        "inventory_cases": [
            _serialize_inventory_candidate(item)
            | {"recovery_queue_position": item.get("recovery_queue_position")}
            for item in candidates_out
        ],
        "minimum_evaluation": {
            "minimums_met": selection["minimums_met"],
            "selection_counts": selection["selection_counts"],
            "quota_reasons": selection["quota_reasons"],
            "selected_case_ids": [item["case_id"] for item in selection["cases"]],
            "note": "Global stable-order selection over the complete distinct-preparation inventory after recomputing relative crowding.",
        },
        "preparation_funnel": {
            "authorized_failed_preparations": len(scope["recoverable_preparation_ids"]),
            "preparation_status_counts": {
                status: sum(record.get("status") == status for record in prepared_records.values())
                for status in sorted({record.get("status") for record in prepared_records.values()})
            },
            "proposal_status_counts": {
                status: sum(row.get("status") == status for row in proposal_outcomes)
                for status in sorted({row.get("status") for row in proposal_outcomes})
            },
            "candidate_rows_with_canonical_truth": len(candidates_out),
            "eligible_object_windows": len(eligible),
            "prepared_windows_for_crowding": len(windows_out),
        },
        "historical_completed_row": {
            "preparation_id": CORRECTED_ID,
            "preparation": _artifact(root, CORRECTED_PREP_ROOT / f"{CORRECTED_ID}.json"),
            "truth_review": _artifact(
                root, CORRECTED_PREP_ROOT / f"{CORRECTED_ID}-truth-review.json"
            ),
            "eligible": False,
            "retried": False,
        },
        "resource_summary": {
            "before_recovery": initial_counts,
            "after_recovery": {
                "ibe_logical_requests": budget_snapshot["logical_requests"]["ibe"],
                "skybot_logical_requests": budget_snapshot["logical_requests"]["skybot"],
                "horizons_logical_requests": budget_snapshot["logical_requests"]["horizons"],
                "source_response_bytes": budget_snapshot["source_response_bytes_charged"],
                "archive_product_attempts": budget_snapshot["archive_product_attempts_charged"],
                "archive_product_bytes": budget_snapshot["archive_product_bytes_charged"],
                "unique_exposure_pairs": len(budget_snapshot["archive_product_pairs"]),
                "unique_product_identities": len(budget_snapshot["archive_product_identities"]),
                "active_seconds": budget_snapshot["active_seconds_charged"],
            },
            "archive_bytes_transferred_in_recovery": caps["transferred_bytes_this_run"],
            "archive_bytes_added_since_pre_canary_baseline": max(
                0,
                budget_snapshot["archive_product_bytes_charged"] - 1590755230,
            ),
            "recovery_wall_active_seconds": time.monotonic() - recovery_started,
            "campaign_limits": {
                "horizons": 1048,
                "source_response_bytes": RESPONSE_BYTE_CAP,
                "archive_product_bytes": ARCHIVE_PRODUCT_CAP,
                "exposure_pairs": MAX_EXPOSURE_PAIRS,
                "product_identities": MAX_PRODUCT_IDENTITIES,
                "active_seconds": ACTIVE_SECONDS_CAP,
            },
        },
        "truth_or_detector_outcomes_used_for_curation": False,
        "historical_inventory_modified": False,
        "product_transfer_failures": transfer_failures,
        "product_request_evidence": product_request_evidence,
        "cached_products_reused": cache_reused,
    }
    progress["status"] = result["status"]
    progress["result_sha256"] = canonical_sha256(result)
    progress["updated_at_utc"] = _utc_now()
    atomic_json(progress_path, progress)
    output_path = root / CONTINUATION_INVENTORY_PATH
    _write_immutable_json(output_path, result, "archive_recovery_inventory_immutable_mismatch")
    result["artifact"] = _artifact(root, output_path)
    return result


def hashlib_schedule_id(schedule: dict) -> str:
    import hashlib

    return hashlib.sha256(
        json.dumps(
            [schedule["group"], schedule["ordered_exposure_ids"]], separators=(",", ":")
        ).encode()
    ).hexdigest()[:24]
