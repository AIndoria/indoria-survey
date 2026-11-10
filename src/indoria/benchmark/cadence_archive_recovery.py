"""Bounded recovery of the original cadence-first archive preparation rows.

This module deliberately does not construct a new cadence/truth inventory.  It
seals the exact historical preparation selection and provides the separately
authorized one-product archive service canary.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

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
from indoria.experiments.provenance import environment_identity, source_identity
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
DISTINCT_PARENT_INVENTORY_SHA256 = (
    "e16a0b193d2309ac0af859209070222366267368bd3fe3f2c83bfd3a757afdfb"
)
DISTINCT_RECONCILED_INVENTORY_PATH = (
    RECOVERY_ROOT / "distinct-preparation" / "reconciled-inventory.json"
)


class CadenceArchiveRecoveryError(RuntimeError):
    """The immutable recovery selection or its acquisition authority is invalid."""


class _ExactHorizonsReuse:
    """Reuse any exact retained Horizons request before reserving a new one."""

    def __init__(self, budgeted: BudgetedTruthClient, *, allow_request: bool = True):
        self.budgeted = budgeted
        self.root = budgeted.budget.root
        self.allow_request = allow_request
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
        if not self.allow_request:
            raise CadenceArchiveRecoveryError("offline_exact_horizons_parent_missing")
        return self.budgeted.request(operation_id, url, params)

    def get(self, url: str, params: list[tuple[str, str]]):
        operation_id = self.current_operation_id or f"horizons/{_request_key(url, params)}"
        return self.request(operation_id, url, params)


class _RetainedHorizonsOnly:
    """Read exact cached Horizons responses without a request-capable client."""

    def __init__(self, root: Path, budget_state: dict):
        self.root = root.resolve()
        self.operations = budget_state.get("operations", {})

    def get(self, url: str, params: list[tuple[str, str]]):
        key = _request_key(url, params)
        matches = [
            operation
            for operation in self.operations.values()
            if operation.get("service") == "horizons"
            and operation.get("request_key") == key
            and operation.get("status") == "complete"
        ]
        if not matches:
            raise CadenceArchiveRecoveryError("offline_exact_horizons_parent_missing")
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
            raise CadenceArchiveRecoveryError("exact_horizons_response_parent_conflict")
        evidence = evidence_rows[0]
        response_path = evidence.get("response_path")
        if not isinstance(response_path, str):
            raise CadenceArchiveRecoveryError("exact_horizons_response_path_missing")
        path = self.root / response_path
        if path.is_symlink():
            raise CadenceArchiveRecoveryError("exact_horizons_response_symlink_rejected")
        path = path.resolve(strict=True)
        path.relative_to(self.root)
        if sha256_file(path) != (
            evidence.get("response_sha256"),
            evidence.get("response_size_bytes"),
        ):
            raise CadenceArchiveRecoveryError("exact_horizons_response_hash_mismatch")
        return path, evidence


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


def _read_checked_json_artifact(root: Path, artifact: dict) -> dict:
    path = root / artifact["path"]
    if path.is_symlink():
        raise CadenceArchiveRecoveryError("reconciled_parent_symlink_rejected")
    path = path.resolve(strict=True)
    path.relative_to(root.resolve())
    if sha256_file(path) != (artifact.get("sha256"), artifact.get("size_bytes")):
        raise CadenceArchiveRecoveryError("reconciled_parent_artifact_hash_mismatch")
    value = json.loads(path.read_text("utf-8"))
    if not isinstance(value, dict):
        raise CadenceArchiveRecoveryError("reconciled_parent_json_not_object")
    return value


def _observation_scientific_payload(record: dict) -> dict:
    """Project an observation set without transport/code wrapper differences."""
    exposures = []
    for exposure in record.get("exposures", []):
        projected = dict(exposure)
        for product in ("science", "mask"):
            product_record = dict(projected[product])
            product_record.pop("request_evidence", None)
            projected[product] = product_record
        exposures.append(projected)
    return {
        key: record.get(key)
        for key in (
            "schema_name",
            "schema_version",
            "plan_id",
            "plan_sha256",
            "config_sha256",
            "selection_config_sha256",
            "original_config",
            "status",
            "temporal_selection",
            "set_quality",
        )
    } | {"exposures": exposures}


def _verify_observation_science_equivalence(expected: dict, actual: dict) -> str:
    left = _observation_scientific_payload(expected)
    right = _observation_scientific_payload(actual)
    left_sha, right_sha = canonical_sha256(left), canonical_sha256(right)
    if left_sha != right_sha:
        raise CadenceArchiveRecoveryError("offline_reprepared_observation_science_mismatch")
    return left_sha


def _offline_preparation_caps(
    *,
    budget_state: dict,
    row_parent: dict,
    all_rows: list[dict],
    active_seconds: float,
) -> dict:
    pair_ids = {tuple(json.loads(value)) for value in budget_state["archive_product_pairs"]}
    product_ids = set()
    for value in budget_state["archive_product_identities"]:
        parsed = json.loads(value)
        product_ids.add((tuple(parsed[:-1]), parsed[-1]))
    return {
        "pair_identities": pair_ids,
        "max_unique_pairs": MAX_EXPOSURE_PAIRS,
        "product_identities": product_ids,
        "max_products": MAX_PRODUCT_IDENTITIES,
        "transferred_bytes": budget_state["archive_product_bytes_charged"],
        "transferred_bytes_this_run": 0,
        "product_cache_reused": [],
        "product_transfer_failures": [],
        "product_request_evidence": [],
        "max_bytes": ARCHIVE_PRODUCT_CAP,
        "acquisition_started": time.monotonic(),
        "active_seconds": active_seconds,
        "product_cache": {},
        "all_rows": all_rows,
        "row_parent": row_parent,
        "selection_method": "cadence_first_predeclared_six_exposure_v1",
    }


def reconcile_distinct_preparation_inventory(
    root: Path,
    config_path: Path,
    *,
    parent_inventory_path: Path | None = None,
) -> dict:
    """Reconcile all first-32 distinct preparations without any network access.

    The function consumes the immutable tranche-1 inventory, the immutable
    position-33 recovery attempt, cached exact truth responses, and cached
    science/mask products only.  It never has a request-capable truth client.
    """
    import hashlib

    from indoria.benchmark.cadence_execution import (
        _cadence_group_key,
        _window_rows,
    )
    from indoria.benchmark.cadence_first import parse_metadata_csv
    from indoria.benchmark.selection import assign_strata

    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False or not isinstance(source.get("git_head"), str):
        raise CadenceArchiveRecoveryError("distinct_reconciliation_requires_clean_code")
    if (root / DISTINCT_RECONCILED_INVENTORY_PATH).exists():
        raise CadenceArchiveRecoveryError("distinct_reconciled_inventory_immutable")
    parent_path = parent_inventory_path or (
        RECOVERY_ROOT / "distinct-preparation" / "parents" / "tranche1-cumulative-inventory.json"
    )
    parent_path = parent_path if parent_path.is_absolute() else root / parent_path
    parent_path = parent_path.resolve(strict=True)
    parent_path.relative_to(root)
    parent_sha, parent_size = sha256_file(parent_path)
    if parent_sha != DISTINCT_PARENT_INVENTORY_SHA256:
        raise CadenceArchiveRecoveryError("distinct_tranche1_parent_sha_mismatch")
    parent_inventory = json.loads(parent_path.read_text("utf-8"))

    original_inventory, original_inventory_artifact = _load_json(root, INVENTORY_PATH)
    queue, queue_artifact = _load_json(root, QUEUE_PATH)
    current_inventory, current_inventory_artifact = _load_json(root, CONTINUATION_INVENTORY_PATH)
    current_progress, current_progress_artifact = _load_json(root, DISTINCT_PROGRESS_PATH)
    binding, binding_artifact = _load_json(root, CONTINUATION_BINDING_PATH)
    initial_budget = json.loads((root / EXECUTION_BUDGET_PATH).read_text("utf-8"))
    if initial_budget.get("active_run_started_utc") is not None:
        raise CadenceArchiveRecoveryError("campaign_budget_already_active")
    source_info, _source_metadata, rows_by_product = _load_source_population(root)
    budget = CadenceExecutionBudget(root, source_info)
    budget_closed = False
    initial_counters = {
        "logical_requests": dict(initial_budget["logical_requests"]),
        "source_response_bytes": initial_budget["source_response_bytes_charged"],
        "archive_product_attempts": initial_budget["archive_product_attempts_charged"],
        "archive_product_bytes": initial_budget["archive_product_bytes_charged"],
        "unique_exposure_pairs": len(initial_budget["archive_product_pairs"]),
        "unique_product_identities": len(initial_budget["archive_product_identities"]),
    }
    try:
        if (
            parent_inventory.get("schema_name")
            != "phase03_cadence_first_archive_recovery_inventory"
            or parent_inventory.get("minimum_evaluation", {}).get("minimums_met") is not False
            or current_inventory.get("code_head") != "7fc56bb35fd4050687cc30780242c286b927d45a"
            or current_inventory.get("selection_scope", {}).get("newly_authorized_position_33")
            != POSITION_33_ID
            or current_progress.get("status") != "recovery_complete"
            or current_inventory_artifact["sha256"]
            != "863c9914da3bb67cedb4ad42433ec17ba3628c39368650c1f6d8bfd7a1ec3918"
            or binding.get("code", {}).get("clean_head") != current_inventory["code_head"]
            or binding.get("plan", {}).get("sha256") != PLAN_SHA256
            or binding.get("predecessors", {})
            .get("previous_cumulative_inventory", {})
            .get("sha256")
            != "a6e9d8817a238659be58db2f0680a475c1441297413e01b2d3854c738f43887d"
            or parent_inventory.get("artifact_parent_sha256")
            != "a6e9d8817a238659be58db2f0680a475c1441297413e01b2d3854c738f43887d"
            or initial_counters["logical_requests"] != {"ibe": 123, "skybot": 116, "horizons": 146}
            or initial_counters["source_response_bytes"] != 535489938
            or initial_counters["archive_product_attempts"] != 529
            or initial_counters["archive_product_bytes"] != 10908269470
            or initial_counters["unique_exposure_pairs"] != 192
            or initial_counters["unique_product_identities"] != 384
        ):
            raise CadenceArchiveRecoveryError("distinct_reconciliation_parent_or_budget_mismatch")

        scope = _recovery_scope(root, original_inventory, queue)
        selected_prep_ids = scope["selected_preparation_ids"]
        if len(selected_prep_ids) != 32 or selected_prep_ids[-1] != POSITION_33_ID:
            raise CadenceArchiveRecoveryError("distinct_preparation_population_invalid")
        if [row["queue_position"] for row in scope["selected_queue_rows"]] != list(range(1, 36)):
            raise CadenceArchiveRecoveryError("distinct_proposal_queue_positions_incomplete")
        if any(
            scope["selected_queue_rows"][position - 1]["preparation_id"] not in selected_prep_ids
            for position in (34, 35)
        ):
            raise CadenceArchiveRecoveryError("queue34_35_do_not_reuse_selected_preparation")

        schedules = {
            hashlib.sha256(
                json.dumps(
                    [row["group"], row["ordered_exposure_ids"]], separators=(",", ":")
                ).encode()
            ).hexdigest()[:24]: row
            for row in source_info["population"]["frozen_windows"]
        }
        metadata_records, row_parent = _metadata_records_by_rows(root, source_info["population"])
        stage_b_by_key = {
            (row.get("schedule_id"), int(row.get("object_number"))): row
            for row in original_inventory["stage_b"]
        }
        budget_state = budget.state
        horizons = _RetainedHorizonsOnly(root, budget_state)
        curator_config_data, config_sha = load_campaign_config(root, config_path)
        phase00 = load_phase00_config(root / "configs/phase00.toml", root)
        phase02 = load_phase02_config(root / curator_config_data["engine"]["config_path"], root)
        if phase02.source_sha256 != curator_config_data["engine"]["config_sha256"]:
            raise CadenceArchiveRecoveryError("accepted_phase02_engine_config_digest_mismatch")
        curator_config = BenchmarkConfig(
            raw={
                "selection": {
                    "minimum_speed_arcsec_min": curator_config_data["selection"][
                        "minimum_speed_arcsec_min"
                    ],
                    "maximum_speed_arcsec_min": curator_config_data["selection"][
                        "maximum_speed_arcsec_min"
                    ],
                    "minimum_usable_frames": curator_config_data["selection"][
                        "minimum_usable_frames"
                    ],
                    "minimum_span_minutes": curator_config_data["selection"][
                        "minimum_span_minutes"
                    ],
                    "central_roi_margin_px": curator_config_data["selection"][
                        "central_roi_margin_pixels"
                    ],
                }
            },
            path=root / config_path,
            sha256=config_sha,
        )
        observer_bytes, observer_evidence = load_i41_observatory_source(root)
        candidates_by_position = {}
        for item in parent_inventory["inventory_cases"]:
            position = int(item["recovery_queue_position"])
            candidates_by_position[position] = dict(item)
        for item in current_inventory["inventory_cases"]:
            position = int(item["recovery_queue_position"])
            if position in candidates_by_position:
                raise CadenceArchiveRecoveryError("position33_candidate_duplicate_parent")
            candidates_by_position[position] = dict(item)
        for candidate in candidates_by_position.values():
            candidate["source_truth_artifact"] = dict(candidate["truth_artifact"])
            candidate["truth_record"] = _read_checked_json_artifact(
                root, candidate["truth_artifact"]
            )

        # Position 15 was a completed, geometry-ineligible preparation excluded
        # from tranche-1 candidate rows; retain its exact old truth and products.
        position_15_truth_review_path = CORRECTED_PREP_ROOT / f"{CORRECTED_ID}-truth-review.json"
        position_15_review, position_15_review_artifact = _load_json(
            root, position_15_truth_review_path
        )
        if position_15_review.get("status") != "complete_ineligible":
            raise CadenceArchiveRecoveryError("position15_historical_truth_review_invalid")
        position_15_preparation, position_15_preparation_artifact = _load_json(
            root, CORRECTED_PREP_ROOT / f"{CORRECTED_ID}.json"
        )
        position_15_observation_set = position_15_preparation.get("observation_set")
        if not isinstance(position_15_observation_set, dict):
            raise CadenceArchiveRecoveryError("position15_observation_set_missing")
        # Only three already-selected preparations need to be materialized as
        # arrays for their exact retained truth rows: the historic completed
        # row and the two shared-preparation alternatives at positions 34–35.
        positions_to_recurate = (15, 34, 35)
        recuration_by_position = {
            position: scope["selected_queue_rows"][position - 1]
            for position in positions_to_recurate
        }
        prepared_by_pid = {}
        equivalence_proofs = []
        old_candidates_by_pid = {}
        for candidate in [
            *parent_inventory["inventory_cases"],
            *current_inventory["inventory_cases"],
        ]:
            old_candidates_by_pid.setdefault(candidate["preparation_id"], candidate)

        all_rows_cache = {}
        for position, item in recuration_by_position.items():
            schedule = schedules.get(item["schedule_id"])
            if schedule is None:
                raise CadenceArchiveRecoveryError("recurated_schedule_missing")
            rows = _window_rows(schedule, item["alternative"], rows_by_product)
            request = next(
                row
                for row in source_info["corpus"]["requests"]
                if row["utc_date"] == schedule["group"][0]
                and int(row["field_id"]) == int(schedule["group"][1])
            )
            metadata_path = root / request["response"]["path"]
            metadata_key = (schedule["group"][0], int(schedule["group"][1]))
            if metadata_key not in all_rows_cache:
                all_rows_cache[metadata_key] = parse_metadata_csv(
                    metadata_path.read_bytes(),
                    _cadence_group_key(schedule["group"][0], int(schedule["group"][1])),
                )
            caps = _offline_preparation_caps(
                budget_state=budget_state,
                row_parent=row_parent,
                all_rows=all_rows_cache[metadata_key],
                active_seconds=budget.active_remaining,
            )
            observation_set, prepared, _quality = _prepare_window(
                root,
                rows,
                metadata_records,
                phase00,
                phase02,
                offline=True,
                transport=None,
                caps=caps,
            )
            if caps["transferred_bytes_this_run"] != 0:
                raise CadenceArchiveRecoveryError("offline_recuration_transferred_product_bytes")
            pid = item["preparation_id"]
            if position == 15:
                expected_obs = position_15_observation_set
            else:
                expected_candidate = old_candidates_by_pid.get(pid)
                if expected_candidate is None:
                    raise CadenceArchiveRecoveryError("shared_preparation_parent_candidate_missing")
                expected_obs = _read_checked_json_artifact(
                    root, expected_candidate["observation_set"]
                )
            proof_sha = _verify_observation_science_equivalence(expected_obs, observation_set)
            equivalence_proofs.append(
                {
                    "queue_position": position,
                    "preparation_id": pid,
                    "expected_observation_set_sha256": (
                        position_15_preparation_artifact["sha256"]
                        if position == 15
                        else expected_candidate["observation_set"]["sha256"]
                    ),
                    "scientific_payload_sha256": proof_sha,
                    "request_evidence_only_differences_ignored": True,
                    "archive_bytes_transferred": 0,
                }
            )
            if pid not in prepared_by_pid:
                prepared_by_pid[pid] = (prepared, observation_set)
            del prepared

        # q15 must use its original completed observation record as a durable
        # artifact. Serialize the retained, byte-stable embedded observation set.
        position_15_obs_path = (
            RECOVERY_ROOT / "distinct-preparation" / "prepared" / f"{CORRECTED_ID}-retained.json"
        )
        _write_immutable_json(
            root / position_15_obs_path,
            position_15_observation_set,
            "position15_retained_observation_set_immutable_mismatch",
        )
        position_15_obs_artifact = _path_artifact(
            root,
            root / position_15_obs_path,
            "phase02_observation_set",
            "application/json",
        )

        truth_staging_dir = root / RECOVERY_ROOT / "distinct-preparation" / "truth-staging"
        truth_staging_dir.mkdir(parents=True, exist_ok=True)
        if truth_staging_dir.is_symlink():
            raise CadenceArchiveRecoveryError("reconciled_truth_directory_symlink_rejected")
        final_truth_dir = root / RECOVERY_ROOT / "distinct-preparation" / "truth-final"
        final_truth_dir.mkdir(parents=True, exist_ok=True)
        if final_truth_dir.is_symlink():
            raise CadenceArchiveRecoveryError("reconciled_truth_directory_symlink_rejected")
        observer_source = observer_evidence
        # Retain the exact source-operation evidence for the deterministic
        # schedule-index association; no client in this function can request.
        budget_view = SimpleNamespace(state=budget_state)
        for position in positions_to_recurate:
            item = recuration_by_position[position]
            schedule = schedules[item["schedule_id"]]
            stage = stage_b_by_key.get((item["schedule_id"], int(item["object_number"])))
            if stage is None or stage.get("status") != "preliminary_passed":
                raise CadenceArchiveRecoveryError("recurated_candidate_stage_b_parent_invalid")
            prepared, observation_set = prepared_by_pid[item["preparation_id"]]
            starts, mids, ends = _truth_times(prepared)
            sky_evidence = _sky_evidence_for_schedule(
                None, budget_view, int(item["schedule_index"]), item["schedule_id"]
            )
            observation_artifact = (
                position_15_obs_artifact
                if position == 15
                else old_candidates_by_pid[item["preparation_id"]]["observation_set"]
            )
            horizons.current_operation_id = (
                f"horizons-final/{item['preparation_id']}/{item['object_number']}"
            )
            candidate, truth_record, truth_artifact, window_case = _curate_truth_object(
                root,
                _window_rows(schedule, item["alternative"], rows_by_product),
                item["window_id"],
                prepared,
                starts,
                mids,
                ends,
                {"number": int(item["object_number"])},
                horizons,
                curator_config,
                phase02,
                truth_staging_dir,
                observation_artifact,
                sky_evidence,
                observer_bytes,
                observer_source,
            )
            candidate.update(
                {
                    "window_id": item["window_id"],
                    "physical_window_id": item["schedule_id"],
                    "product_tuple": item["product_tuple"],
                    "exposure_identities": item["exposure_identities"],
                    "detector_filter_night_group": [
                        int(schedule["group"][1]),
                        int(item["alternative"]["ccdid"]),
                        int(item["alternative"]["qid"]),
                        "zr",
                        str(schedule["group"][0]),
                    ],
                    "utc_night": str(schedule["group"][0]),
                    "pool_hash_rank": f"{int(item['object_number']):010d}",
                    "alternative_rank": int(item["alternative_rank"]),
                    "magnitude_bin": item["magnitude_bin"],
                    "truth_artifact": truth_artifact,
                    "source_truth_artifact": dict(truth_artifact),
                    "observation_set": observation_artifact,
                    "crowded": False,
                    "strata": [],
                    "window_start_utc": _utc(starts[0]),
                    "preparation_id": item["preparation_id"],
                    "truth_record": truth_record,
                    "inventory_window_case": window_case,
                    "recovery_queue_position": position,
                }
            )
            candidates_by_position[position] = candidate

        if set(candidates_by_position) != set(range(1, 36)):
            raise CadenceArchiveRecoveryError("complete_distinct_candidate_positions_missing")
        if len(candidates_by_position) != 35:
            raise CadenceArchiveRecoveryError("complete_distinct_candidate_count_invalid")

        windows_by_pid = {row["preparation_id"]: dict(row) for row in parent_inventory["windows"]}
        current_windows = {row["preparation_id"]: dict(row) for row in current_inventory["windows"]}
        if set(windows_by_pid) != set(selected_prep_ids) - {POSITION_33_ID}:
            raise CadenceArchiveRecoveryError("tranche1_completed_window_population_mismatch")
        if set(current_windows) != {CORRECTED_ID, POSITION_33_ID}:
            raise CadenceArchiveRecoveryError("position33_window_population_mismatch")
        if current_windows[CORRECTED_ID].get("quality") != windows_by_pid[CORRECTED_ID].get(
            "quality"
        ) or current_windows[CORRECTED_ID].get("crowding") != windows_by_pid[CORRECTED_ID].get(
            "crowding"
        ):
            raise CadenceArchiveRecoveryError("position15_crowding_recomputation_mismatch")
        windows_by_pid[POSITION_33_ID] = current_windows[POSITION_33_ID]
        windows = [windows_by_pid[pid] for pid in selected_prep_ids]
        if len(windows) != 32 or {row["preparation_id"] for row in windows} != set(
            selected_prep_ids
        ):
            raise CadenceArchiveRecoveryError("complete_32_preparation_window_set_invalid")
        fractions = [float(row["crowding"]["fraction"]) for row in windows]
        if any(not np.isfinite(value) or value < 0 for value in fractions):
            raise CadenceArchiveRecoveryError("complete_window_crowding_stat_invalid")
        crowding_cut = float(np.quantile(fractions, 0.75))
        from indoria.benchmark.selection import assign_strata

        candidates = [candidates_by_position[position] for position in range(1, 36)]
        truth_reconciliation = []
        for candidate in candidates:
            matching_window = windows_by_pid[candidate["preparation_id"]]
            fraction = float(matching_window["crowding"]["fraction"])
            candidate["crowding_fraction"] = fraction
            candidate["crowding_fraction_window"] = fraction
            candidate["crowded"] = fraction >= crowding_cut
            candidate["eligibility"]["crowding_window_fraction"] = fraction
            candidate["eligibility"]["crowding_upper_quartile_cut"] = crowding_cut
            candidate["eligibility"]["crowding_inventory_window_count"] = 32
            if not candidate["eligibility"].get("reasons"):
                candidate["strata"] = list(assign_strata(candidate))
            else:
                candidate["strata"] = []
            candidate["truth_record"]["eligibility"] = candidate["eligibility"]
            candidate["truth_record"]["strata"] = candidate["strata"]
            resealed = seal_record(
                {
                    key: value
                    for key, value in candidate["truth_record"].items()
                    if key != "record_id"
                }
            )
            truth_path = (
                final_truth_dir / f"{candidate['case_id']}-{candidate['object_number']}.json"
            )
            _write_immutable_json(
                truth_path,
                resealed,
                "reconciled_truth_artifact_immutable_mismatch",
            )
            truth_artifact = _path_artifact(root, truth_path, "benchmark_truth", "application/json")
            candidate["truth_artifact"] = truth_artifact
            candidate["truth_record"] = resealed
            candidate["inventory_window_case"] = {
                "case_id": candidate["case_id"],
                "object_number": int(candidate["object_number"]),
                "eligibility": candidate["eligibility"],
                "strata": candidate["strata"],
                "truth_artifact": truth_artifact,
            }
            truth_reconciliation.append(
                {
                    "queue_position": int(candidate["recovery_queue_position"]),
                    "case_id": candidate["case_id"],
                    "object_number": int(candidate["object_number"]),
                    "source_truth_artifact": candidate["source_truth_artifact"],
                    "reconciled_truth_artifact": truth_artifact,
                }
            )
        eligible = [
            candidate
            for candidate in candidates
            if candidate.get("strata") and not candidate["eligibility"].get("reasons")
        ]
        selection = _select_cadence_cases(eligible, curator_config_data["selection"])
        current_budget_after = json.loads((root / EXECUTION_BUDGET_PATH).read_text("utf-8"))
        budget_counters_unchanged = (
            current_budget_after["logical_requests"] == initial_budget["logical_requests"]
            and current_budget_after["source_response_bytes_charged"]
            == initial_budget["source_response_bytes_charged"]
            and current_budget_after["archive_product_attempts_charged"]
            == initial_budget["archive_product_attempts_charged"]
            and current_budget_after["archive_product_bytes_charged"]
            == initial_budget["archive_product_bytes_charged"]
            and current_budget_after["archive_product_pairs"]
            == initial_budget["archive_product_pairs"]
            and current_budget_after["archive_product_identities"]
            == initial_budget["archive_product_identities"]
        )
        if not budget_counters_unchanged:
            raise CadenceArchiveRecoveryError("offline_reconciliation_changed_campaign_counters")
        operation_rows = [
            {"operation_id": key, **value}
            for key, value in sorted(budget_state["operations"].items())
        ]
        position15_prepared = {
            "preparation_id": CORRECTED_ID,
            "status": "prepared_historically_offline_revalidated",
            "observation_set": position_15_obs_artifact,
            "predecessor_preparation": position_15_preparation_artifact,
            "truth_review": position_15_review_artifact,
            "quality": position_15_preparation.get("quality"),
        }
        attempt_by_pid = {
            row["preparation_id"]: dict(row) for row in parent_inventory["preparation_attempts"]
        }
        for row in parent_inventory["preparation_attempts"]:
            attempt_by_pid[row["preparation_id"]]["status"] = "prepared"
        attempt_by_pid[CORRECTED_ID] = position15_prepared
        attempt_by_pid[POSITION_33_ID] = next(
            {"preparation_id": POSITION_33_ID, **row}
            for row in current_inventory["preparation_attempts"]
            if row["preparation_id"] == POSITION_33_ID
        )
        if len(attempt_by_pid) != 32 or set(attempt_by_pid) != set(selected_prep_ids):
            raise CadenceArchiveRecoveryError("complete_32_preparation_attempt_set_invalid")
        proposal_outcomes = [dict(row) for row in parent_inventory["proposal_outcomes"]]
        if len(proposal_outcomes) != 31:
            raise CadenceArchiveRecoveryError("tranche1_proposal_denominator_invalid")
        proposal_by_position = {int(row["queue_position"]): row for row in proposal_outcomes}
        for position in (15, 33, 34, 35):
            candidate = candidates_by_position[position]
            proposal_by_position[position] = {
                "queue_position": position,
                "preparation_id": candidate["preparation_id"],
                "object_number": int(candidate["object_number"]),
                "schedule_id": candidate["physical_window_id"],
                "status": "final_truth_measured",
                "failure": None,
                "truth_response_reused": True,
            }
        proposal_outcomes = [proposal_by_position[pos] for pos in range(1, 36)]
        windows_out = []
        case_positions_by_pid: dict[str, list[dict]] = {}
        for candidate in candidates:
            case_positions_by_pid.setdefault(candidate["preparation_id"], []).append(candidate)
        for window in windows:
            record = dict(window)
            record["cases"] = [
                {
                    "case_id": candidate["case_id"],
                    "object_number": candidate["object_number"],
                    "eligibility": candidate["eligibility"],
                    "strata": candidate["strata"],
                    "truth_artifact": candidate["truth_artifact"],
                }
                for candidate in case_positions_by_pid[window["preparation_id"]]
            ]
            windows_out.append(record)
        # Current archive prep produced one q33 case row but retained all its
        # evidence. It is not treated as a second attempt or extra preparation.
        budget.close()
        budget_closed = True
        budget_state = budget.state
        result = {
            "schema_name": "phase03_cadence_first_distinct_preparation_inventory",
            "schema_version": 1,
            "campaign_id": "phase03-cadence-first-v1",
            "status": "reconciled_complete",
            "plan": {"sha256": PLAN_SHA256, "containing_commit": PLAN_COMMIT},
            "code_head": source["git_head"],
            "config_sha256": config_sha,
            "phase02_engine_config_sha256": phase02.source_sha256,
            "historical_parents": {
                "tranche1_inventory": {
                    "path": parent_path.relative_to(root).as_posix(),
                    "sha256": parent_sha,
                    "size_bytes": parent_size,
                },
                "original_cadence_inventory": original_inventory_artifact,
                "queue": queue_artifact,
                "position33_failed_attempt_inventory": current_inventory_artifact,
                "position33_progress": current_progress_artifact,
                "continuation_binding": binding_artifact,
                "cadence_population_sha256": CADENCE_POPULATION_SHA256,
            },
            "selection_scope": {
                "distinct_preparation_cap": 32,
                "distinct_preparation_count": len(selected_prep_ids),
                "distinct_preparation_ids": selected_prep_ids,
                "first_occurrence_queue_positions": scope["first_queue_positions"],
                "position33_is_32nd_distinct_preparation": True,
                "positions34_35_reuse_preparations": True,
                "queue_positions_processed": list(range(1, 36)),
                "no_substitution": True,
                "detector_outputs_used": False,
            },
            "preparation_attempts": [attempt_by_pid[pid] for pid in selected_prep_ids],
            "proposal_outcomes": proposal_outcomes,
            "windows": windows_out,
            "inventory_cases": [
                _serialize_inventory_candidate(candidate)
                | {"recovery_queue_position": candidate["recovery_queue_position"]}
                for candidate in candidates
            ],
            "crowding_recalculation": {
                "definition": "campaign relative upper quartile of unmasked non-trajectory pixels above local background plus 5 RMS using 64-pixel meshes; 10-pixel trajectory exclusion",
                "prepared_window_count": 32,
                "window_fractions": [
                    {
                        "preparation_id": row["preparation_id"],
                        "window_id": row["window_id"],
                        "fraction": row["crowding"]["fraction"],
                    }
                    for row in windows
                ],
                "upper_quartile_cut": crowding_cut,
                "computed_once_over_complete_distinct_population": True,
                "position15_recomputed_historical_value_exact_match": True,
            },
            "minimum_evaluation": {
                "minimums_met": selection["minimums_met"],
                "selection_counts": selection["selection_counts"],
                "quota_reasons": selection["quota_reasons"],
                "selected_case_ids": [row["case_id"] for row in selection["cases"]],
                "selected_objects": [row["object_number"] for row in selection["cases"]],
                "note": "Single chronological/object/exact-product global fill over the complete truth-only eligible inventory; no stratum ceiling, backtracking, detector outcome or replacement.",
            },
            "funnel": {
                "proposal_rows": 35,
                "distinct_preparations": 32,
                "prepared_windows": 32,
                "canonical_truth_rows": len(candidates),
                "eligible_candidates": len(eligible),
                "preparation_status_counts": {"prepared": 32},
                "proposal_status_counts": {
                    status: sum(row["status"] == status for row in proposal_outcomes)
                    for status in sorted({row["status"] for row in proposal_outcomes})
                },
            },
            "offline_equivalence_proofs": equivalence_proofs,
            "truth_reconciliation": truth_reconciliation,
            "source_and_resource_accounting": {
                "before_reconciliation": initial_counters,
                "after_reconciliation": {
                    "logical_requests": dict(budget_state["logical_requests"]),
                    "source_response_bytes": budget_state["source_response_bytes_charged"],
                    "archive_product_attempts": budget_state["archive_product_attempts_charged"],
                    "archive_product_bytes": budget_state["archive_product_bytes_charged"],
                    "unique_exposure_pairs": len(budget_state["archive_product_pairs"]),
                    "unique_product_identities": len(budget_state["archive_product_identities"]),
                    "active_seconds": budget_state["active_seconds_charged"],
                },
                "logical_requests_added": 0,
                "source_bytes_added": 0,
                "archive_attempts_added": 0,
                "archive_product_bytes_added": 0,
                "offline_archive_products_read": sum(
                    len(row["product_identities"]) * 2 for row in windows
                ),
                "truth_responses_reused": len(candidates),
                "source_operation_count": len(operation_rows),
                "source_operations_sha256": canonical_sha256(operation_rows),
                "no_network_client_instantiated": True,
                "campaign_limits": {
                    "ibe": 123,
                    "skybot": 123,
                    "horizons": 1048,
                    "source_response_bytes": RESPONSE_BYTE_CAP,
                    "archive_product_bytes": ARCHIVE_PRODUCT_CAP,
                    "exposure_pairs": MAX_EXPOSURE_PAIRS,
                    "product_identities": MAX_PRODUCT_IDENTITIES,
                    "active_seconds": ACTIVE_SECONDS_CAP,
                },
            },
            "historical_artifacts_unchanged": True,
            "truth_or_detector_outcomes_used_for_curation": False,
        }
        output_path = root / DISTINCT_RECONCILED_INVENTORY_PATH
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_immutable_json(
            output_path, result, "distinct_reconciled_inventory_immutable_mismatch"
        )
        result["artifact"] = _artifact(root, DISTINCT_RECONCILED_INVENTORY_PATH)
        return result
    finally:
        if not budget_closed:
            budget.close()


def freeze_reconciled_distinct_preparation_inventory(
    root: Path,
    config_path: Path,
    *,
    reconciled_inventory_path: Path | None = None,
) -> dict:
    """Export neutral bundles and Freeze B from the reviewed offline reconciliation.

    This path performs no source requests and never re-runs image preparation or
    truth screening. It replays the frozen global selector over the immutable
    reconciliation, verifies its parent budget and cadence commitment, then
    creates the ordinary cadence-first Freeze B artifacts for the accepted blind
    runner.
    """
    import subprocess
    import time

    from indoria.benchmark.bundle import export_bundle
    from indoria.benchmark.cadence_binding import (
        FREEZE_PATH,
        POPULATION_COMMITMENT_PATH,
        validate_private_population_commitment,
    )
    from indoria.benchmark.cadence_execution import (
        FREEZE_B_PATH,
        _select_cadence_cases,
    )
    from indoria.benchmark.schemas import validate_record, verify_artifact

    root = root.resolve()
    source = source_identity(root)
    if source.get("git_dirty") is not False or not isinstance(source.get("git_head"), str):
        raise CadenceArchiveRecoveryError("distinct_freeze_requires_clean_code")
    config, config_sha = load_campaign_config(root, config_path)
    reconciled_path = reconciled_inventory_path or DISTINCT_RECONCILED_INVENTORY_PATH
    reconciled_path = reconciled_path if reconciled_path.is_absolute() else root / reconciled_path
    reconciled_path = reconciled_path.resolve(strict=True)
    reconciled_path.relative_to(root)
    reconciled_sha, reconciled_size = sha256_file(reconciled_path)
    reconciled = json.loads(reconciled_path.read_text("utf-8"))
    if (
        reconciled.get("schema_name") != "phase03_cadence_first_distinct_preparation_inventory"
        or reconciled.get("schema_version") != 1
        or reconciled.get("status") != "reconciled_complete"
        or reconciled.get("plan") != {"sha256": PLAN_SHA256, "containing_commit": PLAN_COMMIT}
        or reconciled.get("minimum_evaluation", {}).get("minimums_met") is not True
        or reconciled.get("truth_or_detector_outcomes_used_for_curation") is not False
        or reconciled.get("config_sha256") != config_sha
        or reconciled.get("historical_artifacts_unchanged") is not True
    ):
        raise CadenceArchiveRecoveryError("distinct_freeze_reconciliation_invalid")
    if reconciled.get("artifact", {}).get("sha256") not in (None, reconciled_sha):
        raise CadenceArchiveRecoveryError("distinct_freeze_reconciliation_digest_mismatch")
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", reconciled["code_head"], source["git_head"]],
            cwd=root,
            check=True,
            capture_output=True,
        )
    except (KeyError, OSError, subprocess.CalledProcessError) as error:
        raise CadenceArchiveRecoveryError(
            "distinct_freeze_code_not_descended_from_reconciliation"
        ) from error

    inventory_path = root / CAMPAIGN_ROOT / "cadence-first-distinct-preparation-inventory.json"
    freeze_path = root / FREEZE_B_PATH
    result_path = root / CAMPAIGN_ROOT / "distinct-preparation" / "freeze-result.json"
    bundle_root = root / CAMPAIGN_ROOT / "blind-bundles-distinct-preparation-final"
    if any(path.exists() for path in (inventory_path, freeze_path, result_path, bundle_root)):
        raise CadenceArchiveRecoveryError("distinct_freeze_outputs_are_immutable")

    initial_budget = json.loads((root / EXECUTION_BUDGET_PATH).read_text("utf-8"))
    if initial_budget.get("active_run_started_utc") is not None:
        raise CadenceArchiveRecoveryError("campaign_budget_already_active")
    reconciled_resources = reconciled["source_and_resource_accounting"]["after_reconciliation"]
    current_counters = {
        "logical_requests": dict(initial_budget["logical_requests"]),
        "source_response_bytes": initial_budget["source_response_bytes_charged"],
        "archive_product_attempts": initial_budget["archive_product_attempts_charged"],
        "archive_product_bytes": initial_budget["archive_product_bytes_charged"],
        "unique_exposure_pairs": len(initial_budget["archive_product_pairs"]),
        "unique_product_identities": len(initial_budget["archive_product_identities"]),
        "active_seconds": initial_budget["active_seconds_charged"],
    }
    if (
        any(
            current_counters[key] != reconciled_resources[key]
            for key in current_counters
            if key != "active_seconds"
        )
        or current_counters["active_seconds"] < reconciled_resources["active_seconds"]
    ):
        raise CadenceArchiveRecoveryError("distinct_freeze_budget_parent_mismatch")

    source_info, _metadata_records, _rows_by_product = _load_source_population(root)
    original_freeze = source_info["freeze"]
    original_commitment = validate_private_population_commitment(
        root,
        current_code_head=original_freeze["code_head"],
        freeze_sha256=source_info["freeze_artifact"]["sha256"],
    )
    phase02 = load_phase02_config(root / config["engine"]["config_path"], root)
    if phase02.source_sha256 != config["engine"]["config_sha256"]:
        raise CadenceArchiveRecoveryError("accepted_phase02_engine_config_digest_mismatch")

    candidates = reconciled.get("inventory_cases")
    if not isinstance(candidates, list) or len(candidates) != 35:
        raise CadenceArchiveRecoveryError("distinct_freeze_candidate_population_invalid")
    eligible = [
        candidate
        for candidate in candidates
        if candidate.get("strata") and not candidate.get("eligibility", {}).get("reasons")
    ]
    selection = _select_cadence_cases(eligible, config["selection"])
    recorded_selection = reconciled["minimum_evaluation"]
    expected_case_ids = [candidate["case_id"] for candidate in selection["cases"]]
    expected_objects = [int(candidate["object_number"]) for candidate in selection["cases"]]
    if (
        not selection["minimums_met"]
        or recorded_selection.get("minimums_met") is not True
        or recorded_selection.get("selection_counts") != selection["selection_counts"]
        or recorded_selection.get("selected_case_ids") != expected_case_ids
        or recorded_selection.get("selected_objects") != expected_objects
        or recorded_selection.get("quota_reasons") != selection["quota_reasons"]
        or len(expected_case_ids) != len(set(expected_case_ids))
    ):
        raise CadenceArchiveRecoveryError("distinct_freeze_selector_replay_mismatch")

    budget = CadenceExecutionBudget(root, source_info)
    try:
        selected_keys = {
            (item["case_id"], int(item["object_number"])) for item in selection["cases"]
        }
        bundle_by_key = {}
        for candidate in selection["cases"]:
            case_id = candidate["case_id"]
            case_dir = bundle_root / case_id
            truth_path = verify_artifact(root, candidate["truth_artifact"])
            truth_record = validate_record(
                json.loads(truth_path.read_text("utf-8")), "benchmark_truth"
            )
            if (
                truth_record.get("case_id") != case_id
                or truth_record.get("object_number") != int(candidate["object_number"])
                or truth_path.is_symlink()
            ):
                raise CadenceArchiveRecoveryError("distinct_freeze_truth_parent_mismatch")
            observation_artifact = candidate["observation_set"]
            observation_path = root / observation_artifact["path"]
            if observation_path.is_symlink() or sha256_file(observation_path) != (
                observation_artifact["sha256"],
                observation_artifact["size_bytes"],
            ):
                raise CadenceArchiveRecoveryError("distinct_freeze_observation_parent_mismatch")
            observation_record = json.loads(observation_path.read_text("utf-8"))
            bundle_record = export_bundle(
                root,
                case_dir,
                observation_record,
                phase02.source_path,
                engine_head=source["git_head"],
                engine_plan_sha256=phase02.values["plan"]["sha256"],
                case_id=case_id,
            )
            bundle_path = case_dir / "bundle.json"
            atomic_json(bundle_path, bundle_record)
            bundle_by_key[(case_id, int(candidate["object_number"]))] = _path_artifact(
                root, bundle_path, "blind_bundle", "application/json"
            )

        inventory_cases = []
        for candidate in candidates:
            copy = json.loads(json.dumps(candidate))
            key = (copy["case_id"], int(copy["object_number"]))
            if key in selected_keys:
                copy["bundle"] = bundle_by_key[key]
            inventory_cases.append(copy)

        cadence_freeze_artifact = _path_artifact(
            root, root / FREEZE_PATH, "phase03_cadence_first_population_freeze", "application/json"
        )
        cadence_commitment_artifact = {
            "path": POPULATION_COMMITMENT_PATH.as_posix(),
            "sha256": original_commitment["artifact"]["sha256"],
            "size_bytes": original_commitment["artifact"]["size_bytes"],
            "kind": "phase03_cadence_first_population_commitment",
            "media_type": "application/json",
        }
        reconciliation_artifact = {
            "path": reconciled_path.relative_to(root).as_posix(),
            "sha256": reconciled_sha,
            "size_bytes": reconciled_size,
            "kind": "phase03_cadence_first_distinct_preparation_inventory",
            "media_type": "application/json",
        }
        historical_inventory = json.loads((root / INVENTORY_PATH).read_text("utf-8"))
        historical_resource_summary = historical_inventory.get("resource_summary", {})
        if (
            historical_resource_summary.get("stage_a_schedules") != 122
            or historical_resource_summary.get("preliminary_horizons_rows") != 146
        ):
            raise CadenceArchiveRecoveryError("distinct_freeze_historical_resource_parent_mismatch")
        resource_summary = {
            **historical_resource_summary,
            "ibe_logical_requests": current_counters["logical_requests"]["ibe"],
            "skybot_logical_requests": current_counters["logical_requests"]["skybot"],
            "horizons_logical_requests": current_counters["logical_requests"]["horizons"],
            "total_source_response_bytes": current_counters["source_response_bytes"],
            "archive_product_pairs": current_counters["unique_exposure_pairs"],
            "archive_product_identities": current_counters["unique_product_identities"],
            "archive_product_attempts": current_counters["archive_product_attempts"],
            "archive_product_bytes": current_counters["archive_product_bytes"],
            "active_seconds": current_counters["active_seconds"]
            + (time.monotonic() - budget.run_started),
            "queue_rows": 35,
            "full_preparations_attempted": 32,
            "successful_preparations": 32,
            "eligible_candidates": len(eligible),
            "source_counts_parent": reconciled["source_and_resource_accounting"],
        }
        inventory_doc = {
            "schema_name": "phase03_cadence_first_inventory",
            "schema_version": 1,
            "campaign_id": "phase03-cadence-first-v1",
            "plan_sha256": PLAN_SHA256,
            "plan_containing_commit": PLAN_COMMIT,
            "created_at_utc": _utc_now(),
            "status": "success",
            "minimums_met": True,
            "cadence_population_freeze": cadence_freeze_artifact,
            "cadence_population_commitment": cadence_commitment_artifact,
            "distinct_preparation_reconciliation": reconciliation_artifact,
            "truth_requests": reconciled["truth_reconciliation"],
            "proposal_outcomes": reconciled["proposal_outcomes"],
            "preparation_queue": reconciled["historical_parents"]["queue"],
            "windows": reconciled["windows"],
            "preparation_attempts": reconciled["preparation_attempts"],
            "inventory_cases": inventory_cases,
            "selection": {
                "minimums_met": True,
                "selection_counts": selection["selection_counts"],
                "selected_case_ids": expected_case_ids,
                "selected_objects": expected_objects,
                "quota_reasons": selection["quota_reasons"],
                "algorithm": "single_global_fill_by_window_start_numeric_asteroid_exact_product_tuple_v1",
                "per_primary_stratum_ceiling": None,
                "backtracking": False,
            },
            "resource_summary": resource_summary,
            "truth_or_detector_outcomes_used_for_curation": False,
            "historical_object_aware_cases_included": False,
            "detector_extraction_stationary_suppression_linker_scoring_invoked": False,
            "candidate_output_freeze": None,
            "blind_execution": None,
            "scoring": None,
        }

        # Close the shared campaign clock after bundle preparation, then seal the
        # records with its exact charged total. No network client is instantiated.
        budget.close()
        resource_summary["active_seconds"] = budget.state["active_seconds_charged"]
        inventory_doc["resource_summary"] = resource_summary
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        _write_immutable_json(
            inventory_path, inventory_doc, "distinct_freeze_inventory_immutable_mismatch"
        )
        inventory_artifact = _path_artifact(
            root, inventory_path, "phase03_cadence_first_inventory", "application/json"
        )
        freeze_b = seal_record(
            {
                "schema_name": "benchmark_freeze",
                "schema_version": 5,
                "status": "success",
                "created_at_utc": _utc_now(),
                "plan_id": "phase-03",
                "plan_sha256": PLAN_SHA256,
                "curation_mode": "cadence_first_v1",
                "cadence_population_freeze": cadence_freeze_artifact,
                "cadence_population_commitment": cadence_commitment_artifact,
                "inventory": inventory_artifact,
                "code_head": source["git_head"],
                "code_dirty": source["git_dirty"],
                "source_inventory": source["source_inventory"],
                "environment": environment_identity(root),
                "config_sha256": config_sha,
                "engine_config_sha256": phase02.source_sha256,
                "cases": [
                    {
                        "case_id": candidate["case_id"],
                        "window_id": candidate["window_id"],
                        "bundle": bundle_by_key[
                            (candidate["case_id"], int(candidate["object_number"]))
                        ],
                        "truth": candidate["truth_artifact"],
                        "object_number": int(candidate["object_number"]),
                        "strata": candidate["strata"],
                    }
                    for candidate in selection["cases"]
                ],
                "truth_sha256": canonical_sha256(
                    sorted(
                        candidate["truth_artifact"]["sha256"] for candidate in selection["cases"]
                    )
                ),
                "input_sha256": canonical_sha256(
                    sorted(
                        bundle_by_key[(candidate["case_id"], int(candidate["object_number"]))][
                            "sha256"
                        ]
                        for candidate in selection["cases"]
                    )
                ),
                "minimums_met": True,
                "selection_counts": selection["selection_counts"],
                "resource_counters": resource_summary,
            }
        )
        from indoria.benchmark.schemas import validate_record

        validate_record(freeze_b, "benchmark_freeze")
        _write_immutable_json(freeze_path, freeze_b, "distinct_freeze_b_immutable_mismatch")
        result = {
            "status": "freeze_b_created_waiting_for_private_commitment",
            "inventory": inventory_artifact,
            "freeze_b": _path_artifact(root, freeze_path, "benchmark_freeze", "application/json"),
            "reconciliation_parent": reconciliation_artifact,
            "selection_counts": selection["selection_counts"],
            "selected_case_ids": expected_case_ids,
            "selected_objects": expected_objects,
            "minimums_met": True,
            "source_requests_added": 0,
            "network_client_instantiated": False,
            "resource_summary": resource_summary,
        }
        _write_immutable_json(result_path, result, "distinct_freeze_result_immutable_mismatch")
        return result
    finally:
        if budget.state.get("active_run_started_utc") is not None:
            budget.close()
