"""Bounded recovery of the original cadence-first archive preparation rows.

This module deliberately does not construct a new cadence/truth inventory.  It
seals the exact historical preparation selection and provides the separately
authorized one-product archive service canary.
"""

from __future__ import annotations

from pathlib import Path

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.benchmark.cadence_binding import CAMPAIGN_ROOT, _read_json
from indoria.benchmark.cadence_execution import (
    CadenceExecutionBudget,
    _load_source_population,
)
from indoria.benchmark.cadence_first import load_campaign_config
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError, IntegrityError
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PLAN_SHA256 = "eaa0aff6869e683cfeb77c47b66c1dc158e6a1ba4fecc6b8cf5e92f153d65684"
PLAN_COMMIT = "b50594d0dc629690094d25d4025a45b698d49111"
HISTORICAL_INVENTORY_SHA256 = "df974a06b36fb2b6dba6131b7a88ccc06d9d711bb7dbdfda6bcb8efa45007f35"
CADENCE_POPULATION_SHA256 = "4cf8c28e0fc0837b6c5d2cce7f48eb6f297b134920dc8b3803c3610ecf59c6ca"
RECOVERY_ROOT = CAMPAIGN_ROOT / "archive-recovery"
INVENTORY_PATH = CAMPAIGN_ROOT / "cadence-first-inventory.json"
QUEUE_PATH = CAMPAIGN_ROOT / "truth-preparation-queue.json"
EXECUTION_BUDGET_PATH = CAMPAIGN_ROOT / "execution-budget.json"
CORRECTED_PREP_ROOT = CAMPAIGN_ROOT / "corrected-preparation"


class CadenceArchiveRecoveryError(RuntimeError):
    """The immutable recovery selection or its acquisition authority is invalid."""


def _artifact(root: Path, path: Path) -> dict:
    digest, size = sha256_file(root / path)
    return {"path": path.as_posix(), "sha256": digest, "size_bytes": size}


def _load_json(root: Path, path: Path) -> tuple[dict, dict]:
    value, artifact = _read_json(root / path, root)
    if not isinstance(value, dict):
        raise CadenceArchiveRecoveryError("recovery_parent_is_not_an_object")
    return value, artifact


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
