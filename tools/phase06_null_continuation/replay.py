"""Corrected single replay of the frozen 44-execution null-feasibility study.

This is launcher-only code. It binds a replay to one exact, clean, frozen science commit and a
sealed corrected wheel; it never imports or shadows ``indoria`` and changes no scientific rule.
The historical continuation (science commit ``0ea4af1``) is a different manifest schema and is
never accepted here, and the replay is never accepted by the historical validators.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .accounting import (
    CONTRACT_VERSION,
    LEGACY_NOTE,
    NOT_ACCOUNTED_STATUSES,
    TERMINAL_SCIENTIFIC_STATUSES,
)
from .assignment import build_replay_assignment, verify_replay_assignment
from .common import (
    GIB,
    REPLAY_SCHEMA,
    REPLAY_SCIENCE_COMMIT,
    SCIENCE_COMMIT,
    atomic_json_file,
    sha256_file,
)

STATEMENT = (
    "one corrected replay of the frozen 44-execution null-feasibility study under a reviewed "
    "wrap-safe geometry conformance correction; the original study is closed and immutable"
)
EXECUTION_MANIFEST_SCHEMA = "phase06-package0-null-feasibility-execution-manifest-v1"
REPLAY_STATES = 3_604_480
REPLAY_CPU_SECONDS = 8 * 3600
REPLAY_WALL_SECONDS = 2 * 3600
REPLAY_MERGE_MEMORY_BYTES = 12 * GIB


def build_replay_execution_manifest(
    original_manifest_path: Path,
    *,
    code_commit: str,
    wheel_path: str,
    wheel_sha256: str,
    prevalidation_charge: dict[str, Any],
) -> dict[str, Any]:
    """Frozen-study execution manifest rebound to the corrected commit and sealed wheel.

    Every scientific identity (study, grid, noise, assets, lock, roster, schema versions,
    geometry regression, resource limits) is copied unchanged from the original execution
    manifest; only the code commit, wheel and prevalidation charge are rebound.
    """

    manifest = json.loads(Path(original_manifest_path).read_text("utf-8"))
    manifest = {
        **manifest,
        "code_commit": code_commit,
        "code_branch": "detached-at-frozen-science-commit",
        "wheel_path": wheel_path,
        "wheel_sha256": wheel_sha256,
        "prevalidation_charge": prevalidation_charge,
    }
    return manifest


def build_replay_manifest(
    *,
    execution_manifest_path: Path,
    original_manifest_path: Path,
    roster: Sequence[tuple[str, str]],
    scheduler_repo: str,
    scheduler_commit: str,
    historical_closure: dict[str, Any],
    replay_authorization_record_sha256: str | None,
    approval_record_sha256: str | None = None,
    status: str = "draft_unapproved",
    scheduler_path: str = "tools/phase06_null_continuation",
) -> dict[str, Any]:
    execution = json.loads(Path(execution_manifest_path).read_text("utf-8"))
    original = json.loads(Path(original_manifest_path).read_text("utf-8"))
    for key in (
        "study_sha256",
        "approval_record_sha256",
        "resource_proposal_sha256",
        "parent_plandoc_sha256",
        "physical_spec_sha256",
        "grid_sha256",
        "noise_a_sha256",
        "noise_b_sha256",
        "lock_sha256",
        "assets_manifest_sha256",
        "truth_generator_sha256",
        "geometry_regression_sha256",
        "execution_roster",
        "evidence_schema_versions",
        "resource_limits",
        "environment",
    ):
        if execution[key] != original[key]:
            raise ValueError(f"replay_execution_manifest_changed_frozen_identity:{key}")
    charge = execution["prevalidation_charge"]
    return {
        "schema": REPLAY_SCHEMA,
        "mode": "replay",
        "status": status,
        "statement": STATEMENT,
        "historical_study": historical_closure,
        "replay_authorization_record_sha256": replay_authorization_record_sha256,
        "approval_record_sha256_for_replay": approval_record_sha256,
        "disposition_completeness": {
            "contract_version": CONTRACT_VERSION,
            "campaign_completeness_argument": "execution_accounted_complete",
            "frozen_final_disposition_modified": False,
            "terminal_scientific_statuses": sorted(TERMINAL_SCIENTIFIC_STATUSES),
            "not_accounted_statuses": sorted(NOT_ACCOUNTED_STATUSES),
            "legacy_serial_predicate": LEGACY_NOTE,
        },
        "execution_manifest_path": str(Path(execution_manifest_path).resolve()),
        "execution_manifest_sha256": sha256_file(execution_manifest_path),
        "historical_original_manifest_sha256": sha256_file(original_manifest_path),
        "study_sha256": execution["study_sha256"],
        "approval_record_sha256": execution["approval_record_sha256"],
        "resource_proposal_sha256": execution["resource_proposal_sha256"],
        "parent_plandoc_sha256": execution["parent_plandoc_sha256"],
        "physical_spec_sha256": execution["physical_spec_sha256"],
        "prevalidation_charge": charge,
        "assignment": build_replay_assignment(roster),
        "scheduler_code": {
            "repo": scheduler_repo,
            "commit": scheduler_commit,
            "path": scheduler_path,
            "role": "launcher-only; never imports or shadows the indoria package",
        },
        "science": {
            "code_repo": execution["code_repo"],
            "code_commit": execution["code_commit"],
            "code_branch_note": "science tree is detached at the frozen corrected commit and "
            "must be clean at launch",
            "wheel_path": execution["wheel_path"],
            "wheel_sha256": execution["wheel_sha256"],
            "lock_path": execution["lock_path"],
            "lock_sha256": execution["lock_sha256"],
            "assets_root": execution["assets_root"],
            "assets_manifest_path": execution["assets_manifest_path"],
            "assets_manifest_sha256": execution["assets_manifest_sha256"],
            "truth_generator_sha256": execution["truth_generator_sha256"],
            "environment": execution["environment"],
        },
        "resource_limits": {
            "workers": 6,
            "aggregate_memory_bytes": 12 * GIB,
            "per_execution_memory_bytes": 4 * GIB,
            "swap_bytes": 0,
            "aggregate_cpu_seconds": REPLAY_CPU_SECONDS,
            "continuation_wall_seconds": REPLAY_WALL_SECONDS,
            "grid_job_seconds": 1200,
            "incremental_disk_bytes": 16 * GIB,
            "synthetic_original_grid_states": REPLAY_STATES,
            "states_already_charged": 0,
            "states_remaining_reservation": REPLAY_STATES,
            "numerical_threads": 1,
            "merge_post_processing_memory_bytes": REPLAY_MERGE_MEMORY_BYTES,
            "scientific_retries": 0,
            "prior_charges": {
                "cpu_seconds": float(charge["cpu_seconds"]),
                "elapsed_seconds": 0.0,
                "states": 0,
                "disk_bytes": 0,
            },
        },
        "host_preflight": {"mem_available_min_bytes": 14 * GIB},
    }


def validate_replay_launchable(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != REPLAY_SCHEMA or manifest.get("mode") != "replay":
        raise ValueError("replay_manifest_schema_invalid")
    if manifest.get("status") != "approved":
        raise ValueError("replay_manifest_not_approved")
    if manifest.get("statement") != STATEMENT:
        raise ValueError("replay_manifest_statement_missing")
    for key in ("replay_authorization_record_sha256", "approval_record_sha256_for_replay"):
        value = manifest.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"replay_manifest_{key}_missing")
    commit = manifest["science"]["code_commit"]
    if commit == SCIENCE_COMMIT:
        raise ValueError("replay_manifest_must_not_bind_the_historical_science_commit")
    if commit != REPLAY_SCIENCE_COMMIT:
        raise ValueError("replay_manifest_science_commit_not_the_frozen_corrected_commit")
    completeness = manifest.get("disposition_completeness") or {}
    if completeness.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("replay_manifest_disposition_completeness_contract_mismatch")
    limits = manifest["resource_limits"]
    if (
        limits["workers"] != 6
        or limits["swap_bytes"] != 0
        or limits["scientific_retries"] != 0
        or limits["synthetic_original_grid_states"] != REPLAY_STATES
        or limits["aggregate_cpu_seconds"] != REPLAY_CPU_SECONDS
        or limits["continuation_wall_seconds"] != REPLAY_WALL_SECONDS
        or limits["aggregate_memory_bytes"] != 12 * GIB
        or limits["per_execution_memory_bytes"] != 4 * GIB
        or limits["incremental_disk_bytes"] != 16 * GIB
        or limits["merge_post_processing_memory_bytes"] != REPLAY_MERGE_MEMORY_BYTES
    ):
        raise ValueError("replay_manifest_resource_limits_not_the_authorised_replay_limits")
    if manifest["assignment"].get("preserved_indices") or manifest["assignment"].get("retry"):
        raise ValueError("replay_manifest_must_have_no_preserved_executions_or_retry")


def replay_preflight(
    manifest_path: Path,
    output_dir: Path,
    *,
    roster: list[tuple[str, str]],
    mem_available: Callable[[], int],
    git: Callable[..., str],
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text("utf-8"))
    validate_replay_launchable(manifest)
    code_repo = Path(manifest["science"]["code_repo"])
    head = git(code_repo, "rev-parse", "HEAD")
    if head != manifest["science"]["code_commit"] or head != REPLAY_SCIENCE_COMMIT:
        raise ValueError("science_tree_head_is_not_the_frozen_corrected_commit")
    if git(code_repo, "status", "--porcelain"):
        raise ValueError("science_tree_not_clean")
    execution_path = Path(manifest["execution_manifest_path"])
    if sha256_file(execution_path) != manifest["execution_manifest_sha256"]:
        raise ValueError("replay_execution_manifest_changed_after_approval")
    if sha256_file(Path(manifest["science"]["wheel_path"])) != manifest["science"]["wheel_sha256"]:
        raise ValueError("replay_wheel_digest_mismatch")
    if mem_available() < manifest["host_preflight"]["mem_available_min_bytes"]:
        raise ValueError("host_mem_available_below_14_gib")
    if Path(output_dir).exists() and any(Path(output_dir).iterdir()):
        raise ValueError("replay_output_directory_must_be_new_and_empty")
    verify_replay_assignment(manifest["assignment"], roster)
    return manifest


def write_replay_manifest(path: Path, manifest: dict[str, Any]) -> str:
    return atomic_json_file(path, manifest)
