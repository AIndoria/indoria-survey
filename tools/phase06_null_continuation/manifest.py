"""Continuation manifest generator and launch-time validators."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .accounting import (
    CONTRACT_VERSION,
    LEGACY_NOTE,
    NOT_ACCOUNTED_STATUSES,
    TERMINAL_SCIENTIFIC_STATUSES,
)
from .assignment import build_assignment, verify_assignment
from .common import (
    CONTINUATION_SCHEMA,
    GIB,
    PRESERVED_INDICES,
    SCIENCE_COMMIT,
    atomic_json_file,
    sha256_file,
)

STATEMENT = "one logical frozen study continued under a reviewed execution-only amendment"
PRIOR_CPU = 7454.6085790569705
PRIOR_ELAPSED = 7518.80699805697
PRIOR_STATES = 409_600
PRIOR_DISK = 200_553_020


def results_file_hashes(results_dir: Path) -> dict[str, dict[str, Any]]:
    results_dir = Path(results_dir)
    return {
        str(p.relative_to(results_dir)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(results_dir.rglob("*"))
        if p.is_file()
    }


def build_manifest(
    *,
    original_manifest_path: Path,
    pause_record_path: Path,
    results_dir: Path,
    roster: Sequence[tuple[str, str]],
    scheduler_repo: str,
    scheduler_commit: str,
    scheduler_path: str = "tools/phase06_null_continuation",
    amendment_record_sha256: str | None = None,
    continuation_approval_record_sha256: str | None = None,
    disposition_ruling_sha256: str | None = None,
    status: str = "draft_unapproved",
) -> dict[str, Any]:
    original = json.loads(Path(original_manifest_path).read_text("utf-8"))
    results_dir = Path(results_dir)
    ledger = json.loads((results_dir / "ordered-execution-ledger.json").read_text("utf-8"))
    rows = {r["execution_index"]: r for r in ledger["executions"]}
    completed = {}
    for index in PRESERVED_INDICES:
        row = rows[index]
        name = f"{row['cell_id']}-{row['noise_id']}"
        sidecar = results_dir / "sidecars" / f"{name}.json.gz"
        completed[name] = {
            "execution_index": index,
            "status": row["status"],
            "record_path": f"cells/{name}.json",
            "record_sha256": sha256_file(results_dir / "cells" / f"{name}.json"),
            "ledger_record_sha256": row["record_sha256"],
            "sidecar_path": f"sidecars/{name}.json.gz",
            "sidecar_sha256": sha256_file(sidecar),
            "ledger_sidecar_sha256": row["sidecar_sha256"],
        }
        if completed[name]["record_sha256"] != row["record_sha256"]:
            raise ValueError(f"original_ledger_record_hash_mismatch:{name}")
    n05 = results_dir / "cells" / "N05-A.json"
    assignment = build_assignment(roster)
    return {
        "schema": CONTINUATION_SCHEMA,
        "status": status,
        "statement": STATEMENT,
        "amendment_record_sha256": amendment_record_sha256,
        "continuation_approval_record_sha256": continuation_approval_record_sha256,
        "disposition_completeness": {
            "contract_version": CONTRACT_VERSION,
            "ruling": "GLOBAL COMPLETE BOOLEAN IS A DISPOSITION-CONFORMANCE BUG",
            "ruling_record_sha256": disposition_ruling_sha256,
            "campaign_completeness_argument": "execution_accounted_complete",
            "frozen_final_disposition_modified": False,
            "terminal_scientific_statuses": sorted(TERMINAL_SCIENTIFIC_STATUSES),
            "not_accounted_statuses": sorted(NOT_ACCOUNTED_STATUSES),
            "legacy_serial_predicate": LEGACY_NOTE,
        },
        "scientific_projection": {
            "definition": "canonical cell record with the entire resources subtree and "
            "fits.{128,256}.cpu_seconds removed; no other field removed",
            "scientific_record_sha256": "projection hash per execution",
            "scientific_ledger_sha256": "index-ordered scientific columns",
            "resource_ledger_sha256": "persisted separately",
        },
        "original_manifest_path": str(Path(original_manifest_path).resolve()),
        "original_manifest_sha256": sha256_file(original_manifest_path),
        "pause_record_path": str(Path(pause_record_path).resolve()),
        "pause_record_sha256": sha256_file(pause_record_path),
        "study_sha256": original["study_sha256"],
        "approval_record_sha256": original["approval_record_sha256"],
        "resource_proposal_sha256": original["resource_proposal_sha256"],
        "parent_plandoc_sha256": original["parent_plandoc_sha256"],
        "physical_spec_sha256": original["physical_spec_sha256"],
        "prevalidation_charge": original["prevalidation_charge"],
        "completed": completed,
        "n05_attempt1": {
            "execution_index": 5,
            "attempt": 1,
            "record_path": "cells/N05-A.json",
            "record_sha256": sha256_file(n05),
            "status": "started",
            "roster_status": rows[5]["status"],
            "interruption": "KeyboardInterrupt inside screen_original (runner-exception.json)",
            "runner_exception_sha256": sha256_file(results_dir / "runner-exception.json"),
            "charged_original_grid_states": 81_920,
        },
        "frozen_results_sha256": results_file_hashes(results_dir),
        "assignment": assignment,
        "scheduler_code": {
            "repo": scheduler_repo,
            "commit": scheduler_commit,
            "path": scheduler_path,
            "role": "launcher-only; never imports or shadows the indoria package",
        },
        "science": {
            "code_repo": original["code_repo"],
            "code_commit": original["code_commit"],
            "code_branch_note": "primary tree is detached at the science commit and stays clean",
            "wheel_path": original["wheel_path"],
            "wheel_sha256": original["wheel_sha256"],
            "lock_path": original["lock_path"],
            "lock_sha256": original["lock_sha256"],
            "assets_root": original["assets_root"],
            "assets_manifest_path": original["assets_manifest_path"],
            "assets_manifest_sha256": original["assets_manifest_sha256"],
            "truth_generator_sha256": original["truth_generator_sha256"],
            "environment": original["environment"],
        },
        "resource_limits": {
            "workers": 6,
            "aggregate_memory_bytes": 12 * GIB,
            "per_execution_memory_bytes": 4 * GIB,
            "swap_bytes": 0,
            "aggregate_cpu_seconds": 12 * 3600,
            "continuation_wall_seconds": 3 * 3600,
            "grid_job_seconds": 1200,
            "incremental_disk_bytes": 16 * GIB,
            "synthetic_original_grid_states": 3_686_400,
            "states_already_charged": PRIOR_STATES,
            "states_remaining_reservation": 40 * 81_920,
            "numerical_threads": 1,
            "prior_charges": {
                "cpu_seconds": PRIOR_CPU,
                "elapsed_seconds": PRIOR_ELAPSED,
                "states": PRIOR_STATES,
                "disk_bytes": PRIOR_DISK,
            },
        },
        "host_preflight": {"mem_available_min_bytes": 14 * GIB},
    }


def validate_launchable(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != CONTINUATION_SCHEMA:
        raise ValueError("continuation_manifest_schema_invalid")
    if manifest.get("status") != "approved":
        raise ValueError("continuation_manifest_not_approved")
    sha = manifest.get("amendment_record_sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError("continuation_manifest_amendment_sha_missing")
    if manifest["science"]["code_commit"] != SCIENCE_COMMIT:
        raise ValueError("continuation_manifest_science_commit_not_frozen")
    if manifest.get("statement") != STATEMENT:
        raise ValueError("continuation_manifest_statement_missing")
    for key in ("continuation_approval_record_sha256",):
        value = manifest.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError("continuation_manifest_approval_record_sha_missing")
    completeness = manifest.get("disposition_completeness") or {}
    if completeness.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("continuation_manifest_disposition_completeness_contract_mismatch")
    ruling = completeness.get("ruling_record_sha256")
    if not isinstance(ruling, str) or len(ruling) != 64:
        raise ValueError("continuation_manifest_disposition_ruling_sha_missing")


def verify_frozen_results(manifest: dict[str, Any], results_dir: Path) -> None:
    if results_file_hashes(results_dir) != manifest["frozen_results_sha256"]:
        raise ValueError("frozen_results_directory_changed_since_pause")


def verify_assignment_in_manifest(manifest: dict[str, Any], roster: Sequence[tuple[str, str]]):
    verify_assignment(manifest["assignment"], roster)


def write_manifest(path: Path, manifest: dict[str, Any]) -> str:
    return atomic_json_file(path, manifest)
