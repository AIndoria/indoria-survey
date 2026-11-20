"""Execution-accounting contract for the continuation's disposition call.

The frozen study distinguishes *execution completeness* (every required logical execution
reached a terminal, accounted scientific outcome) from *scientific cell classification*
(robust-pass, structural-block, threshold/other, truth-invalid ...). A terminal scientific
outcome that cannot support a particular disposition (for example ``geometry_uncertifiable``)
is still an accounted execution. The frozen ``_final_disposition`` already applies the
cell-level predicates (robust blocks, strict negative ``complete_valid``, noise veto); this
module only decides the campaign-completeness argument it receives.

The legacy serial predicate (``status in {complete, truth_invalid}`` for every row) is kept
only as historical diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .common import sha256_file

CONTRACT_VERSION = "phase06-null-continuation-disposition-completeness-v1"

# Finite vocabulary of terminal scientific statuses emitted by the frozen per-cell path
# (``null_feasibility_study._run_execution``). Each is accepted only together with a complete,
# hash-verified persisted record (see ``account_execution``).
TERMINAL_SCIENTIFIC_STATUSES = frozenset(
    {
        "complete",
        "truth_invalid",
        "geometry_uncertifiable",
        "no_retained_fine_modes",
        "attributable_reproducibility_failure",
        "independent_null_recount_mismatch",
    }
)

# Never accepted as accounted evidence, whatever record exists.
NOT_ACCOUNTED_STATUSES = frozenset(
    {
        "unexecuted",
        "running",
        "started",
        "stopped_incomplete",
        "execution_failure",
        # resource stops raised by the frozen path: not a completed scientific outcome
        "grid_job_limit_exceeded",
        "timeout_incomplete",
    }
)

LEGACY_SERIAL_STATUSES = frozenset({"complete", "truth_invalid"})

LEGACY_NOTE = (
    "the legacy serial predicate is retained only as historical diagnostics and is not the "
    "reviewed execution-completeness contract"
)


def legacy_serial_complete_predicate(rows: Sequence[dict[str, Any]]) -> bool:
    """The retired predicate; diagnostic only, never used for disposition."""

    return len(rows) > 0 and all(row["status"] in LEGACY_SERIAL_STATUSES for row in rows)


def account_execution(
    row: dict[str, Any],
    record: dict[str, Any] | None,
    merged_dir: Path,
    *,
    expected_cell_id: str,
    expected_noise_id: str,
    expected_index: int,
) -> dict[str, Any]:
    """Return ``{"accounted": bool, "reasons": [...]}`` for one required logical execution."""

    reasons: list[str] = []
    status = row.get("status")
    name = f"{expected_cell_id}-{expected_noise_id}"
    if status in NOT_ACCOUNTED_STATUSES:
        reasons.append(f"not_accounted_status:{status}")
    elif status not in TERMINAL_SCIENTIFIC_STATUSES:
        reasons.append(f"unknown_status:{status}")
    if row.get("grid_job_stop"):
        reasons.append("grid_job_resource_stop")
    if (
        row.get("cell_id") != expected_cell_id
        or row.get("noise_id") != expected_noise_id
        or row.get("execution_index") != expected_index
    ):
        reasons.append("row_identity_mismatch")
    record_sha = row.get("record_sha256")
    record_path = Path(merged_dir) / "cells" / f"{name}.json"
    if record is None or not record_sha:
        reasons.append("missing_record_or_hash")
    elif not record_path.is_file() or sha256_file(record_path) != record_sha:
        reasons.append("record_hash_mismatch")
    if record is not None:
        identity = record.get("identity") or {}
        if identity.get("cell_id") != expected_cell_id or identity.get("noise_id") != (
            expected_noise_id
        ):
            reasons.append("record_identity_mismatch")
        if identity.get("status") != status:
            reasons.append("row_record_status_mismatch")
        truth = record.get("truth")
        if status == "truth_invalid":
            if not (isinstance(truth, dict) and truth.get("validity") == "invalid"):
                reasons.append("truth_invalid_without_prospective_invalid_truth_row")
        elif status in TERMINAL_SCIENTIFIC_STATUSES and not (
            isinstance(truth, dict) and truth.get("validity") == "valid"
        ):
            reasons.append("terminal_status_without_valid_truth_row")
        monitoring = (record.get("resources") or {}).get("process_tree_monitoring")
        if isinstance(monitoring, dict) and "sampling_failure" in monitoring:
            reasons.append("resource_sampling_failure_marker")
        geometry = record.get("geometry")
        declared = row.get("sidecar_sha256")
        recorded = geometry.get("sidecar_sha256") if isinstance(geometry, dict) else None
        if declared or recorded:
            sidecar_path = Path(merged_dir) / "sidecars" / f"{name}.json.gz"
            if declared != recorded and recorded is not None:
                reasons.append("sidecar_identity_mismatch")
            if not sidecar_path.is_file() or sha256_file(sidecar_path) != (declared or recorded):
                reasons.append("sidecar_hash_mismatch")
        elif status == "complete":
            reasons.append("complete_record_without_sidecar")
    return {"accounted": not reasons, "reasons": reasons}


def campaign_accounting(
    rows: Sequence[dict[str, Any]],
    records: dict[int, dict[str, Any] | None],
    merged_dir: Path,
    roster: Sequence[tuple[str, str]],
    *,
    classify: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Aggregate accounting over all required logical executions."""

    per_execution: dict[str, Any] = {}
    for row in rows:
        index = row["execution_index"]
        cell_id, noise_id = roster[index - 1]
        per_execution[str(index)] = account_execution(
            row,
            records.get(index),
            merged_dir,
            expected_cell_id=cell_id,
            expected_noise_id=noise_id,
            expected_index=index,
        )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    accounted = len(rows) == len(roster) and all(v["accounted"] for v in per_execution.values())
    all_terminal = len(rows) == len(roster) and all(
        row["status"] in TERMINAL_SCIENTIFIC_STATUSES for row in rows
    )
    return {
        "contract_version": CONTRACT_VERSION,
        "execution_accounted_complete": accounted,
        "all_required_executions_terminal": all_terminal,
        "terminal_status_counts": dict(sorted(counts.items())),
        "unaccounted_executions": {
            index: value["reasons"]
            for index, value in per_execution.items()
            if not value["accounted"]
        },
        "legacy_serial_complete_predicate": legacy_serial_complete_predicate(rows),
        "legacy_serial_predicate_note": LEGACY_NOTE,
        "per_execution": per_execution,
    }
