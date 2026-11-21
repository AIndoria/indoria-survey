"""Hash-verified deterministic merge of preserved and continuation records."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .accounting import campaign_accounting
from .common import (
    NULL_REASON,
    PRESERVED_INDICES,
    TERMINAL_STATUSES_NOT_TERMINAL,
    Frozen,
    atomic_write_bytes,
    canonical_sha256,
    sha256_file,
)

STATE_CHARGE = 128 * 128 + 256 * 256


def scientific_projection(record: dict[str, Any]) -> dict[str, Any]:
    """Record with ``resources`` and ``fits.{128,256}.cpu_seconds`` removed."""

    projected = copy.deepcopy({k: v for k, v in record.items() if k != "resources"})
    fits = projected.get("fits")
    if isinstance(fits, dict):
        for value in fits.values():
            if isinstance(value, dict):
                value.pop("cpu_seconds", None)
    return projected


def scientific_record_sha256(record: dict[str, Any], frozen: Frozen) -> str:
    import hashlib

    return hashlib.sha256(
        frozen.json_bytes(frozen.json_safe(scientific_projection(record)))
    ).hexdigest()


def _copy_verified(source: Path, target: Path, expected_sha: str) -> None:
    payload = Path(source).read_bytes()
    import hashlib

    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError(f"merge_source_hash_mismatch:{source}")
    if target.exists() and sha256_file(target) == expected_sha:
        return
    atomic_write_bytes(target, payload)
    if sha256_file(target) != expected_sha:
        raise ValueError(f"merge_copy_verification_failed:{target}")


def is_terminal(status: str | None) -> bool:
    return status is not None and status not in TERMINAL_STATUSES_NOT_TERMINAL


def _load_statuses(continuation_dir: Path) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for path in sorted((Path(continuation_dir) / "workers").glob("w*/status/*.json")):
        if path.name.endswith(".running.json"):
            continue
        payload = json.loads(path.read_text("utf-8"))
        payload["_worker_dir"] = str(path.parent.parent)
        index = payload["execution_index"]
        # a final record outranks a stopped record for the same execution
        if index in found and path.name.endswith(".stopped.json"):
            continue
        found[index] = payload
    return found


def merge(
    *,
    frozen: Frozen,
    manifest: dict[str, Any],
    original_results: Path | None,
    continuation_dir: Path,
    coordinator_report: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    original_results = Path(original_results) if original_results is not None else None
    continuation_dir = Path(continuation_dir)
    merged = continuation_dir / "merged"
    roster = [(c.cell_id, n) for c, n in frozen.roster()]
    statuses = _load_statuses(continuation_dir)
    preserved = tuple(manifest["assignment"].get("preserved_indices", PRESERVED_INDICES))
    original_rows: dict[int, dict[str, Any]] = {}
    if preserved:
        original_ledger = json.loads(
            (original_results / "ordered-execution-ledger.json").read_text()
        )
        original_rows = {r["execution_index"]: r for r in original_ledger["executions"]}
    rows: list[dict[str, Any]] = []
    records: dict[int, dict[str, Any] | None] = {}
    resource_rows: list[dict[str, Any]] = []
    per_exec = {int(k): v for k, v in coordinator_report.get("per_execution", {}).items()}

    for index in range(1, 45):
        cell_id, noise_id = roster[index - 1]
        name = f"{cell_id}-{noise_id}"
        row: dict[str, Any] = {
            "execution_index": index,
            "cell_id": cell_id,
            "noise_id": noise_id,
            "status": "unexecuted",
            "record_sha256": None,
            "sidecar_sha256": None,
            "charged_original_grid_states": 0,
            "reserved_original_grid_states": 0,
            "attempt_count": 0,
            "attempt": None,
            "grid_job_stop": False,
        }
        record = None
        resource: dict[str, Any] = {}
        if index in preserved:
            pinned = manifest["completed"][name]
            _copy_verified(
                original_results / "cells" / f"{name}.json",
                merged / "cells" / f"{name}.json",
                pinned["record_sha256"],
            )
            if pinned["sidecar_sha256"]:
                _copy_verified(
                    original_results / "sidecars" / f"{name}.json.gz",
                    merged / "sidecars" / f"{name}.json.gz",
                    pinned["sidecar_sha256"],
                )
            record = json.loads((merged / "cells" / f"{name}.json").read_text("utf-8"))
            old = original_rows[index]
            row.update(
                status=record["identity"]["status"],
                record_sha256=pinned["record_sha256"],
                sidecar_sha256=pinned["sidecar_sha256"],
                charged_original_grid_states=old["charged_original_grid_states"],
                attempt_count=1,
                attempt=1,
                cell_class=frozen.classify(record),
            )
            if row["cell_class"] != old.get("cell_class"):
                raise ValueError(f"preserved_cell_class_mismatch:{name}")
            resource = {
                "source": "original_serial_run",
                "serial_ledger_fields": {
                    k: old.get(k)
                    for k in (
                        "started_elapsed_seconds",
                        "remaining_cpu_seconds",
                        "remaining_elapsed_seconds",
                        "incremental_disk_bytes",
                    )
                },
                "record_resources": record["resources"],
            }
        elif index in statuses:
            status = statuses[index]
            row.update(
                status=status["status"],
                record_sha256=status.get("record_sha256"),
                sidecar_sha256=status.get("sidecar_sha256"),
                charged_original_grid_states=status["charged_original_grid_states"],
                attempt_count=status["attempt"],
                attempt=status["attempt"],
                grid_job_stop=bool(status.get("grid_job_stop")),
            )
            if is_terminal(status["status"]):
                worker_dir = Path(status["_worker_dir"])
                _copy_verified(
                    worker_dir / "cells" / f"{name}.json",
                    merged / "cells" / f"{name}.json",
                    status["record_sha256"],
                )
                if status.get("sidecar_sha256"):
                    _copy_verified(
                        worker_dir / "sidecars" / f"{name}.json.gz",
                        merged / "sidecars" / f"{name}.json.gz",
                        status["sidecar_sha256"],
                    )
                record = json.loads((merged / "cells" / f"{name}.json").read_text("utf-8"))
                row["cell_class"] = frozen.classify(record)
                if status.get("cell_class") not in (None, row["cell_class"]):
                    raise ValueError(f"cell_class_mismatch:{name}")
                resource = {"source": "continuation", "record_resources": record["resources"]}
            else:
                resource = {
                    "source": "continuation_stopped",
                    "reason": status.get("failure_reason"),
                }
            resource["coordinator"] = per_exec.get(index)
            resource["status_resource"] = status.get("resource")
        if index == 5 and "n05_attempt1" in manifest:
            attempt1 = manifest["n05_attempt1"]
            row["attempts"] = [
                {
                    "attempt": 1,
                    "source": "original_results",
                    "record_path": attempt1["record_path"],
                    "record_sha256": attempt1["record_sha256"],
                    "status": "started",
                    "roster_status": "running",
                    "disposition": "interrupted_by_operator_keyboardinterrupt",
                    "charged_original_grid_states": attempt1["charged_original_grid_states"],
                },
                {
                    "attempt": 2,
                    "source": "continuation",
                    "status": row["status"],
                    "record_sha256": row["record_sha256"],
                },
            ]
            row["attempt_count"] = 2 if row["status"] != "unexecuted" else 1
        if row["status"] != "unexecuted":
            row["scientific_record_sha256"] = (
                scientific_record_sha256(record, frozen) if record is not None else None
            )
        row["resource"] = resource
        rows.append(row)
        records[index] = record
        resource_rows.append(
            {
                "execution_index": index,
                "attempt": row["attempt"],
                "status": row["status"],
                "resource": resource,
            }
        )

    accounting = campaign_accounting(rows, records, merged, roster)
    execution_accounted_complete = accounting["execution_accounted_complete"]
    scientific_rows = [
        [
            r["execution_index"],
            r["cell_id"],
            r["noise_id"],
            r["attempt"],
            r["status"],
            r.get("cell_class"),
            r["sidecar_sha256"],
            r.get("scientific_record_sha256"),
        ]
        for r in rows
    ]
    scientific_ledger_sha = canonical_sha256(scientific_rows)
    resource_ledger_sha = canonical_sha256(resource_rows)
    ledger_path = merged / "ordered-execution-ledger.json"
    ledger_body = {
        "schema": "phase06-package0-null-feasibility-roster-v1",
        "executions": rows,
        "scientific_ledger_sha256": scientific_ledger_sha,
        "resource_ledger_sha256": resource_ledger_sha,
        "scientific_ledger_columns": [
            "execution_index",
            "cell_id",
            "noise_id",
            "attempt",
            "status",
            "cell_class",
            "sidecar_sha256",
            "scientific_record_sha256",
        ],
    }
    frozen.atomic_json(ledger_path, ledger_body)
    frozen.atomic_json(
        merged / "scientific-ledger.json",
        {"columns": ledger_body["scientific_ledger_columns"], "rows": scientific_rows},
    )
    frozen.atomic_json(merged / "resource-ledger.json", {"rows": resource_rows})

    executed = [r for r in rows if r["status"] != "unexecuted"]
    # The frozen _final_disposition receives the reviewed execution-accounting verdict, never
    # the legacy serial predicate. Cell-level robust/structural predicates, the strict negative
    # complete_valid rule and the noise veto are applied unchanged inside it.
    disposition = None
    partial_disposition = None
    if execution_accounted_complete:
        disposition = frozen.final_disposition(merged, rows, True)
    else:
        partial_disposition = "NULL PROTOCOL FEASIBILITY INCONCLUSIVE"
    frozen.atomic_json(merged / "execution-accounting.json", accounting)
    prior = manifest["resource_limits"]["prior_charges"]
    campaign = {
        "schema": "phase06-package0-null-feasibility-campaign-v1",
        "manifest_sha256": manifest.get("execution_manifest_sha256")
        or manifest["original_manifest_sha256"],
        "continuation_manifest_sha256": sha256_file(Path(manifest_path)),
        "frozen_input_digests": frozen.verify_frozen_inputs(),
        "execution_count": len(rows),
        "executed_count": len(executed),
        "execution_accounted_complete": execution_accounted_complete,
        "all_required_executions_terminal": accounting["all_required_executions_terminal"],
        "terminal_status_counts": accounting["terminal_status_counts"],
        "legacy_serial_complete_predicate": accounting["legacy_serial_complete_predicate"],
        "legacy_serial_predicate_note": accounting["legacy_serial_predicate_note"],
        "disposition_completeness_contract": accounting["contract_version"],
        "unaccounted_executions": accounting["unaccounted_executions"],
        "stop_reason": coordinator_report.get("stop_reason"),
        "ordered_execution_ledger_sha256": sha256_file(ledger_path),
        "scientific_ledger_sha256": scientific_ledger_sha,
        "resource_ledger_sha256": resource_ledger_sha,
        "total_charged_original_grid_states": prior["states"]
        + sum(
            r["charged_original_grid_states"] for r in rows if r["execution_index"] not in preserved
        ),
        "total_wall_seconds": prior["elapsed_seconds"]
        + coordinator_report["continuation_wall_seconds"],
        "total_process_cpu_seconds": prior["cpu_seconds"]
        + sum(
            (r["resource"].get("record_resources") or {}).get("execution_process_cpu_seconds")
            or 0.0
            for r in rows
            if r["execution_index"] not in preserved
        ),
        "total_process_tree_cpu_seconds": prior["cpu_seconds"]
        + coordinator_report["aggregate_cpu_seconds"],
        "prevalidation_charge": manifest["prevalidation_charge"],
        "executed_status_counts": {
            s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})
        },
        "rss_bytes": coordinator_report["aggregate_sampled_rss_peak_bytes"],
        "cgroup_memory_peak_bytes": coordinator_report["slice_memory_peak_bytes"],
        "swap_bytes": coordinator_report["swap_current_peak_bytes"],
        "incremental_disk_bytes": prior["disk_bytes"] + _size(continuation_dir),
        "disposition": disposition,
        "disposition_sha256": None if disposition is None else canonical_sha256(disposition),
        "partial_campaign_disposition": partial_disposition,
        "resource_measurement": coordinator_report,
        "resource_semantics": {
            "total_wall_seconds": "historical charged elapsed + continuation wall",
            "total_process_tree_cpu_seconds": "historical charged CPU + slice cpu.stat/coordinator",
            "serial_cumulative_fields": NULL_REASON,
            "continuation_semantics": "one logical frozen study continued under a reviewed "
            "execution-only amendment",
        },
    }
    frozen.atomic_json(merged / "campaign-summary.json", campaign)
    return campaign


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
