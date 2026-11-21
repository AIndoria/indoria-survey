"""Per-execution driver: one process, one frozen ``_run_execution`` call.

The body replicates the per-execution wrapper of frozen ``run_study`` (null_feasibility_study.py
lines 1705-1843 at 0ea4af1) for scientific content. Only resource and provenance fields differ;
see MAPPING below. Nothing here alters frozen science, and no record byte under ``results/`` is
touched.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .common import (
    NULL_REASON,
    Frozen,
    atomic_json_file,
    canonical_sha256,
    load_frozen,
    sha256_file,
)

STATE_CHARGE = 128 * 128 + 256 * 256

# frozen line (null_feasibility_study.py)            -> new location (this file, function run_one)
MAPPING = {
    "1705-1716 roster row -> running": "status/*.running.json (_write_status)",
    "1717-1745 started_record": "run_one: started_record",
    "1746-1750 write started record": "run_one: frozen.atomic_json(started)",
    "1751 noise matrix selection": "run_one: noise_matrix",
    "1754-1760 sampler begin/run/end": "run_one: sampler.begin_execution ... end_execution",
    "1761-1808 failure record": "run_one: except Exception block",
    "1809-1821 identity/resources stamping": "run_one: _stamp_resources",
    "1822-1826 sidecar write + sidecar_path/sha": "run_one: sidecar block",
    "1827-1828 record write": "run_one: frozen.atomic_json(record)",
    "1829-1843 roster update + _classify": "status file (cell_class) + merge.py ledger",
    "1845-1858 stop rules": "coordinator.py (grid_job_stop is returned in the status file)",
}


def _provenance(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "phase06-package0-null-feasibility-continuation-execution-provenance-v1",
        "attempt": context["attempt"],
        "worker_id": context["worker"],
        "execution_index": context["execution_index"],
        "continuation_manifest_sha256": context["continuation_manifest_sha256"],
        "assignment_sha256": context.get("assignment_sha256"),
        "scheduler_code_commit": context.get("scheduler_code_commit"),
        "pinned_cpu": context.get("pinned_cpu"),
        "cpu_affinity_readback": sorted(os.sched_getaffinity(0)),
    }


def _stamp_resources(resources: dict[str, Any], context: dict[str, Any], measured: dict) -> None:
    """Replace order-dependent serial fields by null with a typed reason; keep per-execution ones."""

    reasons = {}
    for key in (
        "cumulative_wall_seconds",
        "cumulative_process_cpu_seconds",
        "cumulative_process_tree_cpu_seconds",
    ):
        resources[key] = None
        reasons[f"resources.{key}"] = NULL_REASON
    monitoring = resources.get("process_tree_monitoring")
    if isinstance(monitoring, dict) and "cgroup_memory_peak_bytes_scope_cumulative" in monitoring:
        monitoring["cgroup_memory_peak_bytes_per_execution_scope"] = monitoring[
            "cgroup_memory_peak_bytes_scope_cumulative"
        ]
        monitoring["cgroup_memory_peak_bytes_scope_cumulative"] = None
        reasons["resources.process_tree_monitoring.cgroup_memory_peak_bytes_scope_cumulative"] = (
            NULL_REASON
        )
    resources["execution_wall_seconds"] = measured["wall"]
    resources["execution_process_cpu_seconds"] = measured["process_cpu"]
    resources["execution_process_tree_cpu_seconds"] = measured["tree_cpu"]
    resources["study_state_allowance_total"] = context["study_state_allowance_total"]
    resources["null_field_reasons"] = reasons
    resources["continuation"] = _provenance(context)


def _write_status(status_dir: Path, name: str, payload: dict[str, Any]) -> None:
    atomic_json_file(status_dir / name, payload)


def run_one(
    *,
    frozen: Frozen,
    original_manifest_path: Path,
    context: dict[str, Any],
    worker_dir: Path,
    cgroup_path: Path | None = None,
) -> dict[str, Any]:
    """Run one logical execution and write only under ``worker_dir``. Returns the status dict."""

    started_wall, started_cpu = time.monotonic(), time.process_time()
    index, attempt = context["execution_index"], context["attempt"]
    manifest_path = Path(original_manifest_path)
    manifest = frozen.read_manifest(manifest_path.resolve(strict=True))
    assets = frozen.open_dynamics_assets(
        Path(manifest["assets_manifest_path"]), Path(manifest["assets_root"])
    )
    cell, noise_id = frozen.roster()[index - 1]
    if cell.cell_id != context["cell_id"] or noise_id != context["noise_id"]:
        raise ValueError("assignment_does_not_match_frozen_roster")
    cgroup = cgroup_path if cgroup_path is not None else frozen.study_cgroup_path()
    sampler = frozen.sampler_cls(cgroup)
    sampler.start()
    atexit.register(sampler.stop)
    manifest_sha256 = sha256_file(manifest_path)
    status_dir = worker_dir / "status"
    base = f"{cell.cell_id}-{noise_id}.a{attempt}"
    _write_status(
        status_dir,
        base + ".running.json",
        {"status": "running", **{k: context[k] for k in ("execution_index", "attempt", "worker")}},
    )
    started_record = {
        "schema": "phase06-package0-null-feasibility-cell-v2",
        "identity": {
            "execution_index": index,
            "cell_id": cell.cell_id,
            "truth_row": cell.canonical_row(),
            "noise_id": noise_id,
            "manifest_sha256": manifest_sha256,
            "study_sha256": frozen.constants["STUDY_SHA256"],
            "resource_proposal_sha256": frozen.constants["RESOURCE_PROPOSAL_SHA256"],
            "approval_record_sha256": frozen.constants["APPROVAL_RECORD_SHA256"],
            "parent_plandoc_sha256": frozen.constants["PARENT_PLANDOC_SHA256"],
            "physical_spec_sha256": frozen.constants["PHYSICAL_SPEC_SHA256"],
            "environment_sha256": canonical_sha256(manifest["environment"]),
            "calibration_geometry_regression_sha256": manifest["geometry_regression_sha256"],
            "grid_sha256": frozen.constants["PRIMARY_GRID_SHA256"],
            "noise_sha256": frozen.constants["NOISE_A_SHA256"]
            if noise_id == "A"
            else frozen.constants["NOISE_B_SHA256"],
            "status": "started",
            "failure_reason": None,
        },
        "truth": None,
        "fits": None,
        "geometry": None,
        "null": None,
        "resources": {
            "reserved_original_grid_states": STATE_CHARGE,
            "charge_limits": manifest["resource_limits"],
        },
    }
    record_path = worker_dir / "cells" / f"{cell.cell_id}-{noise_id}.json"
    frozen.atomic_json(record_path, started_record, accounting_root=worker_dir)
    noise_matrix = frozen.noise_a_matrix if noise_id == "A" else frozen.noise_b_matrix
    sampler_active = False

    def measured() -> dict[str, float]:
        return {
            "wall": time.monotonic() - started_wall,
            "process_cpu": time.process_time() - started_cpu,
            "tree_cpu": sampler.cpu_seconds_since_start(),
        }

    try:
        sampler.begin_execution(index)
        sampler_active = True
        record, sidecar, grid_job_stop = frozen.run_execution(
            cell, noise_id, noise_matrix, assets, manifest, index, cgroup
        )
        execution_monitoring = sampler.end_execution()
        sampler_active = False
    except Exception as error:  # noqa: BLE001 - same preservation semantics as frozen run_study
        execution_monitoring = None
        if sampler_active:
            try:
                execution_monitoring = sampler.end_execution()
            except Exception as sampling_error:  # noqa: BLE001
                execution_monitoring = {
                    "sampling_failure": f"{type(sampling_error).__name__}:{sampling_error}"
                }
        failure_record = {
            **started_record,
            "identity": {
                **started_record["identity"],
                "status": "execution_failure",
                "failure_reason": f"{type(error).__name__}:{error}",
            },
            "resources": {
                **started_record["resources"],
                "elapsed_seconds": None,
                "process_cpu_seconds": time.process_time() - started_cpu,
                "cumulative_process_tree_cpu_seconds": None,
                "charged_original_grid_states": STATE_CHARGE,
                "process_tree_monitoring": execution_monitoring,
                "charge_limits": manifest["resource_limits"],
            },
        }
        failure_record["resources"]["null_field_reasons"] = {
            "resources.elapsed_seconds": NULL_REASON,
            "resources.cumulative_process_tree_cpu_seconds": NULL_REASON,
        }
        failure_record["resources"]["continuation"] = _provenance(context)
        failure_record["resources"]["execution_wall_seconds"] = time.monotonic() - started_wall
        digest = frozen.atomic_json(record_path, failure_record, accounting_root=worker_dir)
        status = {
            "status": "execution_failure",
            "failure_reason": failure_record["identity"]["failure_reason"],
            "grid_job_stop": False,
            "record_sha256": digest,
            "sidecar_sha256": None,
            "charged_original_grid_states": STATE_CHARGE,
            "cell_class": None,
        }
    else:
        record["identity"]["manifest_sha256"] = manifest_sha256
        record["resources"]["process_tree_monitoring"] = execution_monitoring
        record["resources"]["charge_limits"] = manifest["resource_limits"]
        _stamp_resources(record["resources"], context, measured())
        sidecar_digest = None
        if sidecar is not None:
            sidecar_path = worker_dir / "sidecars" / f"{cell.cell_id}-{noise_id}.json.gz"
            sidecar_digest = frozen.atomic_gzip_json(
                sidecar_path, sidecar, accounting_root=worker_dir
            )
            record["geometry"]["sidecar_path"] = str(sidecar_path.relative_to(worker_dir))
            record["geometry"]["sidecar_sha256"] = sidecar_digest
        digest = frozen.atomic_json(record_path, record, accounting_root=worker_dir)
        status = {
            "status": record["identity"]["status"],
            "failure_reason": record["identity"]["failure_reason"],
            "grid_job_stop": bool(grid_job_stop),
            "record_sha256": digest,
            "sidecar_sha256": None if sidecar is None else record["geometry"].get("sidecar_sha256"),
            "charged_original_grid_states": record["resources"].get(
                "charged_original_grid_states", 0
            ),
            "cell_class": frozen.classify(record),
        }
    final = measured()
    status.update(
        {
            "schema": "phase06-package0-null-feasibility-continuation-execution-status-v1",
            "execution_index": index,
            "cell_id": cell.cell_id,
            "noise_id": noise_id,
            "attempt": attempt,
            "worker": context["worker"],
            "record_path": f"cells/{cell.cell_id}-{noise_id}.json",
            "resource": {
                "wall_seconds": final["wall"],
                "process_cpu_seconds": final["process_cpu"],
                "process_tree_cpu_seconds": final["tree_cpu"],
                "monitoring": execution_monitoring,
            },
        }
    )
    _write_status(status_dir, base + ".final.json", status)
    sampler.stop()
    atexit.unregister(sampler.stop)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuation-manifest", required=True, type=Path)
    parser.add_argument("--execution-index", required=True, type=int)
    parser.add_argument("--worker", required=True, type=int)
    parser.add_argument("--worker-dir", required=True, type=Path)
    parser.add_argument("--pinned-cpu", type=int, default=None)
    args = parser.parse_args(argv)
    cm = json.loads(args.continuation_manifest.read_text("utf-8"))
    frozen = load_frozen(Path(cm["science"]["code_repo"]))
    row = next(
        r for r in cm["assignment"]["executions"] if r["execution_index"] == args.execution_index
    )
    if row["worker"] != args.worker:
        raise SystemExit("execution_not_assigned_to_this_worker")
    context = {
        "execution_index": row["execution_index"],
        "cell_id": row["cell_id"],
        "noise_id": row["noise_id"],
        "attempt": row["attempt"],
        "worker": args.worker,
        "pinned_cpu": args.pinned_cpu,
        "continuation_manifest_sha256": sha256_file(args.continuation_manifest),
        "assignment_sha256": cm["assignment"]["assignment_sha256"],
        "scheduler_code_commit": cm["scheduler_code"]["commit"],
        "study_state_allowance_total": cm["resource_limits"]["synthetic_original_grid_states"],
    }
    status = run_one(
        frozen=frozen,
        original_manifest_path=Path(
            cm.get("execution_manifest_path") or cm["original_manifest_path"]
        ),
        context=context,
        worker_dir=args.worker_dir,
    )
    return 3 if status["status"] == "execution_failure" else 0


if __name__ == "__main__":
    sys.exit(main())
