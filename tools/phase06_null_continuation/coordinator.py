"""Static-shard coordinator. All systemd/cgroup/bwrap/clock interactions go through ``layer``."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .common import GIB, GRID_JOB_SECONDS, atomic_json_file
from .systemd_layer import EXPECTED_SCOPE, verify_limits

STATE_CHARGE = 128 * 128 + 256 * 256


@dataclass
class Limits:
    workers: int = 6
    aggregate_cpu_seconds: float = 12 * 3600.0
    prior_cpu_seconds: float = 7454.6085790569705
    prior_elapsed_seconds: float = 7518.80699805697
    wall_seconds: float = 3 * 3600.0
    grid_job_seconds: float = GRID_JOB_SECONDS
    disk_bytes: int = 16 * GIB
    prior_disk_bytes: int = 200_553_020
    total_states: int = 3_686_400
    prior_states: int = 409_600
    poll_seconds: float = 0.5
    terminate_wait_seconds: float = 30.0


class Handle(Protocol):
    unit: str

    def poll(self) -> int | None: ...


class Layer(Protocol):
    def prepare(self) -> None: ...
    def start_anchor(self) -> None: ...
    def stop_anchor(self) -> None: ...
    def readback(self, unit: str) -> dict[str, Any] | None: ...
    def launch(self, spec: dict[str, Any]) -> Handle: ...
    def terminate_scope(self, unit: str) -> None: ...
    def scope_cpu_seconds(self, unit: str) -> float | None: ...
    def scope_memory_peak(self, unit: str) -> int | None: ...
    def scope_swap_current(self, unit: str) -> int | None: ...
    def scope_root_pids(self, unit: str) -> set[int]: ...
    def slice_cpu_seconds(self) -> float | None: ...
    def slice_memory_peak(self) -> int | None: ...
    def coordinator_cpu_seconds(self) -> float: ...
    def process_rss_bytes(self, pid: int) -> int: ...
    def children(self, pid: int) -> set[int]: ...
    def mem_available_bytes(self) -> int: ...
    def now(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


def process_tree_pids(layer: Layer, roots: set[int]) -> set[int]:
    """Roots plus every recursively enumerated child (descendant visibility)."""
    seen = set(roots)
    pending = list(roots)
    while pending:
        parent = pending.pop()
        for child in layer.children(parent) - seen:
            seen.add(child)
            pending.append(child)
    return seen


def dir_size(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@dataclass
class _Flight:
    index: int
    worker: int
    unit: str
    handle: Any
    started: float
    row: dict
    cpu_last: float = 0.0
    mem_peak: int = 0
    rss_peak: int = 0


@dataclass
class Coordinator:
    assignment: dict[str, Any]
    limits: Limits
    layer: Any
    continuation_dir: Path
    command_builder: Callable[[dict, Path], dict[str, Any]]
    disk_size: Callable[[Path], int] = dir_size
    validations: Callable[[Any], dict[str, Any]] | None = None
    cancelled: bool = False
    stop_reason: str | None = None
    terminal: dict[int, dict] = field(default_factory=dict)
    launched: list[int] = field(default_factory=list)
    admission_log: list[dict] = field(default_factory=list)
    _flights: dict[int, _Flight] = field(default_factory=dict)
    _exec_cpu: dict[int, float] = field(default_factory=dict)
    _exec_wall: dict[int, float] = field(default_factory=dict)
    _exec_mem: dict[int, int] = field(default_factory=dict)
    _exec_rss: dict[int, int] = field(default_factory=dict)
    _agg_rss_peak: int = 0
    _slice_mem_peak: int = 0
    _swap_peak: int = 0
    _slice_cpu_last: float = 0.0
    _coord_cpu_last: float = 0.0
    _disk_peak: int = 0
    _validation_cpu: float = 0.0
    _validation: dict | None = None
    _readbacks: dict = field(default_factory=dict)
    _last_refused: int | None = None
    _final: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ public
    def cancel(self) -> None:
        self.cancelled = True

    def run(self) -> dict[str, Any]:
        layer = self.layer
        layer.prepare()
        layer.start_anchor()  # keeps the study slice (and its cpu.stat) alive until final read
        try:
            t0 = layer.now()
            self._run_loop(t0)
            if self.stop_reason is not None:
                self._stop_all()
            wall = layer.now() - t0
            self._final_accounting()
        finally:
            layer.stop_anchor()
        return self._report(self._rows, wall)

    def _run_loop(self, t0: float) -> None:
        layer, limits = self.layer, self.limits
        queues = {int(k): list(v) for k, v in self.assignment["per_worker"].items()}
        rows = {r["execution_index"]: r for r in self.assignment["executions"]}
        self._rows = rows
        a_indices = [i for i, r in rows.items() if r["phase"] == "A"]
        if self.validations is not None:
            self._validation = self.validations(layer)
            self._validation_cpu = float(self._validation.get("validation_cpu_seconds", 0.0))
            if not self._validation.get("passed"):
                self.stop_reason = "launch_validation_failed:" + ";".join(
                    str(f) for f in self._validation.get("failures", [])
                )
                return
        while True:
            self._sample()
            self._reap(rows)
            wall = layer.now() - t0
            if self.stop_reason is None and self.cancelled:
                self.stop_reason = "operator_cancel"
            if self.stop_reason is None:
                cpu = self.cpu_used()
                if limits.prior_cpu_seconds + cpu >= limits.aggregate_cpu_seconds:
                    self.stop_reason = "hard_backstop_cpu_ceiling"
                elif wall >= limits.wall_seconds:
                    self.stop_reason = "hard_backstop_continuation_wall_ceiling"
            if self.stop_reason is None:
                size = limits.prior_disk_bytes + self.disk_size(self.continuation_dir)
                self._disk_peak = max(self._disk_peak, size)
                if size > limits.disk_bytes:
                    self.stop_reason = "incremental_disk_limit_exceeded"
            if self.stop_reason is not None:
                return
            busy = {f.worker for f in self._flights.values()}
            for worker in sorted(queues):
                if worker in busy or not queues[worker]:
                    continue
                index = queues[worker][0]
                if rows[index]["phase"] == "B" and not all(i in self.terminal for i in a_indices):
                    continue
                reason = self._admission_failure(layer.now() - t0)
                if reason is not None:
                    # Wait for an in-flight execution to finish and re-evaluate; only stop when
                    # nothing is in flight (the budget can then never recover).
                    if self._last_refused != index:
                        self._last_refused = index
                        self.admission_log.append(
                            {"execution_index": index, "inflight": len(self._flights),
                             "refused": reason}
                        )  # fmt: skip
                    if not self._flights:
                        self.stop_reason = "admission_budget_exhausted"
                        return
                    break
                self.admission_log.append(
                    {"execution_index": index, "inflight": len(self._flights), "refused": None}
                )
                queues[worker].pop(0)
                self._launch(rows[index], layer.now())
                busy.add(worker)
                if self.stop_reason is not None:
                    return
            if not self._flights and not any(queues.values()):
                return
            layer.sleep(limits.poll_seconds)

    # ---------------------------------------------------------------- internals
    def cpu_used(self) -> float:
        scopes = (
            sum(self._exec_cpu.values())
            + sum(f.cpu_last for f in self._flights.values())
            + self._validation_cpu
        )
        return max(self._slice_cpu_last, scopes) + self._coord_cpu_last

    def _admission_failure(self, wall: float) -> str | None:
        limits = self.limits
        projected = (
            limits.prior_cpu_seconds
            + self.cpu_used()
            + (len(self._flights) + 1) * limits.grid_job_seconds
        )
        if projected > limits.aggregate_cpu_seconds:
            return "cpu"
        if wall + limits.grid_job_seconds > limits.wall_seconds:
            return "wall"
        return None

    def _launch(self, row: dict, now: float) -> None:
        index = row["execution_index"]
        if index in self.launched or index in self.terminal:
            raise RuntimeError(f"duplicate_logical_execution:{index}")
        worker_dir = self.continuation_dir / "workers" / f"w{row['worker']}"
        spec = self.command_builder(row, worker_dir)
        handle = self.layer.launch(spec)
        self.launched.append(index)
        self._flights[index] = _Flight(index, row["worker"], spec["unit"], handle, now, row)
        back = self.layer.readback(spec["unit"])
        problems = verify_limits(back, EXPECTED_SCOPE)
        self._readbacks[index] = {"readback": back, "problems": problems}
        if problems and not (back is None and handle.poll() is not None):
            self.stop_reason = f"enforcement_readback_failed:execution_{index}:{problems}"

    def _status_path(self, row: dict, kind: str) -> Path:
        worker_dir = self.continuation_dir / "workers" / f"w{row['worker']}"
        return (
            worker_dir
            / "status"
            / f"{row['cell_id']}-{row['noise_id']}.a{row['attempt']}.{kind}.json"
        )

    def _sample(self) -> None:
        layer = self.layer
        total_rss = 0
        for flight in self._flights.values():
            cpu = layer.scope_cpu_seconds(flight.unit)
            if cpu is not None:
                flight.cpu_last = max(flight.cpu_last, cpu)
            peak = layer.scope_memory_peak(flight.unit)
            if peak is not None:
                flight.mem_peak = max(flight.mem_peak, peak)
            swap = layer.scope_swap_current(flight.unit)
            if swap is not None:
                self._swap_peak = max(self._swap_peak, swap)
            pids = process_tree_pids(layer, layer.scope_root_pids(flight.unit))
            rss = sum(layer.process_rss_bytes(p) for p in pids)
            flight.rss_peak = max(flight.rss_peak, rss)
            total_rss += rss
        self._agg_rss_peak = max(self._agg_rss_peak, total_rss)
        slice_cpu = layer.slice_cpu_seconds()
        if slice_cpu is not None:
            self._slice_cpu_last = max(self._slice_cpu_last, slice_cpu)
        peak = layer.slice_memory_peak()
        if peak is not None:
            self._slice_mem_peak = max(self._slice_mem_peak, peak)
        self._coord_cpu_last = max(self._coord_cpu_last, layer.coordinator_cpu_seconds())

    def _finish(self, flight: _Flight, status: dict, now: float) -> None:
        index = flight.index
        reported = (status.get("resource") or {}).get("process_tree_cpu_seconds") or 0.0
        self._exec_cpu[index] = max(flight.cpu_last, reported)
        self._exec_wall[index] = now - flight.started
        self._exec_mem[index] = flight.mem_peak
        self._exec_rss[index] = flight.rss_peak
        self.terminal[index] = status
        del self._flights[index]

    def _reap(self, rows: dict) -> None:
        for index in sorted(self._flights):
            flight = self._flights[index]
            returncode = flight.handle.poll()
            if returncode is None:
                continue
            final = self._status_path(flight.row, "final")
            status = json.loads(final.read_text("utf-8")) if final.is_file() else None
            now = self.layer.now()
            if status is None:
                result = getattr(self.layer, "scope_result", lambda _unit: None)(flight.unit)
                why = f"worker_exit_{returncode}" + (f":{result}" if result else "")
                self._finish(flight, self._stopped(flight, why), now)
                if self.stop_reason is None:
                    self.stop_reason = (
                        f"infrastructure_failure:execution_{index}_exit_{returncode}"
                        + (f":{result}" if result else "")
                    )
                continue
            self._finish(flight, status, now)
            if self.stop_reason is None:
                if status["status"] == "execution_failure" or returncode == 3:
                    self.stop_reason = "execution_failure_requires_review"
                elif status.get("grid_job_stop"):
                    self.stop_reason = status["failure_reason"]
                elif returncode != 0:
                    self.stop_reason = f"infrastructure_failure:execution_{index}_exit_{returncode}"

    def _stopped(self, flight: _Flight, why: str) -> dict:
        row = flight.row
        status = {
            "schema": "phase06-package0-null-feasibility-continuation-execution-status-v1",
            "execution_index": row["execution_index"],
            "cell_id": row["cell_id"],
            "noise_id": row["noise_id"],
            "attempt": row["attempt"],
            "worker": row["worker"],
            "status": "stopped_incomplete",
            "failure_reason": why,
            "grid_job_stop": False,
            "record_sha256": None,
            "sidecar_sha256": None,
            "charged_original_grid_states": STATE_CHARGE,
            "resource": {"process_tree_cpu_seconds": flight.cpu_last},
        }
        atomic_json_file(self._status_path(row, "stopped"), status)
        return status

    def _stop_all(self) -> None:
        layer = self.layer
        for flight in list(self._flights.values()):
            layer.terminate_scope(flight.unit)
        waited = 0.0
        while self._flights and waited <= self.limits.terminate_wait_seconds:
            self._sample()
            for index in sorted(self._flights):
                flight = self._flights[index]
                if flight.handle.poll() is None:
                    continue
                final = self._status_path(flight.row, "final")
                if final.is_file():
                    self._finish(flight, json.loads(final.read_text("utf-8")), layer.now())
                else:
                    self._finish(flight, self._stopped(flight, self.stop_reason), layer.now())
            if self._flights:
                layer.sleep(self.limits.poll_seconds)
                waited += self.limits.poll_seconds
        for flight in list(self._flights.values()):  # still alive: kill again, record, give up
            layer.terminate_scope(flight.unit)
            self._finish(flight, self._stopped(flight, self.stop_reason), layer.now())

    def _final_accounting(self) -> None:
        """Authoritative CPU: slice cpu.stat after every scope exited, before the anchor stops."""
        self._sample()
        final_slice = self.layer.slice_cpu_seconds()
        scope_sum = sum(self._exec_cpu.values()) + self._validation_cpu
        if final_slice is not None:
            self._final = {
                "basis": "slice_cpu_stat_final_read",
                "slice_cpu_seconds": final_slice,
                "scope_cpu_seconds_sum": scope_sum,
                "discrepancy_seconds": final_slice - scope_sum,
                "authoritative_cpu_seconds": final_slice,
                "fallback_flag": False,
            }
        else:
            self._final = {
                "basis": "max_fallback_slice_cpu_stat_unavailable",
                "slice_cpu_seconds": None,
                "scope_cpu_seconds_sum": scope_sum,
                "discrepancy_seconds": None,
                "authoritative_cpu_seconds": max(self._slice_cpu_last, scope_sum),
                "fallback_flag": True,
            }

    def _report(self, rows: dict, wall: float) -> dict[str, Any]:
        per_exec = {}
        for index, status in sorted(self.terminal.items()):
            per_exec[index] = {
                "status": status["status"],
                "worker": status["worker"],
                "attempt": status["attempt"],
                "cpu_seconds": self._exec_cpu.get(index, 0.0),
                "wall_seconds": self._exec_wall.get(index, 0.0),
                "memory_peak_bytes": self._exec_mem.get(index, 0),
                "sampled_rss_peak_bytes": self._exec_rss.get(index, 0),
                "charged_original_grid_states": status["charged_original_grid_states"],
            }
        per_worker: dict[str, dict[str, float]] = {}
        for index, item in per_exec.items():
            w = per_worker.setdefault(
                str(item["worker"]), {"cpu_seconds": 0.0, "wall_seconds": 0.0}
            )
            w["cpu_seconds"] += item["cpu_seconds"]
            w["wall_seconds"] += item["wall_seconds"]
        slice_cpu = self._final["slice_cpu_seconds"] or 0.0
        scope_cpu = sum(self._exec_cpu.values())
        charged = sum(i["charged_original_grid_states"] for i in per_exec.values())
        report = {
            "schema": "phase06-package0-null-feasibility-continuation-coordinator-report-v1",
            "stop_reason": self.stop_reason,
            "complete_logical_executions": sum(
                1
                for s in self.terminal.values()
                if s["status"] not in {"stopped_incomplete", "started", "running"}
            ),
            "launch_order": list(self.launched),
            "never_launched": sorted(i for i in rows if i not in self.launched),
            "continuation_wall_seconds": wall,
            "slice_cpu_seconds": slice_cpu,
            "scope_cpu_seconds_sum": scope_cpu,
            "coordinator_cpu_seconds": self._coord_cpu_last,
            "aggregate_cpu_seconds": self._final["authoritative_cpu_seconds"]
            + self._coord_cpu_last,
            "aggregate_cpu_accounting": {**self._final, "includes_launch_validation": True},
            "launch_validation": self._validation,
            "validation_cpu_seconds": self._validation_cpu,
            "enforcement_readbacks": {str(k): v for k, v in sorted(self._readbacks.items())},
            "aggregate_sampled_rss_peak_bytes": self._agg_rss_peak,
            "slice_memory_peak_bytes": self._slice_mem_peak,
            "swap_current_peak_bytes": self._swap_peak,
            "disk_peak_bytes_including_prior": self._disk_peak,
            "continuation_states_charged": charged,
            "total_states_charged": self.limits.prior_states + charged,
            "per_execution": per_exec,
            "per_worker": per_worker,
            "admission_log": self.admission_log,
        }
        (self.continuation_dir / "coordinator").mkdir(parents=True, exist_ok=True)
        atomic_json_file(self.continuation_dir / "coordinator" / "coordinator-report.json", report)
        return report
