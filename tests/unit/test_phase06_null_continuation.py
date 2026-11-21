"""Mock-only tests for the execution-only Package-0 continuation scheduler.

No science runs here: ``_run_execution`` is replaced by a deterministic fake and the
systemd/cgroup layer by an in-memory fake. Real frozen helpers (``_atomic_json``,
``_classify``, ``_final_disposition`` ...) are used where they are pure.
"""

from __future__ import annotations

import gzip
import inspect
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import indoria
import indoria.phase06.null_feasibility_study as study
import indoria.phase06.null_feasibility_truth as truth
from tools.phase06_null_continuation import accounting as acct
from tools.phase06_null_continuation import cli
from tools.phase06_null_continuation import coordinator as coord_mod
from tools.phase06_null_continuation import launch_validation as lv
from tools.phase06_null_continuation import merge as merge_mod
from tools.phase06_null_continuation import systemd_layer as sl
from tools.phase06_null_continuation.assignment import build_assignment
from tools.phase06_null_continuation.common import (
    NULL_REASON,
    REPLAY_SCIENCE_COMMIT,
    SCIENCE_COMMIT,
    Frozen,
    assert_indoria_from,
    canonical_sha256,
    sha256_file,
)
from tools.phase06_null_continuation.coordinator import Coordinator, Limits, process_tree_pids
from tools.phase06_null_continuation.manifest import (
    build_manifest,
    results_file_hashes,
    validate_launchable,
    verify_frozen_results,
)
from tools.phase06_null_continuation.systemd_layer import SystemdLayer, build_worker_command
from tools.phase06_null_continuation.worker_entry import MAPPING, run_one

CODE_REPO = Path("/home/aindoria/Projects/indoria-survey")
EV = Path(
    "/home/aindoria/Projects/indoria-survey-plans/reports/evidence/phase06/"
    "package0-null-feasibility-2026-11-19"
)
EV_RESULTS = EV / "results"
ROSTER = [(c.cell_id, n) for c, n in study._roster()]
needs_ev = pytest.mark.skipif(not EV_RESULTS.is_dir(), reason="frozen evidence not present")


# --------------------------------------------------------------------- frozen immutability
@pytest.fixture(scope="module", autouse=True)
def _frozen_files_unchanged():
    before = results_file_hashes(EV_RESULTS) if EV_RESULTS.is_dir() else None
    yield
    if before is not None:
        assert results_file_hashes(EV_RESULTS) == before


# --------------------------------------------------------------------- fake science
class FakeSampler:
    def __init__(self, cgroup_path):
        self.t = time.process_time()

    def start(self): ...
    def stop(self):
        return {}

    def begin_execution(self, index):
        self.index = index

    def end_execution(self):
        return {
            "cgroup_cpu_seconds": 1.0,
            "cgroup_memory_peak_bytes_scope_cumulative": 123,
            "execution_index": self.index,
            "sampled_process_tree_rss_peak_bytes": 456,
        }

    def cpu_seconds_since_start(self):
        return 2.0


def fake_record(cell, noise_id, index, status="complete"):
    valid = status != "truth_invalid"
    record = {
        "schema": "phase06-package0-null-feasibility-cell-v2",
        "identity": {
            "execution_index": index,
            "cell_id": cell.cell_id,
            "truth_row": cell.canonical_row(),
            "noise_id": noise_id,
            "status": status,
            "failure_reason": None if valid else "invalid_truth",
        },
        "truth": {
            "cell_id": cell.cell_id,
            "validity": "valid" if valid else "invalid",
            "reason": None if valid else "invalid_truth",
            "measured_input_sha256": canonical_sha256([cell.cell_id, noise_id]),
        },
        "fits": None
        if not valid
        else {
            "128": {"cells_attempted": 16384, "cpu_seconds": random.random()},
            "256": {"cells_attempted": 65536, "cpu_seconds": random.random()},
        },
        "geometry": None if not valid else {"dates": {}, "failure": None},
        "null": None,
        "resources": {
            "stages": {},
            "wall_seconds": random.random(),
            "process_cpu_seconds": random.random(),
            "charged_original_grid_states": 81920 if valid else 0,
        },
    }
    sidecar = {"k": canonical_sha256([cell.cell_id, "side"])} if valid else None
    return record, sidecar


def make_frozen(fail=(), invalid=(), orig_manifest=None):
    def run_execution(cell, noise_id, matrix, assets, manifest, index, cgroup):
        if index in fail:
            raise ValueError("boom")
        status = "truth_invalid" if cell.cell_id in invalid else "complete"
        record, sidecar = fake_record(cell, noise_id, index, status)
        return record, sidecar, False

    manifest = json.loads(Path(orig_manifest).read_text()) if orig_manifest else {}
    return Frozen(
        read_manifest=lambda path: manifest,
        open_dynamics_assets=lambda *a: None,
        roster=study._roster,
        noise_a_matrix=truth.NOISE_A_INTEGER_MATRIX,
        noise_b_matrix=truth.NOISE_B_INTEGER_MATRIX,
        study_cgroup_path=lambda: Path("/nonexistent"),
        sampler_cls=FakeSampler,
        run_execution=run_execution,
        classify=study._classify,
        atomic_json=study._atomic_json,
        atomic_gzip_json=study._atomic_gzip_json,
        json_bytes=study._json_bytes,
        json_safe=study._json_safe,
        final_disposition=study._final_disposition,
        verify_frozen_inputs=truth.verify_frozen_inputs,
        constants={
            "STUDY_SHA256": study.STUDY_SHA256,
            "RESOURCE_PROPOSAL_SHA256": study.RESOURCE_PROPOSAL_SHA256,
            "APPROVAL_RECORD_SHA256": study.APPROVAL_RECORD_SHA256,
            "PARENT_PLANDOC_SHA256": study.PARENT_PLANDOC_SHA256,
            "PHYSICAL_SPEC_SHA256": study.PHYSICAL_SPEC_SHA256,
            "PRIMARY_GRID_SHA256": study.PRIMARY_GRID_SHA256,
            "NOISE_A_SHA256": study.NOISE_A_SHA256,
            "NOISE_B_SHA256": study.NOISE_B_SHA256,
        },
    )


def context(row, manifest_sha="m" * 64):
    return {
        "execution_index": row["execution_index"],
        "cell_id": row["cell_id"],
        "noise_id": row["noise_id"],
        "attempt": row["attempt"],
        "worker": row["worker"],
        "continuation_manifest_sha256": manifest_sha,
        "assignment_sha256": "a" * 64,
        "scheduler_code_commit": "c" * 40,
        "study_state_allowance_total": 3_686_400,
    }


def fake_original_manifest(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "study_sha256": "1" * 64, "approval_record_sha256": "2" * 64,
                "resource_proposal_sha256": "3" * 64, "parent_plandoc_sha256": "4" * 64,
                "physical_spec_sha256": "5" * 64,
                "prevalidation_charge": {"cpu_seconds": 5084.9156, "elapsed_seconds": 5149.114019,
                                         "ledger_sha256": "6" * 64},
                "code_repo": str(CODE_REPO), "code_commit": SCIENCE_COMMIT,
                "wheel_path": "/w", "wheel_sha256": "7" * 64, "lock_path": "/l",
                "lock_sha256": "8" * 64, "assets_root": "/a", "assets_manifest_path": "/a/m",
                "assets_manifest_sha256": "9" * 64, "truth_generator_sha256": "0" * 64,
                "environment": {"software_versions": {}}, "geometry_regression_sha256": "e" * 64,
                "resource_limits": {"x": 1}, "grid_sha256": "f" * 64,
                "assets_manifest": "x",
            }
        )
    )  # fmt: skip
    return path


def make_original_results(tmp: Path, original_manifest: Path) -> Path:
    """Fake pause snapshot: N01-N04 terminal, N05 started, runner-exception, ledger."""
    work, results = tmp / "orig_work", tmp / "orig" / "results"
    frozen = make_frozen(orig_manifest=original_manifest)
    rows = []
    for index in range(1, 6):
        cell_id, noise = ROSTER[index - 1]
        if index == 5:
            study._atomic_json(
                results / "cells" / "N05-A.json",
                {"identity": {"status": "started", "cell_id": "N05"}},
            )
            rows.append({"execution_index": 5, "cell_id": "N05", "noise_id": "A",
                         "status": "running", "record_sha256": None, "sidecar_sha256": None,
                         "charged_original_grid_states": 81920, "attempt_count": 1})  # fmt: skip
            continue
        row = {"execution_index": index, "cell_id": cell_id, "noise_id": noise, "attempt": 1,
               "worker": 0}  # fmt: skip
        status = run_one(
            frozen=frozen, original_manifest_path=original_manifest, context=context(row),
            worker_dir=work, cgroup_path=Path("/x"),
        )  # fmt: skip
        name = f"{cell_id}-{noise}"
        (results / "cells").mkdir(parents=True, exist_ok=True)
        (results / "sidecars").mkdir(parents=True, exist_ok=True)
        (results / "cells" / f"{name}.json").write_bytes(
            (work / "cells" / f"{name}.json").read_bytes()
        )
        (results / "sidecars" / f"{name}.json.gz").write_bytes(
            (work / "sidecars" / f"{name}.json.gz").read_bytes()
        )
        rows.append({"execution_index": index, "cell_id": cell_id, "noise_id": noise,
                     "status": "complete", "record_sha256": status["record_sha256"],
                     "sidecar_sha256": status["sidecar_sha256"],
                     "charged_original_grid_states": 81920, "cell_class": "threshold/other",
                     "attempt_count": 1, "started_elapsed_seconds": 1.0 * index,
                     "remaining_cpu_seconds": 2.0, "remaining_elapsed_seconds": 3.0,
                     "incremental_disk_bytes": 10 * index})  # fmt: skip
    study._atomic_json(results / "ordered-execution-ledger.json", {"executions": rows})
    (results / "runner-exception.json").write_text("{}")
    return results


# --------------------------------------------------------------------- fake layer
class FakeHandle:
    def __init__(self, layer, spec, start):
        self.layer, self.spec, self.unit, self.start = layer, spec, spec["unit"], start
        self.finish = start + layer.duration(spec["execution_index"])
        self.rc = None
        self.killed = False

    def poll(self):
        if self.rc is not None:
            return self.rc
        if self.killed:
            self.rc = -9
        elif self.spec["execution_index"] in self.layer.die and self.layer.clock >= self.finish:
            self.rc = 137  # worker died without writing a final status
        elif self.layer.clock >= self.finish:
            row = self.spec["row"]
            status = run_one(
                frozen=self.layer.frozen,
                original_manifest_path=self.layer.orig_manifest,
                context=context(row, self.layer.manifest_sha),
                worker_dir=Path(self.spec["worker_dir"]),
                cgroup_path=Path("/x"),
            )
            self.rc = 3 if status["status"] == "execution_failure" else 0
        return self.rc


class FakeValidationHandle:
    def __init__(self, layer, spec, start):
        self.layer, self.spec, self.unit, self.start = layer, spec, spec["unit"], start
        self.finish = start + 5.0
        self.rc = None
        self.killed = False

    def poll(self):
        if self.rc is None and self.layer.clock >= self.finish:
            if self.spec["kind"] == "geometry_replay":
                payload = {"fake": self.spec["unit"]}
                Path(self.spec["artifact_path"]).parent.mkdir(parents=True, exist_ok=True)
                Path(self.spec["artifact_path"]).write_text(
                    json.dumps({"payload": payload, "payload_sha256": self.layer.validation_sha})
                )
                self.rc = 0
            else:
                self.rc = 7 if self.layer.validation_net_reached else 0
        return self.rc


class FakeLayer:
    def __init__(
        self, frozen, orig_manifest, seed=0, cancel_after_launches=None, extra_slice_cpu=0.0
    ):
        self.frozen, self.orig_manifest, self.seed = frozen, orig_manifest, seed
        self.clock = 0.0
        self.handles: dict[str, FakeHandle] = {}
        self.events: list[tuple] = []
        self.terminated: list[str] = []
        self.manifest_sha = "m" * 64
        self.cancel_after = cancel_after_launches
        self.extra = extra_slice_cpu
        self.coordinator = None
        self.rss = 100 * 2**20
        self.bad_readback: set[str] = set()
        self.oom_units: set[str] = set()
        self.slice_unavailable = False
        self.anchor_up = False
        self.validation_net_reached = False
        self.validation_sha = lv.EXPECTED_PAYLOAD_SHA256

    def duration(self, index):
        return 20.0 + random.Random(self.seed * 1000 + index).random() * 80.0

    def prepare(self):
        self.events.append(("prepare",))

    def start_anchor(self):
        self.events.append(("anchor_start", len(self.handles)))
        self.anchor_up = True

    def stop_anchor(self):
        self.anchor_up = False
        self.events.append(
            (
                "anchor_stop",
                len(self.handles),
                all(h.poll() is not None for h in self.handles.values()),
            )
        )

    def readback(self, unit):
        if unit in self.bad_readback:
            return {"memory.max": 1, "memory.swap.max": 0, "cpu.max": "100000 100000",
                    "pids": [1], "IPAddressDeny": "0.0.0.0/0"}  # fmt: skip
        return {"memory.max": 4 * 2**30, "memory.swap.max": 0, "cpu.max": "100000 100000",
                "pids": [1], "IPAddressDeny": "::/0 0.0.0.0/0"}  # fmt: skip

    def readback_slice(self):
        return {"memory.max": 12 * 2**30, "memory.swap.max": 0, "cpu.max": "600000 100000",
                "pids": [], "IPAddressDeny": "::/0 0.0.0.0/0"}  # fmt: skip

    def scope_result(self, unit):
        return "oom-kill" if unit in self.oom_units else "success"

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += seconds

    def launch(self, spec):
        if spec.get("kind") in ("network_check", "geometry_replay"):
            handle = FakeValidationHandle(self, spec, self.clock)
            self.handles[spec["unit"]] = handle
            self.events.append(("validation_launch", spec["kind"], self.clock))
            return handle
        assert self.anchor_up, "anchor must exist before the first worker scope"
        handle = FakeHandle(self, spec, self.clock)
        self.handles[spec["unit"]] = handle
        self.events.append(("launch", spec["execution_index"], self.clock))
        if self.cancel_after is not None and len(self.handles) >= self.cancel_after:
            self.coordinator.cancel()
        return handle

    def terminate_scope(self, unit):
        self.terminated.append(unit)
        self.handles[unit].killed = True

    def _cpu(self, handle):
        if handle.rc is not None and handle.rc != -9:
            return handle.finish - handle.start
        end = min(self.clock, handle.finish)
        return max(0.0, end - handle.start)

    def scope_cpu_seconds(self, unit):
        return self._cpu(self.handles[unit])

    def scope_memory_peak(self, unit):
        return 200 * 2**20

    def scope_swap_current(self, unit):
        return 0

    def scope_root_pids(self, unit):
        return {10_000 + abs(hash(unit)) % 10_000}

    def slice_cpu_seconds(self):
        if self.slice_unavailable:
            return None
        return sum(self._cpu(h) for h in self.handles.values()) + self.extra

    def slice_memory_peak(self):
        return 300 * 2**20

    def coordinator_cpu_seconds(self):
        return self.clock * 0.01

    def process_rss_bytes(self, pid):
        return self.rss

    def children(self, pid):
        return set()

    def mem_available_bytes(self):
        return 20 * 2**30


def run_campaign(tmp, *, validations=None, die=(), workers=6, seed=0, fail=(), invalid=(), cancel_after=None, limits=None,
                 extra_slice_cpu=0.0, slice_unavailable=False, bad_readback=(),
                 tweak=None):  # fmt: skip
    tmp.mkdir(parents=True, exist_ok=True)
    orig_manifest = fake_original_manifest(tmp / "orig-manifest.json")
    results = make_original_results(tmp, orig_manifest)
    pause = tmp / "pause.json"
    pause.write_text("{}")
    manifest = build_manifest(
        original_manifest_path=orig_manifest, pause_record_path=pause, results_dir=results,
        roster=ROSTER, scheduler_repo="r", scheduler_commit="c" * 40,
    )  # fmt: skip
    assignment = build_assignment(ROSTER, workers)
    manifest["assignment"] = assignment
    manifest_path = tmp / "continuation-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    frozen = make_frozen(fail=fail, invalid=invalid, orig_manifest=orig_manifest)
    calls = []
    real_disposition = frozen.final_disposition

    def spy(output_dir, roster, complete):
        calls.append({"cells": sorted(p.name for p in (output_dir / "cells").glob("*.json")),
                      "rows": len(roster), "with_record": sum(r["record_sha256"] is not None
                      for r in roster), "complete": complete})  # fmt: skip
        return real_disposition(output_dir, roster, complete)

    frozen.final_disposition = spy
    layer = FakeLayer(frozen, orig_manifest, seed, cancel_after, extra_slice_cpu)
    layer.die = set(die)
    layer.slice_unavailable = slice_unavailable
    layer.bad_readback = set(bad_readback)
    layer.manifest_sha = sha256_file(manifest_path)
    cont = tmp / "continuation"

    def builder(row, worker_dir):
        return {"unit": f"u-w{row['worker']}-e{row['execution_index']}", "row": row,
                "execution_index": row["execution_index"], "worker": row["worker"],
                "worker_dir": str(worker_dir)}  # fmt: skip

    lim = limits or Limits(workers=workers, poll_seconds=5.0, terminate_wait_seconds=20.0)
    if tweak:
        tweak(layer)
    coordinator = Coordinator(assignment, lim, layer, cont, builder, validations=validations)
    layer.coordinator = coordinator
    report = coordinator.run()
    campaign = merge_mod.merge(
        frozen=frozen, manifest=manifest, original_results=results, continuation_dir=cont,
        coordinator_report=report, manifest_path=manifest_path,
    )  # fmt: skip
    return {"layer": layer, "report": report, "campaign": campaign, "cont": cont,
            "results": results, "manifest": manifest, "coordinator": coordinator,
            "disposition_calls": calls, "frozen": frozen}  # fmt: skip


# ============================================================ assignment
def test_static_assignment_matches_determination():
    a = build_assignment(ROSTER)
    rows = {r["execution_index"]: r for r in a["executions"]}
    assert sorted(rows) == list(range(5, 45))  # no skips, no duplicates, 1-4 absent
    for i in range(5, 37):
        assert rows[i]["worker"] == (i - 5) % 6 and rows[i]["noise_id"] == "A"
    for i in range(37, 45):
        assert rows[i]["worker"] == (i - 37) % 6 and rows[i]["noise_id"] == "B"
    for worker, indices in a["per_worker"].items():
        assert indices == sorted(indices)
        assert all(rows[i]["worker"] == int(worker) for i in indices)
    assert sum(len(v) for v in a["per_worker"].values()) == 40
    assert a["preserved_indices"] == [1, 2, 3, 4]
    assert {i for i, r in rows.items() if r["attempt"] == 2} == {5}
    assert a == build_assignment(ROSTER) and len(a["assignment_sha256"]) == 64


def test_assignment_follows_frozen_roster_order_and_b_cells():
    assert [c for c, n in ROSTER[36:]] == list(truth.NOISE_B_CELLS)
    assert all(n == "A" for _, n in ROSTER[:36])


# ============================================================ launch refusal / manifest
@needs_ev
def test_draft_manifest_binds_frozen_evidence_and_is_not_launchable(tmp_path):
    manifest = build_manifest(
        original_manifest_path=EV / "execution-manifest.json",
        pause_record_path=EV / "PAUSE-AT-N04-A-2026-11-19.json",
        results_dir=EV_RESULTS, roster=ROSTER, scheduler_repo="r", scheduler_commit="c" * 40,
    )  # fmt: skip
    assert manifest["status"] == "draft_unapproved" and manifest["amendment_record_sha256"] is None
    assert manifest["pause_record_sha256"].startswith("6cff542b")
    assert manifest["original_manifest_sha256"].startswith("464b94f2")
    assert manifest["science"]["code_commit"] == SCIENCE_COMMIT
    lim = manifest["resource_limits"]
    assert lim["synthetic_original_grid_states"] == 409_600 + 40 * 81_920 == 3_686_400
    assert lim["states_already_charged"] + lim["states_remaining_reservation"] == 3_686_400
    assert sorted(manifest["completed"]) == ["N01-A", "N02-A", "N03-A", "N04-A"]
    assert manifest["n05_attempt1"]["status"] == "started"
    with pytest.raises(ValueError, match="not_approved"):
        validate_launchable(manifest)
    manifest["status"] = "approved"
    with pytest.raises(ValueError, match="amendment_sha_missing"):
        validate_launchable(manifest)
    manifest["amendment_record_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="approval_record_sha_missing"):
        validate_launchable(manifest)
    manifest["continuation_approval_record_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="ruling_sha_missing"):
        validate_launchable(manifest)
    manifest["disposition_completeness"]["ruling_record_sha256"] = "c" * 64
    validate_launchable(manifest)
    manifest["disposition_completeness"]["contract_version"] = "other"
    with pytest.raises(ValueError, match="contract_mismatch"):
        validate_launchable(manifest)
    manifest["disposition_completeness"]["contract_version"] = acct.CONTRACT_VERSION
    verify_frozen_results(manifest, EV_RESULTS)


@needs_ev
def test_preflight_refusals(tmp_path):
    manifest = build_manifest(
        original_manifest_path=EV / "execution-manifest.json",
        pause_record_path=EV / "PAUSE-AT-N04-A-2026-11-19.json",
        results_dir=EV_RESULTS, roster=ROSTER, scheduler_repo="r", scheduler_commit="c" * 40,
        status="approved", amendment_record_sha256="a" * 64,
        continuation_approval_record_sha256="b" * 64, disposition_ruling_sha256="c" * 64,
    )  # fmt: skip
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    out = tmp_path / "out"
    good_git = lambda repo, *a: SCIENCE_COMMIT if a[0] == "rev-parse" else ""
    big = lambda: 20 * 2**30
    kw = {"results_dir": EV_RESULTS, "roster": ROSTER}
    assert cli.preflight(path, out, mem_available=big, git=good_git, **kw)
    with pytest.raises(ValueError, match="head_is_not"):
        cli.preflight(path, out, mem_available=big, git=lambda r, *a: "deadbeef", **kw)
    with pytest.raises(ValueError, match="not_clean"):
        cli.preflight(path, out, mem_available=big, git=lambda r, *a: SCIENCE_COMMIT, **kw)
    with pytest.raises(ValueError, match="below_14_gib"):
        cli.preflight(path, out, mem_available=lambda: 13 * 2**30, git=good_git, **kw)
    out.mkdir()
    (out / "x").write_text("1")
    with pytest.raises(ValueError, match="new_and_empty"):
        cli.preflight(path, out, mem_available=big, git=good_git, **kw)
    tampered = dict(manifest)
    tampered["frozen_results_sha256"] = {**manifest["frozen_results_sha256"],
                                         "cells/N01-A.json": {"sha256": "0" * 64, "bytes": 1}}  # fmt: skip
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="changed_since_pause"):
        cli.preflight(path, tmp_path / "o2", mem_available=big, git=good_git, **kw)


def test_cli_help_and_draft_refusal(tmp_path):
    out = subprocess.run([sys.executable, "-m", "tools.phase06_null_continuation.cli", "--help"],
                         capture_output=True, text=True, check=False)  # fmt: skip
    assert out.returncode == 0 and "launch" in out.stdout


def test_worker_command_isolated_net_caches_and_env(tmp_path):
    row = {"execution_index": 9, "worker": 3, "cell_id": "N09", "noise_id": "A", "attempt": 1}
    spec = build_worker_command(
        row, tmp_path / "w3", study_id="abc", slice_name="s.slice", scheduler_root=Path("/sched"),
        code_repo=CODE_REPO, python="/py", continuation_manifest=Path("/m.json"),
        cache_root=Path("/cache"),
    )  # fmt: skip
    argv = spec["argv"]
    assert "--unshare-net" in argv and argv.index("--ro-bind") < argv.index("--tmpfs")
    props = spec["properties"]
    assert {"MemoryMax=4294967296", "MemorySwapMax=0", "CPUQuota=100%", "IPAddressDeny=any"} == set(
        props
    )  # cpuset is not delegated: no AllowedCPUs property
    assert not any("AllowedCPUs" in p for p in props)
    assert spec["argv"][:3] == ["taskset", "-c", "4"] and spec["cpu"] == 4  # worker 3 -> CPU 4
    assert "--pinned-cpu" in argv and argv[argv.index("--pinned-cpu") + 1] == "4"
    assert spec["env"]["NUMBA_CACHE_DIR"] == "/cache/w3/numba"
    assert all(spec["env"][k] == "1" for k in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS"))
    assert spec["env"]["PYTHONPATH"] == f"/sched:{CODE_REPO / 'src'}"


# ============================================================ coordinator / merge
@pytest.mark.parametrize("workers", [1, 2, 6])
def test_scientific_hashes_invariant_under_finish_order_and_worker_count(tmp_path, workers):
    runs = [run_campaign(tmp_path / f"s{seed}", workers=workers, seed=seed, invalid={"N10"})
            for seed in (1, 2, 3)]  # fmt: skip
    base = runs[0]["campaign"]
    for run in runs[1:]:
        assert run["campaign"]["scientific_ledger_sha256"] == base["scientific_ledger_sha256"]
        assert run["campaign"]["disposition_sha256"] == base["disposition_sha256"]
    assert (
        base["execution_accounted_complete"] is True
    )  # truth_invalid counts as terminal-complete in frozen logic
    # launch orders genuinely differ between seeds for >1 worker
    orders = [tuple(e[1] for e in r["layer"].events if e[0] == "launch") for r in runs]
    if workers > 1:
        assert len(set(orders)) > 1
    # resource ledger differs (timing), scientific does not
    assert (
        runs[0]["campaign"]["resource_ledger_sha256"]
        != runs[1]["campaign"]["resource_ledger_sha256"]
    )


def test_scientific_hash_also_invariant_across_worker_counts(tmp_path):
    hashes = {w: run_campaign(tmp_path / f"w{w}", workers=w, seed=7)["campaign"]
              ["scientific_ledger_sha256"] for w in (1, 2, 6)}  # fmt: skip
    assert len(set(hashes.values())) == 1


def test_full_campaign_charging_barrier_ordering_and_no_duplicates(tmp_path):
    run = run_campaign(tmp_path, seed=5)
    report, campaign, layer = run["report"], run["campaign"], run["layer"]
    assert report["stop_reason"] is None
    assert sorted(report["launch_order"]) == list(range(5, 45))
    assert len(set(report["launch_order"])) == 40  # no duplicate
    assert not set(report["launch_order"]) & {1, 2, 3, 4}  # N01-N04 never scheduled
    launches = [e for e in layer.events if e[0] == "launch"]
    first_b = min(t for _, i, t in launches if i >= 37)
    last_a_launch = max(t for _, i, t in launches if i < 37)
    assert first_b >= last_a_launch
    finish_a = max(h.finish for h in layer.handles.values()
                   if h.spec["execution_index"] < 37)  # fmt: skip
    assert first_b >= finish_a - 5.0 - 1e-9  # barrier: B only after every A is terminal
    assert report["total_states_charged"] == 409_600 + 40 * 81_920 == 3_686_400
    assert campaign["total_charged_original_grid_states"] == 3_686_400
    assert campaign["execution_accounted_complete"] is True and campaign["disposition"] is not None
    ledger = json.loads((run["cont"] / "merged" / "ordered-execution-ledger.json").read_text())
    idx = [r["execution_index"] for r in ledger["executions"]]
    assert idx == list(range(1, 45))  # sorted strictly by execution_index
    n05 = ledger["executions"][4]
    assert [a["attempt"] for a in n05["attempts"]] == [1, 2]
    assert n05["attempts"][0]["status"] == "started" and n05["attempts"][1]["status"] == "complete"
    assert n05["attempt"] == 2 and n05["attempt_count"] == 2
    assert all(r["attempt"] == 1 for r in ledger["executions"] if r["execution_index"] != 5)
    for key in (
        "scientific_ledger_sha256",
        "resource_ledger_sha256",
        "ordered_execution_ledger_sha256",
    ):
        assert len(campaign[key]) == 64
    # frozen campaign keys are all present
    frozen_keys = {
        "schema", "manifest_sha256", "frozen_input_digests", "execution_count", "executed_count",
        "execution_accounted_complete", "stop_reason", "ordered_execution_ledger_sha256",
        "total_charged_original_grid_states", "total_wall_seconds", "total_process_cpu_seconds",
        "total_process_tree_cpu_seconds", "prevalidation_charge", "executed_status_counts",
        "rss_bytes", "cgroup_memory_peak_bytes", "swap_bytes", "incremental_disk_bytes",
        "disposition", "disposition_sha256", "resource_measurement",
    }  # fmt: skip
    assert frozen_keys <= set(campaign)


def test_preserved_records_are_byte_identical_and_original_untouched(tmp_path):
    run = run_campaign(tmp_path, seed=2)
    for name in ("N01-A", "N02-A", "N03-A", "N04-A"):
        for sub, ext in (("cells", ".json"), ("sidecars", ".json.gz")):
            src = run["results"] / sub / f"{name}{ext}"
            dst = run["cont"] / "merged" / sub / f"{name}{ext}"
            assert src.read_bytes() == dst.read_bytes()
    worker_cells = {p.name for p in (run["cont"] / "workers").glob("w*/cells/*.json")}
    assert not worker_cells & {"N01-A.json", "N02-A.json", "N03-A.json", "N04-A.json"}
    assert "N05-A.json" in worker_cells  # attempt 2 lives in a worker dir, not the original


def test_merge_detects_tampered_worker_record(tmp_path):
    run = run_campaign(tmp_path, seed=1, cancel_after=None)
    victim = next((run["cont"] / "workers").glob("w*/cells/N06-A.json"))
    victim.write_bytes(victim.read_bytes() + b" ")
    with pytest.raises(ValueError, match="merge_source_hash_mismatch"):
        merge_mod.merge(
            frozen=make_frozen(orig_manifest=tmp_path / "orig-manifest.json"),
            manifest=run["manifest"], original_results=run["results"], continuation_dir=run["cont"],
            coordinator_report=run["report"], manifest_path=tmp_path / "continuation-manifest.json",
        )  # fmt: skip


def test_cancellation_terminates_all_and_admits_nothing_new(tmp_path):
    run = run_campaign(tmp_path, seed=4, cancel_after=6)
    layer, report, campaign = run["layer"], run["report"], run["campaign"]
    assert report["stop_reason"] == "operator_cancel"
    launched = report["launch_order"]
    assert len(launched) == 6  # nothing launched after the cancel was requested
    in_flight_at_stop = [h for h in layer.handles.values() if h.killed]
    assert len(layer.terminated) == len(in_flight_at_stop) >= 1
    statuses = {i: s["status"] for i, s in run["coordinator"].terminal.items()}
    assert set(statuses) == set(launched)
    assert any(v == "stopped_incomplete" for v in statuses.values())
    assert report["never_launched"] == sorted(set(range(5, 45)) - set(launched))
    assert campaign["execution_accounted_complete"] is False and campaign["disposition"] is None
    assert campaign["partial_campaign_disposition"] == "NULL PROTOCOL FEASIBILITY INCONCLUSIVE"
    ledger = json.loads((run["cont"] / "merged" / "ordered-execution-ledger.json").read_text())
    assert any(r["status"] == "stopped_incomplete" for r in ledger["executions"])
    assert all(r["status"] != "stopped_incomplete" or r["record_sha256"] is None
               for r in ledger["executions"])  # fmt: skip
    assert report["total_states_charged"] == 409_600 + sum(
        v["charged_original_grid_states"] for v in report["per_execution"].values()
    )


def test_execution_failure_stops_campaign_without_retry(tmp_path):
    run = run_campaign(tmp_path, seed=3, fail={7})
    report = run["report"]
    assert report["stop_reason"] == "execution_failure_requires_review"
    assert 7 in report["launch_order"] and report["launch_order"].count(7) == 1
    assert run["coordinator"].terminal[7]["status"] == "execution_failure"
    record = json.loads(next((run["cont"] / "workers").glob("w*/cells/N07-A.json")).read_text())
    assert record["identity"]["status"] == "execution_failure"
    assert record["identity"]["failure_reason"] == "ValueError:boom"
    assert run["campaign"]["execution_accounted_complete"] is False
    assert len(report["never_launched"]) > 0


def test_infrastructure_failure_without_status_is_stopped_incomplete(tmp_path):
    run = run_campaign(tmp_path, seed=3, die={8})
    report = run["report"]
    assert report["stop_reason"].startswith("infrastructure_failure:execution_8")
    assert run["coordinator"].terminal[8]["status"] == "stopped_incomplete"
    assert report["launch_order"].count(8) == 1  # never retried
    assert (
        run["campaign"]["execution_accounted_complete"] is False
        and run["campaign"]["disposition"] is None
    )


# ------------------------------------------------------------ admission rule
class _Idle:
    pass


def _admission(prior=7454.6085790569705, cpu=0.0, inflight=0, wall=0.0, limit=43200.0):
    c = Coordinator({"per_worker": {}, "executions": []}, Limits(prior_cpu_seconds=prior,
                    aggregate_cpu_seconds=limit), None, Path("/nonexistent"), None)  # fmt: skip
    c._slice_cpu_last = cpu
    c._flights = {i: SimpleNamespace(cpu_last=0.0) for i in range(inflight)}
    return c._admission_failure(wall)


def test_admission_rule_edges():
    limit = 43200.0
    budget = limit - 7454.6085790569705
    assert _admission(cpu=budget - 1200.0) is None  # exactly at the ceiling: admitted
    assert _admission(cpu=budget - 1200.0 + 1e-6) == "cpu"
    assert _admission(cpu=budget - 2400.0, inflight=1) is None  # (in-flight + 1) * 1200
    assert _admission(cpu=budget - 2400.0 + 1e-6, inflight=1) == "cpu"
    assert _admission(cpu=0.0, inflight=5) is None  # six concurrent fit easily
    assert _admission(wall=10800.0 - 1200.0) is None
    assert _admission(wall=10800.0 - 1200.0 + 1e-6) == "wall"
    assert _admission(cpu=budget) == "cpu"


def _max_concurrency(layer):
    spans = [(h.start, h.finish) for h in layer.handles.values() if hasattr(h.spec, "get")
             and "row" in h.spec]  # fmt: skip
    return max(sum(1 for s, f in spans if s <= t < f) for t, _ in spans)


def test_admission_refusal_waits_for_inflight_then_admits_later(tmp_path):
    prior = 7454.6085790569705
    lim = Limits(workers=6, poll_seconds=5.0, terminate_wait_seconds=20.0,
                 aggregate_cpu_seconds=prior + 4500.0)  # fmt: skip
    run = run_campaign(tmp_path, seed=1, limits=lim)
    report, layer = run["report"], run["layer"]
    assert report["stop_reason"] is None and run["campaign"]["execution_accounted_complete"] is True
    refused = [e for e in report["admission_log"] if e["refused"]]
    assert refused and all(e["inflight"] > 0 for e in refused)  # waited, did not stop
    assert _max_concurrency(layer) == 3  # (inflight + 1) * 1200 <= 4500 - cpu_used
    launched_after_refusal = [i for i in report["launch_order"]
                              if i >= refused[0]["execution_index"]]  # fmt: skip
    assert refused[0]["execution_index"] in launched_after_refusal  # admitted after a finish
    assert sorted(report["launch_order"]) == list(range(5, 45))


def test_admission_refusal_with_nothing_inflight_stops_cleanly_leaving_unexecuted(tmp_path):
    lim = Limits(workers=6, poll_seconds=5.0, terminate_wait_seconds=20.0,
                 aggregate_cpu_seconds=7454.6085790569705 + 1000.0)  # fmt: skip
    run = run_campaign(tmp_path, seed=1, limits=lim)
    report = run["report"]
    assert report["stop_reason"] == "admission_budget_exhausted"
    assert report["launch_order"] == [] and report["never_launched"] == list(range(5, 45))
    ledger = json.loads((run["cont"] / "merged" / "ordered-execution-ledger.json").read_text())
    by_index = {r["execution_index"]: r["status"] for r in ledger["executions"]}
    assert all(by_index[i] == "unexecuted" for i in range(5, 45))  # never started
    assert "stopped_incomplete" not in by_index.values()
    assert (
        run["campaign"]["execution_accounted_complete"] is False
        and run["campaign"]["disposition"] is None
    )


def test_admission_follows_preassigned_lists_strictly(tmp_path):
    run = run_campaign(tmp_path, seed=9, workers=6)
    assignment = run["manifest"]["assignment"]
    order = run["report"]["launch_order"]
    for indices in assignment["per_worker"].values():
        assert [i for i in order if i in indices] == indices  # ascending, no stealing
    rows = {r["execution_index"]: r["worker"] for r in assignment["executions"]}
    assert all(rows[i] == h.spec["worker"] for h in run["layer"].handles.values()
               for i in [h.spec["execution_index"]])  # fmt: skip


def test_hard_backstop_on_wall_ceiling(tmp_path):
    lim = Limits(workers=1, poll_seconds=5.0, wall_seconds=300.0, terminate_wait_seconds=20.0)
    run = run_campaign(tmp_path, workers=1, seed=2, limits=lim)
    assert run["report"]["stop_reason"] in {
        "hard_backstop_continuation_wall_ceiling", "admission_budget_exhausted"
    }  # fmt: skip


# ------------------------------------------------------------ CPU aggregation / descendants
def test_cpu_aggregation_uses_slice_and_coordinator(tmp_path):
    run = run_campaign(tmp_path, seed=6, extra_slice_cpu=500.0)
    report = run["report"]
    assert report["slice_cpu_seconds"] > report["scope_cpu_seconds_sum"]  # descendants/exits
    assert report["aggregate_cpu_seconds"] == pytest.approx(
        report["slice_cpu_seconds"] + report["coordinator_cpu_seconds"]
    )
    total = run["campaign"]["total_process_tree_cpu_seconds"]
    assert total == pytest.approx(7454.6085790569705 + report["aggregate_cpu_seconds"])
    assert run["campaign"]["rss_bytes"] >= 100 * 2**20
    wall = run["campaign"]["total_wall_seconds"]
    assert wall == pytest.approx(7518.80699805697 + report["continuation_wall_seconds"])
    per_worker = report["per_worker"]
    assert sum(w["cpu_seconds"] for w in per_worker.values()) == pytest.approx(
        sum(e["cpu_seconds"] for e in report["per_execution"].values())
    )


def test_descendant_visibility_with_forked_children():
    script = (
        "import subprocess,sys,time\n"
        "kids=[subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']) for _ in range(2)]\n"
        "print(' '.join(str(k.pid) for k in kids),flush=True)\n"
        "time.sleep(20)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        kids = {int(v) for v in parent.stdout.readline().split()}
        layer = SystemdLayer("x.slice", coordinator_cgroup=Path("/"))
        pids = process_tree_pids(layer, {parent.pid})
        assert parent.pid in pids and kids <= pids  # children invisible to cgroup.procs roots
        assert sum(layer.process_rss_bytes(p) for p in pids) > layer.process_rss_bytes(parent.pid)

        class L(FakeLayer):
            def scope_root_pids(self, unit):
                return {parent.pid}

            def children(self, pid):
                return layer.children(pid)

            def process_rss_bytes(self, pid):
                return layer.process_rss_bytes(pid)

        fake = L(make_frozen(), None)
        c = Coordinator(
            {"per_worker": {}, "executions": []}, Limits(), fake, Path("/nonexistent"), None
        )
        fake.handles["u"] = type(
            "H",
            (),
            {
                "spec": {"execution_index": 1},
                "finish": 1e9,
                "start": 0,
                "rc": None,
                "killed": False,
            },
        )()
        c._flights[1] = coord_mod._Flight(1, 0, "u", fake.handles["u"], 0.0, {})
        c._sample()
        assert c._agg_rss_peak >= sum(layer.process_rss_bytes(p) for p in pids) // 2
        assert c._agg_rss_peak > layer.process_rss_bytes(parent.pid)
    finally:
        parent.kill()
        for pid in kids:
            subprocess.run(["kill", "-9", str(pid)], capture_output=True, check=False)
        parent.wait()


# ------------------------------------------------------------ per-execution driver
@needs_ev
def test_driver_reproduces_frozen_n01_scientific_content_and_sidecar_bytes(tmp_path):
    frozen_record = json.loads((EV_RESULTS / "cells" / "N01-A.json").read_text())
    pre = json.loads(json.dumps(frozen_record))
    pre["identity"].pop("manifest_sha256")
    for key in ("sidecar_path", "sidecar_sha256"):
        pre["geometry"].pop(key)
    pre["resources"] = {k: pre["resources"][k] for k in
                        ("stages", "wall_seconds", "process_cpu_seconds",
                         "charged_original_grid_states")}  # fmt: skip
    with gzip.open(EV_RESULTS / "sidecars" / "N01-A.json.gz", "rt", encoding="utf-8") as stream:
        sidecar = json.load(stream)
    frozen = make_frozen(orig_manifest=EV / "execution-manifest.json")
    frozen.run_execution = lambda *a: (json.loads(json.dumps(pre)), sidecar, False)
    row = {"execution_index": 1, "cell_id": "N01", "noise_id": "A", "attempt": 1, "worker": 2}
    status = run_one(frozen=frozen, original_manifest_path=EV / "execution-manifest.json",
                     context=context(row), worker_dir=tmp_path, cgroup_path=Path("/x"))  # fmt: skip
    new = json.loads((tmp_path / "cells" / "N01-A.json").read_text())
    assert merge_mod.scientific_projection(new) == merge_mod.scientific_projection(frozen_record)
    assert set(new) == set(frozen_record)
    assert status["sidecar_sha256"] == frozen_record["geometry"]["sidecar_sha256"]
    assert (tmp_path / "sidecars" / "N01-A.json.gz").read_bytes() == (
        EV_RESULTS / "sidecars" / "N01-A.json.gz"
    ).read_bytes()
    assert new["geometry"]["sidecar_path"] == "sidecars/N01-A.json.gz"
    assert new["identity"]["manifest_sha256"] == frozen_record["identity"]["manifest_sha256"]
    assert status["cell_class"] == study._classify(frozen_record)
    allowed_extra = {"execution_wall_seconds", "execution_process_cpu_seconds",
                     "execution_process_tree_cpu_seconds", "null_field_reasons", "continuation"}  # fmt: skip
    extra = set(new["resources"]) - set(frozen_record["resources"])
    assert extra == allowed_extra
    for key in ("cumulative_wall_seconds", "cumulative_process_cpu_seconds",
                "cumulative_process_tree_cpu_seconds"):  # fmt: skip
        assert new["resources"][key] is None
        assert new["resources"]["null_field_reasons"][f"resources.{key}"] == NULL_REASON
    mon = new["resources"]["process_tree_monitoring"]
    assert mon["cgroup_memory_peak_bytes_scope_cumulative"] is None
    assert mon["cgroup_memory_peak_bytes_per_execution_scope"] == 123
    assert new["resources"]["continuation"]["attempt"] == 1
    assert new["resources"]["continuation"]["worker_id"] == 2
    assert frozen_record["resources"]["charge_limits"] == new["resources"]["charge_limits"]
    assert all(isinstance(v, str) for v in MAPPING.values())


def test_driver_failure_record_matches_frozen_shape(tmp_path):
    orig = fake_original_manifest(tmp_path / "m.json")
    frozen = make_frozen(fail={3}, orig_manifest=orig)
    row = {"execution_index": 3, "cell_id": "N03", "noise_id": "A", "attempt": 1, "worker": 0}
    status = run_one(frozen=frozen, original_manifest_path=orig, context=context(row),
                     worker_dir=tmp_path / "w", cgroup_path=Path("/x"))  # fmt: skip
    record = json.loads((tmp_path / "w" / "cells" / "N03-A.json").read_text())
    assert status["status"] == "execution_failure" and status["grid_job_stop"] is False
    assert set(record) == {"schema", "identity", "truth", "fits", "geometry", "null", "resources"}
    assert record["identity"]["status"] == "execution_failure"
    assert record["identity"]["failure_reason"] == "ValueError:boom"
    assert record["truth"] is None and record["fits"] is None
    res = record["resources"]
    for key in ("reserved_original_grid_states", "charge_limits", "elapsed_seconds",
                "process_cpu_seconds", "cumulative_process_tree_cpu_seconds",
                "charged_original_grid_states", "process_tree_monitoring"):  # fmt: skip
        assert key in res
    assert res["charged_original_grid_states"] == 128 * 128 + 256 * 256
    assert res["elapsed_seconds"] is None and res["cumulative_process_tree_cpu_seconds"] is None


def test_driver_rejects_assignment_roster_mismatch(tmp_path):
    orig = fake_original_manifest(tmp_path / "m.json")
    row = {"execution_index": 3, "cell_id": "N04", "noise_id": "A", "attempt": 1, "worker": 0}
    with pytest.raises(ValueError, match="does_not_match_frozen_roster"):
        run_one(frozen=make_frozen(orig_manifest=orig), original_manifest_path=orig,
                context=context(row), worker_dir=tmp_path / "w", cgroup_path=Path("/x"))  # fmt: skip


def test_scientific_projection_drops_only_resources_and_fit_cpu():
    record, _ = fake_record(ROSTER_CELL, "A", 1)
    other = json.loads(json.dumps(record))
    other["resources"] = {"anything": 1}
    other["fits"]["128"]["cpu_seconds"] = 99.0
    assert merge_mod.scientific_projection(record) == merge_mod.scientific_projection(other)
    other["fits"]["128"]["cells_attempted"] = 1
    assert merge_mod.scientific_projection(record) != merge_mod.scientific_projection(other)


ROSTER_CELL = study._roster()[0][0]


# ------------------------------------------------------------ code identity
def test_indoria_resolves_to_primary_tree_not_scheduler_worktree():
    if not CODE_REPO.is_dir():
        pytest.skip("primary tree absent")
    resolved = assert_indoria_from(CODE_REPO)
    assert Path(indoria.__file__).resolve() == resolved
    scheduler_root = Path(cli.__file__).resolve().parents[2]
    if scheduler_root != CODE_REPO.resolve():
        assert scheduler_root not in resolved.parents
    with pytest.raises(RuntimeError, match="indoria_not_imported_from_manifest_code_repo"):
        assert_indoria_from(Path("/tmp"))
    pkg = Path(cli.__file__).resolve().parent
    assert not (pkg / "indoria").exists() and not (pkg.parent / "indoria").exists()
    assert not list(pkg.rglob("indoria*"))


def test_primary_tree_head_and_cleanliness_unchanged():
    if not (CODE_REPO / ".git").exists():
        pytest.skip("primary tree absent")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(CODE_REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    # Strict and unchanged in form: the science tree must be exactly the frozen commit, clean.
    # The frozen commit is now the corrected replay commit; the historical pin is separate.
    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    assert head == REPLAY_SCIENCE_COMMIT and status == ""


def test_historical_science_commit_pin_is_unchanged_and_distinct_from_the_replay_pin():
    assert SCIENCE_COMMIT == "0ea4af1889f091ff00e6256c6fb8566fc8723163"
    assert REPLAY_SCIENCE_COMMIT != SCIENCE_COMMIT


# ============================================================ C2: empty, distinct caches
def test_worker_caches_are_created_empty_distinct_and_never_seeded(tmp_path):
    specs = []
    for worker in range(6):
        cache = tmp_path / "caches" / f"w{worker}"
        specs.append(
            sl.scope_spec(
                unit=f"u{worker}", slice_name="s.slice", worker=worker, cpu=sl.worker_cpu(worker),
                worker_dir=tmp_path / "workers" / f"w{worker}", cache=cache, env={}, chdir=tmp_path,
                inner=["true"],
            )
        )  # fmt: skip
    for spec in specs:
        sl.prepare_worker_dirs(spec)
    seen = set()
    for spec in specs:
        for directory in spec["cache_dirs"]:
            path = Path(directory)
            assert path.is_dir() and list(path.iterdir()) == []  # cold compile from frozen source
            assert path not in seen
            seen.add(path)
        assert list(Path(spec["worker_dir"]).iterdir()) == []
    assert len(seen) == 18
    source = inspect.getsource(cli)
    assert "copytree" not in source and "ORIGINAL_CACHE" not in source
    assert "phase06-p0-null-feasibility-cache" not in inspect.getsource(sl)


# ============================================================ C3: affinity, no cpuset
def test_pinning_uses_taskset_not_allowedcpus():
    assert not any("AllowedCPUs" in p for p in sl.scope_properties() + sl.anchor_properties())
    argv = sl.coordinator_scope_argv("coord", ["python", "-m", "x"])
    assert argv[argv.index("--") + 1 : argv.index("--") + 4] == ["taskset", "-c", "7"]
    assert not any("AllowedCPUs" in a for a in argv)
    assert f"--property=MemoryMax={12 * 2**30}" in argv
    assert [sl.worker_cpu(k) for k in range(6)] == [1, 2, 3, 4, 5, 6]


def test_worker_records_affinity_readback_under_real_taskset(tmp_path):
    code = (
        "import json\nfrom tools.phase06_null_continuation.worker_entry import _provenance\n"
        "print(json.dumps(_provenance({'attempt':1,'worker':0,'execution_index':5,"
        "'continuation_manifest_sha256':'m','pinned_cpu':2})))"
    )
    root = Path(cli.__file__).resolve().parents[2]
    out = subprocess.run(["taskset", "-c", "2", sys.executable, "-c", code], cwd=root,
                         capture_output=True, text=True, check=False)  # fmt: skip
    provenance = json.loads(out.stdout)
    assert provenance["cpu_affinity_readback"] == [2] and provenance["pinned_cpu"] == 2
    orig = fake_original_manifest(tmp_path / "m.json")
    row = {"execution_index": 3, "cell_id": "N03", "noise_id": "A", "attempt": 1, "worker": 0}
    ctx = {**context(row), "pinned_cpu": 1}
    run_one(frozen=make_frozen(orig_manifest=orig), original_manifest_path=orig, context=ctx,
            worker_dir=tmp_path / "w", cgroup_path=Path("/x"))  # fmt: skip
    record = json.loads((tmp_path / "w" / "cells" / "N03-A.json").read_text())
    cont = record["resources"]["continuation"]
    assert (
        cont["cpu_affinity_readback"] == sorted(os.sched_getaffinity(0)) and cont["pinned_cpu"] == 1
    )


# ============================================================ C4: slice anchor and final CPU
def test_anchor_outlives_all_scopes_and_final_cpu_is_slice_read(tmp_path):
    run = run_campaign(tmp_path, seed=3, extra_slice_cpu=40.0)
    events = run["layer"].events
    start = next(e for e in events if e[0] == "anchor_start")
    stop = next(e for e in events if e[0] == "anchor_stop")
    assert start[1] == 0  # anchor exists before the first worker scope
    assert events.index(start) < next(i for i, e in enumerate(events) if e[0] == "launch")
    assert stop == events[-1] and stop[2] is True  # stopped only after every scope has exited
    acct = run["report"]["aggregate_cpu_accounting"]
    assert acct["basis"] == "slice_cpu_stat_final_read" and acct["fallback_flag"] is False
    assert acct["discrepancy_seconds"] == pytest.approx(40.0)  # slice - sum(scopes), recorded
    assert run["report"]["aggregate_cpu_seconds"] == pytest.approx(
        acct["slice_cpu_seconds"] + run["report"]["coordinator_cpu_seconds"]
    )


def test_max_fallback_only_when_slice_read_unavailable_and_is_flagged(tmp_path):
    run = run_campaign(tmp_path, seed=3, slice_unavailable=True)
    acct = run["report"]["aggregate_cpu_accounting"]
    assert acct["basis"] == "max_fallback_slice_cpu_stat_unavailable" and acct["fallback_flag"]
    assert acct["slice_cpu_seconds"] is None and acct["authoritative_cpu_seconds"] > 0
    ledger = json.loads((run["cont"] / "merged" / "campaign-summary.json").read_text())
    flag = ledger["resource_measurement"]["aggregate_cpu_accounting"]["fallback_flag"]
    assert flag is True  # visible in the resource ledger / campaign summary


# ============================================================ enforcement read-back / OOM
def test_scope_readback_mismatch_stops_campaign(tmp_path):
    run = run_campaign(tmp_path, seed=1, bad_readback={"u-w0-e5"})
    assert run["report"]["stop_reason"].startswith("enforcement_readback_failed:execution_5")
    assert run["campaign"]["execution_accounted_complete"] is False


def test_oom_kill_is_named_in_the_infrastructure_stop_reason(tmp_path):
    run = run_campaign(
        tmp_path, seed=3, die={8}, tweak=lambda layer: layer.oom_units.add("u-w3-e8")
    )
    assert run["report"]["stop_reason"].endswith(":oom-kill")
    assert run["coordinator"].terminal[8]["failure_reason"] == "worker_exit_137:oom-kill"


# ============================================================ C5: launch validations
def _validation_factory(tmp_path):
    def factory(kind, n):
        vdir = tmp_path / "validation" / f"{kind}-{n}"
        return {"unit": f"val-{kind}-{n}", "kind": kind, "worker_dir": str(vdir),
                "artifact_path": str(vdir / "geometry-parity.json")}  # fmt: skip

    return factory


SCIENCE = {"assets_manifest_path": "/a/m.json", "assets_root": "/a"}


def _validate(tmp_path, *, frozen=None, **layer_flags):
    layer = FakeLayer(frozen or make_frozen(), None)
    layer.anchor_up = True
    for key, value in layer_flags.items():
        setattr(layer, key, value)
    report = lv.run_launch_validations(
        layer, frozen=frozen or make_frozen(), science=SCIENCE,
        spec_factory=_validation_factory(tmp_path), poll_seconds=1.0,
    )  # fmt: skip
    return report, layer


def test_launch_validations_pass_with_six_concurrent_identical_replays(tmp_path):
    report, layer = _validate(tmp_path)
    assert report["passed"] and report["failures"] == []
    replays = [s for s in report["scopes"].values() if s["kind"] == "geometry_replay"]
    assert len(replays) == 6 and all(
        r["payload_sha256"] == lv.EXPECTED_PAYLOAD_SHA256 for r in replays
    )
    launches = [
        e for e in layer.events if e[0] == "validation_launch" and e[1] == "geometry_replay"
    ]
    assert len(launches) == 6 and len({e[2] for e in launches}) == 1  # launched concurrently
    assert report["asset_verification"] == "open_dynamics_assets_ok"
    assert (
        report["validation_cpu_seconds"] > 0
        and report["slice_readback"]["memory.max"] == 12 * 2**30
    )


@pytest.mark.parametrize(
    ("flags", "needle"),
    [
        ({"validation_sha": "0" * 64}, "parity_payload_sha_mismatch"),
        ({"validation_net_reached": True}, "network_not_blocked_inside_bwrap"),
        ({"bad_readback": {"val-geometry_replay-2"}}, "scope_enforcement_readback_failed"),
    ],
)
def test_launch_validation_failures_are_reported(tmp_path, flags, needle):
    report, _ = _validate(tmp_path, **flags)
    assert not report["passed"] and any(needle in f for f in report["failures"])


def test_launch_validation_asset_failure(tmp_path):
    frozen = make_frozen()

    def boom(*args):
        raise RuntimeError("asset_digest_mismatch")

    frozen.open_dynamics_assets = boom
    report, _ = _validate(tmp_path, frozen=frozen)
    assert not report["passed"] and "asset_verification_failed" in report["failures"]


def test_failed_launch_validation_aborts_before_any_science(tmp_path):
    def validations(layer):
        layer.anchor_up = True
        return lv.run_launch_validations(
            layer, frozen=make_frozen(), science=SCIENCE, spec_factory=_validation_factory(tmp_path),
            poll_seconds=1.0,
        )  # fmt: skip

    run = run_campaign(
        tmp_path, validations=validations, tweak=lambda l: setattr(l, "validation_sha", "1" * 64)
    )
    report = run["report"]
    assert report["stop_reason"].startswith("launch_validation_failed:")
    assert report["launch_order"] == [] and not any(e[0] == "launch" for e in run["layer"].events)
    assert run["campaign"]["execution_accounted_complete"] is False


def test_passing_validation_cpu_is_charged_to_the_aggregate(tmp_path):
    def validations(layer):
        return lv.run_launch_validations(
            layer, frozen=make_frozen(), science=SCIENCE, spec_factory=_validation_factory(tmp_path),
            poll_seconds=1.0,
        )  # fmt: skip

    run = run_campaign(tmp_path, validations=validations, seed=2)
    report = run["report"]
    assert report["launch_validation"]["passed"] and report["validation_cpu_seconds"] > 0
    assert report["aggregate_cpu_accounting"]["includes_launch_validation"] is True
    assert report["aggregate_cpu_seconds"] >= report["validation_cpu_seconds"]  # slice includes it


def test_geometry_parity_replay_cites_the_frozen_regression_entry():
    assert lv.EXPECTED_PAYLOAD_SHA256 == (
        "e3a1a35671c5ef2b6ad78ca388b97773896bcdb84f3aa144da1e3f9c93853ecc"
    )
    path, _, name = lv.PARITY_TEST_ID.partition("::")
    source = (CODE_REPO / path).read_text() if (CODE_REPO / path).exists() else ""
    if source:
        assert f"def {name}" in source and lv.PARITY_EVIDENCE_ENV in source


# ============================================================ C7: merged holds exactly 44
def test_merged_cells_hold_exactly_44_records_with_n05_attempt_2_only(tmp_path):
    run = run_campaign(tmp_path, seed=4)
    merged = run["cont"] / "merged"
    names = sorted(p.name for p in (merged / "cells").glob("*.json"))
    assert len(names) == 44 and len(set(names)) == 44
    n05 = json.loads((merged / "cells" / "N05-A.json").read_text())
    assert n05["identity"]["status"] != "started"
    assert n05["resources"]["continuation"]["attempt"] == 2
    original_attempt1 = run["results"] / "cells" / "N05-A.json"
    assert (merged / "cells" / "N05-A.json").read_bytes() != original_attempt1.read_bytes()
    ledger = json.loads((merged / "ordered-execution-ledger.json").read_text())
    attempt1 = ledger["executions"][4]["attempts"][0]
    assert attempt1["record_sha256"] == sha256_file(original_attempt1)  # path + sha only
    assert (
        attempt1["source"] == "original_results" and attempt1["record_path"] == "cells/N05-A.json"
    )
    assert not any(
        attempt1["record_sha256"] == sha256_file(p) for p in (merged / "cells").glob("*.json")
    )
    (call,) = run["disposition_calls"]
    assert call["cells"] == names and call["rows"] == 44 and call["with_record"] == 44
    assert call["complete"] is True


def test_smoke_payload_never_imports_indoria():
    source = (Path(cli.__file__).parent / "smoke_payload.py").read_text()
    assert "import indoria" not in source and "from indoria" not in source


# ============================================================ disposition-completeness conformance

N04_INDEX = 4


def _geometry(sidecar_sha):
    dates = {
        d: {"union": {"status": "certified", "within_two_degree_corridor": True},
            "metadata": {"calibration_passed": True}}
        for d in ("2026-09-14", "2026-09-16")
    }  # fmt: skip
    return {"dates": dates, "sidecar_sha256": sidecar_sha}


def _scientific_record(kind, cell, noise, index, sidecar_sha):
    status = {"invalid": "truth_invalid", "n04": "geometry_uncertifiable"}.get(kind, "complete")
    valid = kind != "invalid"
    record = {
        "schema": "phase06-package0-null-feasibility-cell-v2",
        "identity": {"execution_index": index, "cell_id": cell.cell_id, "noise_id": noise,
                     "status": status,
                     "failure_reason": None if status == "complete" else f"reason:{status}"},
        "truth": {"cell_id": cell.cell_id, "validity": "valid" if valid else "invalid",
                  "reason": None if valid else "invalid_truth",
                  "measured_input_sha256": canonical_sha256([cell.cell_id, noise])},
        "fits": None if not valid else {
            "128": {"cells_attempted": 16384, "cpu_seconds": 1.0},
            "256": {"cells_attempted": 65536, "cpu_seconds": 2.0,
                    "covariance_status_counts": {"unavailable": 0}}},
        "geometry": None if not valid else _geometry(sidecar_sha),
        "null": None,
        "resources": {"charged_original_grid_states": 81920 if valid else 0},
    }  # fmt: skip
    if kind == "n04":
        record["geometry"] = {"dates": {}, "failure": "geometry_uncertifiable",
                              "sidecar_sha256": sidecar_sha}  # fmt: skip
    if kind == "robust":
        record["null"] = {"null_mode": truth_mode_value(), "recount_matches": True,
                          "production_valid_time_permutation_count": 12,
                          "translated_placement_count": 0, "support_only_combined_count": 0,
                          "minimum_Q_m_overall": 1.2, "binding_mode": None}  # fmt: skip
    if kind == "structural":
        record["null"] = {
            "null_mode": "stop", "recount_matches": True,
            "production_valid_time_permutation_count": 0, "translated_placement_count": 0,
            "support_only_combined_count": 12, "minimum_Q_m_overall": 0.9,
            "binding_mode": {"binding_mode_blocks_every_supported_mapping": True,
                             "boundary_ledger": {"status": "resolved", "boundary_class": "x",
                                                 "exposed_faces": []}}}  # fmt: skip
    return record


def truth_mode_value():
    from indoria.phase06.geometry import NullMode

    return NullMode.TIME_PERMUTATION.value


def build_scenario(tmp, default_kind, overrides=None):
    """44 persisted, hash-bound records (kinds: robust, structural, n04, invalid)."""

    overrides = overrides or {}
    cells = {(c.cell_id, n): c for c, n in study._roster()}
    rows = []
    records = {}
    for index, (cell_id, noise) in enumerate(ROSTER, start=1):
        cell = cells[(cell_id, noise)]
        kind = overrides.get(index, default_kind)
        if index == N04_INDEX and index not in overrides:
            kind = "n04"
        side = {"k": canonical_sha256([cell_id, noise, "sidecar"])}
        sidecar_sha = None
        if kind != "invalid":
            sidecar_sha = study._atomic_gzip_json(
                tmp / "sidecars" / f"{cell_id}-{noise}.json.gz", side, accounting_root=tmp
            )
        record = _scientific_record(kind, cell, noise, index, sidecar_sha)
        digest = study._atomic_json(
            tmp / "cells" / f"{cell_id}-{noise}.json", record, accounting_root=tmp
        )
        rows.append({"execution_index": index, "cell_id": cell_id, "noise_id": noise,
                     "status": record["identity"]["status"], "record_sha256": digest,
                     "sidecar_sha256": sidecar_sha, "grid_job_stop": False})  # fmt: skip
        records[index] = record
    return rows, records


def _decide(tmp, rows, records):
    accounting = acct.campaign_accounting(rows, records, tmp, ROSTER)
    disposition = study._final_disposition(tmp, rows, accounting["execution_accounted_complete"])
    return accounting, disposition


def test_n04_terminal_uncertifiable_is_execution_accounted_and_does_not_bar_positive(tmp_path):
    rows, records = build_scenario(tmp_path, "robust")
    assert records[N04_INDEX]["identity"]["status"] == "geometry_uncertifiable"
    assert study._classify(records[N04_INDEX]) == "threshold/other"
    accounting, disposition = _decide(tmp_path, rows, records)
    assert accounting["execution_accounted_complete"] is True
    assert accounting["all_required_executions_terminal"] is True
    assert accounting["legacy_serial_complete_predicate"] is False  # historical diagnostic only
    assert accounting["terminal_status_counts"] == {"complete": 43, "geometry_uncertifiable": 1}
    assert disposition["passing_stable_block_count"] >= 1
    assert all("N04" not in block["cell_ids"] for block in disposition["passing_stable_blocks"])
    assert disposition["disposition"] == "PROSPECTIVE FIXTURE REGION SUPPORTED"
    # the N04 record itself is untouched by the correction
    assert rows[N04_INDEX - 1]["status"] == "geometry_uncertifiable"


def test_n04_still_bars_the_negative_disposition(tmp_path):
    rows, records = build_scenario(tmp_path, "structural")
    accounting, disposition = _decide(tmp_path, rows, records)
    assert accounting["execution_accounted_complete"] is True
    assert disposition["passing_stable_block_count"] == 0
    assert (
        disposition["negative_template_checks"]["east"]["all_truth_valid_complete_and_certified"]
        is False
    )
    assert disposition["negative_structural_rule_satisfied"] is False
    assert disposition["disposition"] == "NULL PROTOCOL FEASIBILITY INCONCLUSIVE"
    assert disposition["study_complete"] is True


def test_negative_control_scenario_passes_when_n04_is_certified(tmp_path):
    rows, records = build_scenario(tmp_path, "structural", overrides={N04_INDEX: "structural"})
    accounting, disposition = _decide(tmp_path, rows, records)
    assert accounting["execution_accounted_complete"] is True
    assert disposition["disposition"].startswith("NULL PROTOCOL AMENDMENT SUPPORTED")


@pytest.mark.parametrize(
    "status",
    ["running", "started", "stopped_incomplete", "execution_failure", "unexecuted",
     "grid_job_limit_exceeded", "timeout_incomplete", "something_new"],
)  # fmt: skip
def test_non_accounted_statuses_make_the_campaign_globally_incomplete(tmp_path, status):
    rows, records = build_scenario(tmp_path, "robust")
    rows[9]["status"] = status
    records[10]["identity"]["status"] = status
    accounting, disposition = _decide(tmp_path, rows, records)
    assert accounting["execution_accounted_complete"] is False
    assert "10" in accounting["unaccounted_executions"]
    assert disposition["disposition"] == "NULL PROTOCOL FEASIBILITY INCONCLUSIVE"
    assert disposition["study_complete"] is False


def test_missing_record_or_hash_is_globally_incomplete(tmp_path):
    rows, records = build_scenario(tmp_path, "robust")
    records[12] = None
    accounting = acct.campaign_accounting(rows, records, tmp_path, ROSTER)
    assert accounting["execution_accounted_complete"] is False
    assert "missing_record_or_hash" in accounting["unaccounted_executions"]["12"]
    rows, records = build_scenario(tmp_path / "b", "robust")
    rows[11]["record_sha256"] = None
    assert (
        acct.campaign_accounting(rows, records, tmp_path / "b", ROSTER)[
            "execution_accounted_complete"
        ]
        is False
    )


def test_tampered_record_hash_and_sidecar_hash_are_rejected(tmp_path):
    rows, records = build_scenario(tmp_path, "robust")
    rows[20]["record_sha256"] = "0" * 64
    accounting = acct.campaign_accounting(rows, records, tmp_path, ROSTER)
    assert "record_hash_mismatch" in accounting["unaccounted_executions"]["21"]
    rows, records = build_scenario(tmp_path / "c", "robust")
    (tmp_path / "c" / "sidecars" / "N07-A.json.gz").write_bytes(b"tampered")
    accounting = acct.campaign_accounting(rows, records, tmp_path / "c", ROSTER)
    assert "sidecar_hash_mismatch" in accounting["unaccounted_executions"]["7"]


def test_identity_mismatch_and_grid_job_stop_are_rejected(tmp_path):
    rows, records = build_scenario(tmp_path, "robust")
    records[6]["identity"]["cell_id"] = "N99"
    rows[14]["grid_job_stop"] = True
    accounting = acct.campaign_accounting(rows, records, tmp_path, ROSTER)
    assert "record_identity_mismatch" in accounting["unaccounted_executions"]["6"]
    assert "grid_job_resource_stop" in accounting["unaccounted_executions"]["15"]


def test_truth_invalid_terminal_cell_counts_as_execution_complete(tmp_path):
    rows, records = build_scenario(tmp_path, "robust", overrides={10: "invalid", 37: "invalid"})
    accounting = acct.campaign_accounting(rows, records, tmp_path, ROSTER)
    assert accounting["execution_accounted_complete"] is True
    assert accounting["terminal_status_counts"]["truth_invalid"] == 2
    # a truth_invalid record without an invalid truth row is not prospectively valid
    records[10]["truth"]["validity"] = "valid"
    bad = acct.campaign_accounting(rows, records, tmp_path, ROSTER)
    assert (
        "truth_invalid_without_prospective_invalid_truth_row" in bad["unaccounted_executions"]["10"]
    )


def test_status_vocabulary_is_explicit_and_covers_the_frozen_path():
    source = inspect.getsource(study._run_execution) + inspect.getsource(study.run_study)
    import re

    emitted = set(re.findall(r'identity"\]\["status"\] = "([a-z_0-9]+)"', source))
    emitted |= set(re.findall(r'"status": "(execution_failure|started|running)"', source))
    assert emitted
    for status in emitted:
        assert (
            status in acct.TERMINAL_SCIENTIFIC_STATUSES or status in acct.NOT_ACCOUNTED_STATUSES
        ), status
    assert not acct.TERMINAL_SCIENTIFIC_STATUSES & acct.NOT_ACCOUNTED_STATUSES
    assert acct.legacy_serial_complete_predicate.__doc__ and "never used" in (
        acct.legacy_serial_complete_predicate.__doc__
    )


def test_merge_persists_accounting_evidence_and_does_not_use_the_legacy_predicate(tmp_path):
    run = run_campaign(tmp_path, seed=2, invalid={"N10"})
    campaign = run["campaign"]
    assert campaign["execution_accounted_complete"] is True
    assert campaign["all_required_executions_terminal"] is True
    assert campaign["legacy_serial_complete_predicate"] is True  # fakes have no N04 here
    assert campaign["terminal_status_counts"]["truth_invalid"] >= 1
    assert (
        "not the reviewed execution-completeness contract"
        in campaign["legacy_serial_predicate_note"]
    )
    assert campaign["disposition_completeness_contract"] == acct.CONTRACT_VERSION
    (call,) = run["disposition_calls"]
    assert call["complete"] is True
    stored = json.loads((run["cont"] / "merged" / "execution-accounting.json").read_text())
    assert stored["execution_accounted_complete"] is True


# ------------------------------------------------------------ scientific hash projection
def _hash_frozen():
    return make_frozen()


def test_scientific_hash_ignores_resources_and_fit_cpu_but_not_science(tmp_path):
    _rows, records = build_scenario(tmp_path, "robust")
    record = records[7]
    frozen = _hash_frozen()
    base = merge_mod.scientific_record_sha256(record, frozen)
    other = json.loads(json.dumps(record))
    other["resources"] = {"scheduling": "different", "wall": 123.0}
    other["fits"]["128"]["cpu_seconds"] = 99.0
    other["fits"]["256"]["cpu_seconds"] = 77.0
    assert merge_mod.scientific_record_sha256(other, frozen) == base
    for path, value in (
        (("identity", "status"), "geometry_uncertifiable"),
        (("identity", "failure_reason"), "changed"),
        (("fits", "128", "cells_attempted"), 1),
        (("fits", "256", "covariance_status_counts", "unavailable"), 5),
        (("geometry", "dates", "2026-09-14", "union", "status"), "uncertified"),
        (("null", "minimum_Q_m_overall"), 1.3),
        (("null", "production_valid_time_permutation_count"), 11),
        (("truth", "validity"), "invalid"),
        (("geometry", "sidecar_sha256"), "f" * 64),
    ):
        changed = json.loads(json.dumps(record))
        target = changed
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        assert merge_mod.scientific_record_sha256(changed, frozen) != base, path
    # only these two things are removed
    projected = merge_mod.scientific_projection(record)
    assert "resources" not in projected
    assert set(projected) == set(record) - {"resources"}
    assert all("cpu_seconds" not in v for v in projected["fits"].values())
    assert set(projected["fits"]["256"]) == set(record["fits"]["256"]) - {"cpu_seconds"}
