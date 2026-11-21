"""Recovery amendment: manifest-selected wheel sandbox binding and phase-specific memory admission."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_phase06_corrected_replay import _preflight, _replay_manifest
from tools.phase06_null_continuation import cli, replay
from tools.phase06_null_continuation.common import GIB
from tools.phase06_null_continuation.manifest import build_manifest  # noqa: F401
from tools.phase06_null_continuation.systemd_layer import (
    COORDINATOR_MEMORY_MAX,
    SCOPE_MEMORY_MAX,
    SLICE_MEMORY_MAX,
    bwrap_prefix,
    manifest_wheel_dir,
    science_env,
    scope_properties,
    slice_properties,
)

HISTORICAL_WHEEL_DIR = Path("/tmp/phase06-package0-wheel-sealed")
SCIENCE_REPO = Path("/home/aindoria/Projects/indoria-survey")
EXECUTION_MANIFEST = Path(
    "/home/aindoria/Projects/indoria-survey-plans/reports/evidence/phase06/"
    "package0-null-feasibility-corrected-replay-2026-11-20/replay-execution-manifest.json"
)
SCHEDULER_ROOT = Path(__file__).resolve().parents[2]
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap unavailable")


# ---------------------------------------------------------------- memory admission
def test_scientific_launch_admission_boundary_is_exactly_8_gib(tmp_path):
    _, path = _replay_manifest(tmp_path)
    with pytest.raises(ValueError, match="host_mem_available_below_8_gib"):
        _preflight(path, tmp_path / "run", mem=8 * GIB - 1)  # "7.99 GiB"
    assert _preflight(path, tmp_path / "run", mem=8 * GIB)["mode"] == "replay"
    assert _preflight(path, tmp_path / "run", mem=8 * GIB + 1)["mode"] == "replay"


def test_launch_admission_failure_creates_nothing(tmp_path):
    _, path = _replay_manifest(tmp_path)
    out = tmp_path / "run"
    with pytest.raises(ValueError):
        _preflight(path, out, mem=1 * GIB)
    assert not out.exists()


def test_cgroup_limits_are_unchanged_12_aggregate_4_each_zero_swap(tmp_path):
    manifest, _ = _replay_manifest(tmp_path)
    limits = manifest["resource_limits"]
    assert limits["aggregate_memory_bytes"] == 12 * GIB == SLICE_MEMORY_MAX
    assert limits["per_execution_memory_bytes"] == 4 * GIB == SCOPE_MEMORY_MAX
    assert limits["swap_bytes"] == 0
    assert limits["merge_post_processing_memory_bytes"] == 12 * GIB == COORDINATOR_MEMORY_MAX
    assert f"MemoryMax={4 * GIB}" in scope_properties()
    assert f"MemoryMax={12 * GIB}" in slice_properties()
    assert "MemorySwapMax=0" in scope_properties() and "MemorySwapMax=0" in slice_properties()
    assert limits["workers"] == 6 and limits["numerical_threads"] == 1


@pytest.mark.parametrize(
    "policy",
    [
        {"mem_available_min_bytes": 14 * GIB},
        {
            "scientific_launch_mem_available_min_bytes": 4 * GIB,
            "merge_mem_available_min_bytes": 12 * GIB,
        },
        {
            "scientific_launch_mem_available_min_bytes": 8 * GIB,
            "merge_mem_available_min_bytes": 2 * GIB,
        },
    ],
)
def test_replay_manifest_must_carry_exactly_the_authorised_phase_policy(tmp_path, policy):
    manifest, _ = _replay_manifest(tmp_path)
    manifest["host_preflight"] = policy
    with pytest.raises(ValueError, match="host_preflight_not_the_authorised_phase_policy"):
        replay.validate_replay_launchable(manifest)


def test_merge_admission_boundary_and_pending_record(tmp_path):
    manifest, _ = _replay_manifest(tmp_path)
    assert replay.merge_admission(manifest, 12 * GIB) is None
    assert replay.merge_admission(manifest, 20 * GIB) is None
    pending = replay.merge_admission(manifest, 12 * GIB - 1)
    assert pending["state"] == "merge_pending_memory"
    assert pending["mem_available_bytes"] == 12 * GIB - 1
    assert pending["required_bytes"] == 12 * GIB
    assert pending["scientific_executions_rerun"] is False


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _completed_run(tmp_path, manifest_path):
    out = tmp_path / "run"
    (out / "workers" / "w0" / "status").mkdir(parents=True)
    (out / "workers" / "w0" / "status" / "N01-A.a1.final.json").write_text('{"status":"complete"}')
    (out / "workers" / "w0" / "N01-A.record.json").write_text('{"r":1}')
    (out / "coordinator").mkdir()
    (out / "coordinator" / "coordinator-report.json").write_text('{"stop_reason":null}')
    (out / "merge_pending_memory.json").write_text("{}")
    return out


def test_merge_below_12_gib_stays_pending_and_never_touches_or_reruns_science(
    tmp_path, monkeypatch
):
    _, path = _replay_manifest(tmp_path)
    out = _completed_run(tmp_path, path)
    before = _tree_digest(out)
    monkeypatch.setattr(cli, "mem_available_bytes", lambda: 11 * GIB)
    import tools.phase06_null_continuation.coordinator as coord
    import tools.phase06_null_continuation.merge as merge_mod

    def boom(*a, **k):
        raise AssertionError("must not run")

    monkeypatch.setattr(merge_mod, "merge", boom)
    monkeypatch.setattr(coord.Coordinator, "run", boom)
    args = cli.argparse.Namespace(manifest=path, output=out, inside_scope=False)
    assert cli.cmd_merge_resume(args) == 4
    after = _tree_digest(out)
    assert {k: v for k, v in after.items() if k != "merge_pending_memory.json"} == {
        k: v for k, v in before.items() if k != "merge_pending_memory.json"
    }
    state = json.loads((out / "merge_pending_memory.json").read_text())
    assert state["state"] == "merge_pending_memory" and state["mem_available_bytes"] == 11 * GIB


def test_merge_at_12_gib_runs_the_unchanged_merge_once_and_never_launches_workers(
    tmp_path, monkeypatch
):
    _, path = _replay_manifest(tmp_path)
    out = _completed_run(tmp_path, path)
    monkeypatch.setattr(cli, "mem_available_bytes", lambda: 12 * GIB)
    import tools.phase06_null_continuation.coordinator as coord
    import tools.phase06_null_continuation.merge as merge_mod

    calls = []

    def fake_merge(**kw):
        calls.append(kw)
        return {"execution_accounted_complete": True}

    def boom(*a, **k):
        raise AssertionError("no scientific launch is possible during merge resume")

    monkeypatch.setattr(merge_mod, "merge", fake_merge)
    monkeypatch.setattr(coord.Coordinator, "run", boom)
    monkeypatch.setattr(cli, "load_frozen", lambda repo: object())
    args = cli.argparse.Namespace(manifest=path, output=out, inside_scope=True)
    assert cli.cmd_merge_resume(args) == 0
    assert len(calls) == 1 and calls[0]["original_results"] is None
    assert calls[0]["coordinator_report"] == {"stop_reason": None}
    assert not (out / "merge_pending_memory.json").exists()
    assert (out / "merge_pending_memory.json.resolved").exists()


def test_merge_resume_refuses_without_a_pending_state(tmp_path):
    _, path = _replay_manifest(tmp_path)
    out = _completed_run(tmp_path, path)
    (out / "merge_pending_memory.json").unlink()
    args = cli.argparse.Namespace(manifest=path, output=out, inside_scope=True)
    with pytest.raises(ValueError, match="requires_a_merge_pending_memory_state"):
        cli.cmd_merge_resume(args)


def test_historical_manifests_keep_their_14_gib_host_gate():
    from tools.phase06_null_continuation import manifest as historical

    source = Path(historical.__file__).read_text()
    assert '"host_preflight": {"mem_available_min_bytes": 14 * GIB}' in source
    assert "scientific_launch_mem_available_min_bytes" not in source


def test_fresh_output_directory_is_enforced_for_the_replacement_launch(tmp_path):
    _, path = _replay_manifest(tmp_path)
    failed = tmp_path / "failed-run"
    failed.mkdir()
    (failed / "coordinator.json").write_text("{}")
    with pytest.raises(ValueError, match="must_be_new_and_empty"):
        _preflight(path, failed)
    assert (failed / "coordinator.json").read_text() == "{}"  # never rewritten
    assert _preflight(path, tmp_path / "fresh")["mode"] == "replay"


def test_replay_manifest_records_the_failed_launch_history(tmp_path):
    manifest, _ = _replay_manifest(tmp_path)
    assert manifest["infrastructure_history"]["failed_launch_reserved_states"] == 491520
    assert manifest["resource_limits"]["synthetic_original_grid_states"] == 3_604_480
    assert manifest["resource_limits"]["states_already_charged"] == 0
    assert manifest["resource_limits"]["scientific_retries"] == 0
    bad = {**manifest, "infrastructure_history": None}
    with pytest.raises(ValueError, match="infrastructure_history_missing"):
        replay.validate_replay_launchable(bad)


# ---------------------------------------------------------------- wheel sandbox binding
def test_wheel_dir_is_derived_from_the_manifest_not_a_default(tmp_path):
    manifest, _ = _replay_manifest(tmp_path)
    assert manifest_wheel_dir(manifest) == Path(manifest["science"]["wheel_path"]).parent
    assert manifest_wheel_dir(manifest) != HISTORICAL_WHEEL_DIR
    historical = {"science": {"wheel_path": str(HISTORICAL_WHEEL_DIR / "w.whl")}}
    assert manifest_wheel_dir(historical) == HISTORICAL_WHEEL_DIR


def _run_in_sandbox(tmp_path, wheel_dir, code, env_extra=None):
    cache = tmp_path / "cache"
    worker = tmp_path / "worker"
    for d in (cache, worker):
        d.mkdir(exist_ok=True)
    env = science_env(SCHEDULER_ROOT, SCIENCE_REPO, cache)
    env.update(env_extra or {})
    argv = [
        *bwrap_prefix(worker_dir=worker, cache=cache, env=env, chdir=SCHEDULER_ROOT,
                      wheel_dir=wheel_dir),
        sys.executable, "-c", code,
    ]  # fmt: skip
    return subprocess.run(argv, check=False, capture_output=True, text=True, timeout=120)


@needs_bwrap
def test_sandbox_exposes_exactly_the_manifest_wheel_dir_with_private_tmp_and_no_network(tmp_path):
    wheel_dir = tmp_path / "corrected-wheel-dir"
    wheel_dir.mkdir()
    wheel = wheel_dir / "indoria-0.whl"
    wheel.write_bytes(b"corrected wheel")
    sha = hashlib.sha256(b"corrected wheel").hexdigest()
    other = tmp_path / "other-dir"
    other.mkdir()
    marker = Path("/tmp") / f"phase06-recovery-marker-{os.getpid()}"
    marker.write_text("outside")
    try:
        code = f"""
import hashlib, pathlib, socket, sys
w = pathlib.Path({str(wheel)!r}).resolve(strict=True)
assert hashlib.sha256(w.read_bytes()).hexdigest() == {sha!r}
assert not pathlib.Path({str(marker)!r}).exists(), 'host /tmp leaked'
assert not pathlib.Path({str(other / "x")!r}).exists()
pathlib.Path('/tmp/inside-only').write_text('x')
try:
    socket.create_connection(('1.1.1.1', 80), timeout=3)
    sys.exit('network reachable')
except OSError:
    pass
print('ok')
"""
        result = _run_in_sandbox(tmp_path, wheel_dir, code)
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout
        assert not Path("/tmp/inside-only").exists()
        # the same wheel is NOT visible when only the historical directory is bound
        miss = _run_in_sandbox(
            tmp_path, HISTORICAL_WHEEL_DIR if HISTORICAL_WHEEL_DIR.exists() else other,
            f"import pathlib; pathlib.Path({str(wheel)!r}).resolve(strict=True)",
        )  # fmt: skip
        assert miss.returncode != 0 and "FileNotFoundError" in miss.stderr
    finally:
        marker.unlink(missing_ok=True)


def _frozen_probe(manifest_path: Path) -> str:
    return f"""
import json, pathlib
from tools.phase06_null_continuation.common import load_frozen
cm = pathlib.Path({str(manifest_path)!r})
frozen = load_frozen(pathlib.Path({str(SCIENCE_REPO)!r}))
manifest = frozen.read_manifest(cm.resolve(strict=True))
frozen.open_dynamics_assets(pathlib.Path(manifest['assets_manifest_path']), pathlib.Path(manifest['assets_root']))
print('manifest_loaded', manifest['code_commit'])
"""


@needs_bwrap
@pytest.mark.skipif(
    not (EXECUTION_MANIFEST.exists() and SCIENCE_REPO.exists()), reason="frozen assets absent"
)
def test_real_corrected_manifest_loads_inside_sandbox_only_with_the_corrected_wheel_dir(tmp_path):
    execution = json.loads(EXECUTION_MANIFEST.read_text())
    corrected_dir = Path(execution["wheel_path"]).parent
    if not corrected_dir.exists():
        pytest.skip("corrected sealed wheel absent")
    head = subprocess.run(
        ["git", "-C", str(SCIENCE_REPO), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(SCIENCE_REPO), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != execution["code_commit"] or dirty:
        pytest.skip("science tree is not at the frozen corrected commit")
    # (1)-(3),(7): loads inside bwrap; stops immediately after manifest/assets validation
    ok = _run_in_sandbox(tmp_path, corrected_dir, _frozen_probe(EXECUTION_MANIFEST))
    assert ok.returncode == 0, ok.stderr[-1500:]
    assert "manifest_loaded" in ok.stdout
    # (5): the historical wheel directory cannot satisfy the corrected manifest (the observed
    # pre-science launch failure)
    if HISTORICAL_WHEEL_DIR.exists():
        bad = _run_in_sandbox(tmp_path, HISTORICAL_WHEEL_DIR, _frozen_probe(EXECUTION_MANIFEST))
        assert bad.returncode != 0 and "FileNotFoundError" in bad.stderr
