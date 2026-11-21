"""Corrected single replay: identity binding, assignment, preflight and merge semantics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.unit.test_phase06_null_continuation import (
    ROSTER,
    FakeLayer,
    Limits,
    fake_original_manifest,
    make_frozen,
)
from tools.phase06_null_continuation import cli, replay
from tools.phase06_null_continuation import merge as merge_mod
from tools.phase06_null_continuation.assignment import (
    build_assignment,
    build_replay_assignment,
    verify_replay_assignment,
)
from tools.phase06_null_continuation.common import (
    GIB,
    REPLAY_SCIENCE_COMMIT,
    SCIENCE_COMMIT,
    sha256_file,
)
from tools.phase06_null_continuation.coordinator import Coordinator
from tools.phase06_null_continuation.manifest import validate_launchable

HISTORICAL_CLOSURE = {
    "status": "COMPLETED — NULL PROTOCOL FEASIBILITY INCONCLUSIVE",
    "evidence_commit": "12a7d1914e21326ad012e743ef46950564a0bcec",
    "closure_commit": "55961f13b8e3b0563938f719ec2c093cf2086d5a",
    "disposition_sha256": "f2e5052da6aa137aeab13b6be644631236aea0e7439c55130e27455c8d7a29c6",
    "science_commit": SCIENCE_COMMIT,
}


INFRA_HISTORY = {
    "failed_launch_reserved_states": 491520,
    "cause": "corrected wheel directory not bound into worker bwrap sandbox",
}


def _execution_manifest(tmp: Path, *, wheel: Path, commit: str = REPLAY_SCIENCE_COMMIT):
    original = fake_original_manifest(tmp / "orig-manifest.json")
    value = json.loads(original.read_text())
    value.update(
        noise_a_sha256="a1" * 32,
        noise_b_sha256="b2" * 32,
        execution_roster=[[c, n] for c, n in ROSTER],
        evidence_schema_versions={"cell": "v2"},
    )
    original.write_text(json.dumps(value))
    execution = replay.build_replay_execution_manifest(
        original,
        code_commit=commit,
        wheel_path=str(wheel),
        wheel_sha256=sha256_file(wheel),
        prevalidation_charge={
            "cpu_seconds": 900.0,
            "elapsed_seconds": 950.0,
            "ledger_sha256": "d" * 64,
        },
    )
    path = tmp / "replay-execution-manifest.json"
    path.write_text(json.dumps(execution))
    return original, path


def _replay_manifest(tmp: Path, **overrides):
    tmp.mkdir(parents=True, exist_ok=True)
    wheel = tmp / "indoria-0.whl"
    wheel.write_bytes(b"corrected wheel")
    original, execution = _execution_manifest(tmp, wheel=wheel)
    manifest = replay.build_replay_manifest(
        execution_manifest_path=execution,
        original_manifest_path=original,
        roster=ROSTER,
        scheduler_repo="r",
        scheduler_commit="c" * 40,
        historical_closure=HISTORICAL_CLOSURE,
        replay_authorization_record_sha256="a" * 64,
        approval_record_sha256="b" * 64,
        status="approved",
        infrastructure_history=INFRA_HISTORY,
    )
    manifest.update(overrides)
    path = tmp / "replay-manifest.json"
    path.write_text(json.dumps(manifest))
    return manifest, path


def test_replay_assignment_covers_all_44_once_without_preserved_or_retry():
    a = build_replay_assignment(ROSTER)
    rows = {r["execution_index"]: r for r in a["executions"]}
    assert sorted(rows) == list(range(1, 45))
    for i in range(1, 37):
        assert rows[i]["worker"] == (i - 1) % 6 and rows[i]["noise_id"] == "A"
    for i in range(37, 45):
        assert rows[i]["worker"] == (i - 37) % 6 and rows[i]["noise_id"] == "B"
    assert all(r["attempt"] == 1 for r in rows.values())
    assert a["preserved_indices"] == [] and a["retry"] is None
    assert sum(len(v) for v in a["per_worker"].values()) == 44
    assert all(v == sorted(v) for v in a["per_worker"].values())
    assert a == build_replay_assignment(ROSTER) and len(a["assignment_sha256"]) == 64
    assert a["assignment_sha256"] != build_assignment(ROSTER)["assignment_sha256"]
    verify_replay_assignment(a, ROSTER)
    tampered = {**a, "workers": 6, "executions": a["executions"][:-1]}
    with pytest.raises(ValueError, match="frozen_replay_plan"):
        verify_replay_assignment(tampered, ROSTER)


def test_replay_pins_the_corrected_science_commit_and_never_the_historical_one(tmp_path):
    assert REPLAY_SCIENCE_COMMIT != SCIENCE_COMMIT
    assert SCIENCE_COMMIT == "0ea4af1889f091ff00e6256c6fb8566fc8723163"
    manifest, _ = _replay_manifest(tmp_path)
    replay.validate_replay_launchable(manifest)
    assert manifest["science"]["code_commit"] == REPLAY_SCIENCE_COMMIT
    # The historical continuation validator refuses a replay manifest and vice versa.
    with pytest.raises(ValueError):
        validate_launchable(manifest)
    for bad_commit, match in (
        (SCIENCE_COMMIT, "historical_science_commit"),
        ("f" * 40, "not_the_frozen_corrected_commit"),
    ):
        broken = json.loads(json.dumps(manifest))
        broken["science"]["code_commit"] = bad_commit
        with pytest.raises(ValueError, match=match):
            replay.validate_replay_launchable(broken)


def test_replay_manifest_limits_are_exactly_the_authorised_replay_allowance(tmp_path):
    manifest, _ = _replay_manifest(tmp_path)
    limits = manifest["resource_limits"]
    assert limits["workers"] == 6 and limits["swap_bytes"] == 0
    assert limits["aggregate_memory_bytes"] == 12 * GIB
    assert limits["per_execution_memory_bytes"] == 4 * GIB
    assert limits["merge_post_processing_memory_bytes"] == 12 * GIB
    assert limits["aggregate_cpu_seconds"] == 8 * 3600
    assert limits["continuation_wall_seconds"] == 2 * 3600
    assert limits["synthetic_original_grid_states"] == 3_604_480 == 44 * 81_920
    assert limits["incremental_disk_bytes"] == 16 * GIB
    assert limits["scientific_retries"] == 0
    assert limits["prior_charges"]["states"] == 0
    for key, value in (
        ("aggregate_cpu_seconds", 12 * 3600),
        ("continuation_wall_seconds", 3 * 3600),
        ("synthetic_original_grid_states", 3_686_400),
        ("scientific_retries", 1),
        ("merge_post_processing_memory_bytes", 2 * GIB),
    ):
        broken = json.loads(json.dumps(manifest))
        broken["resource_limits"][key] = value
        with pytest.raises(ValueError, match="authorised_replay_limits"):
            replay.validate_replay_launchable(broken)
    broken = json.loads(json.dumps(manifest))
    broken["assignment"]["retry"] = {"execution_index": 5, "attempt": 2}
    with pytest.raises(ValueError, match="no_preserved_executions_or_retry"):
        replay.validate_replay_launchable(broken)


@pytest.mark.parametrize("field", ["status", "replay_authorization_record_sha256"])
def test_replay_requires_approval_and_authorization(tmp_path, field):
    manifest, _ = _replay_manifest(tmp_path)
    manifest[field] = "draft_unapproved" if field == "status" else None
    with pytest.raises(ValueError):
        replay.validate_replay_launchable(manifest)


def _preflight(path, out, *, head=REPLAY_SCIENCE_COMMIT, dirty="", mem=20 * GIB):
    def git(repo, *args):
        return head if args[0] == "rev-parse" else dirty

    return cli.preflight(
        path, out, results_dir=None, roster=ROSTER, mem_available=lambda: mem, git=git
    )


def test_replay_preflight_accepts_only_the_exact_clean_frozen_commit(tmp_path):
    _, path = _replay_manifest(tmp_path)
    assert _preflight(path, tmp_path / "run")["mode"] == "replay"
    with pytest.raises(ValueError, match="head_is_not_the_frozen_corrected_commit"):
        _preflight(path, tmp_path / "run", head="e" * 40)
    with pytest.raises(ValueError, match="head_is_not_the_frozen_corrected_commit"):
        _preflight(path, tmp_path / "run", head=SCIENCE_COMMIT)
    with pytest.raises(ValueError, match="science_tree_not_clean"):
        _preflight(path, tmp_path / "run", dirty=" M src/indoria/phase06/envelope.py")
    with pytest.raises(ValueError, match="below_8_gib"):
        _preflight(path, tmp_path / "run", mem=7 * GIB)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "x").write_text("x")
    with pytest.raises(ValueError, match="must_be_new_and_empty"):
        _preflight(path, tmp_path / "run")


def test_replay_preflight_detects_changed_wheel_and_execution_manifest(tmp_path):
    manifest, path = _replay_manifest(tmp_path)
    Path(manifest["science"]["wheel_path"]).write_bytes(b"tampered wheel")
    with pytest.raises(ValueError, match="replay_wheel_digest_mismatch"):
        _preflight(path, tmp_path / "run")
    manifest, path = _replay_manifest(tmp_path / "two")
    Path(manifest["execution_manifest_path"]).write_text("{}")
    with pytest.raises(ValueError, match="execution_manifest_changed_after_approval"):
        _preflight(path, tmp_path / "run2")


def test_replay_execution_manifest_changes_only_commit_wheel_and_charge(tmp_path):
    wheel = tmp_path / "w.whl"
    wheel.write_bytes(b"w")
    original, path = _execution_manifest(tmp_path, wheel=wheel)
    before = json.loads(original.read_text())
    after = json.loads(path.read_text())
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    assert changed == {
        "code_commit",
        "code_branch",
        "wheel_path",
        "wheel_sha256",
        "prevalidation_charge",
    }
    assert after["code_commit"] == REPLAY_SCIENCE_COMMIT


def test_replay_merge_has_no_preserved_records_no_retry_and_charges_all_44(tmp_path):
    manifest, path = _replay_manifest(tmp_path)
    frozen = make_frozen(orig_manifest=manifest["execution_manifest_path"])
    calls = []
    real = frozen.final_disposition

    def spy(output_dir, roster, complete):
        calls.append({"complete": complete, "rows": len(roster)})
        return real(output_dir, roster, complete)

    frozen.final_disposition = spy
    assignment = manifest["assignment"]
    cont = tmp_path / "run"
    layer = FakeLayer(frozen, Path(manifest["execution_manifest_path"]), 3, None, 0.0)
    layer.die = set()
    layer.slice_unavailable = False
    layer.bad_readback = set()
    layer.manifest_sha = sha256_file(path)

    def builder(row, worker_dir):
        return {"unit": f"u-w{row['worker']}-e{row['execution_index']}", "row": row,
                "execution_index": row["execution_index"], "worker": row["worker"],
                "worker_dir": str(worker_dir)}  # fmt: skip

    prior = manifest["resource_limits"]["prior_charges"]
    limits = Limits(
        workers=6,
        poll_seconds=5.0,
        terminate_wait_seconds=20.0,
        prior_cpu_seconds=prior["cpu_seconds"],
        prior_elapsed_seconds=prior["elapsed_seconds"],
        prior_disk_bytes=prior["disk_bytes"],
        prior_states=prior["states"],
        total_states=manifest["resource_limits"]["synthetic_original_grid_states"],
    )
    coordinator = Coordinator(assignment, limits, layer, cont, builder)
    layer.coordinator = coordinator
    report = coordinator.run()
    assert report["stop_reason"] is None and report["never_launched"] == []
    campaign = merge_mod.merge(
        frozen=frozen, manifest=manifest, original_results=None, continuation_dir=cont,
        coordinator_report=report, manifest_path=path,
    )  # fmt: skip
    merged = cont / "merged"
    assert len(list((merged / "cells").glob("*.json"))) == 44
    ledger = json.loads((merged / "ordered-execution-ledger.json").read_text())
    assert [r["execution_index"] for r in ledger["executions"]] == list(range(1, 45))
    assert all(r["attempt"] == 1 and "attempts" not in r for r in ledger["executions"])
    assert campaign["execution_accounted_complete"] is True
    assert campaign["total_charged_original_grid_states"] == 44 * 81_920 == 3_604_480
    assert campaign["manifest_sha256"] == manifest["execution_manifest_sha256"]
    assert calls == [{"complete": True, "rows": 44}]
    assert report["total_states_charged"] == 3_604_480
