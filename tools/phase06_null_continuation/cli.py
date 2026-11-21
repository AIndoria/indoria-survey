"""Launch CLI. Refuses to run unless every precondition holds."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import GIB, REPLAY_SCHEMA, SCIENCE_COMMIT, atomic_json_file, load_frozen
from .manifest import (
    build_manifest,
    validate_launchable,
    verify_assignment_in_manifest,
    verify_frozen_results,
    write_manifest,
)
from .replay import (
    MERGE_PENDING_FILE,
    build_replay_execution_manifest,
    build_replay_manifest,
    merge_admission,
    replay_preflight,
    validate_replay_launchable,
    write_replay_manifest,
)
from .systemd_layer import manifest_wheel_dir, mem_available_bytes

SCHEDULER_ROOT = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def preflight(
    manifest_path: Path,
    output_dir: Path,
    *,
    results_dir: Path | None,
    roster: list[tuple[str, str]],
    mem_available: Callable[[], int] = mem_available_bytes,
    git: Callable[..., str] = _git,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text("utf-8"))
    if manifest.get("schema") == REPLAY_SCHEMA:
        return replay_preflight(
            manifest_path, output_dir, roster=roster, mem_available=mem_available, git=git
        )
    if results_dir is None:
        raise ValueError("continuation_preflight_requires_results_dir")
    validate_launchable(manifest)
    code_repo = Path(manifest["science"]["code_repo"])
    if git(code_repo, "rev-parse", "HEAD") != SCIENCE_COMMIT:
        raise ValueError("primary_tree_head_is_not_the_frozen_science_commit")
    if git(code_repo, "status", "--porcelain"):
        raise ValueError("primary_tree_not_clean")
    if mem_available() < manifest["host_preflight"]["mem_available_min_bytes"]:
        raise ValueError("host_mem_available_below_14_gib")
    if Path(output_dir).exists() and any(Path(output_dir).iterdir()):
        raise ValueError("continuation_output_directory_must_be_new_and_empty")
    verify_frozen_results(manifest, results_dir)
    verify_assignment_in_manifest(manifest, roster)
    return manifest


def _roster_pairs(frozen) -> list[tuple[str, str]]:
    return [(cell.cell_id, noise) for cell, noise in frozen.roster()]


def cmd_manifest_draft(args) -> int:
    frozen = load_frozen(Path(args.code_repo))
    manifest = build_manifest(
        original_manifest_path=args.original_manifest,
        pause_record_path=args.pause_record,
        results_dir=args.results,
        roster=_roster_pairs(frozen),
        scheduler_repo=args.scheduler_repo,
        scheduler_commit=args.scheduler_commit,
        status=args.status,
        amendment_record_sha256=args.amendment_sha256,
        continuation_approval_record_sha256=args.approval_sha256,
        disposition_ruling_sha256=args.ruling_sha256,
    )
    if args.status == "approved":
        validate_launchable(manifest)
    print(write_manifest(args.out, manifest))
    return 0


def cmd_replay_execution_manifest(args) -> int:
    manifest = build_replay_execution_manifest(
        args.original_manifest,
        code_commit=args.code_commit,
        wheel_path=str(args.wheel_path),
        wheel_sha256=args.wheel_sha256,
        prevalidation_charge={
            "cpu_seconds": args.prevalidation_cpu_seconds,
            "elapsed_seconds": args.prevalidation_elapsed_seconds,
            "ledger_sha256": args.prevalidation_ledger_sha256,
        },
    )
    print(write_replay_manifest(args.out, manifest))
    return 0


def cmd_replay_manifest_draft(args) -> int:
    frozen = load_frozen(Path(args.code_repo))
    manifest = build_replay_manifest(
        execution_manifest_path=args.execution_manifest,
        original_manifest_path=args.original_manifest,
        roster=_roster_pairs(frozen),
        scheduler_repo=args.scheduler_repo,
        scheduler_commit=args.scheduler_commit,
        historical_closure=json.loads(args.historical_closure_json.read_text("utf-8")),
        replay_authorization_record_sha256=args.authorization_sha256,
        approval_record_sha256=args.approval_sha256,
        status=args.status,
        infrastructure_history=(
            json.loads(args.infrastructure_history_json.read_text("utf-8"))
            if args.infrastructure_history_json
            else None
        ),
    )
    if args.status == "approved":
        validate_replay_launchable(manifest)
    print(write_replay_manifest(args.out, manifest))
    return 0


def cmd_launch(args) -> int:
    from .coordinator import Coordinator, Limits
    from .launch_validation import (
        NETWORK_PROBE,
        PARITY_EVIDENCE_ENV,
        PARITY_TEST_ID,
        run_launch_validations,
    )
    from .merge import merge
    from .systemd_layer import (
        SystemdLayer,
        build_worker_command,
        coordinator_scope_argv,
        science_env,
        scope_spec,
        worker_cpu,
    )

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text("utf-8"))
    code_repo = Path(manifest["science"]["code_repo"])
    # the sandbox must expose the manifest-selected sealed wheel (never a hard-coded default)
    wheel_dir = manifest_wheel_dir(manifest)
    frozen = load_frozen(code_repo)
    roster = _roster_pairs(frozen)
    preflight(manifest_path, args.output, results_dir=args.results, roster=roster)
    frozen.read_manifest(
        Path(manifest.get("execution_manifest_path") or manifest["original_manifest_path"])
    )
    study_id = uuid.uuid4().hex[:12]
    if not args.inside_scope:
        unit = f"phase06-p0-cont-coord-{study_id}"
        command = [sys.executable, "-m", "tools.phase06_null_continuation.cli", *sys.argv[1:]]
        command += ["--inside-scope"]
        return subprocess.call(coordinator_scope_argv(unit, command), cwd=SCHEDULER_ROOT)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    slice_name = f"phase06-p0-cont-{study_id}.slice"
    layer = SystemdLayer(slice_name)
    limits_in = manifest["resource_limits"]
    limits = Limits(
        workers=limits_in["workers"],
        aggregate_cpu_seconds=limits_in["aggregate_cpu_seconds"],
        prior_cpu_seconds=limits_in["prior_charges"]["cpu_seconds"],
        prior_elapsed_seconds=limits_in["prior_charges"]["elapsed_seconds"],
        wall_seconds=limits_in["continuation_wall_seconds"],
        disk_bytes=limits_in["incremental_disk_bytes"],
        prior_disk_bytes=limits_in["prior_charges"]["disk_bytes"],
        total_states=limits_in["synthetic_original_grid_states"],
        prior_states=limits_in["prior_charges"]["states"],
    )

    def builder(row, worker_dir):
        return build_worker_command(
            row, worker_dir, study_id=study_id, slice_name=slice_name,
            scheduler_root=SCHEDULER_ROOT, code_repo=code_repo, python=sys.executable,
            continuation_manifest=manifest_path, cache_root=out / "caches", wheel_dir=wheel_dir,
        )  # fmt: skip

    def spec_factory(kind, n):
        cache = out / "caches" / f"val-{kind}-{n}"
        vdir = out / "validation" / f"{kind}-{n}"
        env = science_env(SCHEDULER_ROOT, code_repo, cache)
        artifact = vdir / "geometry-parity.json"
        if kind == "network_check":
            inner, chdir = [sys.executable, "-c", NETWORK_PROBE], SCHEDULER_ROOT
        else:
            env[PARITY_EVIDENCE_ENV] = str(artifact)
            inner = [
                sys.executable, "-m", "pytest", f"{code_repo}/{PARITY_TEST_ID}",
                "-q", "-p", "no:cacheprovider", "-c", str(code_repo / "pyproject.toml"),
                "--rootdir", str(code_repo),
            ]  # fmt: skip
            chdir = code_repo
        return scope_spec(
            unit=f"phase06-p0-cont-{study_id}-val-{kind.replace('_', '')}-{n}",
            slice_name=slice_name, worker=n, cpu=worker_cpu(n % 6), worker_dir=vdir,
            cache=cache, env=env, chdir=chdir, inner=inner, kind=kind,
            artifact_path=str(artifact), wheel_dir=wheel_dir,
        )  # fmt: skip

    def validations(active_layer):
        return run_launch_validations(
            active_layer, frozen=frozen, science=manifest["science"], spec_factory=spec_factory
        )

    coordinator = Coordinator(
        manifest["assignment"], limits, layer, out, builder, validations=validations
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: coordinator.cancel())
    report = coordinator.run()
    if manifest.get("schema") == REPLAY_SCHEMA:
        pending = merge_admission(manifest, layer.mem_available_bytes())
        if pending is not None:
            atomic_json_file(out / MERGE_PENDING_FILE, pending)
            print(json.dumps({"stop_reason": report["stop_reason"], **pending}))
            return 4
    campaign = merge(
        frozen=frozen, manifest=manifest, original_results=args.results,
        continuation_dir=out, coordinator_report=report, manifest_path=manifest_path,
    )  # fmt: skip
    print(
        json.dumps(
            {
                "stop_reason": report["stop_reason"],
                "execution_accounted_complete": campaign["execution_accounted_complete"],
            }
        )
    )
    return 0 if campaign["execution_accounted_complete"] else 2


def cmd_merge_resume(args) -> int:
    """Unchanged deterministic merge-only resume after ``merge_pending_memory``.

    Post-processing only: no worker is launched and no scientific execution is rerun.
    """

    from .merge import merge
    from .systemd_layer import coordinator_scope_argv

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest.get("schema") != REPLAY_SCHEMA:
        raise ValueError("merge_resume_is_only_for_the_corrected_replay")
    validate_replay_launchable(manifest)
    out = Path(args.output).resolve()
    pending_path = out / MERGE_PENDING_FILE
    if not pending_path.exists():
        raise ValueError("merge_resume_requires_a_merge_pending_memory_state")
    pending = merge_admission(manifest, mem_available_bytes())
    if pending is not None:
        atomic_json_file(pending_path, pending)
        print(json.dumps(pending))
        return 4
    if not args.inside_scope:
        unit = f"phase06-p0-cont-merge-{uuid.uuid4().hex[:12]}"
        command = [sys.executable, "-m", "tools.phase06_null_continuation.cli", *sys.argv[1:]]
        command += ["--inside-scope"]
        return subprocess.call(coordinator_scope_argv(unit, command), cwd=SCHEDULER_ROOT)
    frozen = load_frozen(Path(manifest["science"]["code_repo"]))
    report = json.loads((out / "coordinator" / "coordinator-report.json").read_text("utf-8"))
    campaign = merge(
        frozen=frozen, manifest=manifest, original_results=None, continuation_dir=out,
        coordinator_report=report, manifest_path=manifest_path,
    )  # fmt: skip
    pending_path.rename(out / (MERGE_PENDING_FILE + ".resolved"))
    print(json.dumps({"execution_accounted_complete": campaign["execution_accounted_complete"]}))
    return 0 if campaign["execution_accounted_complete"] else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    draft = sub.add_parser("manifest-draft")
    draft.add_argument("--code-repo", required=True, type=Path)
    draft.add_argument("--original-manifest", required=True, type=Path)
    draft.add_argument("--pause-record", required=True, type=Path)
    draft.add_argument("--results", required=True, type=Path)
    draft.add_argument("--scheduler-repo", required=True)
    draft.add_argument("--scheduler-commit", required=True)
    draft.add_argument("--out", required=True, type=Path)
    draft.add_argument("--status", default="draft_unapproved")
    draft.add_argument("--amendment-sha256", default=None)
    draft.add_argument("--approval-sha256", default=None)
    draft.add_argument("--ruling-sha256", default=None)
    draft.set_defaults(func=cmd_manifest_draft)
    exe = sub.add_parser("replay-execution-manifest")
    exe.add_argument("--original-manifest", required=True, type=Path)
    exe.add_argument("--code-commit", required=True)
    exe.add_argument("--wheel-path", required=True, type=Path)
    exe.add_argument("--wheel-sha256", required=True)
    exe.add_argument("--prevalidation-cpu-seconds", required=True, type=float)
    exe.add_argument("--prevalidation-elapsed-seconds", required=True, type=float)
    exe.add_argument("--prevalidation-ledger-sha256", required=True)
    exe.add_argument("--out", required=True, type=Path)
    exe.set_defaults(func=cmd_replay_execution_manifest)
    rep = sub.add_parser("replay-manifest-draft")
    rep.add_argument("--code-repo", required=True, type=Path)
    rep.add_argument("--execution-manifest", required=True, type=Path)
    rep.add_argument("--original-manifest", required=True, type=Path)
    rep.add_argument("--scheduler-repo", required=True)
    rep.add_argument("--scheduler-commit", required=True)
    rep.add_argument("--historical-closure-json", required=True, type=Path)
    rep.add_argument("--authorization-sha256", default=None)
    rep.add_argument("--approval-sha256", default=None)
    rep.add_argument("--status", default="draft_unapproved")
    rep.add_argument("--infrastructure-history-json", default=None, type=Path)
    rep.add_argument("--out", required=True, type=Path)
    rep.set_defaults(func=cmd_replay_manifest_draft)
    launch = sub.add_parser("launch")
    launch.add_argument("--manifest", required=True, type=Path)
    launch.add_argument("--results", default=None, type=Path)
    launch.add_argument("--output", required=True, type=Path)
    launch.add_argument("--inside-scope", action="store_true")
    launch.set_defaults(func=cmd_launch)
    resume = sub.add_parser("merge-resume")
    resume.add_argument("--manifest", required=True, type=Path)
    resume.add_argument("--output", required=True, type=Path)
    resume.add_argument("--inside-scope", action="store_true")
    resume.set_defaults(func=cmd_merge_resume)
    args = parser.parse_args(argv)
    return args.func(args)


__all__ = ["GIB", "main", "preflight"]

if __name__ == "__main__":
    raise SystemExit(main())
