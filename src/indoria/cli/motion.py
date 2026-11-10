"""CLI boundary for Phase 02 motion experiments."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from indoria.archive.observation_sets import _acquire
from indoria.errors import ConfigurationError, FitsError
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import seal_record, validate_record
from indoria.experiments.workflow import replay_motion_run, run_detect_link
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import WriterLock, atomic_json


def _persist_failed_run(
    root: Path,
    run_id: str,
    config,
    command: str,
    error: BaseException,
    *,
    observations: Path | None = None,
) -> None:
    """Best-effort failure evidence which must never mask the original failure."""
    try:
        run_dir = config.path_values["runs"] / "phase02" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if (run_dir / "manifest.json").exists():
            return
        error_code = getattr(
            error,
            "code",
            "interrupted" if isinstance(error, KeyboardInterrupt) else "internal_error",
        )
        atomic_json(
            run_dir / "failure.json",
            {
                "schema_name": "phase02_failure",
                "schema_version": 1,
                "stage": command,
                "error_code": error_code,
                "error_type": type(error).__name__,
                "message": str(error),
            },
        )
        output_records = []
        for artifact_path in sorted(
            p
            for p in run_dir.rglob("*")
            if p.is_file() and not p.is_symlink() and p.name != "manifest.json"
        ):
            resolved = artifact_path.resolve()
            resolved.relative_to(root)
            digest, size = sha256_file(artifact_path)
            media_type = (
                "application/x-npz" if artifact_path.suffix == ".npz" else "application/json"
            )
            output_records.append(
                {
                    "path": resolved.relative_to(root).as_posix(),
                    "sha256": digest,
                    "size_bytes": size,
                    "media_type": media_type,
                    "kind": "failure_evidence"
                    if artifact_path.name == "failure.json"
                    else "partial_output",
                }
            )
        inputs = []
        parents = []
        if observations is not None:
            observed = (root / observations).resolve()
            observed.relative_to(root)
            if observed.is_file():
                digest, size = sha256_file(observed)
                inputs.append(
                    {
                        "path": observed.relative_to(root).as_posix(),
                        "sha256": digest,
                        "size_bytes": size,
                        "media_type": "application/json",
                        "kind": "observation_set",
                    }
                )
                parents.append({"role": "observation_set", "sha256": digest})
        source = source_identity(root)
        config_artifact = {
            "path": config.source_path.relative_to(root).as_posix(),
            "sha256": config.source_sha256,
            "size_bytes": config.source_path.stat().st_size,
            "media_type": "application/toml",
            "kind": "config",
        }
        manifest = seal_record(
            {
                "schema_name": "motion_run",
                "schema_version": 1,
                "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "status": "failed",
                "parents": parents,
                "plan_id": "phase-02",
                "plan_sha256": config.values["plan"]["sha256"],
                "code_head": source["git_head"],
                "code_dirty": source["git_dirty"],
                "source_inventory": source["source_inventory"],
                "config_sha256": config.normalized_sha256,
                "original_config": config_artifact,
                "command": command,
                "environment": environment_identity(root),
                "inputs": inputs,
                "outputs": output_records,
                "error": error_code,
            }
        )
        atomic_json(run_dir / "manifest.json", manifest)
    except BaseException:  # noqa: BLE001,S110 - evidence persistence must not mask the original failure or interruption.
        pass


def run_motion(root: Path, args, *, transport=None) -> dict:
    root = root.resolve()
    if args.motion_command == "replay":
        manifest_path = (root / args.manifest).resolve()
        try:
            manifest_path.relative_to(root)
        except ValueError as error:
            raise ConfigurationError("manifest path escapes workspace") from error
        with WriterLock(root):
            return replay_motion_run(root, manifest_path)
    if args.motion_command == "evaluate":
        with WriterLock(root):
            return evaluate_motion_run(root, args.truth, args.run_manifest)
    config_path = (root / args.config).resolve()
    try:
        config_path.relative_to(root)
        config = load_phase02_config(config_path, root)
    except (OSError, ValueError) as error:
        raise ConfigurationError("invalid Phase 02 configuration") from error
    run_id = args.run_id or f"phase02-{uuid.uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ConfigurationError("invalid run id")
    with WriterLock(root):
        if args.motion_command == "acquire":
            run_dir = config.path_values["runs"] / "phase02" / run_id
            result = asyncio.run(
                _acquire(config, root, run_dir, transport=transport, offline=args.offline)
            )
            census_path = run_dir / "census.json"
            outputs = []
            for path, kind in (
                (census_path, "census_evidence"),
                (run_dir / "candidate-attempts.jsonl", "candidate_window_evidence"),
                (run_dir / "observation-set.json", "observation_set"),
            ):
                if not path.is_file():
                    continue
                digest, size = sha256_file(path)
                outputs.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": digest,
                        "size_bytes": size,
                        "media_type": "application/json",
                        "kind": kind,
                    }
                )
            source = source_identity(root)
            config_artifact = {
                "path": config.source_path.relative_to(root).as_posix(),
                "sha256": config.source_sha256,
                "size_bytes": config.source_path.stat().st_size,
                "media_type": "application/toml",
                "kind": "config",
            }
            acquisition_manifest = seal_record(
                {
                    "schema_name": "motion_run",
                    "schema_version": 1,
                    "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "status": "success" if result.get("selected") else "failed",
                    "parents": [],
                    "plan_id": "phase-02",
                    "plan_sha256": config.values["plan"]["sha256"],
                    "code_head": source["git_head"],
                    "code_dirty": source["git_dirty"],
                    "source_inventory": source["source_inventory"],
                    "config_sha256": config.normalized_sha256,
                    "original_config": config_artifact,
                    "command": "acquire",
                    "environment": environment_identity(root),
                    "inputs": [],
                    "outputs": outputs,
                    "error": None
                    if result.get("selected")
                    else result.get("status", "no_qualifying_observation_set"),
                }
            )
            atomic_json(run_dir / "manifest.json", acquisition_manifest)
            if not result.get("selected"):
                raise FitsError(result.get("status", "no_qualifying_observation_set"))
            return {
                "acquisition": {k: v for k, v in result.items() if k != "selected"},
                "observation_set_path": (run_dir / "observation-set.json")
                .relative_to(root)
                .as_posix(),
                "manifest": acquisition_manifest,
            }
        if args.motion_command == "detect-link":
            try:
                return run_detect_link(
                    root,
                    run_id,
                    config,
                    args.observations,
                    prepared_override=getattr(args, "prepared_exposures", None),
                )
            except BaseException as error:
                _persist_failed_run(
                    root, run_id, config, "detect-link", error, observations=args.observations
                )
                raise
        if args.motion_command == "inject":
            if args.tier == "B" and args.observations is None:
                raise ConfigurationError("Tier B injection requires a frozen observation set")
            if args.tier == "A":
                from indoria.experiments.tier_a import run_tier_a_grid

                try:
                    result = run_tier_a_grid(root, run_id, config)
                    if not result["complete"]:
                        raise FitsError("tier_a_grid_incomplete")
                    return result
                except BaseException as error:
                    _persist_failed_run(
                        root, run_id, config, "inject", error, observations=args.observations
                    )
                    raise
            if args.tier == "B":
                from indoria.experiments.tier_b import run_tier_b_grid

                try:
                    result = run_tier_b_grid(root, run_id, config, args.observations)
                    if not result["complete"]:
                        raise FitsError("tier_b_grid_incomplete")
                    return result
                except BaseException as error:
                    _persist_failed_run(
                        root, run_id, config, "inject", error, observations=args.observations
                    )
                    raise
            error = FitsError("tier_b_requires_frozen_selected_observation_set")
            _persist_failed_run(
                root, run_id, config, "inject", error, observations=args.observations
            )
            raise error
    raise ConfigurationError("unsupported motion command")


def evaluate_motion_run(root: Path, truth_arg: Path, manifest_arg: Path) -> dict:
    root = root.resolve()
    truth_path = (root / truth_arg).resolve()
    truth_path.relative_to(root)
    manifest_path = (root / manifest_arg).resolve()
    manifest_path.relative_to(root)
    try:
        manifest = validate_record(
            json.loads(manifest_path.read_text("utf-8")), require_success=False
        )
        if manifest.get("schema_name") != "motion_run":
            raise ValueError("successful motion run required")
        if manifest.get("command") == "inject":
            from indoria.experiments.tier_a import evaluate_tier_a

            truth_artifact = next(x for x in manifest["outputs"] if x["kind"] == "truth_set")
            if truth_path.relative_to(root).as_posix() != truth_artifact["path"]:
                raise ValueError("truth path is not the linked injection truth artifact")
            if __import__("indoria.provenance.hashing", fromlist=["sha256_file"]).sha256_file(
                truth_path
            ) != (truth_artifact["sha256"], truth_artifact["size_bytes"]):
                raise ValueError("truth artifact integrity failure")
            config_path = (root / manifest["original_config"]["path"]).resolve()
            config_path.relative_to(root)
            config = load_phase02_config(config_path, root)
            partial_run = manifest.get("status") == "failed"
            if (
                partial_run
                and manifest.get("error") != "tier_b_grid_incomplete_or_scenarios_censored"
            ):
                raise ValueError("only a time-censored Tier B run permits partial evaluation")
            metrics = evaluate_tier_a(root, manifest_path, allow_partial=partial_run)
            eval_id = f"phase02-evaluate-{uuid.uuid4().hex[:10]}"
            eval_dir = config.path_values["runs"] / "phase02" / eval_id
            eval_dir.mkdir(parents=True, exist_ok=False)
            metric_record = seal_record(
                {
                    "schema_name": "motion_metrics",
                    "schema_version": 1,
                    "created_at_utc": __import__("datetime")
                    .datetime.now(__import__("datetime").UTC)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "status": "success",
                    "parents": [
                        {
                            "role": "injection_run",
                            "sha256": __import__(
                                "indoria.provenance.hashing", fromlist=["sha256_file"]
                            ).sha256_file(manifest_path)[0],
                        }
                    ],
                    "plan_id": "phase-02",
                    "plan_sha256": manifest["plan_sha256"],
                    "code_head": manifest["code_head"],
                    "code_dirty": manifest["code_dirty"],
                    "source_inventory": manifest["source_inventory"],
                    "config_sha256": config.normalized_sha256,
                    "original_config": manifest["original_config"],
                    "denominators": metrics["denominators"],
                    "metrics": metrics,
                    "failures": {
                        "no_injection_control_tracklets": metrics["control_tracklet_count"]
                    },
                    "timing": metrics["timing"],
                }
            )
            from indoria.provenance.storage import atomic_json

            atomic_json(eval_dir / "metrics.json", metric_record)
            output_path = eval_dir / "metrics.json"
            od, osize = __import__(
                "indoria.provenance.hashing", fromlist=["sha256_file"]
            ).sha256_file(output_path)
            input_truth = {
                "path": truth_artifact["path"],
                "sha256": truth_artifact["sha256"],
                "size_bytes": truth_artifact["size_bytes"],
                "media_type": truth_artifact["media_type"],
                "kind": truth_artifact["kind"],
            }
            input_run = {
                "path": manifest_path.relative_to(root).as_posix(),
                "sha256": __import__(
                    "indoria.provenance.hashing", fromlist=["sha256_file"]
                ).sha256_file(manifest_path)[0],
                "size_bytes": manifest_path.stat().st_size,
                "media_type": "application/json",
                "kind": "motion_run_manifest",
            }
            report = seal_record(
                {
                    "schema_name": "motion_run",
                    "schema_version": 1,
                    "created_at_utc": __import__("datetime")
                    .datetime.now(__import__("datetime").UTC)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "status": "success",
                    "parents": [{"role": "injection_run", "sha256": input_run["sha256"]}],
                    "plan_id": "phase-02",
                    "plan_sha256": manifest["plan_sha256"],
                    "code_head": manifest["code_head"],
                    "code_dirty": manifest["code_dirty"],
                    "source_inventory": source_identity(root)["source_inventory"],
                    "config_sha256": config.normalized_sha256,
                    "original_config": manifest["original_config"],
                    "command": "evaluate",
                    "environment": environment_identity(root),
                    "inputs": [input_run, input_truth],
                    "outputs": [
                        {
                            "path": output_path.relative_to(root).as_posix(),
                            "sha256": od,
                            "size_bytes": osize,
                            "media_type": "application/json",
                            "kind": "motion_metrics",
                        }
                    ],
                    "error": None,
                }
            )
            atomic_json(eval_dir / "manifest.json", report)
            return {
                "evaluation_run": eval_dir.relative_to(root).as_posix(),
                "metrics": metrics["metrics"],
                "denominators": metrics["denominators"],
                "metrics_sha256": od,
            }
        tracks_path = manifest_path.parent / "tracklets.json"
        candidates_path = manifest_path.parent / "candidates.json"
        truth = json.loads(truth_path.read_text("utf-8"))
        tracks = json.loads(tracks_path.read_text("utf-8"))["tracklets"]
        candidates = json.loads(candidates_path.read_text("utf-8"))["detections"]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise FitsError("evaluation_input_invalid") from error
    from astropy.coordinates import SkyCoord

    detections_by_exp: dict[int, list[dict]] = {}
    truth_rows = truth.get("truth", [])
    for record in candidates:
        detections_by_exp.setdefault(int(record["exposure_index"]), []).append(record)
    matches: dict[int, str] = {}
    matched_distances = []
    for row in truth_rows:
        if row.get("dropped"):
            continue
        dets = detections_by_exp.get(int(row["exposure_index"]), [])
        if not dets:
            continue
        true_coord = SkyCoord(row["ra_deg"], row["dec_deg"], unit="deg")
        coords = SkyCoord([d["ra_deg"] for d in dets], [d["dec_deg"] for d in dets], unit="deg")
        sep = true_coord.separation(coords).arcsec
        index = int(sep.argmin())
        if sep[index] <= 2.0:
            matches[int(row["exposure_index"])] = dets[index]["detection_id"]
            matched_distances.append(float(sep[index]))
    injected_ids = set(matches.values())
    recovered = [
        t
        for t in tracks
        if len(t["member_detection_ids"]) >= 4
        and all(x in injected_ids for x in t["member_detection_ids"])
    ]
    metrics = {
        "rendered_objects": 0 if not truth_rows else 1,
        "eligible_appearances": sum(not x.get("dropped", False) for x in truth_rows),
        "matched_appearances": len(matches),
        "detection_completeness": len(matches)
        / max(1, sum(not x.get("dropped", False) for x in truth_rows)),
        "recoverable_objects": int(sum(not x.get("dropped", False) for x in truth_rows) >= 4),
        "recovered_tracklets": len(recovered),
        "tracklet_recovery_rate": float(bool(recovered)),
        "all_tracklets": len(tracks),
        "pure_tracklets": len(recovered),
        "tracklet_purity": len(recovered) / len(tracks) if tracks else None,
        "astrometric_residual_median_arcsec": float(__import__("numpy").median(matched_distances))
        if matched_distances
        else None,
        "truth_file_sha256": __import__(
            "indoria.provenance.hashing", fromlist=["sha256_file"]
        ).sha256_file(truth_path)[0],
    }
    output = {
        "schema_name": "phase02_evaluation",
        "schema_version": 1,
        "run_manifest_sha256": __import__(
            "indoria.provenance.hashing", fromlist=["sha256_file"]
        ).sha256_file(manifest_path)[0],
        "metrics": metrics,
    }
    out_path = manifest_path.parent / "evaluation.json"
    from indoria.provenance.storage import atomic_json

    atomic_json(out_path, output)
    return output
