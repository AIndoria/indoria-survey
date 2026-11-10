"""Offline integrity and scientific-output replay for Phase 03 freezes."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from indoria.benchmark.runner import run_case
from indoria.benchmark.schemas import canonical_sha256, validate_record, verify_artifact
from indoria.benchmark.truth import verify_i41_truth_provenance
from indoria.experiments.provenance import source_identity


def _science_projection(table: dict, kind: str) -> dict:
    value = dict(table)
    value.pop("record_id", None)
    value.pop("created_at_utc", None)
    if kind == "tracklets":
        value.pop("candidate_table_sha256", None)
        value.pop("parents", None)
    if kind == "tracklets":
        counts = dict(value.get("counts", {}))
        counts.pop("linker_elapsed_seconds", None)
        counts.pop("peak_rss_bytes", None)
        value["counts"] = counts
    return value


def _verify_input_freeze(root: Path, record: dict) -> dict:
    for case in record["cases"]:
        verify_artifact(root, case["bundle"])
        truth_path = verify_artifact(root, case["truth"])
        truth = validate_record(json.loads(truth_path.read_text("utf-8")), "benchmark_truth")
        verify_i41_truth_provenance(root, truth)
    return {
        "status": record["status"],
        "minimums_met": record["minimums_met"],
        "case_count": len(record["cases"]),
        "truth_sha256": record["truth_sha256"],
        "input_sha256": record["input_sha256"],
        "artifact_integrity": "passed",
    }


def _replay_outputs(
    root: Path,
    record: dict,
    *,
    source: Path,
    python: str,
) -> dict:
    identity = source_identity(source)
    if identity["git_dirty"] is not False or identity["git_head"] != record["code_head"]:
        raise ValueError("replay code identity differs from candidate output freeze")
    for descriptor in record["outputs"]:
        verify_artifact(root, descriptor)
    results = []
    for case_record in record["cases"]:
        bundle_file = verify_artifact(root, case_record["bundle"])
        original_result_path = verify_artifact(root, case_record["result"])
        original = validate_record(
            json.loads(original_result_path.read_text("utf-8")), "blind_case_result"
        )
        if (
            original["case_id"] != case_record["case_id"]
            or original["status"] != case_record["status"]
        ):
            raise ValueError("output freeze case identity/status differs from result")
        bundle_dir = bundle_file.parent
        bundle_value = validate_record(json.loads(bundle_file.read_text("utf-8")), "blind_bundle")
        for artifact in bundle_value["inputs"]:
            verify_artifact(bundle_dir, artifact)
        with tempfile.TemporaryDirectory(prefix="indoria-phase03-replay-") as tmp:
            temp_root = Path(tmp)
            replay_bundle = temp_root / "bundle"
            shutil.copytree(bundle_dir, replay_bundle)
            replay_runs = replay_bundle / "runs"
            if replay_runs.exists():
                shutil.rmtree(replay_runs)
            replay_runs.mkdir()
            descriptor = {
                "path": "bundle/bundle.json",
                "sha256": case_record["bundle"]["sha256"],
                "size_bytes": case_record["bundle"]["size_bytes"],
                "kind": "blind_bundle",
                "media_type": "application/json",
            }
            rerun = run_case(
                temp_root,
                {"case_id": case_record["case_id"], "bundle": descriptor},
                source=source,
                python=python,
                timeout=900,
                run_id=f"phase03-replay-{case_record['case_id']}",
                result_dir=temp_root / "results",
            )
            if rerun["status"] != case_record["status"]:
                raise ValueError(f"replay status differs for {case_record['case_id']}")
            if rerun["status"] == "failed":
                if rerun["failure_code"] != case_record["failure_code"]:
                    raise ValueError(f"replay failure class differs for {case_record['case_id']}")
                results.append({"case_id": case_record["case_id"], "status": "same_failure"})
                continue
            original_by_kind = {x["kind"]: x for x in case_record["scientific_outputs"]}
            rerun_by_kind = {x["kind"]: x for x in rerun["scientific_outputs"]}
            for kind in ("preparation", "candidates", "tracklets"):
                if kind not in original_by_kind or kind not in rerun_by_kind:
                    raise ValueError(f"replay is missing {kind} for {case_record['case_id']}")
                old_file = verify_artifact(
                    root,
                    {
                        "path": original_by_kind[kind]["path"],
                        "sha256": original_by_kind[kind]["sha256"],
                        "size_bytes": original_by_kind[kind]["size_bytes"],
                        "kind": kind,
                        "media_type": original_by_kind[kind]["media_type"],
                    },
                )
                new_file = temp_root / rerun_by_kind[kind]["path"]
                old_value = json.loads(old_file.read_text("utf-8"))
                new_value = json.loads(new_file.read_text("utf-8"))
                if _science_projection(old_value, kind) != _science_projection(new_value, kind):
                    raise ValueError(
                        f"scientific output differs on replay: {case_record['case_id']} {kind}"
                    )
            results.append({"case_id": case_record["case_id"], "status": "identical_science"})
    return {
        "status": "success",
        "case_count": len(results),
        "cases": results,
        "artifact_integrity": "passed",
        "network": "disabled_inside_each_run",
    }


def replay_benchmark(
    workspace: Path,
    manifest_path: Path,
    *,
    source: Path,
    python: str,
    offline: bool,
) -> dict:
    if not offline:
        raise ValueError("Phase 03 replay requires explicit --offline")
    root = workspace.resolve()
    path = (manifest_path if manifest_path.is_absolute() else root / manifest_path).resolve(
        strict=True
    )
    path.relative_to(root)
    record = validate_record(json.loads(path.read_text("utf-8")))
    if record["schema_name"] == "benchmark_freeze":
        return _verify_input_freeze(root, record)
    if record["schema_name"] == "candidate_output_freeze":
        return _replay_outputs(root, record, source=source, python=python)
    if record["schema_name"] == "benchmark_scores":
        input_path = verify_artifact(root, record["input_freeze_artifact"])
        output_path = verify_artifact(root, record["output_freeze_artifact"])
        input_freeze = validate_record(
            json.loads(input_path.read_text("utf-8")), "benchmark_freeze"
        )
        output_freeze = validate_record(
            json.loads(output_path.read_text("utf-8")), "candidate_output_freeze"
        )
        commitment_path = verify_artifact(root, record["output_commitment_attestation_artifact"])
        commitment = validate_record(
            json.loads(commitment_path.read_text("utf-8")),
            "phase03_output_commitment_attestation",
        )
        if (
            canonical_sha256(input_freeze) != record["input_freeze_sha256"]
            or canonical_sha256(output_freeze) != record["output_freeze_sha256"]
        ):
            raise ValueError("score parent freeze digest mismatch")
        from indoria.benchmark.score import score_benchmark

        replayed = score_benchmark(
            root,
            input_freeze,
            output_freeze,
            root,
            input_freeze_artifact=record["input_freeze_artifact"],
            output_freeze_artifact=record["output_freeze_artifact"],
            output_commitment_attestation=commitment,
            output_commitment_attestation_artifact=record["output_commitment_attestation_artifact"],
        )
        projection = dict(record)
        replay_projection = dict(replayed)
        for item in (projection, replay_projection):
            item.pop("record_id", None)
            item.pop("created_at_utc", None)
        if canonical_sha256(projection) != canonical_sha256(replay_projection):
            raise ValueError("score replay differs from the frozen scoring inputs")
        return {
            "status": "success",
            "record_id": record["record_id"],
            "integrity": "passed",
            "scoring_recomputed": True,
            "input_freeze_sha256": record["input_freeze_sha256"],
            "output_freeze_sha256": record["output_freeze_sha256"],
        }
    raise ValueError("unsupported Phase 03 replay manifest family")
