"""Truth-blind, frozen-order execution of sanitized Phase 03 bundles."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from indoria.benchmark.sandbox import run_blind_case
from indoria.benchmark.schemas import seal_record, validate_record, verify_artifact
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import source_identity
from indoria.experiments.schemas import validate_record as validate_phase02_record
from indoria.provenance.storage import atomic_json


def _failure_code(value: dict) -> str:
    if value.get("failure") == "deadline":
        return "deadline"
    stderr = value.get("stderr", "")
    try:
        error = json.loads(stderr)
    except (TypeError, json.JSONDecodeError):
        error = {}
    if isinstance(error, dict) and isinstance(error.get("error"), str):
        return error["error"]
    return f"exit_{value.get('exit_code', 'sandbox')}"


def run_case(
    workspace: Path,
    case: dict,
    *,
    source: Path,
    python: str,
    timeout: int = 900,
    run_id: str | None = None,
    result_dir: Path | None = None,
) -> dict:
    """Run one case using only its signed bundle, never the input freeze/vault."""
    root = workspace.resolve()
    bundle_path = verify_artifact(root, case["bundle"])
    bundle_root = bundle_path.parent
    bundle = validate_record(json.loads(bundle_path.read_text("utf-8")), "blind_bundle")
    if bundle["case_id"] != case["case_id"]:
        raise ValueError("case and sanitized bundle identities differ")
    identity = source_identity(source)
    if identity["git_dirty"] is not False or identity["git_head"] != bundle["engine_head"]:
        raise ValueError("blind runner code differs from the clean frozen engine revision")
    for artifact in bundle["inputs"]:
        verify_artifact(bundle_root, artifact)
    config_path = (bundle_root / bundle["config"]).resolve(strict=True)
    config_path.relative_to(bundle_root.resolve())
    engine_config = load_phase02_config(config_path, bundle_root)
    if engine_config.values["plan"]["sha256"] != bundle["engine_plan_sha256"]:
        raise ValueError("blind bundle Phase 02 plan identity differs from its engine config")
    allowed_files = {x["path"] for x in bundle["inputs"]} | {"bundle.json"}
    for path in bundle_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink found in sanitized blind input")
        if path.is_file():
            if path.stat().st_nlink > 1:
                raise ValueError("hard-linked file found in sanitized blind input")
            if path.relative_to(bundle_root).as_posix() not in allowed_files:
                raise ValueError("unexpected file found in sanitized blind input")
    observation = bundle["observation_set"]
    config = bundle["config"]
    output_dir = bundle_root / "runs"
    if any(output_dir.iterdir()):
        raise ValueError("blind bundle output directory must be empty before execution")
    started = time.monotonic()
    engine_output = root / "runs/phase03/blind-engine-output" / case["case_id"]
    if engine_output.exists():
        raise ValueError("blind engine output already exists; preserve prior attempt")
    process = run_blind_case(
        bundle_root,
        engine_output,
        source,
        python,
        config,
        observation,
        run_id or f"phase03-{case['case_id']}",
        timeout=timeout,
    )
    status = "failed"
    failure = _failure_code(process)
    output_validation_error = None
    scientific = []
    phase02_result = None
    if process.get("status") == "success":
        try:
            response = json.loads(process["stdout"])
            phase02_result = response["result"]
            manifest = phase02_result["manifest"]
            validate_phase02_record(manifest, require_success=True)
            if manifest.get("schema_name") != "motion_run":
                raise ValueError("engine returned a non-run manifest")
            if manifest["status"] != "success" or manifest["command"] != "detect-link":
                raise ValueError("blind engine did not produce a successful detect-link run")
            run_rel = Path(phase02_result["run_path"])
            if (
                run_rel.is_absolute()
                or ".." in run_rel.parts
                or len(run_rel.parts) < 3
                or run_rel.parts[:2] != ("output", "runs")
            ):
                raise ValueError("engine run path is not in the separate output mount")
            run_dir = engine_output.joinpath(*run_rel.parts[1:]).resolve()
            run_dir.relative_to(engine_output.resolve())
            for artifact in manifest["outputs"]:
                virtual = Path(artifact["path"])
                if (
                    virtual.is_absolute()
                    or ".." in virtual.parts
                    or len(virtual.parts) < 3
                    or virtual.parts[:2] != ("output", "runs")
                ):
                    raise ValueError("engine output artifact escaped the output mount")
                path = engine_output.joinpath(*virtual.parts[1:]).resolve(strict=True)
                path.relative_to(engine_output.resolve())
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or path.stat().st_size != artifact["size_bytes"]
                ):
                    raise ValueError("engine output artifact is missing or malformed")
                if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
                    raise ValueError("engine output artifact hash mismatch")
                scientific.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "kind": artifact["kind"],
                        "media_type": artifact["media_type"],
                        "size_bytes": artifact["size_bytes"],
                        "sha256": artifact["sha256"],
                    }
                )
            required = {"preparation", "candidates", "tracklets"}
            if not required.issubset({x["kind"] for x in manifest["outputs"]}):
                raise ValueError("blind engine outputs are incomplete")
            status, failure = "success", None
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            status, failure = "failed", f"invalid_engine_output:{type(error).__name__}"
            output_validation_error = str(error)[:500]

    results_root = (result_dir or root / "runs/phase03/blind-results").resolve()
    results_root.relative_to(root)
    result_path = results_root / f"{case['case_id']}.json"
    record = seal_record(
        {
            "schema_name": "blind_case_result",
            "schema_version": 1,
            "case_id": case["case_id"],
            "status": status,
            "failure_code": failure,
            "elapsed_seconds": time.monotonic() - started,
            "bundle_path": bundle_path.relative_to(root).as_posix(),
            "result_path": result_path.relative_to(root).as_posix(),
            "scientific_outputs": scientific,
            "engine_result": phase02_result,
            "process": {
                "exit_code": process.get("exit_code"),
                "stdout": process.get("stdout", ""),
                "stderr": process.get("stderr", ""),
                "command": process.get("command", []),
                "environment_whitelist": ["PATH", "LANG", "LC_ALL", "PYTHONHASHSEED"],
                "network_namespace": "unshared",
                "vault_mount": False,
                "output_validation_error": output_validation_error,
            },
        }
    )
    return record


def run_campaign(
    workspace: Path,
    input_freeze: dict,
    *,
    source: Path,
    python: str,
    timeout: int = 900,
    result_dir: Path | None = None,
) -> list[dict]:
    """Execute every frozen neutral case in order, preserving failures in the denominator."""
    validate_record(input_freeze, "benchmark_freeze")
    if not input_freeze["minimums_met"]:
        raise ValueError("incomplete benchmark freeze cannot be run")
    root = workspace.resolve()
    results_root = (result_dir or root / "runs/phase03/blind-results").resolve()
    results_root.relative_to(root)
    results = []
    for case in input_freeze["cases"]:
        result_path = results_root / f"{case['case_id']}.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        if result_path.exists():
            raise ValueError(
                "blind result already exists; preserve it and use a new frozen execution"
            )
        record = run_case(
            root,
            case,
            source=source,
            python=python,
            timeout=timeout,
            result_dir=results_root,
        )
        atomic_json(result_path, record)
        results.append(record)
    return results


def case_freeze_record(root: Path, result: dict) -> dict:
    """Map a persisted blind case result into the output-freeze schema."""
    root = root.resolve()
    result_path = result.get("result_path")
    if not isinstance(result_path, str):
        raise TypeError("blind result path is required for output freeze")
    path = root / result_path
    validate_record(json.loads(path.read_text("utf-8")), "blind_case_result")
    return {
        "case_id": result["case_id"],
        "status": result["status"],
        "failure_code": result["failure_code"],
        "elapsed_seconds": result["elapsed_seconds"],
        "bundle_path": result["bundle_path"],
        "result_path": result_path,
        "scientific_outputs": result["scientific_outputs"],
    }
