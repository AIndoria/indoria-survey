"""Prepare, run and verify frozen Phase 01 astronomy ML baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indoria.baselines import PLAN_ID, PLAN_SHA256
from indoria.baselines.metrics import binary_metrics
from indoria.baselines.process import (
    BaselineProcessError,
    build_image,
    image_identity,
    oci_engine,
    run_request,
)
from indoria.baselines.records import (
    file_record,
    host_environment,
    source_identity,
    utcnow,
    verify_manifest,
    write_manifest,
)
from indoria.baselines.schemas import (
    contained_path,
    validate_dataset_manifest,
    validate_request,
)
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import WriterLock, atomic_json


class BaselineCLIError(Exception):
    def __init__(self, code: str, message: str, exit_code: int):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise BaselineCLIError("configuration_error", message, 2)


BRAAI_REV = "9fb2259542ec4b0a7dfa485012a23dc15a3f4ce8"
DEEP_REV = "2eb648c3de552ec0ec90947d2af8a100f2b67ce1"
TAILS_REV = "51147b8b08da5f17ffaaf4de44db6c6d6a1b0fd8"
BRAAI_FILES = {
    "d6_m7.architecture.json": (
        "architecture",
        None,
        "73e5d9458c0523801d95b77f7dbf864eb50bb835ffe9225cbf95cc0de8d073c8",
    ),
    "d6_m7.weights.h5": (
        "weights",
        None,
        "b5af44ffe3c7077981f103dcfcbe08fa4a4e833de1961c46bd99fc60a55a03ad",
    ),
}
DEEP_FILES = {
    "5b96af9c0354c9000b0aea36_VGG6_20181207_151757.weights.h5": (
        "weights",
        "rb",
        "7c240af3aea0337abd73305ef52e4f7c8121f321a7e9d659c62ea41d75a20b02",
    ),
    "5b99b2c6aec3c500103a14de_VGG6_20181207_182618.weights.h5": (
        "weights",
        "sl",
        "9b3a3507b8a8a45b65e9b90398e147d6ba63e4c2692b0de4e7530be62b91b5ae",
    ),
    "5be0ae7958830a0018821794_VGG6_20190210_011644.weights.h5": (
        "weights",
        "kd",
        "5a1e9cc8bdd5d40401879b335648ba1d5485421a8ae4cfcff2de51a2d991b09e",
    ),
}
DEEP_ARCH = "5b96af9c0354c9000b0aea36_VGG6_20181207_151757.architecture.json"
DEEP_ARCH_SHA = "4adbc964f0ae9f7666f6c7bf00c9d74e50a3709388d2b6e95e859e55eedc1531"
BRAAI_EXAMPLES = {
    "714287740515015072.json": "f4192eaaa22f747af573886dfd5d4dd65ac60554502b7c79bef19f59de87c869",
    "893215910715010007.json": "0ef195d369cd4cb0f4d549bc4c535b784ef90b08f75f526c21fd8551dcad36a3",
}
CONFIG_KEYS = {
    "plan_id",
    "plan_sha256",
    "task",
    "model_id",
    "upstream_repository",
    "upstream_revision",
    "license",
    "dataset_manifest",
    "model_directory",
    "preprocessing_id",
    "image",
    "timeout_seconds",
    "threads",
    "batch_sizes",
    "warmup_calls",
    "measured_repeats",
    "diagnostic_threshold",
}


def _digest_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _copy_verified(source: Path, target: Path, expected: str) -> None:
    if sha256_file(source)[0] != expected:
        raise BaselineCLIError(
            "integrity_error", f"frozen upstream file hash mismatch: {source.name}", 4
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target)[0] != expected:
            raise BaselineCLIError("integrity_error", f"existing cache asset differs: {target}", 4)
        return
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix="." + target.name + ".",
            suffix=".prepare-tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with source.open("rb") as source_stream:
                shutil.copyfileobj(source_stream, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary = temporary_path
        if sha256_file(temporary)[0] != expected:
            raise BaselineCLIError(
                "integrity_error", f"copied asset hash mismatch: {target.name}", 4
            )
        try:
            os.link(temporary, target)
        except FileExistsError:
            if sha256_file(target)[0] != expected:
                raise BaselineCLIError(
                    "integrity_error", f"concurrent cache asset differs: {target.name}", 4
                )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _checkout(root: Path, name: str, repository: str, revision: str) -> Path:
    cache = root / "data/cache/baselines/upstream"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    if target.exists():
        try:
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=target, text=True
            ).strip()
            dirty = subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=target, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise BaselineCLIError(
                "integrity_error", f"invalid existing upstream checkout: {name}", 4
            ) from error
        if head != revision:
            raise BaselineCLIError(
                "integrity_error", f"upstream cache revision mismatch: {name}", 4
            )
        if dirty:
            raise BaselineCLIError(
                "integrity_error", f"upstream cache checkout is dirty: {name}", 4
            )
        return target
    command = ["git", "clone", "--filter=blob:none", "--no-checkout", repository, str(target)]
    subprocess.run(command, check=True, cwd=root)
    subprocess.run(["git", "fetch", "--depth=1", "origin", revision], check=True, cwd=target)
    subprocess.run(["git", "checkout", "--detach", revision], check=True, cwd=target)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=target, text=True).strip()
    if actual != revision:
        raise BaselineCLIError("integrity_error", f"upstream checkout did not reach {revision}", 4)
    return target


def _write_braai_manifest(root: Path, asset_dir: Path, revision: str) -> Path:
    from indoria.baselines.preprocessing import braai_alert

    records = []
    excluded = []
    for filename, expected in BRAAI_EXAMPLES.items():
        path = asset_dir / "examples" / filename
        if not path.exists():
            excluded.append(
                {
                    "filename": filename,
                    "sha256": expected,
                    "source_url": f"https://github.com/dmitryduev/braai/blob/{revision}/nb/{filename}",
                    "exclusion": "candidate programid=2 (private-time ZTF alert); not loaded or executed",
                }
            )
            continue
        if sha256_file(path)[0] != expected:
            raise BaselineCLIError("integrity_error", f"BRAAI example hash mismatch: {filename}", 4)
        alert = braai_alert(path)
        programid = alert.get("candidate", {}).get("programid")
        if programid != 1:
            raise BaselineCLIError(
                "integrity_error", f"BRAAI example is not a public-time alert: {filename}", 4
            )
        records.append(
            {
                "input_id": Path(filename).stem,
                "path": path.relative_to(root).as_posix(),
                "sha256": expected,
                "size_bytes": path.stat().st_size,
                "kind": "upstream_ztf_public_alert_example",
                "label": None,
                "label_source": None,
                "source": {
                    "description": "ZTF public-time alert bundled as a BRAAI upstream inference example; candidate.rb is not ground truth",
                    "url": f"https://github.com/dmitryduev/braai/blob/{revision}/nb/{filename}",
                    "upstream_repository": "https://github.com/dmitryduev/braai",
                    "upstream_revision": revision,
                    "terms": "Public-time ZTF alert content; no per-file license found. Local use only; not redistributed.",
                },
            }
        )
    manifest = {
        "schema_version": 1,
        "manifest_type": "baseline_inputs",
        "task": "braai_rb",
        "dataset_id": "braai-upstream-inference-examples-v1",
        "description": "Two frozen BRAAI notebook alert examples; used for inference compatibility only, not evaluation labels.",
        "labels_status": "unlabeled",
        "terms": "Public ZTF alert examples retained locally only. No performance labels or redistribution rights are asserted.",
        "records": records,
    }
    destination = asset_dir / "examples-inputs.json"
    atomic_json(destination, manifest)
    atomic_json(
        asset_dir / "rights-exclusions.json", {"schema_version": 1, "excluded_examples": excluded}
    )
    return destination


def prepare(root: Path, model: str, *, allow_download: bool, build: bool = True) -> dict:
    if not allow_download:
        raise BaselineCLIError(
            "configuration_error", "prepare requires explicit --allow-download", 2
        )
    if model == "braai":
        revision = BRAAI_REV
        source = _checkout(root, "braai", "https://github.com/dmitryduev/braai.git", revision)
        asset_dir = root / "data/raw/baselines/braai"
        for filename, (_role, _branch, expected) in BRAAI_FILES.items():
            _copy_verified(source / "models" / filename, asset_dir / "models" / filename, expected)
        # The repository MIT license is retained with the copied notebook reference.
        license_path = source / "LICENSE"
        _copy_verified(
            license_path,
            asset_dir / "UPSTREAM-MIT-LICENSE.txt",
            sha256_file(license_path)[0],
        )
        _copy_verified(
            source / "nb/braai_run.ipynb",
            asset_dir / "source/braai_run.ipynb",
            sha256_file(source / "nb/braai_run.ipynb")[0],
        )
        for filename, expected in BRAAI_EXAMPLES.items():
            source_path = source / "nb" / filename
            if sha256_file(source_path)[0] != expected:
                raise BaselineCLIError(
                    "integrity_error", f"BRAAI example hash mismatch: {filename}", 4
                )
            alert = json.loads(source_path.read_text())
            if alert.get("candidate", {}).get("programid") == 1:
                _copy_verified(source_path, asset_dir / "examples" / filename, expected)
            else:
                # Preserve no private-time alert bytes in the local baseline workspace.
                (asset_dir / "examples" / filename).unlink(missing_ok=True)
        _write_braai_manifest(root, asset_dir, revision)
        image = "indoria-survey/braai-m7:phase01"
        image_id = build_image(root, "braai", image, network=True) if build else None
        return {
            "model": model,
            "revision": revision,
            "asset_directory": str(asset_dir),
            "image": image,
            "image_id": image_id,
        }
    if model == "deepstreaks":
        revision = DEEP_REV
        source = _checkout(
            root, "deepstreaks", "https://github.com/dmitryduev/DeepStreaks.git", revision
        )
        asset_dir = root / "data/raw/baselines/deepstreaks"
        models = asset_dir / "models"
        _copy_verified(source / "service/models" / DEEP_ARCH, models / DEEP_ARCH, DEEP_ARCH_SHA)
        for filename, (_role, _branch, expected) in DEEP_FILES.items():
            _copy_verified(source / "service/models" / filename, models / filename, expected)
        license_path = source / "LICENSE"
        _copy_verified(
            license_path,
            asset_dir / "UPSTREAM-MIT-LICENSE.txt",
            sha256_file(license_path)[0],
        )
        _copy_verified(
            source / "service/code/eval.py",
            asset_dir / "source/eval.py",
            sha256_file(source / "service/code/eval.py")[0],
        )
        image = "indoria-survey/deepstreaks-vgg6:phase01"
        image_id = build_image(root, "deepstreaks", image, network=True) if build else None
        return {
            "model": model,
            "revision": revision,
            "asset_directory": str(asset_dir),
            "image": image,
            "image_id": image_id,
        }
    if model == "tails":
        return assess_tails(root)
    raise BaselineCLIError("configuration_error", f"unknown model: {model}", 2)


def _model_artifacts(root: Path, config: dict) -> list[dict]:
    model_root = contained_path(root, config["model_directory"])
    artifacts = []
    if config["task"] == "braai_rb":
        for filename, (role, branch, expected) in BRAAI_FILES.items():
            path = model_root / filename
            if sha256_file(path)[0] != expected:
                raise BaselineCLIError(
                    "integrity_error", f"BRAAI model file hash mismatch: {filename}", 4
                )
            artifacts.append(
                {
                    "role": role,
                    "branch": branch,
                    "path": path.relative_to(root).as_posix(),
                    "sha256": expected,
                    "size_bytes": path.stat().st_size,
                }
            )
    else:
        arch = model_root / DEEP_ARCH
        if sha256_file(arch)[0] != DEEP_ARCH_SHA:
            raise BaselineCLIError(
                "integrity_error", "DeepStreaks VGG6 architecture hash mismatch", 4
            )
        artifacts.append(
            {
                "role": "architecture",
                "branch": None,
                "path": arch.relative_to(root).as_posix(),
                "sha256": DEEP_ARCH_SHA,
                "size_bytes": arch.stat().st_size,
            }
        )
        for filename, (role, branch, expected) in DEEP_FILES.items():
            path = model_root / filename
            if sha256_file(path)[0] != expected:
                raise BaselineCLIError(
                    "integrity_error", f"DeepStreaks {branch} VGG6 weight hash mismatch", 4
                )
            artifacts.append(
                {
                    "role": role,
                    "branch": branch,
                    "path": path.relative_to(root).as_posix(),
                    "sha256": expected,
                    "size_bytes": path.stat().st_size,
                }
            )
    return artifacts


def _all_upstream_artifacts(root: Path, config: dict, model_artifacts: list[dict]) -> list[dict]:
    license_path = root / config["model_directory"].split("/models")[0] / "UPSTREAM-MIT-LICENSE.txt"
    if not license_path.is_file():
        raise BaselineCLIError("integrity_error", "upstream MIT license ledger is missing", 4)
    result = [
        {
            "path": item["path"],
            "sha256": item["sha256"],
            "size_bytes": item["size_bytes"],
            "role": item["role"],
            "branch": item["branch"],
            "license": "MIT repository license; no separate model-weight grant found; not redistributed",
        }
        for item in model_artifacts
    ]
    result.append(
        {
            "path": license_path.relative_to(root).as_posix(),
            "sha256": sha256_file(license_path)[0],
            "size_bytes": license_path.stat().st_size,
            "role": "source",
            "branch": None,
            "license": "MIT license text from frozen upstream repository",
        }
    )
    source_dir = license_path.parent / "source"
    for path in sorted(source_dir.glob("*")):
        if path.is_file():
            result.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path)[0],
                    "size_bytes": path.stat().st_size,
                    "role": "source",
                    "branch": None,
                    "license": "MIT upstream source reference; not imported into core runtime",
                }
            )
    if config["task"] == "braai_rb":
        for item in json.loads((root / config["dataset_manifest"]).read_text())["records"]:
            result.append(
                {
                    "path": item["path"],
                    "sha256": item["sha256"],
                    "size_bytes": item["size_bytes"],
                    "role": "example",
                    "branch": None,
                    "license": item["source"]["terms"],
                }
            )
    return result


def _config(root: Path, path: Path) -> tuple[dict, Path, dict]:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root.resolve(strict=True))
        value = tomllib.loads(resolved.read_text())
    except (OSError, ValueError, tomllib.TOMLDecodeError) as error:
        raise BaselineCLIError(
            "configuration_error", "invalid or missing baseline config", 2
        ) from error
    if set(value) != CONFIG_KEYS:
        raise BaselineCLIError(
            "configuration_error", "baseline config has unknown or missing fields", 2
        )
    if value["plan_id"] != PLAN_ID or value["plan_sha256"] != PLAN_SHA256:
        raise BaselineCLIError("configuration_error", "baseline config plan identity mismatch", 2)
    expected = {
        "braai_rb": (
            BRAAI_REV,
            "https://github.com/dmitryduev/braai",
            "braai-d6-m7-old-normalization-v1",
        ),
        "deepstreaks_branches": (
            DEEP_REV,
            "https://github.com/dmitryduev/DeepStreaks",
            "deepstreaks-vgg6-grayscale-bilinear-144-v1",
        ),
    }
    if value["task"] not in expected:
        raise BaselineCLIError("configuration_error", "unsupported baseline task", 2)
    revision, repository, prep = expected[value["task"]]
    if (
        value["upstream_revision"] != revision
        or value["upstream_repository"] != repository
        or value["preprocessing_id"] != prep
    ):
        raise BaselineCLIError(
            "configuration_error", "baseline config conflicts with frozen upstream identity", 2
        )
    if (
        value["batch_sizes"] != [1, 32]
        or value["warmup_calls"] != 1
        or value["measured_repeats"] != 10
    ):
        raise BaselineCLIError(
            "configuration_error", "timing protocol differs from Phase 01 PlanDoc", 2
        )
    if type(value["threads"]) is not int or not 1 <= value["threads"] <= 16:
        raise BaselineCLIError("configuration_error", "invalid CPU thread count", 2)
    if type(value["timeout_seconds"]) is not int or not 1 <= value["timeout_seconds"] <= 21600:
        raise BaselineCLIError("configuration_error", "invalid baseline deadline", 2)
    if value["diagnostic_threshold"] != 0.5:
        raise BaselineCLIError("configuration_error", "diagnostic threshold is frozen at 0.5", 2)
    dataset_path = contained_path(root, value["dataset_manifest"])
    model_dir = contained_path(root, value["model_directory"])
    if not model_dir.is_dir():
        raise BaselineCLIError(
            "integrity_error", "model assets are missing; run prepare explicitly", 4
        )
    dataset = validate_dataset_manifest(json.loads(dataset_path.read_text()))
    if dataset["task"] != value["task"]:
        raise BaselineCLIError("schema_error", "dataset task does not match config", 5)
    for record in dataset["records"]:
        record_path = contained_path(root, record["path"])
        if sha256_file(record_path) != (record["sha256"], record["size_bytes"]):
            raise BaselineCLIError(
                "integrity_error", f"input hash mismatch: {record['input_id']}", 4
            )
    return value, resolved, dataset


def _make_request(
    root: Path, config: dict, dataset: dict, artifacts: list[dict], run_id: str
) -> dict:
    dataset_inputs = [
        {
            "input_id": item["input_id"],
            "path": item["path"],
            "sha256": item["sha256"],
            "size_bytes": item["size_bytes"],
            "kind": item["kind"],
            "label": item["label"],
            "label_source": item["label_source"],
        }
        for item in dataset["records"]
    ]
    request = {
        "schema_version": 1,
        "task_id": run_id,
        "batch_id": "all-inputs",
        "task": config["task"],
        "inputs": dataset_inputs,
        "model": {
            "model_id": config["model_id"],
            "upstream_revision": config["upstream_revision"],
            "artifacts": artifacts,
        },
        "preprocessing": {
            "preprocessing_id": config["preprocessing_id"],
            "config": {
                "threshold": config["diagnostic_threshold"],
                "threshold_operator": ">",
                "science_template_difference_order": ["science", "template", "difference"]
                if config["task"] == "braai_rb"
                else None,
                "resize": [144, 144] if config["task"] == "deepstreaks_branches" else [63, 63],
            },
        },
        "runtime": {
            "image": config["image"],
            "threads": config["threads"],
            "batch_size": 32,
        },
        "output_path": "predictions.jsonl",
        "plan": {"plan_id": PLAN_ID, "plan_sha256": PLAN_SHA256},
    }
    return validate_request(request)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(item, sort_keys=True, allow_nan=False) + "\n" for item in records)
    )


def _output_records(root: Path, run_dir: Path) -> list[dict]:
    mime = {
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".txt": "text/plain",
    }
    result = []
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            result.append(
                file_record(
                    root,
                    path,
                    kind=path.stem,
                    media_type=mime.get(path.suffix, "application/octet-stream"),
                )
            )
    return result


def _failed_manifest(manifest: dict, run_dir: Path, root: Path, error: Exception) -> None:
    code = error.code if isinstance(error, BaselineCLIError) else "baseline_execution_failed"
    manifest["status"] = "failed"
    manifest["finished_at_utc"] = utcnow()
    manifest["outputs"] = _output_records(root, run_dir)
    manifest["errors"] = [{"code": code, "message": str(error)[:1000]}]
    with suppress(Exception):
        write_manifest(run_dir / "manifest.json", manifest)


def run_baseline(root: Path, config_path: Path, run_id: str | None = None) -> dict:
    config, resolved_config_path, dataset = _config(root, config_path)
    artifacts = _model_artifacts(root, config)
    upstream_artifacts = _all_upstream_artifacts(root, config, artifacts)
    generated_id = run_id or (
        datetime.now(UTC).strftime("phase01-%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )
    if (
        not generated_id
        or not generated_id[0].isalnum()
        or len(generated_id) > 80
        or not all(char.isalnum() or char in "_-" for char in generated_id)
    ):
        raise BaselineCLIError("configuration_error", "invalid run ID", 2)
    run_relative = Path("runs/baselines") / generated_id
    run_dir = root / run_relative
    if run_dir.exists():
        raise BaselineCLIError("integrity_error", "baseline run directory already exists", 4)
    run_dir.mkdir(parents=True)
    started = utcnow()
    raw_config = config
    normalized_config = {key: value for key, value in raw_config.items()}
    normalized_config_hash = _digest_json(normalized_config)
    expected_image_id = None
    engine = "unknown"
    manifest = {
        "schema_version": 1,
        "manifest_type": "baseline_run",
        "run_id": generated_id,
        "status": "running",
        "task": config["task"],
        "command": "run",
        "plan": {"plan_id": PLAN_ID, "plan_sha256": PLAN_SHA256},
        "created_at_utc": started,
        "finished_at_utc": None,
        "config": {
            "path": resolved_config_path.relative_to(root).as_posix(),
            "sha256": sha256_file(resolved_config_path)[0],
            "normalized_sha256": normalized_config_hash,
        },
        "code": source_identity(root),
        "upstream": {
            "repository": config["upstream_repository"],
            "revision": config["upstream_revision"],
            "license": config["license"],
            "artifacts": upstream_artifacts,
        },
        "environment": {
            "python": sys.version,
            "platform": sys.platform,
            "architecture": os.uname().machine,
            "indoria_version": "0.1.0",
            "core_dependency_versions": {
                "httpx": "pending",
                "astropy": "pending",
                "numpy": "pending",
            },
            "uv_lock_sha256": sha256_file(root / "uv.lock")[0],
            "oci_engine": "pending",
            "oci_image_id": "pending",
            "model_runtime": {
                "python": "pending",
                "platform": "pending",
                "architecture": "pending",
                "dependencies": {"status": "pending"},
                "threads": config["threads"],
                "device": "cpu",
                "requirements_lock_sha256": sha256_file(
                    root
                    / f"baselines/{'braai' if config['task'] == 'braai_rb' else 'deepstreaks'}/requirements.lock"
                )[0],
            },
        },
        "inputs": [
            {
                "input_id": item["input_id"],
                "path": item["path"],
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
                "kind": item["kind"],
                "label": item["label"],
                "label_source": item["label_source"],
                "source": item["source"],
            }
            for item in dataset["records"]
        ],
        "outputs": [],
        "errors": [],
    }
    with WriterLock(root):
        atomic_json(
            run_dir / "config.json",
            {"original_config": raw_config, "normalized_config": normalized_config},
        )
        atomic_json(run_dir / "inputs.json", dataset)
        request = _make_request(root, config, dataset, artifacts, generated_id)
        atomic_json(run_dir / "request.json", request)
        atomic_json(run_dir / "logs.json", {"command": None, "stdout": "", "stderr": ""})
        manifest["outputs"] = _output_records(root, run_dir)
        write_manifest(run_dir / "manifest.json", manifest)
        try:
            engine = oci_engine()
            expected_image_id = image_identity(engine, config["image"])
            predictions, evidence, actual_image_id = run_request(
                root,
                run_dir,
                run_dir / "request.json",
                image=config["image"],
                timeout_seconds=config["timeout_seconds"],
            )
            if actual_image_id != expected_image_id:
                raise BaselineCLIError(
                    "integrity_error", "OCI image identity changed during run", 4
                )
            container_env_path = run_dir / "container-environment.json"
            if not container_env_path.is_file():
                raise BaselineCLIError(
                    "schema_error", "isolated runner omitted environment identity", 5
                )
            container_env = json.loads(container_env_path.read_text())
            manifest["environment"] = host_environment(
                root,
                engine=engine,
                image_id=actual_image_id,
                model_environment=container_env,
            )
            manifest["environment"]["python"] = sys.version
            manifest["environment"]["platform"] = platform_string()
            manifest["environment"]["architecture"] = os.uname().machine
            atomic_json(run_dir / "environment.json", manifest["environment"])
            _write_jsonl(run_dir / "predictions.jsonl", predictions)
            benchmark_path = run_dir / "benchmark.json"
            if not benchmark_path.is_file():
                raise BaselineCLIError(
                    "schema_error", "isolated runner omitted benchmark record", 5
                )
            metrics = {}
            by_input = {item["input_id"]: item for item in manifest["inputs"]}
            if config["task"] == "deepstreaks_branches":
                for branch in ("rb", "sl", "kd"):
                    rows = []
                    for prediction in predictions:
                        if prediction["branch"] == branch:
                            source = by_input[prediction["input_id"]]
                            rows.append(
                                {
                                    "input_id": prediction["input_id"],
                                    "label": source["label"],
                                    "predicted": prediction["decision"]["positive"],
                                }
                            )
                    metrics[branch] = binary_metrics(rows)
            else:
                metrics["real_score"] = binary_metrics(
                    [
                        {"input_id": item["input_id"], "label": item["label"], "predicted": None}
                        for item in manifest["inputs"]
                    ]
                )
            atomic_json(
                run_dir / "summary.json",
                {
                    "schema_version": 1,
                    "task": config["task"],
                    "dataset_id": dataset["dataset_id"],
                    "labels_status": dataset["labels_status"],
                    "unique_input_count": len(dataset["records"]),
                    "prediction_count": len(predictions),
                    "metrics": metrics,
                    "scientific_claim": "no labeled accuracy claim; results are inference compatibility/engineering evidence",
                },
            )
            safe_evidence = {
                "command": [
                    "oci-runner",
                    "--network=none",
                    "--read-only-workspace",
                    "--writable-run-output-only",
                    config["image"],
                    "/workspace/" + (run_relative / "request.json").as_posix(),
                    "/output/predictions.jsonl",
                ],
                "returncode": evidence["returncode"],
                "stdout": evidence["stdout"],
                "stderr": evidence["stderr"],
                "image_id": actual_image_id,
                "network": "none",
            }
            atomic_json(run_dir / "logs.json", safe_evidence)
            manifest["environment"]["oci_engine"] = Path(engine).name
            manifest["status"] = "success"
            manifest["finished_at_utc"] = utcnow()
            manifest["outputs"] = _output_records(root, run_dir)
            write_manifest(run_dir / "manifest.json", manifest)
            return {
                "run_id": generated_id,
                "manifest": (run_relative / "manifest.json").as_posix(),
                "status": "success",
            }
        except KeyboardInterrupt:
            _failed_manifest(
                manifest,
                run_dir,
                root,
                BaselineCLIError("interrupted", "baseline run interrupted", 130),
            )
            raise
        except Exception as error:
            if isinstance(error, BaselineProcessError):
                error = BaselineCLIError("baseline_execution_failed", str(error), 5)
            _failed_manifest(manifest, run_dir, root, error)
            raise


def platform_string() -> str:
    import platform

    return platform.platform()


def _clone_tails(root: Path) -> Path:
    return _checkout(root, "tails", "https://github.com/dmitryduev/tails.git", TAILS_REV)


def assess_tails(root: Path) -> dict:
    """Bounded feasibility record; does not install TF or access private services."""
    source = _clone_tails(root)
    probe_url = "https://storage.googleapis.com/tails-models/tails-20210107/tails"
    try:
        response = subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "20",
                "--range",
                "0-0",
                "-o",
                os.devnull,
                "-w",
                "%{http_code} %{size_download}",
                probe_url,
            ],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        probe = {
            "returncode": response.returncode,
            "result": response.stdout.strip(),
            "error": response.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        probe = {"returncode": None, "result": "unavailable", "error": str(error)}
    setup = (source / "setup.py").read_text(errors="replace")
    readme = (source / "readme.md").read_text(errors="replace")
    license_path = source / "LICENSE"
    test_sources = [
        path.relative_to(source).as_posix()
        for path in source.glob("**/*")
        if path.is_file()
        and path.suffix == ".py"
        and "test" in path.name.lower()
        and "__pycache__" not in path.parts
    ]
    record = {
        "schema_version": 1,
        "model": "tails",
        "revision": TAILS_REV,
        "source_license": "MIT",
        "source_license_sha256": sha256_file(license_path)[0],
        "source_url": f"https://github.com/dmitryduev/tails/tree/{TAILS_REV}",
        "setup_runtime_evidence": [
            line.strip()
            for line in setup.splitlines()
            if any(
                term in line.lower() for term in ("tensorflow", "numpy", "efficientnet", "swarp")
            )
        ],
        "external_runtime_requirements": [
            line.strip() for line in readme.splitlines() if "swarp" in line.lower()
        ],
        "checkpoint_uri": "gs://tails-models/tails-20210107/tails",
        "checkpoint_probe": probe,
        "matching_public_example_inputs": [],
        "known_upstream_example": {
            "source_path": "tests/test_run_tails.py",
            "product_id": "ztf_20191014495961_000570_zr_c05_o_q3",
            "labels_status": "single known-object demonstration, not a blind or labeled benchmark set",
            "expected_example_behavior": {"score_gt": 0.9, "position_tolerance_pixels": 5},
            "input_bytes_acquired": False,
        },
        "test_source_paths": test_sources[:30],
        "result": "deferred_nonblocking_missing_frozen_checkpoint_and_public_input_rights_or_access_not_established",
        "inference_attempted": False,
        "reason": "Known-object test names a ZTF product but no usable public input/checkpoint identity and terms were verified in the bounded feasibility probe; no credentials or moving archive search are used.",
    }
    target = root / "data/raw/baselines/tails/feasibility.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, record)
    return record


def _parser() -> argparse.ArgumentParser:
    parser = Parser(prog="baselines.py")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    prep = sub.add_parser("prepare")
    prep.add_argument("--model", required=True, choices=("braai", "deepstreaks", "tails"))
    prep.add_argument("--allow-download", action="store_true")
    prep.add_argument("--no-build", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--run-id")
    verify = sub.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        root = args.workspace.resolve(strict=True)
        if args.command == "prepare":
            result = prepare(
                root, args.model, allow_download=args.allow_download, build=not args.no_build
            )
        elif args.command == "run":
            config_path = Path(args.config)
            if not config_path.is_absolute():
                config_path = root / config_path
            result = run_baseline(root, config_path, args.run_id)
        else:
            manifest_path = Path(args.manifest)
            if not manifest_path.is_absolute():
                manifest_path = root / manifest_path
            verified = verify_manifest(manifest_path, root)
            result = {
                "status": "verified",
                "run_id": verified["run_id"],
                "task": verified["task"],
                "outputs": len(verified["outputs"]),
            }
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0
    except KeyboardInterrupt:
        sys.stderr.write(json.dumps({"status": "interrupted", "error": "interrupted"}) + "\n")
        return 130
    except BaselineCLIError as error:
        sys.stderr.write(
            json.dumps({"status": "failed", "error": error.code, "message": str(error)}) + "\n"
        )
        return error.exit_code
    except (
        OSError,
        ValueError,
        json.JSONDecodeError,
        BaselineProcessError,
        subprocess.CalledProcessError,
    ) as error:
        code = "integrity_error" if isinstance(error, ValueError) else "baseline_execution_failed"
        sys.stderr.write(
            json.dumps({"status": "failed", "error": code, "message": str(error)[:1000]}) + "\n"
        )
        return 4 if code == "integrity_error" else 5
    except Exception as error:  # noqa: BLE001 - normalize unexpected failures at the CLI boundary
        sys.stderr.write(
            json.dumps(
                {"status": "failed", "error": "internal_error", "message": str(error)[:1000]}
            )
            + "\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
