from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from indoria import __version__ as CORE_VERSION
from indoria.config import digest_json
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

from .schemas import (
    contained_path,
    is_hash,
    is_revision,
    relative_path,
    validate_dataset_manifest,
    validate_prediction,
    validate_request,
)

MANIFEST_FIELDS = {
    "schema_version",
    "manifest_type",
    "run_id",
    "status",
    "task",
    "command",
    "plan",
    "created_at_utc",
    "finished_at_utc",
    "config",
    "code",
    "upstream",
    "environment",
    "inputs",
    "outputs",
    "errors",
}
OUTPUT_FIELDS = {"path", "sha256", "size_bytes", "kind", "media_type"}
INPUT_FIELDS = {
    "input_id",
    "path",
    "sha256",
    "size_bytes",
    "kind",
    "label",
    "label_source",
    "source",
}
UPSTREAM_FIELDS = {"repository", "revision", "license", "artifacts"}
UPSTREAM_ARTIFACT_FIELDS = {"path", "sha256", "size_bytes", "role", "branch", "license"}
CODE_FIELDS = {"repository", "head", "dirty", "source_hashes", "source_digest"}
CONFIG_FIELDS = {"path", "sha256", "normalized_sha256"}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def utcnow() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _time(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0


def source_identity(root: Path) -> dict:
    included = [
        *(root / "src/indoria").glob("**/*.py"),
        *(root / "configs").glob("**/*.toml"),
        *(root / "baselines").glob("**/*"),
        *(root / "tools").glob("**/*.py"),
        *(root / "tests").glob("**/*.py"),
        root / "pyproject.toml",
        root / "uv.lock",
        root / ".gitignore",
        root / "README.md",
        root / "docs/baselines.md",
        root / "docs/baseline-asset-rights.md",
    ]
    hashes = {
        path.relative_to(root).as_posix(): sha256_file(path)[0]
        for path in sorted(included)
        if path.is_file()
    }
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        head = None
        dirty = None
    return {
        "repository": "AIndoria/indoria-survey",
        "head": head,
        "dirty": dirty,
        "source_hashes": hashes,
        "source_digest": digest_json(hashes),
    }


def host_environment(root: Path, *, engine: str, image_id: str, model_environment: dict) -> dict:
    dependencies = {}
    for name in ("httpx", "astropy", "numpy"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    lock = root / "uv.lock"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "indoria_version": CORE_VERSION,
        "core_dependency_versions": dependencies,
        "uv_lock_sha256": sha256_file(lock)[0] if lock.is_file() else None,
        "oci_engine": Path(engine).name,
        "oci_image_id": image_id,
        "model_runtime": model_environment,
    }


def file_record(root: Path, path: Path, *, kind: str, media_type: str) -> dict:
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve(strict=True))
    digest, size = sha256_file(resolved)
    return {
        "path": resolved.relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": kind,
        "media_type": media_type,
    }


def _validate_record(record: Any, keys: set[str], label: str) -> dict:
    if not isinstance(record, dict) or set(record) != keys:
        raise ValueError(f"invalid {label} fields")
    return record


def validate_manifest(value: Any, *, require_success: bool = True) -> dict:
    m = _validate_record(value, MANIFEST_FIELDS, "baseline manifest")
    if type(m["schema_version"]) is not int or m["schema_version"] != 1:
        raise ValueError("unsupported baseline manifest version")
    if m["manifest_type"] != "baseline_run" or m["task"] not in {
        "braai_rb",
        "deepstreaks_branches",
        "tails_localization",
    }:
        raise ValueError("invalid baseline manifest type/task")
    if not isinstance(m["run_id"], str) or not RUN_RE.fullmatch(m["run_id"]):
        raise ValueError("invalid baseline run ID")
    if m["status"] not in {"running", "success", "failed"}:
        raise ValueError("invalid baseline status")
    if require_success and m["status"] != "success":
        raise ValueError("baseline run is not successful")
    if m["command"] != "run":
        raise ValueError("invalid baseline command")
    if not _time(m["created_at_utc"]):
        raise ValueError("invalid baseline creation time")
    if m["status"] == "running" and m["finished_at_utc"] is not None:
        raise ValueError("running manifest has completion time")
    if m["status"] in {"success", "failed"} and not _time(m["finished_at_utc"]):
        raise ValueError("completed manifest lacks completion time")
    plan = _validate_record(m["plan"], {"plan_id", "plan_sha256"}, "plan identity")
    if plan["plan_id"] != "phase-01" or not is_hash(plan["plan_sha256"]):
        raise ValueError("invalid plan identity")
    config = _validate_record(m["config"], CONFIG_FIELDS, "config identity")
    if (
        not relative_path(config["path"])
        or not is_hash(config["sha256"])
        or not is_hash(config["normalized_sha256"])
    ):
        raise ValueError("invalid config identity")
    code = _validate_record(m["code"], CODE_FIELDS, "code identity")
    if code["head"] is not None and (
        not isinstance(code["head"], str) or not re.fullmatch(r"[0-9a-f]{40,64}", code["head"])
    ):
        raise ValueError("invalid Git HEAD")
    if code["dirty"] is not None and type(code["dirty"]) is not bool:
        raise ValueError("invalid Git dirty flag")
    if not isinstance(code["source_hashes"], dict) or not code["source_hashes"]:
        raise ValueError("missing source inventory")
    if any(not relative_path(k) or not is_hash(v) for k, v in code["source_hashes"].items()):
        raise ValueError("invalid source inventory")
    if digest_json(code["source_hashes"]) != code["source_digest"]:
        raise ValueError("source inventory digest mismatch")
    upstream = _validate_record(m["upstream"], UPSTREAM_FIELDS, "upstream identity")
    if not isinstance(upstream["repository"], str) or not upstream["repository"]:
        raise ValueError("invalid upstream repository")
    if not is_revision(upstream["revision"]):
        raise ValueError("invalid upstream revision")
    if not isinstance(upstream["license"], str) or not upstream["license"]:
        raise ValueError("invalid upstream license")
    if not isinstance(upstream["artifacts"], list) or not upstream["artifacts"]:
        raise ValueError("upstream artifacts missing")
    for artifact in upstream["artifacts"]:
        _validate_record(artifact, UPSTREAM_ARTIFACT_FIELDS, "upstream artifact")
        if not relative_path(artifact["path"]) or not is_hash(artifact["sha256"]):
            raise ValueError("invalid upstream artifact path/hash")
        if type(artifact["size_bytes"]) is not int or artifact["size_bytes"] <= 0:
            raise ValueError("invalid upstream artifact size")
        if artifact["role"] not in {"architecture", "weights", "source", "example"}:
            raise ValueError("invalid upstream artifact role")
        if artifact["branch"] not in {None, "rb", "sl", "kd"}:
            raise ValueError("invalid upstream artifact branch")
        if not isinstance(artifact["license"], str) or not artifact["license"]:
            raise ValueError("upstream artifact terms are not recorded")
    env = m["environment"]
    env_keys = {
        "python",
        "platform",
        "architecture",
        "indoria_version",
        "core_dependency_versions",
        "uv_lock_sha256",
        "oci_engine",
        "oci_image_id",
        "model_runtime",
    }
    _validate_record(env, env_keys, "environment")
    for key in (
        "python",
        "platform",
        "architecture",
        "indoria_version",
        "oci_engine",
        "oci_image_id",
    ):
        if not isinstance(env[key], str) or not env[key]:
            raise ValueError(f"invalid environment {key}")
    if not is_hash(env["uv_lock_sha256"]):
        raise ValueError("invalid uv.lock identity")
    if (
        not isinstance(env["core_dependency_versions"], dict)
        or not env["core_dependency_versions"].get("numpy")
        or not env["core_dependency_versions"].get("astropy")
    ):
        raise ValueError("incomplete core dependency identity")
    if (
        not isinstance(env["model_runtime"], dict)
        or not env["model_runtime"].get("python")
        or not env["model_runtime"].get("dependencies")
    ):
        raise ValueError("incomplete isolated model runtime identity")
    runtime = env["model_runtime"]
    if set(runtime) != {
        "python",
        "platform",
        "architecture",
        "dependencies",
        "threads",
        "device",
        "requirements_lock_sha256",
    }:
        raise ValueError("invalid isolated runtime fields")
    if not all(
        isinstance(runtime[key], str) and runtime[key]
        for key in ("python", "platform", "architecture", "device")
    ):
        raise ValueError("invalid isolated runtime identity")
    if type(runtime["threads"]) is not int or not 1 <= runtime["threads"] <= 64:
        raise ValueError("invalid isolated runtime thread count")
    if not isinstance(runtime["dependencies"], dict) or not runtime["dependencies"]:
        raise ValueError("isolated dependency inventory is empty")
    if any(
        not isinstance(name, str) or not name or not isinstance(version, str) or not version
        for name, version in runtime["dependencies"].items()
    ):
        raise ValueError("invalid isolated dependency inventory")
    if not is_hash(runtime["requirements_lock_sha256"]):
        raise ValueError("invalid isolated requirements lock identity")
    runtime_lock_path = (
        f"baselines/{'braai' if m['task'] == 'braai_rb' else 'deepstreaks'}/requirements.lock"
    )
    if code["source_hashes"].get(runtime_lock_path) != runtime["requirements_lock_sha256"]:
        raise ValueError("isolated runtime lock is not linked to the source inventory")
    if not isinstance(m["inputs"], list) or not m["inputs"]:
        raise ValueError("manifest inputs missing")
    ids = set()
    for item in m["inputs"]:
        _validate_record(item, INPUT_FIELDS, "input")
        if not isinstance(item["input_id"], str) or item["input_id"] in ids:
            raise ValueError("invalid/duplicate input ID")
        ids.add(item["input_id"])
        if not relative_path(item["path"]) or not is_hash(item["sha256"]):
            raise ValueError("invalid input path/hash")
        if type(item["size_bytes"]) is not int or item["size_bytes"] <= 0:
            raise ValueError("invalid input size")
        if not isinstance(item["kind"], str) or not item["kind"]:
            raise ValueError("invalid input kind")
        if item["label"] is not None and item["label"] not in (0, 1):
            raise ValueError("invalid input label")
        if (item["label"] is None) != (item["label_source"] is None):
            raise ValueError("incomplete label provenance")
        if not isinstance(item["source"], dict) or not item["source"].get("description"):
            raise ValueError("input source provenance missing")
    if not isinstance(m["outputs"], list) or (m["status"] != "running" and not m["outputs"]):
        raise ValueError("manifest outputs missing")
    output_paths: set[str] = set()
    for output in m["outputs"]:
        _validate_record(output, OUTPUT_FIELDS, "output")
        if (
            not relative_path(output["path"])
            or output["path"] == "manifest.json"
            or not is_hash(output["sha256"])
        ):
            raise ValueError("invalid output path/hash")
        if type(output["size_bytes"]) is not int or output["size_bytes"] < 0:
            raise ValueError("invalid output size")
        if not isinstance(output["kind"], str) or not isinstance(output["media_type"], str):
            raise TypeError("invalid output kind/media type")
        if output["path"] in output_paths:
            raise ValueError("duplicate output path")
        output_paths.add(output["path"])
    if m["status"] == "success" and not {
        "config.json",
        "environment.json",
        "inputs.json",
        "request.json",
        "predictions.jsonl",
        "benchmark.json",
        "summary.json",
        "logs.json",
    }.issubset({PurePosixPath(item).name for item in output_paths}):
        raise ValueError("baseline run missing required output records")
    if not isinstance(m["errors"], list) or (m["status"] == "success" and m["errors"]):
        raise ValueError("invalid baseline errors/status")
    for error in m["errors"]:
        if (
            not isinstance(error, dict)
            or set(error) != {"code", "message"}
            or not isinstance(error["code"], str)
            or not isinstance(error["message"], str)
        ):
            raise ValueError("invalid structured baseline error")
    return m


def verify_manifest(path: Path, root: Path) -> dict:
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve(strict=True))
    value = json.loads(resolved.read_text())
    m = validate_manifest(value, require_success=True)
    run_relative = resolved.parent.relative_to(root.resolve()).as_posix()
    for record in m["outputs"]:
        if not record["path"].startswith(run_relative + "/"):
            raise ValueError("baseline output is outside its run directory")
        output = contained_path(root, record["path"])
        if sha256_file(output) != (record["sha256"], record["size_bytes"]):
            raise ValueError(f"baseline output integrity mismatch: {record['path']}")
    for item in m["inputs"]:
        source = contained_path(root, item["path"])
        if sha256_file(source) != (item["sha256"], item["size_bytes"]):
            raise ValueError(f"baseline input integrity mismatch: {item['input_id']}")
    for artifact in m["upstream"]["artifacts"]:
        source = contained_path(root, artifact["path"])
        if sha256_file(source) != (artifact["sha256"], artifact["size_bytes"]):
            raise ValueError(f"upstream artifact integrity mismatch: {artifact['path']}")
    for relative, expected_hash in m["code"]["source_hashes"].items():
        source = contained_path(root, relative)
        if sha256_file(source)[0] != expected_hash:
            raise ValueError(f"source inventory integrity mismatch: {relative}")
    original_config = contained_path(root, m["config"]["path"])
    if sha256_file(original_config)[0] != m["config"]["sha256"]:
        raise ValueError("original baseline config hash mismatch")
    output_by_name = {PurePosixPath(item["path"]).name: item["path"] for item in m["outputs"]}
    if len(output_by_name) != len(m["outputs"]):
        raise ValueError("duplicate baseline output basename")

    def read_output(name: str) -> Any:
        return json.loads(contained_path(root, output_by_name[name]).read_text())

    config_record = read_output("config.json")
    if not isinstance(config_record, dict) or set(config_record) != {
        "original_config",
        "normalized_config",
    }:
        raise ValueError("invalid recorded baseline config")
    if digest_json(config_record["normalized_config"]) != m["config"]["normalized_sha256"]:
        raise ValueError("normalized baseline config digest mismatch")
    if config_record["normalized_config"] != config_record["original_config"]:
        raise ValueError("normalized/original baseline config differs unexpectedly")
    environment_record = read_output("environment.json")
    if environment_record != m["environment"]:
        raise ValueError("environment record differs from manifest")
    dataset = validate_dataset_manifest(read_output("inputs.json"))
    recorded_inputs = [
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
    ]
    if recorded_inputs != m["inputs"]:
        raise ValueError("input manifest and run manifest linkage differs")
    input_ids = {item["input_id"] for item in m["inputs"]}
    request = validate_request(read_output("request.json"))
    if (
        request["task_id"] != m["run_id"]
        or request["task"] != m["task"]
        or request["plan"] != m["plan"]
        or {item["input_id"] for item in request["inputs"]} != input_ids
    ):
        raise ValueError("request/input/plan linkage differs")
    manifest_artifacts = {
        (item["path"], item["sha256"], item["size_bytes"]) for item in m["upstream"]["artifacts"]
    }
    for item in request["model"]["artifacts"]:
        if (item["path"], item["sha256"], item["size_bytes"]) not in manifest_artifacts:
            raise ValueError("model request artifact is not linked from manifest")
    predictions_relative = output_by_name["predictions.jsonl"]
    predictions_path = contained_path(root, predictions_relative)
    predictions = [
        validate_prediction(json.loads(line))
        for line in predictions_path.read_text().splitlines()
        if line
    ]
    if any(item["input_id"] not in input_ids for item in predictions):
        raise ValueError("prediction references an unknown input")
    if m["task"] == "deepstreaks_branches":
        expected = {(input_id, branch) for input_id in input_ids for branch in ("rb", "sl", "kd")}
        actual = {(item["input_id"], item["branch"]) for item in predictions}
        if actual != expected:
            raise ValueError("prediction branch/input links are incomplete")
    elif {item["input_id"] for item in predictions} != input_ids:
        raise ValueError("prediction/input links are incomplete")
    summary = read_output("summary.json")
    metric_keys = {
        "labeled_count",
        "unlabeled_count",
        "confusion",
        "recall",
        "false_negative_rate",
        "false_positive_rate",
        "precision",
        "false_negative_ids",
        "false_positive_ids",
    }
    expected_metric_names = (
        {"rb", "sl", "kd"} if m["task"] == "deepstreaks_branches" else {"real_score"}
    )
    if (
        not isinstance(summary, dict)
        or set(summary)
        != {
            "schema_version",
            "task",
            "dataset_id",
            "labels_status",
            "unique_input_count",
            "prediction_count",
            "metrics",
            "scientific_claim",
        }
        or type(summary["schema_version"]) is not int
        or summary["schema_version"] != 1
        or summary["task"] != m["task"]
        or summary["dataset_id"] != dataset["dataset_id"]
        or summary["labels_status"] != dataset["labels_status"]
        or type(summary["unique_input_count"]) is not int
        or summary["unique_input_count"] != len(input_ids)
        or type(summary["prediction_count"]) is not int
        or summary["prediction_count"] != len(predictions)
        or not isinstance(summary["metrics"], dict)
        or set(summary["metrics"]) != expected_metric_names
        or not isinstance(summary["scientific_claim"], str)
        or not summary["scientific_claim"]
    ):
        raise ValueError("invalid baseline summary record")
    expected_unlabeled = sum(item["label"] is None for item in m["inputs"])
    expected_labeled = len(m["inputs"]) - expected_unlabeled
    for metrics in summary["metrics"].values():
        if not isinstance(metrics, dict) or set(metrics) != metric_keys:
            raise ValueError("invalid baseline metric fields")
        if (
            type(metrics["labeled_count"]) is not int
            or type(metrics["unlabeled_count"]) is not int
            or metrics["labeled_count"] != expected_labeled
            or metrics["unlabeled_count"] != expected_unlabeled
        ):
            raise ValueError("invalid baseline metric counts")
        confusion = metrics["confusion"]
        if confusion is not None:
            if (
                not isinstance(confusion, dict)
                or set(confusion) != {"tp", "fp", "tn", "fn"}
                or any(type(count) is not int or count < 0 for count in confusion.values())
                or sum(confusion.values()) != metrics["labeled_count"]
            ):
                raise ValueError("invalid baseline confusion matrix")
        elif metrics["labeled_count"] != 0:
            raise ValueError("labeled examples require a confusion matrix")
        for key in ("recall", "false_negative_rate", "false_positive_rate", "precision"):
            number = metrics[key]
            if number is not None and (
                type(number) not in {int, float}
                or not math.isfinite(number)
                or not 0 <= number <= 1
            ):
                raise ValueError("invalid baseline metric value")
        for key in ("false_negative_ids", "false_positive_ids"):
            ids = metrics[key]
            if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
                raise ValueError("invalid baseline error IDs")
        if confusion is not None and (
            len(metrics["false_negative_ids"]) != confusion["fn"]
            or len(metrics["false_positive_ids"]) != confusion["fp"]
        ):
            raise ValueError("baseline error IDs do not match confusion matrix")
    benchmark = read_output("benchmark.json")
    _validate_benchmark(benchmark, m["task"], len(input_ids))
    return m


def _validate_benchmark(value: Any, task: str, input_count: int) -> None:
    if (
        not isinstance(value, dict)
        or type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
    ):
        raise ValueError("invalid baseline benchmark schema")
    if type(value.get("threads")) is not int or not 1 <= value["threads"] <= 64:
        raise ValueError("invalid baseline benchmark thread count")

    def finite_nonnegative(item: Any) -> bool:
        return type(item) in {int, float} and math.isfinite(item) and item >= 0

    def validate_batch(batch: Any, expected_size: int) -> None:
        keys = {
            "warmup_calls",
            "measured_calls",
            "latency_seconds",
            "median_seconds",
            "p95_seconds",
            "images_per_second",
            "unique_inputs",
            "cycled_for_throughput",
        }
        if not isinstance(batch, dict) or set(batch) != keys:
            raise ValueError("invalid benchmark batch fields")
        if batch["warmup_calls"] != 1 or batch["measured_calls"] != 10:
            raise ValueError("benchmark repeat protocol mismatch")
        latency = batch["latency_seconds"]
        if (
            not isinstance(latency, list)
            or len(latency) != 10
            or not all(finite_nonnegative(item) for item in latency)
        ):
            raise ValueError("invalid benchmark latency samples")
        if not finite_nonnegative(batch["median_seconds"]) or not finite_nonnegative(
            batch["p95_seconds"]
        ):
            raise ValueError("invalid benchmark latency summary")
        if batch["images_per_second"] is not None and not finite_nonnegative(
            batch["images_per_second"]
        ):
            raise ValueError("invalid benchmark throughput")
        if (
            batch["unique_inputs"] != input_count
            or type(batch["cycled_for_throughput"]) is not bool
        ):
            raise ValueError("invalid benchmark input accounting")
        if batch["cycled_for_throughput"] != (expected_size > input_count):
            raise ValueError("benchmark cycling flag mismatch")

    if task == "braai_rb":
        if set(value) != {
            "schema_version",
            "model_load_seconds",
            "preprocessing_seconds",
            "inference_comparison",
            "threads",
            "batch_sizes",
            "container_elapsed_seconds",
            "peak_memory_bytes",
            "peak_memory_status",
        }:
            raise ValueError("invalid BRAAI benchmark fields")
        if not finite_nonnegative(value["model_load_seconds"]) or not finite_nonnegative(
            value["container_elapsed_seconds"]
        ):
            raise ValueError("invalid BRAAI benchmark durations")
        if value["peak_memory_bytes"] is not None and (
            type(value["peak_memory_bytes"]) is not int or value["peak_memory_bytes"] <= 0
        ):
            raise ValueError("invalid BRAAI peak memory measurement")
        if value["peak_memory_status"] not in {"cgroup_high_water", "unavailable"}:
            raise ValueError("invalid BRAAI peak memory status")
        if (
            not isinstance(value["preprocessing_seconds"], list)
            or len(value["preprocessing_seconds"]) != input_count
            or not all(finite_nonnegative(item) for item in value["preprocessing_seconds"])
        ):
            raise ValueError("invalid BRAAI preprocessing timing")
        comparison = value["inference_comparison"]
        if (
            not isinstance(comparison, dict)
            or set(comparison) != {"max_abs_tensor_difference", "max_abs_score_difference"}
            or not all(finite_nonnegative(item) for item in comparison.values())
        ):
            raise ValueError("invalid BRAAI reference comparison")
        batches = value["batch_sizes"]
        if not isinstance(batches, dict) or set(batches) != {"1", "32"}:
            raise ValueError("BRAAI benchmark batch sizes are incomplete")
        validate_batch(batches["1"], 1)
        validate_batch(batches["32"], 32)
        return
    if task == "deepstreaks_branches":
        if set(value) != {
            "schema_version",
            "preprocessing_seconds",
            "preprocessing_max_abs_difference",
            "score_max_abs_difference",
            "threads",
            "branches",
            "container_elapsed_seconds",
            "peak_memory_bytes",
            "peak_memory_status",
        }:
            raise ValueError("invalid DeepStreaks benchmark fields")
        if not finite_nonnegative(value["container_elapsed_seconds"]):
            raise ValueError("invalid DeepStreaks end-to-end duration")
        if value["peak_memory_bytes"] is not None and (
            type(value["peak_memory_bytes"]) is not int or value["peak_memory_bytes"] <= 0
        ):
            raise ValueError("invalid DeepStreaks peak memory measurement")
        if value["peak_memory_status"] not in {"cgroup_high_water", "unavailable"}:
            raise ValueError("invalid DeepStreaks peak memory status")
        if (
            not isinstance(value["preprocessing_seconds"], list)
            or len(value["preprocessing_seconds"]) != input_count
            or not all(finite_nonnegative(item) for item in value["preprocessing_seconds"])
        ):
            raise ValueError("invalid DeepStreaks preprocessing timing")
        if not finite_nonnegative(
            value["preprocessing_max_abs_difference"]
        ) or not finite_nonnegative(value["score_max_abs_difference"]):
            raise ValueError("invalid DeepStreaks reference comparison")
        branches = value["branches"]
        if not isinstance(branches, dict) or set(branches) != {"rb", "sl", "kd"}:
            raise ValueError("DeepStreaks benchmark branches are incomplete")
        for branch in branches.values():
            if (
                not isinstance(branch, dict)
                or set(branch) != {"model_load_seconds", "batch_sizes"}
                or not finite_nonnegative(branch["model_load_seconds"])
            ):
                raise ValueError("invalid DeepStreaks branch benchmark")
            batches = branch["batch_sizes"]
            if not isinstance(batches, dict) or set(batches) != {"1", "32"}:
                raise ValueError("DeepStreaks benchmark batch sizes are incomplete")
            validate_batch(batches["1"], 1)
            validate_batch(batches["32"], 32)
        return
    raise ValueError("benchmark verification is not implemented for this task")


def write_manifest(path: Path, value: dict) -> None:
    validate_manifest(value, require_success=False)
    atomic_json(path, value)
