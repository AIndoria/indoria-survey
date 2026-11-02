from __future__ import annotations

import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

HASH = re.compile(r"^[0-9a-f]{64}$")
IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
TASKS = {"braai_rb", "deepstreaks_branches", "tails_localization"}
REQUEST_KEYS = {
    "schema_version",
    "task_id",
    "batch_id",
    "task",
    "inputs",
    "model",
    "preprocessing",
    "runtime",
    "output_path",
    "plan",
}
INPUT_KEYS = {"input_id", "path", "sha256", "size_bytes", "label", "label_source", "kind"}
MODEL_KEYS = {"model_id", "upstream_revision", "artifacts"}
MODEL_ARTIFACT_KEYS = {"role", "path", "sha256", "size_bytes", "branch"}
PREDICTION_KEYS = {
    "schema_version",
    "task_id",
    "batch_id",
    "task",
    "input_id",
    "input_sha256",
    "model_id",
    "upstream_revision",
    "branch",
    "output",
    "decision",
    "duration_seconds",
    "error",
}
PREDICTION_OUTPUT_KEYS = {"scores", "localization", "raw"}
PLAN_KEYS = {"plan_id", "plan_sha256"}
PREPROCESS_KEYS = {"preprocessing_id", "config"}
RUNTIME_KEYS = {"image", "threads", "batch_size"}
DATASET_KEYS = {
    "schema_version",
    "manifest_type",
    "task",
    "dataset_id",
    "description",
    "labels_status",
    "terms",
    "records",
}
DATASET_RECORD_KEYS = {
    "input_id",
    "path",
    "sha256",
    "size_bytes",
    "kind",
    "label",
    "label_source",
    "source",
}
SOURCE_KEYS = {"description", "url", "upstream_repository", "upstream_revision", "terms"}
FIXTURE_KEYS = {
    "schema_version",
    "manifest_type",
    "fixture_id",
    "plan_id",
    "plan_sha256",
    "seed",
    "generator",
    "generated_files",
    "attribution",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_hash(value: object) -> bool:
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def is_revision(value: object) -> bool:
    return (
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", value) is not None
    )


def relative_path(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(part not in {"", ".", ".."} for part in path.parts)


def contained_path(root: Path, value: str, *, must_exist: bool = True) -> Path:
    require(relative_path(value), "path must be a safe relative POSIX path")
    base = root.resolve(strict=True)
    candidate = root / Path(*PurePosixPath(value).parts)
    resolved = candidate.resolve(strict=must_exist)
    require(resolved != base and resolved.is_relative_to(base), "path escapes workspace")
    return resolved


def _valid_model(model: Any, task: str) -> None:
    require(isinstance(model, dict) and set(model) == MODEL_KEYS, "invalid model fields")
    require(
        isinstance(model["model_id"], str) and IDENT.fullmatch(model["model_id"]),
        "invalid model id",
    )
    require(is_revision(model["upstream_revision"]), "invalid upstream revision")
    artifacts = model["artifacts"]
    require(isinstance(artifacts, list), "model artifacts must be a list")
    branches = {"rb", "sl", "kd"} if task == "deepstreaks_branches" else {None}
    allowed_artifact_branches = branches | {None}
    required_count = 4 if task == "deepstreaks_branches" else 2
    require(len(artifacts) == required_count, "wrong model artifact count")
    seen: set[tuple[str, str | None]] = set()
    for artifact in artifacts:
        require(
            isinstance(artifact, dict) and set(artifact) == MODEL_ARTIFACT_KEYS,
            "invalid model artifact fields",
        )
        require(artifact["role"] in {"architecture", "weights"}, "invalid model artifact role")
        require(
            relative_path(artifact["path"]) and is_hash(artifact["sha256"]),
            "invalid model artifact path/hash",
        )
        require(
            type(artifact["size_bytes"]) is int and artifact["size_bytes"] > 0,
            "invalid model artifact size",
        )
        require(artifact["branch"] in allowed_artifact_branches, "invalid model artifact branch")
        seen.add((artifact["role"], artifact["branch"]))
    require(("architecture", None) in seen, "model architecture artifact missing")
    if task == "deepstreaks_branches":
        require(all(("weights", b) in seen for b in branches), "branch weights missing")
    else:
        require(("weights", None) in seen, "model weights artifact missing")


def validate_request(value: Any) -> dict[str, Any]:
    require(isinstance(value, dict) and set(value) == REQUEST_KEYS, "invalid request fields")
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 1,
        "unsupported request version",
    )
    require(
        isinstance(value["task_id"], str) and IDENT.fullmatch(value["task_id"]), "invalid task id"
    )
    require(
        isinstance(value["batch_id"], str) and IDENT.fullmatch(value["batch_id"]),
        "invalid batch id",
    )
    require(value["task"] in TASKS, "unsupported task")
    require(isinstance(value["inputs"], list) and value["inputs"], "inputs must be nonempty")
    seen: set[str] = set()
    for item in value["inputs"]:
        require(isinstance(item, dict) and set(item) == INPUT_KEYS, "invalid input fields")
        require(
            isinstance(item["input_id"], str) and IDENT.fullmatch(item["input_id"]),
            "invalid input id",
        )
        require(item["input_id"] not in seen, "duplicate input id")
        seen.add(item["input_id"])
        require(relative_path(item["path"]) and is_hash(item["sha256"]), "invalid input path/hash")
        require(type(item["size_bytes"]) is int and item["size_bytes"] > 0, "invalid input size")
        require(item["label"] is None or item["label"] in {0, 1}, "invalid binary label")
        require(
            item["label_source"] is None or isinstance(item["label_source"], str),
            "invalid label source",
        )
        require(
            (item["label"] is None) == (item["label_source"] is None),
            "label provenance must be paired",
        )
        require(isinstance(item["kind"], str) and item["kind"], "input kind is required")
    _valid_model(value["model"], value["task"])
    prep = value["preprocessing"]
    require(isinstance(prep, dict) and set(prep) == PREPROCESS_KEYS, "invalid preprocessing fields")
    require(
        isinstance(prep["preprocessing_id"], str) and IDENT.fullmatch(prep["preprocessing_id"]),
        "invalid preprocessing id",
    )
    require(isinstance(prep["config"], dict), "preprocessing config must be an object")
    runtime = value["runtime"]
    require(isinstance(runtime, dict) and set(runtime) == RUNTIME_KEYS, "invalid runtime fields")
    require(
        isinstance(runtime["image"], str) and runtime["image"], "runtime image identity required"
    )
    require(
        type(runtime["threads"]) is int and 1 <= runtime["threads"] <= 64, "invalid thread count"
    )
    require(
        type(runtime["batch_size"]) is int and 1 <= runtime["batch_size"] <= 512,
        "invalid batch size",
    )
    require(relative_path(value["output_path"]), "invalid output path")
    require(
        isinstance(value["plan"], dict) and set(value["plan"]) == PLAN_KEYS, "invalid plan fields"
    )
    require(
        value["plan"]["plan_id"] == "phase-01" and is_hash(value["plan"]["plan_sha256"]),
        "invalid plan identity",
    )
    return value


def validate_prediction(value: Any) -> dict[str, Any]:
    require(isinstance(value, dict) and set(value) == PREDICTION_KEYS, "invalid prediction fields")
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 1,
        "unsupported prediction version",
    )
    require(
        isinstance(value["task_id"], str) and IDENT.fullmatch(value["task_id"]),
        "invalid prediction task id",
    )
    require(
        isinstance(value["batch_id"], str) and IDENT.fullmatch(value["batch_id"]),
        "invalid prediction batch id",
    )
    require(
        value["task"] in TASKS and isinstance(value["input_id"], str),
        "invalid prediction task/input",
    )
    require(
        is_hash(value["input_sha256"]) and isinstance(value["model_id"], str),
        "invalid prediction identity",
    )
    require(is_revision(value["upstream_revision"]), "invalid prediction revision")
    require(
        value["branch"] is None or value["branch"] in {"rb", "sl", "kd"},
        "invalid prediction branch",
    )
    output = value["output"]
    require(
        isinstance(output, dict) and set(output) == PREDICTION_OUTPUT_KEYS,
        "invalid task output fields",
    )
    require(
        isinstance(output["scores"], dict) and isinstance(output["raw"], dict),
        "scores/raw must be objects",
    )
    for score in output["scores"].values():
        require(type(score) in {int, float} and math.isfinite(score), "nonfinite score")
    loc = output["localization"]
    require(
        loc is None
        or (
            isinstance(loc, list) and all(type(x) in {int, float} and math.isfinite(x) for x in loc)
        ),
        "invalid localization",
    )
    if value["task"] == "braai_rb":
        require(
            value["branch"] is None and set(output["scores"]) == {"real_score"},
            "invalid BRAAI output semantics",
        )
        require(value["decision"] is None, "BRAAI score has no shared branch decision")
    elif value["task"] == "deepstreaks_branches":
        require(value["branch"] in {"rb", "sl", "kd"}, "DeepStreaks prediction needs a branch")
        require(set(output["scores"]) == {"score"}, "invalid DeepStreaks score semantics")
        decision = value["decision"]
        require(
            isinstance(decision, dict)
            and set(decision) == {"threshold", "operator", "positive", "semantics"}
            and type(decision["threshold"]) in {int, float}
            and decision["threshold"] == 0.5
            and decision["operator"] == ">"
            and type(decision["positive"]) is bool
            and decision["positive"] == (output["scores"]["score"] > 0.5)
            and isinstance(decision["semantics"], str)
            and decision["semantics"],
            "invalid DeepStreaks diagnostic decision",
        )
    else:
        require(value["task"] == "tails_localization", "invalid prediction task")
        require(isinstance(value["decision"], dict), "Tails localization decision is required")
    require(
        type(value["duration_seconds"]) in {int, float} and value["duration_seconds"] >= 0,
        "invalid duration",
    )
    require(value["error"] is None or isinstance(value["error"], dict), "invalid error")
    return value


def validate_dataset_manifest(value: Any) -> dict[str, Any]:
    require(
        isinstance(value, dict) and set(value) == DATASET_KEYS, "invalid dataset manifest fields"
    )
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 1,
        "unsupported dataset manifest version",
    )
    require(value["manifest_type"] == "baseline_inputs", "invalid dataset manifest type")
    require(value["task"] in TASKS, "invalid dataset task")
    require(
        isinstance(value["dataset_id"], str) and IDENT.fullmatch(value["dataset_id"]),
        "invalid dataset ID",
    )
    require(
        isinstance(value["description"], str) and value["description"],
        "dataset description required",
    )
    require(value["labels_status"] in {"labeled", "unlabeled"}, "invalid dataset label status")
    require(isinstance(value["terms"], str) and value["terms"], "dataset terms required")
    records = value["records"]
    require(isinstance(records, list) and records, "dataset records must be nonempty")
    ids = set()
    for record in records:
        require(
            isinstance(record, dict) and set(record) == DATASET_RECORD_KEYS,
            "invalid dataset record fields",
        )
        require(
            isinstance(record["input_id"], str) and IDENT.fullmatch(record["input_id"]),
            "invalid dataset input ID",
        )
        require(record["input_id"] not in ids, "duplicate dataset input ID")
        ids.add(record["input_id"])
        require(
            relative_path(record["path"]) and is_hash(record["sha256"]),
            "invalid dataset input path/hash",
        )
        require(
            type(record["size_bytes"]) is int and record["size_bytes"] > 0,
            "invalid dataset input size",
        )
        require(isinstance(record["kind"], str) and record["kind"], "dataset input kind required")
        require(
            record["label"] is None or type(record["label"]) is int and record["label"] in {0, 1},
            "invalid dataset label",
        )
        require(
            record["label_source"] is None or isinstance(record["label_source"], str),
            "invalid label provenance",
        )
        require(
            (record["label"] is None) == (record["label_source"] is None),
            "label and label provenance must be paired",
        )
        require(
            isinstance(record["source"], dict) and set(record["source"]) == SOURCE_KEYS,
            "invalid dataset source fields",
        )
        source = record["source"]
        require(
            isinstance(source["description"], str) and source["description"],
            "input source description required",
        )
        require(source["url"] is None or isinstance(source["url"], str), "invalid source URL")
        require(
            isinstance(source["upstream_repository"], str) and source["upstream_repository"],
            "upstream source repository required",
        )
        require(is_revision(source["upstream_revision"]), "invalid upstream source revision")
        require(isinstance(source["terms"], str) and source["terms"], "input source terms required")
    if value["labels_status"] == "labeled":
        require(
            all(record["label"] in {0, 1} for record in records),
            "labeled dataset contains missing labels",
        )
    else:
        require(all(record["label"] is None for record in records), "unlabeled dataset has a label")
    return value


def validate_fixture_manifest(value: Any) -> dict[str, Any]:
    require(
        isinstance(value, dict) and set(value) == FIXTURE_KEYS, "invalid baseline fixture fields"
    )
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 1,
        "unsupported fixture version",
    )
    require(value["manifest_type"] == "baseline_fixture", "invalid baseline fixture type")
    require(
        value["fixture_id"] == "phase01-synthetic-controls-v1", "unsupported baseline fixture ID"
    )
    require(
        value["plan_id"] == "phase-01" and is_hash(value["plan_sha256"]),
        "invalid fixture plan identity",
    )
    require(type(value["seed"]) is int and value["seed"] == 20261102, "invalid fixture seed")
    require(value["generator"] == "tools/build_baseline_fixtures.py", "unknown fixture generator")
    files = value["generated_files"]
    required = {
        "data/fixtures/baselines/braai-synthetic-alert.json",
        "data/fixtures/baselines/deepstreaks/blank.png",
        "data/fixtures/baselines/deepstreaks/seeded-noise.png",
        "data/fixtures/baselines/deepstreaks/short-line.png",
        "data/fixtures/baselines/deepstreaks/long-line.png",
    }
    require(isinstance(files, dict) and set(files) == required, "invalid baseline fixture file set")
    for path, record in files.items():
        require(relative_path(path), "unsafe baseline fixture path")
        require(
            isinstance(record, dict) and set(record) == {"sha256", "size_bytes"},
            "invalid fixture file record",
        )
        require(is_hash(record["sha256"]), "invalid fixture file hash")
        require(
            type(record["size_bytes"]) is int and record["size_bytes"] > 0,
            "invalid fixture file size",
        )
    require(
        isinstance(value["attribution"], str) and value["attribution"],
        "fixture attribution required",
    )
    return value
