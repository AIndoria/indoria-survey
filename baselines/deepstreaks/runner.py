import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf
from adapter import prepare as adapter_prepare
from keras.models import model_from_json
from upstream_reference import prepare as reference_prepare


def digest(path):
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def peak_memory_bytes():
    for path in (
        Path("/sys/fs/cgroup/memory.peak"),
        Path("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
    ):
        try:
            value = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
        if value > 0:
            return value, "cgroup_high_water"
    return None, "unavailable"


def timed_batches(model, arrays, batch_size):
    batch = np.stack([arrays[index % len(arrays)] for index in range(batch_size)])
    model.predict(batch, batch_size=batch_size, verbose=0)
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        values = model.predict(batch, batch_size=batch_size, verbose=0)
        _ = float(np.sum(values))
        samples.append(time.perf_counter() - start)
    ordered = sorted(samples)
    total = sum(samples)
    return {
        "warmup_calls": 1,
        "measured_calls": 10,
        "latency_seconds": samples,
        "median_seconds": ordered[4],
        "p95_seconds": ordered[9],
        "images_per_second": (batch_size * 10 / total) if total else None,
        "unique_inputs": len(arrays),
        "cycled_for_throughput": batch_size > len(arrays),
    }


def main() -> None:
    container_started = time.perf_counter()
    if len(sys.argv) != 3:
        raise SystemExit("usage: runner.py REQUEST.json OUTPUT.jsonl")
    request_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    request = json.loads(request_path.read_text())
    if request.get("task") != "deepstreaks_branches":
        raise ValueError("DeepStreaks runner received wrong task")
    threads = int(request["runtime"]["threads"])
    import keras.backend as K

    session = tf.Session(
        config=tf.ConfigProto(
            intra_op_parallelism_threads=threads,
            inter_op_parallelism_threads=1,
            device_count={"GPU": 0},
        )
    )
    K.set_session(session)
    root = Path("/workspace")
    inputs = request["inputs"]
    tensors = []
    reference_tensors = []
    preprocess_seconds = []
    for item in inputs:
        path = root / item["path"]
        if digest(path) != (item["sha256"], item["size_bytes"]):
            raise ValueError(f"input changed: {item['input_id']}")
        start = time.perf_counter()
        adapter_tensor = adapter_prepare(path)
        reference_tensor = reference_prepare(path)
        preprocess_seconds.append(time.perf_counter() - start)
        if adapter_tensor.shape != (144, 144, 1) or reference_tensor.shape != adapter_tensor.shape:
            raise ValueError("invalid DeepStreaks tensor shape")
        if not np.isfinite(adapter_tensor).all() or not np.isfinite(reference_tensor).all():
            raise ValueError("nonfinite DeepStreaks tensor")
        tensors.append(adapter_tensor)
        reference_tensors.append(reference_tensor)

    output_records = []
    benchmarks = {}
    tensor_differences = []
    score_differences = []
    for artifact in request["model"]["artifacts"]:
        if artifact["role"] != "weights":
            continue
        branch = artifact["branch"]
        weights = root / artifact["path"]
        architecture = next(
            root / candidate["path"]
            for candidate in request["model"]["artifacts"]
            if candidate["role"] == "architecture"
        )
        model_started = time.perf_counter()
        model = model_from_json(architecture.read_text())
        model.load_weights(str(weights))
        model_load_seconds = time.perf_counter() - model_started
        per_input_inference = []
        for item, adapter_tensor, reference_tensor in zip(inputs, tensors, reference_tensors):
            start = time.perf_counter()
            adapter_score = float(
                model.predict(np.expand_dims(adapter_tensor, 0), verbose=0).reshape(-1)[0]
            )
            reference_score = float(
                model.predict(np.expand_dims(reference_tensor, 0), verbose=0).reshape(-1)[0]
            )
            elapsed = time.perf_counter() - start
            per_input_inference.append(elapsed)
            tensor_diff = float(np.max(np.abs(adapter_tensor - reference_tensor)))
            score_diff = abs(adapter_score - reference_score)
            tensor_differences.append(tensor_diff)
            score_differences.append(score_diff)
            if tensor_diff > 1e-12 or score_diff > 1e-6:
                raise ValueError(f"{branch} adapter/reference mismatch")
            output_records.append(
                {
                    "schema_version": 1,
                    "task_id": request["task_id"],
                    "batch_id": request["batch_id"],
                    "task": "deepstreaks_branches",
                    "input_id": item["input_id"],
                    "input_sha256": item["sha256"],
                    "model_id": request["model"]["model_id"],
                    "upstream_revision": request["model"]["upstream_revision"],
                    "branch": branch,
                    "output": {
                        "scores": {"score": adapter_score},
                        "localization": None,
                        "raw": {
                            "adapter_score": adapter_score,
                            "upstream_reference_score": reference_score,
                            "preprocessing_max_abs_difference": tensor_diff,
                            "score_difference": score_diff,
                        },
                    },
                    "decision": {
                        "threshold": 0.5,
                        "operator": ">",
                        "positive": adapter_score > 0.5,
                        "semantics": {
                            "rb": "streak-like; includes cosmic rays and satellites",
                            "sl": "short rather than long streak",
                            "kd": "keep rather than ditch",
                        }[branch],
                    },
                    "duration_seconds": per_input_inference[-1],
                    "error": None,
                }
            )
        benchmarks[branch] = {
            "model_load_seconds": model_load_seconds,
            "batch_sizes": {str(size): timed_batches(model, tensors, size) for size in (1, 32)},
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as stream:
        for record in output_records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    peak_bytes, peak_status = peak_memory_bytes()
    output_path.with_name("benchmark.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "preprocessing_seconds": preprocess_seconds,
                "preprocessing_max_abs_difference": max(tensor_differences, default=0.0),
                "score_max_abs_difference": max(score_differences, default=0.0),
                "threads": threads,
                "branches": benchmarks,
                "container_elapsed_seconds": time.perf_counter() - container_started,
                "peak_memory_bytes": peak_bytes,
                "peak_memory_status": peak_status,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    packages = {}
    freeze = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--all"], universal_newlines=True
    )
    for line in freeze.splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            packages[name.lower()] = version
    output_path.with_name("container-environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "dependencies": dict(sorted(packages.items())),
                "threads": threads,
                "device": "cpu",
                "requirements_lock_sha256": digest(Path("/opt/deepstreaks/requirements.lock"))[0],
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    session.close()


if __name__ == "__main__":
    main()
