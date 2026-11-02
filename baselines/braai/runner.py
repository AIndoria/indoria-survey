from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf
from adapter import triplet as adapter_triplet
from tensorflow.keras.models import model_from_json
from upstream_reference import make_triplet as reference_triplet


def digest(path: Path) -> tuple[str, int]:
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


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: runner.py REQUEST.json OUTPUT.jsonl")
    request_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    request = json.loads(request_path.read_text())
    if request.get("task") != "braai_rb":
        raise ValueError("BRAAI runner received wrong task")
    threads = int(request["runtime"]["threads"])
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    root = Path("/workspace")
    arch = root / request["model"]["artifacts"][0]["path"]
    weights = root / request["model"]["artifacts"][1]["path"]
    started = time.perf_counter()
    model = model_from_json(arch.read_text())
    model.load_weights(weights)
    model_load_seconds = time.perf_counter() - started
    source_inputs = []
    prepared = []
    reference = []
    preprocessing_seconds = []
    for item in request["inputs"]:
        path = root / item["path"]
        if digest(path) != (item["sha256"], item["size_bytes"]):
            raise ValueError(f"input changed: {item['input_id']}")
        start = time.perf_counter()
        a = adapter_triplet(path)
        b = reference_triplet(path)
        preprocessing_seconds.append(time.perf_counter() - start)
        if a.shape != (63, 63, 3) or b.shape != a.shape:
            raise ValueError("invalid BRAAI tensors")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("nonfinite BRAAI tensor")
        prepared.append(a)
        reference.append(b)
        source_inputs.append(item)

    scores = []
    max_differences = []
    inference_seconds = []
    if not (len(prepared) == len(reference) == len(source_inputs)):
        raise ValueError("BRAAI input/preprocessing coverage mismatch")
    for index in range(len(prepared)):
        a, b = prepared[index], reference[index]
        infer_started = time.perf_counter()
        adapter_score = float(model.predict(np.expand_dims(a, 0), verbose=0).reshape(-1)[0])
        reference_score = float(model.predict(np.expand_dims(b, 0), verbose=0).reshape(-1)[0])
        inference_seconds.append(time.perf_counter() - infer_started)
        max_differences.append(float(np.max(np.abs(a - b))))
        if abs(adapter_score - reference_score) > 1e-6:
            raise ValueError("adapter and frozen upstream reference scores differ by >1e-6")
        scores.append((adapter_score, reference_score))

    benchmarks = {}
    for batch_size in (1, 32):
        batch = np.stack([prepared[i % len(prepared)] for i in range(batch_size)])
        model.predict(batch, verbose=0)  # one warm-up for this batch size
        samples = []
        for _ in range(10):
            start = time.perf_counter()
            result = model.predict(batch, verbose=0)
            _ = float(np.sum(result))
            samples.append(time.perf_counter() - start)
        total = sum(samples)
        ordered = sorted(samples)
        benchmarks[str(batch_size)] = {
            "warmup_calls": 1,
            "measured_calls": 10,
            "latency_seconds": samples,
            "median_seconds": (ordered[4] + ordered[5]) / 2,
            "p95_seconds": ordered[9],
            "images_per_second": (batch_size * 10 / total) if total else None,
            "unique_inputs": len(prepared),
            "cycled_for_throughput": batch_size > len(prepared),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as stream:
        for index, item in enumerate(source_inputs):
            a, b = scores[index]
            max_diff = max_differences[index]
            record = {
                "schema_version": 1,
                "task_id": request["task_id"],
                "batch_id": request["batch_id"],
                "task": "braai_rb",
                "input_id": item["input_id"],
                "input_sha256": item["sha256"],
                "model_id": request["model"]["model_id"],
                "upstream_revision": request["model"]["upstream_revision"],
                "branch": None,
                "output": {
                    "scores": {"real_score": a},
                    "localization": None,
                    "raw": {
                        "adapter_score": a,
                        "upstream_reference_score": b,
                        "preprocessing_max_abs_difference": max_diff,
                    },
                },
                "decision": None,
                "duration_seconds": preprocessing_seconds[index] + inference_seconds[index],
                "error": None,
            }
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    peak_bytes, peak_status = peak_memory_bytes()
    output_path.with_name("benchmark.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_load_seconds": model_load_seconds,
                "preprocessing_seconds": preprocessing_seconds,
                "inference_comparison": {
                    "max_abs_tensor_difference": max(max_differences, default=0.0),
                    "max_abs_score_difference": max(abs(a - b) for a, b in scores),
                },
                "threads": threads,
                "batch_sizes": benchmarks,
                "container_elapsed_seconds": time.perf_counter() - started,
                "peak_memory_bytes": peak_bytes,
                "peak_memory_status": peak_status,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    packages = {
        distribution.metadata.get("Name", "unknown").lower(): distribution.version
        for distribution in importlib.metadata.distributions()
    }
    output_path.with_name("container-environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "dependencies": dict(sorted(packages.items())),
                "threads": threads,
                "device": "cpu",
                "requirements_lock_sha256": digest(Path("/opt/braai/requirements.lock"))[0],
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
