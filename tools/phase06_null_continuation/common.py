from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Historical study identity (continuation manifests). Never silently accepted for the replay.
SCIENCE_COMMIT = "0ea4af1889f091ff00e6256c6fb8566fc8723163"
# Corrected wrap-safe replay identity: the frozen science commit the replay binds to.
REPLAY_SCIENCE_COMMIT = "70c1f50d83ca1ca09f2ca09717b8054426e044e8"
REPLAY_SCHEMA = "phase06-package0-null-feasibility-corrected-replay-manifest-v1"
CONTINUATION_SCHEMA = "phase06-package0-null-feasibility-continuation-manifest-v1"
NULL_REASON = "parallel_continuation_v1_reported_in_resource_ledger"
TERMINAL_STATUSES_NOT_TERMINAL = {"unexecuted", "running", "started", "stopped_incomplete"}
GRID_JOB_SECONDS = 1200.0
GIB = 1024**3

PRESERVED_INDICES = (1, 2, 3, 4)
RETRY_INDEX = 5
A_RANGE = range(5, 37)
B_RANGE = range(37, 45)
WORKERS = 6


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def atomic_json_file(path: Path, value: Any) -> str:
    return atomic_write_bytes(path, json.dumps(value, sort_keys=True, indent=2).encode() + b"\n")


@dataclass
class Frozen:
    """Handles to the frozen science callables (injectable for tests)."""

    read_manifest: Callable[..., Any]
    open_dynamics_assets: Callable[..., Any]
    roster: Callable[[], Any]
    noise_a_matrix: Any
    noise_b_matrix: Any
    study_cgroup_path: Callable[[], Path]
    sampler_cls: Any
    run_execution: Callable[..., Any]
    classify: Callable[[dict], str]
    atomic_json: Callable[..., str]
    atomic_gzip_json: Callable[..., str]
    json_bytes: Callable[[Any], bytes]
    json_safe: Callable[[Any], Any]
    final_disposition: Callable[..., dict]
    verify_frozen_inputs: Callable[[], dict]
    constants: dict
    canonical_sha256: Callable[[Any], str] | None = None


def assert_indoria_from(code_repo: Path) -> Path:
    import indoria

    resolved = Path(indoria.__file__).resolve()
    expected = (Path(code_repo).resolve() / "src").resolve()
    if expected not in resolved.parents:
        raise RuntimeError(f"indoria_not_imported_from_manifest_code_repo:{resolved}")
    return resolved


def load_frozen(code_repo: Path) -> Frozen:
    """Import the frozen science explicitly from ``code_repo/src`` and assert its location."""

    src = str(Path(code_repo).resolve(strict=True) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    assert_indoria_from(code_repo)
    study = importlib.import_module("indoria.phase06.null_feasibility_study")
    truth = importlib.import_module("indoria.phase06.null_feasibility_truth")
    assets = importlib.import_module("indoria.phase06.ephemeris")
    contracts = importlib.import_module("indoria.phase06.contracts")
    return Frozen(
        read_manifest=study._read_manifest,
        open_dynamics_assets=assets.open_dynamics_assets,
        roster=study._roster,
        noise_a_matrix=truth.NOISE_A_INTEGER_MATRIX,
        noise_b_matrix=truth.NOISE_B_INTEGER_MATRIX,
        study_cgroup_path=study._study_cgroup_path,
        sampler_cls=study._StudyResourceSampler,
        run_execution=study._run_execution,
        classify=study._classify,
        atomic_json=study._atomic_json,
        atomic_gzip_json=study._atomic_gzip_json,
        json_bytes=study._json_bytes,
        json_safe=study._json_safe,
        final_disposition=study._final_disposition,
        verify_frozen_inputs=truth.verify_frozen_inputs,
        canonical_sha256=contracts.canonical_sha256,
        constants={
            "STUDY_SHA256": study.STUDY_SHA256,
            "RESOURCE_PROPOSAL_SHA256": study.RESOURCE_PROPOSAL_SHA256,
            "APPROVAL_RECORD_SHA256": study.APPROVAL_RECORD_SHA256,
            "PARENT_PLANDOC_SHA256": study.PARENT_PLANDOC_SHA256,
            "PHYSICAL_SPEC_SHA256": study.PHYSICAL_SPEC_SHA256,
            "PRIMARY_GRID_SHA256": study.PRIMARY_GRID_SHA256,
            "NOISE_A_SHA256": study.NOISE_A_SHA256,
            "NOISE_B_SHA256": study.NOISE_B_SHA256,
            "STUDY_STATE_ALLOWANCE": 3_604_480,
        },
    )
