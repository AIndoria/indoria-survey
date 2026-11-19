"""Frozen Package-0 truth-only null-feasibility campaign runner.

This runner is offline and synthetic only. It has no Candidate-A, archive, catalog, or pixel
acquisition inputs. The execution manifest is mandatory and binds the reviewed code/assets and
the exact 44-entry roster before any truth cell is evaluated.
"""

from __future__ import annotations

import argparse
import atexit
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time, TimeDelta

from indoria.phase06.contracts import canonical_sha256
from indoria.phase06.ephemeris import open_dynamics_assets
from indoria.phase06.geometry import (
    NULL_MODE_TAG,
    EnsembleBundle,
    NullMode,
    Rect,
    SlotPrediction,
    _permutation_supported,
    build_time_permutation_trials,
    effectiveness_table,
    ensemble_permutation_effective,
    per_mode_permutation_effective,
    select_stage1_null_mode,
)
from indoria.phase06.initial_modes import propagate_initial_modes
from indoria.phase06.mosaic_fixture import (
    _offset_from_origin,
    geometry_only_stage1_metadata,
)
from indoria.phase06.null_feasibility_truth import (
    NOISE_A_INTEGER_MATRIX,
    NOISE_A_SHA256,
    NOISE_B_CELLS,
    NOISE_B_INTEGER_MATRIX,
    NOISE_B_SHA256,
    PRIMARY_GRID_SHA256,
    REFERENCE_UTC,
    TruthCell,
    generate_truth,
    measured_astrometry,
    ordered_primary_grid,
    verify_frozen_inputs,
)
from indoria.phase06.physical import earth_hill_and_energy
from indoria.phase06.physical_ensemble import (
    OriginalEnsemble,
    original_family_slot_union,
    screen_original,
)
from indoria.phase06.resources import (
    CGROUP_V2_ROOT,
    PHASE06_MEMORY_MAX_BYTES,
    _cgroup_cpu_seconds,
    _cgroup_pids,
    _read_integer,
)

STUDY_SHA256 = "9f0c5456fd73386ddca0272dffac9c2e39c64719fe2d81aa288068b77c4d9973"
RESOURCE_PROPOSAL_SHA256 = "474811c438e241e3ba9e6bc4510bec12f2cc0e4b7803584309df6a70caf167ab"
PARENT_PLANDOC_SHA256 = "2c2244cac316da3336b76a8f58b8ef3d49e55ee9d6ff1c2d92b94fad4945912a"
PHYSICAL_SPEC_SHA256 = "cdcf6edbe5389095c434c5c430a6df4a931e57a85b0d70840c38e5119dd7a97f"
APPROVAL_RECORD_SHA256 = "77e1d29866402f42ce2dee835c06f201401269432a9ac26a7c8177510fc5cdb0"
STAGE1_LOCAL_MINUTES = (-30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
STAGE1_DAY_OFFSETS = ((-1, "2026-09-14"), (1, "2026-09-16"))
PSF_FWHM_ARCSEC = 2.5
MEASUREMENT_FLOOR_ARCSEC = 0.25
MAX_CPU_SECONDS = 8.0 * 3600.0
MAX_ELAPSED_SECONDS = 8.0 * 3600.0
MAX_GRID_JOB_SECONDS = 20.0 * 60.0
MAX_INCREMENTAL_DISK_BYTES = 16 * 1024**3
THREAD_ENVIRONMENT_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _study_process_tree_rss_bytes(cgroup_path: Path) -> int:
    """Read resident pages for every process in this cgroup without tree traversal."""
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    total_pages = 0
    for pid in _cgroup_pids(cgroup_path):
        try:
            fields = Path(f"/proc/{pid}/statm").read_text("ascii").split()
        except FileNotFoundError:
            # Processes can exit between reading cgroup.procs and statm.
            continue
        except OSError as error:
            raise RuntimeError("study_process_tree_rss_unreadable") from error
        if len(fields) < 2:
            raise RuntimeError("study_process_tree_rss_malformed")
        try:
            total_pages += int(fields[1])
        except ValueError as error:
            raise RuntimeError("study_process_tree_rss_malformed") from error
    return total_pages * page_bytes


def _study_cgroup_path() -> Path:
    """Resolve and verify this study process's enforced v2 resource cgroup."""
    try:
        row = next(
            value
            for value in Path("/proc/self/cgroup").read_text("ascii").splitlines()
            if value.startswith("0::")
        )
    except (OSError, StopIteration) as error:
        raise RuntimeError("study_unified_cgroup_v2_path_unavailable") from error
    relative = row.split("::", 1)[1].lstrip("/")
    path = CGROUP_V2_ROOT / relative
    if not path.is_dir():
        raise RuntimeError("study_cgroup_v2_path_missing")
    memory_max = _read_integer(path / "memory.max")
    swap_max = _read_integer(path / "memory.swap.max")
    quota, period = (int(value) for value in path.joinpath("cpu.max").read_text("ascii").split())
    if memory_max != PHASE06_MEMORY_MAX_BYTES or swap_max != 0:
        raise RuntimeError("study_cgroup_memory_or_swap_contract_not_enforced")
    if quota <= 0 or period <= 0 or quota > period:
        raise RuntimeError("study_cgroup_single_cpu_contract_not_enforced")
    return path


class _StudyResourceSampler:
    """Sample cgroup process-tree RSS and charged memory while attributing each cell."""

    def __init__(self, cgroup_path: Path, *, sample_interval_seconds: float = 0.05):
        self.cgroup_path = cgroup_path
        self.sample_interval_seconds = sample_interval_seconds
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._active: dict[str, Any] | None = None
        self._error: str | None = None
        self._last_sample_monotonic: float | None = None
        self._maximum_sample_spacing_ms = 0.0
        self.started_monotonic = time.monotonic()
        self._campaign = {
            "sampled_process_tree_rss_peak_bytes": 0,
            "cgroup_memory_peak_bytes": 0,
            "cgroup_swap_current_peak_bytes": 0,
            "cgroup_cpu_seconds_start": _cgroup_cpu_seconds(cgroup_path),
            "cgroup_cpu_seconds_last": 0.0,
            "sample_interval_ms": sample_interval_seconds * 1000.0,
        }
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="phase06-study-resource-sampler",
            daemon=True,
        )

    def start(self) -> None:
        self._sample_once()
        self._thread.start()

    def _sample_once(self) -> None:
        sample_monotonic = time.monotonic()
        try:
            rss = _study_process_tree_rss_bytes(self.cgroup_path)
            memory_peak = _read_integer(self.cgroup_path / "memory.peak")
            swap_current = _read_integer(self.cgroup_path / "memory.swap.current")
            cpu_seconds = _cgroup_cpu_seconds(self.cgroup_path)
        except Exception as error:  # noqa: BLE001 - resource evidence failure is fail-closed
            with self._lock:
                self._error = f"{type(error).__name__}:{error}"
            return
        with self._lock:
            if self._last_sample_monotonic is not None:
                self._maximum_sample_spacing_ms = max(
                    self._maximum_sample_spacing_ms,
                    (sample_monotonic - self._last_sample_monotonic) * 1000.0,
                )
            self._last_sample_monotonic = sample_monotonic
            self._campaign["sampled_process_tree_rss_peak_bytes"] = max(
                self._campaign["sampled_process_tree_rss_peak_bytes"], rss
            )
            self._campaign["cgroup_memory_peak_bytes"] = max(
                self._campaign["cgroup_memory_peak_bytes"], memory_peak
            )
            self._campaign["cgroup_swap_current_peak_bytes"] = max(
                self._campaign["cgroup_swap_current_peak_bytes"], swap_current
            )
            self._campaign["cgroup_cpu_seconds_last"] = cpu_seconds
            if self._active is not None:
                self._active["sampled_process_tree_rss_peak_bytes"] = max(
                    self._active["sampled_process_tree_rss_peak_bytes"], rss
                )
                self._active["cgroup_memory_peak_bytes_at_last_sample"] = memory_peak
                self._active["cgroup_swap_current_peak_bytes"] = max(
                    self._active["cgroup_swap_current_peak_bytes"], swap_current
                )

    @property
    def elapsed_seconds_since_start(self) -> float:
        return time.monotonic() - self.started_monotonic

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.sample_interval_seconds):
            self._sample_once()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"study_resource_sampling_failed:{self._error}")

    def begin_execution(self, execution_index: int) -> None:
        self._sample_once()
        with self._lock:
            if self._active is not None:
                raise RuntimeError("study_resource_sampler_execution_already_active")
            self._active = {
                "execution_index": execution_index,
                "sampled_process_tree_rss_peak_bytes": 0,
                "cgroup_memory_peak_bytes_at_last_sample": self._campaign[
                    "cgroup_memory_peak_bytes"
                ],
                "cgroup_swap_current_peak_bytes": 0,
                "cgroup_cpu_seconds_start": self._campaign["cgroup_cpu_seconds_last"],
            }
        self._raise_if_failed()

    def end_execution(self) -> dict[str, Any]:
        self._sample_once()
        with self._lock:
            if self._active is None:
                raise RuntimeError("study_resource_sampler_execution_not_active")
            result = dict(self._active)
            self._active = None
            result["cgroup_cpu_seconds"] = max(
                0.0,
                self._campaign["cgroup_cpu_seconds_last"] - result.pop("cgroup_cpu_seconds_start"),
            )
            result["cgroup_memory_peak_bytes_scope_cumulative"] = result.pop(
                "cgroup_memory_peak_bytes_at_last_sample"
            )
            result["swap_limit_bytes"] = 0
            result["rss_sample_interval_ms"] = self._maximum_sample_spacing_ms
        self._raise_if_failed()
        # This in-process series supplies per-cell context. The outer bounded-process
        # supervisor is the authoritative <=100 ms RSS sampler and enforcement boundary;
        # the scientific process can be CPU-throttled alongside this helper thread.
        result["outer_rss_sampler_required"] = True
        return result

    def cpu_seconds_since_start(self) -> float:
        self._sample_once()
        with self._lock:
            value = max(
                0.0,
                self._campaign["cgroup_cpu_seconds_last"]
                - self._campaign["cgroup_cpu_seconds_start"],
            )
        self._raise_if_failed()
        return value

    def stop(self) -> dict[str, Any]:
        self._sample_once()
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._raise_if_failed()
        with self._lock:
            result = dict(self._campaign)
        result["cgroup_cpu_seconds"] = max(
            0.0, result.pop("cgroup_cpu_seconds_last") - result.pop("cgroup_cpu_seconds_start")
        )
        result["swap_limit_bytes"] = 0
        result["sample_interval_ms"] = self._maximum_sample_spacing_ms
        result["outer_rss_sampler_required"] = True
        return result


def _stage_timer(cgroup_path: Path) -> tuple[float, float, float]:
    return time.monotonic(), time.process_time(), _cgroup_cpu_seconds(cgroup_path)


def _stage_measurement(start: tuple[float, float, float], cgroup_path: Path) -> dict[str, float]:
    return {
        "wall_seconds": time.monotonic() - start[0],
        "process_cpu_seconds": time.process_time() - start[1],
        "process_tree_cpu_seconds": max(0.0, _cgroup_cpu_seconds(cgroup_path) - start[2]),
    }


def _current_environment() -> dict[str, Any]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "numba", "llvmlite", "astropy", "jplephem"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "software_versions": versions,
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENVIRONMENT_KEYS},
    }


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _check_disk_budget(accounting_root: Path, next_bytes: int) -> None:
    if _directory_size(accounting_root) + next_bytes > MAX_INCREMENTAL_DISK_BYTES:
        raise OSError("null_feasibility_incremental_disk_limit_would_be_exceeded")


def _atomic_json(path: Path, value: Any, *, accounting_root: Path | None = None) -> str:
    payload = _json_bytes(_json_safe(value))
    if accounting_root is not None:
        _check_disk_budget(accounting_root, len(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return hashlib.sha256(payload).hexdigest()


def _atomic_gzip_json(path: Path, value: Any, *, accounting_root: Path | None = None) -> str:
    payload = _json_bytes(_json_safe(value))
    packed = gzip.compress(payload, compresslevel=9, mtime=0)
    if accounting_root is not None:
        _check_disk_budget(accounting_root, len(packed))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(packed)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return hashlib.sha256(packed).hexdigest()


def _screen_with_job_limit(batch, assets, resolution: int):
    """Run one grid under the frozen 20-minute per-grid elapsed limit."""

    if not hasattr(signal, "setitimer"):
        raise RuntimeError("per_grid_job_deadline_unavailable")
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        raise TimeoutError(f"n{resolution}_grid_job_exceeded_20_minute_limit")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, MAX_GRID_JOB_SECONDS)
    try:
        return screen_original(batch, assets, resolutions=(resolution,))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _roster() -> tuple[tuple[TruthCell, str], ...]:
    primary = tuple((cell, "A") for cell in ordered_primary_grid())
    sensitivity = tuple(
        (cell, "B") for cell in ordered_primary_grid() if cell.cell_id in NOISE_B_CELLS
    )
    return primary + sensitivity


def _read_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text("utf-8"))
    required = {
        "schema",
        "study_sha256",
        "resource_proposal_sha256",
        "approval_record_sha256",
        "parent_plandoc_sha256",
        "physical_spec_sha256",
        "code_repo",
        "code_commit",
        "wheel_path",
        "wheel_sha256",
        "lock_path",
        "lock_sha256",
        "assets_root",
        "assets_manifest_path",
        "assets_manifest_sha256",
        "grid_sha256",
        "noise_a_sha256",
        "noise_b_sha256",
        "noise_a_integer_matrix",
        "noise_b_integer_matrix",
        "execution_roster",
        "resource_limits",
        "geometry_regression_sha256",
        "truth_generator_sha256",
        "evidence_schema_versions",
        "prevalidation_charge",
        "environment",
    }
    if not isinstance(value, dict) or not required.issubset(value):
        raise ValueError("execution_manifest_schema_invalid")
    fixed = {
        "study_sha256": STUDY_SHA256,
        "resource_proposal_sha256": RESOURCE_PROPOSAL_SHA256,
        "approval_record_sha256": APPROVAL_RECORD_SHA256,
        "parent_plandoc_sha256": PARENT_PLANDOC_SHA256,
        "physical_spec_sha256": PHYSICAL_SPEC_SHA256,
        "grid_sha256": PRIMARY_GRID_SHA256,
        "noise_a_sha256": NOISE_A_SHA256,
        "noise_b_sha256": NOISE_B_SHA256,
        "noise_a_integer_matrix": [list(row) for row in NOISE_A_INTEGER_MATRIX],
        "noise_b_integer_matrix": [list(row) for row in NOISE_B_INTEGER_MATRIX],
        "execution_roster": [[cell.canonical_row(), noise] for cell, noise in _roster()],
    }
    for key, expected in fixed.items():
        if value.get(key) != expected:
            raise ValueError(f"execution_manifest_frozen_identity_mismatch:{key}")
    if value["schema"] != "phase06-package0-null-feasibility-execution-manifest-v1":
        raise ValueError("execution_manifest_schema_version_invalid")
    if value["environment"] != _current_environment():
        raise ValueError("execution_manifest_environment_mismatch")
    if value["evidence_schema_versions"] != {
        "cell": "phase06-package0-null-feasibility-cell-v2",
        "campaign": "phase06-package0-null-feasibility-campaign-v1",
        "roster": "phase06-package0-null-feasibility-roster-v1",
        "disposition": "phase06-package0-null-feasibility-disposition-v1",
    }:
        raise ValueError("execution_manifest_evidence_schema_mismatch")
    charge = value["prevalidation_charge"]
    if (
        not isinstance(charge, dict)
        or set(charge) != {"cpu_seconds", "elapsed_seconds", "ledger_sha256"}
        or any(
            isinstance(charge[key], bool)
            or not isinstance(charge[key], (int, float))
            or not math.isfinite(float(charge[key]))
            or float(charge[key]) < 0
            for key in ("cpu_seconds", "elapsed_seconds")
        )
        or not isinstance(charge["ledger_sha256"], str)
        or len(charge["ledger_sha256"]) != 64
    ):
        raise ValueError("execution_manifest_prevalidation_charge_invalid")
    if (
        float(charge["cpu_seconds"]) >= MAX_CPU_SECONDS
        or float(charge["elapsed_seconds"]) >= MAX_ELAPSED_SECONDS
    ):
        raise ValueError("execution_manifest_prevalidation_charge_exhausts_allowance")
    if value["resource_limits"] != {
        "synthetic_original_grid_states": 3_604_480,
        "cpu_hours": 8,
        "elapsed_hours": 8,
        "rss_bytes": 4 * 1024**3,
        "swap_bytes": 0,
        "incremental_disk_bytes": 16 * 1024**3,
        "scientific_workers": 1,
        "numerical_threads": 1,
        "grid_job_seconds": int(MAX_GRID_JOB_SECONDS),
    }:
        raise ValueError("execution_manifest_resource_limits_mismatch")
    repository = Path(value["code_repo"]).resolve(strict=True)
    head = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != value["code_commit"]:
        raise ValueError("execution_manifest_code_commit_mismatch")
    dirty = subprocess.run(
        ["git", "-C", str(repository), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError("execution_manifest_code_tree_dirty")
    wheel = Path(value["wheel_path"]).resolve(strict=True)
    lock = Path(value["lock_path"]).resolve(strict=True)
    if _sha256_file(wheel) != value["wheel_sha256"]:
        raise ValueError("execution_manifest_wheel_digest_mismatch")
    if _sha256_file(lock) != value["lock_sha256"]:
        raise ValueError("execution_manifest_lock_digest_mismatch")
    assets_root = Path(value["assets_root"]).resolve(strict=True)
    assets_manifest = Path(value["assets_manifest_path"]).resolve(strict=True)
    if _sha256_file(assets_manifest) != value["assets_manifest_sha256"]:
        raise ValueError("execution_manifest_assets_manifest_mismatch")
    try:
        assets_manifest.relative_to(assets_root)
    except ValueError as error:
        raise ValueError("execution_manifest_assets_path_escape") from error
    truth_generator = Path(value["code_repo"]) / "src/indoria/phase06/null_feasibility_truth.py"
    if _sha256_file(truth_generator) != value["truth_generator_sha256"]:
        raise ValueError("execution_manifest_truth_generator_digest_mismatch")
    return value


def _tangent_chart(origin: tuple[float, float]):
    def convert(ra_rad: float, dec_rad: float) -> tuple[float, float]:
        return _offset_from_origin(origin, math.degrees(ra_rad), math.degrees(dec_rad))

    return convert


def _origin_from_attributable(ensemble: OriginalEnsemble) -> tuple[float, float]:
    direction = ensemble.attributable.u_icrs
    return (
        math.degrees(math.atan2(direction[1], direction[0]) % (2 * math.pi)),
        math.degrees(math.asin(float(np.clip(direction[2], -1.0, 1.0)))),
    )


def _stats(values: list[float]) -> dict[str, float | None]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if not len(finite):
        return {key: None for key in ("min", "p05", "median", "p95", "max")}
    q = np.quantile(finite, [0.0, 0.05, 0.5, 0.95, 1.0], method="linear")
    return dict(zip(("min", "p05", "median", "p95", "max"), map(float, q), strict=True))


def _per_mode_statistics(
    bundle: EnsembleBundle,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    q_values = []
    displacements = []
    semimajor_by_slot = [[] for _ in bundle.slot_ids]
    semiminor_by_slot = [[] for _ in bundle.slot_ids]
    for mode_index, mode_id in enumerate(bundle.mode_ids):
        centers = bundle.centers_arcsec[mode_index]
        covariances = bundle.covariances_arcsec2[mode_index]
        per_slot = []
        pair_mahalanobis = []
        pair_displacements = []
        for slot_index in range(len(bundle.slot_ids)):
            covariance = (covariances[slot_index] + covariances[slot_index].T) / 2.0
            eigenvalues = np.linalg.eigvalsh(covariance)
            semiaxes = 3.0 * np.sqrt(np.maximum(eigenvalues, 0.0))
            semiminor_by_slot[slot_index].append(float(semiaxes[0]))
            semimajor_by_slot[slot_index].append(float(semiaxes[1]))
            per_slot.append(
                {
                    "slot_id": bundle.slot_ids[slot_index],
                    "center_arcsec": centers[slot_index].tolist(),
                    "covariance_arcsec2": covariance.tolist(),
                    "three_sigma_semiaxes_arcsec": semiaxes.tolist(),
                    "available": bool(bundle.available[mode_index, slot_index]),
                }
            )
            for source in range(len(bundle.slot_ids)):
                if source == slot_index:
                    continue
                delta = centers[slot_index] - centers[source]
                area = covariances[source] + MEASUREMENT_FLOOR_ARCSEC**2 * np.eye(2)
                try:
                    mahal = math.sqrt(max(float(delta @ np.linalg.solve(area, delta)), 0.0))
                except np.linalg.LinAlgError:
                    mahal = math.nan
                pair_mahalanobis.append(mahal / 3.0)
                pair_displacements.append(float(np.linalg.norm(delta)))
        q_value = max(pair_mahalanobis, default=math.nan)
        displacement = max(pair_displacements, default=math.nan)
        q_values.append(q_value)
        displacements.append(displacement)
        rows.append(
            {
                "mode_id": mode_id,
                "mode_index": mode_index,
                "available": bool(bundle.available[mode_index].all()),
                "Q_m": q_value if math.isfinite(q_value) else None,
                "maximum_pair_displacement_arcsec": displacement
                if math.isfinite(displacement)
                else None,
                "slot_predictions": per_slot,
            }
        )
    return rows, {
        "Q_m": _stats(q_values),
        "maximum_pair_displacement_arcsec": _stats(displacements),
        "three_sigma_semimajor_arcsec_by_slot": {
            slot_id: _stats(values)
            for slot_id, values in zip(bundle.slot_ids, semimajor_by_slot, strict=True)
        },
        "three_sigma_semiminor_arcsec_by_slot": {
            slot_id: _stats(values)
            for slot_id, values in zip(bundle.slot_ids, semiminor_by_slot, strict=True)
        },
    }


def _all_derangements(count: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        permutation
        for permutation in itertools.permutations(range(count))
        if all(destination != source for destination, source in enumerate(permutation))
    )


def _permutation_counts(
    slots_by_date: dict[str, tuple[SlotPrediction, ...]],
    ensembles: dict[str, EnsembleBundle],
    queue_digest: str,
) -> dict[str, Any]:
    per_date_rows = {}
    supported_by_date: dict[str, list[tuple[int, ...]]] = {}
    valid_by_date: dict[str, list[tuple[int, ...]]] = {}
    for date in sorted(slots_by_date):
        slots = slots_by_date[date]
        bundle = ensembles[date]
        table = effectiveness_table(bundle, PSF_FWHM_ARCSEC, MEASUREMENT_FLOOR_ARCSEC)
        counts = {"effective": 0, "supported": 0, "both": 0, "neither": 0}
        per_mode_effective_counts = np.zeros(len(bundle.mode_ids), dtype=np.int64)
        support_perm = []
        valid_perm = []
        for permutation in _all_derangements(len(slots)):
            supported = _permutation_supported(slots, permutation)
            effective = ensemble_permutation_effective(
                bundle,
                permutation,
                PSF_FWHM_ARCSEC,
                MEASUREMENT_FLOOR_ARCSEC,
                table=table,
            )
            counts["effective"] += int(effective)
            counts["supported"] += int(supported)
            counts["both"] += int(effective and supported)
            counts["neither"] += int(not effective and not supported)
            per_mode_effective_counts += per_mode_permutation_effective(
                table, bundle.utc_minutes, permutation
            ).astype(np.int64)
            if supported:
                support_perm.append(permutation)
            if supported and effective:
                valid_perm.append(permutation)
        supported_by_date[date] = support_perm
        valid_by_date[date] = valid_perm
        per_date_rows[date] = {
            "derangements": len(_all_derangements(len(slots))),
            "counts": counts,
            "support_only_candidates": len(support_perm),
            "effective_and_supported_candidates": len(valid_perm),
            "per_mode_effective_counts": per_mode_effective_counts.tolist(),
        }

    def ranked(
        permutations_by_date: dict[str, list[tuple[int, ...]]],
    ) -> tuple[list[tuple[str, dict[str, tuple[int, ...]]]], int, int]:
        dates = tuple(sorted(permutations_by_date))
        raw_count = math.prod(len(permutations_by_date[date]) for date in dates)
        unique: dict[str, tuple[str, dict[str, tuple[int, ...]], tuple[tuple[int, ...], ...]]] = {}
        for combined in itertools.product(*(permutations_by_date[date] for date in dates)):
            mappings = {date: tuple(row) for date, row in zip(dates, combined, strict=True)}
            result_bundle = {
                date: [
                    [slots_by_date[date][index].canonical() for index in mappings[date]],
                    ensembles[date].permuted_digest(mappings[date]),
                ]
                for date in dates
            }
            dedupe = canonical_sha256(result_bundle)
            compact = json.dumps(
                [queue_digest, NULL_MODE_TAG, {date: list(mappings[date]) for date in dates}],
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
            trial_id = hashlib.sha256(compact).hexdigest()
            unique.setdefault(dedupe, (trial_id, mappings, tuple(combined)))
        ordered = sorted(unique.values(), key=lambda row: (row[0], row[2]))[:20]
        return [(row[0], row[1]) for row in ordered], raw_count, len(unique)

    support_trials, support_raw_count, support_unique_count = ranked(supported_by_date)
    effectiveness_trials, effective_raw_count, effective_unique_count = ranked(valid_by_date)
    production = build_time_permutation_trials(
        slots_by_date,
        queue_digest=queue_digest,
        psf_fwhm_arcsec=PSF_FWHM_ARCSEC,
        retain=20,
        ensembles=ensembles,
        measurement_floor_arcsec=MEASUREMENT_FLOOR_ARCSEC,
    )
    independent_ids = [row[0] for row in effectiveness_trials]
    production_ids = [trial.trial_id for trial in production]
    return {
        "per_date": per_date_rows,
        "support_only_combined_retained_count": len(support_trials),
        "support_only_combined_raw_count": support_raw_count,
        "support_only_combined_unique_count": support_unique_count,
        "support_only_combined_trial_ids": [row[0] for row in support_trials],
        "effective_and_supported_combined_retained_count": len(effectiveness_trials),
        "effective_and_supported_combined_raw_count": effective_raw_count,
        "effective_and_supported_combined_unique_count": effective_unique_count,
        "independent_effective_trial_ids": independent_ids,
        "production_recount_trial_ids": production_ids,
        "production_recount_matches": independent_ids == production_ids,
    }


def _recount_matches_selector(selector, recount: dict[str, Any]) -> bool:
    """Require the independent recount to agree with the builder in every null mode."""
    builder_matches = recount.get("production_recount_matches") is True
    if selector.mode is NullMode.TIME_PERMUTATION:
        return builder_matches and [
            trial.trial_id for trial in selector.permutation_trials
        ] == recount.get("production_recount_trial_ids")
    return builder_matches


def _binding_mode_boundary_ledger(ensemble: OriginalEnsemble, cell) -> dict[str, Any]:
    screen = ensemble.fine
    n = screen.resolution
    if (
        screen.retained_mask is None
        or screen.diagnostic_chi2 is None
        or screen.diagnostic_ranks is None
        or len(screen.diagnostic_statuses) != n * n
        or len(screen.diagnostic_failures) != n * n
    ):
        return {"status": "unresolved", "reason": "per_cell_neighbour_ledger_unavailable"}
    faces = []
    adjacent_supported = []
    unresolved = []
    for name, di, dj, signed in (
        ("range_low", -1, 0, "low_range"),
        ("range_high", 1, 0, "high_range"),
        ("rate_negative", 0, -1, "negative_rate"),
        ("rate_positive", 0, 1, "positive_rate"),
    ):
        i, j = cell.range_index + di, cell.rate_index + dj
        if not (0 <= i < n and 0 <= j < n):
            faces.append(
                {"face": name, "class": signed, "reason": "grid_domain_edge", "neighbor": None}
            )
            unresolved.append(
                {
                    "face": name,
                    "neighbor": None,
                    "status": "outside_frozen_grid",
                    "reason": "exterior_physical_coverage_not_evaluated",
                }
            )
            continue
        if bool(screen.retained_mask[i, j]):
            adjacent_supported.append([i, j])
            continue
        flat = i * n + j
        status = screen.diagnostic_statuses[flat]
        failure = screen.diagnostic_failures[flat]
        chi2 = float(screen.diagnostic_chi2[i, j])
        rank = int(screen.diagnostic_ranks[i, j])
        resolved_exclusions = {
            "original_joint_chi2_gate",
            "original_member_standardized_radial_gate",
            "inside_earth_hill_radius_at_e0",
            "unbound_heliocentric_energy_at_e0",
            "closed_range_rate_bounds",
        }
        if status == "supported":
            delta_chi2 = None if not math.isfinite(chi2) else chi2 - screen.chi2_min
            faces.append(
                {
                    "face": name,
                    "class": signed,
                    "reason": "fit_or_retention_exclusion",
                    "neighbor": [i, j],
                    "status": status,
                    "failure": failure,
                    "chi2": chi2 if math.isfinite(chi2) else None,
                    "delta_chi2": delta_chi2,
                    "rank": rank,
                }
            )
        elif failure in resolved_exclusions and status in {"rejected", "excluded"}:
            delta_chi2 = None if not math.isfinite(chi2) else chi2 - screen.chi2_min
            faces.append(
                {
                    "face": name,
                    "class": signed,
                    "reason": "resolved_scientific_exclusion",
                    "neighbor": [i, j],
                    "status": status,
                    "failure": failure,
                    "chi2": chi2 if math.isfinite(chi2) else None,
                    "delta_chi2": delta_chi2,
                    "rank": rank,
                }
            )
        else:
            unresolved.append(
                {
                    "face": name,
                    "neighbor": [i, j],
                    "status": status,
                    "failure": failure,
                    "reason": "fit_or_numerical_exclusion_not_causally_resolved",
                }
            )
    classes = sorted({row["class"] for row in faces})
    if len(classes) == 0:
        boundary_class = "interior"
    elif len(classes) == 1:
        boundary_class = classes[0]
    else:
        boundary_class = "multi_boundary_or_corner"
    return {
        "status": "resolved" if not unresolved else "unresolved",
        "boundary_class": boundary_class,
        "exposed_faces": faces,
        "adjacent_supported_cells": adjacent_supported,
        "unresolved_neighbors": unresolved,
        "missing_neighbor_coverage_affects_causal_attribution": bool(unresolved),
    }


def _truth_row(
    cell: TruthCell, truth_record: dict[str, Any], valid: bool, reason: str | None
) -> dict[str, Any]:
    return {
        "cell_id": cell.cell_id,
        "validity": "valid" if valid else "invalid",
        "reason": reason,
        "specification": cell.canonical_row(),
        **_json_safe(truth_record),
    }


def _run_execution(
    cell: TruthCell,
    noise_id: str,
    noise_matrix: tuple[tuple[int, int], ...],
    assets,
    manifest: dict[str, Any],
    execution_index: int,
    cgroup_path: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None, bool]:
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    stage_resources: dict[str, dict[str, float]] = {}
    t0 = _stage_timer(cgroup_path)
    generation = generate_truth(cell, assets)
    stage_resources["truth_generation"] = _stage_measurement(t0, cgroup_path)
    record: dict[str, Any] = {
        "schema": "phase06-package0-null-feasibility-cell-v2",
        "identity": {
            "execution_index": execution_index,
            "cell_id": cell.cell_id,
            "truth_row": cell.canonical_row(),
            "noise_id": noise_id,
            "study_sha256": STUDY_SHA256,
            "resource_proposal_sha256": RESOURCE_PROPOSAL_SHA256,
            "approval_record_sha256": APPROVAL_RECORD_SHA256,
            "parent_plandoc_sha256": PARENT_PLANDOC_SHA256,
            "physical_spec_sha256": PHYSICAL_SPEC_SHA256,
            "code_commit": manifest["code_commit"],
            "wheel_sha256": manifest["wheel_sha256"],
            "lock_sha256": manifest["lock_sha256"],
            "assets_manifest_sha256": manifest["assets_manifest_sha256"],
            "environment_sha256": canonical_sha256(manifest["environment"]),
            "calibration_geometry_regression_sha256": manifest["geometry_regression_sha256"],
            "grid_sha256": PRIMARY_GRID_SHA256,
            "noise_sha256": NOISE_A_SHA256 if noise_id == "A" else NOISE_B_SHA256,
            "status": "started",
            "failure_reason": None,
        },
        "truth": _truth_row(cell, generation.truth_record, generation.valid, generation.reason),
        "fits": None,
        "geometry": None,
        "null": None,
        "resources": {},
    }
    if not generation.valid:
        record["identity"]["status"] = "truth_invalid"
        record["identity"]["failure_reason"] = generation.reason
        record["resources"] = {
            "stages": stage_resources,
            "wall_seconds": time.monotonic() - started_wall,
            "process_cpu_seconds": time.process_time() - started_cpu,
            "charged_original_grid_states": 0,
        }
        return record, None, False

    t0 = _stage_timer(cgroup_path)
    batch = measured_astrometry(generation, noise_id, noise_matrix)
    stage_resources["measurement_construction"] = _stage_measurement(t0, cgroup_path)
    record["truth"]["measured_input_sha256"] = batch.parent_sha256
    screens = {}
    ensemble = None
    screen_failures = {}
    for resolution in (128, 256):
        grid_start = _stage_timer(cgroup_path)
        try:
            partial = _screen_with_job_limit(batch, assets, resolution)
        except TimeoutError as error:
            measurement = _stage_measurement(grid_start, cgroup_path)
            stage_resources[f"original_grid_n{resolution}"] = {
                **measurement,
                "cells_attempted": None,
                "reserved_original_grid_states": resolution * resolution,
                "failure": str(error),
            }
            record["identity"]["status"] = "grid_job_limit_exceeded"
            record["identity"]["failure_reason"] = str(error)
            record["fits"] = {
                **{str(n): _screen_summary(value) for n, value in sorted(screens.items())},
                str(resolution): {
                    "resolution": resolution,
                    "cells_attempted": None,
                    "status": "timeout_incomplete",
                },
            }
            record["resources"] = {
                "stages": stage_resources,
                "wall_seconds": time.monotonic() - started_wall,
                "process_cpu_seconds": time.process_time() - started_cpu,
                "charged_original_grid_states": sum(item.cells for item in screens.values())
                + resolution * resolution,
            }
            return record, None, True
        except RuntimeError as error:
            if str(error) != "no converged physically admissible initial fit at resolution":
                raise
            measurement = _stage_measurement(grid_start, cgroup_path)
            grid_elapsed = measurement["wall_seconds"]
            grid_cpu = measurement["process_tree_cpu_seconds"]
            screen_failures[resolution] = str(error)
            stage_resources[f"original_grid_n{resolution}"] = {
                **measurement,
                "screen_reported_cpu_seconds": None,
                "cells_attempted": resolution * resolution,
                "fit_result": "no_converged_physically_admissible_cell",
            }
            continue
        screen = partial.screens[resolution]
        measurement = _stage_measurement(grid_start, cgroup_path)
        grid_elapsed = measurement["wall_seconds"]
        grid_cpu = measurement["process_tree_cpu_seconds"]
        stage_resources[f"original_grid_n{resolution}"] = {
            **measurement,
            "screen_reported_cpu_seconds": screen.cpu_seconds,
            "cells_attempted": screen.cells,
        }
        screens[resolution] = screen
        if grid_elapsed > MAX_GRID_JOB_SECONDS or grid_cpu > MAX_GRID_JOB_SECONDS:
            record["identity"]["status"] = "grid_job_limit_exceeded"
            record["identity"]["failure_reason"] = (
                f"n{resolution}_exceeded_20_minute_grid_job_limit"
            )
            record["fits"] = {
                str(n): _screen_summary(value) for n, value in sorted(screens.items())
            }
            record["resources"] = {
                "stages": stage_resources,
                "wall_seconds": time.monotonic() - started_wall,
                "process_cpu_seconds": time.process_time() - started_cpu,
                "charged_original_grid_states": sum(item.cells for item in screens.values()),
            }
            return record, None, True
        if resolution == 128:
            coarse = partial
        else:
            fine = partial
    if screen_failures:
        record["identity"]["status"] = "no_retained_fine_modes"
        record["identity"]["failure_reason"] = ";".join(
            f"n{resolution}:{reason}" for resolution, reason in sorted(screen_failures.items())
        )
        record["fits"] = {
            **{str(n): _screen_summary(value) for n, value in sorted(screens.items())},
            **{
                str(resolution): {
                    "resolution": resolution,
                    "cells_attempted": resolution * resolution,
                    "status": "no_converged_physically_admissible_cell",
                    "failure": reason,
                }
                for resolution, reason in sorted(screen_failures.items())
            },
        }
        record["resources"] = {
            "stages": stage_resources,
            "wall_seconds": time.monotonic() - started_wall,
            "process_cpu_seconds": time.process_time() - started_cpu,
            "charged_original_grid_states": sum(item.cells for item in screens.values())
            + sum(resolution * resolution for resolution in screen_failures),
        }
        return record, None, False
    if coarse.input_sha256 != fine.input_sha256 or not np.array_equal(
        coarse.attributable.chart_parameters, fine.attributable.chart_parameters
    ):
        record["identity"]["status"] = "attributable_reproducibility_failure"
        record["identity"]["failure_reason"] = "n128_n256_attributable_mismatch"
        record["fits"] = {str(n): _screen_summary(value) for n, value in sorted(screens.items())}
        record["resources"] = {
            "stages": stage_resources,
            "wall_seconds": time.monotonic() - started_wall,
            "process_cpu_seconds": time.process_time() - started_cpu,
            "charged_original_grid_states": sum(item.cells for item in screens.values()),
        }
        return record, None, True
    ensemble = OriginalEnsemble(
        coarse.attributable,
        coarse.input_sha256,
        screens,
        fine.constants,
    )
    record["fits"] = {str(n): _screen_summary(value) for n, value in sorted(screens.items())}
    if not ensemble.fine.retained:
        record["identity"]["status"] = "no_retained_fine_modes"
        record["identity"]["failure_reason"] = "n256_has_no_supported_retained_modes"
        record["resources"] = {
            "stages": stage_resources,
            "wall_seconds": time.monotonic() - started_wall,
            "process_cpu_seconds": time.process_time() - started_cpu,
            "charged_original_grid_states": sum(item.cells for item in screens.values()),
        }
        return record, None, False

    origin = _origin_from_attributable(ensemble)
    tangent_chart = _tangent_chart(origin)
    dates = {}
    slots_by_date = {}
    bundles = {}
    support_by_exposure = {}
    mode_sidecars = {}
    geometry_failure = None
    for day_offset, date in STAGE1_DAY_OFFSETS:
        epochs_tai = tuple(
            (
                Time(REFERENCE_UTC.replace(tzinfo=None), scale="utc")
                + TimeDelta((day_offset * 1440.0 + minute) * 60.0, format="sec")
            ).tai
            for minute in STAGE1_LOCAL_MINUTES
        )
        prop_start = _stage_timer(cgroup_path)
        mode_prediction = propagate_initial_modes(
            ensemble.fine.retained,
            ensemble.attributable,
            epochs_tai,
            assets,
            tangent_chart,
        )
        union = original_family_slot_union(
            ensemble, epochs_tai, assets, tangent_chart, prediction=mode_prediction
        )
        stage_resources[f"per_mode_union_{date}"] = {
            **_stage_measurement(prop_start, cgroup_path),
            "mode_count": len(ensemble.fine.retained),
        }
        if union["status"] != "certified" or not union["within_two_degree_corridor"]:
            geometry_failure = {
                "date": date,
                "status": union["status"],
                "reason": "search_union_not_certified_within_cap",
            }
            dates[date] = {"union": union, "metadata": None}
            continue
        centers = tuple(tuple(slot["center_arcsec"]) for slot in union["slots"])
        nominal = tuple(np.mean(np.asarray(centers, dtype=np.float64), axis=0).tolist())
        metadata_start = _stage_timer(cgroup_path)
        metadata = geometry_only_stage1_metadata(
            date=date,
            day_offset=day_offset,
            origin_time=REFERENCE_UTC,
            origin_ra_dec=origin,
            nominal_center_arcsec=nominal,
            search_seed_positions_arcsec=centers,
            family_union=union,
            mode_prediction=mode_prediction,
            local_times=STAGE1_LOCAL_MINUTES,
        )
        stage_resources[f"geometry_metadata_{date}"] = _stage_measurement(
            metadata_start, cgroup_path
        )
        dates[date] = {"union": union, "metadata": _serialized_metadata(metadata)}
        slots_by_date[date] = metadata["_slots_by_date"][date]
        bundles[date] = metadata["_bundle"]
        support_by_exposure.update(metadata["_support_by_exposure"])
        if not metadata["calibration_passed"]:
            geometry_failure = {
                "date": date,
                "status": "reference_calibration_unqualified",
                "reason": "fixture_equivalent_reference_support_failed",
            }
        mode_rows, mode_summary = _per_mode_statistics(bundles[date])
        mode_sidecars[date] = {
            "mode_summary": mode_summary,
            "mode_rows": mode_rows,
            "mode_prediction_digest": mode_prediction.digest,
            "union_mode_certificates": union["slots"],
        }
    record["geometry"] = {"dates": dates, "failure": geometry_failure}
    if geometry_failure:
        record["identity"]["status"] = "geometry_uncertifiable"
        record["identity"]["failure_reason"] = geometry_failure["reason"]
        sidecar = {"date_sidecars": mode_sidecars}
        record["geometry"]["sidecar_sha256"] = None
        record["resources"] = {
            "stages": stage_resources,
            "wall_seconds": time.monotonic() - started_wall,
            "process_cpu_seconds": time.process_time() - started_cpu,
            "charged_original_grid_states": sum(item.cells for item in screens.values()),
        }
        return record, sidecar, False

    queue_digest = canonical_sha256(
        [dates[date]["metadata"]["selected_product_ids"] for date in sorted(dates)]
    )
    null_start = _stage_timer(cgroup_path)
    selector = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure=support_by_exposure,
        slots_by_date=slots_by_date,
        queue_digest=queue_digest,
        psf_fwhm_arcsec=PSF_FWHM_ARCSEC,
        ensembles=bundles,
        measurement_floor_arcsec=MEASUREMENT_FLOOR_ARCSEC,
    )
    recount = _permutation_counts(slots_by_date, bundles, queue_digest)
    stage_resources["null_selection_and_recount"] = _stage_measurement(null_start, cgroup_path)
    selector_ids = [trial.trial_id for trial in selector.permutation_trials]
    recount_matches = _recount_matches_selector(selector, recount)
    per_date_summary = {}
    overall_q = []
    binding_candidates = []
    retained_by_id = {mode.mode_id: mode for mode in ensemble.fine.retained}
    for date, sidecar in mode_sidecars.items():
        rows = sidecar["mode_rows"]
        q_values = [row["Q_m"] for row in rows if row["Q_m"] is not None]
        overall_q.extend(q_values)
        for row in rows:
            if row["Q_m"] is not None:
                binding_candidates.append((float(row["Q_m"]), date, row["mode_id"]))
        per_date_summary[date] = {
            "mode_count": len(rows),
            "Q_m_distribution": sidecar["mode_summary"]["Q_m"],
            "maximum_pair_displacement_arcsec": sidecar["mode_summary"][
                "maximum_pair_displacement_arcsec"
            ],
            "minimum_Q_m": min(q_values) if q_values else None,
            "union_extent_arcsec": 2.0
            * max(float(slot["radius_arcsec"]) for slot in dates[date]["union"]["slots"]),
            "union_status": dates[date]["union"]["status"],
            "containment_min_margin_arcsec": min(
                float(slot["containment_min_margin_arcsec"])
                for slot in dates[date]["union"]["slots"]
            ),
        }
    binding = (
        min(binding_candidates, key=lambda row: (row[0], row[1], row[2]))
        if binding_candidates
        else None
    )
    binding_record = None
    if binding is not None:
        q_value, date, mode_id = binding
        cell_mode = retained_by_id.get(mode_id)
        assert cell_mode is not None
        rho_geo, hill, energy = earth_hill_and_energy(
            cell_mode.state, cell_mode.state.epoch_tdb, assets
        )
        boundary_ledger = _binding_mode_boundary_ledger(ensemble, cell_mode)
        binding_bundle = bundles[date]
        binding_table = effectiveness_table(
            binding_bundle, PSF_FWHM_ARCSEC, MEASUREMENT_FLOOR_ARCSEC
        )
        supported_mappings = [
            permutation
            for permutation in _all_derangements(len(slots_by_date[date]))
            if _permutation_supported(slots_by_date[date], permutation)
        ]
        binding_mode_blocks_all_supported_mappings = bool(supported_mappings) and not any(
            per_mode_permutation_effective(binding_table, binding_bundle.utc_minutes, permutation)[
                binding_bundle.mode_ids.index(mode_id)
            ]
            for permutation in supported_mappings
        )
        binding_record = {
            "date": date,
            "mode_id": mode_id,
            "range_index": cell_mode.range_index,
            "rate_index": cell_mode.rate_index,
            "range_au": cell_mode.range_au,
            "range_rate_km_s": cell_mode.range_rate_km_s,
            "Q_m": q_value,
            "geocentric_distance_km": rho_geo,
            "earth_hill_radius_km": hill,
            "hill_clearance_km": rho_geo - hill,
            "bound_energy_margin_km2_s2": -energy,
            "covariance_status": cell_mode.covariance_status,
            "rank": cell_mode.rank,
            "covariance_condition": (
                None
                if cell_mode.covariance is None
                else float(
                    np.linalg.cond(
                        (np.asarray(cell_mode.covariance) + np.asarray(cell_mode.covariance).T) / 2
                    )
                )
            ),
            "boundary_ledger": boundary_ledger,
            "per_slot_uncertainty_and_displacement": next(
                row for row in mode_sidecars[date]["mode_rows"] if row["mode_id"] == mode_id
            )["slot_predictions"],
            "supported_mapping_count_for_binding_date": len(supported_mappings),
            "binding_mode_effective_mapping_count": sum(
                int(
                    per_mode_permutation_effective(
                        binding_table, binding_bundle.utc_minutes, permutation
                    )[binding_bundle.mode_ids.index(mode_id)]
                )
                for permutation in supported_mappings
            ),
            "binding_mode_blocks_every_supported_mapping": binding_mode_blocks_all_supported_mappings,
        }
    null_record = {
        "queue_digest": queue_digest,
        "null_mode": selector.mode.value,
        "selector_digest": selector.decision_sha256,
        "translated_placement_count": selector.translated_feasible_count,
        "production_valid_time_permutation_count": selector.valid_permutation_count,
        "production_trial_ids": selector_ids,
        "per_date": per_date_summary,
        "permutation_recount": recount,
        "recount_matches_selector": recount_matches,
        "minimum_Q_m_overall": min(overall_q) if overall_q else None,
        "binding_mode": binding_record,
        "support_only_combined_count": recount["support_only_combined_retained_count"],
        "support_only_combined_raw_count": recount["support_only_combined_raw_count"],
        "support_only_combined_unique_count": recount["support_only_combined_unique_count"],
    }
    record["null"] = null_record
    if not recount_matches:
        record["identity"]["status"] = "independent_null_recount_mismatch"
        record["identity"]["failure_reason"] = "production_and_independent_trial_ids_differ"
    else:
        record["identity"]["status"] = "complete"
    sidecar = {
        "date_sidecars": mode_sidecars,
        "slot_predictions": {
            date: [slot.canonical() for slot in slots] for date, slots in slots_by_date.items()
        },
        "ensemble_digests": {date: bundle.digest() for date, bundle in bundles.items()},
    }
    record["resources"] = {
        "stages": stage_resources,
        "wall_seconds": time.monotonic() - started_wall,
        "process_cpu_seconds": time.process_time() - started_cpu,
        "charged_original_grid_states": sum(item.cells for item in screens.values()),
    }
    return record, sidecar, False


def _screen_summary(screen) -> dict[str, Any]:
    retained = screen.retained
    return {
        "resolution": screen.resolution,
        "cells_attempted": screen.cells,
        "status_failure_counts": screen.counts,
        "chi2_min": screen.chi2_min,
        "admissible_converged_cells": screen.admissible_converged_cells,
        "supported_retained_count": len(retained),
        "ledger_sha256": screen.ledger_sha256,
        "covariance_sha256": screen.covariance_sha256,
        "covariance_status_counts": {
            "ok": sum(cell.covariance_status == "ok" for cell in retained),
            "unavailable": sum(cell.covariance_status != "ok" for cell in retained),
        },
        "range_au_extrema": [
            min((cell.range_au for cell in retained), default=None),
            max((cell.range_au for cell in retained), default=None),
        ],
        "range_rate_km_s_extrema": [
            min((cell.range_rate_km_s for cell in retained), default=None),
            max((cell.range_rate_km_s for cell in retained), default=None),
        ],
        "cpu_seconds": screen.cpu_seconds,
        "retained_mode_ids": [cell.mode_id for cell in retained],
    }


def _serialized_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: _json_safe(value) for key, value in metadata.items() if not key.startswith("_")}


def _classify(record: dict[str, Any]) -> str:
    status = record["identity"]["status"]
    if status != "complete" or record.get("null") is None:
        return "threshold/other"
    null = record["null"]
    if (
        null["null_mode"] == NullMode.TIME_PERMUTATION.value
        and null["production_valid_time_permutation_count"] >= 10
        and null["minimum_Q_m_overall"] is not None
        and null["minimum_Q_m_overall"] >= 1.05
        and _record_geometry_certified(record)
    ):
        return "robust-pass"
    binding = null["binding_mode"]
    fine_covariance = record.get("fits", {}).get("256", {}).get("covariance_status_counts", {})
    if (
        binding is not None
        and _record_geometry_certified(record)
        and fine_covariance.get("unavailable", 1) == 0
        and null.get("recount_matches") is True
        and binding["boundary_ledger"]["status"] == "resolved"
        and binding["binding_mode_blocks_every_supported_mapping"]
        and null["production_valid_time_permutation_count"] < 10
        and null["translated_placement_count"] < 10
        and null["support_only_combined_count"] >= 10
        and null["minimum_Q_m_overall"] is not None
        and null["minimum_Q_m_overall"] <= 0.95
    ):
        return "structural-block"
    return "threshold/other"


def _record_geometry_certified(record: dict[str, Any]) -> bool:
    geometry = record.get("geometry")
    if not isinstance(geometry, dict) or not isinstance(geometry.get("dates"), dict):
        return False
    dates = geometry["dates"]
    return len(dates) == 2 and all(
        value.get("union", {}).get("status") == "certified"
        and value.get("union", {}).get("within_two_degree_corridor") is True
        and value.get("metadata") is not None
        and value["metadata"].get("calibration_passed") is True
        for value in dates.values()
    )


def _noise_pair_comparison(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    a_truth, b_truth = a["truth"], b["truth"]
    if not isinstance(a_truth, dict) or not isinstance(b_truth, dict):
        return {
            "comparable": False,
            "same_truth_invalid_disposition": False,
            "material_change": False,
            "predicates": {"truth_record_missing": True},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    a_truth_core = {key: value for key, value in a_truth.items() if key != "measured_input_sha256"}
    b_truth_core = {key: value for key, value in b_truth.items() if key != "measured_input_sha256"}
    if _json_bytes(a_truth_core) != _json_bytes(b_truth_core):
        return {
            "comparable": False,
            "same_truth_invalid_disposition": False,
            "material_change": False,
            "predicates": {"frozen_truth_identity_mismatch": True},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    if (
        a_truth.get("validity") == "invalid"
        and b_truth.get("validity") == "invalid"
        and a_truth.get("reason") == b_truth.get("reason")
    ):
        return {
            "comparable": True,
            "same_truth_invalid_disposition": True,
            "material_change": False,
            "predicates": {},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    if a_truth.get("validity") != "valid" or b_truth.get("validity") != "valid":
        return {
            "comparable": True,
            "same_truth_invalid_disposition": False,
            "material_change": True,
            "predicates": {"truth_validity_changed": True},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    if a["identity"].get("status") != "complete" or b["identity"].get("status") != "complete":
        return {
            "comparable": False,
            "same_truth_invalid_disposition": False,
            "material_change": False,
            "predicates": {"valid_truth_pair_incomplete": True},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    if not isinstance(a.get("null"), dict) or not isinstance(b.get("null"), dict):
        return {
            "comparable": False,
            "same_truth_invalid_disposition": False,
            "material_change": False,
            "predicates": {"null_record_missing": True},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    aq = a["null"].get("minimum_Q_m_overall")
    bq = b["null"].get("minimum_Q_m_overall")
    ac = a["null"].get("production_valid_time_permutation_count")
    bc = b["null"].get("production_valid_time_permutation_count")
    if (
        isinstance(aq, bool)
        or isinstance(bq, bool)
        or not isinstance(aq, (int, float))
        or not isinstance(bq, (int, float))
        or not math.isfinite(float(aq))
        or not math.isfinite(float(bq))
        or type(ac) is not int
        or type(bc) is not int
    ):
        return {
            "comparable": False,
            "same_truth_invalid_disposition": False,
            "material_change": False,
            "predicates": {"required_noise_comparison_values_unavailable": True},
            "delta_Q_absolute": None,
            "delta_Q_fractional": None,
        }
    state_a, state_b = _classify(a), _classify(b)
    predicates = {
        "three_way_cell_state_changed": state_a != state_b,
        "valid_trial_ge10_boundary_changed": (ac >= 10) != (bc >= 10),
        "Q_le_0_95_boundary_changed": (aq is not None and aq <= 0.95)
        != (bq is not None and bq <= 0.95),
        "Q_ge_1_05_boundary_changed": (aq is not None and aq >= 1.05)
        != (bq is not None and bq >= 1.05),
        "certified_physical_effectiveness_disposition_changed": _record_geometry_certified(a)
        != _record_geometry_certified(b),
    }
    if state_a == "structural-block" or state_b == "structural-block":
        boundary_a = (a["null"].get("binding_mode") or {}).get("boundary_ledger", {})
        boundary_b = (b["null"].get("binding_mode") or {}).get("boundary_ledger", {})
        faces_a = [
            (row.get("face"), row.get("class"), row.get("reason"))
            for row in boundary_a.get("exposed_faces", [])
        ]
        faces_b = [
            (row.get("face"), row.get("class"), row.get("reason"))
            for row in boundary_b.get("exposed_faces", [])
        ]
        predicates["causal_binding_boundary_class_changed"] = (
            boundary_a.get("boundary_class"),
            faces_a,
        ) != (boundary_b.get("boundary_class"), faces_b)
    material = any(bool(value) for value in predicates.values())
    delta = None if aq is None or bq is None else float(bq - aq)
    fractional = None if aq in (None, 0) or bq is None else float((bq - aq) / aq)
    return {
        "comparable": True,
        "same_truth_invalid_disposition": False,
        "cell_state_A": state_a,
        "cell_state_B": state_b,
        "material_change": material,
        "predicates": predicates,
        "Q_A": aq,
        "Q_B": bq,
        "delta_Q_absolute": None if delta is None else abs(delta),
        "delta_Q_signed": delta,
        "delta_Q_fractional": fractional,
        "valid_time_permutation_count_A": ac,
        "valid_time_permutation_count_B": bc,
    }


def _final_disposition(
    output_dir: Path, roster: list[dict[str, Any]], complete: bool
) -> dict[str, Any]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in roster:
        if row.get("record_sha256") is None:
            continue
        path = output_dir / "cells" / f"{row['cell_id']}-{row['noise_id']}.json"
        records[(row["cell_id"], row["noise_id"])] = json.loads(path.read_text("utf-8"))
    noise_comparisons = {}
    noise_material = False
    noise_incomplete = False
    for cell_id in NOISE_B_CELLS:
        if (cell_id, "A") not in records or (cell_id, "B") not in records:
            noise_comparisons[cell_id] = {"comparable": False, "reason": "pair_not_fully_executed"}
            noise_incomplete = True
            continue
        comparison = _noise_pair_comparison(records[(cell_id, "A")], records[(cell_id, "B")])
        noise_comparisons[cell_id] = comparison
        noise_material |= bool(comparison.get("material_change"))
        noise_incomplete |= not bool(comparison.get("comparable"))

    primary = {
        cell_id: records[(cell_id, "A")]
        for cell_id in (cell.cell_id for cell in ordered_primary_grid())
        if (cell_id, "A") in records
    }
    passing_blocks = []
    for templates in itertools.combinations(("opposition", "east", "west"), 2):
        for radial_pair in (("inward", "zero"), ("zero", "outward")):
            block_cells = []
            for distance in ("0.10", "0.20"):
                for rate in ("0.40", "0.80"):
                    for template in templates:
                        for radial in radial_pair:
                            cell = next(
                                item
                                for item in ordered_primary_grid()
                                if (
                                    item.distance_au,
                                    item.rate_deg_day,
                                    item.geometry,
                                    item.radial_class,
                                )
                                == (distance, rate, template, radial)
                            )
                            block_cells.append(cell.cell_id)
            if len(block_cells) == 16 and all(
                cell_id in primary and _classify(primary[cell_id]) == "robust-pass"
                for cell_id in block_cells
            ):
                passing_blocks.append(
                    {
                        "templates": list(templates),
                        "radial_pair": list(radial_pair),
                        "cell_ids": block_cells,
                    }
                )

    by_template = {}
    negative_template_checks = []
    for template in ("opposition", "east", "west"):
        valid_rows = [
            record
            for cell_id, record in primary.items()
            if isinstance(record.get("truth"), dict)
            and record["truth"].get("validity") == "valid"
            and next(cell for cell in ordered_primary_grid() if cell.cell_id == cell_id).geometry
            == template
        ]
        structural_rows = [row for row in valid_rows if _classify(row) == "structural-block"]
        spans = {
            "both_distances": {
                next(
                    cell
                    for cell in ordered_primary_grid()
                    if cell.cell_id == row["identity"]["cell_id"]
                ).distance_au
                for row in structural_rows
            }
            == {"0.10", "0.20"},
            "both_rates": {
                next(
                    cell
                    for cell in ordered_primary_grid()
                    if cell.cell_id == row["identity"]["cell_id"]
                ).rate_deg_day
                for row in structural_rows
            }
            == {"0.40", "0.80"},
            "two_radial_classes": len(
                {
                    next(
                        cell
                        for cell in ordered_primary_grid()
                        if cell.cell_id == row["identity"]["cell_id"]
                    ).radial_class
                    for row in structural_rows
                }
            )
            >= 2,
        }
        complete_valid = all(
            row["identity"].get("status") == "complete" and _record_geometry_certified(row)
            for row in valid_rows
        )
        check = {
            "truth_valid_count": len(valid_rows),
            "structural_witness_count": len(structural_rows),
            "at_least_six_truth_valid": len(valid_rows) >= 6,
            "at_least_half_structural": bool(valid_rows)
            and 2 * len(structural_rows) >= len(valid_rows),
            "all_truth_valid_complete_and_certified": complete_valid,
            "structural_witnesses_span": spans,
        }
        check["negative_template_pass"] = (
            check["at_least_six_truth_valid"]
            and check["at_least_half_structural"]
            and complete_valid
            and all(spans.values())
        )
        by_template[template] = check
        negative_template_checks.append(check["negative_template_pass"])
    negative_supported = not passing_blocks and all(negative_template_checks)
    if not complete or noise_material or noise_incomplete:
        disposition = "NULL PROTOCOL FEASIBILITY INCONCLUSIVE"
    elif passing_blocks:
        disposition = "PROSPECTIVE FIXTURE REGION SUPPORTED"
    elif negative_supported:
        disposition = "NULL PROTOCOL AMENDMENT SUPPORTED FOR THE PRESENT PACKAGE-0 REPRESENTATIVE-FIXTURE CONTRACT"
    else:
        disposition = "NULL PROTOCOL FEASIBILITY INCONCLUSIVE"
    return {
        "schema": "phase06-package0-null-feasibility-disposition-v1",
        "disposition": disposition,
        "study_complete": complete,
        "noise_sensitivity": {
            "comparisons": noise_comparisons,
            "material_change": noise_material,
            "incomplete_pair": noise_incomplete,
            "decisive_disposition_vetoed": noise_material or noise_incomplete,
        },
        "passing_stable_blocks": passing_blocks,
        "passing_stable_block_count": len(passing_blocks),
        "negative_template_checks": by_template,
        "negative_structural_rule_satisfied": negative_supported,
        "acceptance_fixture_selected": False,
        "scope": "only the frozen higher-rate mid-distance fixed-prograde study domain",
    }


def _atomic_checkpoint_roster(
    path: Path, roster: list[dict[str, Any]], *, accounting_root: Path | None = None
) -> str:
    return _atomic_json(
        path,
        {"schema": "phase06-package0-null-feasibility-roster-v1", "executions": roster},
        accounting_root=accounting_root,
    )


def run_study(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    invocation_wall, invocation_cpu = time.monotonic(), time.process_time()
    cgroup_path = _study_cgroup_path()
    resource_sampler = _StudyResourceSampler(cgroup_path)
    resource_sampler.start()
    atexit.register(resource_sampler.stop)
    frozen_inputs = verify_frozen_inputs()
    manifest = _read_manifest(manifest_path.resolve(strict=True))
    if manifest["grid_sha256"] != frozen_inputs["primary_grid_sha256"]:
        raise ValueError("manifest_grid_digest_not_frozen")
    assets = open_dynamics_assets(
        Path(manifest["assets_manifest_path"]), Path(manifest["assets_root"])
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("study_output_directory_must_be_new_and_empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    prevalidation = manifest["prevalidation_charge"]
    roster = [
        {
            "execution_index": index,
            "cell_id": cell.cell_id,
            "noise_id": noise,
            "status": "unexecuted",
            "record_sha256": None,
            "sidecar_sha256": None,
            "charged_original_grid_states": 0,
            "reserved_original_grid_states": 0,
            "attempt_count": 0,
        }
        for index, (cell, noise) in enumerate(_roster(), start=1)
    ]
    roster_path = output_dir / "ordered-execution-ledger.json"
    _atomic_checkpoint_roster(roster_path, roster, accounting_root=output_dir)
    manifest_sha256 = _sha256_file(manifest_path)
    start_wall, start_cpu = invocation_wall, invocation_cpu
    stops = None
    for index, (cell, noise_id) in enumerate(_roster(), start=1):
        elapsed = float(prevalidation["elapsed_seconds"]) + time.monotonic() - start_wall
        cpu = float(prevalidation["cpu_seconds"]) + resource_sampler.cpu_seconds_since_start()
        if elapsed >= MAX_ELAPSED_SECONDS or cpu >= MAX_CPU_SECONDS:
            stops = "study_resource_ceiling_reached_before_next_execution"
            break
        # Reserve the maximum full-grid charge before truth evaluation. The reservation is
        # released only after the frozen generator establishes that this row is truth-invalid.
        roster[index - 1].update(
            {
                "status": "running",
                "attempt_count": 1,
                "reserved_original_grid_states": 128 * 128 + 256 * 256,
                "charged_original_grid_states": 128 * 128 + 256 * 256,
                "started_elapsed_seconds": elapsed,
                "remaining_cpu_seconds": max(0.0, MAX_CPU_SECONDS - cpu),
                "remaining_elapsed_seconds": max(0.0, MAX_ELAPSED_SECONDS - elapsed),
            }
        )
        _atomic_checkpoint_roster(roster_path, roster, accounting_root=output_dir)
        started_record = {
            "schema": "phase06-package0-null-feasibility-cell-v2",
            "identity": {
                "execution_index": index,
                "cell_id": cell.cell_id,
                "truth_row": cell.canonical_row(),
                "noise_id": noise_id,
                "manifest_sha256": manifest_sha256,
                "study_sha256": STUDY_SHA256,
                "resource_proposal_sha256": RESOURCE_PROPOSAL_SHA256,
                "approval_record_sha256": APPROVAL_RECORD_SHA256,
                "parent_plandoc_sha256": PARENT_PLANDOC_SHA256,
                "physical_spec_sha256": PHYSICAL_SPEC_SHA256,
                "environment_sha256": canonical_sha256(manifest["environment"]),
                "calibration_geometry_regression_sha256": manifest["geometry_regression_sha256"],
                "grid_sha256": PRIMARY_GRID_SHA256,
                "noise_sha256": NOISE_A_SHA256 if noise_id == "A" else NOISE_B_SHA256,
                "status": "started",
                "failure_reason": None,
            },
            "truth": None,
            "fits": None,
            "geometry": None,
            "null": None,
            "resources": {
                "reserved_original_grid_states": 128 * 128 + 256 * 256,
                "charge_limits": manifest["resource_limits"],
            },
        }
        _atomic_json(
            output_dir / "cells" / f"{cell.cell_id}-{noise_id}.json",
            started_record,
            accounting_root=output_dir,
        )
        noise_matrix = NOISE_A_INTEGER_MATRIX if noise_id == "A" else NOISE_B_INTEGER_MATRIX
        sampler_active = False
        try:
            resource_sampler.begin_execution(index)
            sampler_active = True
            record, sidecar, grid_job_stop = _run_execution(
                cell, noise_id, noise_matrix, assets, manifest, index, cgroup_path
            )
            execution_monitoring = resource_sampler.end_execution()
            sampler_active = False
        except Exception as error:  # noqa: BLE001 - preserve the failed cell and stop the campaign
            execution_monitoring = None
            if sampler_active:
                try:
                    execution_monitoring = resource_sampler.end_execution()
                except Exception as sampling_error:  # noqa: BLE001 - preserve the primary failure
                    execution_monitoring = {
                        "sampling_failure": f"{type(sampling_error).__name__}:{sampling_error}"
                    }
            failure_record = {
                **started_record,
                "identity": {
                    **started_record["identity"],
                    "status": "execution_failure",
                    "failure_reason": f"{type(error).__name__}:{error}",
                },
                "resources": {
                    **started_record["resources"],
                    "elapsed_seconds": float(prevalidation["elapsed_seconds"])
                    + time.monotonic()
                    - start_wall,
                    "process_cpu_seconds": float(prevalidation["cpu_seconds"])
                    + time.process_time()
                    - start_cpu,
                    "cumulative_process_tree_cpu_seconds": float(prevalidation["cpu_seconds"])
                    + resource_sampler.cpu_seconds_since_start(),
                    "charged_original_grid_states": 128 * 128 + 256 * 256,
                    "process_tree_monitoring": execution_monitoring,
                    "charge_limits": manifest["resource_limits"],
                },
            }
            digest = _atomic_json(
                output_dir / "cells" / f"{cell.cell_id}-{noise_id}.json",
                failure_record,
                accounting_root=output_dir,
            )
            roster[index - 1].update(
                {
                    "status": "execution_failure",
                    "record_sha256": digest,
                    "failure_reason": failure_record["identity"]["failure_reason"],
                    "reserved_original_grid_states": 128 * 128 + 256 * 256,
                    "charged_original_grid_states": 128 * 128 + 256 * 256,
                }
            )
            _atomic_checkpoint_roster(roster_path, roster, accounting_root=output_dir)
            stops = "execution_failure_requires_review"
            break
        record["identity"]["manifest_sha256"] = manifest_sha256
        record["resources"]["process_tree_monitoring"] = execution_monitoring
        record["resources"]["cumulative_wall_seconds"] = (
            float(prevalidation["elapsed_seconds"]) + time.monotonic() - start_wall
        )
        record["resources"]["cumulative_process_cpu_seconds"] = (
            float(prevalidation["cpu_seconds"]) + time.process_time() - start_cpu
        )
        record["resources"]["cumulative_process_tree_cpu_seconds"] = (
            float(prevalidation["cpu_seconds"]) + resource_sampler.cpu_seconds_since_start()
        )
        record["resources"]["study_state_allowance_total"] = 3_604_480
        record["resources"]["charge_limits"] = manifest["resource_limits"]
        if sidecar is not None:
            sidecar_path = output_dir / "sidecars" / f"{cell.cell_id}-{noise_id}.json.gz"
            sidecar_digest = _atomic_gzip_json(sidecar_path, sidecar, accounting_root=output_dir)
            record["geometry"]["sidecar_path"] = str(sidecar_path.relative_to(output_dir))
            record["geometry"]["sidecar_sha256"] = sidecar_digest
        record_path = output_dir / "cells" / f"{cell.cell_id}-{noise_id}.json"
        record_digest = _atomic_json(record_path, record, accounting_root=output_dir)
        roster[index - 1].update(
            {
                "status": record["identity"]["status"],
                "record_sha256": record_digest,
                "sidecar_sha256": None
                if sidecar is None
                else record["geometry"].get("sidecar_sha256"),
                "charged_original_grid_states": record["resources"].get(
                    "charged_original_grid_states", 0
                ),
                "reserved_original_grid_states": 0,
                "cell_class": _classify(record),
                "incremental_disk_bytes": _directory_size(output_dir),
            }
        )
        _atomic_checkpoint_roster(roster_path, roster, accounting_root=output_dir)
        if _directory_size(output_dir) > MAX_INCREMENTAL_DISK_BYTES:
            stops = "incremental_disk_limit_exceeded"
            break
        if grid_job_stop:
            stops = record["identity"]["failure_reason"]
            break
        if (
            float(prevalidation["elapsed_seconds"]) + time.monotonic() - start_wall
            >= MAX_ELAPSED_SECONDS
            or float(prevalidation["cpu_seconds"]) + resource_sampler.cpu_seconds_since_start()
            >= MAX_CPU_SECONDS
        ):
            stops = "study_resource_ceiling_reached_after_execution"
            break
    campaign_resource_measurement = resource_sampler.stop()
    atexit.unregister(resource_sampler.stop)
    executed = [row for row in roster if row["status"] != "unexecuted"]
    complete = len(executed) == len(roster) and all(
        row["status"] in {"complete", "truth_invalid"} for row in roster
    )
    disposition = _final_disposition(output_dir, roster, complete)
    campaign = {
        "schema": "phase06-package0-null-feasibility-campaign-v1",
        "manifest_sha256": manifest_sha256,
        "frozen_input_digests": frozen_inputs,
        "execution_count": len(roster),
        "executed_count": len(executed),
        "complete": complete,
        "stop_reason": stops,
        "ordered_execution_ledger_sha256": _sha256_file(roster_path),
        "total_charged_original_grid_states": sum(
            row["charged_original_grid_states"] for row in roster
        ),
        "total_wall_seconds": float(prevalidation["elapsed_seconds"])
        + time.monotonic()
        - start_wall,
        "total_process_cpu_seconds": float(prevalidation["cpu_seconds"])
        + time.process_time()
        - start_cpu,
        "total_process_tree_cpu_seconds": float(prevalidation["cpu_seconds"])
        + float(campaign_resource_measurement["cgroup_cpu_seconds"]),
        "prevalidation_charge": prevalidation,
        "executed_status_counts": {
            status: sum(row["status"] == status for row in roster)
            for status in sorted({row["status"] for row in roster})
        },
        "rss_bytes": campaign_resource_measurement["sampled_process_tree_rss_peak_bytes"],
        "cgroup_memory_peak_bytes": campaign_resource_measurement["cgroup_memory_peak_bytes"],
        "swap_bytes": campaign_resource_measurement["cgroup_swap_current_peak_bytes"],
        "incremental_disk_bytes": _directory_size(output_dir),
        "disposition": disposition,
        "disposition_sha256": canonical_sha256(disposition),
        "resource_measurement": campaign_resource_measurement,
    }
    _atomic_json(output_dir / "campaign-summary.json", campaign, accounting_root=output_dir)
    _atomic_json(
        output_dir / "ordered-execution-ledger.json",
        {"schema": "phase06-package0-null-feasibility-roster-v1", "executions": roster},
        accounting_root=output_dir,
    )
    return campaign


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run_study(args.manifest, args.output)
    print(json.dumps(result, sort_keys=True, indent=2))
    if not result["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
