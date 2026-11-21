"""Real systemd/cgroup/bwrap layer (user manager; cpuset is not delegated, so pin via taskset)."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .common import GIB

CGROUP_ROOT = Path("/sys/fs/cgroup")
SCOPE_MEMORY_MAX = 4 * GIB
SLICE_MEMORY_MAX = 12 * GIB
# Coordinator scope also hosts the deterministic final merge/post-processing (12 GiB allowance;
# the former 2 GiB cap OOM-killed the merge).
COORDINATOR_MEMORY_MAX = 12 * GIB
ANCHOR_MEMORY_MAX = 64 * 1024**2
THREAD_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
WORKER_CPU_BASE = 1  # worker k -> CPU k+1 (CPUs 1..6); coordinator uses CPU 7
COORDINATOR_CPU = 7
EXPECTED_SCOPE = {"memory.max": SCOPE_MEMORY_MAX, "memory.swap.max": 0, "cpu.max": "100000 100000"}
EXPECTED_SLICE = {"memory.max": SLICE_MEMORY_MAX, "memory.swap.max": 0, "cpu.max": "600000 100000"}


def worker_cpu(worker: int) -> int:
    return WORKER_CPU_BASE + worker


def scope_properties() -> list[str]:
    return [
        f"MemoryMax={SCOPE_MEMORY_MAX}",
        "MemorySwapMax=0",
        "CPUQuota=100%",
        "IPAddressDeny=any",
    ]


def slice_properties() -> list[str]:
    return [
        f"MemoryMax={SLICE_MEMORY_MAX}",
        "MemorySwapMax=0",
        "CPUQuota=600%",
        "IPAddressDeny=any",
    ]


def anchor_properties() -> list[str]:
    return [f"MemoryMax={ANCHOR_MEMORY_MAX}", "MemorySwapMax=0", "IPAddressDeny=any"]


def coordinator_scope_argv(unit: str, command: list[str]) -> list[str]:
    return [
        "systemd-run", "--user", "--scope", "--unit", unit,
        f"--property=MemoryMax={COORDINATOR_MEMORY_MAX}", "--property=MemorySwapMax=0",
        "--property=IPAddressDeny=any",
        "--", "taskset", "-c", str(COORDINATOR_CPU), *command,
    ]  # fmt: skip


def manifest_wheel_dir(manifest: dict[str, Any]) -> Path:
    """Directory of the sealed wheel the frozen manifest selects (historical or corrected)."""

    return Path(manifest["science"]["wheel_path"]).parent


def bwrap_prefix(
    *,
    worker_dir: Path,
    cache: Path,
    env: dict[str, str],
    chdir: Path,
    wheel_dir: Path | None = Path("/tmp/phase06-package0-wheel-sealed"),
) -> list[str]:
    argv = [
        "bwrap", "--unshare-net", "--die-with-parent", "--new-session",
        "--ro-bind", "/", "/", "--dev", "/dev", "--tmpfs", "/tmp",
        "--bind", str(worker_dir), str(worker_dir),
        "--bind", str(cache), str(cache),
    ]  # fmt: skip
    if wheel_dir is not None:
        argv += ["--ro-bind", str(wheel_dir), str(wheel_dir)]
    for key, value in env.items():
        argv += ["--setenv", key, value]
    return [*argv, "--chdir", str(chdir), "--"]


def science_env(scheduler_root: Path, code_repo: Path, cache: Path) -> dict[str, str]:
    return {
        "PYTHONPATH": f"{scheduler_root}:{code_repo / 'src'}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "ASTROPY_CACHE_DIR": str(cache / "astropy"),
        "XDG_CACHE_HOME": str(cache),
        "HOME": str(cache / "home"),
        **{key: "1" for key in THREAD_KEYS},
    }


def scope_spec(
    *,
    unit: str,
    slice_name: str,
    worker: int,
    cpu: int,
    worker_dir: Path,
    cache: Path,
    env: dict[str, str],
    chdir: Path,
    inner: list[str],
    wheel_dir: Path | None = Path("/tmp/phase06-package0-wheel-sealed"),
    properties: list[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    prefix = bwrap_prefix(
        worker_dir=worker_dir, cache=cache, env=env, chdir=chdir, wheel_dir=wheel_dir
    )
    return {
        "unit": unit,
        "slice": slice_name,
        "worker": worker,
        "cpu": cpu,
        "properties": properties if properties is not None else scope_properties(),
        "argv": ["taskset", "-c", str(cpu), *prefix, *inner],
        "env": env,
        "cache_dirs": [str(cache / n) for n in ("numba", "astropy", "home")],
        "worker_dir": str(worker_dir),
        **extra,
    }


def build_worker_command(
    row: dict[str, Any],
    worker_dir: Path,
    *,
    study_id: str,
    slice_name: str,
    scheduler_root: Path,
    code_repo: Path,
    python: str,
    continuation_manifest: Path,
    cache_root: Path,
    wheel_dir: Path = Path("/tmp/phase06-package0-wheel-sealed"),
) -> dict[str, Any]:
    worker = row["worker"]
    cache = cache_root / f"w{worker}"
    inner = [
        python, "-m", "tools.phase06_null_continuation.worker_entry",
        "--continuation-manifest", str(continuation_manifest),
        "--execution-index", str(row["execution_index"]),
        "--worker", str(worker), "--worker-dir", str(worker_dir),
        "--pinned-cpu", str(worker_cpu(worker)),
    ]  # fmt: skip
    return scope_spec(
        unit=f"phase06-p0-cont-{study_id}-w{worker}-e{row['execution_index']:02d}",
        slice_name=slice_name, worker=worker, cpu=worker_cpu(worker), worker_dir=worker_dir,
        cache=cache, env=science_env(scheduler_root, code_repo, cache), chdir=scheduler_root,
        inner=inner, wheel_dir=wheel_dir, execution_index=row["execution_index"], kind="execution",
    )  # fmt: skip


def prepare_worker_dirs(spec: dict[str, Any]) -> None:
    """Create the worker dir and its private (empty, never seeded) numba/astropy/home caches."""
    for directory in (spec["worker_dir"], *spec["cache_dirs"]):
        Path(directory).mkdir(parents=True, exist_ok=True)


def verify_limits(readback: dict[str, Any] | None, expected: dict[str, Any]) -> list[str]:
    if readback is None:
        return ["readback_unavailable"]
    problems = [
        f"{key}:{readback.get(key)!r}!={value!r}"
        for key, value in expected.items()
        if readback.get(key) != value
    ]
    if not readback.get("pids"):
        problems.append("no_pid_membership")
    if "0.0.0.0/0" not in str(readback.get("IPAddressDeny", "")):
        problems.append(f"IPAddressDeny:{readback.get('IPAddressDeny')!r}")
    return problems


class _Handle:
    def __init__(self, unit: str, proc: subprocess.Popen):
        self.unit, self._proc = unit, proc

    def poll(self) -> int | None:
        return self._proc.poll()


class SystemdLayer:
    def __init__(self, slice_name: str, coordinator_cgroup: Path | None = None):
        self.slice_name = slice_name
        self._paths: dict[str, Path] = {}
        self._coord = coordinator_cgroup or self._own_cgroup()
        self._anchor: subprocess.Popen | None = None
        self._anchor_unit: str | None = None

    @staticmethod
    def _own_cgroup() -> Path:
        row = next(
            v for v in Path("/proc/self/cgroup").read_text().splitlines() if v.startswith("0::")
        )
        return CGROUP_ROOT / row.split("::", 1)[1].lstrip("/")

    def _systemctl(self, *args: str) -> str:
        return subprocess.run(
            ["systemctl", "--user", *args], check=True, capture_output=True, text=True, timeout=10
        ).stdout

    def _cgroup(self, unit: str) -> Path | None:
        if unit in self._paths and self._paths[unit].is_dir():
            return self._paths[unit]
        try:
            out = self._systemctl("show", unit, "--property=ControlGroup")
        except (OSError, subprocess.SubprocessError):
            return None
        rel = out.strip().partition("=")[2]
        path = CGROUP_ROOT / rel.lstrip("/") if rel else None
        if path is not None and path.is_dir():
            self._paths[unit] = path
            return path
        return None

    def prepare(self) -> None:
        self._systemctl("start", self.slice_name)
        self._systemctl("set-property", "--runtime", self.slice_name, *slice_properties())

    def start_anchor(self) -> None:
        """Keep the study slice alive (negligible-CPU sleeper) until the final accounting read."""
        self._anchor_unit = self.slice_name.removesuffix(".slice") + "-anchor"
        argv = ["systemd-run", "--user", "--scope", "--slice", self.slice_name]
        argv += ["--unit", self._anchor_unit]
        argv += [f"--property={p}" for p in anchor_properties()] + ["--", "sleep", "infinity"]
        self._anchor = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and self._cgroup(self.slice_name) is None:
            time.sleep(0.05)

    def stop_anchor(self) -> None:
        if self._anchor_unit:
            self.terminate_scope(self._anchor_unit)
        if self._anchor is not None:
            try:
                self._anchor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._anchor.kill()

    def launch(self, spec: dict[str, Any]) -> _Handle:
        prepare_worker_dirs(spec)
        argv = [
            "systemd-run",
            "--user",
            "--scope",
            "--slice",
            spec["slice"],
            "--unit",
            spec["unit"],
        ]
        argv += [f"--property={p}" for p in spec["properties"]] + ["--", *spec["argv"]]
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return _Handle(spec["unit"], proc)

    def terminate_scope(self, unit: str) -> None:
        name = unit if unit.endswith(".scope") else unit + ".scope"
        subprocess.run(
            ["systemctl", "--user", "kill", "--signal=KILL", "--kill-whom=all", name],
            capture_output=True, timeout=10, check=False,
        )  # fmt: skip

    @staticmethod
    def _read(path: Path, name: str) -> str | None:
        try:
            return (path / name).read_text("ascii")
        except OSError:
            return None

    def _cpu(self, path: Path | None) -> float | None:
        text = self._read(path, "cpu.stat") if path else None
        if not text:
            return None
        for row in text.splitlines():
            if row.startswith("usage_usec "):
                return int(row.split()[1]) / 1e6
        return None

    def _int(self, unit: str, name: str) -> int | None:
        path = self._cgroup(unit)
        text = self._read(path, name) if path else None
        try:
            return int(text) if text else None
        except ValueError:
            return None

    def _readback(self, unit: str, deadline_s: float = 5.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + deadline_s
        path = None
        while time.monotonic() < deadline:
            path = self._cgroup(unit)
            if path is not None:
                break
            time.sleep(0.02)
        if path is None:
            return None
        out: dict[str, Any] = {}
        for name in ("memory.max", "memory.swap.max"):
            text = (self._read(path, name) or "").strip()
            out[name] = int(text) if text.isdigit() else text
        out["cpu.max"] = (self._read(path, "cpu.max") or "").strip()
        out["pids"] = sorted(self._pids(path))
        try:
            shown = self._systemctl("show", unit, "--property=IPAddressDeny")
            out["IPAddressDeny"] = shown.strip().partition("=")[2]
        except (OSError, subprocess.SubprocessError):
            out["IPAddressDeny"] = None
        return out

    def readback(self, unit: str) -> dict[str, Any] | None:
        return self._readback(unit if unit.endswith(".scope") else unit + ".scope")

    def readback_slice(self) -> dict[str, Any] | None:
        return self._readback(self.slice_name)

    def _pids(self, path: Path) -> set[int]:
        pids: set[int] = set()
        for procs in [path, *[p for p in path.rglob("*") if p.is_dir()]]:
            pids.update(int(v) for v in (self._read(procs, "cgroup.procs") or "").split())
        return pids

    def scope_cpu_seconds(self, unit: str) -> float | None:
        return self._cpu(self._cgroup(unit + ".scope"))

    def scope_memory_peak(self, unit: str) -> int | None:
        return self._int(unit + ".scope", "memory.peak")

    def scope_swap_current(self, unit: str) -> int | None:
        return self._int(unit + ".scope", "memory.swap.current")

    def scope_result(self, unit: str) -> str | None:
        """systemd ``Result`` of a (possibly failed) scope, e.g. ``oom-kill`` or ``success``."""
        try:
            shown = self._systemctl("show", unit + ".scope", "--property=Result")
        except (OSError, subprocess.SubprocessError):
            return None
        return shown.strip().partition("=")[2] or None

    def reset_failed(self, unit: str) -> None:
        subprocess.run(
            ["systemctl", "--user", "reset-failed", unit + ".scope"],
            capture_output=True, timeout=10, check=False,
        )  # fmt: skip

    def scope_oom_kills(self, unit: str) -> int | None:
        path = self._cgroup(unit + ".scope")
        for row in ((self._read(path, "memory.events") if path else None) or "").splitlines():
            if row.startswith("oom_kill "):
                return int(row.split()[1])
        return None

    def scope_root_pids(self, unit: str) -> set[int]:
        path = self._cgroup(unit + ".scope")
        return self._pids(path) if path else set()

    def slice_cpu_seconds(self) -> float | None:
        return self._cpu(self._cgroup(self.slice_name))

    def slice_memory_peak(self) -> int | None:
        return self._int(self.slice_name, "memory.peak")

    def coordinator_cpu_seconds(self) -> float:
        return self._cpu(self._coord) or 0.0

    def process_rss_bytes(self, pid: int) -> int:
        try:
            return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf(
                "SC_PAGE_SIZE"
            )
        except (OSError, ValueError, IndexError):
            return 0

    def children(self, pid: int) -> set[int]:
        try:
            text = Path(f"/proc/{pid}/task/{pid}/children").read_text()
        except OSError:
            return set()
        return {int(v) for v in text.split()}

    def mem_available_bytes(self) -> int:
        return mem_available_bytes()

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def mem_available_bytes(meminfo: Path = Path("/proc/meminfo")) -> int:
    for row in meminfo.read_text().splitlines():
        if row.startswith("MemAvailable:"):
            return int(row.split()[1]) * 1024
    raise RuntimeError("meminfo_missing_memavailable")
