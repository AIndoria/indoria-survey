"""Real systemd/cgroup/bwrap layer. Not exercised by tests (needs a user systemd manager)."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from .common import GIB

CGROUP_ROOT = Path("/sys/fs/cgroup")
SCOPE_MEMORY_MAX = 4 * GIB
SLICE_MEMORY_MAX = 12 * GIB
THREAD_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
WORKER_CPU_BASE = 1  # worker k -> CPU k+1 (CPUs 1..6); coordinator scope uses CPU 7
COORDINATOR_CPU = 7


def scope_properties(worker: int) -> list[str]:
    return [
        f"MemoryMax={SCOPE_MEMORY_MAX}",
        "MemorySwapMax=0",
        "CPUQuota=100%",
        "IPAddressDeny=any",
        f"AllowedCPUs={WORKER_CPU_BASE + worker}",
    ]


def slice_properties() -> list[str]:
    return [
        f"MemoryMax={SLICE_MEMORY_MAX}",
        "MemorySwapMax=0",
        "CPUQuota=600%",
        "IPAddressDeny=any",
    ]


def coordinator_scope_argv(unit: str, command: list[str]) -> list[str]:
    return [
        "systemd-run", "--user", "--scope", "--unit", unit,
        "--property=MemoryMax=2147483648", "--property=MemorySwapMax=0",
        "--property=IPAddressDeny=any", f"--property=AllowedCPUs={COORDINATOR_CPU}",
        "--", *command,
    ]  # fmt: skip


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
    unit = f"phase06-p0-cont-{study_id}-w{worker}-e{row['execution_index']:02d}"
    env = {
        "PYTHONPATH": f"{scheduler_root}:{code_repo / 'src'}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "ASTROPY_CACHE_DIR": str(cache / "astropy"),
        "XDG_CACHE_HOME": str(cache),
        "HOME": str(cache / "home"),
        **{key: "1" for key in THREAD_KEYS},
    }
    bwrap = [
        "bwrap", "--unshare-net", "--die-with-parent", "--new-session",
        "--ro-bind", "/", "/", "--dev", "/dev", "--tmpfs", "/tmp",
        "--bind", str(worker_dir), str(worker_dir),
        "--bind", str(cache), str(cache),
        "--ro-bind", str(wheel_dir), str(wheel_dir),
    ]  # fmt: skip
    for key, value in env.items():
        bwrap += ["--setenv", key, value]
    bwrap += [
        "--chdir", str(scheduler_root), "--", python, "-m",
        "tools.phase06_null_continuation.worker_entry",
        "--continuation-manifest", str(continuation_manifest),
        "--execution-index", str(row["execution_index"]),
        "--worker", str(worker), "--worker-dir", str(worker_dir),
    ]  # fmt: skip
    return {
        "unit": unit,
        "slice": slice_name,
        "worker": worker,
        "execution_index": row["execution_index"],
        "properties": scope_properties(worker),
        "argv": bwrap,
        "env": env,
        "cache_dirs": [str(cache / n) for n in ("numba", "astropy", "home")],
        "worker_dir": str(worker_dir),
    }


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

    def launch(self, spec: dict[str, Any]) -> _Handle:
        for directory in (spec["worker_dir"], *spec["cache_dirs"]):
            Path(directory).mkdir(parents=True, exist_ok=True)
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
        subprocess.run(
            ["systemctl", "--user", "kill", "--signal=KILL", "--kill-whom=all", unit + ".scope"],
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

    def scope_cpu_seconds(self, unit: str) -> float | None:
        return self._cpu(self._cgroup(unit + ".scope"))

    def scope_memory_peak(self, unit: str) -> int | None:
        return self._int(unit + ".scope", "memory.peak")

    def scope_swap_current(self, unit: str) -> int | None:
        return self._int(unit + ".scope", "memory.swap.current")

    def scope_root_pids(self, unit: str) -> set[int]:
        path = self._cgroup(unit + ".scope")
        pids: set[int] = set()
        if path:
            for procs in [path, *[p for p in path.rglob("*") if p.is_dir()]]:
                text = self._read(procs, "cgroup.procs")
                pids.update(int(v) for v in (text or "").split())
        return pids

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


__all__ = ["SystemdLayer", "build_worker_command", "shlex"]
