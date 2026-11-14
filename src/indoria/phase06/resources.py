from __future__ import annotations

import signal
import subprocess
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from indoria.phase06.contracts import IsolationError, SchemaError

CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
PHASE06_MEMORY_MAX_BYTES = 4 * 1024**3


@dataclass(frozen=True)
class ResourceMeasurement:
    command: tuple[str, ...]
    cgroup_path: str
    cgroup_memory_max_bytes: int
    cgroup_memory_swap_max_bytes: int
    cgroup_cpu_max: str
    sampled_process_tree_rss_peak_bytes: int
    cgroup_memory_peak_bytes: int
    sample_interval_ms: float
    descendant_inclusion: str
    rss_measurement_semantics: str
    cgroup_peak_semantics: str
    cpu_measurement_semantics: str
    network_policy: str
    wall_seconds: float
    cpu_seconds: float
    exit_code: int
    enforcement_event: str | None

    def as_json(self) -> dict[str, object]:
        return asdict(self)


def _systemctl_show(unit: str) -> dict[str, str]:
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", unit, "--property=ControlGroup", "--property=MainPID"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise IsolationError("systemd user scope properties are unavailable") from error
    values = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def _read_integer(path: Path, *, unlimited_ok: bool = False) -> int:
    try:
        raw = path.read_text("ascii").strip()
    except OSError as error:
        raise IsolationError("required cgroup v2 resource file is unavailable") from error
    if raw == "max" and unlimited_ok:
        return -1
    try:
        return int(raw)
    except ValueError as error:
        raise IsolationError("cgroup v2 resource value is malformed") from error


def _cgroup_cpu_seconds(path: Path) -> float:
    try:
        rows = path.joinpath("cpu.stat").read_text("ascii").splitlines()
    except OSError as error:
        raise IsolationError("cgroup v2 CPU accounting is unavailable") from error
    values = dict(row.split(maxsplit=1) for row in rows if len(row.split(maxsplit=1)) == 2)
    if "usage_usec" not in values:
        raise IsolationError("cgroup v2 CPU usage counter is missing")
    return int(values["usage_usec"]) / 1_000_000.0


def _cgroup_pids(path: Path) -> set[int]:
    try:
        values = path.joinpath("cgroup.procs").read_text("ascii").split()
        return {int(value) for value in values}
    except (OSError, ValueError) as error:
        raise IsolationError("cgroup v2 process membership is unreadable") from error


def _children(pid: int) -> set[int]:
    try:
        Path(f"/proc/{pid}/stat").read_text("ascii")
    except (OSError, ValueError, IndexError):
        return set()
    result = set()
    try:
        child_text = Path(f"/proc/{pid}/task/{pid}/children").read_text("ascii")
        result.update(int(value) for value in child_text.split())
    except (OSError, ValueError):
        pass
    return {value for value in result if value != pid}


def _process_tree_rss_bytes(cgroup_path: Path) -> int:
    roots = _cgroup_pids(cgroup_path)
    pending = list(roots)
    pids = set(roots)
    while pending:
        parent = pending.pop()
        for child in _children(parent) - pids:
            pids.add(child)
            pending.append(child)
    total_kib = 0
    for pid in pids:
        try:
            for row in Path(f"/proc/{pid}/status").read_text("ascii").splitlines():
                if row.startswith("VmRSS:"):
                    total_kib += int(row.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            continue
    return total_kib * 1024


def _kill_scope(unit: str) -> None:
    try:
        subprocess.run(
            ["systemctl", "--user", "kill", "--signal=KILL", "--kill-whom=all", unit],
            check=True,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise IsolationError("the isolated process scope could not be terminated") from error


def run_bounded_process_tree(
    command: Sequence[str],
    *,
    sample_interval_ms: int = 100,
    sampled_rss_limit_bytes: int = PHASE06_MEMORY_MAX_BYTES,
    timeout_seconds: float = 60.0,
) -> ResourceMeasurement:
    """Run one command in a systemd cgroup-v2 scope and sample aggregate tree RSS."""

    if not command or any(not isinstance(value, str) or not value for value in command):
        raise SchemaError("resource fixture command must be a non-empty argument vector")
    if not 1 <= sample_interval_ms <= 100:
        raise SchemaError("process-tree RSS sample interval must be between 1 and 100 ms")
    if not 1 <= sampled_rss_limit_bytes <= PHASE06_MEMORY_MAX_BYTES:
        raise SchemaError("sampled RSS cap must be positive and no greater than 4 GiB")
    if not 0 < timeout_seconds <= 12 * 60 * 60:
        raise SchemaError("resource fixture timeout is outside the 12-hour wall limit")
    if not (CGROUP_V2_ROOT / "cgroup.controllers").is_file():
        raise IsolationError("host does not expose a cgroup v2 controller hierarchy")

    unit = f"phase06-p0-{uuid.uuid4().hex}.scope"
    argv = [
        "systemd-run",
        "--user",
        "--scope",
        "--unit",
        unit.removesuffix(".scope"),
        "--property=MemoryMax=4294967296",
        "--property=MemorySwapMax=0",
        "--property=CPUQuota=100%",
        "--property=IPAddressDeny=any",
        "--",
        *command,
    ]
    started = time.monotonic()
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except OSError as error:
        raise IsolationError(
            "systemd-run is required for process-tree resource enforcement"
        ) from error

    properties: dict[str, str] = {}
    cgroup_path: Path | None = None
    deadline = started + timeout_seconds
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            properties = _systemctl_show(unit)
        except IsolationError:
            time.sleep(0.005)
            continue
        relative = properties.get("ControlGroup", "")
        if relative:
            candidate = CGROUP_V2_ROOT / relative.lstrip("/")
            if candidate.is_dir():
                cgroup_path = candidate
                break
        time.sleep(0.005)
    if cgroup_path is None:
        try:
            stderr = proc.communicate(timeout=1)[1]
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            raise IsolationError("resource cgroup was not available before process start")
        raise IsolationError(f"resource cgroup did not start: {stderr[-500:]}")

    memory_max = _read_integer(cgroup_path / "memory.max")
    swap_max = _read_integer(cgroup_path / "memory.swap.max")
    try:
        cpu_max = cgroup_path.joinpath("cpu.max").read_text("ascii").strip()
    except OSError as error:
        _kill_scope(unit)
        proc.wait(timeout=5)
        raise IsolationError("cgroup v2 CPU quota is unavailable") from error
    if memory_max != PHASE06_MEMORY_MAX_BYTES or swap_max != 0:
        _kill_scope(unit)
        proc.wait(timeout=5)
        raise IsolationError(
            "systemd did not enforce the required 4 GiB and zero-swap cgroup policy"
        )
    try:
        quota, period = (int(value) for value in cpu_max.split())
    except (TypeError, ValueError) as error:
        _kill_scope(unit)
        proc.wait(timeout=5)
        raise IsolationError("cgroup v2 CPU quota is malformed") from error
    if quota <= 0 or period <= 0 or quota > period:
        _kill_scope(unit)
        proc.wait(timeout=5)
        raise IsolationError("systemd did not enforce a maximum of one CPU")

    interval = min(sample_interval_ms / 1000.0, 0.05)
    next_sample = time.monotonic()
    last_sample_start: float | None = None
    maximum_sample_spacing_ms = 0.0
    rss_peak = 0
    cgroup_peak = 0
    cpu_seconds = 0.0
    timed_out = False
    enforcement_event = None
    while proc.poll() is None:
        now = time.monotonic()
        if now - started > timeout_seconds:
            timed_out = True
            enforcement_event = "wall_timeout"
            _kill_scope(unit)
            break
        if now >= next_sample:
            if last_sample_start is not None:
                maximum_sample_spacing_ms = max(
                    maximum_sample_spacing_ms, (now - last_sample_start) * 1000
                )
            last_sample_start = now
            rss_peak = max(rss_peak, _process_tree_rss_bytes(cgroup_path))
            cgroup_peak = max(cgroup_peak, _read_integer(cgroup_path / "memory.peak"))
            cpu_seconds = max(cpu_seconds, _cgroup_cpu_seconds(cgroup_path))
            if rss_peak > sampled_rss_limit_bytes:
                enforcement_event = "sampled_process_tree_rss_cap_exceeded"
                _kill_scope(unit)
                break
            next_sample = now + interval
        time.sleep(min(0.005, max(0.0005, next_sample - time.monotonic())))

    try:
        returncode = proc.wait(timeout=10)
    except subprocess.TimeoutExpired as error:
        proc.kill()
        proc.wait(timeout=5)
        raise IsolationError(
            "systemd scope client did not exit after workload termination"
        ) from error
    runner_stderr = proc.stderr.read()[-1000:] if proc.stderr is not None else ""
    # Capture the charged peak while the scope is present. A kernel may remove its
    # cgroup immediately after the client exits, so keep every observed peak.
    if cgroup_path.exists():
        try:
            cgroup_peak = max(cgroup_peak, _read_integer(cgroup_path / "memory.peak"))
            rss_peak = max(rss_peak, _process_tree_rss_bytes(cgroup_path))
        except IsolationError:
            # systemd may reap a completed scope between exists() and the read.
            # The final in-loop samples remain valid high-water observations.
            pass
    if timed_out:
        returncode = returncode if returncode != 0 else -signal.SIGKILL
    wall = time.monotonic() - started
    if cgroup_path.exists():
        try:
            cpu_seconds = max(cpu_seconds, _cgroup_cpu_seconds(cgroup_path))
        except IsolationError:
            # Preserve the last cumulative sample if the completed scope vanished.
            pass
    if maximum_sample_spacing_ms > 100.0:
        raise IsolationError("process-tree RSS sampling exceeded the approved 100 ms interval")
    if cgroup_peak <= 0 or rss_peak <= 0 or cpu_seconds <= 0:
        raise IsolationError(
            "resource evidence is incomplete: RSS, cgroup peak, or CPU was not measured"
        )
    if returncode != 0 and enforcement_event is None:
        detail = runner_stderr.strip()
        raise IsolationError(
            f"isolated workload exited with status {returncode}" + (f": {detail}" if detail else "")
        )
    return ResourceMeasurement(
        command=tuple(command),
        cgroup_path="/" + str(cgroup_path.relative_to(CGROUP_V2_ROOT)),
        cgroup_memory_max_bytes=memory_max,
        cgroup_memory_swap_max_bytes=swap_max,
        sampled_process_tree_rss_peak_bytes=rss_peak,
        cgroup_memory_peak_bytes=cgroup_peak,
        sample_interval_ms=round(maximum_sample_spacing_ms or sample_interval_ms, 1),
        descendant_inclusion="cgroup.procs plus recursively enumerated /proc task children; VmRSS summed once per PID",
        rss_measurement_semantics="sampled aggregate process-tree VmRSS high-water mark at the reported cadence",
        cgroup_peak_semantics="cgroup-v2 memory.peak charged-memory high-water mark; reported separately from summed process RSS",
        cpu_measurement_semantics="largest observed cumulative cgroup-v2 cpu.stat usage_usec value; final read included when the scope remains present",
        cgroup_cpu_max=cpu_max,
        network_policy=(
            "systemd IPAddressDeny=any plus bwrap --unshare-net in command"
            if command[0] == "bwrap" and "--unshare-net" in command
            else "systemd IPAddressDeny=any only; local-socket isolation not established by helper"
        ),
        wall_seconds=wall,
        cpu_seconds=cpu_seconds,
        exit_code=returncode,
        enforcement_event=enforcement_event,
    )
