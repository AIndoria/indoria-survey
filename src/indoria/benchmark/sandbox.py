"""Rootless bubblewrap launcher for the truth-blind runner."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class SandboxError(RuntimeError):
    pass


def bwrap_command(
    bundle: Path,
    output: Path,
    source: Path,
    python: str,
    config: str,
    observations: str,
    run_id: str,
) -> list[str]:
    if bundle.is_symlink() or output.is_symlink() or source.is_symlink():
        raise SandboxError("sandbox roots may not be symlinks")
    bundle = bundle.resolve(strict=True)
    output = output.resolve()
    source = source.resolve(strict=True)
    py_original = Path(python).absolute()
    venv_python = source / ".venv/bin/python"
    if py_original != venv_python or not venv_python.exists():
        raise SandboxError("runner must use the code checkout's isolated .venv interpreter")
    py_target = venv_python.resolve(strict=True)
    if not any(py_target.is_relative_to(base) for base in (source / ".venv", Path("/usr"))):
        raise SandboxError("venv interpreter target escapes approved runtime roots")
    if not (bundle / "runs").is_dir() or any((bundle / "runs").iterdir()):
        raise SandboxError("bundle must provide an empty runs mountpoint")
    if output == bundle or output.is_relative_to(bundle):
        raise SandboxError("writable output must be separate from the read-only bundle")
    if (
        not (bundle / "data").is_dir()
        or not (bundle / "configs/phase02/detect-link.toml").is_file()
    ):
        raise SandboxError("invalid sanitized benchmark bundle")
    if not (bundle / observations).is_file() or not (bundle / config).is_file():
        raise SandboxError("bundle input is missing")
    exe = shutil.which("bwrap")
    if not exe:
        raise SandboxError("bubblewrap unavailable")
    # Bind only runtime system trees, code, one sanitized bundle, and result directory.
    cmd = [exe, "--die-with-parent", "--unshare-all", "--ro-bind", "/usr", "/usr"]
    # The host uses usr-merged system paths. Create only the conventional
    # symlinks needed by the dynamic loader; do not bind host /home or /.
    output_workspace_data = output / "data"
    output_workspace_data.mkdir(parents=True, exist_ok=True)
    (output / "runs").mkdir(exist_ok=True)
    data_children = []
    for child in sorted((bundle / "data").iterdir()):
        if child.is_symlink() or not child.is_dir():
            raise SandboxError("bundle data must contain only explicit directories")
        data_children.append(child)
        (output_workspace_data / child.name).mkdir(exist_ok=True)
    cmd += [
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
    ]
    if Path("/etc/ld.so.cache").is_file():
        cmd += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    if Path("/etc/localtime").is_file():
        cmd += ["--ro-bind", "/etc/localtime", "/etc/localtime"]
    cmd += [
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/app",
        "--dir",
        "/app/src",
        "--ro-bind",
        str(source / "src/indoria"),
        "/app/src/indoria",
        "--ro-bind",
        str(source / ".venv"),
        "/app/.venv",
        "--dir",
        "/bundle",
        "--bind",
        str(output),
        "/bundle/output",
        "--symlink",
        "output/runs",
        "/bundle/runs",
        "--symlink",
        "output/data",
        "/bundle/data",
        "--dir",
        "/bundle/configs",
        "--ro-bind",
        str(bundle / "configs"),
        "/bundle/configs",
        "--dir",
        "/input",
        "--ro-bind",
        str(bundle),
        "/input",
        *[
            arg
            for child in data_children
            for arg in (
                "--ro-bind",
                str(child),
                f"/bundle/output/data/{child.name}",
            )
        ],
        "--dir",
        "/home",
        "--dir",
        "/home/runner",
        "--setenv",
        "HOME",
        "/home/runner",
        "--setenv",
        "PYTHONPATH",
        "/app/src",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--chdir",
        "/app",
        "--",
        "/app/.venv/bin/python",
        "-m",
        "indoria",
        "--workspace",
        "/bundle",
        "--run-id",
        run_id,
        "motion",
        "detect-link",
        "--config",
        config,
        "--observations",
        observations,
    ]
    return cmd


def run_blind_case(
    bundle: Path,
    output: Path,
    source: Path,
    python: str,
    config: str,
    observations: str,
    run_id: str,
    timeout: int = 900,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    cmd = bwrap_command(bundle, output, source, python, config, observations, run_id)
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
    }
    try:
        p = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as e:
        return {
            "status": "failed",
            "failure": "deadline",
            "stdout": e.stdout or "",
            "stderr": e.stderr or "",
            "command": cmd,
        }
    return {
        "status": "success" if p.returncode == 0 else "failed",
        "exit_code": p.returncode,
        "stdout": p.stdout,
        "stderr": p.stderr,
        "command": cmd,
    }
