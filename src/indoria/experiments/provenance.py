"""Deterministic source and environment identity for Phase 02 experiments."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path

from indoria import __version__
from indoria.provenance.hashing import sha256_file


def source_identity(root: Path) -> dict:
    files = [
        *root.glob("src/indoria/**/*.py"),
        *root.glob("configs/phase02/*.toml"),
        *root.glob("tests/unit/test_motion*.py"),
        root / "pyproject.toml",
        root / "uv.lock",
        root / ".gitignore",
        root / "README.md",
        root / "docs/phase02.md",
        root / "tools/build_phase02_fixtures.py",
    ]
    files = sorted(set(files))
    inventory = {p.relative_to(root).as_posix(): sha256_file(p)[0] for p in files if p.is_file()}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, None
    return {"git_head": head, "git_dirty": dirty, "source_inventory": inventory}


def environment_identity(root: Path) -> dict:
    dependencies = {}
    for name in ("httpx", "astropy", "numpy", "scipy", "sep", "pillow"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    lock = root / "uv.lock"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "indoria_version": __version__,
        "dependencies": dependencies,
        "uv_lock_sha256": sha256_file(lock)[0] if lock.is_file() else None,
        "machine": platform.machine(),
    }
