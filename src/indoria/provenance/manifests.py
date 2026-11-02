from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def utcnow():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def source_identity(root: Path) -> dict:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"head": head, "dirty": dirty, "revision_status": "git"}
    except (OSError, subprocess.CalledProcessError):
        names = [
            *root.glob("src/indoria/**/*.py"),
            root / "tools/build_phase00_fixture.py",
            root / "pyproject.toml",
            root / ".python-version",
            root / "uv.lock",
        ]
        return {
            "head": None,
            "dirty": None,
            "revision_status": "unavailable_not_git",
            "source_hashes": {
                p.relative_to(root).as_posix(): sha256_file(p)[0] for p in names if p.is_file()
            },
        }


def begin(root: Path, run: Path, cfg, command: str, args: dict) -> dict:
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(
        json.dumps(
            {
                "plan_id": cfg.plan_id,
                "plan_sha256": cfg.plan_sha256,
                "config_sha256": sha256_file(root / "configs/phase00.toml")[0],
            },
            sort_keys=True,
        )
        + "\n"
    )
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "source": source_identity(root),
        "uv_lock_sha256": sha256_file(root / "uv.lock")[0] if (root / "uv.lock").exists() else None,
        "plan_id": cfg.plan_id,
        "plan_sha256": cfg.plan_sha256,
    }
    (run / "environment.json").write_text(json.dumps(env, sort_keys=True) + "\n")
    m = {
        "schema_version": 1,
        "status": "running",
        "run_id": run.name,
        "command": command,
        "arguments": args,
        "started_at_utc": utcnow(),
        "config_sha256": sha256_file(run / "config.json")[0],
        "inputs": [],
        "outputs": [],
        "parents": [],
        "warnings": [],
    }
    atomic_json(run / "manifest.json", m)
    return m


def finish(run: Path, m: dict, status: str, *, error_code=None) -> None:
    m.update(
        status=status,
        finished_at_utc=utcnow(),
        error_code=error_code,
        outputs=[
            {"path": p.name, "sha256": sha256_file(p)[0], "size_bytes": p.stat().st_size}
            for p in run.iterdir()
            if p.name not in ("manifest.json", "events.jsonl") and p.is_file()
        ],
    )
    atomic_json(run / "manifest.json", m)


def verify_manifest(path: Path, workspace: Path) -> dict:
    m = json.loads(path.read_text())
    if m.get("schema_version") != 1 or m.get("status") != "success" or not m.get("outputs"):
        raise ValueError("incomplete or unsupported manifest")
    for item in m["outputs"]:
        p = (path.parent / item["path"]).resolve()
        p.relative_to(workspace.resolve())
        if sha256_file(p) != (item["sha256"], item["size_bytes"]):
            raise ValueError("manifest output mismatch")
    return m
