from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    plan_id: str
    plan_sha256: str
    raw: Path
    cache: Path
    fixtures: Path
    runs: Path
    query: dict[str, object]
    network: dict[str, object]


def load_config(path: Path, workspace: Path) -> AppConfig:
    raw = tomllib.loads(path.read_text())
    if set(raw) != {"plan_id", "plan_sha256", "paths", "query", "network"}:
        raise ValueError("invalid config keys")
    pid, digest = raw["plan_id"], raw["plan_sha256"]
    if (
        not isinstance(pid, str)
        or not pid
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("invalid plan identity")
    roots: list[Path] = []
    for key in ("raw", "cache", "fixtures", "runs"):
        value = Path(raw["paths"][key])
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("paths must be portable workspace-relative paths")
        resolved = (workspace / value).resolve()
        resolved.relative_to(workspace.resolve())
        roots.append(resolved)
    if len(set(roots)) != len(roots):
        raise ValueError("paths must be distinct")
    query = raw["query"]
    for k, lo, hi in (("ra_deg", 0, 360), ("dec_deg", -90, 90)):
        if not lo <= float(query[k]) <= hi or (k == "ra_deg" and float(query[k]) == 360):
            raise ValueError(f"invalid {k}")
    start, end = (
        datetime.fromisoformat(str(query["start_utc"])),
        datetime.fromisoformat(str(query["end_utc"])),
    )
    if (
        start.utcoffset() is None
        or end.utcoffset() is None
        or end <= start
        or (end - start).total_seconds() > 86400
    ):
        raise ValueError("invalid UTC query window")
    return AppConfig(pid, digest, *roots, query, raw["network"])


def digest_json(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(body).hexdigest()
