from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    plan_id: str
    plan_sha256: str
    raw: Path
    cache: Path
    fixtures: Path
    runs: Path
    query: dict
    network: dict


def load_config(path: Path, workspace: Path) -> AppConfig:
    root = workspace.resolve()
    raw = tomllib.loads(path.read_text())
    if set(raw) != {"plan_id", "plan_sha256", "paths", "query", "network"}:
        raise ValueError("invalid top-level config keys")
    pid, digest = raw["plan_id"], raw["plan_sha256"]
    if (
        pid != "phase-00"
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("invalid plan identity")
    sections = {
        "paths": {"raw", "cache", "fixtures", "runs"},
        "network": {
            "user_agent",
            "attempts",
            "interval_seconds",
            "query_timeout_seconds",
            "product_timeout_seconds",
            "max_query_bytes",
            "max_product_bytes",
            "metadata_ttl_seconds",
        },
        "query": {
            "ra_deg",
            "dec_deg",
            "start_utc",
            "end_utc",
            "field",
            "ccdid",
            "qid",
            "filtercode",
            "filefracday",
        },
    }
    for name, keys in sections.items():
        if not isinstance(raw[name], dict) or set(raw[name]) != keys:
            raise ValueError(f"invalid {name} keys")
    roots = []
    for key in ("raw", "cache", "fixtures", "runs"):
        val = Path(raw["paths"][key])
        if val.is_absolute() or ".." in val.parts:
            raise ValueError("paths must be relative and contain no parent traversal")
        dest = (root / val).resolve()
        dest.relative_to(root)
        roots.append(dest)
    for i, a in enumerate(roots):
        for b in roots[i + 1 :]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("configured paths overlap")
    q = raw["query"]
    ra = float(q["ra_deg"])
    dec = float(q["dec_deg"])
    if not math.isfinite(ra) or not 0 <= ra < 360 or not math.isfinite(dec) or not -90 <= dec <= 90:
        raise ValueError("invalid finite ICRS coordinates")
    dates = []
    for key in ("start_utc", "end_utc"):
        d = datetime.fromisoformat(q[key])
        if d.utcoffset() != datetime.now(UTC).utcoffset():
            raise ValueError("timestamps must be UTC")
        dates.append(d)
    if dates[1] <= dates[0] or (dates[1] - dates[0]).total_seconds() > 86400:
        raise ValueError("invalid UTC window")
    if q["field"] is not None and not 1 <= int(q["field"]) <= 999999:
        raise ValueError("invalid field")
    if q["ccdid"] is not None and not 1 <= int(q["ccdid"]) <= 16:
        raise ValueError("invalid ccdid")
    if q["qid"] is not None and not 1 <= int(q["qid"]) <= 4:
        raise ValueError("invalid qid")
    if q["filtercode"] not in (None, "zg", "zr", "zi"):
        raise ValueError("invalid filtercode")
    if q["filefracday"] is not None and (
        len(q["filefracday"]) != 14 or not q["filefracday"].isdigit()
    ):
        raise ValueError("invalid filefracday")
    n = raw["network"]
    caps = {
        "attempts": 3,
        "interval_seconds": 1.0,
        "query_timeout_seconds": 60,
        "product_timeout_seconds": 180,
        "max_query_bytes": 2097152,
        "max_product_bytes": 134217728,
        "metadata_ttl_seconds": 86400,
    }
    for key, limit in caps.items():
        v = n[key]
        if isinstance(limit, float):
            valid = 0 <= float(v) <= limit
        else:
            valid = 0 < int(v) <= limit
        if not valid:
            raise ValueError(f"network bound exceeded: {key}")
    if (
        "password" in json.dumps(raw).lower()
        or "token" in json.dumps(raw).lower()
        or "authorization" in json.dumps(raw).lower()
    ):
        raise ValueError("credential-like config is forbidden")
    return AppConfig(pid, digest, *roots, q, n)


def digest_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
