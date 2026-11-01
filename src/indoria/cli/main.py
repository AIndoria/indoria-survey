from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import SEARCH, QuerySpec, ScienceExposure, parse_csv, query_params
from indoria.config import load_config
from indoria.images.fits import inspect
from indoria.provenance.hashing import sha256_file


def main() -> None:
    p = argparse.ArgumentParser(prog="indoria")
    p.add_argument("--workspace", type=Path, default=Path("."))
    p.add_argument("--config", type=Path, default=Path("configs/phase00.toml"))
    p.add_argument("--run-id")
    p.add_argument("--debug", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("query")
    q.add_argument("--offline", action="store_true")
    q.add_argument("--refresh", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("--query-run", required=True)
    f.add_argument("--row", type=int, default=0)
    f.add_argument("--offline", action="store_true")
    f.add_argument("--refresh", action="store_true")
    i = sub.add_parser("inspect")
    i.add_argument("--fits", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--manifest", required=True)
    a = p.parse_args()
    ws = a.workspace.resolve()
    cfgpath = (ws / a.config).resolve()
    cfg = load_config(cfgpath, ws)
    runid = a.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run = cfg.runs / runid
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(
        json.dumps(
            {
                "plan_id": cfg.plan_id,
                "plan_sha256": cfg.plan_sha256,
                "config_sha256": sha256_file(cfgpath)[0],
            },
            sort_keys=True,
        )
        + "\n"
    )
    try:
        if a.command == "query":
            x = cfg.query
            spec = QuerySpec(
                float(x["ra_deg"]),
                float(x["dec_deg"]),
                datetime.fromisoformat(x["start_utc"]),
                datetime.fromisoformat(x["end_utc"]),
                *[x.get(k) for k in ("field", "ccdid", "qid", "filtercode", "filefracday")],
            )
            client = ArchiveClient(
                ws,
                cfg.raw,
                cfg.cache,
                user_agent=cfg.network["user_agent"],
                attempts=cfg.network["attempts"],
                interval=cfg.network["interval_seconds"],
                timeout=cfg.network["query_timeout_seconds"],
                max_bytes=cfg.network["max_query_bytes"],
            )
            path, digest, size = asyncio.run(
                client.get(SEARCH, query_params(spec), offline=a.offline, refresh=a.refresh)
            )
            rows = parse_csv(path.read_bytes())
            out = {
                "rows": [e.row for e in rows],
                "metadata_sha256": digest,
                "metadata_size_bytes": size,
            }
            name = "query.json"
        elif a.command == "fetch":
            parent = (ws / a.query_run).resolve()
            parent.relative_to(ws)
            qdata = json.loads((parent / "query.json").read_text())
            row = qdata["rows"][a.row]
            url = ScienceExposure(row).product_url
            client = ArchiveClient(
                ws,
                cfg.raw,
                cfg.cache,
                user_agent=cfg.network["user_agent"],
                attempts=cfg.network["attempts"],
                interval=cfg.network["interval_seconds"],
                timeout=cfg.network["product_timeout_seconds"],
                max_bytes=cfg.network["max_product_bytes"],
            )
            path, digest, size = asyncio.run(client.get(url, offline=a.offline, refresh=a.refresh))
            out = {
                "path": path.relative_to(ws).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "inspection": inspect(path),
                "source_url": url,
            }
            name = "inspection.json"
        elif a.command in ("inspect", "replay"):
            path = (ws / (a.fits if a.command == "inspect" else a.manifest)).resolve()
            path.relative_to(ws)
            if a.command == "replay":
                data = json.loads(path.read_text())
                path = (ws / data["path"]).resolve()
                path.relative_to(ws)
                h, n = sha256_file(path)
                if h != data["sha256"] or n != data["size_bytes"]:
                    raise ValueError("artifact integrity mismatch")
            out = inspect(path)
            name = "inspection.json"
        else:
            raise ValueError("unsupported command")
        (run / name).write_text(json.dumps(out, sort_keys=True) + "\n")
        (run / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "success",
                    "plan_id": cfg.plan_id,
                    "plan_sha256": cfg.plan_sha256,
                    "run_id": runid,
                    "result_file": name,
                },
                sort_keys=True,
            )
            + "\n"
        )
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "success",
                    "run_path": run.relative_to(ws).as_posix(),
                    "result": out,
                },
                sort_keys=True,
            )
        )
    except (ValueError, OSError, RuntimeError, IndexError, KeyError) as exc:
        (run / "failure.json").write_text(
            json.dumps({"error": type(exc).__name__, "message": str(exc)}, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "failed",
                    "run_path": run.relative_to(ws).as_posix(),
                    "error": type(exc).__name__,
                    "message": str(exc),
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(3)
