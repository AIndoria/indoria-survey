from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import SEARCH, QuerySpec, ScienceExposure, parse_csv, query_params
from indoria.config import load_config
from indoria.images.fits import inspect
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import begin, finish, verify_manifest
from indoria.provenance.storage import WriterLock


def main() -> None:
    p = argparse.ArgumentParser(prog="indoria")
    p.add_argument("--workspace", type=Path, default=Path("."))
    p.add_argument("--config", type=Path, default=Path("configs/phase00.toml"))
    p.add_argument("--run-id")
    p.add_argument("--debug", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("query", "fetch"):
        c = sub.add_parser(command)
        c.add_argument("--offline", action="store_true")
        c.add_argument("--refresh", action="store_true")
    sub.choices["fetch"].add_argument("--query-run", required=True)
    sub.choices["fetch"].add_argument("--row", type=int, default=0)
    i = sub.add_parser("inspect")
    i.add_argument("--fits", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--manifest", required=True)
    a = p.parse_args()
    root = a.workspace.resolve()
    cp = (root / a.config).resolve()
    cp.relative_to(root)
    cfg = load_config(cp, root)
    runid = a.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", runid):
        raise SystemExit("invalid run id")
    run = (cfg.runs / runid).resolve()
    run.relative_to(root)
    try:
        with WriterLock(root):
            manifest = begin(
                root,
                run,
                cfg,
                a.command,
                vars(a) | {"workspace": ".", "config": a.config.as_posix()},
            )
            try:
                if a.command == "query":
                    q = cfg.query
                    spec = QuerySpec(
                        float(q["ra_deg"]),
                        float(q["dec_deg"]),
                        datetime.fromisoformat(q["start_utc"]),
                        datetime.fromisoformat(q["end_utc"]),
                        *[q.get(k) for k in ("field", "ccdid", "qid", "filtercode", "filefracday")],
                    )
                    client = ArchiveClient(
                        root,
                        cfg.raw,
                        cfg.cache,
                        user_agent=cfg.network["user_agent"],
                        attempts=cfg.network["attempts"],
                        interval=cfg.network["interval_seconds"],
                        timeout=cfg.network["query_timeout_seconds"],
                        max_bytes=cfg.network["max_query_bytes"],
                        metadata_ttl=cfg.network["metadata_ttl_seconds"],
                    )
                    path, digest, size = asyncio.run(
                        client.get(SEARCH, query_params(spec), offline=a.offline, refresh=a.refresh)
                    )
                    rows = parse_csv(path.read_bytes())
                    out = {
                        "rows": [x.row for x in rows],
                        "metadata": client.last_evidence,
                        "metadata_sha256": digest,
                        "metadata_size_bytes": size,
                        "count": len(rows),
                    }
                    dest = run / "query.json"
                    dest.write_text(json.dumps(out, sort_keys=True) + "\n")
                elif a.command == "fetch":
                    parent = (root / a.query_run).resolve()
                    parent.relative_to(root)
                    pm = verify_manifest(parent / "manifest.json", root)
                    q = json.loads((parent / "query.json").read_text())
                    row = q["rows"][a.row]
                    exp = ScienceExposure(row)
                    client = ArchiveClient(
                        root,
                        cfg.raw,
                        cfg.cache,
                        user_agent=cfg.network["user_agent"],
                        attempts=cfg.network["attempts"],
                        interval=cfg.network["interval_seconds"],
                        timeout=cfg.network["product_timeout_seconds"],
                        max_bytes=cfg.network["max_product_bytes"],
                    )
                    path, digest, size = asyncio.run(
                        client.get(
                            exp.product_url,
                            offline=a.offline,
                            refresh=a.refresh,
                            media_type="application/fits",
                            kind="science_full",
                        )
                    )
                    out = {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": digest,
                        "size_bytes": size,
                        "inspection": inspect(path, row),
                        "source_url": exp.product_url,
                        "metadata_row": row,
                        "query_manifest_sha256": sha256_file(parent / "manifest.json")[0],
                        "product_request": client.last_evidence,
                    }
                    dest = run / "inspection.json"
                    dest.write_text(json.dumps(out, sort_keys=True) + "\n")
                    manifest["parents"] = [
                        {
                            "path": parent.relative_to(root).as_posix(),
                            "manifest_sha256": sha256_file(parent / "manifest.json")[0],
                        }
                    ]
                elif a.command == "inspect":
                    path = (root / a.fits).resolve()
                    path.relative_to(root)
                    out = {"sha256": sha256_file(path)[0], "inspection": inspect(path)}
                    dest = run / "inspection.json"
                    dest.write_text(json.dumps(out, sort_keys=True) + "\n")
                else:
                    path = (root / a.manifest).resolve()
                    path.relative_to(root)
                    if (
                        path.name == "manifest.json"
                        and json.loads(path.read_text()).get("manifest_type") == "fixture"
                    ):
                        data = json.loads(path.read_text())
                        base = path.parent
                        for name, info in data["files"].items():
                            if sha256_file(base / name) != (info["sha256"], info["size_bytes"]):
                                raise ValueError("fixture integrity failure")
                        out = {
                            "fixture": data["fixture"],
                            "inspection": inspect(base / "science-32.fits", data["metadata_row"]),
                        }
                    else:
                        pm = verify_manifest(path, root)
                        for parent_ref in pm.get("parents", []):
                            parent_path = (root / parent_ref["path"]).resolve()
                            parent_path.relative_to(root)
                            parent_manifest = parent_path / "manifest.json"
                            verify_manifest(parent_manifest, root)
                            if sha256_file(parent_manifest)[0] != parent_ref["manifest_sha256"]:
                                raise ValueError("parent manifest digest mismatch")
                        ip = path.parent / "inspection.json"
                        data = json.loads(ip.read_text())
                        fits_path = (root / data["path"]).resolve()
                        fits_path.relative_to(root)
                        if sha256_file(fits_path) != (data["sha256"], data["size_bytes"]):
                            raise ValueError("input artifact integrity failure")
                        out = {"inspection": inspect(fits_path, data["metadata_row"])}
                        if (
                            data.get("query_manifest_sha256")
                            and sha256_file((root / pm["parents"][0]["path"]) / "manifest.json")[0]
                            != data["query_manifest_sha256"]
                        ):
                            raise ValueError("parent query manifest mismatch")
                    dest = run / "inspection.json"
                    dest.write_text(json.dumps(out, sort_keys=True) + "\n")
                finish(run, manifest, "success")
                print(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "status": "success",
                            "run_path": run.relative_to(root).as_posix(),
                            "result": out,
                        },
                        sort_keys=True,
                    )
                )
            except BaseException as exc:
                try:
                    finish(
                        run, manifest, "failed", error_code=getattr(exc, "code", type(exc).__name__)
                    )
                except OSError:
                    pass
                try:
                    (run / "failure.json").write_text(
                        json.dumps(
                            {"error": type(exc).__name__, "message": str(exc)}, sort_keys=True
                        )
                        + "\n"
                    )
                except OSError:
                    pass
                raise
    except KeyboardInterrupt:
        print(json.dumps({"status": "interrupted", "error": "interrupted"}), file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:  # noqa: BLE001 - CLI boundary maps expected domain and unexpected failures
        code = getattr(exc, "code", "internal_error")
        exitcode = getattr(exc, "exit_code", 1)
        print(
            json.dumps(
                {"schema_version": 1, "status": "failed", "error": code, "message": str(exc)}
            ),
            file=sys.stderr,
        )
        raise SystemExit(exitcode)
