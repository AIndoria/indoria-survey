#!/usr/bin/env python
"""Derive the full archive-search batch schedule (A1, A2, ...) from the retained pools, the base exclusion manifest and the campaign seed.

Pure function of its inputs: reads only local metadata pools and the exclusion manifest. No pixels, catalogs, truth or results. The
schedule is committed before any archive-search pixel opens; later freezes are verified against it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from indoria.discovery import archive_search, exclusions
from indoria.discovery.selection import archive_rule

ROOT = Path(__file__).resolve().parents[1]


def pools_block() -> list[dict]:
    return [{"path": rel, "sha256": archive_search.sha256_file(ROOT / rel)} for rel in archive_search.ARCHIVE_POOL_PATHS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-exclusions", required=True)
    ap.add_argument("--campaign-seed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-exclusions", nargs=2, metavar=("K", "OUT"), help="also write the exclusion manifest for batch K (base + batches < K)")
    args = ap.parse_args()
    base = json.loads(Path(args.base_exclusions).read_text())
    if exclusions.digest(base) != base["sha256"]:
        raise SystemExit("base exclusion manifest digest mismatch")
    pins = [{"path": p["path"], "sha256": p["sha256"]} for p in pools_block()]
    pools = [{**p, "rows": len(json.loads((ROOT / p["path"]).read_text()))} for p in pins]
    rows = archive_search.load_pools(pools, ROOT)
    base_ids, base_fns = {str(e) for e in base["exposure_ids"]}, {tuple(x) for x in base["field_nights"]}
    batches = archive_search.derive_schedule(rows, args.campaign_seed, archive_rule(), base_ids, base_fns)
    schedule = {"schema": archive_search.SCHEDULE_SCHEMA, "campaign_id": archive_search.CAMPAIGN_ID, "campaign_seed": args.campaign_seed,
                "base_exclusion_manifest_sha256": base["sha256"], "pools": pools,
                "nominal_targets": list(archive_rule().galactic_targets), "batches": batches,
                "totals": {"batches": len(batches) - (1 if batches[-1]["status"] == "EXHAUSTED" else 0),
                           "windows": sum(b["windows"] for b in batches),
                           "fallback_batches": [b["batch"] for b in batches if b["fallback_applied"] and b["status"] != "EXHAUSTED"]}}
    Path(args.out).write_text(json.dumps(schedule, indent=1, sort_keys=True))
    if args.batch_exclusions:
        k = int(args.batch_exclusions[0])
        ids, fns = archive_search.exclusions_before_batch(batches, k, base_ids, base_fns)
        manifest = {"exposure_ids": sorted(ids), "field_nights": sorted([list(x) for x in fns]), "source_files": base["source_files"],
                    "derived_from": {"base_sha256": base["sha256"], "archive_batches_excluded": list(range(1, k)), "campaign_seed": args.campaign_seed}}
        manifest["sha256"] = exclusions.digest(manifest)
        Path(args.batch_exclusions[1]).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(json.dumps({"schedule_sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest(), **schedule["totals"]}))


if __name__ == "__main__":
    main()
