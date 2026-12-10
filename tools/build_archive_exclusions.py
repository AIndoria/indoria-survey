#!/usr/bin/env python
"""Build the V8 exclusion manifest for the retrospective archive search: the V7 manifest (development data and the Rev-10
governed exposures) plus the exposures of the forensic cutouts of field 283. Metadata and local files only; no network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.discovery import exclusions
from indoria.discovery.selection import palomar_night_key

# Exposures of the forensic cutouts of field 283 (opened outside any governed run); consumed for archive-search purposes.
FORENSIC_EXPOSURE_IDS = ("127337723", "128729228", "169616869", "243321013", "308637571")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", required=True)
    ap.add_argument("--pool", action="append", required=True, help="retained pool.json (repeatable)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    v7 = json.loads(Path(args.v7).read_text())
    if exclusions.digest(v7) != v7["sha256"]:
        raise SystemExit("V7 manifest digest mismatch")
    by_expid = {}
    for p in args.pool:
        for r in json.loads(Path(p).read_text()):
            by_expid[r["expid"]] = r
    missing = [e for e in FORENSIC_EXPOSURE_IDS if e not in by_expid]
    if missing:
        raise SystemExit(f"forensic exposures not in the retained pools: {missing}")
    ids = {str(e) for e in v7["exposure_ids"]} | set(FORENSIC_EXPOSURE_IDS)
    fns = {tuple(x) for x in v7["field_nights"]} | {(str(int(by_expid[e]["field"])), palomar_night_key(float(by_expid[e]["obsjd"])))
                                                   for e in FORENSIC_EXPOSURE_IDS}
    manifest = {"exposure_ids": sorted(ids), "field_nights": sorted([list(x) for x in fns]), "source_files": v7["source_files"],
                "derived_from": {"v7_sha256": v7["sha256"], "forensic_exposure_ids": list(FORENSIC_EXPOSURE_IDS)}}
    manifest["sha256"] = exclusions.digest(manifest)
    Path(args.out).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(json.dumps({"exposures": len(ids), "field_nights": len(fns), "sha256": manifest["sha256"]}))


if __name__ == "__main__":
    main()
