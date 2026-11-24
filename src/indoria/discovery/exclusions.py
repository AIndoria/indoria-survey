"""Previously exposed exposures and field-nights (development data, permanently excluded)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from astropy.time import Time


def collect_exposed(root: Path) -> dict:
    ids, field_nights, sources = set(), set(), []
    for path in sorted(root.glob("data/**/observation-set*.json")):
        try:
            obs = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for ex in obs.get("exposures", []):
            row = ex.get("row") or {}
            eid = str(ex.get("exposure_id") or row.get("expid") or "")
            if eid:
                ids.add(eid)
            if row.get("field") and (row.get("obsjd") or row.get("obsdate")):
                jd = float(row["obsjd"]) if row.get("obsjd") else Time(row["obsdate"].replace(" ", "T")[:19], scale="utc").jd
                field_nights.add((str(int(row["field"])), str(math.floor(jd))))  # same night key as selection
        sources.append(str(path.relative_to(root)))
    manifest = {"exposure_ids": sorted(ids, key=int), "field_nights": sorted([list(x) for x in field_nights]), "source_files": len(sources)}
    manifest["sha256"] = digest(manifest)
    return manifest


def digest(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
