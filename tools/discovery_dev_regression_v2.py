#!/usr/bin/env python
"""Development regression through the PRODUCTION execution path (workers, seals, truth gate, scoring).

DEVELOPMENT DATA ONLY: every window here was inspected in earlier phases or the audit. Products come from
the local archive copies through the offline-fixture acquisition mode; truth is the real comprehensive
SkyBoT provider run on these already-exposed windows. Nothing here is prospective evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from indoria.discovery.execution import ARMS, Audit, write_text
from indoria.discovery.finalization import evaluate_outputs
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.scoring import sep_arcsec
from indoria.discovery.truth_provider import default_transport

ROOT = Path(__file__).resolve().parents[1]
DEV = {"A_false": "8725c120771c09b0c11e20d8", "B_false": "1249dd936a4c5c5c93c1ca49", "K1_34595": "df187a8f9c6a08f8e9a54d10",
       "K2_10873": "ba15a8a9c1aeefe65824c41f", "M_102626": "dd3624eb35427260cd90c1d4", "C1_69471": "07bb2397dcfb5b7c60b71de5",
       "C2_126731": "d32bc400db2f8b65441e6a6d", "C3_5796": "c172f57498f93e552ca4c395"}


def obs_path(case):
    for v in ("v4", "v3"):
        p = ROOT / f"data/derived/phase05/blind-v1-execution-{v}/bundles/{case}/data/derived/phase03/observation-set.json"
        if p.exists():
            return p
    raise FileNotFoundError(case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", nargs="*", default=list(DEV))
    args = ap.parse_args()
    out = Path(args.out)
    fixture = out / "fixture-root"
    fixture.mkdir(parents=True, exist_ok=True)
    results = {r["case_id"]: r["window_id"] for r in (json.loads(p.read_text()) for p in (ROOT / "data/derived/phase05/blind-v1-execution-v4/results").glob("*.json"))}
    windows = []
    for label in args.windows:
        case = DEV[label]
        obs = json.loads(obs_path(case).read_text())
        rows = []
        for ex in obs["exposures"]:
            row = dict(ex["row"])
            sci = ROOT / ex["science"]["path"]
            for src in (sci, ROOT / ex["mask"]["path"], ROOT / f"data/derived/discovery-dev/armb/{case}/{sci.name.replace('sciimg.fits', 'scimrefdiffimg.fits.fz')}"):
                link = fixture / src.name
                if not link.exists():
                    os.symlink(src, link)
            row["expid"] = str(ex["exposure_id"])
            rows.append(row)
        windows.append({"label": label, "window_id": results[case], "rows": rows})
    selection = {"status": "SELECTED", "windows": windows, "kind": "development-regression"}
    write_text(out / "selection" / "selection-manifest.json", canonical(selection), readonly=True)
    audit = Audit(out / "audit.jsonl")
    audit.event("start", mode="development_regression")
    for w in windows:
        proc = subprocess.run([sys.executable, "-m", "indoria.discovery.window_worker", "--out", str(out), "--window-id", w["window_id"],
                               "--offline-fixture-root", str(fixture)], capture_output=True, text=True)
        audit.event("window_worker", window_id=w["window_id"], returncode=proc.returncode)
        print(w["label"], "worker rc", proc.returncode, proc.stderr[-300:], flush=True)
    transport = default_transport()
    result = evaluate_outputs(out, selection, transport)
    # ---- provider validation against the retained (20-per-window) Horizons inventory
    inventory = json.loads((ROOT / "data/derived/phase05/truth-v1/truth-inventory.json").read_text())
    by_window = {}
    for ow in inventory["object_windows"]:
        by_window.setdefault(ow["window_id"], []).append(ow)
    validation = {}
    for w in windows:
        wid = w["window_id"]
        from indoria.discovery.finalization import truth_windows_from_geometry
        from indoria.discovery.truth_provider import SkybotTruthProvider
        provider = SkybotTruthProvider(truth_windows_from_geometry(out, [wid]), transport, out / "truth" / "raw")
        truth = provider.query(wid)
        have = {o.key: o for o in truth.objects}
        rec = by_window.get(wid, [])
        missing, deltas = [], []
        for ow in rec:
            key = f"num:{ow['object_number']}"
            if key not in have:
                missing.append(ow["object_number"])
                continue
            for x in ow["truth_record"]["exposures"]:
                eid = str(x["exposure_id"])
                if eid in have[key].positions:
                    mp = x["midpoint_prediction"]
                    deltas.append(sep_arcsec(mp["ra_deg"], mp["dec_deg"], *have[key].positions[eid]))
        validation[w["label"]] = {"provider_objects": len(truth.objects), "by_kind": truth.coverage_certificate["objects_by_kind"],
                                  "coverage_complete": truth.coverage_complete, "retained_inventory_objects": len(rec),
                                  "retained_objects_missing_from_provider": missing,
                                  "position_delta_arcsec_vs_horizons": {"n": len(deltas), "median": float(np.median(deltas)) if deltas else None,
                                                                        "p95": float(np.percentile(deltas, 95)) if deltas else None,
                                                                        "max": float(np.max(deltas)) if deltas else None},
                                  "positional_error_gt_2": truth.coverage_certificate["positional_error_arcsec_gt_2"]}
        print(w["label"], validation[w["label"]], flush=True)
    summary = {"verdicts": {a: result["verdicts"][a] for a in ARMS}, "scoring_summary": result["scoring_summary"], "operational": result["operational"],
               "arm_comparison": result["arm_comparison"], "truth_audit": result["truth_audit"],
               "per_window_scores": result["per_window_scores"], "provider_validation": validation,
               "windows": {w["label"]: json.loads((out / "windows" / w["window_id"] / "worker-result.json").read_text()) for w in windows}}
    (out / "dev-regression-v2-summary.json").write_text(json.dumps(summary, indent=1, default=float, sort_keys=True))
    print(json.dumps({a: result["verdicts"][a]["verdict"] for a in ARMS}))


if __name__ == "__main__":
    main()
