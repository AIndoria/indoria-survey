#!/usr/bin/env python
"""Exposed-data validation of the objective stationary-chain predicate (revision 6; run against rule v2 for revision 11). DEVELOPMENT DATA ONLY.

No network, no truth query, no fresh data. Every window here was inspected in earlier phases (permanently exposed).

* Negative class (real linked candidates): the eight development windows run through the production window worker in
  offline fixture mode (frozen Arm A / Arm B, packets, sealed ``stationary_evidence``). Each candidate is tagged from the
  already-committed development regression (``DEV-REGRESSION-V2-SUMMARY.json``): ``known_object_matched`` (a real mover) or
  ``unresolved``. Candidate IDs are hashes of member detection IDs, so they are comparable across runs of the frozen
  detector code.
* Positive class: (1) the two demonstrated Phase-05 stationary-star chains (windows A and B, historical tracklets);
  (2) constructed stationary chains: 4-6 distinct real static stars of the window's first exposure, one per exposure,
  across S/N bins, in every development window, measured with the same frozen packet code.

Writes the per-candidate evidence and a summary (``--out``/STATIONARY-PREDICATE-VALIDATION.json).
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from discovery_dev_regression_v2 import DEV, obs_path  # noqa: E402

from indoria.discovery import stationary  # noqa: E402
from indoria.discovery.config import FROZEN  # noqa: E402
from indoria.discovery.differencing import background_subtract  # noqa: E402
from indoria.discovery.execution import write_text  # noqa: E402
from indoria.discovery.packet import build_candidate_packet  # noqa: E402
from indoria.discovery.records import canonical  # noqa: E402
from indoria.discovery.windows import load_prepared_window  # noqa: E402

HISTORICAL = {"A_false": "8725c120771c09b0c11e20d8", "B_false": "1249dd936a4c5c5c93c1ca49"}
SNR_BINS = ((5, 15), (15, 50), (50, 200), (200, 1e9))
CHAINS_PER_BIN = 6
PINNED = ("packet.py", "stationary.py", "window_exec.py", "frontend_a.py", "frontend_b.py", "extraction.py", "differencing.py", "linker.py", "config.py")


def module_hashes() -> dict:
    d = ROOT / "src" / "indoria" / "discovery"
    return {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in PINNED}


def run_negative(out: Path, labels: list[str]) -> dict:
    fixture = out / "fixture-root"
    fixture.mkdir(parents=True, exist_ok=True)
    results = {r["case_id"]: r["window_id"] for r in (json.loads(p.read_text()) for p in (ROOT / "data/derived/phase05/blind-v1-execution-v4/results").glob("*.json"))}
    windows = []
    for label in labels:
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
    selection = {"status": "SELECTED", "windows": windows, "kind": "development-stationary-validation"}
    sel = out / "selection" / "selection-manifest.json"
    if not sel.exists():
        write_text(sel, canonical(selection), readonly=True)
    for w in windows:
        if (out / "windows" / w["window_id"] / "worker-result.json").exists():
            continue
        proc = subprocess.run([sys.executable, "-m", "indoria.discovery.window_worker", "--out", str(out), "--window-id", w["window_id"],
                               "--offline-fixture-root", str(fixture)], capture_output=True, text=True)
        print(w["label"], "worker rc", proc.returncode, proc.stderr[-300:], flush=True)
    return {w["label"]: w["window_id"] for w in windows}


def dev_tags(summary_path: Path) -> tuple[set, set]:
    v2 = json.loads(summary_path.read_text())
    matched, unresolved = set(), set()
    for s in v2["per_window_scores"].values():
        matched |= {o["recovered_by_candidate"] for o in s["objects"] if o["recovered_by_candidate"]}
        unresolved |= set(s["unresolved_candidate_ids"])
    return matched, unresolved


def run_positive(out: Path, labels: list[str], rng) -> list[dict]:
    rows_out = []
    for label in labels:
        case = DEV[label]
        prepared = sorted(load_prepared_window(ROOT, obs_path(case)), key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
        obs = json.loads(obs_path(case).read_text())
        diff_paths = {}
        for ex in obs["exposures"]:
            p = ROOT / f"data/derived/discovery-dev/armb/{case}" / Path(ex["science"]["path"]).name.replace("sciimg.fits", "scimrefdiffimg.fits.fz")
            if p.exists():
                diff_paths[str(ex["exposure_id"])] = p
        res = SimpleNamespace(scales=None, detections=[])  # the packet computes the frozen window scales itself
        cands = []
        if label in HISTORICAL:
            h = HISTORICAL[label]
            t = json.loads((ROOT / f"data/derived/phase05/blind-v1-execution-v4/outputs/{h}/runs/phase02/phase05-{h}/tracklets.json").read_text())["tracklets"][0]
            cands.append({"kind": "phase05_demonstrated_stationary_chain", "candidate_id": f"hist-{label}", "member_sky_icrs_deg": t["member_sky_coordinates_icrs_deg"],
                          "member_exposure_ids": [m.split(":")[0] for m in t["member_detection_ids"]], "member_detection_ids": []})
        import sep

        e0 = prepared[0]
        sub = background_subtract(e0.image, e0.mask.astype(bool), FROZEN.registration)
        bad = e0.mask.astype(bool) | ~np.isfinite(sub)
        data = np.ascontiguousarray(np.where(bad, 0.0, sub))
        rms = float(np.std(data[~bad][::97]))
        objs = sep.extract(data, 3.0, err=np.full(data.shape, rms), mask=np.ascontiguousarray(bad), minarea=5, clean=False)
        ny, nx = data.shape
        keep = (objs["x"] > 80) & (objs["x"] < nx - 80) & (objs["y"] > 80) & (objs["y"] < ny - 80) & (objs["flag"] == 0)
        objs = objs[keep]
        snr = objs["flux"] / (rms * np.sqrt(np.maximum(objs["npix"], 1)))
        eids = [e.exposure_id for e in prepared]
        for lo, hi in SNR_BINS:
            pool = np.where((snr >= lo) & (snr < hi))[0]
            if len(pool) < 24:
                continue
            for j in range(CHAINS_PER_BIN):
                n = min(int(rng.integers(4, 7)), len(eids))  # a window may hold fewer than six exposures
                pick = rng.choice(pool, size=n, replace=False)
                ids = sorted(rng.choice(eids, size=n, replace=False).tolist(), key=eids.index)
                sky = [[float(v) for v in e0.wcs.pixel_to_world_values(objs["x"][i], objs["y"][i])] for i in pick]
                cands.append({"kind": f"constructed_static_star_chain_sep_snr_{lo}_{hi:g}", "candidate_id": f"con-{label}-{lo}-{j}",
                              "member_sky_icrs_deg": sky, "member_exposure_ids": ids, "member_detection_ids": []})
        for c in cands:
            try:
                summary = build_candidate_packet(prepared, res, c, out / "positive-packets" / label, diff_paths=diff_paths)
                ev = stationary.evaluate(summary["rows"])
                rows_out.append({"window": label, "class": "positive", "kind": c["kind"], "candidate_id": c["candidate_id"], "evidence": ev, "rows": summary["rows"]})
            except Exception as exc:  # recorded, never dropped
                rows_out.append({"window": label, "class": "positive", "kind": c["kind"], "candidate_id": c["candidate_id"], "error": repr(exc)})
        print(label, "positive candidates", len(cands), flush=True)
    return rows_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-summary", required=True, help="committed DEV-REGRESSION-V2-SUMMARY.json (exposed development truth results)")
    ap.add_argument("--windows", nargs="*", default=list(DEV))
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    hashes_before = module_hashes()
    ids = run_negative(out, args.windows)
    matched, unresolved = dev_tags(Path(args.dev_summary))
    negative = []
    for label, wid in ids.items():
        for arm in ("A", "B"):
            p = out / "sealed" / f"{wid}.{arm}.sealed.json"
            if not p.exists():
                continue
            payload = json.loads(p.read_text())
            for cid, ev in ((payload.get("stationary_evidence") or {}).get("candidates") or {}).items():
                tag = "known_object_matched" if cid in matched else "unresolved" if cid in unresolved else "untagged"
                summ = out / "windows" / wid / "packets" / arm / cid / "packet-summary.json"
                rows = json.loads(summ.read_text())["rows"] if summ.exists() else None
                negative.append({"window": label, "arm": arm, "class": "real_candidate", "tag": tag, "candidate_id": cid, "evidence": ev, "rows": rows})
    positive = run_positive(out, args.windows, np.random.default_rng(20261125))
    if module_hashes() != hashes_before:
        raise SystemExit("predicate/detector modules changed during the validation run")

    def persistent_row_ratios(items):
        """Scaled other/own flux ratio of every row that passes the persistence clauses (the ratio clause decides those rows)."""
        rule, vals = stationary.RULE, []
        for it in items:
            for r in it.get("rows") or []:
                own, oth, n = r.get("own_epoch_scaled_raw_flux"), r.get("median_other_epoch_scaled_raw_flux"), r.get("other_epochs_measured") or 0
                if own and own > 0 and oth is not None and n >= rule.min_other_epochs and (r.get("other_epochs_raw_snr_ge_3") or 0) >= n - rule.max_non_persistent_other_epochs:
                    vals.append(oth / own)
        return vals

    pos_ok = [p for p in positive if "evidence" in p]
    real = [n for n in negative if n["tag"] == "known_object_matched"]
    unres = [n for n in negative if n["tag"] == "unresolved"]
    summary = {
        "schema": "indoria-stationary-predicate-validation-v1", "rule_id": stationary.RULE_ID, "rule": asdict(stationary.RULE),
        "rule_sha256": stationary.RULE.sha256(), "module_sha256": hashes_before, "data": "exposed development windows only; no network, no truth query",
        "positive": {"demonstrated_phase05_chains": {p["candidate_id"]: p["evidence"]["objective_stationary_chain"] for p in pos_ok if p["kind"].startswith("phase05")},
                     "constructed_chains": len([p for p in pos_ok if p["kind"].startswith("constructed")]),
                     "constructed_flagged": sum(1 for p in pos_ok if p["kind"].startswith("constructed") and p["evidence"]["objective_stationary_chain"]),
                     "by_kind": {k: {"n": sum(1 for p in pos_ok if p["kind"] == k), "flagged": sum(1 for p in pos_ok if p["kind"] == k and p["evidence"]["objective_stationary_chain"])}
                                 for k in sorted({p["kind"] for p in pos_ok})},
                     "constructed_not_evaluable": sum(1 for p in pos_ok if p["kind"].startswith("constructed") and p["evidence"]["objective_stationary_chain"] is None),
                     "errors": [p for p in positive if "error" in p]},
        "negative": {"known_object_matched_candidates": len(real), "known_object_matched_flagged": sorted(n["candidate_id"] for n in real if n["evidence"].get("objective_stationary_chain")),
                     "unresolved_candidates": len(unres), "unresolved_flagged": sorted(n["candidate_id"] for n in unres if n["evidence"].get("objective_stationary_chain")),
                     "untagged": sorted(n["candidate_id"] for n in negative if n["tag"] == "untagged"),
                     "not_evaluable": sorted(n["candidate_id"] for n in negative if n["evidence"].get("status") != "EVALUATED"),
                     "max_static_rows_among_known_object_matched": max((n["evidence"].get("static_rows", 0) for n in real), default=None)},
        "margins": {"persistent_row_scaled_ratio_positive_min": min(persistent_row_ratios(pos_ok), default=None),
                    "persistent_row_scaled_ratio_known_mover_max": max(persistent_row_ratios(real), default=None)},
    }
    Path(args.report).write_text(json.dumps({"summary": summary, "positive": positive, "negative": negative}, indent=1, sort_keys=True, default=float))
    print(json.dumps(summary, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
