#!/usr/bin/env python
"""Development regression of the repaired discovery path on already-exposed windows.

DEVELOPMENT DATA ONLY: every window here was inspected in Phases 02-06 or the independent audit and
is permanently exposed. Results are regression/engineering evidence, never prospective validation.
Order of operations mirrors the prospective protocol: run both arms, seal, only then open truth.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from indoria.discovery import records, scoring
from indoria.discovery.config import FROZEN
from indoria.discovery.frontend_a import run_arm_a
from indoria.discovery.frontend_b import run_arm_b
from indoria.discovery.packet import build_candidate_packet
from indoria.discovery.records import build_arm_payload
from indoria.discovery.sealing import TruthGate, seal_arm_output
from indoria.discovery.truth import KnownObject, WindowTruth
from indoria.discovery.windows import load_prepared_window

ROOT = Path(__file__).resolve().parents[1]
PLANS = Path.home() / "Projects/indoria-survey-plans"
DEV_WINDOWS = {
    "A_false": "8725c120771c09b0c11e20d8", "B_false": "1249dd936a4c5c5c93c1ca49",
    "K1_34595": "df187a8f9c6a08f8e9a54d10", "K2_10873": "ba15a8a9c1aeefe65824c41f",
    "M_102626": "dd3624eb35427260cd90c1d4", "C1_69471": "07bb2397dcfb5b7c60b71de5",
    "C2_126731": "d32bc400db2f8b65441e6a6d", "C3_5796": "c172f57498f93e552ca4c395",
}


def observation_set(case: str) -> Path:
    for v in ("v4", "v3"):
        p = ROOT / f"data/derived/phase05/blind-v1-execution-{v}/bundles/{case}/data/derived/phase03/observation-set.json"
        if p.exists():
            return p
    raise FileNotFoundError(case)


class DevTruthProvider:
    """Development truth from the retained Phase-05 Horizons inventory (opened only after sealing)."""

    def __init__(self, prepared_by_window, window_by_case):
        inv = json.loads((ROOT / "data/derived/phase05/truth-v1/truth-inventory.json").read_text())
        self.by_window: dict[str, list] = {}
        for ow in inv["object_windows"]:
            self.by_window.setdefault(ow["window_id"], []).append(ow)
        self.prepared = prepared_by_window
        self.window_by_case = window_by_case
        self.extra_b = {}
        prog = PLANS / "reports/evidence/phase06/branch-b-horizons-completion-audit-2026-11-23/horizons-completion-progress.json"
        if prog.exists():
            self.extra_b = {int(i["object_number"]): i for i in json.loads(prog.read_text()) if isinstance(i, dict)}

    def query(self, window_id: str) -> WindowTruth:
        prepared = self.prepared[window_id]
        order = [e.exposure_id for e in prepared]
        times = {e.exposure_id: e.midpoint_tai_mjd for e in prepared}
        objects, inside = [], {}
        for ow in self.by_window.get(window_id, []):
            exps = {str(x["exposure_id"]): x["midpoint_prediction"] for x in ow["truth_record"]["exposures"]}
            self._add(objects, inside, f"num:{ow['object_number']}", ow["object_number"], exps,
                      ow["eligibility"].get("median_predicted_v"), prepared)
        if window_id.startswith("10bd5496"):  # Branch-B overflow objects (development only)
            have = {o.key for o in objects}
            for num, item in self.extra_b.items():
                eph = item.get("ephemeris", [])
                if f"num:{num}" in have or len(eph) != 18:
                    continue
                mids = {order[i]: {"ra_deg": float(eph[3 * i + 1]["ra_deg"]), "dec_deg": float(eph[3 * i + 1]["dec_deg"])} for i in range(6)}
                vs = [float(m["predicted_v"]) for m in (eph[3 * i + 1] for i in range(6)) if m.get("predicted_v") is not None]
                self._add(objects, inside, f"num:{num}", num, mids, float(np.median(vs)) if vs else None, prepared)
        return WindowTruth(window_id, tuple(objects), times, inside, ("retained-horizons-inventory",), True)

    @staticmethod
    def _add(objects, inside, key, number, exps, vmag, prepared):
        by_id = {e.exposure_id: e for e in prepared}
        pos, flags = {}, {}
        for eid, p in exps.items():
            if eid not in by_id:
                continue
            pos[eid] = (float(p["ra_deg"]), float(p["dec_deg"]))
            e = by_id[eid]
            x, y = (float(v) for v in e.wcs.world_to_pixel_values(*pos[eid]))
            ny, nx = e.image.shape
            flags[eid] = 20 <= x < nx - 20 and 20 <= y < ny - 20
        ids = [e for e in pos]
        if len(ids) < 2:
            return
        t = {e.exposure_id: e.midpoint_tai_mjd for e in prepared}
        i0, i1 = min(ids, key=t.get), max(ids, key=t.get)
        rate = scoring.sep_arcsec(*pos[i0], *pos[i1]) / max((t[i1] - t[i0]) * 1440.0, 1e-9)
        objects.append(KnownObject(key, "numbered_asteroid", str(number), pos, vmag, "retained-horizons", rate))
        inside[key] = flags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", nargs="*", default=list(DEV_WINDOWS))
    ap.add_argument("--packets", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {r["case_id"]: r["window_id"] for r in
               (json.loads(p.read_text()) for p in (ROOT / "data/derived/phase05/blind-v1-execution-v4/results").glob("*.json"))}
    manifest = {"windows": [{"label": lab, "window_id": results[DEV_WINDOWS[lab]], "case_id": DEV_WINDOWS[lab]} for lab in args.windows],
                "kind": "development-regression"}
    selection_sha = records.sha256_text(records.canonical(manifest))
    prepared_by_window, resources, packet_errors = {}, {}, []
    for w in manifest["windows"]:
        t0 = time.monotonic()
        prepared = load_prepared_window(ROOT, observation_set(w["case_id"]))
        prepared_by_window[w["window_id"]] = prepared
        res_a = run_arm_a(prepared)
        diff_paths = {e.exposure_id: p for e, p in zip(
            prepared, (ROOT / f"data/derived/discovery-dev/armb/{w['case_id']}").glob("*"), strict=False)}
        # map each exposure to its own product by filename stem from the observation set
        obs = json.loads(observation_set(w["case_id"]).read_text())
        diff_paths = {}
        for ex in obs["exposures"]:
            name = ex["science"]["request_url"].split("/")[-1].replace("sciimg.fits", "scimrefdiffimg.fits.fz")
            diff_paths[ex["exposure_id"]] = ROOT / f"data/derived/discovery-dev/armb/{w['case_id']}/{name}"
        res_b = run_arm_b(prepared, diff_paths)
        for arm, res in (("A", res_a), ("B", res_b)):
            if isinstance(res, dict):  # arm unavailable: recorded, never substituted
                seal_arm_output(out / "sealed", arm, w["window_id"], {"arm": arm, "window_id": w["window_id"], "config_sha256": FROZEN.sha256(),
                                "status": "ARM_B_UNAVAILABLE", "unavailable": res, "usable_exposure_ids": [], "detections": [], "candidates": []}, selection_sha)
            else:
                seal_arm_output(out / "sealed", arm, w["window_id"], build_arm_payload(arm, w["window_id"], res), selection_sha)
        resources[w["label"]] = {"seconds": round(time.monotonic() - t0, 1),
                                 "arm_a": {"timings": res_a.timings, "peak_rss_bytes": res_a.peak_rss_bytes},
                                 "arm_b": None if isinstance(res_b, dict) else {"timings": res_b.timings}}
        if args.packets:
            for arm, res in (("A", res_a), ("B", res_b)):
                if isinstance(res, dict):
                    continue
                lookup = {d.detection_id: d for d in res.detections}
                for t in res.link.tracklets:
                    try:
                        build_candidate_packet(prepared, res, records.candidate_row(t, lookup), out / "packets" / arm / w["label"])
                    except Exception as err:  # reported, never silent; packets are evidence, not discovery
                        packet_errors.append({"window": w["label"], "arm": arm, "error": repr(err)})
        print(w["label"], "sealed in", resources[w["label"]]["seconds"], "s", flush=True)
    # ---- truth opens only now
    gate = TruthGate(out / "sealed", manifest)
    truth = gate.open(DevTruthProvider(prepared_by_window, None))
    scores = {}
    for w in manifest["windows"]:
        for arm in "AB":
            payload = json.loads((out / "sealed" / f"{w['window_id']}.{arm}.sealed.json").read_text())
            if "unavailable" in payload:
                continue
            scores[(w["label"], arm)] = scoring.score_window(payload, truth[w["window_id"]])
    summary = {arm: scoring.summarize([s for (lab, a), s in scores.items() if a == arm]) for arm in "AB"}
    (out / "dev-regression-summary.json").write_text(json.dumps(
        {"selection_manifest_sha256": selection_sha, "config_sha256": FROZEN.sha256(), "resources": resources, "packet_errors": packet_errors,
         "summary": summary, "per_window": {f"{lab}.{arm}": s for (lab, arm), s in scores.items()}}, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
