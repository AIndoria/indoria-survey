"""Post-truth disposition of blind visual marks (exploratory; never an input to P1-P5).

Runs only inside ``finalize`` after the acceptance result file has been written. It reads the sealed
review record, sealed candidates, the opened truth and raw mask values; it writes one separate file and
cannot modify the acceptance result, the sealed arm records or any score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from indoria.discovery.visual_spec import VISUAL

CLASSES = ("visual_also_algorithmic", "visual_only_known_object", "visual_only_detector_artifact", "visual_only_unresolved",
           "algorithm_only_candidate", "neither_or_unreviewed")


PROSPECTIVE_STATUS = "EXPLORATORY_PROSPECTIVE_MEASUREMENT"
ARCHIVE_STATUS = "EXPLORATORY_RETROSPECTIVE_ARCHIVE_MEASUREMENT"
NON_PROSPECTIVE_STATUS = "EXPLORATORY_NON_PROSPECTIVE_MEASUREMENT"


def measurement_status(purpose: str) -> str:
    """The prospective label is reserved for a primary prospective run; a retrospective archive search or an engineering replay
    (whatever its review gate) is never described as a prospective measurement."""
    if purpose == "primary_prospective":
        return PROSPECTIVE_STATUS
    if purpose == "archive_search":
        return ARCHIVE_STATUS
    return NON_PROSPECTIVE_STATUS


def _sep_arcsec(ra, dec, ra2, dec2) -> float:
    return float(SkyCoord(ra, dec, unit="deg").separation(SkyCoord(ra2, dec2, unit="deg")).arcsec)


def _mask_flags(out: Path, window_id: str, ra: float, dec: float, exposure_ids: list[str], radius: int) -> list[dict]:
    wdir = Path(out) / "windows" / window_id
    geometry = {g["exposure_id"]: g for g in json.loads((wdir / "geometry.json").read_text())["exposures"]}
    prov = json.loads((wdir / "acquired-products.json").read_text())["products"]  # revision 6 layout
    flags = []
    for eid in exposure_ids:
        g = geometry.get(eid)
        if g is None:
            continue
        x, y = (float(v) for v in WCS(fits.Header.fromstring(g["wcs_header"])).world_to_pixel_values(ra, dec))
        with fits.open(prov[eid]["mask"]["path"], memmap=False) as h:
            m = next(np.asarray(hh.data) for hh in h if hh.data is not None and np.ndim(hh.data) == 2)
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < m.shape[1] and 0 <= yi < m.shape[0]):
            continue
        cut = m[max(0, yi - radius): yi + radius + 1, max(0, xi - radius): xi + radius + 1]
        vals = sorted({int(v) for v in np.unique(cut) if v})
        if vals:
            flags.append({"exposure_id": eid, "mask_values_within_radius": vals})
    return flags


def disposition(out: Path, marks: list[dict], window_status: dict, payloads: dict, truth_by_window: dict, spec=VISUAL, *, purpose: str) -> dict:
    """payloads: {(window_id, arm): sealed payload}; truth_by_window: {window_id: WindowTruth}."""
    manifest_cache = {}
    results, matched_candidates = [], set()
    for m in marks:
        if m["category"] == "NOTHING_NOTED":
            continue
        wid = m["window_id"]
        pos = m.get("position")
        rec = {"review_id": m["review_id"], "window_id": wid, "tile": m["tile"], "category": m["category"]}
        if pos is None:
            rec.update(classification="visual_only_unresolved", note="mark has no position; cannot be associated automatically")
            results.append(rec)
            continue
        ra, dec = pos["ra_deg"], pos["dec_deg"]
        if wid not in manifest_cache:
            manifest_cache[wid] = json.loads((Path(out) / "visual" / wid / "visual-manifest.json").read_text())
        frame_ids = [manifest_cache[wid]["chronological_exposures"][f - 1]["exposure_id"] for f in (m["frames"] or range(1, len(manifest_cache[wid]["chronological_exposures"]) + 1))]
        cand_hits = []
        for (w, arm), payload in payloads.items():
            if w != wid:
                continue
            for c in payload.get("candidates", []):
                d = min(_sep_arcsec(ra, dec, *p) for p in c["member_sky_icrs_deg"])
                if d <= spec.review_match_arcsec:
                    cand_hits.append({"arm": arm, "candidate_id": c["candidate_id"], "sep_arcsec": d})
                    matched_candidates.add((wid, arm, c["candidate_id"]))
        known = []
        truth = truth_by_window.get(wid)
        if truth is not None:
            for o in truth.objects:
                ds = [_sep_arcsec(ra, dec, *o.positions[e]) for e in frame_ids if e in o.positions]
                if ds and min(ds) <= spec.review_match_arcsec:
                    known.append({"key": o.key, "designation": o.designation, "kind": o.kind, "sep_arcsec": min(ds)})
        flags = _mask_flags(out, wid, ra, dec, frame_ids, spec.review_mask_search_px)
        if cand_hits:
            cls = "visual_also_algorithmic"
        elif known:
            cls = "visual_only_known_object"
        elif flags or m["category"] == "DETECTOR_LIKE":
            cls = "visual_only_detector_artifact"
        else:
            cls = "visual_only_unresolved"
        rec.update(classification=cls, candidates=cand_hits, known_objects=known, mask_diagnostics=flags, ra_deg=ra, dec_deg=dec,
                   note="exploratory; a visual-only unresolved event may be handed to a separate forensic investigation after scoring is sealed" if cls == "visual_only_unresolved" else "")
        results.append(rec)
    reviewed = {w for w, s in window_status.items() if s == "REVIEWED"}
    algo_only, unreviewed = [], []
    for (w, arm), payload in payloads.items():
        for c in payload.get("candidates", []):
            if w not in reviewed:
                unreviewed.append({"window_id": w, "arm": arm, "candidate_id": c["candidate_id"]})
            elif (w, arm, c["candidate_id"]) not in matched_candidates:
                algo_only.append({"window_id": w, "arm": arm, "candidate_id": c["candidate_id"]})
    counts = {k: sum(1 for r in results if r["classification"] == k) for k in CLASSES[:4]}
    counts["algorithm_only_candidate"] = len(algo_only)
    counts["neither_or_unreviewed"] = len(unreviewed)
    return {
        "status": measurement_status(purpose), "purpose": purpose, "affects_p1_p5_or_verdict": False,
        "spec_sha256": spec.sha256(), "match_arcsec": spec.review_match_arcsec, "window_status": window_status,
        "windows_not_reviewed": sorted(w for w, s in window_status.items() if s == "NOT_REVIEWED"),
        "marks_total": len(marks), "nothing_noted_marks": sum(1 for m in marks if m["category"] == "NOTHING_NOTED"),
        "counts": counts, "marks": results, "algorithm_only_candidates": algo_only, "candidates_in_unreviewed_windows": unreviewed,
    }
