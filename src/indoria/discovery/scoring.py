"""Truth-side scoring (post-seal). Metric names state exactly what they count.

Repairs relative to the historical scorers (kept untouched for reproducibility):
* unmatched tracklets are counted per window from that window's own tracklet list (the Phase-03
  scorer reused a leaked loop variable and zeroed every window but one);
* ``raw_*`` counts use every extracted row, ``eligible_*`` counts use only eligible, unsuppressed rows
  and the two are never merged under one name (Tier A/B used an eligible-only count labelled "raw").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from indoria.discovery.truth import KnownObject, WindowTruth

ASSOCIATION_RADIUS_ARCSEC = 2.0  # frozen Phase-03/05 primary radius
MIN_MATCHED_MEMBERS = 4
MIN_PURITY = 0.8
MIN_MATCHED_SPAN_MIN = 20.0
SPEED_RANGE = (0.3, 30.0)
BRIGHT_V_MAX = 19.0  # proposed tiers (see PlanDoc); not copied from retrospective results
FAINT_V_MAX = 20.0


def sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    a = np.deg2rad
    c = np.sin(a(dec1)) * np.sin(a(dec2)) + np.cos(a(dec1)) * np.cos(a(dec2)) * np.cos(a(ra1 - ra2))
    return float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))) * 3600.0)


def tier(obj: KnownObject) -> str:
    if obj.v_mag is None:
        return "unknown_magnitude"
    if obj.v_mag <= BRIGHT_V_MAX:
        return "bright"
    if obj.v_mag <= FAINT_V_MAX:
        return "intermediate"
    return "faint"


@dataclass(frozen=True)
class EligibleObject:
    obj: KnownObject
    exposures: tuple[str, ...]
    span_minutes: float
    reason_ineligible: str | None


def object_eligibility(obj: KnownObject, truth: WindowTruth) -> EligibleObject:
    usable = [e for e in truth.exposure_times_tai_mjd if truth.in_footprint.get(obj.key, {}).get(e, False) and e in obj.positions]
    times = [truth.exposure_times_tai_mjd[e] for e in usable]
    span = (max(times) - min(times)) * 1440.0 if len(times) >= 2 else 0.0
    reason = None
    if len(usable) < MIN_MATCHED_MEMBERS:
        reason = "fewer_than_4_footprint_appearances"
    elif span < MIN_MATCHED_SPAN_MIN:
        reason = "span_below_20_min"
    elif obj.sky_rate_arcsec_min is not None and not SPEED_RANGE[0] <= obj.sky_rate_arcsec_min <= SPEED_RANGE[1]:
        reason = "rate_outside_0.3_30_arcsec_min"
    return EligibleObject(obj, tuple(sorted(usable)), span, reason)


def _per_exposure_match(detections: list[dict], objects: list[KnownObject], exposure_id: str, radius: float):
    """One-to-one (Hungarian) match between this exposure's detections and objects within radius."""
    dets = [d for d in detections if d["exposure_id"] == exposure_id]
    objs = [o for o in objects if exposure_id in o.positions]
    if not dets or not objs:
        return {}
    cost = np.full((len(objs), len(dets)), 1e6)
    for i, o in enumerate(objs):
        ra, dec = o.positions[exposure_id]
        for j, d in enumerate(dets):
            if abs(d["dec_deg"] - dec) > radius / 3600.0 * 1.5:
                continue
            s = sep_arcsec(ra, dec, d["ra_deg"], d["dec_deg"])
            if s <= radius:
                cost[i, j] = s
    rows, cols = linear_sum_assignment(cost)
    return {objs[i].key: (dets[j], float(cost[i, j])) for i, j in zip(rows, cols, strict=True) if cost[i, j] < 1e5}


def score_window(payload: dict, truth: WindowTruth, *, radius: float = ASSOCIATION_RADIUS_ARCSEC) -> dict:
    """Score one sealed arm payload against opened truth. Pure function of the two inputs."""
    detections = payload["detections"]
    eligible_rows = [d for d in detections if d["eligible"]]
    objects = list(truth.objects)
    elig = {o.key: object_eligibility(o, truth) for o in objects}
    exposures = list(truth.exposure_times_tai_mjd)
    raw_match: dict[str, dict[str, tuple]] = {o.key: {} for o in objects}
    eligible_match: dict[str, dict[str, tuple]] = {o.key: {} for o in objects}
    for e in exposures:
        for key, hit in _per_exposure_match(detections, objects, e, radius).items():
            raw_match[key][e] = hit
        for key, hit in _per_exposure_match(eligible_rows, objects, e, radius).items():
            eligible_match[key][e] = hit
    by_id = {d["detection_id"]: d for d in detections}
    # tracklet <-> object edges (per window; every tracklet counted in its own window)
    edges: dict[tuple[str, str], dict] = {}
    tracklet_ids = [c["candidate_id"] for c in payload["candidates"]]
    for c in payload["candidates"]:
        members = c["member_detection_ids"]
        times = dict(zip(members, c["member_times_tai_mjd"], strict=True))
        for o in objects:
            hits = []
            for m in members:
                det = by_id[m]
                pos = o.positions.get(det["exposure_id"])
                if pos is None:
                    continue
                s = sep_arcsec(pos[0], pos[1], det["ra_deg"], det["dec_deg"])
                if s <= radius:
                    hits.append((m, s))
            if hits:
                span = (max(times[m] for m, _ in hits) - min(times[m] for m, _ in hits)) * 1440.0
                edges[(o.key, c["candidate_id"])] = {
                    "matched": len(hits), "purity": len(hits) / len(members), "span_min": span,
                    "cost": sum(s * s for _, s in hits),
                }
    qualifying = {k: v for k, v in edges.items() if v["matched"] >= MIN_MATCHED_MEMBERS and v["purity"] >= MIN_PURITY and v["span_min"] >= MIN_MATCHED_SPAN_MIN}
    okeys = sorted({k[0] for k in qualifying})
    tkeys = sorted({k[1] for k in qualifying})
    assign: dict[str, str] = {}
    if okeys and tkeys:
        cost = np.full((len(okeys), len(tkeys)), 1e9)
        for (ok, tk), v in qualifying.items():
            cost[okeys.index(ok), tkeys.index(tk)] = -1000.0 * v["matched"] + v["cost"]
        for i, j in zip(*linear_sum_assignment(cost), strict=True):
            if cost[i, j] < 1e8:
                assign[okeys[i]] = tkeys[j]
    recovered_tracklets = set(assign.values())
    unmatched = [t for t in tracklet_ids if not any(k[1] == t and v["matched"] > 0 for k, v in edges.items())]
    explained_not_assigned = [t for t in tracklet_ids if t not in recovered_tracklets and t not in unmatched]
    per_object = []
    for o in objects:
        e = elig[o.key]
        per_object.append({
            "key": o.key, "kind": o.kind, "designation": o.designation, "tier": tier(o), "v_mag": o.v_mag,
            "eligible": e.reason_ineligible is None, "ineligible_reason": e.reason_ineligible,
            "footprint_appearances": len(e.exposures), "span_minutes": round(e.span_minutes, 3),
            "raw_extraction_appearances": len([x for x in raw_match[o.key] if x in e.exposures]),
            "eligible_unsuppressed_detection_appearances": len([x for x in eligible_match[o.key] if x in e.exposures]),
            "recovered_by_candidate": assign.get(o.key),
        })
    return {
        "window_id": truth.window_id, "arm": payload["arm"], "objects": per_object,
        "candidates_total": len(tracklet_ids), "candidates_matched_known": len(recovered_tracklets),
        "candidates_with_partial_known_overlap": len(explained_not_assigned),
        "candidates_unmatched": len(unmatched), "unmatched_candidate_ids": unmatched,
        "association": {"radius_arcsec": radius, "min_members": MIN_MATCHED_MEMBERS, "min_purity": MIN_PURITY, "min_span_min": MIN_MATCHED_SPAN_MIN},
        "truth_coverage_complete": truth.coverage_complete, "truth_sources": list(truth.sources_queried),
    }


def summarize(window_scores: list[dict]) -> dict:
    """Aggregate across windows. Denominators are explicit; nothing is silently dropped."""
    out: dict = {"windows": len(window_scores)}
    for t in ("bright", "intermediate", "faint", "unknown_magnitude"):
        rows = [o for w in window_scores for o in w["objects"] if o["tier"] == t and o["eligible"]]
        out[f"{t}_eligible_objects"] = len(rows)
        out[f"{t}_recovered"] = sum(1 for o in rows if o["recovered_by_candidate"])
        out[f"{t}_recovery_fraction"] = (out[f"{t}_recovered"] / len(rows)) if rows else None
    allobj = [o for w in window_scores for o in w["objects"]]
    out["known_objects_total"] = len(allobj)
    out["known_objects_ineligible"] = sum(1 for o in allobj if not o["eligible"])
    out["by_kind_eligible"] = {k: sum(1 for o in allobj if o["kind"] == k and o["eligible"]) for k in sorted({o["kind"] for o in allobj})}
    out["candidates_total"] = sum(w["candidates_total"] for w in window_scores)
    out["candidates_matched_known"] = sum(w["candidates_matched_known"] for w in window_scores)
    out["candidates_unmatched"] = sum(w["candidates_unmatched"] for w in window_scores)
    out["raw_extraction_appearance_fraction"] = _frac(allobj, "raw_extraction_appearances")
    out["eligible_unsuppressed_detection_appearance_fraction"] = _frac(allobj, "eligible_unsuppressed_detection_appearances")
    return out


def _frac(objects: list[dict], key: str):
    elig = [o for o in objects if o["eligible"]]
    denom = sum(o["footprint_appearances"] for o in elig)
    return (sum(o[key] for o in elig) / denom) if denom else None


__all__ = ["score_window", "summarize", "object_eligibility", "tier", "math"]
