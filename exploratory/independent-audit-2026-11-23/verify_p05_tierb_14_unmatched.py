#!/usr/bin/env python3
"""Independent reproducible verification of the 14 unmatched tracklets in the
Phase-05 Tier-B balanced real-background campaign (phase05-tier-b-balanced-v1-20261111).

Streams scenarios.jsonl alongside truth.json, controls-by-background.json, and
no-injection-control.json to verify:
  1. Exact count and provenance of all tracklets across all 64 scenarios (15 total:
     1 matched injected tracklet on phase04-native, 14 unmatched on phase02-tier-b).
  2. Whether all 14 unmatched tracklets are exact repeats of the same 4-member
     tracklet present in the phase02-tier-b no-injection control.
  3. Per-member fixed-position counterpart evidence across all 6 exposures of
     phase02-tier-b proving why each of the 4 stationary stars escaped suppress_stationary.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from astropy.coordinates import SkyCoord

ROOT = Path("/home/aindoria/Projects/indoria-survey")
TB_DIR = ROOT / "data/derived/phase05/tier-b-v1/phase05-tier-b-balanced-v1-20261111"
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    return float(SkyCoord(ra1, dec1, unit="deg").separation(SkyCoord(ra2, dec2, unit="deg")).arcsec)


def main() -> None:
    scenarios_path = TB_DIR / "scenarios.jsonl"
    truth_path = TB_DIR / "truth.json"
    controls_path = TB_DIR / "controls-by-background.json"
    noinj_path = TB_DIR / "no-injection-control.json"

    truth_doc = json.loads(truth_path.read_text())
    truth_by_sid = {s["scenario"]["scenario_id"]: s for s in truth_doc["scenarios"]}

    controls_doc = json.loads(controls_path.read_text())
    noinj_doc = json.loads(noinj_path.read_text())

    ctrl_by_bg = {c["background_id"]: c for c in controls_doc["controls"]}
    p02_ctrl = ctrl_by_bg["phase02-tier-b"]
    p04_ctrl = ctrl_by_bg["phase04-native"]
    assert len(p02_ctrl["tracklets"]) == 1, f"Expected 1 phase02-tier-b control tracklet, got {len(p02_ctrl['tracklets'])}"
    ref_trk = p02_ctrl["tracklets"][0]
    ref_id = ref_trk["tracklet_id"]
    ref_members = ref_trk["member_detection_ids"]
    ref_coords = ref_trk["member_sky_coordinates_icrs_deg"]
    ref_times = ref_trk["member_times_tai_mjd"]

    # Stream all 64 scenarios in scenarios.jsonl
    scenario_count = 0
    status_counts: dict[str, int] = {}
    all_tracklet_records = []

    with scenarios_path.open() as f:
        for idx, line in enumerate(f):
            rec = json.loads(line)
            scenario_count += 1
            st = rec["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            trks = rec.get("tracklets") or []
            if not trks:
                continue

            sid = rec["scenario_id"]
            bg = rec["background_id"]
            sc_meta = rec["scenario"]
            tr_entry = truth_by_sid[sid]
            tr_by_exp_idx = {int(t["exposure_index"]): t for t in tr_entry["truth"]}
            det_by_id = {d["detection_id"]: d for d in rec.get("detections") or []}

            for t_idx, trk in enumerate(trks):
                # Check match against injected truth
                inj_seps = []
                for mid, (ra, dec) in zip(
                    trk["member_detection_ids"], trk["member_sky_coordinates_icrs_deg"], strict=True
                ):
                    d = det_by_id.get(mid)
                    if d is not None and d["exposure_index"] in tr_by_exp_idx:
                        te = tr_by_exp_idx[d["exposure_index"]]
                        inj_seps.append(round(sep_arcsec(ra, dec, te["ra_deg"], te["dec_deg"]), 4))
                    else:
                        inj_seps.append(None)

                n_inj_hit = sum(1 for s in inj_seps if s is not None and s <= 2.0)
                is_injected_match = n_inj_hit >= 4

                # Compare against reference phase02-tier-b control tracklet
                same_id = trk["tracklet_id"] == ref_id
                same_member_ids = trk["member_detection_ids"] == ref_members
                if len(trk["member_sky_coordinates_icrs_deg"]) == len(ref_coords):
                    coord_diffs = [
                        round(sep_arcsec(c1[0], c1[1], c2[0], c2[1]), 6)
                        for c1, c2 in zip(trk["member_sky_coordinates_icrs_deg"], ref_coords, strict=True)
                    ]
                    max_coord_diff = max(coord_diffs)
                else:
                    coord_diffs = None
                    max_coord_diff = None

                all_tracklet_records.append(
                    {
                        "scenario_index": idx,
                        "scenario_id": sid,
                        "background_id": bg,
                        "target_snr": sc_meta["target_snr"],
                        "speed_arcsec_min_injected": sc_meta["speed_arcsec_min"],
                        "direction_deg": sc_meta["direction_deg_east_of_north"],
                        "tracklet_index_in_scenario": t_idx,
                        "tracklet_id": trk["tracklet_id"],
                        "member_detection_ids": trk["member_detection_ids"],
                        "member_sky_coordinates_icrs_deg": trk["member_sky_coordinates_icrs_deg"],
                        "member_times_tai_mjd": trk["member_times_tai_mjd"],
                        "speed_arcsec_min": round(float(trk["speed_arcsec_min"]), 6),
                        "velocity_east_north_arcsec_min": [
                            round(float(v), 6) for v in trk["velocity_east_north_arcsec_min"]
                        ],
                        "chi2": round(float(trk["chi2"]), 6),
                        "dof": int(trk["dof"]),
                        "reduced_chi2": round(float(trk["reduced_chi2"]), 6),
                        "injected_truth_seps_arcsec": inj_seps,
                        "classification": "matched_injected" if is_injected_match else "unmatched",
                        "matches_phase02_control_tracklet_id": same_id,
                        "matches_phase02_control_member_ids": same_member_ids,
                        "max_coord_diff_from_phase02_control_arcsec": max_coord_diff,
                        "abs_chi2_diff_from_phase02_control": round(abs(float(trk["chi2"]) - float(ref_trk["chi2"])), 9),
                        "abs_speed_diff_from_phase02_control": round(
                            abs(float(trk["speed_arcsec_min"]) - float(ref_trk["speed_arcsec_min"])), 9
                        ),
                    }
                )

    matched = [r for r in all_tracklet_records if r["classification"] == "matched_injected"]
    unmatched = [r for r in all_tracklet_records if r["classification"] == "unmatched"]

    # Fixed-position counterpart audit on the phase02-tier-b control detections (32,124 rows across 6 exposures)
    p02_dets = p02_ctrl["detections"]
    p02_det_by_id = {d["detection_id"]: d for d in p02_dets}
    all_exposures = sorted({(d["exposure_index"], d["exposure_id"], d["time_tai_mjd"]) for d in p02_dets})

    # Pre-index by exposure for fast lookup
    dets_by_exp: dict[str, list[dict]] = {}
    for d in p02_dets:
        dets_by_exp.setdefault(d["exposure_id"], []).append(d)

    member_stationary_evidence = []
    for m_idx, (mid, (ra, dec), mjd) in enumerate(zip(ref_members, ref_coords, ref_times, strict=True)):
        md = p02_det_by_id[mid]
        counterparts = []
        for exp_idx, exp_id, exp_mjd in all_exposures:
            # Find closest raw detection within 1.0 arcsec (also check <= 2.0 arcsec for context)
            best = None
            best_sep = math.inf
            for cand in dets_by_exp.get(exp_id, []):
                # Quick dec/ra prefilter (~3 arcsec = 0.00084 deg)
                if abs(cand["dec_deg"] - dec) > 0.001 or abs(cand["ra_deg"] - ra) > 0.0012:
                    continue
                s = sep_arcsec(ra, dec, cand["ra_deg"], cand["dec_deg"])
                if s < best_sep:
                    best_sep = s
                    best = cand
            if best is not None and best_sep <= 1.0:
                counterparts.append(
                    {
                        "exposure_index": exp_idx,
                        "exposure_id": exp_id,
                        "time_tai_mjd": round(float(exp_mjd), 8),
                        "is_member_exposure": exp_id == md["exposure_id"],
                        "detection_id": best["detection_id"],
                        "sep_arcsec": round(best_sep, 4),
                        "snr": round(float(best["snr"]), 3),
                        "sep_flags": int(best["sep_flags"]),
                        "eligible": bool(best["eligible"]),
                        "quality_reasons": list(best["quality_reasons"]),
                        "stationary_group_id": best["stationary_group_id"],
                    }
                )
            else:
                counterparts.append(
                    {
                        "exposure_index": exp_idx,
                        "exposure_id": exp_id,
                        "time_tai_mjd": round(float(exp_mjd), 8),
                        "is_member_exposure": exp_id == md["exposure_id"],
                        "detection_id": None,
                        "sep_arcsec": round(best_sep, 4) if best is not None else None,
                        "snr": None,
                        "sep_flags": None,
                        "eligible": False,
                        "quality_reasons": ["no_raw_det_within_1arcsec"],
                        "stationary_group_id": None,
                    }
                )

        any_hits = [c for c in counterparts if c["detection_id"] is not None]
        elig_hits = [c for c in any_hits if c["eligible"]]
        any_span_min = (
            round((max(c["time_tai_mjd"] for c in any_hits) - min(c["time_tai_mjd"] for c in any_hits)) * 1440.0, 3)
            if len(any_hits) >= 2
            else 0.0
        )
        elig_span_min = (
            round((max(c["time_tai_mjd"] for c in elig_hits) - min(c["time_tai_mjd"] for c in elig_hits)) * 1440.0, 3)
            if len(elig_hits) >= 2
            else 0.0
        )
        inelig_flag1_count = sum(1 for c in any_hits if not c["eligible"] and c["sep_flags"] == 1)
        member_stationary_evidence.append(
            {
                "member_index": m_idx,
                "detection_id": mid,
                "exposure_id": md["exposure_id"],
                "exposure_index": int(md["exposure_index"]),
                "time_tai_mjd": round(float(mjd), 8),
                "ra_deg": round(float(ra), 8),
                "dec_deg": round(float(dec), 8),
                "pixel_xy_zero_based": [round(float(v), 3) for v in md["pixel_xy_zero_based"]],
                "snr": round(float(md["snr"]), 3),
                "sep_flags": int(md["sep_flags"]),
                "eligible": bool(md["eligible"]),
                "stationary_group_id": md["stationary_group_id"],
                "exposures_with_any_raw_det_le_1arcsec": len(any_hits),
                "exposures_with_eligible_det_le_1arcsec": len(elig_hits),
                "any_raw_time_span_min": any_span_min,
                "eligible_time_span_min": elig_span_min,
                "ineligible_counterparts_with_sep_flag1": inelig_flag1_count,
                "per_exposure_counterparts_le_1arcsec": counterparts,
            }
        )

    # Verify exact repeatability across all 14 unmatched tracklets
    unique_unmatched_tracklet_ids = sorted({r["tracklet_id"] for r in unmatched})
    unique_unmatched_member_tuples = sorted({tuple(r["member_detection_ids"]) for r in unmatched})
    unique_unmatched_backgrounds = sorted({r["background_id"] for r in unmatched})
    all_14_exact_id_match_control = all(r["matches_phase02_control_tracklet_id"] for r in unmatched)
    all_14_exact_members_match_control = all(r["matches_phase02_control_member_ids"] for r in unmatched)
    max_coord_diff_across_14 = max(
        (r["max_coord_diff_from_phase02_control_arcsec"] for r in unmatched), default=None
    )
    max_chi2_diff_across_14 = max((r["abs_chi2_diff_from_phase02_control"] for r in unmatched), default=None)
    max_speed_diff_across_14 = max((r["abs_speed_diff_from_phase02_control"] for r in unmatched), default=None)

    max_time_diff_across_14 = max(
        (
            max(abs(t1 - t2) for t1, t2 in zip(r["member_times_tai_mjd"], ref_times, strict=True))
            for r in unmatched
        ),
        default=None,
    )
    all_14_same_exposure_sequence = all(
        [m.rsplit(":", 1)[0] for m in r["member_detection_ids"]] == [m.rsplit(":", 1)[0] for m in ref_members]
        for r in unmatched
    )
    same_physical_4star_tracklet = (
        len(unmatched) == 14
        and unique_unmatched_backgrounds == ["phase02-tier-b"]
        and all_14_same_exposure_sequence
        and max_time_diff_across_14 == 0.0
        and max_coord_diff_across_14 is not None
        and max_coord_diff_across_14 <= 0.001
    )

    noinj_tracklets = noinj_doc.get("tracklets") or []
    noinj_exact_match = (
        len(noinj_tracklets) == 1
        and noinj_tracklets[0]["tracklet_id"] == ref_id
        and noinj_tracklets[0]["member_detection_ids"] == ref_members
    )

    out = {
        "verification": "phase05_tierb_14_unmatched_tracklets",
        "sources": {
            "scenarios_jsonl": {
                "path": str(scenarios_path.relative_to(ROOT)),
                "size_bytes": scenarios_path.stat().st_size,
            },
            "truth_json": {
                "path": str(truth_path.relative_to(ROOT)),
                "sha256": sha256_file(truth_path),
            },
            "controls_by_background_json": {
                "path": str(controls_path.relative_to(ROOT)),
                "sha256": sha256_file(controls_path),
            },
            "no_injection_control_json": {
                "path": str(noinj_path.relative_to(ROOT)),
                "sha256": sha256_file(noinj_path),
            },
        },
        "campaign_totals": {
            "scenarios_scanned": scenario_count,
            "scenario_status_counts": status_counts,
            "total_tracklets_in_scenarios": len(all_tracklet_records),
            "matched_injected_count": len(matched),
            "unmatched_count": len(unmatched),
            "phase02_control_tracklet_count": len(p02_ctrl["tracklets"]),
            "phase04_control_tracklet_count": len(p04_ctrl["tracklets"]),
            "no_injection_control_matches_phase02_control": noinj_exact_match,
        },
        "repeatability_verdict": {
            "all_14_on_phase02_tier_b": unique_unmatched_backgrounds == ["phase02-tier-b"],
            "all_14_same_exposure_sequence_as_control": all_14_same_exposure_sequence,
            "max_member_time_diff_days": max_time_diff_across_14,
            "max_member_coord_diff_arcsec": max_coord_diff_across_14,
            "max_chi2_diff": max_chi2_diff_across_14,
            "max_speed_diff_arcsec_min": max_speed_diff_across_14,
            "unique_unmatched_tracklet_id_count": len(unique_unmatched_tracklet_ids),
            "unique_unmatched_member_id_tuple_count": len(unique_unmatched_member_tuples),
            "same_physical_4star_tracklet_as_control": same_physical_4star_tracklet,
            "note_on_id_variation": (
                "Each injected scenario shifts SEP's sequential integer detection index by a few "
                "rows (e.g. :003671..:003678) and perturbs centroids by <= 7e-6 arcsec, yielding "
                "14 distinct SHA-256 tracklet_ids for the same 4 physical background stars."
            ),
        },
        "reference_control_tracklet": {
            "background_id": "phase02-tier-b",
            "tracklet_id": ref_id,
            "member_detection_ids": ref_members,
            "member_sky_coordinates_icrs_deg": ref_coords,
            "member_times_tai_mjd": ref_times,
            "speed_arcsec_min": round(float(ref_trk["speed_arcsec_min"]), 6),
            "velocity_east_north_arcsec_min": [
                round(float(v), 6) for v in ref_trk["velocity_east_north_arcsec_min"]
            ],
            "chi2": round(float(ref_trk["chi2"]), 6),
            "dof": int(ref_trk["dof"]),
            "reduced_chi2": round(float(ref_trk["reduced_chi2"]), 6),
            "member_stationary_evidence": member_stationary_evidence,
        },
        "matched_injected_tracklets": matched,
        "unmatched_tracklets": unmatched,
    }

    out_path = OUT_DIR / "verify_p05_tierb_14_unmatched.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(
        f"Scanned {scenario_count} scenarios ({status_counts}): "
        f"total={len(all_tracklet_records)}, matched_injected={len(matched)}, unmatched={len(unmatched)}"
    )
    print(f"Repeatability verdict: {out['repeatability_verdict']}")
    for m in member_stationary_evidence:
        print(
            f"  M{m['member_index']} ({m['detection_id']}): "
            f"any_raw<=1\"={m['exposures_with_any_raw_det_le_1arcsec']}/6 (span={m['any_raw_time_span_min']}m), "
            f"elig<=1\"={m['exposures_with_eligible_det_le_1arcsec']}/6 (span={m['eligible_time_span_min']}m), "
            f"inelig_flag1={m['ineligible_counterparts_with_sep_flag1']}"
        )


if __name__ == "__main__":
    main()
