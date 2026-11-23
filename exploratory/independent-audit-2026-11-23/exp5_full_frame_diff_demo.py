#!/usr/bin/env python3
"""Experiment 5: Full-Quadrant (3072x3080) Leave-One-Out Median Difference-Image Blind Recovery
on Phase-05 Window B (1249dd936a4c5c5c93c1ca49, crowded Galactic bulge field).

In Phase 05, the frozen 1024x1024 raw-image pipeline produced 0 real asteroids and 1 fake stationary-star
tracklet (B) on this window. Here we process all 9 tiles (3x3 covering the full 3072x3080 ZTF quadrant)
using simple leave-one-out median-stack difference imaging + frozen SEP + frozen bounded_link_result,
and match all blindly recovered tracklets against the 69 Horizons-confirmed objects in Window B.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from scipy.ndimage import map_coordinates
import sep

from indoria.experiments.config import load_phase02_config
from indoria.images.preparation import prepare_exposure
from indoria.motion.link import bounded_link_result, suppress_stationary
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp3_pipeline_remedies_ablation import extract_candidates_clean_false, filter_diff_dipoles

ROOT = Path("/home/aindoria/Projects/indoria-survey")
PLANS = Path("/home/aindoria/Projects/indoria-survey-plans")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"

CASE_B = "1249dd936a4c5c5c93c1ca49"
WINDOW_B = "10bd549654b3b33361bf57f068c0be804f2be0906c52168eda0100ea73922f8e"


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_phase02_config(ROOT / "configs/phase02/detect-link.toml", ROOT)
    truth_inv = json.loads((ROOT / "data/derived/phase05/truth-v1/truth-inventory.json").read_text())

    # Collect all Horizons truth records for Window B (initial 20 + Branch B overflow 49 if present)
    truth_by_obj: dict[int, dict[str, dict]] = {}
    vmag_by_obj: dict[int, float] = {}
    spd_by_obj: dict[int, float] = {}
    for ow in truth_inv["object_windows"]:
        if ow["window_id"] == WINDOW_B:
            num = int(ow["object_number"])
            truth_by_obj[num] = {
                str(e["exposure_id"]): e["midpoint_prediction"]
                for e in ow["truth_record"]["exposures"]
            }
            vmag_by_obj[num] = float(ow["eligibility"]["median_predicted_v"])
            spd_by_obj[num] = float(ow["eligibility"]["fit_speed_arcsec_min"])

    # Also load Branch B 49 overflow Horizons objects (ephemeris has 18 rows = 6 exposures x [start, mid, end])
    bb_prog_path = PLANS / "reports/evidence/phase06/branch-b-horizons-completion-audit-2026-11-23/horizons-completion-progress.json"
    obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v4/bundles/{CASE_B}/data/derived/phase03/observation-set.json"
    obs_set = json.loads(obs_path.read_text())
    exp_ids_ordered = [str(ex["exposure_id"]) for ex in obs_set["exposures"]]
    if bb_prog_path.exists():
        bb_prog = json.loads(bb_prog_path.read_text())
        if isinstance(bb_prog, list):
            for item in bb_prog:
                num = int(item["object_number"])
                eph = item.get("ephemeris", [])
                if num not in truth_by_obj and len(eph) == 18:
                    mids = [eph[3 * i + 1] for i in range(6)]
                    truth_by_obj[num] = {
                        exp_ids_ordered[i]: {"ra_deg": float(mids[i]["ra_deg"]), "dec_deg": float(mids[i]["dec_deg"])}
                        for i in range(6)
                    }
                    vs = [float(m["predicted_v"]) for m in mids if m.get("predicted_v") is not None]
                    if vs:
                        vmag_by_obj[num] = float(np.median(vs))
    print(f"Loaded Horizons truth for {len(truth_by_obj)} numbered objects in Window B (20 initial + 49 overflow)", flush=True)
    print(f"Preparing 6 full 3072x3080 exposures for Window B ({CASE_B})...", flush=True)
    prepared = [
        prepare_exposure(ROOT / ex["science"]["path"], ROOT / ex["mask"]["path"], ex["row"], exposure_id=ex["exposure_id"])
        for ex in obs_set["exposures"]
    ]

    ref = prepared[0]
    ny, nx = ref.image.shape
    print(f"Full quadrant shape: {ny}x{nx}; aligning all 6 exposures to exposure 0 WCS grid...", flush=True)
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra_grid, dec_grid = ref.wcs.pixel_to_world_values(xx, yy)

    aligned_subs = []
    aligned_bads = []
    for i, exp in enumerate(prepared):
        img_f = exp.image.astype(np.float64)
        bad_f = exp.mask.astype(bool)
        bg = sep.Background(np.ascontiguousarray(np.where(bad_f, 0.0, img_f), dtype=np.float64), mask=np.ascontiguousarray(bad_f, dtype=bool), bw=64, bh=64)
        sub_nat = img_f - bg.back().astype(np.float64)
        if i == 0:
            warped = sub_nat
            wbad = bad_f
        else:
            xi, yi = exp.wcs.world_to_pixel_values(ra_grid, dec_grid)
            warped = map_coordinates(np.where(bad_f, 0.0, sub_nat), [yi, xi], order=3, mode="constant", cval=np.nan)
            wbad = map_coordinates(bad_f.astype(np.float64), [yi, xi], order=0, mode="constant", cval=1.0) > 0.5
        wbad |= ~np.isfinite(warped)
        aligned_subs.append(np.where(wbad, np.nan, warped))
        aligned_bads.append(wbad)

    stack = np.stack(aligned_subs, axis=0)
    with np.errstate(all="ignore"):
        med_all = np.nanmedian(stack, axis=0)
    bright = np.isfinite(med_all) & (med_all > 500.0) & (med_all < 20000.0)
    scales = []
    for i in range(len(prepared)):
        gb = bright & (~aligned_bads[i]) & np.isfinite(aligned_subs[i])
        ratio = float(np.nanmedian(aligned_subs[i][gb] / med_all[gb])) if np.count_nonzero(gb) >= 100 else 1.0
        scales.append(ratio if 0.2 <= ratio <= 5.0 else 1.0)
    scaled_stack = np.stack([aligned_subs[i] / scales[i] for i in range(len(prepared))], axis=0)

    diff_imgs = []
    diff_bads = []
    ref_imgs = []
    for i in range(len(prepared)):
        others = np.delete(scaled_stack, i, axis=0)
        n_valid = np.sum(np.isfinite(others), axis=0)
        with np.errstate(all="ignore"):
            ref_med = np.nanmedian(others, axis=0)
        dimg = (scaled_stack[i] - ref_med) * scales[i]
        dbad = aligned_bads[i] | (n_valid < 3) | (~np.isfinite(dimg)) | (np.isfinite(med_all) & (med_all > 15000.0))
        diff_imgs.append(np.where(dbad, 0.0, dimg))
        diff_bads.append(dbad)
        ref_imgs.append(np.where(np.isfinite(ref_med), ref_med * scales[i], 0.0))

    t_prep = time.monotonic() - t0
    print(f"Full-frame difference stack built in {t_prep:.1f}s. Running 3x3 tiled extraction + linking...", flush=True)

    # 3x3 overlapping tiles of 1080x1080 (with ~80px overlap so no asteroid is cut at a tile seam)
    # 1080px keeps tangent-plane radius well within 0.25 deg!
    tile_size = 1080
    x_starts = [0, 996, nx - tile_size]
    y_starts = [0, 1000, ny - tile_size]
    link_cfg = config.values["linking"]
    limits = config.values["limits"]

    all_tracklets = []
    tile_reports = []
    seen_member_sets = set()

    for ty_i, y0 in enumerate(y_starts):
        for tx_i, x0 in enumerate(x_starts):
            y1, x1 = y0 + tile_size, x0 + tile_size
            tile_wcs = ref.wcs.slice((slice(y0, y1), slice(x0, x1)))
            tile_dets = []
            for i, exp in enumerate(prepared):
                found = extract_candidates_clean_false(
                    diff_imgs[i][y0:y1, x0:x1],
                    diff_bads[i][y0:y1, x0:x1],
                    tile_wcs,
                    exposure_id=exp.exposure_id,
                    time_tai_mjd=exp.midpoint_tai_mjd,
                    seeing_fwhm_px=exp.seeing_fwhm_px,
                    registration_scatter_arcsec=0.2,
                    exposure_seconds=exp.exposure_seconds,
                    time_source=exp.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                    allow_obj_merged=True,
                )
                tile_dets.extend(
                    filter_diff_dipoles(found, diff_imgs[i][y0:y1, x0:x1], ref_imgs[i][y0:y1, x0:x1])
                )
            stat_ids, _, _ = suppress_stationary(tile_dets)
            li = [
                replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
                if d.detection_id in stat_ids else d
                for d in tile_dets
            ]
            res = bounded_link_result(
                li,
                min_speed=link_cfg["min_speed_arcsec_min"],
                max_speed=link_cfg["max_speed_arcsec_min"],
                max_chi2_reduced=link_cfg["max_reduced_chi2"],
                max_hypotheses=limits["active_hypotheses"],
                max_seed_pairs=limits["seed_pairs"],
                max_final_hypotheses=limits["final_hypotheses"],
                deadline_seconds=60.0,
            )
            det_lookup = {d.detection_id: d for d in tile_dets}
            tile_matched = []
            tile_unmatched = 0
            for trk in res.tracklets:
                # Deduplicate across overlapping tiles by rounded (exposure_id, ra, dec)
                sig = tuple(
                    (det_lookup[m].exposure_id, round(det_lookup[m].ra_deg, 4), round(det_lookup[m].dec_deg, 4))
                    for m in trk.member_ids
                )
                if sig in seen_member_sets:
                    continue
                seen_member_sets.add(sig)
                hit_obj = None
                mean_sep = None
                for obj_num, exps_map in truth_by_obj.items():
                    seps = []
                    for mid in trk.member_ids:
                        d = det_lookup[mid]
                        mp = exps_map.get(str(d.exposure_id))
                        if mp:
                            s = float(SkyCoord(d.ra_deg, d.dec_deg, unit="deg").separation(SkyCoord(mp["ra_deg"], mp["dec_deg"], unit="deg")).arcsec)
                            if s <= 2.0:
                                seps.append(s)
                    if len(seps) >= 4:
                        hit_obj = obj_num
                        mean_sep = round(float(np.mean(seps)), 3)
                        break
                if hit_obj is not None:
                    tile_matched.append(hit_obj)
                else:
                    tile_unmatched += 1
                all_tracklets.append(
                    {
                        "tile": f"t{ty_i}_{tx_i}",
                        "n_members": len(trk.member_ids),
                        "speed_arcsec_min": round(trk.speed_arcsec_min, 4),
                        "reduced_chi2": round(trk.reduced_chi2, 4),
                        "origin_ra_deg": round(trk.origin_ra_deg, 6),
                        "origin_dec_deg": round(trk.origin_dec_deg, 6),
                        "matched_object_number": hit_obj,
                        "truth_v_mag": vmag_by_obj.get(hit_obj) if hit_obj else None,
                        "truth_speed": round(spd_by_obj[hit_obj], 4) if hit_obj and hit_obj in spd_by_obj else None,
                        "mean_truth_sep_arcsec": mean_sep,
                    }
                )
            tile_reports.append(
                {
                    "tile": f"t{ty_i}_{tx_i}",
                    "x_range": [x0, x1],
                    "y_range": [y0, y1],
                    "linker_input": sum(d.eligible for d in li),
                    "link_seconds": round(res.linker_elapsed_seconds, 3),
                    "new_matched": sorted(set(tile_matched)),
                    "new_unmatched": tile_unmatched,
                }
            )
            print(
                f"  tile t{ty_i}_{tx_i} [{x0}:{x1}, {y0}:{y1}] li={sum(d.eligible for d in li):4d} "
                f"t={res.linker_elapsed_seconds:.2f}s matched={sorted(set(tile_matched))} unm={tile_unmatched}",
                flush=True,
            )

    matched_objs = sorted({t["matched_object_number"] for t in all_tracklets if t["matched_object_number"] is not None})
    unmatched_trks = [t for t in all_tracklets if t["matched_object_number"] is None]
    out = {
        "experiment": "exp5_full_frame_diff_demo",
        "case_id": CASE_B,
        "window_id": WINDOW_B,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "prep_diff_seconds": round(t_prep, 2),
        "baseline_phase05_result": {"recovered_known_objects": 0, "false_tracklets": 1, "note": "Fake tracklet B from 4 stationary stars in 1024x1024 ROI"},
        "full_frame_diff_result": {
            "total_unique_tracklets": len(all_tracklets),
            "recovered_known_horizons_20_objects": matched_objs,
            "recovered_known_count": len(matched_objs),
            "unmatched_tracklets_count": len(unmatched_trks),
            "total_linker_input_across_9_tiles": sum(r["linker_input"] for r in tile_reports),
        },
        "tracklets": all_tracklets,
        "tiles": tile_reports,
    }
    (OUT_DIR / "exp5_full_frame_diff_demo.json").write_text(json.dumps(out, indent=2))
    print("\n=== EXP 5 SUMMARY (FULL-FRAME 3072x3080 WINDOW B) ===")
    print(f"Elapsed: {out['elapsed_seconds']}s (diff prep: {out['prep_diff_seconds']}s)")
    print(f"Matched known asteroids (from initial 20 Horizons truth): {len(matched_objs)} -> {matched_objs}")
    print(f"Unmatched tracklets (may include overflow 49 known asteroids or unnumbered): {len(unmatched_trks)}")
    for t in all_tracklets:
        print(f"  {t}")


if __name__ == "__main__":
    main()
