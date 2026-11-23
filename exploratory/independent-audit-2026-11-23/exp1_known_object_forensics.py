#!/usr/bin/env python3
"""Experiment 1: Pixel-to-Tracklet Forensics of Phase-05 Known Solar System Objects.

Strictly read-only on all historical Phase-05 FITS/catalog/truth files.
Outputs JSON & CSV summaries into exploratory/independent-audit-2026-11-23/.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
import sep

from indoria.experiments.config import load_phase02_config
from indoria.experiments.workflow import _crop_set, _registration
from indoria.images.preparation import prepare_exposure
from indoria.motion.extract import extract_candidates, mask_from_ztf_bits
from indoria.motion.link import bounded_link_result, suppress_stationary

ROOT = Path("/home/aindoria/Projects/indoria-survey")
PLANS = Path("/home/aindoria/Projects/indoria-survey-plans")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"


def clipped_stats(values: np.ndarray, sigma: float = 3.0, iters: int = 5) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return float("nan"), float("nan")
    for _ in range(iters):
        med = float(np.median(v))
        mad = float(1.4826 * np.median(np.abs(v - med)))
        if not np.isfinite(mad) or mad <= 0:
            return med, float(np.std(v))
        keep = v[np.abs(v - med) <= sigma * mad]
        if keep.size == v.size or keep.size < 10:
            break
        v = keep
    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med)))
    return med, mad if mad > 0 else float(np.std(v))


def aperture_phot(
    img: np.ndarray,
    bad: np.ndarray,
    x: float,
    y: float,
    r_ap: float = 3.0,
    r_in: float = 8.0,
    r_out: float = 14.0,
) -> dict[str, Any]:
    ny, nx = img.shape
    ix, iy = int(round(x)), int(round(y))
    pad = int(math.ceil(r_out)) + 2
    x0, x1 = max(0, ix - pad), min(nx, ix + pad + 1)
    y0, y1 = max(0, iy - pad), min(ny, iy + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return {"snr": float("nan"), "flux": float("nan"), "rms": float("nan"), "masked_ap": True}
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - x, yy - y)
    sub = img[y0:y1, x0:x1]
    sub_bad = bad[y0:y1, x0:x1]
    ap = dist <= r_ap
    ann = (dist >= r_in) & (dist <= r_out) & (~sub_bad) & np.isfinite(sub)
    if np.count_nonzero(ann) < 20 or np.count_nonzero(ap) == 0:
        return {"snr": float("nan"), "flux": float("nan"), "rms": float("nan"), "masked_ap": True}
    bkg, rms = clipped_stats(sub[ann])
    ap_good = ap & np.isfinite(sub)
    n_ap = int(np.count_nonzero(ap_good))
    n_masked = int(np.count_nonzero(ap & sub_bad))
    flux = float(np.sum(sub[ap_good] - bkg))
    noise = float(rms * math.sqrt(n_ap)) if rms > 0 and n_ap > 0 else float("nan")
    snr = float(flux / noise) if noise > 0 and np.isfinite(noise) else float("nan")
    return {
        "snr": snr,
        "flux": flux,
        "bkg": bkg,
        "rms": rms,
        "n_ap": n_ap,
        "n_masked_ap": n_masked,
        "masked_ap": n_masked > 0,
    }


def local_diff_phot(
    frames: list[tuple[np.ndarray, np.ndarray, WCS]],
    target_idx: int,
    ra_deg: float,
    dec_deg: float,
    stamp_half: int = 25,
) -> dict[str, Any]:
    """Compute leave-one-out median-stack difference aperture photometry on a local stamp."""
    img_t, bad_t, wcs_t = frames[target_idx]
    ny, nx = img_t.shape
    xt, yt = wcs_t.world_to_pixel_values(ra_deg, dec_deg)
    xt, yt = float(xt), float(yt)
    ix, iy = int(round(xt)), int(round(yt))
    if ix - stamp_half < 0 or ix + stamp_half + 1 > nx or iy - stamp_half < 0 or iy + stamp_half + 1 > ny:
        return {"diff_snr": float("nan"), "diff_flux": float("nan"), "n_ref": 0}
    x0, x1 = ix - stamp_half, ix + stamp_half + 1
    y0, y1 = iy - stamp_half, iy + stamp_half + 1
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ra_grid, dec_grid = wcs_t.pixel_to_world_values(xx, yy)

    target_patch = img_t[y0:y1, x0:x1].astype(np.float64)
    target_bad = bad_t[y0:y1, x0:x1]
    t_bkg, _ = clipped_stats(target_patch[~target_bad])
    target_sub = target_patch - t_bkg

    ref_stack = []
    for j, (img_j, bad_j, wcs_j) in enumerate(frames):
        if j == target_idx:
            continue
        xj, yj = wcs_j.world_to_pixel_values(ra_grid, dec_grid)
        if not np.all(np.isfinite(xj)) or not np.all(np.isfinite(yj)):
            continue
        warped = map_coordinates(img_j.astype(np.float64), [yj, xj], order=1, mode="constant", cval=np.nan)
        warped_bad = map_coordinates(bad_j.astype(np.float64), [yj, xj], order=0, mode="constant", cval=1.0) > 0.5
        valid = np.isfinite(warped) & (~warped_bad)
        if np.count_nonzero(valid) < 100:
            continue
        j_bkg, _ = clipped_stats(warped[valid])
        warped_sub = warped - j_bkg
        warped_sub[~valid] = np.nan
        ref_stack.append(warped_sub)
    if len(ref_stack) < 2:
        return {"diff_snr": float("nan"), "diff_flux": float("nan"), "n_ref": len(ref_stack)}
    with np.errstate(all="ignore"):
        ref_med = np.nanmedian(np.stack(ref_stack, axis=0), axis=0)
    diff = target_sub - ref_med
    diff_bad = target_bad | (~np.isfinite(diff))
    res = aperture_phot(diff, diff_bad, xt - x0, yt - y0)
    return {
        "diff_snr": res["snr"],
        "diff_flux": res["flux"],
        "diff_rms": res.get("rms", float("nan")),
        "n_ref": len(ref_stack),
        "diff_masked_ap": res["masked_ap"],
    }


def load_window_frames(window: dict) -> list[tuple[np.ndarray, np.ndarray, WCS, dict]]:
    frames = []
    sci_prods = sorted(
        [p for p in window["products"] if p["product_kind"] == "science"],
        key=lambda x: x["exposure_ordinal"],
    )
    msk_prods = sorted(
        [p for p in window["products"] if p["product_kind"] == "mask"],
        key=lambda x: x["exposure_ordinal"],
    )
    for sp, mp in zip(sci_prods, msk_prods, strict=True):
        with fits.open(ROOT / sp["path"], mode="readonly", memmap=False) as h1:
            img = np.asarray(h1[0].data, dtype=np.float64)
            hdr = h1[0].header.copy()
        with fits.open(ROOT / mp["path"], mode="readonly", memmap=False) as h2:
            raw_mask = np.asarray(h2[0].data, dtype=np.int64)
        bad, _ = mask_from_ztf_bits(raw_mask)
        bad |= ~np.isfinite(img)
        if "SATURATE" in hdr and np.isfinite(float(hdr["SATURATE"])):
            bad |= img >= float(hdr["SATURATE"])
        wcs = WCS(hdr).celestial
        meta = {
            "exposure_ordinal": sp["exposure_ordinal"],
            "magzp": float(hdr["MAGZP"]) if "MAGZP" in hdr else None,
            "maglim": float(hdr["MAGLIM"]) if "MAGLIM" in hdr else None,
            "seeing_hdr": float(hdr["SEEING"]) if "SEEING" in hdr else None,
            "sci_path": sp["path"],
            "msk_path": mp["path"],
        }
        frames.append((img, bad, wcs, meta))
    return frames


def trace_in_candidates(
    cands_data: dict, exposure_id: str, ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0
) -> list[dict]:
    target = SkyCoord(ra_deg, dec_deg, unit="deg")
    hits = []
    for d in cands_data.get("detections", []):
        if str(d["exposure_id"]) != str(exposure_id):
            continue
        sep_arcsec = float(
            target.separation(SkyCoord(d["ra_deg"], d["dec_deg"], unit="deg")).arcsec
        )
        if sep_arcsec <= radius_arcsec:
            hits.append(
                {
                    "detection_id": d["detection_id"],
                    "sep_arcsec": round(sep_arcsec, 4),
                    "eligible": d["eligible"],
                    "quality_reasons": d["quality_reasons"],
                    "flags": d.get("sep_flags", d.get("flags", 0)),
                    "snr": round(float(d["snr"]), 3),
                    "fwhm": round(float(d.get("fwhm_px", d.get("fwhm", 0.0))), 3),
                    "axis_ratio": round(float(d["axis_ratio"]), 3),
                    "aperture_mask_fraction": round(float(d.get("aperture_mask_fraction", 0.0)), 4),
                    "stationary": d.get("stationary_group_id") is not None or ("stationary_source" in d.get("quality_reasons", [])),
                }
            )
    return sorted(hits, key=lambda h: h["sep_arcsec"])


def run_frozen_pipeline_on_crashed_window(window: dict, obs_set: dict, config) -> dict[str, Any]:
    """Run exact frozen Phase-02 prepare -> 1024 crop -> extract -> suppress -> link in memory."""
    t0 = time.monotonic()
    prepared = []
    for entry in obs_set["exposures"]:
        sci = ROOT / entry["science"]["path"]
        msk = ROOT / entry["mask"]["path"]
        prepared.append(prepare_exposure(sci, msk, entry["row"], exposure_id=entry["exposure_id"]))
    cropped, roi_transforms = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))

    def extract_all(scatter: float):
        out = []
        for exp in cropped:
            out.append(
                extract_candidates(
                    exp.image,
                    exp.mask,
                    exp.wcs,
                    exposure_id=exp.exposure_id,
                    time_tai_mjd=exp.midpoint_tai_mjd,
                    seeing_fwhm_px=exp.seeing_fwhm_px,
                    registration_scatter_arcsec=scatter,
                    exposure_seconds=exp.exposure_seconds,
                    time_source=exp.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                )
            )
        return out

    dets_by_frame = extract_all(0.2)
    reg_scatter, _ = _registration(dets_by_frame[0], dets_by_frame[1:], cropped[0].image.shape)
    if reg_scatter > 0.2:
        dets_by_frame = extract_all(reg_scatter)
    detections = [d for fr in dets_by_frame for d in fr]
    stat_ids, stat_groups, _ = suppress_stationary([d for d in detections if d.eligible])
    link_input = [
        replace(
            d,
            eligible=False,
            quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})),
        )
        if d.detection_id in stat_ids
        else d
        for d in detections
    ]
    link_cfg = config.values["linking"]
    limits = config.values["limits"]
    linked = bounded_link_result(
        link_input,
        min_speed=link_cfg["min_speed_arcsec_min"],
        max_speed=link_cfg["max_speed_arcsec_min"],
        max_chi2_reduced=link_cfg["max_reduced_chi2"],
        max_hypotheses=limits["active_hypotheses"],
        max_seed_pairs=limits["seed_pairs"],
        max_final_hypotheses=limits["final_hypotheses"],
        deadline_seconds=120.0,
    )
    elapsed = time.monotonic() - t0
    return {
        "elapsed_seconds": round(elapsed, 2),
        "registration_scatter_arcsec": round(reg_scatter, 4),
        "total_detections": len(detections),
        "eligible_detections": sum(d.eligible for d in detections),
        "stationary_flagged": len(stat_ids),
        "linker_input": sum(d.eligible for d in link_input),
        "tracklets": linked.tracklets,
        "detections": detections,
        "stat_ids": stat_ids,
        "link_counts": {
            "raw_candidate_pairs": linked.raw_candidate_pairs,
            "exact_admissible_seed_pairs": linked.exact_admissible_seed_pairs,
            "root_viable_seeds": linked.root_viable_seeds,
            "active_hypotheses": linked.active_hypotheses,
            "final_hypotheses": linked.final_hypotheses,
        },
    }


def main() -> None:
    t_start = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    truth_inv = json.loads((ROOT / "data/derived/phase05/truth-v1/truth-inventory.json").read_text())
    freeze_a = json.loads((ROOT / "data/derived/phase05/product-acquisition-v1/freeze-a.json").read_text())
    score = json.loads((PLANS / "reports/evidence/phase05/truth-v1/sealed-score.json").read_text())
    config = load_phase02_config(ROOT / "configs/phase02/detect-link.toml", ROOT)

    win_by_id = {w["window_id"]: w for w in freeze_a["ordered_windows"]}
    wid_to_res = {}
    for p in (ROOT / "data/derived/phase05/blind-v1-execution-v4/results").glob("*.json"):
        d = json.loads(p.read_text())
        wid_to_res[d["window_id"]] = d

    score_ow_map = {(ow["window_id"], ow["object_number"]): ow for ow in score["object_windows"]}

    # Also load Branch B audit newly-found eligible objects if available
    branch_b_path = PLANS / "reports/evidence/phase06/branch-b-horizons-completion-audit-2026-11-23/association-69.json"
    branch_b_extra = []
    if branch_b_path.exists():
        bb = json.loads(branch_b_path.read_text())
        for ow in bb.get("object_windows", []):
            if ow.get("eligibility", {}).get("eligible"):
                branch_b_extra.append(ow)

    # Identify all 11 ROI-eligible object-windows AND group by window
    elig_ows = [ow for ow in truth_inv["object_windows"] if ow["eligibility"]["eligible"]]
    needed_wids = {ow["window_id"] for ow in elig_ows}

    # Also find all 84 full-frame (0.3-30"/min, V<=21.5, >=4 apps inside 3072x3080) objects across all 22 downloaded windows
    downloaded_wids = [
        w["window_id"]
        for w in freeze_a["ordered_windows"]
        if sum(1 for p in w["products"] if p["product_kind"] == "science" and p["status"] == "downloaded") == 6
    ]
    print(f"Downloaded Phase-05 windows: {len(downloaded_wids)}, ROI-eligible objects: {len(elig_ows)}")

    # Load candidates.json cache for succeeded windows
    cands_cache: dict[str, dict] = {}

    def get_cands(wid: str) -> dict | None:
        if wid in cands_cache:
            return cands_cache[wid]
        cid = wid_to_res[wid]["case_id"]
        cpath = ROOT / f"data/derived/phase05/blind-v1-execution-v4/outputs/{cid}/runs/phase02/phase05-{cid}/candidates.json"
        if not cpath.exists():
            cands_cache[wid] = None
            return None
        data = json.loads(cpath.read_text())
        data["_stat_set"] = set(data.get("stationary_detection_ids", []))
        cands_cache[wid] = data
        return data

    # Part A: Run frozen Phase-02 pipeline on the 3 crashed-but-downloaded windows!
    crashed_wids = [
        wid for wid in downloaded_wids if wid_to_res[wid]["status"] != "success"
    ]
    crashed_runs: dict[str, dict] = {}
    crashed_summaries: dict[str, dict] = {}
    for wid in crashed_wids:
        cid = wid_to_res[wid]["case_id"]
        # Load observation_set from blind-v1-execution-v3 bundles (exists for all 3 crashed windows!)
        obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v3/bundles/{cid}/data/derived/phase03/observation-set.json"
        if not obs_path.exists():
            obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v4/bundles/{cid}/data/derived/phase03/observation-set.json"
        if not obs_path.exists():
            print(f"  WARNING: missing observation-set.json for {cid}")
            continue
        print(f"Running frozen Phase-02 pipeline offline on crashed window {cid} ({wid[:10]})...")
        obs_set = json.loads(obs_path.read_text())
        res = run_frozen_pipeline_on_crashed_window(win_by_id[wid], obs_set, config)
        crashed_runs[wid] = res
        # Match tracklets against all ROI-eligible objects in this window
        win_elig = [ow for ow in elig_ows if ow["window_id"] == wid]
        det_lookup = {d.detection_id: d for d in res["detections"]}
        matched_objs = []
        trk_summaries = []
        for trk in res["tracklets"]:
            matched_obj_num = None
            for ow in win_elig:
                exps_by_id = {e["exposure_id"]: e["midpoint_prediction"] for e in ow["truth_record"]["exposures"]}
                n_hit = 0
                seps = []
                for mid in trk.member_ids:
                    d = det_lookup[mid]
                    mp = exps_by_id.get(d.exposure_id)
                    if mp:
                        s = float(SkyCoord(d.ra_deg, d.dec_deg, unit="deg").separation(SkyCoord(mp["ra_deg"], mp["dec_deg"], unit="deg")).arcsec)
                        if s <= 2.0:
                            n_hit += 1
                            seps.append(round(s, 3))
                if n_hit >= 4:
                    matched_obj_num = ow["object_number"]
                    matched_objs.append(matched_obj_num)
                    break
            trk_summaries.append(
                {
                    "n_members": len(trk.member_ids),
                    "speed_arcsec_min": round(trk.speed_arcsec_min, 4),
                    "reduced_chi2": round(trk.reduced_chi2, 4),
                    "matched_object_number": matched_obj_num,
                    "member_ids": list(trk.member_ids),
                }
            )
        crashed_summaries[wid] = {
            "case_id": cid,
            "window_id": wid,
            "original_failure_code": wid_to_res[wid].get("failure_code"),
            "original_failure_stage": wid_to_res[wid].get("failure_stage"),
            "elapsed_seconds": res["elapsed_seconds"],
            "registration_scatter_arcsec": res["registration_scatter_arcsec"],
            "total_detections": res["total_detections"],
            "eligible_detections": res["eligible_detections"],
            "stationary_flagged": res["stationary_flagged"],
            "linker_input": res["linker_input"],
            "link_counts": res["link_counts"],
            "tracklet_count": len(res["tracklets"]),
            "tracklets": trk_summaries,
            "recovered_eligible_objects": sorted(set(matched_objs)),
            "expected_eligible_objects": sorted(ow["object_number"] for ow in win_elig),
        }
        print(
            f"  -> {cid}: {len(res['tracklets'])} tracklets, recovered={sorted(set(matched_objs))} / expected={sorted(ow['object_number'] for ow in win_elig)}, time={res['elapsed_seconds']}s"
        )

    # Part B: Per-window pixel photometry for ALL 11 ROI-eligible objects AND ALL 84 full-frame known asteroids!
    roi_forensics = []
    full_frame_census = []

    # Group all 236 truth_inv object_windows by window_id so we load each window's 6 FITS only once!
    ows_by_wid: dict[str, list[dict]] = {}
    for ow in truth_inv["object_windows"]:
        ows_by_wid.setdefault(ow["window_id"], []).append(ow)

    for wid in downloaded_wids:
        w = win_by_id[wid]
        cid = wid_to_res[wid]["case_id"]
        w_status = wid_to_res[wid]["status"]
        win_ows = ows_by_wid.get(wid, [])
        if not win_ows:
            continue
        frames_full = load_window_frames(w)
        frames_geom = [(f[0], f[1], f[2]) for f in frames_full]
        maglims = [f[3]["maglim"] for f in frames_full if f[3]["maglim"] is not None]
        med_maglim = float(np.median(maglims)) if maglims else None
        cands = get_cands(wid)

        for ow in win_ows:
            elig = ow["eligibility"]
            spd = elig.get("fit_speed_arcsec_min")
            vmag = elig.get("median_predicted_v")
            is_roi_elig = bool(elig["eligible"])
            exps = ow["truth_record"]["exposures"]

            # Check full-frame coverage
            in_full_flags = []
            for idx, e in enumerate(exps):
                mp = e["midpoint_prediction"]
                wcs = frames_full[idx][2]
                ny, nx = frames_full[idx][0].shape
                x, y = wcs.world_to_pixel_values(mp["ra_deg"], mp["dec_deg"])
                in_full_flags.append(bool(15 <= x <= nx - 16 and 15 <= y <= ny - 16))
            n_full = sum(in_full_flags)
            is_full_target = (
                n_full >= 4
                and spd is not None
                and 0.3 <= spd <= 30.0
                and vmag is not None
                and vmag <= 21.5
            )
            if not is_roi_elig and not is_full_target:
                continue

            # Measure raw pixel SNR and leave-one-out diff pixel SNR across all 6 frames
            per_exp = []
            raw_snr_ge5 = 0
            diff_snr_ge5 = 0
            diff_snr_ge4 = 0
            for idx, e in enumerate(exps):
                mp = e["midpoint_prediction"]
                img, bad, wcs, meta = frames_full[idx]
                x, y = wcs.world_to_pixel_values(mp["ra_deg"], mp["dec_deg"])
                x, y = float(x), float(y)
                rphot = aperture_phot(img, bad, x, y) if in_full_flags[idx] else {"snr": float("nan"), "masked_ap": True}
                dphot = local_diff_phot(frames_geom, idx, mp["ra_deg"], mp["dec_deg"]) if in_full_flags[idx] else {"diff_snr": float("nan")}
                if np.isfinite(rphot["snr"]) and rphot["snr"] >= 5.0 and not rphot.get("masked_ap", False):
                    raw_snr_ge5 += 1
                if np.isfinite(dphot["diff_snr"]) and dphot["diff_snr"] >= 5.0 and not dphot.get("diff_masked_ap", False):
                    diff_snr_ge5 += 1
                if np.isfinite(dphot["diff_snr"]) and dphot["diff_snr"] >= 4.0 and not dphot.get("diff_masked_ap", False):
                    diff_snr_ge4 += 1

                rec = {
                    "ordinal": idx,
                    "exposure_id": e["exposure_id"],
                    "ra_deg": mp["ra_deg"],
                    "dec_deg": mp["dec_deg"],
                    "x_full": round(x, 2),
                    "y_full": round(y, 2),
                    "x_roi": round(float(e["geometry"]["x_roi"]), 2) if e["geometry"].get("x_roi") is not None else None,
                    "y_roi": round(float(e["geometry"]["y_roi"]), 2) if e["geometry"].get("y_roi") is not None else None,
                    "raw_snr": round(rphot["snr"], 2) if np.isfinite(rphot["snr"]) else None,
                    "raw_masked_ap": bool(rphot.get("masked_ap", False)),
                    "diff_snr": round(dphot["diff_snr"], 2) if np.isfinite(dphot["diff_snr"]) else None,
                    "diff_masked_ap": bool(dphot.get("diff_masked_ap", False)),
                    "maglim": meta["maglim"],
                }
                if is_roi_elig:
                    if cands is not None:
                        rec["retained_candidates_within_5arcsec"] = trace_in_candidates(
                            cands, e["exposure_id"], mp["ra_deg"], mp["dec_deg"], 5.0
                        )
                    elif wid in crashed_runs:
                        # Trace inside our offline replay of the crashed window
                        cr = crashed_runs[wid]
                        target = SkyCoord(mp["ra_deg"], mp["dec_deg"], unit="deg")
                        hits = []
                        for d in cr["detections"]:
                            if d.exposure_id != str(e["exposure_id"]):
                                continue
                            s = float(target.separation(SkyCoord(d.ra_deg, d.dec_deg, unit="deg")).arcsec)
                            if s <= 5.0:
                                hits.append(
                                    {
                                        "detection_id": d.detection_id,
                                        "sep_arcsec": round(s, 4),
                                        "eligible": d.eligible,
                                        "quality_reasons": list(d.quality_reasons),
                                        "flags": d.flags,
                                        "snr": round(d.snr, 3),
                                        "fwhm": round(d.fwhm, 3),
                                        "stationary": d.detection_id in cr["stat_ids"],
                                    }
                                )
                        rec["offline_replay_candidates_within_5arcsec"] = sorted(hits, key=lambda h: h["sep_arcsec"])
                per_exp.append(rec)

            raw_snrs = [p["raw_snr"] for p in per_exp if p["raw_snr"] is not None]
            diff_snrs = [p["diff_snr"] for p in per_exp if p["diff_snr"] is not None]
            summary_row = {
                "object_number": ow["object_number"],
                "window_id": wid,
                "case_id": cid,
                "window_status": w_status,
                "roi_eligible": is_roi_elig,
                "median_v": round(float(vmag), 3),
                "median_maglim": round(med_maglim, 3) if med_maglim is not None else None,
                "v_minus_maglim": round(float(vmag) - med_maglim, 3) if med_maglim is not None else None,
                "speed_arcsec_min": round(float(spd), 4),
                "n_in_full_frame": n_full,
                "raw_pixel_snr_ge5": raw_snr_ge5,
                "diff_pixel_snr_ge5": diff_snr_ge5,
                "diff_pixel_snr_ge4": diff_snr_ge4,
                "median_raw_snr": round(float(np.median(raw_snrs)), 2) if raw_snrs else None,
                "median_diff_snr": round(float(np.median(diff_snrs)), 2) if diff_snrs else None,
            }
            if is_full_target:
                full_frame_census.append(summary_row)
            if is_roi_elig:
                s_ow = score_ow_map.get((wid, ow["object_number"]), {})
                roi_forensics.append(
                    {
                        **summary_row,
                        "sealed_raw_matched": s_ow.get("raw_matched_appearances"),
                        "sealed_post_stat_matched": s_ow.get("post_stationarity_matched_appearances"),
                        "sealed_tracklet_member_support": s_ow.get("tracklet_member_support"),
                        "sealed_recovered": s_ow.get("recovered"),
                        "offline_crashed_replay_recovered": (
                            ow["object_number"] in crashed_summaries[wid]["recovered_eligible_objects"]
                            if wid in crashed_summaries
                            else None
                        ),
                        "per_exposure": per_exp,
                    }
                )

    # Aggregate statistics
    summary = {
        "experiment": "exp1_known_object_forensics",
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "downloaded_windows": len(downloaded_wids),
        "crashed_windows_replayed_offline": list(crashed_summaries.values()),
        "roi_eligible_count": len(roi_forensics),
        "roi_eligible_sealed_recovered": sum(1 for r in roi_forensics if r["sealed_recovered"]),
        "roi_eligible_recovered_including_crashed_replay": sum(
            1 for r in roi_forensics if r["sealed_recovered"] or r["offline_crashed_replay_recovered"]
        ),
        "roi_eligible_with_diff_snr_ge5_in_4plus_frames": sum(
            1 for r in roi_forensics if r["diff_pixel_snr_ge5"] >= 4
        ),
        "full_frame_count": len(full_frame_census),
        "full_frame_outside_roi": sum(1 for r in full_frame_census if not r["roi_eligible"]),
        "full_frame_with_diff_snr_ge5_in_4plus_frames": sum(
            1 for r in full_frame_census if r["diff_pixel_snr_ge5"] >= 4
        ),
        "full_frame_with_diff_snr_ge4_in_4plus_frames": sum(
            1 for r in full_frame_census if r["diff_pixel_snr_ge4"] >= 4
        ),
        "full_frame_in_completed_windows_with_diff_snr_ge5_in_4plus": sum(
            1 for r in full_frame_census if r["window_status"] == "success" and r["diff_pixel_snr_ge5"] >= 4
        ),
        "roi_forensics": roi_forensics,
        "full_frame_census": sorted(full_frame_census, key=lambda r: r["median_v"]),
    }

    (OUT_DIR / "exp1_known_object_forensics.json").write_text(json.dumps(summary, indent=2))
    with (OUT_DIR / "exp1_full_frame_census.csv").open("w", newline="") as f:
        fields = list(full_frame_census[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary["full_frame_census"])

    print("\n=== EXP 1 SUMMARY ===")
    print(f"Elapsed: {summary['elapsed_seconds']}s")
    print(f"ROI-eligible (11): sealed recovered = {summary['roi_eligible_sealed_recovered']}/11, "
          f"with crashed-window offline replay = {summary['roi_eligible_recovered_including_crashed_replay']}/11, "
          f"diff-SNR>=5 in >=4 frames = {summary['roi_eligible_with_diff_snr_ge5_in_4plus_frames']}/11")
    print(f"Full-frame (84): outside ROI = {summary['full_frame_outside_roi']}/84, "
          f"diff-SNR>=5 in >=4 frames = {summary['full_frame_with_diff_snr_ge5_in_4plus_frames']}/84 "
          f"(completed windows: {summary['full_frame_in_completed_windows_with_diff_snr_ge5_in_4plus']})")
    print("\n--- All 11 ROI-eligible objects ---")
    for r in sorted(roi_forensics, key=lambda x: x["median_v"]):
        print(
            f"obj={r['object_number']:>6} V={r['median_v']:5.2f} maglim={r['median_maglim']} "
            f"win={r['window_status']:7} med_raw_snr={str(r['median_raw_snr']):>6} "
            f"med_diff_snr={str(r['median_diff_snr']):>6} diff>=5:{r['diff_pixel_snr_ge5']}/6 "
            f"sealed={r['sealed_raw_matched']}/{r['sealed_post_stat_matched']}/{r['sealed_recovered']} "
            f"replay={r['offline_crashed_replay_recovered']}"
        )


if __name__ == "__main__":
    main()
