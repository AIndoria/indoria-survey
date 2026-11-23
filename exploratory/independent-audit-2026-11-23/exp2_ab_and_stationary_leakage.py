#!/usr/bin/env python3
"""Experiment 2: Independent Verification of Phase-05 A/B False Tracklets,
Unexplained Missing Retained Rows (extract.py silent drops), and All-19-Window Stationary Leakage.

Strictly read-only on all historical Phase-05 FITS/catalog/truth files.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import sep

from indoria.experiments.config import load_phase02_config
from indoria.experiments.workflow import _crop_set
from indoria.images.preparation import prepare_exposure
from indoria.motion.extract import mask_from_ztf_bits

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


def fixed_pos_metrics(
    frames: list[tuple[np.ndarray, np.ndarray, WCS, str]],
    ra_deg: float,
    dec_deg: float,
    own_exposure_id: str,
) -> list[dict[str, Any]]:
    """Measure raw fixed-pos SNR, local centroid offset, AND leave-one-out diff SNR across all 6 exposures."""
    rows = []
    stamp_half = 25
    for idx, (img, bad, wcs, exp_id) in enumerate(frames):
        ny, nx = img.shape
        x, y = wcs.world_to_pixel_values(ra_deg, dec_deg)
        x, y = float(x), float(y)
        ix, iy = int(round(x)), int(round(y))
        x0, x1 = max(0, ix - stamp_half), min(nx, ix + stamp_half + 1)
        y0, y1 = max(0, iy - stamp_half), min(ny, iy + stamp_half + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sub = img[y0:y1, x0:x1]
        sub_bad = bad[y0:y1, x0:x1]
        dist = np.hypot(xx - x, yy - y)
        ann = (dist >= 8.0) & (dist <= 14.0) & (~sub_bad) & np.isfinite(sub)
        bkg, rms = clipped_stats(sub[ann])
        ap = (dist <= 3.0) & np.isfinite(sub)
        n_ap = int(np.count_nonzero(ap))
        flux = float(np.sum(sub[ap] - bkg))
        raw_snr = float(flux / (rms * math.sqrt(n_ap))) if rms > 0 and n_ap > 0 else float("nan")

        # Local flux-weighted centroid shift within 3px aperture
        w_vals = np.maximum(sub[ap] - bkg, 0.0)
        if float(np.sum(w_vals)) > 0:
            cx = float(np.sum(w_vals * xx[ap]) / np.sum(w_vals))
            cy = float(np.sum(w_vals * yy[ap]) / np.sum(w_vals))
            cent_offset_px = float(math.hypot(cx - x, cy - y))
        else:
            cent_offset_px = float("nan")

        # Leave-one-out median diff SNR at this fixed sky position
        ra_grid, dec_grid = wcs.pixel_to_world_values(xx, yy)
        t_sub = sub - bkg
        refs = []
        for j, (img_j, bad_j, wcs_j, _) in enumerate(frames):
            if j == idx:
                continue
            xj, yj = wcs_j.world_to_pixel_values(ra_grid, dec_grid)
            warped = map_coordinates(img_j, [yj, xj], order=1, mode="constant", cval=np.nan)
            wbad = map_coordinates(bad_j.astype(float), [yj, xj], order=0, mode="constant", cval=1.0) > 0.5
            valid = np.isfinite(warped) & (~wbad)
            if np.count_nonzero(valid) >= 100:
                jbkg, _ = clipped_stats(warped[valid])
                ws = warped - jbkg
                ws[~valid] = np.nan
                refs.append(ws)
        if len(refs) >= 2:
            with np.errstate(all="ignore"):
                ref_med = np.nanmedian(np.stack(refs, axis=0), axis=0)
            diff = t_sub - ref_med
            diff_ann = (dist >= 8.0) & (dist <= 14.0) & np.isfinite(diff) & (~sub_bad)
            dbkg, drms = clipped_stats(diff[diff_ann])
            dap = (dist <= 3.0) & np.isfinite(diff)
            dflux = float(np.sum(diff[dap] - dbkg))
            diff_snr = float(dflux / (drms * math.sqrt(np.count_nonzero(dap)))) if drms > 0 and np.count_nonzero(dap) > 0 else float("nan")
        else:
            diff_snr = float("nan")

        rows.append(
            {
                "exposure_id": exp_id,
                "is_own_exposure": exp_id == own_exposure_id,
                "raw_fixed_snr": round(raw_snr, 2) if np.isfinite(raw_snr) else None,
                "diff_fixed_snr": round(diff_snr, 2) if np.isfinite(diff_snr) else None,
                "centroid_offset_px": round(cent_offset_px, 3) if np.isfinite(cent_offset_px) else None,
            }
        )
    return rows


def instrument_extract_drops(
    cropped_exposures: list, target_positions: list[dict]
) -> list[dict[str, Any]]:
    """Re-run sep.extract with exact frozen parameters and instrument every silent `continue` drop in extract.py."""
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16
    results = []
    for exp in cropped_exposures:
        data = np.ascontiguousarray(exp.image, dtype=np.float64)
        bad = np.ascontiguousarray(exp.mask, dtype=bool)
        bg = sep.Background(data, mask=bad, bw=64, bh=64)
        sub = np.ascontiguousarray(data - bg.back().astype(np.float64))
        rms = np.ascontiguousarray(bg.rms().astype(np.float64))
        objects_clean = sep.extract(
            sub, 3.0, err=rms, mask=bad, minarea=5, filter_kernel=kernel,
            filter_type="matched", deblend_nthresh=32, deblend_cont=0.005, clean=True
        )
        objects_noclean = sep.extract(
            sub, 3.0, err=rms, mask=bad, minarea=5, filter_kernel=kernel,
            filter_type="matched", deblend_nthresh=32, deblend_cont=0.005, clean=False
        )
        sigma = exp.seeing_fwhm_px / 2.354820045
        radius = max(2, int(np.ceil(3 * sigma)))

        def trace_obj(obj) -> dict[str, Any]:
            x0, y0 = float(obj["x"]), float(obj["y"])
            xa, xb = max(0, int(np.floor(x0)) - radius), min(data.shape[1], int(np.floor(x0)) + radius + 1)
            ya, yb = max(0, int(np.floor(y0)) - radius), min(data.shape[0], int(np.floor(y0)) + radius + 1)
            yy, xx = np.mgrid[ya:yb, xa:xb]
            weights_full = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
            region = weights_full >= np.exp(-4.5)
            valid = region & ~bad[ya:yb, xa:xb]
            if not np.any(valid):
                return {"status": "SILENT_DROP:no_valid_pixels"}
            wi = weights_full[valid]
            intensities = sub[ya:yb, xa:xb][valid]
            flux = float(np.sum(wi * intensities))
            if not np.isfinite(flux) or flux <= 0:
                return {"status": "SILENT_DROP:nonpositive_weighted_flux", "flux": flux}
            ry, rx = np.nonzero(valid)
            coords = np.column_stack((rx + xa, ry + ya)).astype(float)
            centroid = np.sum((wi * intensities)[:, None] * coords, axis=0) / flux
            shift = float(np.linalg.norm(centroid - [x0, y0]))
            if shift > exp.seeing_fwhm_px:
                return {
                    "status": "SILENT_DROP:centroid_shift_gt_seeing_fwhm_px",
                    "sep_xy": [round(x0, 2), round(y0, 2)],
                    "weighted_centroid": [round(float(centroid[0]), 2), round(float(centroid[1]), 2)],
                    "shift_px": round(shift, 3),
                    "seeing_fwhm_px": round(exp.seeing_fwhm_px, 3),
                    "sep_flag": int(obj["flag"]),
                }
            moment = np.array([[obj["x2"], obj["xy"]], [obj["xy"], obj["y2"]]], dtype=float)
            meig = np.linalg.eigvalsh(moment)
            if not np.all(np.isfinite(moment)) or float(np.min(meig)) <= 0:
                return {"status": "SILENT_DROP:nonpositive_moment_eig"}
            ra, dec = exp.wcs.pixel_to_world_values(*centroid)
            return {
                "status": "RETAINED_ROW",
                "sep_xy": [round(x0, 2), round(y0, 2)],
                "weighted_centroid": [round(float(centroid[0]), 2), round(float(centroid[1]), 2)],
                "shift_px": round(shift, 3),
                "sep_flag": int(obj["flag"]),
                "ra_deg": float(ra),
                "dec_deg": float(dec),
            }

        for tp in target_positions:
            tx, ty = exp.wcs.world_to_pixel_values(tp["ra_deg"], tp["dec_deg"])
            tx, ty = float(tx), float(ty)
            # Find nearest raw sep object (clean=True and clean=False) within 5 px
            def nearest(objs):
                best = None
                for o in objs:
                    d = float(math.hypot(float(o["x"]) - tx, float(o["y"]) - ty))
                    if d <= 5.0 and (best is None or d < best[0]):
                        best = (d, o)
                return best

            nc = nearest(objects_clean)
            nnc = nearest(objects_noclean)
            results.append(
                {
                    "label": tp["label"],
                    "member_exposure": tp["member_exposure"],
                    "checked_exposure": exp.exposure_id,
                    "target_roi_xy": [round(tx, 2), round(ty, 2)],
                    "clean_nearest_px": round(nc[0], 3) if nc else None,
                    "clean_trace": trace_obj(nc[1]) if nc else {"status": "NOT_IN_SEP_CLEAN"},
                    "noclean_nearest_px": round(nnc[0], 3) if nnc else None,
                    "noclean_trace": trace_obj(nnc[1]) if nnc else {"status": "NOT_IN_SEP_NOCLEAN"},
                }
            )
    return results


def census_all_19_windows() -> list[dict[str, Any]]:
    """Expand the stationary-leakage census from 4 windows to ALL 19 completed Phase-05 blind windows."""
    outputs_dir = ROOT / "data/derived/phase05/blind-v1-execution-v4/outputs"
    rows = []
    for case_dir in sorted(outputs_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        cid = case_dir.name
        cpath = case_dir / f"runs/phase02/phase05-{cid}/candidates.json"
        tpath = case_dir / f"runs/phase02/phase05-{cid}/tracklets.json"
        if not cpath.exists():
            continue
        data = json.loads(cpath.read_text())
        trk_data = json.loads(tpath.read_text()) if tpath.exists() else {}
        dets = data["detections"]
        stat_set = {d["detection_id"] for d in dets if d.get("stationary_group_id") is not None or "stationary_source" in d.get("quality_reasons", [])}

        # Group all detections by exposure and build 3D unit-vector KD-trees (chord for 1.0")
        by_exp: dict[str, list[dict]] = {}
        for d in dets:
            by_exp.setdefault(str(d["exposure_id"]), []).append(d)
        exps = sorted(by_exp.keys())
        trees_all = {}
        trees_elig = {}
        for e in exps:
            arr = by_exp[e]
            ra = np.deg2rad([x["ra_deg"] for x in arr])
            dec = np.deg2rad([x["dec_deg"] for x in arr])
            vec = np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))
            trees_all[e] = cKDTree(vec)
            earr = [x for x in arr if x["eligible"] or x["detection_id"] in stat_set]
            if earr:
                era = np.deg2rad([x["ra_deg"] for x in earr])
                edec = np.deg2rad([x["dec_deg"] for x in earr])
                evec = np.column_stack((np.cos(edec) * np.cos(era), np.cos(edec) * np.sin(era), np.sin(edec)))
                trees_elig[e] = cKDTree(evec)

        chord_1arcsec = 2.0 * math.sin(math.radians(1.0 / 3600.0) / 2.0)
        # Note: in candidates.json, stationary_source rows have eligible=False and "stationary_source" in quality_reasons!
        # Original eligible (before stationary suppression) = eligible OR in stat_set
        orig_elig_count = sum(1 for d in dets if d["eligible"] or d["detection_id"] in stat_set)
        link_inputs = [d for d in dets if d["eligible"] and d["detection_id"] not in stat_set]
        inelig = [d for d in dets if (not d["eligible"]) and (d["detection_id"] not in stat_set)]
        sep_flag1_inelig = sum(1 for d in inelig if (int(d.get("sep_flags", 0)) & 1) != 0)
        extr_flag_inelig = sum(1 for d in inelig if "extraction_flags" in d["quality_reasons"])

        ge1_other_any = 0
        ge2_other_any = 0
        ge3_other_any = 0
        ge1_other_elig = 0
        for d in link_inputs:
            ra = math.radians(d["ra_deg"])
            dec = math.radians(d["dec_deg"])
            v = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
            own_e = str(d["exposure_id"])
            n_any = 0
            n_el = 0
            for e in exps:
                if e == own_e:
                    continue
                if trees_all[e].query_ball_point(v, chord_1arcsec):
                    n_any += 1
                if e in trees_elig and trees_elig[e].query_ball_point(v, chord_1arcsec):
                    n_el += 1
            if n_any >= 1:
                ge1_other_any += 1
            if n_any >= 2:
                ge2_other_any += 1
            if n_any >= 3:
                ge3_other_any += 1
            if n_el >= 1:
                ge1_other_elig += 1

        n_li = len(link_inputs)
        rows.append(
            {
                "case_id": cid,
                "total_rows": len(dets),
                "eligible_rows": orig_elig_count,
                "stationary_flagged": len(stat_set),
                "ineligible_rows": len(inelig),
                "ineligible_extraction_flags": extr_flag_inelig,
                "ineligible_sep_flag1_merged": sep_flag1_inelig,
                "frac_inelig_sep_flag1": round(sep_flag1_inelig / max(len(inelig), 1), 4),
                "linker_input": n_li,
                "li_with_row_1as_ge1_other": ge1_other_any,
                "li_with_row_1as_ge2_other": ge2_other_any,
                "li_with_row_1as_ge3_other": ge3_other_any,
                "li_with_elig_1as_ge1_other": ge1_other_elig,
                "frac_li_fixed_ge1_other": round(ge1_other_any / max(n_li, 1), 4),
                "frac_li_fixed_ge3_other": round(ge3_other_any / max(n_li, 1), 4),
                "tracklet_count": len(trk_data.get("tracklets", [])),
            }
        )
    return rows


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    handoff = json.loads((PLANS / "reports/evidence/phase05/truth-v1/phase06-unmatched-handoff.json").read_text())
    config = load_phase02_config(ROOT / "configs/phase02/detect-link.toml", ROOT)

    # 1. Independent pixel & leave-one-out diff verification for A, B, K1, K2
    label_map = {
        "8725c120771c09b0c11e20d8": "A_unmatched",
        "1249dd936a4c5c5c93c1ca49": "B_unmatched",
        "df187a8f9c6a08f8e9a54d10": "K1_known_34595",
        "ba15a8a9c1aeefe65824c41f": "K2_known_10873",
    }
    ab_k_verification = {}
    silent_drop_traces = {}

    for entry in handoff["entries"]:
        cid = entry["case_id"]
        label = label_map[cid]
        obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v4/bundles/{cid}/data/derived/phase03/observation-set.json"
        if not obs_path.exists():
            obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v3/bundles/{cid}/data/derived/phase03/observation-set.json"
        obs_set = json.loads(obs_path.read_text())
        prepared = []
        raw_frames = []
        for ex in obs_set["exposures"]:
            sci = ROOT / ex["science"]["path"]
            msk = ROOT / ex["mask"]["path"]
            pe = prepare_exposure(sci, msk, ex["row"], exposure_id=ex["exposure_id"])
            prepared.append(pe)
            raw_frames.append((pe.image, pe.mask, pe.wcs, pe.exposure_id))

        member_checks = []
        target_positions = []
        for m in entry["members"]:
            ra, dec = m["position_icrs_deg"]
            m_exp = str(m["exposure_id"])
            rows = fixed_pos_metrics(raw_frames, ra, dec, m_exp)
            other_raw_snrs = [r["raw_fixed_snr"] for r in rows if not r["is_own_exposure"] and r["raw_fixed_snr"] is not None]
            own_row = next(r for r in rows if r["is_own_exposure"])
            member_checks.append(
                {
                    "exposure_id": m_exp,
                    "detection_id": m["detection_id"],
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "own_raw_snr": own_row["raw_fixed_snr"],
                    "own_diff_snr": own_row["diff_fixed_snr"],
                    "other_exposures_raw_snr_min_med_max": [
                        min(other_raw_snrs), round(float(np.median(other_raw_snrs)), 2), max(other_raw_snrs)
                    ] if other_raw_snrs else None,
                    "other_exposures_raw_snr_ge3_count": sum(1 for s in other_raw_snrs if s >= 3.0),
                    "per_exposure": rows,
                }
            )
            target_positions.append({"label": label, "member_exposure": m_exp, "ra_deg": ra, "dec_deg": dec})
        ab_k_verification[label] = member_checks

        # 2. Instrument silent extract.py drops on A and B!
        if label.startswith(("A_", "B_")):
            cropped, _ = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))
            silent_drop_traces[label] = instrument_extract_drops(cropped, target_positions)

    # 3. All-19-window stationary-leakage census
    census = census_all_19_windows()
    tot_li = sum(r["linker_input"] for r in census)
    tot_ge1 = sum(r["li_with_row_1as_ge1_other"] for r in census)
    tot_ge3 = sum(r["li_with_row_1as_ge3_other"] for r in census)
    tot_inelig = sum(r["ineligible_rows"] for r in census)
    tot_flag1 = sum(r["ineligible_sep_flag1_merged"] for r in census)

    out = {
        "experiment": "exp2_ab_and_stationary_leakage",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "ab_k_pixel_verification": ab_k_verification,
        "ab_silent_extract_drop_traces": silent_drop_traces,
        "all_19_window_census_aggregate": {
            "windows": len(census),
            "total_linker_input": tot_li,
            "total_li_with_row_1as_ge1_other": tot_ge1,
            "frac_li_fixed_ge1_other": round(tot_ge1 / max(tot_li, 1), 4),
            "total_li_with_row_1as_ge3_other": tot_ge3,
            "frac_li_fixed_ge3_other": round(tot_ge3 / max(tot_li, 1), 4),
            "total_ineligible_rows": tot_inelig,
            "total_ineligible_sep_flag1": tot_flag1,
            "frac_inelig_sep_flag1": round(tot_flag1 / max(tot_inelig, 1), 4),
        },
        "all_19_window_census": census,
    }
    (OUT_DIR / "exp2_ab_and_stationary_leakage.json").write_text(json.dumps(out, indent=2))
    with (OUT_DIR / "exp2_window_census.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(census[0].keys()))
        w.writeheader()
        w.writerows(census)

    print("=== EXP 2 SUMMARY ===")
    print(f"Elapsed: {out['elapsed_seconds']}s")
    print("\n--- Pixel & Leave-One-Out Diff Verification (A, B vs K1, K2) ---")
    for label, members in ab_k_verification.items():
        print(f"\n[{label}]")
        for m in members:
            print(
                f"  mem={m['exposure_id']} own_raw_snr={m['own_raw_snr']:>6} "
                f"own_diff_snr={m['own_diff_snr']:>6} "
                f"other5_raw_min/med/max={m['other_exposures_raw_snr_min_med_max']} "
                f"other5_ge3={m['other_exposures_raw_snr_ge3_count']}/5"
            )
    print("\n--- Silent Drop Trace for A & B Missing Rows ---")
    for label, traces in silent_drop_traces.items():
        print(f"\n[{label}] non-RETAINED cases:")
        for tr in traces:
            st = tr["clean_trace"]["status"]
            if st != "RETAINED_ROW":
                print(
                    f"  mem={tr['member_exposure']} in exp={tr['checked_exposure']}: "
                    f"clean={st} (d={tr['clean_nearest_px']}px, info={tr['clean_trace']}) | "
                    f"noclean={tr['noclean_trace']['status']} (d={tr['noclean_nearest_px']}px)"
                )
    print("\n--- All-19-Window Stationary Leakage Aggregate ---")
    print(json.dumps(out["all_19_window_census_aggregate"], indent=2))


if __name__ == "__main__":
    main()
