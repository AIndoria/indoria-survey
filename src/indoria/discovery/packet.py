"""Compact local sanity packet for every linked candidate.

Reporting/evidence only: nothing here vetoes a candidate. The packet makes obvious stationary chains
cheap to falsify: fixed-sky cutouts of every member position in every exposure, a moving-frame
blink, leave-one-out difference cutouts, fixed-aperture persistence measurements, mask context and
basic morphology/dipole diagnostics. Images are private and are never committed.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from PIL import Image, ImageDraw

from indoria.discovery.config import FROZEN, FrozenBenchmarkConfig
from indoria.discovery.differencing import background_subtract, leave_one_out, warp
from indoria.discovery.frontend_a import window_scales

HALF = 20  # 41 x 41 reference-grid pixels per cutout
AP_R, ANN_IN, ANN_OUT = 3.0, 8.0, 14.0  # fixed aperture/annulus (px); declared, not tuned


def _stretch(arrs):
    vals = np.concatenate([a[np.isfinite(a)].ravel() for a in arrs])
    _, med, std = sigma_clipped_stats(vals, sigma=3.0, maxiters=5)
    std = std if std > 0 else 1.0
    return med - 2 * std, med + 8 * std


def _u8(a, lo, hi):
    return (np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _phot(img, bad, cx, cy):
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ap, ann = d2 <= AP_R**2, (d2 >= ANN_IN**2) & (d2 <= ANN_OUT**2) & np.isfinite(img) & ~bad
    if ann.sum() < 20:
        return {"flux": None, "snr": None, "bkg": None, "rms": None, "masked_aperture_px": int((ap & bad).sum())}
    _, bkg, rms = sigma_clipped_stats(img[ann], sigma=3.0, maxiters=5)
    use = ap & np.isfinite(img)
    flux = float(np.sum(img[use] - bkg))
    noise = float(rms * math.sqrt(max(int(use.sum()), 1)))
    return {"flux": flux, "snr": flux / noise if noise > 0 else None, "bkg": float(bkg), "rms": float(rms),
            "masked_aperture_px": int((ap & bad).sum())}


def build_candidate_packet(prepared, result, candidate: dict, out_dir: Path, cfg: FrozenBenchmarkConfig = FROZEN) -> dict:
    prepared = sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    out_dir = Path(out_dir) / candidate["candidate_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = prepared[0]
    reg = cfg.registration
    sub = [background_subtract(e.image, e.mask.astype(bool), reg) for e in prepared]
    scales = result.scales or window_scales(prepared, sub, reg)  # Arm B results carry no scales
    members = candidate["member_sky_icrs_deg"]
    rows, cut_raw, cut_diff, cut_bad = [], {}, {}, {}
    for r, (ra, dec) in enumerate(members):
        x, y = (float(v) for v in ref.wcs.world_to_pixel_values(ra, dec))
        x0, y0 = int(round(x)) - HALF, int(round(y)) - HALF
        if x0 < 0 or y0 < 0 or x0 + 2 * HALF + 1 > ref.image.shape[1] or y0 + 2 * HALF + 1 > ref.image.shape[0]:
            rows.append({"row": r + 1, "note": "member window touches the quadrant edge; cutouts skipped"})
            continue
        gx, gy = np.meshgrid(np.arange(x0, x0 + 2 * HALF + 1), np.arange(y0, y0 + 2 * HALF + 1))
        wra, wdec = ref.wcs.pixel_to_world_values(gx, gy)
        aligned, bads = [], []
        for i, e in enumerate(prepared):
            if i == 0:
                b = e.mask.astype(bool)[y0 : y0 + 2 * HALF + 1, x0 : x0 + 2 * HALF + 1]
                v = sub[0][y0 : y0 + 2 * HALF + 1, x0 : x0 + 2 * HALF + 1]
                aligned.append(np.where(b, np.nan, v))
                bads.append(b)
            else:
                xi, yi = e.wcs.world_to_pixel_values(wra, wdec)
                v, b = warp(sub[i], e.mask.astype(bool), xi, yi, reg)
                aligned.append(v)
                bads.append(b)
        diffs = leave_one_out(aligned, bads, scales, reg)
        cx, cy = x - x0, y - y0
        for k, e in enumerate(prepared):
            raw = _phot(aligned[k], bads[k], cx, cy)
            dif = _phot(np.where(diffs[k][1], np.nan, diffs[k][0]), diffs[k][1], cx, cy)
            nx_, ny_ = (float(v) for v in e.wcs.world_to_pixel_values(ra, dec))
            mask_path = getattr(e, "mask_path", None)
            rawmask = None
            if mask_path is not None:
                with fits.open(mask_path, memmap=False) as h:
                    rawmask = next(np.asarray(hh.data) for hh in h if hh.data is not None and np.ndim(hh.data) == 2)
            xi_, yi_ = int(round(nx_)), int(round(ny_))
            rows.append({
                "row": r + 1, "row_member_exposure": candidate["member_exposure_ids"][r],
                "exposure": e.exposure_id, "is_member_exposure": e.exposure_id in candidate["member_exposure_ids"],
                "is_this_rows_own_member": e.exposure_id == candidate["member_exposure_ids"][r],
                "raw_flux": raw["flux"], "raw_snr": raw["snr"], "raw_bkg": raw["bkg"], "raw_rms": raw["rms"],
                "diff_flux": dif["flux"], "diff_snr": dif["snr"],
                "masked_aperture_px": raw["masked_aperture_px"],
                "raw_mask_value_at_source_pixel": int(rawmask[yi_, xi_]) if rawmask is not None and 0 <= yi_ < rawmask.shape[0] and 0 <= xi_ < rawmask.shape[1] else None,
            })
            cut_raw[(r, k)], cut_diff[(r, k)], cut_bad[(r, k)] = aligned[k], np.where(diffs[k][1], np.nan, diffs[k][0]), bads[k]
    measured = [x for x in rows if "raw_snr" in x]
    # descriptive per-row contrasts (reporting only, no threshold)
    summary_rows = []
    for r in sorted({x["row"] for x in measured}):
        own = next(x for x in measured if x["row"] == r and x["is_this_rows_own_member"])
        others = [x for x in measured if x["row"] == r and not x["is_this_rows_own_member"]]
        persist = [x["raw_snr"] for x in others if x["raw_snr"] is not None]
        dsn = [x["diff_snr"] for x in others if x["diff_snr"] is not None]
        summary_rows.append({
            "row": r, "own_epoch_diff_snr": own["diff_snr"], "median_other_epoch_diff_snr": float(np.median(dsn)) if dsn else None,
            "own_epoch_raw_snr": own["raw_snr"], "other_epochs_raw_snr_ge_3": sum(1 for s in persist if s >= 3.0),
            "other_epochs_measured": len(persist),
        })
    if cut_raw:
        n_rows = len({r for r, _ in cut_raw})
        lo, hi = _stretch(list(cut_raw.values()))
        dlo, dhi = _stretch([np.where(np.isfinite(v), v, np.nan) for v in cut_diff.values()])
        for name, store, a, b in (("fixed-position-raw", cut_raw, lo, hi), ("fixed-position-diff", cut_diff, dlo, dhi)):
            up, gap = 4, 4
            cw = (2 * HALF + 1) * up
            canvas = Image.new("RGB", (len(prepared) * (cw + gap) + gap, n_rows * (cw + gap) + gap), (20, 20, 20))
            for (r, k), arr in store.items():
                canvas.paste(Image.fromarray(_u8(arr, a, b)).convert("RGB").resize((cw, cw), Image.NEAREST),
                             (gap + k * (cw + gap), gap + r * (cw + gap)))
            canvas.save(out_dir / f"{name}.png")
        frames = []
        first_row = min(r for r, _ in cut_raw)
        for k, e in enumerate(prepared):  # unmarked blink of the first measurable member position
            frames.append(Image.fromarray(_u8(cut_raw[(first_row, k)], lo, hi)).convert("RGB").resize((328, 328), Image.NEAREST))
        frames[0].save(out_dir / "fixed-position-blink-first-row.gif", save_all=True, append_images=frames[1:], duration=700, loop=0)
    with open(out_dir / "fixed-position-measurements.csv", "w", newline="") as f:
        cols = sorted({k for x in measured for k in x})
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(measured)
    detections = {d.detection_id: d for d in result.detections}
    morph = [{"detection_id": m, "fwhm_px": detections[m].fwhm, "axis_ratio": detections[m].axis_ratio,
              "sep_flags": detections[m].flags, "snr": detections[m].snr,
              "quality_reasons": list(detections[m].quality_reasons)}
             for m in candidate["member_detection_ids"] if m in detections]
    summary = {"candidate_id": candidate["candidate_id"], "rows": summary_rows, "morphology": morph,
               "note": "descriptive evidence only; not a veto", "files": sorted({*(p.name for p in out_dir.iterdir()), "packet-summary.json"})}
    (out_dir / "packet-summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
