"""Compact local sanity packet for every linked candidate.

Reporting/evidence only: nothing here vetoes a candidate (revision 6: the summary rows also feed the objective
stationary-chain predicate in ``stationary.py``, which can only fail acceptance gate P2, never remove a candidate). The packet makes obvious stationary chains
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
from indoria.discovery import stationary
from indoria.discovery.frontend_b import load_difference
from indoria.discovery.visual import framed, save_gif, stretch_bounds, to_grey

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


ZOOM_HALF = 15  # native-pixel zoom is 31 x 31 detector pixels, shown at 8x nearest-neighbour
ZOOM_UP = 8
PSF_MAX_STARS = 3
PSF_FLUX_RATIO = (0.5, 2.0)  # comparison stars: aperture flux within this factor of the candidate's
PSF_MIN_SEPARATION_PX = 15.0
_STAR_CACHE: dict = {}


def _cut(img, x, y, half):
    """Native cutout centred on integer pixel (x, y); out-of-range pixels are NaN."""
    xi, yi = int(round(x)), int(round(y))
    out = np.full((2 * half + 1, 2 * half + 1), np.nan)
    y0, y1, x0, x1 = max(0, yi - half), min(img.shape[0], yi + half + 1), max(0, xi - half), min(img.shape[1], xi + half + 1)
    if y1 > y0 and x1 > x0:
        out[y0 - (yi - half): y1 - (yi - half), x0 - (xi - half): x1 - (xi - half)] = img[y0:y1, x0:x1]
    return out


def native_morphology(cut: np.ndarray) -> dict:
    """Simple native-pixel sharpness/morphology numbers on a background-subtracted cutout (descriptive, advisory)."""
    c = np.where(np.isfinite(cut), cut, 0.0)
    h = c.shape[0] // 2
    yy, xx = np.mgrid[-h: h + 1, -h: h + 1]
    iy, ix = np.unravel_index(int(np.argmax(np.where(np.hypot(xx, yy) <= 3, c, -np.inf))), c.shape)
    peak = float(c[iy, ix])
    near = np.hypot(xx - (ix - h), yy - (iy - h)) <= 5
    pos = np.where(near & (c > 0), c, 0.0)
    flux5 = float(pos.sum())
    ap3 = float(c[np.hypot(xx - (ix - h), yy - (iy - h)) <= 3].sum())
    if flux5 <= 0 or peak <= 0:
        return {"peak": peak, "aperture3_flux": ap3, "peak_over_flux5": None, "second_moment_sigma_px": None, "pixels_above_half_peak": 0}
    cx, cy = float((pos * xx).sum() / flux5), float((pos * yy).sum() / flux5)
    var = float((pos * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / flux5) / 2.0
    return {"peak": peak, "aperture3_flux": ap3, "peak_over_flux5": peak / flux5, "second_moment_sigma_px": math.sqrt(max(var, 0.0)),
            "pixels_above_half_peak": int(((c >= 0.5 * peak) & near).sum())}


def _stars(exposure, sub) -> np.ndarray:
    """Isolated, unmasked, unflagged native-frame stars of this exposure: rows (x, y, aperture3 flux)."""
    key = (exposure.exposure_id, exposure.image.shape)
    if key not in _STAR_CACHE:
        import sep

        bad = exposure.mask.astype(bool) | ~np.isfinite(sub)
        data = np.ascontiguousarray(np.where(bad, 0.0, sub), dtype=np.float64)
        rms = float(np.std(data[~bad])) if (~bad).any() else 1.0
        objs = sep.extract(data, 8.0, err=np.full(data.shape, rms), mask=np.ascontiguousarray(bad), minarea=5, clean=False)
        rows = []
        for o in objs:
            if o["flag"] != 0:
                continue
            xi, yi = int(round(o["x"])), int(round(o["y"]))
            c = _cut(data, xi, yi, 5)
            m = _cut(bad.astype(float), xi, yi, 5)
            yy, xx = np.mgrid[-5:6, -5:6]
            ap = np.hypot(xx, yy) <= 3
            if np.nansum(m[ap]) > 0:
                continue
            rows.append((o["x"], o["y"], float(np.nansum(c[ap]))))
        _STAR_CACHE[key] = np.array(rows) if rows else np.empty((0, 3))
    return _STAR_CACHE[key]


def psf_comparison(exposure, sub, x, y, cand_morph) -> tuple[list[dict], list[np.ndarray]]:
    """Same-exposure stars of similar brightness nearest to the candidate (never the candidate itself)."""
    stars = _stars(exposure, sub)
    flux = cand_morph["aperture3_flux"]
    if len(stars) == 0 or flux is None or flux <= 0:
        return [], []
    d = np.hypot(stars[:, 0] - x, stars[:, 1] - y)
    ok = (d >= PSF_MIN_SEPARATION_PX) & (stars[:, 2] >= PSF_FLUX_RATIO[0] * flux) & (stars[:, 2] <= PSF_FLUX_RATIO[1] * flux)
    idx = np.argsort(np.where(ok, d, np.inf))[:PSF_MAX_STARS]
    chosen = [i for i in idx if ok[i]]
    cuts = [_cut(sub, stars[i, 0], stars[i, 1], ZOOM_HALF) for i in chosen]
    return [{"x": float(stars[i, 0]), "y": float(stars[i, 1]), "aperture3_flux": float(stars[i, 2]), **native_morphology(c)} for i, c in zip(chosen, cuts, strict=True)], cuts


def _tile_strip(rows_of_cuts: list[list[np.ndarray]], lo_hi: list[tuple[float, float]], up=ZOOM_UP, gap=3) -> Image.Image:
    n_rows, n_cols = len(rows_of_cuts), max(len(r) for r in rows_of_cuts)
    cw = rows_of_cuts[0][0].shape[0] * up
    canvas = Image.new("L", (n_cols * (cw + gap) + gap, n_rows * (cw + gap) + gap), 70)
    for r, cuts in enumerate(rows_of_cuts):
        lo, hi = lo_hi[r]
        for c, cut in enumerate(cuts):
            canvas.paste(Image.fromarray(to_grey(cut, lo, hi)).resize((cw, cw), Image.NEAREST), (gap + c * (cw + gap), gap + r * (cw + gap)))  # +y up
    return canvas


def build_candidate_packet(prepared, result, candidate: dict, out_dir: Path, cfg: FrozenBenchmarkConfig = FROZEN, diff_paths: dict | None = None) -> dict:
    prepared = sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    out_dir = Path(out_dir) / candidate["candidate_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = prepared[0]
    reg = cfg.registration
    sub = [background_subtract(e.image, e.mask.astype(bool), reg) for e in prepared]
    scales = result.scales or window_scales(prepared, sub, reg)  # Arm B results carry no scales
    members = candidate["member_sky_icrs_deg"]
    rows, cut_raw, cut_diff, cut_bad = [], {}, {}, {}
    row_sets: dict = {}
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
        armb = None
        if diff_paths:
            armb = []
            for e in prepared:
                dp = diff_paths.get(e.exposure_id)
                if dp is None:
                    armb.append(None)
                    continue
                key = ("armb", str(dp))
                if key not in _STAR_CACHE:
                    _STAR_CACHE[key] = load_difference(Path(dp), e.image.shape, e.wcs, cfg.arm_b)[0]
                data = _STAR_CACHE[key]
                if data is None:
                    armb.append(None)
                    continue
                xi_, yi_ = e.wcs.world_to_pixel_values(wra, wdec)
                v, _ = warp(data, e.mask.astype(bool) | ~np.isfinite(data), xi_, yi_, reg)
                armb.append(v)
        row_sets[r] = {"science": aligned, "residual": [np.where(d[1], np.nan, d[0]) for d in diffs], "reference": [d[2] for d in diffs], "armb": armb}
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
                "photometric_scale": float(scales[k]),
                "is_this_rows_own_member": e.exposure_id == candidate["member_exposure_ids"][r],
                "raw_flux": raw["flux"], "raw_snr": raw["snr"], "raw_bkg": raw["bkg"], "raw_rms": raw["rms"],
                "diff_flux": dif["flux"], "diff_snr": dif["snr"],
                "masked_aperture_px": raw["masked_aperture_px"],
                "raw_mask_value_at_source_pixel": int(rawmask[yi_, xi_]) if rawmask is not None and 0 <= yi_ < rawmask.shape[0] and 0 <= xi_ < rawmask.shape[1] else None,
            })
            cut_raw[(r, k)], cut_diff[(r, k)], cut_bad[(r, k)] = aligned[k], np.where(diffs[k][1], np.nan, diffs[k][0]), bads[k]
    measured = [x for x in rows if "raw_snr" in x]
    # stationary-diagnostic clearance (v2): the candidate's fitted track speed (reference-frame px/min) and, per exposure, the
    # separation (aperture radius + seeing FWHM) a track-following source must exceed before it can no longer explain the
    # signal measured at another member's fixed position
    t_min = {e.exposure_id: e.midpoint_tai_mjd * 1440.0 for e in prepared}
    track_xy = [tuple(float(v) for v in ref.wcs.world_to_pixel_values(ra, dec)) for ra, dec in members]
    speed_px = stationary.fit_track_speed(track_xy, [t_min[x] for x in candidate["member_exposure_ids"]])
    clear_px = {e.exposure_id: AP_R + stationary.RULE.clearance_seeing_fwhm_multiplier * e.seeing_fwhm_px for e in prepared}
    # descriptive per-row contrasts (reporting only, no threshold)
    summary_rows = []
    for r in sorted({x["row"] for x in measured}):
        own = next(x for x in measured if x["row"] == r and x["is_this_rows_own_member"])
        others = [x for x in measured if x["row"] == r and not x["is_this_rows_own_member"]]
        persist = [x["raw_snr"] for x in others if x["raw_snr"] is not None]
        dsn = [x["diff_snr"] for x in others if x["diff_snr"] is not None]
        oflux = [x["raw_flux"] for x in others if x["raw_flux"] is not None]
        oscaled = [x["raw_flux"] / x["photometric_scale"] for x in others if x["raw_flux"] is not None and x["photometric_scale"] > 0]
        summary_rows.append({
            "row": r, "own_epoch_diff_snr": own["diff_snr"], "median_other_epoch_diff_snr": float(np.median(dsn)) if dsn else None,
            "own_epoch_raw_snr": own["raw_snr"], "other_epochs_raw_snr_ge_3": sum(1 for s in persist if s >= 3.0),
            "other_epochs_measured": len(persist),
            # revision 6: the same fixed-aperture raw fluxes, summarised for the objective stationary-chain predicate
            "own_epoch_raw_flux": own["raw_flux"], "median_other_epoch_raw_flux": float(np.median(oflux)) if oflux else None,
            # divided by each exposure's frozen window photometric scale (the Arm-A leave-one-out scales), so transparency and
            # zero-point differences between exposures do not masquerade as a transient excess or deficit
            "own_epoch_scaled_raw_flux": (own["raw_flux"] / own["photometric_scale"]) if own["raw_flux"] is not None and own["photometric_scale"] > 0 else None,
            "median_other_epoch_scaled_raw_flux": float(np.median(oscaled)) if oscaled else None,
            **stationary.clearance_fields(others, t_min[own["exposure"]], t_min, speed_px, clear_px),
        })
    evidence = _evidence_products(prepared, sub, candidate, row_sets, out_dir)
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
    summary = {"candidate_id": candidate["candidate_id"], "rows": summary_rows, "morphology": morph, "native_evidence": evidence,
               "note": "descriptive evidence only; radiation-mask bits, PSF-catalogue absence and single-frame occurrence are advisory and never a rejection rule", "files": sorted({*(p.name for p in out_dir.iterdir()), "packet-summary.json"})}
    (out_dir / "packet-summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def _evidence_products(prepared, sub, candidate: dict, row_sets: dict, out_dir: Path) -> dict:
    """Chronological blinks (science, Arm A residual, Arm B difference), reference context, native zoom with mask
    context for each member epoch, and same-exposure PSF comparison with native sharpness numbers. Advisory only."""
    ref = prepared[0]
    index = {e.exposure_id: k for k, e in enumerate(prepared)}
    out = {"rows": {}}
    for r, sets in sorted(row_sets.items()):
        files = {}
        idents = [f"{k + 1}/{len(prepared)} exp {e.exposure_id}" for k, e in enumerate(prepared)]
        for name, key in (("science", "science"), ("arm-a-residual", "residual"), ("reference-context", "reference")):
            arrays = sets[key]
            lo, hi = stretch_bounds(arrays)
            frames = [framed(to_grey(a, lo, hi), [f"cand {candidate['candidate_id'][:16]} member-row {r + 1}", f"{name} frame {idents[k]}", "shared stretch; unmarked"]) for k, a in enumerate(arrays)]
            save_gif(frames, out_dir / f"{name}-blink-row{r + 1}.gif")
            files[name] = f"{name}-blink-row{r + 1}.gif"
        if sets["armb"] and any(a is not None for a in sets["armb"]):
            arrays = [a if a is not None else np.full_like(sets["science"][0], np.nan) for a in sets["armb"]]
            lo, hi = stretch_bounds(arrays)
            frames = [framed(to_grey(a, lo, hi), [f"cand {candidate['candidate_id'][:16]} member-row {r + 1}", f"arm-b-difference frame {idents[k]}" + ("" if sets["armb"][k] is not None else " (unavailable)"), "shared stretch; unmarked"])
                      for k, a in enumerate(arrays)]
            save_gif(frames, out_dir / f"arm-b-difference-blink-row{r + 1}.gif")
            files["arm-b-difference"] = f"arm-b-difference-blink-row{r + 1}.gif"
        else:
            files["arm-b-difference"] = "UNAVAILABLE"
        # native science-pixel zoom of this member's own epoch, with mask context and neighbouring same-exposure stars
        eid = candidate["member_exposure_ids"][r]
        e = prepared[index[eid]]
        ra, dec = candidate["member_sky_icrs_deg"][r]
        nx_, ny_ = (float(v) for v in e.wcs.world_to_pixel_values(ra, dec))
        cut = _cut(sub[index[eid]], nx_, ny_, ZOOM_HALF)
        maskcut = _cut(e.mask.astype(float), nx_, ny_, ZOOM_HALF)
        morph = native_morphology(cut)
        stars, star_cuts = psf_comparison(e, sub[index[eid]], nx_, ny_, morph)
        lo, hi = stretch_bounds([cut] + star_cuts)
        strip = _tile_strip([[cut] + star_cuts, [np.where(np.nan_to_num(maskcut, nan=0.0) > 0, 1.0, 0.0)] + [np.zeros_like(cut)] * len(star_cuts)], [(lo, hi), (0.0, 1.0)])
        strip.save(out_dir / f"native-zoom-row{r + 1}.png")
        files["native_zoom"] = f"native-zoom-row{r + 1}.png"
        ratios = {}
        if stars:
            for key in ("peak_over_flux5", "second_moment_sigma_px", "pixels_above_half_peak"):
                vals = [s[key] for s in stars if s.get(key) is not None]
                if morph.get(key) is not None and vals:
                    ratios[key + "_candidate_over_median_star"] = morph[key] / float(np.median(vals)) if np.median(vals) else None
        mask_vals = sorted({int(v) for v in np.unique(maskcut[~np.isnan(maskcut)]) if v})
        out["rows"][str(r + 1)] = {"member_exposure_id": eid, "native_xy": [nx_, ny_], "files": files, "candidate_native_morphology": morph,
                                    "comparison_stars": stars, "comparison": ratios, "mask_values_in_31x31": mask_vals,
                                    "note": "advisory: a lone sharp native-pixel profile is not an automatic rejection and a lone epoch is not an automatic artifact"}
    del ref
    return out
