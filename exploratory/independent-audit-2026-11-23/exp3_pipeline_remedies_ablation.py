#!/usr/bin/env python3
"""Experiment 3: Head-to-Head Ablation of Pipeline Remedies (R1, R3, R4, and Leave-One-Out Median Difference Imaging)
on 8 Real Phase-05 ZTF Windows (A, B, K1, K2, 102626, and the 3 crashed-but-downloaded windows).

Strictly read-only on all historical files. Saves JSON + CSV summary.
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
from scipy.ndimage import map_coordinates

from indoria.experiments.config import load_phase02_config
from indoria.experiments.workflow import _crop_set, _registration
from indoria.images.preparation import prepare_exposure
from indoria.motion.extract import Detection, extract_candidates, PRODUCTION_MINIMUM_SNR, low_snr_covariance_factor
from indoria.motion.link import Tracklet, bounded_link_result, suppress_stationary
import sep
from astropy.coordinates import SkyCoord as _SC
from astropy import units as _u


def extract_candidates_clean_false(
    image: np.ndarray,
    mask: np.ndarray,
    wcs,
    *,
    exposure_id: str,
    time_tai_mjd: float,
    seeing_fwhm_px: float,
    registration_scatter_arcsec: float,
    exposure_seconds: float,
    time_source: str,
    config_sha256: str,
    covariance_scale: float = 1.0,
    low_snr_inflation: bool = True,
    allow_obj_merged: bool = True,
) -> list[Detection]:
    """Exact copy of extract_candidates with ONLY clean=False (fixing the 2.67x sep matched-filter
    clean bug) and optional allow_obj_merged (separating SEP flag 1 from fatal flags).
    """
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.ascontiguousarray(mask, dtype=bool)
    bg = sep.Background(data, mask=bad, bw=64, bh=64)
    bkg = bg.back().astype(np.float64)
    rms = bg.rms().astype(np.float64)
    sub = np.ascontiguousarray(data - bkg)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16
    objects = sep.extract(
        sub, 3.0, err=np.ascontiguousarray(rms), mask=bad, minarea=5,
        filter_kernel=kernel, filter_type="matched",
        deblend_nthresh=32, deblend_cont=0.005, clean=False,
    )
    if len(objects) == 0:
        return []
    xs = np.asarray(objects["x"], dtype=float)
    ys = np.asarray(objects["y"], dtype=float)
    ap_r = 1.5 * seeing_fwhm_px
    ap_flux, ap_err, ap_flags = sep.sum_circle(sub, xs, ys, ap_r, err=rms, mask=bad, subpix=5)
    ones = np.ones_like(sub)
    ap_area, _, _ = sep.sum_circle(ones, xs, ys, ap_r, err=ones, mask=bad, subpix=5)
    tot_area, _, _ = sep.sum_circle(ones, xs, ys, ap_r, err=ones, subpix=5)

    sigma = seeing_fwhm_px / 2.354820045
    floor = max(0.2, registration_scatter_arcsec) ** 2
    radius = max(2, int(np.ceil(3 * sigma)))
    detections: list[Detection] = []
    # Vectorized finite-difference WCS Jacobian for speed
    step = 0.01
    for idx, obj in enumerate(objects):
        x0, y0 = float(xs[idx]), float(ys[idx])
        xa, xb = max(0, int(np.floor(x0)) - radius), min(data.shape[1], int(np.floor(x0)) + radius + 1)
        ya, yb = max(0, int(np.floor(y0)) - radius), min(data.shape[0], int(np.floor(y0)) + radius + 1)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        weights_full = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        region = weights_full >= np.exp(-4.5)
        touches_edge = xa == 0 or ya == 0 or xb == data.shape[1] or yb == data.shape[0]
        local_bad = bad[ya:yb, xa:xb]
        flux_v, err_v, aflag = float(ap_flux[idx]), float(ap_err[idx]), int(ap_flags[idx])
        mfrac = float(max(0.0, min(1.0, 1.0 - float(ap_area[idx]) / max(float(tot_area[idx]), 1e-12))))
        reasons = []
        if touches_edge:
            reasons.append("edge_aperture")
        if np.any(local_bad & region) or mfrac > 0:
            reasons.append("masked_aperture")
        if not np.isfinite(flux_v) or flux_v <= 0:
            reasons.append("nonpositive_flux")
        if not np.isfinite(err_v) or err_v <= 0:
            reasons.append("invalid_flux_error")
        snr = float(flux_v / err_v) if err_v > 0 else 0.0
        fwhm = float(2.354820045 * np.sqrt(max(float(obj["a"] * obj["b"]), 0.0)))
        axis_ratio = float(obj["a"] / max(obj["b"], 1e-12))
        oflag = int(obj["flag"])
        bad_oflag = (oflag & ~1) != 0 if allow_obj_merged else oflag != 0
        if bad_oflag or aflag != 0:
            reasons.append("extraction_flags")
        if snr < PRODUCTION_MINIMUM_SNR:
            reasons.append("snr_below_5")
        if not 0.6 <= fwhm / seeing_fwhm_px <= 3.0:
            reasons.append("shape_fwhm_ratio")
        if axis_ratio > 3.5:
            reasons.append("shape_axis_ratio")
        valid = region & ~local_bad
        if not np.any(valid):
            continue
        wi = weights_full[valid]
        intensities = sub[ya:yb, xa:xb][valid]
        wflux = float(np.sum(wi * intensities))
        if not np.isfinite(wflux) or wflux <= 0:
            continue
        ry, rx = np.nonzero(valid)
        coords = np.column_stack((rx + xa, ry + ya)).astype(float)
        centroid = np.sum((wi * intensities)[:, None] * coords, axis=0) / wflux
        if np.linalg.norm(centroid - [x0, y0]) > seeing_fwhm_px:
            continue
        moment = np.array([[obj["x2"], obj["xy"]], [obj["xy"], obj["y2"]]], dtype=float)
        if snr <= 0 or not np.all(np.isfinite(moment)) or float(np.min(np.linalg.eigvalsh(moment))) <= 0:
            continue
        a = 1.0 + 8.0 / (1.5 * 2.354820045) ** 2
        base_cov = a * moment / snr**2 + np.eye(2) * 0.05**2
        snr_inf = low_snr_covariance_factor(snr) if low_snr_inflation else 1.0
        cov_px = covariance_scale * snr_inf * base_cov
        if not np.all(np.isfinite(cov_px)) or float(np.min(np.linalg.eigvalsh(cov_px))) <= 0:
            continue
        ra0, dec0 = wcs.pixel_to_world_values(centroid[0], centroid[1])
        ra_xp, dec_xp = wcs.pixel_to_world_values(centroid[0] + step, centroid[1])
        ra_xm, dec_xm = wcs.pixel_to_world_values(centroid[0] - step, centroid[1])
        ra_yp, dec_yp = wcs.pixel_to_world_values(centroid[0], centroid[1] + step)
        ra_ym, dec_ym = wcs.pixel_to_world_values(centroid[0], centroid[1] - step)
        cosd = math.cos(math.radians(float(dec0)))
        dx_e = ((float(ra_xp) - float(ra_xm) + 180.0) % 360.0 - 180.0) * cosd * 3600.0 / (2 * step)
        dx_n = (float(dec_xp) - float(dec_xm)) * 3600.0 / (2 * step)
        dy_e = ((float(ra_yp) - float(ra_ym) + 180.0) % 360.0 - 180.0) * cosd * 3600.0 / (2 * step)
        dy_n = (float(dec_yp) - float(dec_ym)) * 3600.0 / (2 * step)
        jac = np.array([[dx_e, dy_e], [dx_n, dy_n]], dtype=float)
        cov_sky = jac @ cov_px @ jac.T + np.eye(2) * floor
        if not np.all(np.isfinite(cov_sky)) or float(np.min(np.linalg.eigvalsh(cov_sky))) <= 0:
            continue
        detections.append(
            Detection(
                f"{exposure_id}:{config_sha256[:16]}:{idx:06d}",
                exposure_id, time_tai_mjd, float(ra0), float(dec0),
                tuple(map(tuple, cov_sky.tolist())),
                float(centroid[0]), float(centroid[1]), flux_v, err_v, snr, fwhm, axis_ratio, oflag,
                (float(obj["errx2"]), float(obj["erry2"]), float(obj["errxy"])),
                not reasons, tuple(sorted(set(reasons))), mfrac,
                tuple(map(tuple, cov_px.tolist())), tuple(map(tuple, moment.tolist())),
                float(exposure_seconds), time_source,
                tuple(map(tuple, base_cov.tolist())), covariance_scale, snr_inf,
            )
        )
    return detections

ROOT = Path("/home/aindoria/Projects/indoria-survey")
PLANS = Path("/home/aindoria/Projects/indoria-survey-plans")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"

TARGET_CASES = [
    ("A_false", "8725c120771c09b0c11e20d8"),
    ("B_false", "1249dd936a4c5c5c93c1ca49"),
    ("K1_34595", "df187a8f9c6a08f8e9a54d10"),
    ("K2_10873", "ba15a8a9c1aeefe65824c41f"),
    ("M_102626", "dd3624eb35427260cd90c1d4"),
    ("C1_69471", "07bb2397dcfb5b7c60b71de5"),
    ("C2_126731", "d32bc400db2f8b65441e6a6d"),
    ("C3_5796_3obj", "c172f57498f93e552ca4c395"),
]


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


def fixed_pos_snr(img: np.ndarray, bad: np.ndarray, x: float, y: float) -> float:
    ny, nx = img.shape
    ix, iy = int(round(x)), int(round(y))
    pad = 16
    x0, x1 = max(0, ix - pad), min(nx, ix + pad + 1)
    y0, y1 = max(0, iy - pad), min(ny, iy + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return float("nan")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - x, yy - y)
    sub = img[y0:y1, x0:x1]
    sub_bad = bad[y0:y1, x0:x1]
    ann = (dist >= 8.0) & (dist <= 14.0) & (~sub_bad) & np.isfinite(sub)
    if np.count_nonzero(ann) < 20:
        return float("nan")
    bkg, rms = clipped_stats(sub[ann])
    ap = (dist <= 3.0) & np.isfinite(sub)
    n_ap = int(np.count_nonzero(ap))
    if rms <= 0 or n_ap == 0:
        return float("nan")
    return float(np.sum(sub[ap] - bkg) / (rms * math.sqrt(n_ap)))


def is_persistent_false_tracklet(trk: Tracklet, det_lookup: dict[str, Detection], cropped: list) -> bool:
    """R3 pixel-level persistence veto: True if >=2 members have fixed-sky SNR >= 3.0 in >=3 other frames."""
    persistent_members = 0
    for mid in trk.member_ids:
        d = det_lookup[mid]
        other_ge3 = 0
        for exp in cropped:
            if exp.exposure_id == d.exposure_id:
                continue
            x, y = exp.wcs.world_to_pixel_values(d.ra_deg, d.dec_deg)
            snr = fixed_pos_snr(exp.image, exp.mask, float(x), float(y))
            if np.isfinite(snr) and snr >= 3.0:
                other_ge3 += 1
        if other_ge3 >= 3:
            persistent_members += 1
    return persistent_members >= 2


def match_tracklets_to_truth(
    tracklets: tuple[Tracklet, ...], det_lookup: dict[str, Detection], truth_ows: list[dict]
) -> tuple[list[int], int]:
    """Return (matched_object_numbers, unmatched_tracklet_count)."""
    matched_objs = []
    unmatched = 0
    for trk in tracklets:
        hit_obj = None
        for ow in truth_ows:
            exps_by_id = {
                str(e["exposure_id"]): e["midpoint_prediction"]
                for e in ow["truth_record"]["exposures"]
            }
            n_hit = 0
            for mid in trk.member_ids:
                d = det_lookup[mid]
                mp = exps_by_id.get(str(d.exposure_id))
                if mp is None:
                    continue
                sep_as = float(
                    SkyCoord(d.ra_deg, d.dec_deg, unit="deg")
                    .separation(SkyCoord(mp["ra_deg"], mp["dec_deg"], unit="deg"))
                    .arcsec
                )
                if sep_as <= 2.0:
                    n_hit += 1
            if n_hit >= 4:
                hit_obj = int(ow["object_number"])
                break
        if hit_obj is not None:
            matched_objs.append(hit_obj)
        else:
            unmatched += 1
    return sorted(set(matched_objs)), unmatched


def make_diff_exposures(cropped: list) -> list[tuple[np.ndarray, np.ndarray, Any, np.ndarray]]:
    """Register all cropped exposures onto exposure 0's WCS grid using cubic spline interpolation
    (order=3, avoiding bilinear blurring), subtract 2D SEP background, scale for transparency,
    and compute leave-one-out median-stack difference images plus the median static reference.
    """
    ref_exp = cropped[0]
    ny, nx = ref_exp.image.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra_grid, dec_grid = ref_exp.wcs.pixel_to_world_values(xx, yy)

    aligned_subs = []
    aligned_bads = []
    for i, exp in enumerate(cropped):
        img_f = exp.image.astype(np.float64)
        bad_f = exp.mask.astype(bool)
        bg = sep.Background(
            np.ascontiguousarray(np.where(bad_f, 0.0, img_f), dtype=np.float64),
            mask=np.ascontiguousarray(bad_f, dtype=bool),
            bw=64,
            bh=64,
        )
        sub_native = img_f - bg.back().astype(np.float64)
        if i == 0:
            warped = sub_native
            wbad = bad_f
        else:
            xi, yi = exp.wcs.world_to_pixel_values(ra_grid, dec_grid)
            warped = map_coordinates(np.where(bad_f, 0.0, sub_native), [yi, xi], order=3, mode="constant", cval=np.nan)
            wbad = map_coordinates(bad_f.astype(np.float64), [yi, xi], order=0, mode="constant", cval=1.0) > 0.5
        wbad |= ~np.isfinite(warped)
        warped = np.where(wbad, np.nan, warped)
        aligned_subs.append(warped)
        aligned_bads.append(wbad)

    stack = np.stack(aligned_subs, axis=0)
    with np.errstate(all="ignore"):
        med_all = np.nanmedian(stack, axis=0)
    bright = np.isfinite(med_all) & (med_all > 500.0) & (med_all < 20000.0)
    scales = []
    for i in range(len(cropped)):
        good_b = bright & (~aligned_bads[i]) & np.isfinite(aligned_subs[i])
        if np.count_nonzero(good_b) >= 50:
            ratio = float(np.nanmedian(aligned_subs[i][good_b] / med_all[good_b]))
            if not (0.2 <= ratio <= 5.0):
                ratio = 1.0
        else:
            ratio = 1.0
        scales.append(ratio)
    scaled_stack = np.stack([aligned_subs[i] / scales[i] for i in range(len(cropped))], axis=0)

    diff_frames = []
    n = len(cropped)
    for i in range(n):
        others = np.delete(scaled_stack, i, axis=0)
        n_valid_ref = np.sum(np.isfinite(others), axis=0)
        with np.errstate(all="ignore"):
            ref_med = np.nanmedian(others, axis=0)
        diff_img = (scaled_stack[i] - ref_med) * scales[i]
        diff_bad = aligned_bads[i] | (n_valid_ref < 3) | (~np.isfinite(diff_img))
        diff_bad |= np.isfinite(med_all) & (med_all > 15000.0)
        diff_img = np.where(diff_bad, 0.0, diff_img)
        ref_clean = np.where(np.isfinite(ref_med), ref_med * scales[i], 0.0)
        diff_frames.append((diff_img, diff_bad, ref_exp.wcs, ref_clean))
    return diff_frames


def filter_diff_dipoles(
    dets: list[Detection], diff_img: np.ndarray, ref_img: np.ndarray
) -> list[Detection]:
    """Reject bright-star PSF-mismatch dipoles on difference images:
    1) Static-star residual veto: aperture flux in median reference > 1.5 * diff flux (i.e. residual on a brighter static star)
    2) Dipole veto: negative pixel within 4px has magnitude > 0.5 * positive peak within 2px.
    """
    ny, nx = diff_img.shape
    out = []
    for d in dets:
        if not d.eligible:
            out.append(d)
            continue
        ix, iy = int(round(d.x)), int(round(d.y))
        x0, x1 = max(0, ix - 4), min(nx, ix + 5)
        y0, y1 = max(0, iy - 4), min(ny, iy + 5)
        p0, p1 = max(0, ix - 2), min(nx, ix + 3)
        q0, q1 = max(0, iy - 2), min(ny, iy + 3)
        dpatch = diff_img[y0:y1, x0:x1]
        rpatch = ref_img[q0:q1, p0:p1]
        peak_pos = float(np.max(diff_img[q0:q1, p0:p1])) if q1 > q0 and p1 > p0 else 0.0
        min_neg = float(np.min(dpatch)) if dpatch.size else 0.0
        ref_peak = float(np.max(rpatch)) if rpatch.size else 0.0
        # Reject classic PSF dipole (deep negative lobe) OR fractional residual on a much brighter static star
        if (peak_pos > 0 and min_neg < -0.55 * peak_pos) or (peak_pos > 0 and ref_peak > 1.5 * peak_pos):
            out.append(replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "diff_static_dipole"}))))
        else:
            out.append(d)
    return out


def link_with_cfg(detections: list[Detection], config, *, deadline_seconds: float = 30.0) -> tuple[Any, float, str]:
    from indoria.errors import CapacityError

    link_cfg = config.values["linking"]
    limits = config.values["limits"]
    t0 = time.monotonic()
    try:
        res = bounded_link_result(
            detections,
            min_speed=link_cfg["min_speed_arcsec_min"],
            max_speed=link_cfg["max_speed_arcsec_min"],
            max_chi2_reduced=link_cfg["max_reduced_chi2"],
            max_hypotheses=limits["active_hypotheses"],
            max_seed_pairs=limits["seed_pairs"],
            max_final_hypotheses=limits["final_hypotheses"],
            deadline_seconds=deadline_seconds,
        )
        return res, round(time.monotonic() - t0, 3), "ok"
    except CapacityError as err:
        return None, round(time.monotonic() - t0, 3), str(err)


def extract_candidates_fast(
    image: np.ndarray,
    mask: np.ndarray,
    wcs,
    *,
    exposure_id: str,
    time_tai_mjd: float,
    seeing_fwhm_px: float,
    registration_scatter_arcsec: float,
    exposure_seconds: float,
    time_source: str,
    config_sha256: str,
    covariance_scale: float = 1.0,
    low_snr_inflation: bool = True,
    clean: bool = True,
    allow_obj_merged: bool = False,
) -> list[Detection]:
    """Vectorized equivalent of extract_candidates with configurable clean and allow_obj_merged."""
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.ascontiguousarray(mask, dtype=bool)
    bg = sep.Background(data, mask=bad, bw=64, bh=64)
    bkg = bg.back().astype(np.float64)
    rms = bg.rms().astype(np.float64)
    sub = np.ascontiguousarray(data - bkg)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16
    objects = sep.extract(
        sub, 3.0, err=np.ascontiguousarray(rms), mask=bad, minarea=5,
        filter_kernel=kernel, filter_type="matched",
        deblend_nthresh=32, deblend_cont=0.005, clean=clean,
    )
    if len(objects) == 0:
        return []
    xs = np.asarray(objects["x"], dtype=float)
    ys = np.asarray(objects["y"], dtype=float)
    ap_r = 1.5 * seeing_fwhm_px
    ap_flux, ap_err, ap_flags = sep.sum_circle(sub, xs, ys, ap_r, err=rms, mask=bad, subpix=5)
    ones = np.ones_like(sub)
    ap_area, _, _ = sep.sum_circle(ones, xs, ys, ap_r, err=ones, mask=bad, subpix=5)
    tot_area, _, _ = sep.sum_circle(ones, xs, ys, ap_r, err=ones, subpix=5)

    sigma = seeing_fwhm_px / 2.354820045
    floor = max(0.2, registration_scatter_arcsec) ** 2
    radius = max(2, int(np.ceil(3 * sigma)))
    detections: list[Detection] = []
    step = 0.01
    for idx, obj in enumerate(objects):
        x0, y0 = float(xs[idx]), float(ys[idx])
        xa, xb = max(0, int(np.floor(x0)) - radius), min(data.shape[1], int(np.floor(x0)) + radius + 1)
        ya, yb = max(0, int(np.floor(y0)) - radius), min(data.shape[0], int(np.floor(y0)) + radius + 1)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        weights_full = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        region = weights_full >= np.exp(-4.5)
        touches_edge = xa == 0 or ya == 0 or xb == data.shape[1] or yb == data.shape[0]
        local_bad = bad[ya:yb, xa:xb]
        flux_v, err_v, aflag = float(ap_flux[idx]), float(ap_err[idx]), int(ap_flags[idx])
        mfrac = float(max(0.0, min(1.0, 1.0 - float(ap_area[idx]) / max(float(tot_area[idx]), 1e-12))))
        reasons = []
        if touches_edge:
            reasons.append("edge_aperture")
        if np.any(local_bad & region) or mfrac > 0:
            reasons.append("masked_aperture")
        if not np.isfinite(flux_v) or flux_v <= 0:
            reasons.append("nonpositive_flux")
        if not np.isfinite(err_v) or err_v <= 0:
            reasons.append("invalid_flux_error")
        snr = float(flux_v / err_v) if err_v > 0 else 0.0
        fwhm = float(2.354820045 * np.sqrt(max(float(obj["a"] * obj["b"]), 0.0)))
        axis_ratio = float(obj["a"] / max(obj["b"], 1e-12))
        oflag = int(obj["flag"])
        bad_oflag = (oflag & ~1) != 0 if allow_obj_merged else oflag != 0
        if bad_oflag or aflag != 0:
            reasons.append("extraction_flags")
        if snr < PRODUCTION_MINIMUM_SNR:
            reasons.append("snr_below_5")
        if not 0.6 <= fwhm / seeing_fwhm_px <= 3.0:
            reasons.append("shape_fwhm_ratio")
        if axis_ratio > 3.5:
            reasons.append("shape_axis_ratio")
        valid = region & ~local_bad
        if not np.any(valid):
            continue
        wi = weights_full[valid]
        intensities = sub[ya:yb, xa:xb][valid]
        wflux = float(np.sum(wi * intensities))
        if not np.isfinite(wflux) or wflux <= 0:
            continue
        ry, rx = np.nonzero(valid)
        coords = np.column_stack((rx + xa, ry + ya)).astype(float)
        centroid = np.sum((wi * intensities)[:, None] * coords, axis=0) / wflux
        if np.linalg.norm(centroid - [x0, y0]) > seeing_fwhm_px:
            continue
        moment = np.array([[obj["x2"], obj["xy"]], [obj["xy"], obj["y2"]]], dtype=float)
        if snr <= 0 or not np.all(np.isfinite(moment)) or float(np.min(np.linalg.eigvalsh(moment))) <= 0:
            continue
        a = 1.0 + 8.0 / (1.5 * 2.354820045) ** 2
        base_cov = a * moment / snr**2 + np.eye(2) * 0.05**2
        snr_inf = low_snr_covariance_factor(snr) if low_snr_inflation else 1.0
        cov_px = covariance_scale * snr_inf * base_cov
        if not np.all(np.isfinite(cov_px)) or float(np.min(np.linalg.eigvalsh(cov_px))) <= 0:
            continue
        ra0, dec0 = wcs.pixel_to_world_values(centroid[0], centroid[1])
        ra_xp, dec_xp = wcs.pixel_to_world_values(centroid[0] + step, centroid[1])
        ra_xm, dec_xm = wcs.pixel_to_world_values(centroid[0] - step, centroid[1])
        ra_yp, dec_yp = wcs.pixel_to_world_values(centroid[0], centroid[1] + step)
        ra_ym, dec_ym = wcs.pixel_to_world_values(centroid[0], centroid[1] - step)
        cosd = math.cos(math.radians(float(dec0)))
        dx_e = ((float(ra_xp) - float(ra_xm) + 180.0) % 360.0 - 180.0) * cosd * 3600.0 / (2 * step)
        dx_n = (float(dec_xp) - float(dec_xm)) * 3600.0 / (2 * step)
        dy_e = ((float(ra_yp) - float(ra_ym) + 180.0) % 360.0 - 180.0) * cosd * 3600.0 / (2 * step)
        dy_n = (float(dec_yp) - float(dec_ym)) * 3600.0 / (2 * step)
        jac = np.array([[dx_e, dy_e], [dx_n, dy_n]], dtype=float)
        cov_sky = jac @ cov_px @ jac.T + np.eye(2) * floor
        if not np.all(np.isfinite(cov_sky)) or float(np.min(np.linalg.eigvalsh(cov_sky))) <= 0:
            continue
        detections.append(
            Detection(
                f"{exposure_id}:{config_sha256[:16]}:{idx:06d}",
                exposure_id, time_tai_mjd, float(ra0), float(dec0),
                tuple(map(tuple, cov_sky.tolist())),
                float(centroid[0]), float(centroid[1]), flux_v, err_v, snr, fwhm, axis_ratio, oflag,
                (float(obj["errx2"]), float(obj["erry2"]), float(obj["errxy"])),
                not reasons, tuple(sorted(set(reasons))), mfrac,
                tuple(map(tuple, cov_px.tolist())), tuple(map(tuple, moment.tolist())),
                float(exposure_seconds), time_source,
                tuple(map(tuple, base_cov.tolist())), covariance_scale, snr_inf,
            )
        )
    return detections


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    truth_inv = json.loads((ROOT / "data/derived/phase05/truth-v1/truth-inventory.json").read_text())
    config = load_phase02_config(ROOT / "configs/phase02/detect-link.toml", ROOT)

    wid_by_cid = {}
    for p in (ROOT / "data/derived/phase05/blind-v1-execution-v4/results").glob("*.json"):
        d = json.loads(p.read_text())
        wid_by_cid[d["case_id"]] = d["window_id"]

    # Map window_id -> ALL truth_inv object_windows (including non-ROI-eligible in case any match!)
    ows_by_wid: dict[str, list[dict]] = {}
    for ow in truth_inv["object_windows"]:
        ows_by_wid.setdefault(ow["window_id"], []).append(ow)

    # Also include Branch B newly audited objects for window B if present
    bb_path = PLANS / "reports/evidence/phase06/branch-b-horizons-completion-audit-2026-11-23/association-69.json"
    bb_extra_objs: dict[str, list[dict]] = {}
    if bb_path.exists():
        bb = json.loads(bb_path.read_text())
        # Just note any extra eligible numbers for reference
        bb_extra_objs["loaded"] = True

    all_rows = []
    for label, cid in TARGET_CASES:
        wid = wid_by_cid[cid]
        obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v4/bundles/{cid}/data/derived/phase03/observation-set.json"
        if not obs_path.exists():
            obs_path = ROOT / f"data/derived/phase05/blind-v1-execution-v3/bundles/{cid}/data/derived/phase03/observation-set.json"
        obs_set = json.loads(obs_path.read_text())
        truth_ows = ows_by_wid.get(wid, [])
        roi_elig_nums = sorted(ow["object_number"] for ow in truth_ows if ow["eligibility"]["eligible"])

        print(f"\n=== [{label}] case={cid} expected_roi_elig={roi_elig_nums} ===", flush=True)
        prepared = [
            prepare_exposure(ROOT / ex["science"]["path"], ROOT / ex["mask"]["path"], ex["row"], exposure_id=ex["exposure_id"])
            for ex in obs_set["exposures"]
        ]
        cropped, _ = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))

        # Extract raw detections using fast vectorized equivalent of frozen Phase-02 (clean=True, allow_obj_merged=False)
        def extract_raw(scatter: float):
            return [
                extract_candidates_fast(
                    exp.image, exp.mask, exp.wcs,
                    exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                    seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=scatter,
                    exposure_seconds=exp.exposure_seconds,
                    time_source=exp.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                    clean=True, allow_obj_merged=False,
                )
                for exp in cropped
            ]

        dets_frames = extract_raw(0.2)
        reg_scatter, _ = _registration(dets_frames[0], dets_frames[1:], cropped[0].image.shape)
        if reg_scatter > 0.2:
            dets_frames = extract_raw(reg_scatter)
        dets = [d for fr in dets_frames for d in fr]
        det_lookup = {d.detection_id: d for d in dets}

        def record_variant(vname: str, li_list: list[Detection], res, t_s: float, status: str, lookup: dict[str, Detection], apply_r3: bool = False, extra: dict | None = None):
            if res is None:
                row = {
                    "window_label": label, "case_id": cid, "variant": vname,
                    "expected_roi_elig": roi_elig_nums,
                    "linker_input": sum(d.eligible for d in li_list),
                    "raw_pairs": None, "link_seconds": t_s, "link_status": status,
                    "tracklets_total": 0, "recovered_known": [], "recovered_count": 0, "unmatched_tracklets": 0,
                }
            else:
                trks = tuple(t for t in res.tracklets if not is_persistent_false_tracklet(t, lookup, cropped)) if apply_r3 else res.tracklets
                rec_k, unm_k = match_tracklets_to_truth(trks, lookup, truth_ows)
                row = {
                    "window_label": label, "case_id": cid, "variant": vname,
                    "expected_roi_elig": roi_elig_nums,
                    "linker_input": sum(d.eligible for d in li_list),
                    "raw_pairs": res.raw_candidate_pairs, "link_seconds": t_s, "link_status": status,
                    "tracklets_total": len(trks), "recovered_known": rec_k, "recovered_count": len(rec_k), "unmatched_tracklets": unm_k,
                }
            if extra:
                row.update(extra)
            all_rows.append(row)
            return row

        # --- V0: Frozen Baseline (for A_false/B_false use deadline=45s; retained Phase-05 baseline also cross-checked) ---
        stat_v0, _, _ = suppress_stationary([d for d in dets if d.eligible])
        li_v0 = [
            replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
            if d.detection_id in stat_v0 else d
            for d in dets
        ]
        # Load retained Phase-05 tracklets if present (avoid 496s redundant link on A_false), else link live!
        ret_tpath = ROOT / f"data/derived/phase05/blind-v1-execution-v4/outputs/{cid}/runs/phase02/phase05-{cid}/tracklets.json"
        if ret_tpath.exists():
            tdata = json.loads(ret_tpath.read_text())
            ret_trks = []
            for t in tdata.get("tracklets", []):
                ret_trks.append(type("T", (), {"member_ids": tuple(t["member_detection_ids"])})())
            cdata = json.loads((ret_tpath.parent / "candidates.json").read_text())
            ret_lookup = {
                x["detection_id"]: type("D", (), {"detection_id": x["detection_id"], "exposure_id": str(x["exposure_id"]), "ra_deg": float(x["ra_deg"]), "dec_deg": float(x["dec_deg"])})()
                for x in cdata["detections"]
            }
            rec_v0, unm_v0 = match_tracklets_to_truth(tuple(ret_trks), ret_lookup, truth_ows)
            lc = tdata.get("counts", {})
            all_rows.append({
                "window_label": label, "case_id": cid, "variant": "V0_baseline",
                "expected_roi_elig": roi_elig_nums,
                "linker_input": sum(1 for x in cdata["detections"] if x["eligible"] and x.get("stationary_group_id") is None and "stationary_source" not in x.get("quality_reasons", [])),
                "raw_pairs": lc.get("raw_candidate_pairs"), "link_seconds": round(float(lc.get("linker_elapsed_seconds", 0.0)), 3),
                "link_status": "retained_frozen", "tracklets_total": len(ret_trks),
                "recovered_known": rec_v0, "recovered_count": len(rec_v0), "unmatched_tracklets": unm_v0,
            })
            # V2: R3 pixel-level persistence veto on retained V0 tracklets
            kept_v2 = tuple(t for t in ret_trks if not is_persistent_false_tracklet(t, ret_lookup, cropped))
            rec_v2, unm_v2 = match_tracklets_to_truth(kept_v2, ret_lookup, truth_ows)
            all_rows.append({
                "window_label": label, "case_id": cid, "variant": "V2_R3_pixel_veto",
                "expected_roi_elig": roi_elig_nums,
                "linker_input": sum(1 for x in cdata["detections"] if x["eligible"] and x.get("stationary_group_id") is None and "stationary_source" not in x.get("quality_reasons", [])),
                "raw_pairs": lc.get("raw_candidate_pairs"), "link_seconds": round(float(lc.get("linker_elapsed_seconds", 0.0)), 3),
                "link_status": "retained_frozen+R3", "tracklets_total": len(kept_v2),
                "recovered_known": rec_v2, "recovered_count": len(rec_v2), "unmatched_tracklets": unm_v2,
            })
        else:
            res_v0, t_v0, st_v0 = link_with_cfg(li_v0, config, deadline_seconds=90.0)
            record_variant("V0_baseline", li_v0, res_v0, t_v0, st_v0, det_lookup, apply_r3=False)
            record_variant("V2_R3_pixel_veto", li_v0, res_v0, t_v0, st_v0, det_lookup, apply_r3=True)

        # --- V1: R1 All-Row Stationary Veto ---
        stat_v1, _, _ = suppress_stationary(dets)
        li_v1 = [
            replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
            if d.detection_id in stat_v1 else d
            for d in dets
        ]
        res_v1, t_v1, st_v1 = link_with_cfg(li_v1, config, deadline_seconds=45.0)
        record_variant("V1_R1_allrow_veto", li_v1, res_v1, t_v1, st_v1, det_lookup, apply_r3=False)

        # --- V3: R4 Allow SEP_OBJ_MERGED (flag == 1 only) + R1 all-row stationary + R3 pixel veto ---
        dets_v3 = [
            replace(d, eligible=True, quality_reasons=())
            if (not d.eligible and d.quality_reasons == ("extraction_flags",) and d.flags == 1)
            else d
            for d in dets
        ]
        li_v3 = [
            replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
            if d.detection_id in stat_v1 else d
            for d in dets_v3
        ]
        res_v3, t_v3, st_v3 = link_with_cfg(li_v3, config, deadline_seconds=45.0)
        record_variant("V3_R4_merged_plus_R1_R3", li_v3, res_v3, t_v3, st_v3, det_lookup, apply_r3=True)

        # --- V4: Leave-One-Out Median-Stack Difference Imaging + dipole filter + clean=False + allow OBJ_MERGED ---
        t_diff0 = time.monotonic()
        diff_frames = make_diff_exposures(cropped)
        diff_dets = []
        for exp, (dimg, dbad, dwcs, rimg) in zip(cropped, diff_frames, strict=True):
            found = extract_candidates_fast(
                dimg, dbad, dwcs,
                exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=max(0.2, reg_scatter),
                exposure_seconds=exp.exposure_seconds,
                time_source=exp.quality["source_time_keyword"],
                config_sha256=config.normalized_sha256,
                covariance_scale=config.values["covariance"]["global_scale"],
                low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                clean=False, allow_obj_merged=True,
            )
            diff_dets.extend(filter_diff_dipoles(found, dimg, rimg))
        diff_lookup = {d.detection_id: d for d in diff_dets}
        stat_diff, _, _ = suppress_stationary(diff_dets)
        li_diff = [
            replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
            if d.detection_id in stat_diff else d
            for d in diff_dets
        ]
        res_diff, t_diff_link, st_diff = link_with_cfg(li_diff, config, deadline_seconds=45.0)
        record_variant(
            "V4_DIFF_cleanFalse", li_diff, res_diff, t_diff_link, st_diff, diff_lookup, apply_r3=False,
            extra={"diff_prep_plus_link_seconds": round(time.monotonic() - t_diff0, 2)},
        )

        # --- V5: Raw-Image clean=False + allow OBJ_MERGED + R1 all-row + R3 pixel veto (no differencing) ---
        raw_cf_dets = []
        for exp in cropped:
            raw_cf_dets.extend(
                extract_candidates_fast(
                    exp.image, exp.mask, exp.wcs,
                    exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                    seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=max(0.2, reg_scatter),
                    exposure_seconds=exp.exposure_seconds,
                    time_source=exp.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                    clean=False, allow_obj_merged=True,
                )
            )
        raw_cf_lookup = {d.detection_id: d for d in raw_cf_dets}
        stat_cf, _, _ = suppress_stationary(raw_cf_dets)
        li_cf = [
            replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
            if d.detection_id in stat_cf else d
            for d in raw_cf_dets
        ]
        res_cf, t_cf_link, st_cf = link_with_cfg(li_cf, config, deadline_seconds=45.0)
        record_variant("V5_RAW_cleanFalse_R4_R1_R3", li_cf, res_cf, t_cf_link, st_cf, raw_cf_lookup, apply_r3=True)

        for r in all_rows[-6:]:
            print(
                f"  {r['variant']:26} li={r['linker_input']:5d} t={r['link_seconds']:6.2f}s st={r['link_status']:18} "
                f"rec={r['recovered_known']} unm={r['unmatched_tracklets']}",
                flush=True,
            )

    # Aggregate by variant
    by_var: dict[str, dict[str, Any]] = {}
    for r in all_rows:
        v = r["variant"]
        agg = by_var.setdefault(v, {
            "variant": v, "total_linker_input": 0, "total_raw_pairs": 0,
            "total_link_seconds": 0.0, "total_recovered_known": 0,
            "recovered_objects": [], "total_unmatched_tracklets": 0, "capacity_timeouts": 0,
        })
        agg["total_linker_input"] += r["linker_input"]
        if r["raw_pairs"] is not None:
            agg["total_raw_pairs"] += r["raw_pairs"]
        agg["total_link_seconds"] = round(agg["total_link_seconds"] + r["link_seconds"], 3)
        agg["total_recovered_known"] += r["recovered_count"]
        agg["recovered_objects"].extend(r["recovered_known"])
        agg["total_unmatched_tracklets"] += r["unmatched_tracklets"]
        if "capacity" in str(r["link_status"]).lower() or "deadline" in str(r["link_status"]).lower():
            agg["capacity_timeouts"] += 1
    for agg in by_var.values():
        agg["recovered_objects"] = sorted(set(agg["recovered_objects"]))

    out = {
        "experiment": "exp3_pipeline_remedies_ablation",
        "elapsed_seconds": round(time.monotonic() - t_all, 2),
        "aggregate_by_variant": list(by_var.values()),
        "per_window_results": all_rows,
    }
    (OUT_DIR / "exp3_pipeline_remedies_ablation.json").write_text(json.dumps(out, indent=2))
    with (OUT_DIR / "exp3_ablation_summary.csv").open("w", newline="") as f:
        cols = ["window_label", "case_id", "variant", "linker_input", "raw_pairs", "link_seconds", "tracklets_total", "recovered_count", "unmatched_tracklets", "recovered_known"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    print("\n=== EXP 3 AGGREGATE BY VARIANT (8 REAL PHASE-05 WINDOWS) ===")
    for agg in by_var.values():
        print(
            f"{agg['variant']:25} sum_li={agg['total_linker_input']:5d} sum_pairs={agg['total_raw_pairs']:9d} "
            f"sum_link_s={agg['total_link_seconds']:6.2f}s rec={agg['total_recovered_known']} "
            f"({agg['recovered_objects']}) unmatched={agg['total_unmatched_tracklets']}"
        )


if __name__ == "__main__":
    main()
