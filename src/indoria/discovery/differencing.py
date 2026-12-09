"""Arm A local leave-one-out differencing (V4 semantics), tile-bounded."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import sep
from scipy.ndimage import map_coordinates

from indoria.discovery.config import DipoleFilterConfig, RegistrationConfig
from indoria.motion.extract import Detection


def background_subtract(image: np.ndarray, bad: np.ndarray, cfg: RegistrationConfig) -> np.ndarray:
    img = image.astype(np.float64)
    bg = sep.Background(
        np.ascontiguousarray(np.where(bad, 0.0, img), dtype=np.float64),
        mask=np.ascontiguousarray(bad, dtype=bool), bw=cfg.background_mesh_px, bh=cfg.background_mesh_px,
    )
    return img - bg.back().astype(np.float64)


def warp(
    source: np.ndarray, bad: np.ndarray, xi: np.ndarray, yi: np.ndarray, cfg: RegistrationConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic-spline resample ``source`` at native pixel coordinates; returns (values, bad)."""
    ny, nx = source.shape
    finite = np.isfinite(xi) & np.isfinite(yi)
    if not finite.any():
        return np.full(xi.shape, np.nan), np.ones(xi.shape, bool)
    m = cfg.spline_crop_margin_px
    x0 = max(0, int(np.floor(np.nanmin(xi[finite]))) - m)
    x1 = min(nx, int(np.ceil(np.nanmax(xi[finite]))) + m + 1)
    y0 = max(0, int(np.floor(np.nanmin(yi[finite]))) - m)
    y1 = min(ny, int(np.ceil(np.nanmax(yi[finite]))) + m + 1)
    if x1 <= x0 or y1 <= y0:
        return np.full(xi.shape, np.nan), np.ones(xi.shape, bool)
    crop = np.where(bad[y0:y1, x0:x1], 0.0, source[y0:y1, x0:x1])
    coords = [yi - y0, xi - x0]
    values = map_coordinates(crop, coords, order=cfg.interpolation_order, mode="constant", cval=np.nan)
    wbad = (
        map_coordinates(
            bad[y0:y1, x0:x1].astype(np.float64), coords, order=cfg.mask_interpolation_order,
            mode="constant", cval=1.0,
        )
        > 0.5
    )
    wbad |= ~np.isfinite(values)
    return np.where(wbad, np.nan, values), wbad


def _nanmedian(stack: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():  # pixels with no finite frame are legitimate (outside footprint)
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def estimate_scales(aligned: list[np.ndarray], bads: list[np.ndarray], cfg: RegistrationConfig) -> list[float]:
    med_all = _nanmedian(np.stack(aligned, axis=0))
    bright = np.isfinite(med_all) & (med_all > cfg.scale_bright_min_adu) & (med_all < cfg.scale_bright_max_adu)
    scales = []
    for img, bad in zip(aligned, bads, strict=True):
        good = bright & ~bad & np.isfinite(img)
        ratio = 1.0
        if np.count_nonzero(good) >= cfg.scale_min_bright_samples:
            ratio = float(np.nanmedian(img[good] / med_all[good]))
            if not cfg.scale_ratio_min <= ratio <= cfg.scale_ratio_max:
                ratio = 1.0
        scales.append(ratio)
    return scales


def leave_one_out(
    aligned: list[np.ndarray], bads: list[np.ndarray], scales: list[float], cfg: RegistrationConfig
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (difference, bad, reference) per exposure. Reference = median of the other frames."""
    med_all = _nanmedian(np.stack(aligned, axis=0))
    scaled = np.stack([a / s for a, s in zip(aligned, scales, strict=True)], axis=0)
    out = []
    for i in range(len(aligned)):
        others = np.delete(scaled, i, axis=0)
        n_valid = np.sum(np.isfinite(others), axis=0)
        ref = _nanmedian(others)
        diff = (scaled[i] - ref) * scales[i]
        bad = bads[i] | (n_valid < cfg.min_reference_frames) | ~np.isfinite(diff)
        bad |= np.isfinite(med_all) & (med_all > cfg.bright_core_exclusion_adu)
        out.append((np.where(bad, 0.0, diff), bad, np.where(np.isfinite(ref), ref * scales[i], 0.0)))
    return out


def dipole_filter(
    dets: list[Detection], diff_img: np.ndarray, ref_img: np.ndarray, cfg: DipoleFilterConfig,
    origin_xy: tuple[int, int] = (0, 0),
) -> list[Detection]:
    """V4 residual/dipole veto: marks (never removes) detections as ineligible with a reason."""
    ny, nx = diff_img.shape
    out = []
    for d in dets:
        if not d.eligible:
            out.append(d)
            continue
        ix, iy = int(round(d.x - origin_xy[0])), int(round(d.y - origin_xy[1]))
        nh, ph = cfg.negative_patch_half_px, cfg.peak_patch_half_px
        x0, x1, y0, y1 = max(0, ix - nh), min(nx, ix + nh + 1), max(0, iy - nh), min(ny, iy + nh + 1)
        p0, p1, q0, q1 = max(0, ix - ph), min(nx, ix + ph + 1), max(0, iy - ph), min(ny, iy + ph + 1)
        dpatch = diff_img[y0:y1, x0:x1]
        rpatch = ref_img[q0:q1, p0:p1]
        peak = float(np.max(diff_img[q0:q1, p0:p1])) if q1 > q0 and p1 > p0 else 0.0
        neg = float(np.min(dpatch)) if dpatch.size else 0.0
        ref_peak = float(np.max(rpatch)) if rpatch.size else 0.0
        if peak > 0 and (neg < -cfg.negative_lobe_fraction * peak or ref_peak > cfg.reference_to_peak_ratio * peak):
            out.append(
                replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "diff_static_dipole"})))
            )
        else:
            out.append(d)
    return out
