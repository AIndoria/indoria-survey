"""Repaired source extraction for difference images (Arm A/B front end).

Semantics are those of the demonstrated V4 prototype (`extract_candidates_clean_false`) with the
implementation defects of `indoria.motion.extract.extract_candidates` removed:

* no per-object full-image allocation (the historical path allocated four full-image float64
  arrays for every detected object);
* every silent drop is counted by reason and the dropped objects are retained;
* routine ``SEP_OBJ_MERGED`` is distinguished from genuinely fatal object/aperture flags;
* the world-coordinate Jacobian is evaluated in one vectorised batch with wrap-safe RA differences.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import sep

from indoria.discovery.config import ExtractionConfig
from indoria.errors import CapacityError
from indoria.motion.extract import Detection, low_snr_covariance_factor

SEP_OBJ_MERGED = 1
FATAL_OBJECT_FLAGS = {2: "OBJ_TRUNC", 4: "OBJ_DOVERFLOW", 8: "OBJ_SINGU"}
FATAL_APERTURE_FLAGS = {
    16: "APER_TRUNC",
    32: "APER_HASMASKED",
    64: "APER_ALLMASKED",
    128: "APER_NONPOSITIVE",
}
_KERNEL_NORM = 2.354820045


@dataclass
class ExtractionAccounting:
    sep_objects: int = 0
    detections: int = 0
    eligible: int = 0
    routine_merged_eligible: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    dropped_objects: list[dict] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)
    invalid_rms_masked_pixels: int = 0

    def drop(self, reason: str, x: float, y: float, snr: float | None = None) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1
        self.dropped_objects.append({"reason": reason, "x": x, "y": y, "snr": snr})


def enforce_detection_ceiling(count: int, exposure_id: str, ceiling: int) -> None:
    """The frozen whole-quadrant per-exposure detection bound (``TilingConfig.max_detections_per_exposure``), shared by
    both arms. Exceeding it is a typed capacity failure (sealed class ``CAPACITY_FAILURE``; a P4 violation)."""
    if count > ceiling:
        raise CapacityError(f"detection_capacity_exceeded:per_exposure: exposure {exposure_id} has {count} detections (ceiling {ceiling})")


def classify_flags(object_flag: int, aperture_flag: int) -> tuple[bool, dict]:
    """Return (fatal, evidence). SEP_OBJ_MERGED alone is routine deblending, never fatal."""
    fatal_bits = [name for bit, name in FATAL_OBJECT_FLAGS.items() if object_flag & bit]
    fatal_bits += [name for bit, name in FATAL_APERTURE_FLAGS.items() if aperture_flag & bit]
    unknown_object = object_flag & ~(SEP_OBJ_MERGED | sum(FATAL_OBJECT_FLAGS))
    unknown_aperture = aperture_flag & ~sum(FATAL_APERTURE_FLAGS)
    fatal = bool(fatal_bits) or bool(unknown_object) or bool(unknown_aperture)
    return fatal, {
        "routine_obj_merged": bool(object_flag & SEP_OBJ_MERGED),
        "fatal_flags": fatal_bits,
        "unknown_object_bits": int(unknown_object),
        "unknown_aperture_bits": int(unknown_aperture),
    }


def _wrap_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b + 180.0) % 360.0 - 180.0


def extract_difference_detections(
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
    cfg: ExtractionConfig,
    origin_xy: tuple[int, int] = (0, 0),
    accounting: ExtractionAccounting | None = None,
) -> list[Detection]:
    """Extract detections from ``image``; positions/WCS are in the global frame via ``origin_xy``.

    ``image`` may be a tile of a larger reference grid: ``origin_xy`` is the (x, y) of its first
    pixel in that grid and ``wcs`` is the WCS of the whole grid.
    """
    acct = accounting if accounting is not None else ExtractionAccounting()
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.ascontiguousarray(mask, dtype=bool)
    if data.ndim != 2 or data.shape != bad.shape:
        raise ValueError("invalid image or mask")
    ox, oy = origin_xy
    background = sep.Background(data, mask=bad, bw=cfg.background_mesh_px, bh=cfg.background_mesh_px)
    rms = np.ascontiguousarray(background.rms().astype(np.float64))
    back = background.back().astype(np.float64)
    invalid_rms = ~np.isfinite(rms) | (rms <= 0) | ~np.isfinite(back)
    if invalid_rms.all():
        raise ValueError("invalid background rms everywhere")
    if invalid_rms.any():
        # Mesh cells that are entirely masked (large NaN/bad regions in archive differences) carry no
        # background estimate. They are masked, never filled with signal, and counted.
        acct.invalid_rms_masked_pixels += int(invalid_rms.sum())
        bad = bad | invalid_rms
        rms = np.where(invalid_rms, float(np.median(rms[~invalid_rms])), rms)
        back = np.where(invalid_rms, 0.0, back)
    sub = np.ascontiguousarray(np.where(invalid_rms, 0.0, data - back))
    kernel = np.array(cfg.filter_kernel, dtype=np.float64) / cfg.filter_kernel_divisor
    objects = sep.extract(
        sub, cfg.threshold_sigma, err=rms, mask=bad, minarea=cfg.min_area_px,
        filter_kernel=kernel, filter_type=cfg.filter_type, deblend_nthresh=cfg.deblend_thresholds,
        deblend_cont=cfg.deblend_contrast, clean=cfg.clean,
    )
    acct.sep_objects += len(objects)
    if len(objects) == 0:
        return []
    xs = np.asarray(objects["x"], dtype=float)
    ys = np.asarray(objects["y"], dtype=float)
    ap_r = cfg.aperture_seeing_multiplier * seeing_fwhm_px
    ap_flux, ap_err, ap_flags = sep.sum_circle(sub, xs, ys, ap_r, err=rms, mask=bad, subpix=5)
    ones = np.ones_like(sub)  # allocated once per call, not per object
    ap_area, _, _ = sep.sum_circle(ones, xs, ys, ap_r, err=ones, mask=bad, subpix=5)
    tot_area, _, _ = sep.sum_circle(ones, xs, ys, ap_r, err=ones, subpix=5)
    del ones
    sigma = seeing_fwhm_px / _KERNEL_NORM
    floor = max(cfg.registration_floor_arcsec, registration_scatter_arcsec) ** 2
    radius = max(2, int(np.ceil(cfg.centroid_window_radius_sigma * sigma)))
    ny, nx = data.shape
    pending: list[dict] = []
    for idx in range(len(objects)):
        obj = objects[idx]
        x0, y0 = float(xs[idx]), float(ys[idx])
        xa, xb = max(0, int(np.floor(x0)) - radius), min(nx, int(np.floor(x0)) + radius + 1)
        ya, yb = max(0, int(np.floor(y0)) - radius), min(ny, int(np.floor(y0)) + radius + 1)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        weights_full = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        region = weights_full >= np.exp(-4.5)
        touches_edge = xa == 0 or ya == 0 or xb == nx or yb == ny
        local_bad = bad[ya:yb, xa:xb]
        flux_v, err_v, aflag = float(ap_flux[idx]), float(ap_err[idx]), int(ap_flags[idx])
        mfrac = float(max(0.0, min(1.0, 1.0 - float(ap_area[idx]) / max(float(tot_area[idx]), 1e-12))))
        reasons: list[str] = []
        if touches_edge:
            reasons.append("edge_aperture")
        if np.any(local_bad & region) or mfrac > 0:
            reasons.append("masked_aperture")
        if not np.isfinite(flux_v) or flux_v <= 0:
            reasons.append("nonpositive_flux")
        if not np.isfinite(err_v) or err_v <= 0:
            reasons.append("invalid_flux_error")
        snr = float(flux_v / err_v) if err_v > 0 and np.isfinite(err_v) else 0.0
        fwhm = float(_KERNEL_NORM * np.sqrt(max(float(obj["a"] * obj["b"]), 0.0)))
        axis_ratio = float(obj["a"] / max(obj["b"], 1e-12))
        oflag = int(obj["flag"])
        fatal, _ = classify_flags(oflag, aflag)
        if fatal:
            reasons.append("extraction_flags")
        if snr < cfg.minimum_snr:
            reasons.append("snr_below_5")
        if not cfg.fwhm_seeing_ratio_min <= fwhm / seeing_fwhm_px <= cfg.fwhm_seeing_ratio_max:
            reasons.append("shape_fwhm_ratio")
        if axis_ratio > cfg.axis_ratio_max:
            reasons.append("shape_axis_ratio")
        valid = region & ~local_bad
        if not np.any(valid):
            acct.drop("no_valid_pixels", x0 + ox, y0 + oy, snr)
            continue
        wi = weights_full[valid]
        intensities = sub[ya:yb, xa:xb][valid]
        wflux = float(np.sum(wi * intensities))
        if not np.isfinite(wflux) or wflux <= 0:
            acct.drop("nonpositive_windowed_flux", x0 + ox, y0 + oy, snr)
            continue
        ry, rx = np.nonzero(valid)
        coords = np.column_stack((rx + xa, ry + ya)).astype(float)
        centroid = np.sum((wi * intensities)[:, None] * coords, axis=0) / wflux
        if np.linalg.norm(centroid - [x0, y0]) > seeing_fwhm_px:
            acct.drop("centroid_shift_exceeds_seeing", x0 + ox, y0 + oy, snr)
            continue
        moment = np.array([[obj["x2"], obj["xy"]], [obj["xy"], obj["y2"]]], dtype=float)
        if snr <= 0 or not np.all(np.isfinite(moment)) or float(np.min(np.linalg.eigvalsh(moment))) <= 0:
            acct.drop("invalid_moment_or_snr", x0 + ox, y0 + oy, snr)
            continue
        a = 1.0 + 8.0 / (1.5 * _KERNEL_NORM) ** 2
        base_cov = a * moment / snr**2 + np.eye(2) * 0.05**2
        inflation = low_snr_covariance_factor(snr) if cfg.low_snr_inflation else 1.0
        cov_px = cfg.covariance_global_scale * inflation * base_cov
        if not np.all(np.isfinite(cov_px)) or float(np.min(np.linalg.eigvalsh(cov_px))) <= 0:
            acct.drop("invalid_pixel_covariance", x0 + ox, y0 + oy, snr)
            continue
        pending.append(
            {"idx": idx, "centroid": centroid + [ox, oy], "obj": obj, "snr": snr, "flux": flux_v,
             "err": err_v, "fwhm": fwhm, "axis": axis_ratio, "oflag": oflag, "reasons": reasons,
             "mfrac": mfrac, "cov_px": cov_px, "base": base_cov, "inflation": inflation,
             "moment": moment}
        )
    if not pending:
        return []
    cx = np.array([p["centroid"][0] for p in pending])
    cy = np.array([p["centroid"][1] for p in pending])
    step = 0.01
    ra0, dec0 = wcs.pixel_to_world_values(cx, cy)
    ra_xp, dec_xp = wcs.pixel_to_world_values(cx + step, cy)
    ra_xm, dec_xm = wcs.pixel_to_world_values(cx - step, cy)
    ra_yp, dec_yp = wcs.pixel_to_world_values(cx, cy + step)
    ra_ym, dec_ym = wcs.pixel_to_world_values(cx, cy - step)
    cosd = np.cos(np.deg2rad(dec0))
    dx_e = _wrap_delta(ra_xp, ra_xm) * cosd * 3600.0 / (2 * step)
    dx_n = (dec_xp - dec_xm) * 3600.0 / (2 * step)
    dy_e = _wrap_delta(ra_yp, ra_ym) * cosd * 3600.0 / (2 * step)
    dy_n = (dec_yp - dec_ym) * 3600.0 / (2 * step)
    detections: list[Detection] = []
    for k, p in enumerate(pending):
        jac = np.array([[dx_e[k], dy_e[k]], [dx_n[k], dy_n[k]]], dtype=float)
        cov_sky = jac @ p["cov_px"] @ jac.T + np.eye(2) * floor
        if not np.all(np.isfinite(cov_sky)) or float(np.min(np.linalg.eigvalsh(cov_sky))) <= 0:
            acct.drop("invalid_sky_covariance", float(cx[k]), float(cy[k]), p["snr"])
            continue
        obj = p["obj"]
        reasons = p["reasons"]
        detections.append(
            Detection(
                f"{exposure_id}:{config_sha256[:16]}:tmp{p['idx']:06d}@{ox}_{oy}",
                exposure_id, time_tai_mjd, float(ra0[k]), float(dec0[k]),
                tuple(map(tuple, cov_sky.tolist())), float(cx[k]), float(cy[k]), p["flux"],
                p["err"], p["snr"], p["fwhm"], p["axis"], p["oflag"],
                (float(obj["errx2"]), float(obj["erry2"]), float(obj["errxy"])),
                not reasons, tuple(sorted(set(reasons))), p["mfrac"],
                tuple(map(tuple, p["cov_px"].tolist())), tuple(map(tuple, p["moment"].tolist())),
                float(exposure_seconds), time_source, tuple(map(tuple, p["base"].tolist())),
                cfg.covariance_global_scale, p["inflation"],
            )
        )
        acct.detections += 1
        acct.eligible += int(not reasons)
        acct.routine_merged_eligible += int(not reasons and bool(p["oflag"] & SEP_OBJ_MERGED))
        for reason in set(reasons):
            acct.reasons[reason] = acct.reasons.get(reason, 0) + 1
    return detections


def renumber(detections: list[Detection], exposure_id: str, config_sha256: str) -> list[Detection]:
    """Deterministic final IDs: ordered by reference-grid (y, x), independent of tile order."""
    from dataclasses import replace

    ordered = sorted(detections, key=lambda d: (round(d.y, 6), round(d.x, 6)))
    return [
        replace(d, detection_id=f"{exposure_id}:{config_sha256[:16]}:{i:06d}")
        for i, d in enumerate(ordered)
    ]


def stable_digest(detections: list[Detection]) -> str:
    h = hashlib.sha256()
    for d in detections:
        h.update(f"{d.detection_id}|{d.x:.4f}|{d.y:.4f}|{d.snr:.3f}|{int(d.eligible)}\n".encode())
    return h.hexdigest()


__all__ = [
    "ExtractionAccounting",
    "classify_flags",
    "extract_difference_detections",
    "renumber",
    "stable_digest",
    "math",
]
