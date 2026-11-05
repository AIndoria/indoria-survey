from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import sep
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

ZTF_BAD_BITS = sum(1 << bit for bit in (0, *range(2, 11), 12))
ZTF_DOCUMENTED_BITS = (1 << 13) - 1
PRODUCTION_MINIMUM_SNR = 5.0


def low_snr_covariance_factor(snr: float) -> float:
    """The sole pre-authorized eligible-source inflation; never fitted from recovery."""
    if not np.isfinite(snr) or snr < PRODUCTION_MINIMUM_SNR:
        return 1.0
    return 1.0 + (PRODUCTION_MINIMUM_SNR / float(snr)) ** 2


def mask_from_ztf_bits(mask: np.ndarray) -> tuple[np.ndarray, dict]:
    values = np.asarray(mask)
    if values.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("ZTF mask must contain nonnegative integers")
    integers, counts = np.unique(values, return_counts=True)
    histogram = {str(int(v)): int(n) for v, n in zip(integers, counts, strict=True)}
    result = (values.astype(np.uint64) & np.uint64(ZTF_BAD_BITS)) != 0
    unknown = (values.astype(np.uint64) & np.uint64(~ZTF_DOCUMENTED_BITS & ((1 << 64) - 1))) != 0
    result |= unknown
    per_bit = {}
    for bit in range(max(13, int(values.max()).bit_length() if values.size else 0)):
        present = (values.astype(np.uint64) & (1 << bit)) != 0
        if np.any(present):
            per_bit[str(bit)] = {
                "set_pixels": int(present.sum()),
                "masked_pixels": int((present & result).sum()),
                "source_presence_only": bit in (1, 11),
            }
    return result, {
        "policy": "ztf-science-mask-bad-bits-v1",
        "bad_bit_mask": ZTF_BAD_BITS,
        "histogram": histogram,
        "per_bit": per_bit,
        "masked_pixels": int(result.sum()),
        "total_pixels": int(result.size),
        "unknown_bit_pixels": int(unknown.sum()),
    }


@dataclass(frozen=True)
class Detection:
    detection_id: str
    exposure_id: str
    time_tai_mjd: float
    ra_deg: float
    dec_deg: float
    covariance_arcsec2: tuple[tuple[float, float], tuple[float, float]]
    x: float
    y: float
    flux: float
    flux_error: float
    snr: float
    fwhm: float
    axis_ratio: float
    flags: int
    second_moment_errors: tuple[float, float, float]
    eligible: bool = True
    quality_reasons: tuple[str, ...] = ()
    aperture_mask_fraction: float = 0.0
    centroid_covariance_pixel: tuple[tuple[float, float], tuple[float, float]] = (
        (0.0, 0.0),
        (0.0, 0.0),
    )
    measured_moment_pixel2: tuple[tuple[float, float], tuple[float, float]] = (
        (0.0, 0.0),
        (0.0, 0.0),
    )
    exposure_seconds: float = 0.0
    time_source: str = "unknown"
    base_centroid_covariance_pixel: tuple[tuple[float, float], tuple[float, float]] = (
        (0.0, 0.0),
        (0.0, 0.0),
    )
    covariance_scale: float = 1.0
    covariance_snr_inflation: float = 1.0


def _offset(wcs: WCS, x: float, y: float, x0: float, y0: float) -> np.ndarray:
    center = SkyCoord(*wcs.pixel_to_world_values(x0, y0), unit="deg", frame="icrs")
    point = SkyCoord(*wcs.pixel_to_world_values(x, y), unit="deg", frame="icrs")
    east, north = center.spherical_offsets_to(point)
    return np.array([east.to_value(u.arcsec), north.to_value(u.arcsec)])


def extract_candidates(
    image: np.ndarray,
    mask: np.ndarray,
    wcs: WCS,
    *,
    exposure_id: str,
    time_tai_mjd: float,
    seeing_fwhm_px: float,
    registration_scatter_arcsec: float,
    gain_e_per_unit: float | None = None,
    threshold_sigma: float = 3.0,
    exposure_seconds: float = 0.0,
    time_source: str = "unknown",
    config_sha256: str | None = None,
    background_evidence: dict | None = None,
    background_maps: dict | None = None,
    covariance_scale: float = 1.0,
    low_snr_inflation: bool = False,
) -> list[Detection]:
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.ascontiguousarray(mask, dtype=bool)
    if data.ndim != 2 or data.shape != bad.shape or not np.all(np.isfinite(time_tai_mjd)):
        raise ValueError("invalid image, mask, or time")
    if not np.isfinite(seeing_fwhm_px) or seeing_fwhm_px <= 0:
        raise ValueError("invalid seeing")
    if gain_e_per_unit is not None and (not np.isfinite(gain_e_per_unit) or gain_e_per_unit <= 0):
        raise ValueError("invalid gain")
    if not np.isfinite(covariance_scale) or covariance_scale < 1:
        raise ValueError("invalid positional covariance scale")
    background = sep.Background(data, mask=bad, bw=64, bh=64)
    bkg = background.back().astype(np.float64)
    rms = background.rms().astype(np.float64)
    if np.any(~np.isfinite(rms)) or np.any(rms <= 0):
        raise ValueError("invalid background rms")
    bkg32 = np.ascontiguousarray(bkg, dtype=np.float32)
    rms32 = np.ascontiguousarray(rms, dtype=np.float32)
    if background_evidence is not None:
        background_evidence.update(
            {
                "mesh_pixels": 64,
                "background_map_sha256": hashlib.sha256(bkg32.tobytes()).hexdigest(),
                "rms_map_sha256": hashlib.sha256(rms32.tobytes()).hexdigest(),
                "background_median_image_units": float(np.median(bkg32)),
                "background_p95_image_units": float(np.quantile(bkg32, 0.95)),
                "rms_median_image_units": float(np.median(rms32)),
                "rms_p95_image_units": float(np.quantile(rms32, 0.95)),
            }
        )
    if background_maps is not None:
        background_maps.update({"background": bkg32, "rms": rms32})
    sub = np.ascontiguousarray(data - bkg)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16
    objects = sep.extract(
        sub,
        threshold_sigma,
        err=np.ascontiguousarray(rms),
        mask=bad,
        minarea=5,
        filter_kernel=kernel,
        filter_type="matched",
        deblend_nthresh=32,
        deblend_cont=0.005,
        clean=True,
    )
    detections: list[Detection] = []
    extraction_identity = (
        config_sha256
        or hashlib.sha256(
            json.dumps(
                {
                    "threshold_sigma": threshold_sigma,
                    "seeing_fwhm_px": seeing_fwhm_px,
                    "registration_scatter_arcsec": registration_scatter_arcsec,
                    "gain_e_per_unit": gain_e_per_unit,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
    )
    sigma = seeing_fwhm_px / 2.354820045
    floor = max(0.2, registration_scatter_arcsec) ** 2
    for index, obj in enumerate(objects):
        x0, y0 = float(obj["x"]), float(obj["y"])
        radius = max(2, int(np.ceil(3 * sigma)))
        xa, xb = (
            max(0, int(np.floor(x0)) - radius),
            min(data.shape[1], int(np.floor(x0)) + radius + 1),
        )
        ya, yb = (
            max(0, int(np.floor(y0)) - radius),
            min(data.shape[0], int(np.floor(y0)) + radius + 1),
        )
        yy, xx = np.mgrid[ya:yb, xa:xb]
        weights_full = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        region = weights_full >= np.exp(-4.5)
        touches_edge = xa == 0 or ya == 0 or xb == data.shape[1] or yb == data.shape[0]
        aperture_radius = 1.5 * seeing_fwhm_px
        aperture_flux, aperture_error, aperture_flags = sep.sum_circle(
            sub, np.array([x0]), np.array([y0]), aperture_radius, err=rms, mask=bad, subpix=5
        )
        aperture_area, _, _ = sep.sum_circle(
            np.ones_like(sub),
            np.array([x0]),
            np.array([y0]),
            aperture_radius,
            err=np.ones_like(sub),
            mask=bad,
            subpix=5,
        )
        total_area, _, _ = sep.sum_circle(
            np.ones_like(sub),
            np.array([x0]),
            np.array([y0]),
            aperture_radius,
            err=np.ones_like(sub),
            subpix=5,
        )
        aperture_flux, aperture_error, aperture_flags = (
            float(aperture_flux[0]),
            float(aperture_error[0]),
            int(aperture_flags[0]),
        )
        aperture_area, total_area = float(aperture_area[0]), float(total_area[0])
        mask_fraction = float(max(0.0, min(1.0, 1 - aperture_area / max(total_area, 1e-12))))
        local_bad = bad[ya:yb, xa:xb]
        rejected_reasons = []
        if touches_edge:
            rejected_reasons.append("edge_aperture")
        if np.any(local_bad & region) or mask_fraction > 0:
            rejected_reasons.append("masked_aperture")
        if not np.isfinite(aperture_flux) or aperture_flux <= 0:
            rejected_reasons.append("nonpositive_flux")
        if not np.isfinite(aperture_error) or aperture_error <= 0:
            rejected_reasons.append("invalid_flux_error")
        if gain_e_per_unit is not None and aperture_flux > 0 and aperture_error > 0:
            aperture_error = float(np.sqrt(aperture_error**2 + aperture_flux / gain_e_per_unit))
        snr = float(aperture_flux / aperture_error) if aperture_error > 0 else 0.0
        fwhm = float(2.354820045 * np.sqrt(max(float(obj["a"] * obj["b"]), 0)))
        axis_ratio = float(obj["a"] / max(obj["b"], 1e-12))
        if int(obj["flag"]) != 0 or int(aperture_flags) != 0:
            rejected_reasons.append("extraction_flags")
        if snr < PRODUCTION_MINIMUM_SNR:
            rejected_reasons.append("snr_below_5")
        if not 0.6 <= fwhm / seeing_fwhm_px <= 3.0:
            rejected_reasons.append("shape_fwhm_ratio")
        if axis_ratio > 3.5:
            rejected_reasons.append("shape_axis_ratio")
        valid = region & ~local_bad
        if not np.any(valid):
            continue
        wi = weights_full[valid]
        intensities = sub[ya:yb, xa:xb][valid]
        flux = float(np.sum(wi * intensities))
        if not np.isfinite(flux) or flux <= 0:
            continue
        ry, rx = np.nonzero(valid)
        coords = np.column_stack((rx + xa, ry + ya)).astype(float)
        centroid = np.sum((wi * intensities)[:, None] * coords, axis=0) / flux
        if np.linalg.norm(centroid - [x0, y0]) > seeing_fwhm_px:
            continue
        variance = rms[ya:yb, xa:xb][valid] ** 2
        if gain_e_per_unit is not None:
            variance = variance + np.maximum(intensities, 0) / gain_e_per_unit
        wc = wi * wi * variance
        delta = coords - centroid
        _first_order_covariance_px = np.einsum("i,ij,ik->jk", wc, delta, delta) / flux**2
        moment = np.array([[obj["x2"], obj["xy"]], [obj["xy"], obj["y2"]]], dtype=float)
        moment_eigenvalues = np.linalg.eigvalsh(moment)
        if snr <= 0 or not np.all(np.isfinite(moment)) or np.min(moment_eigenvalues) <= 0:
            continue
        a = 1.0 + 8.0 / (1.5 * 2.354820045) ** 2
        base_covariance_px = a * moment / snr**2 + np.eye(2) * 0.05**2
        snr_inflation = low_snr_covariance_factor(snr) if low_snr_inflation else 1.0
        covariance_px = covariance_scale * snr_inflation * base_covariance_px
        eig = np.linalg.eigvalsh(covariance_px)
        if not np.all(np.isfinite(covariance_px)) or np.min(eig) <= 0:
            continue
        step = 0.01
        jac = np.column_stack(
            (
                (
                    _offset(wcs, centroid[0] + step, centroid[1], *centroid)
                    - _offset(wcs, centroid[0] - step, centroid[1], *centroid)
                )
                / (2 * step),
                (
                    _offset(wcs, centroid[0], centroid[1] + step, *centroid)
                    - _offset(wcs, centroid[0], centroid[1] - step, *centroid)
                )
                / (2 * step),
            )
        )
        covariance_sky = jac @ covariance_px @ jac.T + np.eye(2) * floor
        if (
            not np.all(np.isfinite(covariance_sky))
            or np.min(np.linalg.eigvalsh(covariance_sky)) <= 0
        ):
            continue
        ra, dec = wcs.pixel_to_world_values(*centroid)
        detections.append(
            Detection(
                f"{exposure_id}:{extraction_identity[:16]}:{index:06d}",
                exposure_id,
                time_tai_mjd,
                float(ra),
                float(dec),
                tuple(map(tuple, covariance_sky.tolist())),
                float(centroid[0]),
                float(centroid[1]),
                float(aperture_flux),
                float(aperture_error),
                snr,
                fwhm,
                axis_ratio,
                int(obj["flag"]),
                (float(obj["errx2"]), float(obj["erry2"]), float(obj["errxy"])),
                not rejected_reasons,
                tuple(sorted(set(rejected_reasons))),
                mask_fraction,
                tuple(map(tuple, covariance_px.tolist())),
                tuple(map(tuple, moment.tolist())),
                float(exposure_seconds),
                time_source,
                tuple(map(tuple, base_covariance_px.tolist())),
                covariance_scale,
                snr_inflation,
            )
        )
    return detections
