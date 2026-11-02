from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sep
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

ZTF_BAD_BITS = sum(1 << bit for bit in (0, *range(2, 11), 12))
ZTF_DOCUMENTED_BITS = (1 << 13) - 1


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
) -> list[Detection]:
    data = np.ascontiguousarray(image, dtype=np.float64)
    bad = np.asarray(mask, dtype=bool)
    if data.ndim != 2 or data.shape != bad.shape or not np.all(np.isfinite(time_tai_mjd)):
        raise ValueError("invalid image, mask, or time")
    if not np.isfinite(seeing_fwhm_px) or seeing_fwhm_px <= 0:
        raise ValueError("invalid seeing")
    if gain_e_per_unit is not None and (not np.isfinite(gain_e_per_unit) or gain_e_per_unit <= 0):
        raise ValueError("invalid gain")
    background = sep.Background(data, mask=bad, bw=64, bh=64)
    bkg = background.back().astype(np.float64)
    rms = background.rms().astype(np.float64)
    if np.any(~np.isfinite(rms)) or np.any(rms <= 0):
        raise ValueError("invalid background rms")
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
    sigma = seeing_fwhm_px / 2.354820045
    floor = max(0.2, registration_scatter_arcsec) ** 2
    for index, obj in enumerate(objects):
        x0, y0 = float(obj["x"]), float(obj["y"])
        yy, xx = np.mgrid[: data.shape[0], : data.shape[1]]
        weights = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        region = weights >= np.exp(-4.5)
        if (
            region[0].any()
            or region[-1].any()
            or region[:, 0].any()
            or region[:, -1].any()
            or np.any(bad & region)
        ):
            continue
        wi = weights[region]
        intensities = sub[region]
        flux = float(np.sum(wi * intensities))
        if not np.isfinite(flux) or flux <= 0:
            continue
        ry, rx = np.nonzero(region)
        coords = np.column_stack((rx, ry)).astype(float)
        centroid = np.sum((wi * intensities)[:, None] * coords, axis=0) / flux
        if np.linalg.norm(centroid - [x0, y0]) > seeing_fwhm_px:
            continue
        variance = rms[region] ** 2
        if gain_e_per_unit is not None:
            variance = variance + np.maximum(intensities, 0) / gain_e_per_unit
        wc = wi * wi * variance
        delta = coords - centroid
        covariance_px = np.einsum("i,ij,ik->jk", wc, delta, delta) / flux**2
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
        flux_error = float(np.sqrt(np.sum(wi**2 * variance)))
        detections.append(
            Detection(
                f"{exposure_id}:{index}",
                exposure_id,
                time_tai_mjd,
                float(ra),
                float(dec),
                tuple(map(tuple, covariance_sky.tolist())),
                float(centroid[0]),
                float(centroid[1]),
                flux,
                flux_error,
                flux / flux_error,
                float(2.354820045 * np.sqrt(max(obj["a"] * obj["b"], 0))),
                float(obj["a"] / max(obj["b"], 1e-12)),
                int(obj["flag"]),
                (float(obj["errx2"]), float(obj["erry2"]), float(obj["errxy"])),
            )
        )
    return detections
