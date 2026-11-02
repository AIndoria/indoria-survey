"""Strict preparation of immutable ZTF science/mask exposure pairs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS

from indoria.images.fits import inspect
from indoria.motion.extract import mask_from_ztf_bits
from indoria.provenance.hashing import sha256_file

ZTF_FILTER_HEADERS = {"zg": "ZTF_g", "zr": "ZTF_r", "zi": "ZTF_i"}


@dataclass(frozen=True)
class PreparedExposure:
    exposure_id: str
    science_path: Path
    mask_path: Path
    image: np.ndarray
    mask: np.ndarray
    wcs: WCS
    start_utc: str
    start_tai_mjd: float
    midpoint_tai_mjd: float
    exposure_seconds: float
    seeing_fwhm_px: float
    inspection: dict
    mask_evidence: dict
    quality: dict
    science_sha256: str
    mask_sha256: str


def _select_image(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, mode="readonly", memmap=False, checksum=True) as hdus:
        hdus.verify("exception")
        for hdu in hdus:
            if hdu.data is not None and np.ndim(hdu.data) == 2:
                return np.asarray(hdu.data, dtype=np.float64).copy(), hdu.header.copy()
    raise ValueError("no two-dimensional image HDU")


def _best_start(inspection: dict, row: dict[str, str]) -> tuple[Time, str]:
    documented = [
        item
        for item in inspection["timestamps"]
        if item.get("interpretation") == "exposure_start"
        and item.get("normalized_utc")
        and item.get("source_type") == "fits_header"
    ]
    if documented:
        chosen = documented[0]
        return Time(chosen["normalized_utc"], scale="utc"), str(chosen["source_keyword"])
    for key, fmt in (("obsjd", "jd"), ("obsdate", "iso")):
        if row.get(key):
            t = (
                Time(float(row[key]), format="jd", scale="utc")
                if fmt == "jd"
                else Time(row[key].replace(" ", "T"), scale="utc")
            )
            return t, f"irsa_metadata:{key}"
    raise ValueError("documented exposure start time unavailable")


def _estimate_seeing(image: np.ndarray, mask: np.ndarray) -> float:
    """Robust FWHM estimate from isolated, positive local peaks (pixels)."""
    import sep

    data = np.ascontiguousarray(image, dtype=np.float64)
    bg = sep.Background(
        data,
        mask=mask,
        bw=max(16, min(64, data.shape[1] // 4)),
        bh=max(16, min(64, data.shape[0] // 4)),
    )
    sub = np.ascontiguousarray(data - bg.back())
    rms = np.ascontiguousarray(bg.rms())
    sources = sep.extract(
        sub, 8.0, err=rms, mask=mask, minarea=8, deblend_nthresh=16, deblend_cont=0.01
    )
    selected = []
    for source in sources:
        a, b = float(source["a"]), float(source["b"])
        if int(source["flag"]) == 0 and 0.5 <= b <= 8 and a / max(b, 1e-6) <= 1.8:
            selected.append(2.354820045 * np.sqrt(a * b))
    if len(selected) < 20:
        raise ValueError("fewer than 20 isolated sources for seeing estimate")
    values = np.asarray(selected, dtype=float)
    for _ in range(5):
        median = np.median(values)
        mad = 1.4826 * np.median(np.abs(values - median))
        if not np.isfinite(mad) or mad == 0:
            break
        kept = values[np.abs(values - median) <= 3 * mad]
        if len(kept) == len(values) or len(kept) < 20:
            break
        values = kept
    seeing = float(np.median(values))
    if not np.isfinite(seeing) or not 1.5 <= seeing <= 6.0:
        raise ValueError("seeing estimate outside frozen quality bounds")
    return seeing


def prepare_exposure(
    science_path: Path,
    mask_path: Path,
    row: dict[str, str],
    *,
    exposure_id: str,
    saturation_value: float | None = None,
) -> PreparedExposure:
    """Validate science/mask identity, structure, time, WCS and quality evidence."""
    science_inspection = inspect(science_path, row)
    inspect(mask_path)
    sci, header = _select_image(science_path)
    raw_mask, mask_header = _select_image(mask_path)
    if raw_mask.shape != sci.shape:
        raise ValueError("science/mask dimensions do not match")
    if not np.all(np.isfinite(raw_mask)) or np.any(raw_mask != np.floor(raw_mask)):
        raise ValueError("mask must contain finite integer bitfields")
    mask, mask_evidence = mask_from_ztf_bits(raw_mask.astype(np.int64))
    # A source-presence bit is allowed, but any documented/unknown bad bit wins.
    mask |= ~np.isfinite(sci)
    if saturation_value is None and "SATURATE" in header:
        saturation_value = float(header["SATURATE"])
    if saturation_value is not None:
        if not np.isfinite(saturation_value):
            raise ValueError("invalid documented saturation threshold")
        mask |= sci >= saturation_value
    for key in ("FIELD", "CCDID", "QID"):
        row_key = {"FIELD": "field", "CCDID": "ccdid", "QID": "qid"}[key]
        if key in header and int(header[key]) != int(row[row_key]):
            raise ValueError(f"science FITS {key} does not match selected metadata row")
        if key in mask_header and int(mask_header[key]) != int(row[row_key]):
            raise ValueError(f"mask FITS {key} does not match selected metadata row")
        if key in header and key in mask_header and header[key] != mask_header[key]:
            raise ValueError(f"science/mask FITS {key} identity differs")
    for key in ("FILTER", "FILTERID"):
        if key in header and key in mask_header and header[key] != mask_header[key]:
            raise ValueError(f"science/mask FITS {key} identity differs")
    if "FILTER" in header:
        archive_filter = str(row["filtercode"]).strip().lower()
        header_filter = str(header["FILTER"]).strip().lower()
        expected_header = ZTF_FILTER_HEADERS.get(archive_filter, "").lower()
        if header_filter not in {archive_filter, expected_header}:
            raise ValueError("science FITS filter does not match selected metadata row")
    for key in ("OBSMJD", "OBSJD", "SHUTOPEN", "DATE-OBS"):
        if key in header and key in mask_header and str(header[key]) != str(mask_header[key]):
            # Mask products may omit timestamps; when both carry one, require identity.
            raise ValueError(f"science/mask FITS {key} exposure identity differs")
    wcs = WCS(header).celestial
    if not wcs.has_celestial:
        raise ValueError("science WCS is not celestial")
    if not WCS(mask_header).celestial.has_celestial:
        raise ValueError("mask WCS is not celestial")
    # Same dimensions and pixel grid are required; sample corners and center to catch shifts.
    points = np.array(
        [
            [0, 0],
            [sci.shape[1] - 1, 0],
            [0, sci.shape[0] - 1],
            [sci.shape[1] - 1, sci.shape[0] - 1],
            [(sci.shape[1] - 1) / 2, (sci.shape[0] - 1) / 2],
        ]
    )
    sky = wcs.pixel_to_world_values(points[:, 0], points[:, 1])
    mask_pixels = WCS(mask_header).celestial.world_to_pixel_values(*sky)
    if (
        not np.all(np.isfinite(mask_pixels))
        or np.max(np.hypot(mask_pixels[0] - points[:, 0], mask_pixels[1] - points[:, 1])) > 0.05
    ):
        raise ValueError("science/mask WCS registration exceeds 0.05 pixel")
    start, source_keyword = _best_start(science_inspection, row)
    valid_starts = [
        Time(t["normalized_utc"], scale="utc")
        for t in science_inspection["timestamps"]
        if t.get("source_type") == "fits_header"
        and t.get("interpretation") == "exposure_start"
        and t.get("normalized_utc")
    ]
    if (
        len(valid_starts) > 1
        and max(abs((t - valid_starts[0]).to_value("sec")) for t in valid_starts[1:]) > 1.0
    ):
        raise ValueError("FITS exposure-start keywords disagree by more than one second")
    archive_time_differences = {}
    if row.get("obsjd"):
        archive_start = Time(float(row["obsjd"]), format="jd", scale="utc")
        difference = abs((start - archive_start).to_value("sec"))
        archive_time_differences["obsjd"] = float(difference)
        if difference > 1.0:
            raise ValueError("FITS and IRSA obsjd start times disagree by more than one second")
    if row.get("obsdate") and "T" in row["obsdate"]:
        archive_date = Time(row["obsdate"].replace(" ", "T"), scale="utc")
        difference = abs((start - archive_date).to_value("sec"))
        archive_time_differences["obsdate"] = float(difference)
        if difference > 1.0:
            raise ValueError("FITS and IRSA obsdate start times disagree by more than one second")
    exptime = float(header.get("EXPTIME", row.get("exptime", 0)))
    if not np.isfinite(exptime) or not 1.0 <= exptime <= 120.0:
        raise ValueError("exposure time outside documented quality bounds")
    start_tai = float(start.tai.mjd)
    midpoint = start.tai + TimeDelta(exptime / 2, format="sec")
    mid_tai = float(midpoint.mjd)
    # Validate inverse WCS and local angular scale over the planned 9x9 image grid.
    xs = np.linspace(0, sci.shape[1] - 1, 9)
    ys = np.linspace(0, sci.shape[0] - 1, 9)
    grid_x, grid_y = np.meshgrid(xs, ys)
    world = wcs.pixel_to_world_values(grid_x, grid_y)
    back = wcs.world_to_pixel_values(*world)
    roundtrip = np.hypot(back[0] - grid_x, back[1] - grid_y)
    if not np.all(np.isfinite(roundtrip)) or float(np.max(roundtrip)) >= 0.05:
        raise ValueError("WCS round-trip exceeds 0.05 pixel")
    from astropy.coordinates import SkyCoord

    center = SkyCoord(
        *wcs.pixel_to_world_values((sci.shape[1] - 1) / 2, (sci.shape[0] - 1) / 2), unit="deg"
    )
    adjacent = SkyCoord(
        *wcs.pixel_to_world_values((sci.shape[1] - 1) / 2 + 1, (sci.shape[0] - 1) / 2), unit="deg"
    )
    scale = float(center.separation(adjacent).arcsec)
    if not 0.5 <= scale <= 2.0:
        raise ValueError("local WCS scale outside 0.5-2 arcsec/pixel")
    seeing = _estimate_seeing(sci, mask)
    usable_fraction = 1 - float(mask.mean())
    if usable_fraction < 0.70:
        raise ValueError("usable-pixel fraction below 70 percent")
    return PreparedExposure(
        exposure_id,
        science_path,
        mask_path,
        sci,
        mask,
        wcs,
        start.utc.isot + "Z",
        start_tai,
        mid_tai,
        exptime,
        seeing,
        science_inspection,
        mask_evidence,
        {
            "usable_fraction": usable_fraction,
            "source_time_keyword": source_keyword,
            "archive_time_differences_seconds": archive_time_differences,
            "science_rows": sci.shape[0],
            "science_columns": sci.shape[1],
            "nonfinite_pixel_count": int(np.count_nonzero(~np.isfinite(sci))),
            "wcs_max_roundtrip_error_px": float(np.max(roundtrip)),
            "local_scale_arcsec_per_px": scale,
            "wcs_registration_max_px": float(
                np.max(np.hypot(mask_pixels[0] - points[:, 0], mask_pixels[1] - points[:, 1]))
            ),
        },
        sha256_file(science_path)[0],
        sha256_file(mask_path)[0],
    )
