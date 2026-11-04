"""Strict preparation of immutable ZTF science/mask exposure pairs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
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
    evidence = _timestamp_consistency(inspection, row)
    return evidence["time"], evidence["source_keyword"]


class TimestampConsistencyError(ValueError):
    """Exposure clock inconsistency with the raw comparisons retained for evidence."""

    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = {key: value for key, value in evidence.items() if key != "time"}


def _timestamp_time(item: dict) -> Time:
    """Parse one documented exposure-start value without round-tripping through ISO text."""
    keyword = str(item["source_keyword"]).upper()
    raw = item["raw_value"]
    if keyword in {"OBSJD", "JD"}:
        return Time(float(raw), format="jd", scale="utc")
    if keyword in {"OBSMJD", "MJD-OBS"}:
        return Time(float(raw), format="mjd", scale="utc")
    text = str(raw).strip().replace(" ", "T", 1)
    try:
        return Time(datetime.fromisoformat(text), scale="utc")
    except ValueError:
        return Time(text, scale="utc")


def _timestamp_consistency(inspection: dict, row: dict[str, str]) -> dict:
    """Select the canonical clock and retain diagnostic comparisons for every source."""
    items = inspection.get("timestamps", [])
    by_key = {
        (str(item.get("source_type")), str(item.get("source_keyword")).upper()): item
        for item in items
    }
    # Preserve exact canonical precedence. Generic JD/MJD-OBS remain diagnostic
    # timestamps and never displace the documented ZTF or linked IRSA clocks.
    precedence = (
        ("fits_header", "OBSJD"),
        ("fits_header", "OBSMJD"),
        ("fits_header", "SHUTOPEN"),
        ("fits_header", "DATE-OBS"),
        ("irsa_metadata", "OBSJD"),
        ("irsa_metadata", "OBSDATE"),
    )
    item = next((by_key[key] for key in precedence if key in by_key), None)
    if item is None:
        raise ValueError("documented exposure start time unavailable")
    if not item.get("normalized_utc"):
        raise ValueError(f"malformed documented timestamp {item.get('source_keyword')}")
    canonical = _timestamp_time(item)
    source_keyword = str(item["source_keyword"])
    primary = {key: by_key.get(("fits_header", key)) for key in ("OBSJD", "OBSMJD")}
    # Archive column names are lower-case in records.
    if ("irsa_metadata", "OBSJD") in by_key:
        primary["archive_obsjd"] = by_key[("irsa_metadata", "OBSJD")]
    comparisons = []
    warnings = []

    def compare(other: dict, *, tolerance: float, label: str, gross: bool = False) -> float:
        if not other.get("normalized_utc"):
            raise TimestampConsistencyError(
                f"malformed documented timestamp {other.get('source_keyword')}", evidence
            )
        delta = float((_timestamp_time(other) - canonical).to_value("sec"))
        comparisons.append(
            {
                "source_type": other.get("source_type"),
                "source_keyword": other.get("source_keyword"),
                "raw_value": other.get("raw_value"),
                "delta_seconds_signed": delta,
                "comparison": label,
            }
        )
        if gross:
            if abs(delta) > 5.0:
                raise TimestampConsistencyError(
                    f"gross secondary exposure-start disagreement: {abs(delta):.6f}s", evidence
                )
            if abs(delta) > 1.0:
                warnings.append(f"secondary_clock_disagreement:{other.get('source_keyword')}")
        elif abs(delta) > tolerance:
            raise TimestampConsistencyError(
                f"primary exposure-start clocks disagree: {abs(delta):.6f}s", evidence
            )
        return delta

    evidence = {
        "time": canonical,
        "source_keyword": source_keyword,
        "source_type": item.get("source_type"),
        "raw_value": item.get("raw_value"),
        "normalized_utc": canonical.utc.isot + "Z",
        "comparisons": comparisons,
        "warnings": warnings,
        "policy": "ztf-exposure-start-hierarchy-v2",
        "numeric_agreement_tolerance_seconds": 0.1,
        "secondary_warning_threshold_seconds": 1.0,
        "secondary_gross_rejection_threshold_seconds": 5.0,
    }
    fits_jd = primary["OBSJD"]
    fits_mjd = primary["OBSMJD"]
    archive_jd = primary.get("archive_obsjd")
    if fits_jd is not None and not fits_jd.get("normalized_utc"):
        raise ValueError("malformed present OBSJD")
    if fits_mjd is not None and not fits_mjd.get("normalized_utc"):
        raise ValueError("malformed present OBSMJD")
    if archive_jd is not None and not archive_jd.get("normalized_utc"):
        raise ValueError("malformed present archive obsjd")
    if fits_jd is not None and fits_mjd is not None:
        compare(fits_mjd, tolerance=0.1, label="primary_numeric_fits")
    if archive_jd is not None and (fits_jd is not None or fits_mjd is not None):
        for primary_item in (fits_jd, fits_mjd):
            if primary_item is not None:
                # Compare both against the canonical source; when OBSMJD is
                # canonical behind OBSJD its disagreement is already checked above.
                compare(archive_jd, tolerance=0.1, label="archive_vs_fits_numeric")
                break
    canonical_is_numeric = source_keyword.upper() in {"OBSJD", "OBSMJD"}
    secondary_keys = (
        ("fits_header", "SHUTOPEN"),
        ("fits_header", "DATE-OBS"),
        ("irsa_metadata", "OBSDATE"),
    )
    if not canonical_is_numeric:
        # With no numeric canonical clock, every other documented start is a
        # diagnostic secondary representation under the same warning/reject rule.
        secondary_keys += (("irsa_metadata", "OBSJD"),)
        secondary_keys += (("fits_header", "OBSJD"), ("fits_header", "OBSMJD"))
    for key in secondary_keys:
        other = by_key.get(key)
        if other is not None and other is not item:
            compare(other, tolerance=5.0, label="secondary_exposure_start", gross=True)
    for source, key in (
        ("fits_header", "SHUTOPEN"),
        ("fits_header", "DATE-OBS"),
        ("irsa_metadata", "OBSDATE"),
    ):
        if (source, key) not in by_key:
            warnings.append(f"optional_timestamp_unavailable:{source}:{key}")
    return evidence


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
    mask_inspection = inspect(mask_path, row)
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
    timestamp_evidence = _timestamp_consistency(science_inspection, row)
    start, source_keyword = timestamp_evidence["time"], timestamp_evidence["source_keyword"]
    mask_timestamps = mask_inspection.get("timestamps", [])
    if any(t.get("source_type") == "fits_header" for t in mask_timestamps):
        mask_timestamp_evidence = _timestamp_consistency(mask_inspection, row)
        mask_delta = float((mask_timestamp_evidence["time"] - start).to_value("sec"))
        timestamp_evidence["science_mask_canonical_delta_seconds"] = mask_delta
        if abs(mask_delta) > 5.0:
            raise TimestampConsistencyError(
                f"science and mask canonical exposure starts differ by {abs(mask_delta):.6f}s",
                {**timestamp_evidence, "time": start},
            )
        if abs(mask_delta) > 1.0:
            timestamp_evidence["warnings"].append("science_mask_clock_disagreement")
        timestamp_evidence["mask_timestamp_evidence"] = {
            key: value for key, value in mask_timestamp_evidence.items() if key != "time"
        }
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
            "timestamp_evidence": {
                key: value for key, value in timestamp_evidence.items() if key != "time"
            },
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
