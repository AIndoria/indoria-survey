from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

TIME_KEYS = ("OBSJD", "OBSMJD", "SHUTOPEN", "DATE-OBS", "JD", "MJD-OBS")


def inspect(path: Path, archive_row: dict[str, str] | None = None) -> dict[str, object]:
    try:
        # memmap=False is required for valid unsigned integer FITS images that
        # use the standard BZERO/BSCALE convention (including ZTF bit masks).
        with fits.open(path, mode="readonly", memmap=False, checksum=True) as hdus:
            hdus.verify("exception")
            images = []
            for ix, hdu in enumerate(hdus):
                data = hdu.data
                if data is None or getattr(data, "ndim", None) != 2:
                    continue
                shape = tuple(int(x) for x in data.shape)
                hdr = hdu.header
                wc = None
                try:
                    w = WCS(hdr).celestial
                    if w.has_celestial:
                        pix = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
                        sky = w.pixel_to_world(*pix)
                        wc = {
                            "ctype": list(w.wcs.ctype),
                            "cunit": list(map(str, w.wcs.cunit)),
                            "crpix": list(map(float, w.wcs.crpix)),
                            "crval": list(map(float, w.wcs.crval)),
                            "center_pixel_zero_based": list(pix),
                            "center_icrs_deg": [float(sky.ra.deg), float(sky.dec.deg)],
                        }
                except (ValueError, RuntimeError) as exc:
                    wc = {"warning": type(exc).__name__}
                finite = int(np.count_nonzero(np.isfinite(data)))
                cs = bool(hdr.get("CHECKSUM"))
                ds = bool(hdr.get("DATASUM"))
                images.append(
                    {
                        "hdu_index": ix,
                        "shape": list(shape),
                        "bitpix": hdr.get("BITPIX"),
                        "dtype": str(data.dtype),
                        "finite_pixel_count": finite,
                        "total_pixel_count": int(data.size),
                        "header": {
                            k: hdr.get(k)
                            for k in (
                                "DATE-OBS",
                                "MJD-OBS",
                                "JD",
                                "OBSJD",
                                "OBSMJD",
                                "SHUTOPEN",
                                "EXPTIME",
                                "FILTER",
                                "BUNIT",
                                "FIELD",
                                "CCDID",
                                "QID",
                            )
                        },
                        "wcs": wc,
                        "fits_checksum": {
                            "checksum_present": cs,
                            "checksum_valid": hdu.verify_checksum() if cs else None,
                            "datasum_present": ds,
                            "datasum_valid": hdu.verify_datasum() if ds else None,
                        },
                    }
                )
            if not images:
                raise ValueError("no 2D image HDU")
            h = hdus[images[0]["hdu_index"]].header
            timestamps = []
            for key in TIME_KEYS:
                val = h.get(key)
                if val is None:
                    continue
                try:
                    if key in ("OBSJD", "JD"):
                        t = Time(float(val), format="jd", scale="utc")
                    elif key in ("OBSMJD", "MJD-OBS"):
                        t = Time(float(val), format="mjd", scale="utc")
                    else:
                        t = Time(
                            datetime.fromisoformat(str(val)).replace(tzinfo=UTC),
                            scale="utc",
                        )
                    timestamps.append(
                        {
                            "raw_keyword": key,
                            "raw_value": val,
                            "source_keyword": key,
                            "source_type": "fits_header",
                            "interpretation": "exposure_start",
                            "normalized_utc": t.to_datetime(timezone=UTC)
                            .isoformat()
                            .replace("+00:00", "Z"),
                            "normalized_jd_utc": float(t.jd),
                            "warning": None,
                        }
                    )
                except (ValueError, TypeError, OverflowError) as exc:
                    timestamps.append(
                        {
                            "raw_keyword": key,
                            "raw_value": val,
                            "source_keyword": key,
                            "source_type": "fits_header",
                            "interpretation": "ambiguous",
                            "normalized_utc": None,
                            "normalized_jd_utc": None,
                            "warning": type(exc).__name__,
                        }
                    )
            if archive_row:
                for key, fmt in (("obsdate", "fits"), ("obsjd", "jd")):
                    if archive_row.get(key):
                        t = (
                            Time(float(archive_row[key]), format="jd", scale="utc")
                            if fmt == "jd"
                            else Time(
                                datetime.fromisoformat(
                                    archive_row[key].replace(" ", "T").replace("+00", "+00:00")
                                ),
                                scale="utc",
                            )
                        )
                        timestamps.append(
                            {
                                "raw_keyword": key,
                                "raw_value": archive_row[key],
                                "source_keyword": key,
                                "source_type": "irsa_metadata",
                                "interpretation": "exposure_start",
                                "normalized_utc": t.to_datetime(timezone=UTC)
                                .isoformat()
                                .replace("+00:00", "Z"),
                                "normalized_jd_utc": float(t.jd),
                                "warning": None,
                            }
                        )
            warnings = []
            if not timestamps:
                warnings.append("observation_time_unavailable")
            if images[0]["wcs"] is None:
                warnings.append("celestial_wcs_unavailable")
            return {
                "selected_image": images[0],
                "additional_image_hdus": images[1:],
                "timestamps": timestamps,
                "warnings": warnings,
            }
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid FITS: {type(exc).__name__}") from exc
