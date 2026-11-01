from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS


def inspect(path: Path) -> dict[str, object]:
    try:
        with fits.open(path, mode="readonly", memmap=True, checksum=True) as hdus:
            hdus.verify("exception")
            for i, hdu in enumerate(hdus):
                if getattr(hdu.data, "ndim", None) == 2:
                    shape = tuple(int(x) for x in hdu.data.shape)
                    hdr = hdu.header
                    result = {
                        "hdu_index": i,
                        "shape": shape,
                        "dtype": str(hdu.data.dtype),
                        "bitpix": hdr.get("BITPIX"),
                        "date_obs": hdr.get("DATE-OBS"),
                        "mjd_obs": hdr.get("MJD-OBS"),
                        "jd": hdr.get("JD"),
                        "exptime": hdr.get("EXPTIME"),
                        "filter": hdr.get("FILTER"),
                        "bunit": hdr.get("BUNIT"),
                        "wcs_available": False,
                        "center_icrs_deg": None,
                    }
                    try:
                        w = WCS(hdr).celestial
                        if w.has_celestial:
                            center = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
                            sky = w.pixel_to_world(*center)
                            result["wcs_available"] = True
                            result["center_icrs_deg"] = [float(sky.ra.deg), float(sky.dec.deg)]
                    except (ValueError, RuntimeError) as exc:
                        result["wcs_warning"] = type(exc).__name__
                    result["warnings"] = [
                        k for k in ("date_obs", "mjd_obs", "jd") if result[k] is None
                    ]
                    return result
    except Exception as exc:
        raise ValueError(f"invalid FITS: {type(exc).__name__}") from exc
    raise ValueError("no 2D image HDU")
