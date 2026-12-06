"""Deterministic synthetic ZTF-like windows for the discovery benchmark tests (no real data)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.wcs import WCS

SCALE_ARCSEC = 1.012


@dataclass
class FakeExposure:
    exposure_id: str
    image: np.ndarray
    mask: np.ndarray
    wcs: WCS
    midpoint_tai_mjd: float
    exposure_seconds: float
    seeing_fwhm_px: float
    quality: dict


def make_wcs(shape, crval=(150.0, 20.0), offset_arcsec=(0.0, 0.0)) -> WCS:
    ny, nx = shape
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [nx / 2 + 0.5, ny / 2 + 0.5]
    w.wcs.cdelt = [-SCALE_ARCSEC / 3600.0, SCALE_ARCSEC / 3600.0]
    w.wcs.crval = [crval[0] + offset_arcsec[0] / 3600.0, crval[1] + offset_arcsec[1] / 3600.0]
    return w


def render(shape, sources, rng, *, background=200.0, noise=8.0, sigma=1.1, transparency=1.0):
    ny, nx = shape
    img = background + rng.normal(0.0, noise, size=shape)
    for x, y, flux in sources:
        r = int(np.ceil(5 * sigma))
        x0, x1 = max(0, int(x) - r), min(nx, int(x) + r + 2)
        y0, y1 = max(0, int(y) - r), min(ny, int(y) + r + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += (
            transparency * flux / (2 * np.pi * sigma**2)
            * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        )
    return img


def make_window(
    *, shape=(1600, 1792), n_stars=120, movers=(), seed=7, minutes=(0, 8, 16, 24, 32),
    flicker=False, extra_static=(), star_jitter_px=(), bulk_shift_arcsec=(),
):
    """Five exposures (revision 9) by default. ``movers``: iterable of (x0, y0, vx_px_per_min, vy_px_per_min, flux)."""
    rng = np.random.default_rng(seed)
    stars = [
        (rng.uniform(20, shape[1] - 20), rng.uniform(20, shape[0] - 20), rng.uniform(3000, 30000))
        for _ in range(n_stars)
    ]
    stars += list(extra_static)
    exposures = []
    rng_j = np.random.default_rng(seed + 1000)
    for k, t in enumerate(minutes):
        shift = (0.15 * k, -0.1 * k)  # sub-pixel registration offsets, in arcsec
        misreg = bulk_shift_arcsec[k] / SCALE_ARCSEC if k < len(bulk_shift_arcsec) else 0.0  # sources move, WCS does not
        wcs = make_wcs(shape, offset_arcsec=shift)
        px_shift = (-shift[0] / SCALE_ARCSEC * -1.0, shift[1] / SCALE_ARCSEC)
        sources = []
        for x, y, f in stars:
            ff = f * (1.0 + 0.15 * rng.uniform(-1, 1)) if flicker else f
            jx, jy = (rng_j.normal(0, star_jitter_px[k], 2) if k < len(star_jitter_px) and star_jitter_px[k] else (0.0, 0.0))
            sources.append((x + px_shift[0] + jx + misreg, y - px_shift[1] + jy, ff))
        for x0, y0, vx, vy, flux in movers:
            sources.append((x0 + vx * t + px_shift[0], y0 + vy * t - px_shift[1], flux))
        transparency = [1.0, 1.02, 0.97, 1.01, 0.99, 1.03][k % 6]
        image = render(shape, sources, rng, transparency=transparency)
        exposures.append(
            FakeExposure(
                f"{1000 + k}", image, np.zeros(shape, bool), wcs, 61000.0 + t / 1440.0, 30.0, 2.6,
                {"source_time_keyword": "TEST"},
            )
        )
    return exposures, stars


def write_fits_products(directory, exposures, *, field=100, ccdid=7, qid=1):
    """Write ZTF-like science/mask/difference FITS for synthetic exposures (offline execution fixtures)."""
    from pathlib import Path

    from astropy.io import fits
    from astropy.time import Time

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in exposures:
        t = Time(e.midpoint_tai_mjd - 15.0 / 86400.0, format="mjd", scale="tai").utc
        base = {"FIELD": field, "CCDID": ccdid, "QID": qid, "FILTER": "ZTF_r", "FILTERID": 2, "EXPTIME": 30.0,
                "OBSJD": float(t.jd), "OBSMJD": float(t.mjd), "SATURATE": 1e9}
        hdr = e.wcs.to_header()
        for k, v in base.items():
            hdr[k] = v
        frac = f"{t.datetime.strftime('%Y%m%d')}{int(round(((t.mjd % 1)) * 1e6)):06d}"[:14]
        stem = f"ztf_{frac}_{field:06d}_zr_c{ccdid:02d}_o_q{qid}"
        sci = fits.PrimaryHDU(e.image.astype(np.float32), header=hdr)
        sci.add_checksum()
        sci.writeto(directory / f"{stem}_sciimg.fits", overwrite=True)
        mask = fits.PrimaryHDU(np.zeros(e.image.shape, np.uint16), header=hdr.copy())
        mask.add_checksum()
        mask.writeto(directory / f"{stem}_mskimg.fits", overwrite=True)
        dh = e.wcs.to_header()
        dh["STATUS"] = 1
        dif = fits.PrimaryHDU((e.image - 200.0).astype(np.float32), header=dh)
        dif.writeto(directory / f"{stem}_scimrefdiffimg.fits.fz", overwrite=True)
        rows.append({"pid": str(100000 + len(rows)), "expid": e.exposure_id, "field": str(field), "ccdid": str(ccdid), "qid": str(qid),
                     "filtercode": "zr", "imgtypecode": "o", "infobits": "0", "seeing": "2.6", "maglimit": "20.5",
                     "obsjd": f"{t.jd:.7f}", "obsdate": t.iso[:19] + "+00", "ra": "150.0", "dec": "20.0", "filefracday": frac})
    return rows


def seal_empty_adjudication(out, freeze_path, **kw):
    """Seal an explicit empty pre-truth adjudication record (finalize reads P2 labels only from a sealed record)."""
    from indoria.discovery import adjudication

    if (out / adjudication.RECORD_PATH).exists():
        return None
    return adjudication.seal_adjudication(out, {}, freeze_path=freeze_path, **kw)


def votable(rows, *, statuses=("OK",), columns=None, message=""):
    """A synthetic IRSA-style TAP VOTable result. ``rows``: dicts (or comma-separated strings) in ``metadata.COLUMNS`` order."""
    from xml.sax.saxutils import escape

    from indoria.discovery import metadata

    columns = list(columns or metadata.COLUMNS)
    cells = [r.split(",") if isinstance(r, str) else [r[c] for c in columns] for r in rows]
    infos = "".join(f'<INFO name="QUERY_STATUS" value="{v}">{escape(message)}</INFO>' for v in statuses)
    fields = "".join(f'<FIELD name="{c}" datatype="char" arraysize="*"/>' for c in columns)
    data = "".join("<TR>" + "".join(f"<TD>{escape(str(v))}</TD>" for v in row) + "</TR>" for row in cells)
    return ('<?xml version="1.0" encoding="utf-8"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            f'<RESOURCE type="results">{infos}<TABLE>{fields}<DATA><TABLEDATA>{data}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>').encode()
