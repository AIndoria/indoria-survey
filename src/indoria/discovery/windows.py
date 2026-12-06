"""Window loading: observation set -> prepared exposures (no truth involved)."""

from __future__ import annotations

import json
from pathlib import Path

from indoria.images.preparation import prepare_exposure


def load_prepared_window(root: Path, observation_set_path: Path):
    obs = json.loads(Path(observation_set_path).read_text())
    return [
        prepare_exposure(
            root / ex["science"]["path"], root / ex["mask"]["path"], ex["row"],
            exposure_id=ex["exposure_id"],
        )
        for ex in obs["exposures"]
    ]


FOOTPRINT_INSET_PX = 20  # frozen: object must be >= 20 px inside the quadrant to count as an appearance
CONE_RULE_ID = "indoria-per-exposure-footprint-cone-v1"
MAX_FOOTPRINT_RADIUS_DEG = 1.5  # a ZTF quadrant has a half-diagonal near 0.62 deg; anything larger means a broken WCS
_ROUND_TRIP_TOLERANCE_PX = 0.5


class FootprintCoverageError(ValueError):
    """No cone can be guaranteed to cover this exposure's footprint: its truth query must not be certified."""


def _boundary(shape) -> tuple:
    """Every pixel-edge position along the outer boundary of the FULL image (a superset of the inset eligible area)."""
    import numpy as np

    ny, nx = shape
    xs, ys = np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5
    x = np.concatenate([xs, xs, np.full(ys.size, -0.5), np.full(ys.size, nx - 0.5)])
    y = np.concatenate([np.full(xs.size, -0.5), np.full(xs.size, ny - 0.5), ys, ys])
    return x, y


def _boundary_separation_deg(wcs, shape, centre) -> float:
    """Largest separation of the image boundary from ``centre``; raises if the WCS cannot be trusted there."""
    import numpy as np
    from astropy.coordinates import SkyCoord

    x, y = _boundary(shape)
    try:
        ra, dec = (np.asarray(v, float) for v in wcs.pixel_to_world_values(x, y))
        if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
            raise FootprintCoverageError("the WCS maps part of the image boundary to a non-finite position")
        bx, by = (np.asarray(v, float) for v in wcs.world_to_pixel_values(ra, dec))
    except FootprintCoverageError:
        raise
    except Exception as exc:  # astropy convergence and distortion failures
        raise FootprintCoverageError(f"the WCS cannot be evaluated on the image boundary: {type(exc).__name__}: {exc}"[:300]) from exc
    miss = np.hypot(bx - x, by - y)
    if not np.all(np.isfinite(miss)) or float(miss.max()) > _ROUND_TRIP_TOLERANCE_PX:
        raise FootprintCoverageError("the WCS is not invertible on the image boundary (pixel -> sky -> pixel round trip)")
    return float(SkyCoord(centre[0], centre[1], unit="deg").separation(SkyCoord(ra, dec, unit="deg")).deg.max())


def footprint_cone(wcs, shape) -> dict:
    """Cone (centre of this exposure's own footprint, radius to its farthest boundary position) from the WCS alone."""
    ny, nx = shape
    try:
        ra, dec = (float(v) for v in wcs.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0))
    except Exception as exc:
        raise FootprintCoverageError(f"the WCS cannot locate the image centre: {type(exc).__name__}: {exc}"[:300]) from exc
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise FootprintCoverageError("the WCS places the image centre outside the sphere")
    radius = _boundary_separation_deg(wcs, shape, (ra, dec))
    if not 0 < radius <= MAX_FOOTPRINT_RADIUS_DEG:
        raise FootprintCoverageError(f"footprint radius {radius:.4f} deg is outside (0, {MAX_FOOTPRINT_RADIUS_DEG}]")
    return {"rule": CONE_RULE_ID, "center": [ra, dec], "radius_deg": radius}


def verify_cone(cone, wcs, shape) -> dict:
    """The sealed cone, if it demonstrably covers this WCS footprint; otherwise ``FootprintCoverageError``."""
    try:
        if cone.get("rule") != CONE_RULE_ID:
            raise FootprintCoverageError(str(cone.get("error") or "no sealed per-exposure cone"))
        centre, radius = (float(cone["center"][0]), float(cone["center"][1])), float(cone["radius_deg"])
    except FootprintCoverageError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise FootprintCoverageError(f"malformed sealed cone: {type(exc).__name__}") from exc
    needed = _boundary_separation_deg(wcs, shape, centre)
    if not (0 < radius <= MAX_FOOTPRINT_RADIUS_DEG and needed <= radius + 1e-7):
        raise FootprintCoverageError(f"sealed cone radius {radius:.7f} deg does not cover the footprint ({needed:.7f} deg)")
    return {"rule": CONE_RULE_ID, "center": list(centre), "radius_deg": radius}


def footprint_test(wcs, shape):
    """Frozen eligibility footprint of one exposure: inside the image by at least ``FOOTPRINT_INSET_PX``."""
    def ok(ra, dec) -> bool:
        x, y = wcs.world_to_pixel_values(ra, dec)
        h, w = shape
        return bool(FOOTPRINT_INSET_PX <= x < w - FOOTPRINT_INSET_PX and FOOTPRINT_INSET_PX <= y < h - FOOTPRINT_INSET_PX)

    return ok


def sealed_exposure_geometry(wcs_header: str, shape) -> dict:
    """The truth-query cone computed from the exact WCS header text that is sealed (so execute and finalize agree)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    try:
        return footprint_cone(WCS(fits.Header.fromstring(wcs_header)), tuple(shape))
    except FootprintCoverageError as exc:  # recorded, sealed; that exposure's truth can never be certified
        return {"error": str(exc)[:300]}


def truth_geometry(prepared) -> dict:
    """Plain-data window geometry for the truth provider (WCS-derived; no candidates involved). Revision 9: every
    exposure carries its OWN cone, computed from its own WCS."""
    from astropy.time import Time

    exposures = []
    for e in sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id)):
        shape = tuple(e.image.shape)
        exposures.append({
            "exposure_id": e.exposure_id, "midpoint_tai_mjd": e.midpoint_tai_mjd,
            "midpoint_utc": Time(e.midpoint_tai_mjd, format="mjd", scale="tai").utc.isot,
            "footprint_ok": footprint_test(e.wcs, shape), "truth_cone": sealed_exposure_geometry(e.wcs.to_header_string(relax=True), shape),
        })
    return {"exposures": exposures}
