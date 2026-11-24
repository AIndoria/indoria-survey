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


def truth_geometry(prepared) -> dict:
    """Plain-data window geometry for the truth provider (WCS-derived; no candidates involved)."""
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    prepared = sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    ref = prepared[0]
    ny, nx = ref.image.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    centre = ref.wcs.pixel_to_world_values(cx, cy)
    corners = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], float)
    cra, cdec = ref.wcs.pixel_to_world_values(corners[:, 0], corners[:, 1])
    c0 = SkyCoord(float(centre[0]), float(centre[1]), unit="deg")
    radius = float(c0.separation(SkyCoord(cra, cdec, unit="deg")).deg.max())
    exposures = []
    for e in prepared:
        def ok(ra, dec, e=e):
            x, y = e.wcs.world_to_pixel_values(ra, dec)
            h, w = e.image.shape
            return bool(FOOTPRINT_INSET_PX <= x < w - FOOTPRINT_INSET_PX and FOOTPRINT_INSET_PX <= y < h - FOOTPRINT_INSET_PX)
        exposures.append({
            "exposure_id": e.exposure_id, "midpoint_tai_mjd": e.midpoint_tai_mjd,
            "midpoint_utc": Time(e.midpoint_tai_mjd, format="mjd", scale="tai").utc.isot, "footprint_ok": ok,
        })
    return {"center": (float(centre[0]), float(centre[1])), "radius_deg": radius, "exposures": exposures}
