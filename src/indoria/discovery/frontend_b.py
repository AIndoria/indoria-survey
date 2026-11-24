"""Arm B: ZTF archive difference products (public ``scimrefdiffimg.fits.fz``).

Verified contract (ZTF Science Data System Explanatory Supplement, section 6.6/7.2/13.4 notes, and a
development product):
* product name: the science file stem with suffix ``scimrefdiffimg.fits.fz`` in the same IBE
  directory (``.../products/sci/YYYY/MMDD/fracday/ztf_<filefracday>_<field:06d>_<filter>_c<ccd:02d>_<imgtype>_q<q>_...``);
* pixels: ZOGY "science minus reference" difference, noise-rescaled, ZP propagated, on the science
  pixel grid and WCS (identical WCS and MAGZP were confirmed on a development product);
* bad pixels (science mask bits 0,2,3,5,8,9,10,12, spatially expanded by PSF matching) are NaN;
* the ``STATUS`` header keyword is 1 for a usable difference image, 0 for a rejected one;
* a difference image exists only if a reference existed when the exposure was processed.
Availability is a benchmark attribute: a missing or STATUS=0 product is never silently replaced by
Arm A's output. The extraction/linking stack is the Arm A stack applied to the archive difference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from indoria.discovery import frontend_a as fa
from indoria.discovery import linker
from indoria.discovery.config import FROZEN, FrozenBenchmarkConfig
from indoria.discovery.differencing import background_subtract, dipole_filter
from indoria.discovery.extraction import ExtractionAccounting, extract_difference_detections, renumber
from indoria.discovery.tiling import coverage_report, plan_tiles

DIFF_SUFFIX = "scimrefdiffimg.fits.fz"


def difference_url(science_url: str) -> str:
    if not science_url.endswith("sciimg.fits"):
        raise ValueError("expected a science-image URL ending in sciimg.fits")
    return science_url[: -len("sciimg.fits")] + DIFF_SUFFIX


@dataclass(frozen=True)
class DiffProduct:
    exposure_id: str
    path: Path | None
    available: bool
    reason: str  # "ok", "missing", "status_0", "shape_mismatch", ...


def load_difference(path: Path, expected_shape: tuple[int, int]) -> tuple[np.ndarray | None, str, dict]:
    with fits.open(path, memmap=False) as hdus:
        hdu = next(h for h in hdus if h.data is not None and np.ndim(h.data) == 2)
        header = hdu.header
        data = np.asarray(hdu.data, dtype=np.float64)
    meta = {"status": header.get("STATUS"), "magzp": header.get("MAGZP"), "seeing": header.get("SEEING")}
    if data.shape != expected_shape:
        return None, "shape_mismatch", meta
    if meta["status"] is None or int(meta["status"]) != 1:
        return None, "status_not_1", meta
    return data, "ok", meta


def run_arm_b(prepared, diff_paths: dict[str, Path], cfg: FrozenBenchmarkConfig = FROZEN, *, link: bool = True):
    """``prepared``: the same prepared science/mask exposures used by Arm A (grid, WCS, mask, times)."""
    t_start = time.monotonic()
    prepared = sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    sha = cfg.sha256()
    products, diffs = {}, {}
    for e in prepared:
        path = diff_paths.get(e.exposure_id)
        if path is None or not Path(path).exists():
            products[e.exposure_id] = DiffProduct(e.exposure_id, None, False, "missing")
            continue
        data, reason, meta = load_difference(Path(path), e.image.shape)
        products[e.exposure_id] = DiffProduct(e.exposure_id, Path(path), data is not None, reason)
        if data is not None:
            diffs[e.exposure_id] = data
    usable = [e for e in prepared if e.exposure_id in diffs]
    if len(usable) < 4:
        return {"arm": "B", "available": False, "products": {k: v.reason for k, v in products.items()},
                "usable_exposures": len(usable)}
    ref = usable[0]
    ny, nx = ref.image.shape
    tiles = plan_tiles(ny, nx, cfg.tiling)
    coverage = coverage_report(ny, nx, tiles)
    per_exposure = {e.exposure_id: [] for e in usable}
    accounting = {e.exposure_id: ExtractionAccounting() for e in usable}
    tile_log = []
    for e in usable:
        diff = diffs[e.exposure_id]
        bad = e.mask.astype(bool) | ~np.isfinite(diff)  # archive NaNs plus the science mask policy
        clean = np.where(bad, 0.0, diff)
        proxy = np.where(bad, 0.0, background_subtract(e.image, e.mask.astype(bool), cfg.registration))
        for tile in tiles:
            ox0, ox1, oy0, oy1 = tile.outer
            acct = ExtractionAccounting()
            found = extract_difference_detections(
                clean[oy0:oy1, ox0:ox1], bad[oy0:oy1, ox0:ox1], e.wcs, exposure_id=e.exposure_id,
                time_tai_mjd=e.midpoint_tai_mjd, seeing_fwhm_px=e.seeing_fwhm_px, registration_scatter_arcsec=0.2,
                exposure_seconds=e.exposure_seconds, time_source=e.quality["source_time_keyword"],
                config_sha256=sha, cfg=cfg.extraction, origin_xy=(ox0, oy0), accounting=acct,
            )
            # No reference image exists here: the static-star residual test uses the background-subtracted
            # science image as the reference-brightness proxy (science = reference + difference).
            found = dipole_filter(found, clean[oy0:oy1, ox0:ox1], proxy[oy0:oy1, ox0:ox1], cfg.dipole, (ox0, oy0))
            owned = [d for d in found if tile.owns(d.x, d.y)]
            per_exposure[e.exposure_id].extend(owned)
            tot = accounting[e.exposure_id]
            tot.sep_objects += acct.sep_objects
            tot.invalid_rms_masked_pixels += acct.invalid_rms_masked_pixels
            tot.invalid_rms_masked_pixels += acct.invalid_rms_masked_pixels
            for k, v in acct.dropped.items():
                tot.dropped[k] = tot.dropped.get(k, 0) + v
            tile_log.append({"exposure": e.exposure_id, "tile": tile.name, "owned": len(owned)})
    detections = []
    for e in usable:
        owned = renumber(per_exposure[e.exposure_id], e.exposure_id, sha)
        tot = accounting[e.exposure_id]
        tot.detections = len(owned)
        tot.eligible = sum(d.eligible for d in owned)
        tot.reasons = {}
        for d in owned:
            for r in d.quality_reasons:
                tot.reasons[r] = tot.reasons.get(r, 0) + 1
        detections.extend(owned)
    from dataclasses import replace

    stat_ids, groups, _ = linker.suppress_stationary(detections)
    link_input = [
        replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
        if d.detection_id in stat_ids else d
        for d in detections
    ]
    result = None
    timings = {}
    if link:
        lk = cfg.linking
        t0 = time.monotonic()
        result = linker.bounded_link_result(
            link_input, min_speed=lk.min_speed_arcsec_min, max_speed=lk.max_speed_arcsec_min,
            max_chi2_reduced=lk.max_reduced_chi2, max_hypotheses=lk.active_hypotheses, max_seed_pairs=lk.seed_pairs,
            max_final_hypotheses=lk.final_hypotheses, deadline_seconds=lk.linker_seconds,
        )
        timings["link"] = time.monotonic() - t0
    timings["total"] = time.monotonic() - t_start
    return fa.ArmAResult(
        "B", detections, stat_ids, len(groups), link_input, result, [], tile_log, coverage,
        {k: {"sep_objects": v.sep_objects, "detections": v.detections, "eligible": v.eligible, "dropped": v.dropped,
             "reasons": v.reasons, "invalid_rms_masked_pixels": v.invalid_rms_masked_pixels} for k, v in accounting.items()},
        timings, fa._peak_rss(), sha, [e.exposure_id for e in usable],
    )
