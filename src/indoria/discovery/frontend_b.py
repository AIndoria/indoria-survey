"""Arm B: ZTF archive difference products (public ``scimrefdiffimg.fits.fz``).

Verified contract (ZTF Science Data System Explanatory Supplement, section 6.6/7.2/13.4 notes, and a
development product):
* product name: the science file stem with suffix ``scimrefdiffimg.fits.fz`` in the same IBE
  directory (``.../products/sci/YYYY/MMDD/fracday/ztf_<filefracday>_<field:06d>_<filter>_c<ccd:02d>_<imgtype>_q<q>_...``);
* pixels: ZOGY "science minus reference" difference, noise-rescaled, on the science pixel grid. The
  difference product's own WCS is verified, per exposure, to match the science WCS within a frozen
  tolerance before the science WCS is used; a mismatch makes that product unavailable (typed
  ``wcs_incompatible``). MAGZP equality is not part of the contract (the pipeline does not use it);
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
from indoria.discovery.config import ArmBConfig
from indoria.discovery.differencing import background_subtract, dipole_filter
from indoria.discovery.registration import measure_registration
from indoria.discovery.extraction import ExtractionAccounting, enforce_detection_ceiling, extract_difference_detections, renumber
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
    reason: str  # "ok", "missing", "status_not_1", "shape_mismatch", "wcs_incompatible", "invalid_product", ...


def wcs_compatible(header, science_wcs, shape: tuple[int, int], arm: ArmBConfig = ArmBConfig()) -> tuple[bool, float | None]:
    """Maximum on-sky disagreement (arcsec) between the product WCS and the science WCS on a lattice."""
    from astropy.wcs import WCS

    try:
        product = WCS(header)
        if not product.has_celestial:
            return False, None
        ny, nx = shape
        n = arm.wcs_check_lattice
        xs, ys = np.meshgrid(np.linspace(0, nx - 1, n), np.linspace(0, ny - 1, n))
        a = np.array(product.pixel_to_world_values(xs.ravel(), ys.ravel()))
        b = np.array(science_wcs.pixel_to_world_values(xs.ravel(), ys.ravel()))
        d_ra = ((a[0] - b[0] + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(b[1]))
        sep = float(np.max(np.hypot(d_ra, a[1] - b[1])) * 3600.0)
    except Exception:  # an unreadable WCS is an incompatible product, never a crash
        return False, None
    return bool(np.isfinite(sep) and sep <= arm.wcs_tolerance_arcsec), sep


def _error(exc: BaseException) -> dict:
    return {"error_type": type(exc).__name__, "error": str(exc)[:200]}


def _diagnostic_card(header, key: str):
    """A diagnostic header value that is not part of the product contract: unreadable or exotic values never reject."""
    try:
        value = header.get(key)
    except Exception:
        return None
    return value if value is None or isinstance(value, (bool, int, float, str)) else repr(value)


def _status_value(raw) -> int:
    """Integer value of a present STATUS card; raises for a logical, non-integral, non-finite or non-numeric one."""
    if isinstance(raw, bool):
        raise ValueError("STATUS is a logical value")
    value = int(raw)  # TypeError (undefined card), ValueError (text, NaN), OverflowError (infinity)
    if not isinstance(raw, str) and value != raw:
        raise ValueError(f"STATUS is not an integer: {raw!r}")
    return value


def load_difference(path: Path, expected_shape: tuple[int, int], science_wcs=None,
                    arm: ArmBConfig = ArmBConfig()) -> tuple[np.ndarray | None, str, dict]:
    """(pixels, "ok", meta) or (None, reason, meta). A product that cannot be read or understood is ``invalid_product``;
    nothing about its content raises (``MemoryError`` is a host condition, not a product property, and propagates)."""
    # Untrusted archive bytes parsed by third-party code: malformed input surfaces as OSError, ValueError, TypeError,
    # StopIteration (no 2-D image HDU), KeyError, AttributeError, IndexError, RuntimeError, EOFError, zlib.error,
    # astropy VerifyError, compression-codec errors, ... so the whole read is classified rather than an exception list.
    try:
        with fits.open(path, memmap=False) as hdus:
            hdu = next(h for h in hdus if h.data is not None and np.ndim(h.data) == 2)
            header = hdu.header.copy()
            data = np.asarray(hdu.data, dtype=np.float64)
    except MemoryError:
        raise
    except Exception as exc:
        return None, "invalid_product", _error(exc)
    meta = {k.lower(): _diagnostic_card(header, k) for k in ("STATUS", "MAGZP", "SEEING")}
    if data.shape != expected_shape:
        return None, "shape_mismatch", meta
    try:
        raw = header.get("STATUS")
        status = None if raw is None else _status_value(raw)
    except Exception as exc:  # an unparsable card or an unusable value
        return None, "invalid_product", {**meta, **_error(exc)}
    if status is None or status != arm.required_status:
        return None, "status_not_1", meta
    if science_wcs is not None:
        ok, sep = wcs_compatible(header, science_wcs, expected_shape, arm)
        meta["wcs_max_disagreement_arcsec"] = sep
        if not ok:
            return None, "wcs_incompatible", meta
    return data, "ok", meta


def run_arm_b(prepared, diff_paths: dict[str, Path], cfg: FrozenBenchmarkConfig = FROZEN, *, link: bool = True,
              diff_reasons: dict[str, str] | None = None):
    """``prepared``: the same prepared science/mask exposures used by Arm A (grid, WCS, mask, times).
    ``diff_reasons``: acquisition reason for every exposure without a difference product (``missing``,
    ``archive_unavailable``, ``invalid_product``); absent entries default to ``missing``."""
    t_start = time.monotonic()
    prepared = sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    sha = cfg.sha256()
    products, diffs = {}, {}
    for e in prepared:
        path = diff_paths.get(e.exposure_id)
        if path is None or not Path(path).exists():
            products[e.exposure_id] = DiffProduct(e.exposure_id, None, False, (diff_reasons or {}).get(e.exposure_id, "missing"))
            continue
        data, reason, meta = load_difference(Path(path), e.image.shape, e.wcs, cfg.arm_b)
        products[e.exposure_id] = DiffProduct(e.exposure_id, Path(path), data is not None, reason)
        if data is not None:
            diffs[e.exposure_id] = data
    usable = [e for e in prepared if e.exposure_id in diffs]
    if len(usable) < cfg.arm_b.min_usable_products:
        return {"arm": "B", "status": "ARM_B_UNAVAILABLE", "available": False,
                "products": {k: v.reason for k, v in products.items()}, "usable_exposures": len(usable),
                "usable_exposure_ids": [], "min_usable_products": cfg.arm_b.min_usable_products}
    ref = usable[0]
    ny, nx = ref.image.shape
    sub_native = {e.exposure_id: background_subtract(e.image, e.mask.astype(bool), cfg.registration) for e in usable}
    registration = measure_registration(usable, [sub_native[e.exposure_id] for e in usable])
    tiles = plan_tiles(ny, nx, cfg.tiling)
    coverage = coverage_report(ny, nx, tiles)
    per_exposure = {e.exposure_id: [] for e in usable}
    accounting = {e.exposure_id: ExtractionAccounting() for e in usable}
    tile_log = []
    for e in usable:
        diff = diffs[e.exposure_id]
        bad = e.mask.astype(bool) | ~np.isfinite(diff)  # archive NaNs plus the science mask policy
        clean = np.where(bad, 0.0, diff)
        proxy = np.where(bad, 0.0, sub_native[e.exposure_id])  # frozen Arm-B reference proxy
        for tile in tiles:
            ox0, ox1, oy0, oy1 = tile.outer
            acct = ExtractionAccounting()
            found = extract_difference_detections(
                clean[oy0:oy1, ox0:ox1], bad[oy0:oy1, ox0:ox1], e.wcs, exposure_id=e.exposure_id,
                time_tai_mjd=e.midpoint_tai_mjd, seeing_fwhm_px=e.seeing_fwhm_px, registration_scatter_arcsec=registration.effective_arcsec,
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
            for k, v in acct.dropped.items():
                tot.dropped[k] = tot.dropped.get(k, 0) + v
            tile_log.append({"exposure": e.exposure_id, "tile": tile.name, "owned": len(owned)})
    detections = []
    for e in usable:
        owned = renumber(per_exposure[e.exposure_id], e.exposure_id, sha)
        enforce_detection_ceiling(len(owned), e.exposure_id, cfg.tiling.max_detections_per_exposure)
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
        {"scatter_arcsec": registration.scatter_arcsec, "effective_arcsec": registration.effective_arcsec,
         "per_exposure": registration.per_exposure},
    )
