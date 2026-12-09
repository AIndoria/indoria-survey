"""Arm A: local leave-one-out differencing front end over a complete quadrant.

Input is the prepared same-window science/mask exposures (five in the revision-9 benchmark; at least four). No truth, catalog or candidate
outcome enters this module. Output is the sealed detection table and tracklet list.
"""

from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field, replace

import numpy as np

from indoria.discovery import linker
from indoria.discovery.config import FROZEN, FrozenBenchmarkConfig
from indoria.discovery.differencing import (
    background_subtract,
    dipole_filter,
    estimate_scales,
    leave_one_out,
    warp,
)
from indoria.discovery.extraction import ExtractionAccounting, enforce_detection_ceiling, extract_difference_detections, renumber
from indoria.discovery.registration import measure_registration
from indoria.discovery.tiling import Tile, coverage_report, plan_tiles
from indoria.motion.extract import Detection


@dataclass
class ArmAResult:
    arm: str
    detections: list[Detection]
    stationary_ids: set[str]
    stationary_groups: int
    link_input: list[Detection]
    link: object
    scales: list[float]
    tiles: list[dict]
    coverage: dict
    accounting: dict
    timings: dict
    peak_rss_bytes: int
    config_sha256: str
    exposures: list[str] = field(default_factory=list)
    registration: dict = field(default_factory=dict)


def _peak_rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _window_grid(tile: Tile, ref_wcs):
    ox0, ox1, oy0, oy1 = tile.outer
    xx, yy = np.meshgrid(np.arange(ox0, ox1), np.arange(oy0, oy1))
    ra, dec = ref_wcs.pixel_to_world_values(xx, yy)
    return (ox0, oy0), ra, dec


def align_window(prepared, sub_native, ref_wcs, ra, dec, origin, shape, cfg) -> tuple[list, list]:
    aligned, bads = [], []
    ox0, oy0 = origin
    for i, exp in enumerate(prepared):
        if i == 0:
            sl = (slice(oy0, oy0 + shape[0]), slice(ox0, ox0 + shape[1]))
            bad = exp.mask[sl].astype(bool) | ~np.isfinite(sub_native[i][sl])
            aligned.append(np.where(bad, np.nan, sub_native[i][sl]))
            bads.append(bad)
        else:
            xi, yi = exp.wcs.world_to_pixel_values(ra, dec)
            values, bad = warp(sub_native[i], exp.mask.astype(bool), xi, yi, cfg.registration)
            aligned.append(values)
            bads.append(bad)
    return aligned, bads


def window_scales(prepared, sub_native, reg) -> list[float]:
    """Photometric scales from a deterministic lattice over the whole reference grid (V4 rule)."""
    ref = prepared[0]
    ny, nx = ref.image.shape
    s = reg.scale_lattice_stride_px
    lx, ly = np.meshgrid(np.arange(0, nx, s), np.arange(0, ny, s))
    lra, ldec = ref.wcs.pixel_to_world_values(lx, ly)
    lat, latbad = [], []
    for i, exp in enumerate(prepared):
        if i == 0:
            bad = exp.mask.astype(bool)[::s, ::s] | ~np.isfinite(sub_native[0][::s, ::s])
            lat.append(np.where(bad, np.nan, sub_native[0][::s, ::s]))
            latbad.append(bad)
        else:
            xi, yi = exp.wcs.world_to_pixel_values(lra, ldec)
            v, b = warp(sub_native[i], exp.mask.astype(bool), xi, yi, reg)
            lat.append(v)
            latbad.append(b)
    return estimate_scales(lat, latbad, reg)


def run_arm_a(prepared, cfg: FrozenBenchmarkConfig = FROZEN, *, link: bool = True) -> ArmAResult:
    t_start = time.monotonic()
    prepared = sorted(prepared, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    if len(prepared) < 4:
        raise ValueError("a window needs at least four exposures")
    sha = cfg.sha256()
    ref = prepared[0]
    ny, nx = ref.image.shape
    reg = cfg.registration
    sub_native = [background_subtract(e.image, e.mask.astype(bool), reg) for e in prepared]
    timings = {"background_subtract": time.monotonic() - t_start}
    t0 = time.monotonic()
    registration = measure_registration(prepared, sub_native)  # typed RegistrationError fails the window
    timings["registration"] = time.monotonic() - t0

    t0 = time.monotonic()
    scales = window_scales(prepared, sub_native, reg)
    timings["scales"] = time.monotonic() - t0

    tiles = plan_tiles(ny, nx, cfg.tiling)
    coverage = coverage_report(ny, nx, tiles)
    if not coverage["complete_exactly_once"]:
        raise RuntimeError("tile cores do not partition the quadrant exactly once")
    accounting = {e.exposure_id: ExtractionAccounting() for e in prepared}
    per_exposure: dict[str, list[Detection]] = {e.exposure_id: [] for e in prepared}
    tile_log = []
    t0 = time.monotonic()
    for tile in tiles:
        t_tile = time.monotonic()
        origin, ra, dec = _window_grid(tile, ref.wcs)
        aligned, bads = align_window(prepared, sub_native, ref.wcs, ra, dec, origin, ra.shape, cfg)
        frames = leave_one_out(aligned, bads, scales, reg)
        del aligned, bads
        kept = {}
        for exp, (diff, dbad, refimg) in zip(prepared, frames, strict=True):
            acct = ExtractionAccounting()
            found = extract_difference_detections(
                diff, dbad, ref.wcs, exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=registration.effective_arcsec,
                exposure_seconds=exp.exposure_seconds, time_source=exp.quality["source_time_keyword"],
                config_sha256=sha, cfg=cfg.extraction, origin_xy=origin, accounting=acct,
            )
            found = dipole_filter(found, diff, refimg, cfg.dipole, origin)
            owned = [d for d in found if tile.owns(d.x, d.y)]
            per_exposure[exp.exposure_id].extend(owned)
            kept[exp.exposure_id] = {"extracted": len(found), "owned": len(owned)}
            total = accounting[exp.exposure_id]
            total.sep_objects += acct.sep_objects
            total.invalid_rms_masked_pixels += acct.invalid_rms_masked_pixels
            for key, value in acct.dropped.items():
                total.dropped[key] = total.dropped.get(key, 0) + value
        tile_log.append({"tile": tile.name, "core": tile.core, "outer": tile.outer, "per_exposure": kept,
                         "seconds": round(time.monotonic() - t_tile, 2), "peak_rss_bytes": _peak_rss()})
        del frames
    timings["tiles"] = time.monotonic() - t0
    detections: list[Detection] = []
    for exp in prepared:
        owned = renumber(per_exposure[exp.exposure_id], exp.exposure_id, sha)
        enforce_detection_ceiling(len(owned), exp.exposure_id, cfg.tiling.max_detections_per_exposure)
        total = accounting[exp.exposure_id]
        total.detections = len(owned)
        total.eligible = sum(d.eligible for d in owned)
        total.reasons = {}
        for d in owned:
            for reason in d.quality_reasons:
                total.reasons[reason] = total.reasons.get(reason, 0) + 1
        detections.extend(owned)

    t0 = time.monotonic()
    stat_ids, groups, _ = linker.suppress_stationary(detections)  # V4: all rows, no eligibility gate
    link_input = [
        replace(d, eligible=False, quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})))
        if d.detection_id in stat_ids else d
        for d in detections
    ]
    timings["stationary"] = time.monotonic() - t0
    result = None
    if link:
        t0 = time.monotonic()
        lk = cfg.linking
        result = linker.bounded_link_result(
            link_input, min_speed=lk.min_speed_arcsec_min, max_speed=lk.max_speed_arcsec_min,
            max_chi2_reduced=lk.max_reduced_chi2, max_hypotheses=lk.active_hypotheses,
            max_seed_pairs=lk.seed_pairs, max_final_hypotheses=lk.final_hypotheses,
            deadline_seconds=lk.linker_seconds,
        )
        timings["link"] = time.monotonic() - t0
    timings["total"] = time.monotonic() - t_start
    return ArmAResult(
        "A", detections, stat_ids, len(groups), link_input, result, scales, tile_log, coverage,
        {k: {"sep_objects": v.sep_objects, "detections": v.detections, "eligible": v.eligible,
             "dropped": v.dropped, "reasons": v.reasons, "invalid_rms_masked_pixels": v.invalid_rms_masked_pixels} for k, v in accounting.items()},
        timings, _peak_rss(), sha, [e.exposure_id for e in prepared],
        {"scatter_arcsec": registration.scatter_arcsec, "effective_arcsec": registration.effective_arcsec,
         "per_exposure": registration.per_exposure},
    )
