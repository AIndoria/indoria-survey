"""Reviewer-authorized, truth-only Phase 03 retained-domain diagnostic.

This module never prepares masks or runs image detection/linking. It uses the
accepted Phase 02 crop transform only to test public ephemerides against the
fixed blind ROI, and it writes a separate one-shot diagnostic record.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.archive.observation_sets import _night, iter_ordered_windows, observation_identity
from indoria.benchmark.config import load_config as load_benchmark_config
from indoria.benchmark.truth import (
    HORIZONS_URL,
    SKYBOT_URL,
    horizons_params,
    load_i41_observatory_source,
    parse_horizons_ephemeris,
    parse_skybot,
    skybot_params,
    verify_horizons_observer,
)
from indoria.benchmark.truth_client import TruthClient
from indoria.config import load_config as load_phase00_config
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.images.fits import inspect as inspect_fits
from indoria.images.preparation import _timestamp_consistency
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PLAN_SHA256 = "a8302a492b78c86a7ad13710696e98cebf8c1dc85ef8115ba18ae1b9930f2fea"
PLAN_COMMIT = "e0dc75e847cefa80c9cf9e1145e8cff86bbe5f05"
ACCEPTED_CODE_BASE = "8b63982e9a7e7967dd29da46560b3b1341b047f9"
PREFLIGHT_PLAN_SHA256 = "1da52f3c9d27a988face36817ee20c1e8d270082a6b36773b0d7f4599ee65123"
PREFLIGHT_PLAN_COMMIT = "5d332b2a7415742b02969c872784aceacd8f5f69"
PREFLIGHT_CODE_BASE = "4351ee96557b9425eeaf9e98a8ff5dda2d04d4e5"
CENSUS_SHA256 = "24e528655e6742eb72c5c3a0bdc56c2c43eb8f38198c6d0e5a4d225f47744978"
CENSUS_PLAN_SHA256 = "1ac5a2dbeed7f6b2fdd169b186c943fa1bb7d4679cad216c187e806e2aa0028a"
DIAGNOSTIC_DIRECTORY = Path("runs/phase03/retained-domain-diagnostic")
PREFLIGHT_CORRECTION_DIRECTORY = Path(
    "runs/phase03/retained-domain-diagnostic-preflight-correction-01"
)
RETRY_DIRECTORY = Path("runs/phase03/skybot-204-retry-01")
HISTORICAL_DIAGNOSTIC_DIRECTORY = PREFLIGHT_CORRECTION_DIRECTORY / "diagnostic.json"
HISTORICAL_DIAGNOSTIC_SHA256 = "b6cb19c233fcc259dc3b7a5c46c3feacd1e2b1c75873aea2f081cf99fea47d4d"
HISTORICAL_EVENTS_SHA256 = "cd811a9681bb655690b516c430ebcbed5a50e7acd1082414c466567196933655"

EXPECTED_GROUPS = (
    (25, (685, 10, 2, "zr", "2018-08-15")),
    (28, (685, 10, 2, "zr", "2018-08-16")),
    (45, (729, 10, 2, "zr", "2018-11-15")),
    (46, (728, 10, 2, "zr", "2018-11-15")),
    (47, (728, 10, 2, "zr", "2018-11-16")),
    (48, (729, 10, 2, "zr", "2018-11-16")),
    (50, (799, 10, 2, "zr", "2018-11-19")),
    (52, (799, 10, 2, "zr", "2018-11-20")),
)
RETRY_GROUPS = (EXPECTED_GROUPS[0], EXPECTED_GROUPS[2])

MAX_SKYBOT_REQUESTS = 8
MAX_HORIZONS_REQUESTS = 20
MAX_REQUEST_ATTEMPTS = 3
MAX_REQUEST_SECONDS = 60
MAX_RESPONSE_BYTES = 5 * 1024**2
MIN_REQUEST_INTERVAL_SECONDS = 1.0
MAX_UNIQUE_SCIENCE_PRODUCTS = 24
MAX_TRANSFER_BYTES = 1024**3
MAX_ACTIVE_SECONDS = 3600.0
MAX_MOTION_ARCSEC_PER_MIN = 30.0
SKYBOT_POSITION_ALLOWANCE_ARCSEC = 20.0
ROI_PIXELS = 1024
ROI_MARGIN_PIXELS = 20
MIN_MEMBERS = 4
MIN_SPAN_MINUTES = 20.0
MIN_SPEED_ARCSEC_PER_MIN = 0.3
MAX_SPEED_ARCSEC_PER_MIN = 30.0
MAX_TRUTH_3SIGMA_ARCSEC = 1.0
RETRY_MAX_NEW_PRODUCTS = 2
RETRY_MAX_ARCHIVE_BYTES = 128 * 1024**2
RETRY_MAX_ACTIVE_SECONDS = 20 * 60
RETRY_MAX_SKYBOT_REQUESTS = 2
RETRY_MAX_HORIZONS_REQUESTS = 20
RETRY_MAX_UNIQUE_PRODUCTS = 12


class DiagnosticResourceError(RuntimeError):
    """A fixed diagnostic request/product/time bound has been reached."""


def _select_diagnostic_run_directory(root: Path) -> tuple[Path, dict | None]:
    """Permit one new run only after the known zero-resource config-key bug.

    The first attempt is immutable evidence. Any request, product, selected
    group, or unrelated failure makes the diagnostic non-repeatable here.
    """
    primary = root / DIAGNOSTIC_DIRECTORY
    if not primary.exists():
        return primary, None
    if primary.is_symlink():
        raise ValueError("retained_domain_diagnostic_path_is_symlink")
    record_path = primary / "diagnostic.json"
    if not record_path.is_file():
        raise FileExistsError("retained_domain_diagnostic_already_started_without_record")
    try:
        prior = json.loads(record_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("retained_domain_diagnostic_prior_record_invalid") from error
    resources = prior.get("resources", {})
    expected_zero_fields = (
        resources.get("logical_skybot_requests") == 0
        and resources.get("logical_horizons_requests") == 0
        and resources.get("unique_science_products") == 0
        and resources.get("new_archive_bytes") == 0
        and resources.get("truth_transport_attempts") == 0
        and resources.get("new_archive_bytes_exact") is True
    )
    exact_preflight_failure = (
        prior.get("schema_name") == "phase03_retained_domain_diagnostic"
        and prior.get("schema_version") == 1
        and prior.get("plan_sha256") == PREFLIGHT_PLAN_SHA256
        and prior.get("plan_containing_commit") == PREFLIGHT_PLAN_COMMIT
        and prior.get("accepted_code_base") == PREFLIGHT_CODE_BASE
        and prior.get("status") == "D3"
        and prior.get("disposition") == "D3"
        and prior.get("disposition_reason") == "'central_roi_margin_px'"
        and prior.get("source_census") is None
        and prior.get("selected_groups") == []
        and prior.get("stage_a") == []
        and prior.get("ordered_prospects") == []
        and prior.get("stage_b") == []
        and prior.get("products") == []
        and prior.get("truth_requests") == []
        and prior.get("no_detector_or_linker_executed") is True
        and prior.get("masks_or_difference_products_used") is False
        and prior.get("blind_benchmark_or_scoring_performed") is False
        and prior.get("failures")
        == [
            {
                "stage": "diagnostic",
                "error_code": "KeyError",
                "message": "'central_roi_margin_px'",
            }
        ]
        and expected_zero_fields
    )
    events_path = primary / "events.jsonl"
    if events_path.exists():
        try:
            events = [json.loads(line) for line in events_path.read_text("utf-8").splitlines()]
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("retained_domain_diagnostic_prior_events_invalid") from error
        exact_preflight_failure = exact_preflight_failure and all(
            event.get("event") == "diagnostic_finished" and event.get("disposition") == "D3"
            for event in events
        )
    correction = root / PREFLIGHT_CORRECTION_DIRECTORY
    if not exact_preflight_failure:
        raise FileExistsError("retained_domain_diagnostic_resources_or_nonpreflight_failure_exist")
    if correction.exists() or correction.is_symlink():
        raise FileExistsError("retained_domain_diagnostic_preflight_correction_already_exists")
    prior_digest, prior_size = sha256_file(record_path)
    return correction, {
        "path": DIAGNOSTIC_DIRECTORY.joinpath("diagnostic.json").as_posix(),
        "sha256": prior_digest,
        "size_bytes": prior_size,
        "zero_requests_products_and_bytes_verified": True,
        "reason": "known_preflight_config_key_error_before_census_or_external_io",
    }


@dataclass(frozen=True)
class ScienceGeometry:
    row: dict
    path: Path
    digest: str
    size_bytes: int
    hdu_index: int
    width: int
    height: int
    wcs: WCS
    crop_x0: int
    crop_y0: int
    midpoint_utc: Time
    midpoint_tai: Time
    timestamp_evidence: dict
    exptime_seconds: float


def _group_key(row: dict) -> tuple:
    return (
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        str(row["filtercode"]),
        _night(row),
    )


def _row_product_identity(row: dict) -> list[str]:
    return [
        str(row["pid"]),
        str(row["filefracday"]),
        str(int(row["field"])),
        str(int(row["ccdid"])),
        str(int(row["qid"])),
        str(row["filtercode"]),
    ]


def _diagnostic_window_id(rows: list[dict]) -> str:
    identities = [_row_product_identity(row) for row in rows]
    return hashlib.sha256(
        json.dumps(identities, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()[:24]


def select_authorized_groups(
    rows: list[dict], *, expected_groups: tuple[tuple[int, tuple], ...] = EXPECTED_GROUPS
) -> list[dict]:
    """Verify exact census ranks and return only each authorized first window."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[_group_key(row)].append(row)
    ordered_keys = sorted(
        groups,
        key=lambda key: (min(float(row["obsjd"]) for row in groups[key]), key),
    )
    selected = []
    for expected_rank, expected_group in expected_groups:
        if expected_rank > len(ordered_keys):
            raise ValueError("retained_census_rank_missing")
        actual_group = ordered_keys[expected_rank - 1]
        if actual_group != expected_group:
            raise ValueError(
                f"retained_census_rank_identity_mismatch:{expected_rank}:{actual_group}"
            )
        window = next(iter_ordered_windows(groups[actual_group]), None)
        if window is None:
            raise ValueError(f"authorized_group_has_no_qualifying_window:{expected_rank}")
        selected.append(
            {
                "rank": expected_rank,
                "group": list(actual_group),
                "window_id": _diagnostic_window_id(window),
                "rows": window,
            }
        )
    return selected


def _roi_geometry(wcs: WCS, shape_yx: tuple[int, int]) -> dict:
    """Return the exact central crop and sky corners used by Phase 02."""
    height, width = map(int, shape_yx)
    if height < ROI_PIXELS or width < ROI_PIXELS:
        raise ValueError("science_image_smaller_than_phase02_roi")
    full_center_pixel = ((width - 1) / 2.0, (height - 1) / 2.0)
    center_sky = wcs.pixel_to_world_values(*full_center_pixel)
    center_x, center_y = wcs.world_to_pixel_values(*center_sky)
    x0 = round(float(center_x) - (ROI_PIXELS - 1) / 2.0)
    y0 = round(float(center_y) - (ROI_PIXELS - 1) / 2.0)
    x1, y1 = x0 + ROI_PIXELS, y0 + ROI_PIXELS
    if x0 < 20 or y0 < 20 or x1 > width - 20 or y1 > height - 20:
        raise ValueError("phase02_roi_edge_margin_failed")
    center_crop_pixel = (x0 + (ROI_PIXELS - 1) / 2.0, y0 + (ROI_PIXELS - 1) / 2.0)
    roi_center = wcs.pixel_to_world_values(*center_crop_pixel)
    corner_pixels = ((x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1))
    corner_sky = [wcs.pixel_to_world_values(*point) for point in corner_pixels]
    center_coord = SkyCoord(*roi_center, unit=u.deg, frame="icrs")
    corner_coords = SkyCoord(
        ra=[point[0] for point in corner_sky] * u.deg,
        dec=[point[1] for point in corner_sky] * u.deg,
        frame="icrs",
    )
    corner_radius = float(np.max(center_coord.separation(corner_coords).arcsec))
    return {
        "source_shape_yx": [height, width],
        "full_center_pixel_zero_based": list(full_center_pixel),
        "roi_x0": x0,
        "roi_y0": y0,
        "roi_width": ROI_PIXELS,
        "roi_height": ROI_PIXELS,
        "roi_center_pixel_zero_based": list(center_crop_pixel),
        "roi_center_icrs_deg": [float(roi_center[0]), float(roi_center[1])],
        "roi_corner_pixels_zero_based": [list(point) for point in corner_pixels],
        "roi_corner_icrs_deg": [[float(v) for v in point] for point in corner_sky],
        "roi_corner_radius_arcsec": corner_radius,
        "phase02_roi_margin_pixels": ROI_MARGIN_PIXELS,
    }


def _load_science_geometry(path: Path, row: dict, root: Path) -> ScienceGeometry:
    inspection = inspect_fits(path, row)
    selected = inspection["selected_image"]
    hdu_index = int(selected["hdu_index"])
    checksum = selected["fits_checksum"]
    if checksum["checksum_present"] and checksum["checksum_valid"] is not True:
        raise ValueError("science_fits_checksum_invalid")
    if checksum["datasum_present"] and checksum["datasum_valid"] is not True:
        raise ValueError("science_fits_datasum_invalid")
    with fits.open(path, mode="readonly", memmap=False, checksum=True) as hdus:
        hdus.verify("exception")
        hdu = hdus[hdu_index]
        header = hdu.header.copy()
        shape = tuple(int(value) for value in hdu.data.shape)
    for header_key, row_key in (("FIELD", "field"), ("CCDID", "ccdid"), ("QID", "qid")):
        if header_key in header and int(header[header_key]) != int(row[row_key]):
            raise ValueError(f"science_header_{header_key.lower()}_mismatch")
    if "FILTER" in header:
        allowed = {
            str(row["filtercode"]).lower(),
            {"zg": "ztf_g", "zr": "ztf_r", "zi": "ztf_i"}[str(row["filtercode"]).lower()],
        }
        if str(header["FILTER"]).strip().lower() not in allowed:
            raise ValueError("science_header_filter_mismatch")
    wcs = WCS(header).celestial
    if not wcs.has_celestial:
        raise ValueError("science_celestial_wcs_missing")
    geometry = _roi_geometry(wcs, shape)
    # The accepted Phase 02 preparation validates finite WCS round trips on a
    # grid; retain that structural check without inspecting masks or detections.
    xs = np.array(
        [0, geometry["roi_x0"], geometry["roi_x0"] + ROI_PIXELS - 1, shape[1] - 1], dtype=float
    )
    ys = np.array(
        [0, geometry["roi_y0"], geometry["roi_y0"] + ROI_PIXELS - 1, shape[0] - 1], dtype=float
    )
    xx, yy = np.meshgrid(xs, ys)
    sky = wcs.pixel_to_world_values(xx, yy)
    back = wcs.world_to_pixel_values(*sky)
    error = np.hypot(back[0] - xx, back[1] - yy)
    if not np.all(np.isfinite(error)) or float(np.max(error)) >= 0.05:
        raise ValueError("science_wcs_roundtrip_failed")
    timestamps = _timestamp_consistency(inspection, row)
    exptime_raw = header.get("EXPTIME", row.get("exptime"))
    exptime = float(exptime_raw)
    if not math.isfinite(exptime) or not 1.0 <= exptime <= 120.0:
        raise ValueError("science_exptime_outside_phase02_bounds")
    midpoint = timestamps["time"] + TimeDelta(exptime / 2.0, format="sec")
    digest, size = sha256_file(path)
    path.resolve(strict=True).relative_to(root.resolve())
    return ScienceGeometry(
        row=row,
        path=path,
        digest=digest,
        size_bytes=size,
        hdu_index=hdu_index,
        width=shape[1],
        height=shape[0],
        wcs=wcs,
        crop_x0=int(geometry["roi_x0"]),
        crop_y0=int(geometry["roi_y0"]),
        midpoint_utc=midpoint.utc,
        midpoint_tai=midpoint.tai,
        timestamp_evidence={key: value for key, value in timestamps.items() if key != "time"},
        exptime_seconds=exptime,
    )


def skybot_cone(wcs: WCS, shape_yx: tuple[int, int], rows: list[dict]) -> dict:
    """Construct the bounded central-ROI cone and conservative motion envelope."""
    geometry = _roi_geometry(wcs, shape_yx)
    jd_values = [float(row["obsjd"]) for row in rows]
    exptimes = np.asarray([float(row["exptime"]) for row in rows], dtype=float)
    if not np.all(np.isfinite(exptimes)) or np.any((exptimes < 1.0) | (exptimes > 120.0)):
        raise ValueError("metadata_exptime_outside_phase02_bounds")
    exposure_starts = Time(jd_values, format="jd", scale="utc")
    exposure_times = exposure_starts + TimeDelta(exptimes / 2.0, format="sec")
    epoch = Time(float(np.median(exposure_times.utc.jd)), format="jd", scale="utc")
    max_minutes = float(np.max(np.abs((exposure_times.tai - epoch.tai).to_value(u.min))))
    motion = MAX_MOTION_ARCSEC_PER_MIN * max_minutes
    radius_arcsec = geometry["roi_corner_radius_arcsec"] + motion + SKYBOT_POSITION_ALLOWANCE_ARCSEC
    radius_deg = radius_arcsec / 3600.0
    if not 0.0 < radius_deg <= 2.0:
        raise ValueError("skybot_roi_cone_exceeds_two_degree_cap")
    return {
        "epoch_utc": epoch.utc.isot + "Z",
        "epoch_source": "median_selected_irsa_obsjd_plus_exptime_2_metadata_midpoint",
        "center_icrs_deg": geometry["roi_center_icrs_deg"],
        "radius_deg": radius_deg,
        "radius_arcsec": radius_arcsec,
        "roi_corner_radius_arcsec": geometry["roi_corner_radius_arcsec"],
        "max_abs_selected_epoch_delta_minutes": max_minutes,
        "frozen_motion_envelope_arcsec": motion,
        "positional_allowance_arcsec": SKYBOT_POSITION_ALLOWANCE_ARCSEC,
        "geometry": geometry,
    }


def _skybot_position_error_arcsec(row: dict) -> tuple[float | None, str]:
    """Return the full supplied radial error conservatively, or mark it unknown."""
    raw = row.get("raw", {}).get("Err (arcsec)")
    try:
        value = float(raw)
        if math.isfinite(value) and value >= 0:
            return value, "full_reported_Err_arcsec_used_as_conservative_radius"
    except (TypeError, ValueError):
        pass
    return None, "uncertainty_missing_or_unparseable_object_retained_conservatively"


def screen_skybot_rows(rows: list[dict], cone: dict) -> list[dict]:
    """Return sorted possible ROI intersections; unknown uncertainty is retained."""
    center = SkyCoord(*cone["center_icrs_deg"], unit=u.deg, frame="icrs")
    bound_arcsec = (
        float(cone["roi_corner_radius_arcsec"])
        + float(cone["frozen_motion_envelope_arcsec"])
        + SKYBOT_POSITION_ALLOWANCE_ARCSEC
    )
    prospects = []
    for row in sorted(rows, key=lambda item: int(item["number"])):
        coord = SkyCoord(
            ra=float(row["ra_deg"]) * u.deg, dec=float(row["dec_deg"]) * u.deg, frame="icrs"
        )
        separation = float(center.separation(coord).arcsec)
        error, policy = _skybot_position_error_arcsec(row)
        possible = error is None or separation <= bound_arcsec + error
        if possible:
            prospects.append(
                {
                    "number": int(row["number"]),
                    "ra_deg": float(row["ra_deg"]),
                    "dec_deg": float(row["dec_deg"]),
                    "separation_from_roi_center_arcsec": separation,
                    "reported_error_arcsec": error,
                    "uncertainty_policy": policy,
                    "screen_status": "possible_intersection_under_frozen_motion_envelope",
                }
            )
    return prospects


def _fit_speed_arcsec_min(truth_rows: list[dict], midpoints: list[Time]) -> float:
    coords = SkyCoord(
        ra=[float(row["ra_deg"]) for row in truth_rows] * u.deg,
        dec=[float(row["dec_deg"]) for row in truth_rows] * u.deg,
        frame="icrs",
    )
    origin = SkyCoord(ra=coords.ra[0], dec=coords.dec[0], frame="icrs")
    offsets = coords.transform_to(SkyOffsetFrame(origin=origin))
    xy = np.column_stack((offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)))
    elapsed = np.array(
        [(value.tai - midpoints[0].tai).to_value(u.min) for value in midpoints], dtype=float
    )
    design = np.column_stack((elapsed, np.ones(len(elapsed))))
    fit, *_ = np.linalg.lstsq(design, xy, rcond=None)
    return float(np.hypot(fit[0, 0], fit[0, 1]))


def assess_horizons_geometry(
    truth_rows: list[dict],
    science: list[ScienceGeometry],
    anchor_sky_center: tuple[float, float],
) -> dict:
    """Apply the accepted central-ROI/margin/span/speed/uncertainty facts only."""
    if len(truth_rows) != len(science) or not science:
        raise ValueError("horizons_row_count_does_not_match_science_window")
    speed = _fit_speed_arcsec_min(truth_rows, [item.midpoint_utc for item in science])
    geometrically_inside = []
    projected = []
    for item, truth in zip(science, truth_rows, strict=True):
        center_x, center_y = item.wcs.world_to_pixel_values(*anchor_sky_center)
        x0 = round(float(center_x) - (ROI_PIXELS - 1) / 2.0)
        y0 = round(float(center_y) - (ROI_PIXELS - 1) / 2.0)
        x1, y1 = x0 + ROI_PIXELS, y0 + ROI_PIXELS
        if x0 < 20 or y0 < 20 or x1 > item.width - 20 or y1 > item.height - 20:
            raise ValueError("per_exposure_phase02_roi_edge_margin_failed")
        crop_wcs = item.wcs.slice((slice(y0, y1), slice(x0, x1)), numpy_order=True)
        x, y = crop_wcs.world_to_pixel_values(float(truth["ra_deg"]), float(truth["dec_deg"]))
        inside = (
            math.isfinite(float(x))
            and math.isfinite(float(y))
            and ROI_MARGIN_PIXELS <= float(x) <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS
            and ROI_MARGIN_PIXELS <= float(y) <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS
        )
        geometrically_inside.append(bool(inside))
        projected.append(
            {
                "exposure_id": ":".join(map(str, observation_identity(item.row))),
                "x_crop": float(x),
                "y_crop": float(y),
                "inside_margin": bool(inside),
            }
        )
    indices = [index for index, inside in enumerate(geometrically_inside) if inside]
    span_minutes = (
        float(
            (science[max(indices)].midpoint_tai - science[min(indices)].midpoint_tai).to_value(
                u.min
            )
        )
        if indices
        else 0.0
    )
    ellipses = [truth.get("ellipse_major_3sigma_arcsec") for truth in truth_rows]
    valid_ellipses = []
    for value in ellipses:
        try:
            parsed = float(value)
            valid_ellipses.append(parsed if math.isfinite(parsed) and parsed >= 0 else None)
        except (TypeError, ValueError):
            valid_ellipses.append(None)
    max_ellipse = max((value for value in valid_ellipses if value is not None), default=None)
    uncertainty_qualified = [
        inside and ellipse is not None and ellipse <= MAX_TRUTH_3SIGMA_ARCSEC
        for inside, ellipse in zip(geometrically_inside, valid_ellipses, strict=True)
    ]
    uncertainty_indices = [
        index for index, qualified in enumerate(uncertainty_qualified) if qualified
    ]
    uncertainty_span_minutes = (
        float(
            (
                science[max(uncertainty_indices)].midpoint_tai
                - science[min(uncertainty_indices)].midpoint_tai
            ).to_value(u.min)
        )
        if uncertainty_indices
        else 0.0
    )
    uncertainty_ok = (
        len(uncertainty_indices) >= MIN_MEMBERS and uncertainty_span_minutes >= MIN_SPAN_MINUTES
    )
    reasons = []
    if sum(geometrically_inside) < MIN_MEMBERS:
        reasons.append("fewer_than_four_central_roi_frames")
    if span_minutes < MIN_SPAN_MINUTES:
        reasons.append("central_roi_truth_span_under_20_minutes")
    if not MIN_SPEED_ARCSEC_PER_MIN <= speed <= MAX_SPEED_ARCSEC_PER_MIN:
        reasons.append("truth_speed_outside_frozen_range")
    if not uncertainty_ok:
        reasons.append("fewer_than_four_roi_frames_with_required_truth_uncertainty_or_span")
    return {
        "geometrically_inside_frames": int(sum(geometrically_inside)),
        "geometrically_inside_by_exposure": geometrically_inside,
        "projected_positions": projected,
        "central_roi_truth_span_minutes": span_minutes,
        "truth_speed_arcsec_min": speed,
        "truth_uncertainty_3sigma_count": len(ellipses),
        "truth_uncertainty_3sigma_major_max_arcsec": max_ellipse,
        "truth_uncertainty_qualified_roi_frames": len(uncertainty_indices),
        "truth_uncertainty_qualified_roi_span_minutes": uncertainty_span_minutes,
        "truth_uncertainty_qualified_by_exposure": uncertainty_qualified,
        "truth_uncertainty_criterion_pass": bool(uncertainty_ok),
        "eligibility_reasons": reasons,
        "verified_retained_domain_opportunity": not reasons,
    }


def diagnostic_disposition(stage_a: list[dict], stage_b: list[dict]) -> str:
    """Apply the fixed D1/D2/D3 rules without converting uncertainty to failure."""
    if any(item.get("status") == "verified_opportunity" for item in stage_b):
        return "D1"
    if any(item.get("status") == "inconclusive" for item in stage_a) or any(
        item.get("status") == "inconclusive" for item in stage_b
    ):
        return "D3"
    return "D2"


def first_twenty_prospects(prospects: list[dict]) -> tuple[list[dict], int]:
    ordered = sorted(
        prospects,
        key=lambda item: (int(item["group_rank"]), int(item["object_number"])),
    )
    return ordered[:MAX_HORIZONS_REQUESTS], max(0, len(ordered) - MAX_HORIZONS_REQUESTS)


def _truth_source_record(path: Path | None, evidence: dict, root: Path, service: str) -> dict:
    record = {
        "service": service,
        "response_semantics": evidence.get("response_semantics"),
        "http_status": evidence.get("http_status"),
        "response_headers": evidence.get("response_headers", {}),
        "response_body_present": evidence.get("response_body_present"),
        "response_size_bytes": evidence.get("response_size_bytes"),
        "request_url": evidence.get("request_url"),
        "request_params": evidence.get("request_params"),
        "request_key": evidence.get("request_key"),
        "attempts": evidence.get("attempts", []),
        "cache_hit": bool(evidence.get("cache_hit", False)),
        "retrieved_at_utc": evidence.get("retrieved_at_utc"),
        "status": evidence.get("status", "success"),
    }
    if path is not None:
        digest, size = sha256_file(path)
        record.update(
            {
                "artifact_created": True,
                "path": path.resolve().relative_to(root.resolve()).as_posix(),
                "sha256": digest,
                "size_bytes": size,
            }
        )
    elif evidence.get("response_semantics") != "complete_empty_http_204":
        raise ValueError("truth_response_artifact_missing_without_authoritative_empty_204")
    else:
        record["artifact_created"] = False
        record["interpretation"] = evidence.get("interpretation")
        record["interpretation_source"] = evidence.get("interpretation_source")
    return record


class _DiagnosticRun:
    def __init__(
        self,
        root: Path,
        run_dir: Path,
        census_path: Path,
        *,
        archive_transport=None,
        truth_transport=None,
        prior_preflight_attempt: dict | None = None,
        mode: str = "initial",
    ):
        self.root = root.resolve()
        self.run_dir = run_dir
        self.events_path = run_dir / "events.jsonl"
        self.census_path = census_path
        self.archive_transport = archive_transport
        self.truth_transport = truth_transport
        self.mode = mode
        if mode == "retry":
            self.max_unique_products = RETRY_MAX_UNIQUE_PRODUCTS
            self.max_transfer_bytes = RETRY_MAX_ARCHIVE_BYTES
            self.max_active_seconds = RETRY_MAX_ACTIVE_SECONDS
            self.max_skybot_requests = RETRY_MAX_SKYBOT_REQUESTS
            self.max_horizons_requests = RETRY_MAX_HORIZONS_REQUESTS
        elif mode == "initial":
            self.max_unique_products = MAX_UNIQUE_SCIENCE_PRODUCTS
            self.max_transfer_bytes = MAX_TRANSFER_BYTES
            self.max_active_seconds = MAX_ACTIVE_SECONDS
            self.max_skybot_requests = MAX_SKYBOT_REQUESTS
            self.max_horizons_requests = MAX_HORIZONS_REQUESTS
        else:
            raise ValueError("unsupported retained-domain diagnostic mode")
        self.newly_transferred_products = 0
        self.started_monotonic = time.monotonic()
        self.products: dict[tuple, dict] = {}
        self.product_geometries: dict[tuple, ScienceGeometry] = {}
        self.group_science: dict[int, tuple[list[ScienceGeometry] | None, str | None]] = {}
        self.logical_skybot = 0
        self.logical_horizons = 0
        self.transferred_bytes = 0
        self.byte_count_uncertain = False
        self.truth_client = None
        self.archive_client = None
        self.record = {
            "schema_name": "phase03_retained_domain_diagnostic",
            "schema_version": 1,
            "plan_id": "phase-03",
            "plan_sha256": PLAN_SHA256,
            "plan_containing_commit": PLAN_COMMIT,
            "accepted_code_base": ACCEPTED_CODE_BASE,
            "status": "running",
            "started_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "finished_at_utc": None,
            "source_census": None,
            "prior_zero_resource_preflight_attempt": prior_preflight_attempt,
            "selected_groups": [],
            "stage_a": [],
            "ordered_prospects": [],
            "stage_b": [],
            "products": [],
            "truth_requests": [],
            "resources": {
                "limits": {
                    "skybot_logical_requests": self.max_skybot_requests,
                    "horizons_logical_requests": self.max_horizons_requests,
                    "attempts_per_request": MAX_REQUEST_ATTEMPTS,
                    "request_interval_seconds": MIN_REQUEST_INTERVAL_SECONDS,
                    "request_timeout_seconds": MAX_REQUEST_SECONDS,
                    "response_bytes": MAX_RESPONSE_BYTES,
                    "unique_science_products": self.max_unique_products,
                    "new_archive_bytes": self.max_transfer_bytes,
                    "newly_transferred_science_products": RETRY_MAX_NEW_PRODUCTS
                    if mode == "retry"
                    else None,
                    "combined_active_seconds": self.max_active_seconds,
                },
                "logical_skybot_requests": 0,
                "logical_horizons_requests": 0,
                "unique_science_products": 0,
                "new_archive_bytes": 0,
                "newly_transferred_science_products": 0,
                "new_archive_bytes_exact": True,
                "truth_transport_attempts": 0,
                "active_seconds": 0.0,
            },
            "disposition": None,
            "disposition_reason": None,
            "failures": [],
            "unexamined_prospects": 0,
            "no_detector_or_linker_executed": True,
            "masks_or_difference_products_used": False,
            "blind_benchmark_or_scoring_performed": False,
        }

    def checkpoint(self, event: dict | None = None) -> None:
        self.record["resources"].update(
            {
                "logical_skybot_requests": self.logical_skybot,
                "logical_horizons_requests": self.logical_horizons,
                "unique_science_products": len(self.products),
                "new_archive_bytes": self.transferred_bytes,
                "newly_transferred_science_products": self.newly_transferred_products,
                "new_archive_bytes_exact": not self.byte_count_uncertain,
                "active_seconds": time.monotonic() - self.started_monotonic,
            }
        )
        if self.truth_client is not None:
            attempts = sum(
                len(request.get("attempts", []))
                for request in self.truth_client.evidence
                if isinstance(request, dict)
            )
            self.record["resources"]["truth_transport_attempts"] = attempts
        if event is not None:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
        atomic_json(self.run_dir / "diagnostic.json", self.record)

    def _deadline_check(self) -> None:
        if time.monotonic() - self.started_monotonic >= self.max_active_seconds:
            raise DiagnosticResourceError("combined_active_time_cap_exhausted")

    def _archive(self, phase00, row: dict) -> tuple[Path, dict]:
        identity = observation_identity(row)
        prior = self.products.get(identity)
        if prior is not None:
            if prior.get("status") != "success":
                raise ValueError("inherited_science_product_failure")
            return self.root / prior["path"], prior
        if len(self.products) >= self.max_unique_products:
            raise DiagnosticResourceError("unique_science_product_cap_exhausted")
        self._deadline_check()
        product = {
            "observation_identity": list(identity),
            "row_identity": _row_product_identity(row),
            "request_url": ScienceExposure(row).product_url_for("science"),
            "product_kind": "science_full",
            "status": "request_started",
        }
        self.products[identity] = product
        remaining = self.max_active_seconds - (time.monotonic() - self.started_monotonic)
        remaining_bytes = self.max_transfer_bytes - self.transferred_bytes
        offline_only = self.mode == "retry" and (
            self.newly_transferred_products >= RETRY_MAX_NEW_PRODUCTS or remaining_bytes <= 0
        )
        if remaining <= 0 or (self.mode == "initial" and remaining_bytes <= 0):
            product.update({"status": "blocked_by_resource_cap", "error": "resource_cap_exhausted"})
            raise DiagnosticResourceError("archive_time_or_byte_cap_exhausted")
        if self.archive_client is None:
            self.archive_client = ArchiveClient(
                self.root,
                phase00.raw,
                phase00.cache,
                user_agent="indoria-survey/0.1.0 Phase03 retained-domain diagnostic",
                attempts=MAX_REQUEST_ATTEMPTS,
                interval=MIN_REQUEST_INTERVAL_SECONDS,
                timeout=min(phase00.network["product_timeout_seconds"], remaining),
                max_bytes=phase00.network["max_product_bytes"],
                transport=self.archive_transport,
            )
        self.archive_client.timeout = min(phase00.network["product_timeout_seconds"], remaining)
        request_limit = (
            phase00.network["max_product_bytes"]
            if offline_only
            else min(phase00.network["max_product_bytes"], remaining_bytes)
        )
        product.update(
            {
                "maximum_request_bytes": request_limit,
                "maximum_attempts": MAX_REQUEST_ATTEMPTS,
                "request_timeout_seconds": self.archive_client.timeout,
                "request_evidence_status": "pending",
            }
        )
        self.record["products"] = list(self.products.values())
        self.checkpoint(
            {
                "event": "science_product_request_started",
                "row_identity": _row_product_identity(row),
                "product_url": product["request_url"],
                "maximum_bytes": request_limit,
                "maximum_attempts": MAX_REQUEST_ATTEMPTS,
                "timeout_seconds": self.archive_client.timeout,
            }
        )
        transfer_bytes_charged = False
        try:
            path, digest, size = asyncio.run(
                self.archive_client.get(
                    product["request_url"],
                    offline=offline_only,
                    media_type="application/fits",
                    kind="science_full",
                    max_bytes=request_limit,
                )
            )
            actual_digest, actual_size = sha256_file(path)
            if (digest, size) != (actual_digest, actual_size):
                raise ValueError("archive_product_digest_mismatch")
            evidence = self.archive_client.last_evidence.copy()
            received = evidence.get("bytes_received", 0)
            if type(received) is not int or received < 0:
                self.byte_count_uncertain = True
                received = request_limit
            self.transferred_bytes += received
            transfer_bytes_charged = True
            if received > 0 and not evidence.get("cache_hit"):
                self.newly_transferred_products += 1
            if self.transferred_bytes > self.max_transfer_bytes:
                raise DiagnosticResourceError("new_archive_byte_cap_exhausted")
            product.update(
                {
                    "status": "success",
                    "path": path.resolve().relative_to(self.root).as_posix(),
                    "sha256": digest,
                    "size_bytes": size,
                    "newly_transferred_bytes": received,
                    "request_evidence": evidence,
                    "request_evidence_status": "complete",
                }
            )
            geometry = _load_science_geometry(path, row, self.root)
            self.product_geometries[identity] = geometry
            product["fits_geometry"] = {
                "selected_image_hdu": geometry.hdu_index,
                "shape_yx": [geometry.height, geometry.width],
                "midpoint_utc": geometry.midpoint_utc.isot + "Z",
                "exptime_seconds": geometry.exptime_seconds,
                "timestamp_evidence": geometry.timestamp_evidence,
                "request_url": product["request_url"],
            }
            self.record["products"] = list(self.products.values())
            self.checkpoint(
                {
                    "event": "science_product_prepared",
                    **{
                        key: product.get(key)
                        for key in ("observation_identity", "status", "sha256", "size_bytes")
                    },
                }
            )
            return path, product
        except Exception as error:
            evidence = self.archive_client.last_evidence.copy() if self.archive_client else {}
            received = evidence.get("bytes_received", 0)
            if not transfer_bytes_charged:
                if type(received) is int and received >= 0:
                    self.transferred_bytes += received
                    transfer_bytes_charged = True
                    if received > 0 and not evidence.get("cache_hit"):
                        self.newly_transferred_products += 1
                else:
                    self.byte_count_uncertain = True
                    received = None
            byte_cap_exceeded = self.transferred_bytes > self.max_transfer_bytes
            product.update(
                {
                    "status": "failed",
                    "error_code": type(error).__name__,
                    "error": str(error),
                    "newly_transferred_bytes": received,
                    "request_evidence": evidence,
                    "request_evidence_status": "failed",
                    "byte_cap_exceeded": byte_cap_exceeded,
                }
            )
            self.record["products"] = list(self.products.values())
            self.record["failures"].append(
                {
                    "stage": "science_product",
                    "row_identity": _row_product_identity(row),
                    "error_code": type(error).__name__,
                    "message": str(error),
                    "request_evidence": evidence,
                    "byte_cap_exceeded": byte_cap_exceeded,
                }
            )
            self.checkpoint(
                {
                    "event": "science_product_failed",
                    "row_identity": _row_product_identity(row),
                    "error": str(error),
                }
            )
            if byte_cap_exceeded:
                raise DiagnosticResourceError("new_archive_byte_cap_exhausted") from error
            if self.byte_count_uncertain:
                raise DiagnosticResourceError(
                    "archive_transfer_byte_accounting_uncertain"
                ) from error
            raise

    def _get_truth(
        self,
        service: str,
        params: list[tuple[str, str]],
        *,
        group_rank: int,
        object_number: int | None = None,
    ) -> tuple[Path | None, dict]:
        self._deadline_check()
        if service == "skybot":
            if self.logical_skybot >= self.max_skybot_requests:
                raise DiagnosticResourceError("skybot_logical_request_cap_exhausted")
            self.logical_skybot += 1
            url = SKYBOT_URL
        elif service == "horizons":
            if self.logical_horizons >= self.max_horizons_requests:
                raise DiagnosticResourceError("horizons_logical_request_cap_exhausted")
            self.logical_horizons += 1
            url = HORIZONS_URL
        else:
            raise ValueError("unsupported diagnostic truth service")
        if self.truth_client is None:
            elapsed = time.monotonic() - self.started_monotonic
            self.truth_client = TruthClient(
                self.root,
                deadline_seconds=self.max_active_seconds,
                initial_elapsed_seconds=elapsed,
                timeout=MAX_REQUEST_SECONDS,
                max_bytes=MAX_RESPONSE_BYTES,
                max_requests=self.max_skybot_requests + self.max_horizons_requests,
                attempts_per_request=MAX_REQUEST_ATTEMPTS,
                transport=self.truth_transport,
            )
        before = len(self.truth_client.evidence)
        request = {
            "service": service,
            "logical_index": self.logical_skybot if service == "skybot" else self.logical_horizons,
            "group_rank": group_rank,
            "object_number": object_number,
            "request_url": url,
            "request_params": [list(pair) for pair in params],
            "status": "request_started",
        }
        self.record["truth_requests"].append(request)
        self.checkpoint({"event": "truth_request_started", **request})
        try:
            path, evidence = self.truth_client.get(url, params)
            request.update(
                {
                    "status": evidence.get("response_semantics", "complete_nonempty"),
                    "response": _truth_source_record(path, evidence, self.root, service),
                    "attempt_evidence": evidence,
                }
            )
            self.record["truth_requests"][-1] = request
            self.checkpoint(
                {
                    "event": "truth_request_completed",
                    "service": service,
                    "logical_index": request["logical_index"],
                    "response_sha256": request["response"].get("sha256"),
                    "response_semantics": request["response"].get("response_semantics"),
                }
            )
            return path, evidence
        except Exception as error:
            new_evidence = self.truth_client.evidence[before:]
            request.update(
                {
                    "status": "failed",
                    "error_code": type(error).__name__,
                    "error": str(error),
                    "attempt_evidence": new_evidence,
                }
            )
            self.record["truth_requests"][-1] = request
            self.record["failures"].append(
                {
                    "stage": service,
                    "group_rank": group_rank,
                    "object_number": object_number,
                    "error_code": type(error).__name__,
                    "message": str(error),
                    "attempt_evidence": new_evidence,
                }
            )
            self.checkpoint(
                {
                    "event": "truth_request_failed",
                    "service": service,
                    "logical_index": request["logical_index"],
                    "error": str(error),
                }
            )
            raise


def run_retained_domain_diagnostic(
    root: Path,
    census_path: Path,
    *,
    archive_transport=None,
    truth_transport=None,
) -> dict:
    """Run the single authorized eight-group diagnostic and persist every stage."""
    root = root.resolve()
    census_path = census_path.resolve(strict=True)
    run_dir, prior_preflight = _select_diagnostic_run_directory(root)
    run_dir.mkdir(parents=True, exist_ok=False)
    run = _DiagnosticRun(
        root,
        run_dir,
        census_path,
        archive_transport=archive_transport,
        truth_transport=truth_transport,
        prior_preflight_attempt=prior_preflight,
    )
    record = run.record
    try:
        if sha256_file(census_path)[0] != CENSUS_SHA256:
            raise ValueError("retained_census_digest_mismatch")
        census = json.loads(census_path.read_text("utf-8"))
        expected_census_fields = {
            "candidate_window_count_at_stop",
            "config",
            "elapsed_seconds",
            "evidence_sha256",
            "failures",
            "original_census_sha256",
            "plan_id",
            "plan_sha256",
            "products_downloaded",
            "queries",
            "rows",
            "schema_name",
            "schema_version",
            "selected_window",
        }
        if (
            not isinstance(census, dict)
            or set(census) != expected_census_fields
            or census["schema_name"] != "phase02_expanded_metadata_census"
            or census["schema_version"] != 1
            or census["plan_id"] != "phase-02"
            or census["plan_sha256"] != CENSUS_PLAN_SHA256
            or census["failures"] != []
            or census["products_downloaded"] != 0
            or census["selected_window"] is not None
            or not isinstance(census["rows"], list)
            or any(query.get("evidence", {}).get("status") != 200 for query in census["queries"])
        ):
            raise ValueError("retained_census_schema_invalid")
        rows = census["rows"]
        phase00 = load_phase00_config(root / "configs/phase00.toml", root)
        phase02 = load_phase02_config(root / "configs/phase02/detect-link.toml", root)
        phase03 = load_benchmark_config(root / "configs/phase03/benchmark.toml", root)
        if (
            sha256_file(root / phase03.raw["engine"]["config_path"])[0]
            != phase03.raw["engine"]["config_sha256"]
            or int(phase02.values["preparation"]["roi_pixels"]) != ROI_PIXELS
            or int(phase03.raw["selection"]["central_roi_margin_px"]) != ROI_MARGIN_PIXELS
            or int(phase02.values["linking"]["min_members"]) != MIN_MEMBERS
            or float(phase02.values["linking"]["min_span_minutes"]) != MIN_SPAN_MINUTES
            or float(phase02.values["linking"]["min_speed_arcsec_min"]) != MIN_SPEED_ARCSEC_PER_MIN
            or float(phase02.values["linking"]["max_speed_arcsec_min"]) != MAX_SPEED_ARCSEC_PER_MIN
        ):
            raise ValueError("accepted_phase02_geometry_or_motion_cuts_mismatch")
        source = source_identity(root)
        environment = environment_identity(root)
        census_copy = run_dir / "amended-census.json"
        census_copy.write_bytes(census_path.read_bytes())
        if sha256_file(census_copy) != (CENSUS_SHA256, census_copy.stat().st_size):
            raise ValueError("retained_census_copy_digest_mismatch")
        record.update(
            {
                "source_census": {
                    "path": DIAGNOSTIC_DIRECTORY.joinpath("amended-census.json").as_posix(),
                    "sha256": CENSUS_SHA256,
                    "size_bytes": census_copy.stat().st_size,
                    "source_label": "indoria-survey-plans/reports/evidence/phase02/amended-census.json",
                    "retained_metadata_query_count": len(census["queries"]),
                    "new_metadata_queries": 0,
                },
                "code_identity": source,
                "environment": environment,
                "phase00_config_sha256": sha256_file(root / "configs/phase00.toml")[0],
                "phase02_engine_config_sha256": phase02.normalized_sha256,
                "phase03_benchmark_config_sha256": phase03.sha256,
                "selection_policy": {
                    "group_order": "frozen retained-census ascending rank, exact group tuple",
                    "per_group_windows": 1,
                    "window_choice": "first from accepted deterministic iter_ordered_windows enumerator",
                    "truth_or_image_outcome_selection": False,
                    "object_order": "group rank then numeric asteroid number",
                    "skybot_epoch": "median selected IRSA obsjd plus exptime/2 UTC metadata midpoint",
                    "roi": "accepted Phase 02 central 1024x1024 anchor-centered crop",
                    "screening_motion_envelope_arcsec_per_min": MAX_MOTION_ARCSEC_PER_MIN,
                    "screening_position_allowance_arcsec": SKYBOT_POSITION_ALLOWANCE_ARCSEC,
                },
            }
        )
        selected = select_authorized_groups(rows)
        record["selected_groups"] = [
            {
                "rank": item["rank"],
                "group": item["group"],
                "window_id": item["window_id"],
                "exposures": [
                    {
                        "row_identity": _row_product_identity(row),
                        "observation_identity": list(observation_identity(row)),
                        "obsjd": row["obsjd"],
                        "obsdate": row["obsdate"],
                        "exptime_metadata_seconds": row["exptime"],
                        "science_url": ScienceExposure(row).product_url_for("science"),
                    }
                    for row in item["rows"]
                ],
                "skipped_intervening_exposures": _skipped_rows(item["rows"], groups=rows),
            }
            for item in selected
        ]
        record["status"] = "running"
        run.checkpoint(
            {"event": "diagnostic_started", "selected_group_ranks": [x["rank"] for x in selected]}
        )
        try:
            observer_bytes, observer_evidence = load_i41_observatory_source(root)
            record["i41_observer_source"] = {
                "sha256": observer_evidence["sha256"],
                "size_bytes": observer_evidence["size_bytes"],
                "source_uri": observer_evidence["source_uri"],
                "source_documentation_uri": observer_evidence["source_documentation_uri"],
                "path": "data/reference/mpc-observatory-codes.json",
            }
        except Exception as error:
            record["failures"].append(
                {"stage": "i41_source", "error_code": type(error).__name__, "message": str(error)}
            )
            record["disposition"] = "D3"
            record["disposition_reason"] = "authoritative_I41_source_unavailable_or_invalid"
            raise _RecordedDisposition from error

        for item in selected:
            run._deadline_check()
            group_record = {
                "rank": item["rank"],
                "group": item["group"],
                "window_id": item["window_id"],
                "status": "running",
                "science_products": [],
                "skybot": None,
                "prospects": [],
            }
            record["stage_a"].append(group_record)
            first_row = item["rows"][0]
            try:
                _path, product = run._archive(phase00, first_row)
                geometry = run.product_geometries[observation_identity(first_row)]
                roi = _roi_geometry(geometry.wcs, (geometry.height, geometry.width))
                cone = skybot_cone(geometry.wcs, (geometry.height, geometry.width), item["rows"])
                group_record["science_products"].append(product.copy())
                group_record["first_science_geometry"] = {
                    "artifact_sha256": product["sha256"],
                    "selected_image_hdu": geometry.hdu_index,
                    "shape_yx": [geometry.height, geometry.width],
                    "roi": roi,
                    "timestamp_evidence": geometry.timestamp_evidence,
                    "canonical_start_utc": geometry.timestamp_evidence.get("normalized_utc"),
                    "exptime_seconds": geometry.exptime_seconds,
                }
                params = skybot_params(
                    Time(cone["epoch_utc"].removesuffix("Z"), format="isot", scale="utc"),
                    cone["center_icrs_deg"][0],
                    cone["center_icrs_deg"][1],
                    cone["radius_deg"],
                )
                truth_path, truth_evidence = run._get_truth(
                    "skybot", params, group_rank=item["rank"]
                )
                if truth_evidence.get("response_semantics") == "complete_empty_http_204":
                    sky_rows = []
                    skybot_status = "complete_empty_http_204"
                else:
                    if truth_path is None:
                        raise ValueError("skybot_nonempty_response_artifact_missing")
                    response_bytes = truth_path.read_bytes()
                    if len(response_bytes) >= MAX_RESPONSE_BYTES:
                        raise ValueError("skybot_response_at_maximum_byte_size_inconclusive")
                    sky_rows = parse_skybot(response_bytes)
                    skybot_status = "complete_response" if sky_rows else "complete_empty_http_200"
                prospects = screen_skybot_rows(sky_rows, cone)
                group_record["skybot"] = {
                    "status": skybot_status,
                    "request": {
                        "url": SKYBOT_URL,
                        "parameters": [list(pair) for pair in params],
                        "epoch_utc": cone["epoch_utc"],
                        "observer": "I41",
                        "asteroid_filter": "-objFilter=100",
                        "coordinate_system": "EQJ2000",
                        "positional_error_filter": "-filter=0",
                        "complete_results": "-output=all; full bounded JSON array parsed",
                    },
                    "response": _truth_source_record(truth_path, truth_evidence, root, "skybot"),
                    "numbered_asteroid_rows": len(sky_rows),
                    "prospect_count": len(prospects),
                    "cone": cone,
                    "prospect_screen_policy": "reported Err (arcsec) applied as full radial allowance; unknown uncertainty retained; no absence claim beyond returned bounded catalog",
                }
                group_record["prospects"] = prospects
                group_record["status"] = (
                    "prospects_found"
                    if prospects
                    else "diagnostic_negative_within_returned_response"
                )
                for prospect in prospects:
                    record["ordered_prospects"].append(
                        {
                            "group_rank": item["rank"],
                            "window_id": item["window_id"],
                            "object_number": prospect["number"],
                            "prospect_id": hashlib.sha256(
                                f"phase03-retained-diagnostic|{item['rank']}|{item['window_id']}|{prospect['number']}".encode()
                            ).hexdigest()[:24],
                            "screen": prospect,
                        }
                    )
            except _RecordedDisposition:
                raise
            except Exception as error:
                group_record["status"] = "inconclusive"
                group_record["failure"] = {
                    "error_code": type(error).__name__,
                    "message": str(error),
                }
                record["failures"].append(
                    {
                        "stage": "stage_a",
                        "group_rank": item["rank"],
                        "window_id": item["window_id"],
                        "error_code": type(error).__name__,
                        "message": str(error),
                    }
                )
                if isinstance(error, DiagnosticResourceError):
                    record["disposition"] = "D3"
                    record["disposition_reason"] = str(error)
                    raise _RecordedDisposition from error
            record["products"] = list(run.products.values())
            run.checkpoint(
                {
                    "event": "stage_a_group_finished",
                    "rank": item["rank"],
                    "status": group_record["status"],
                    "prospects": len(group_record["prospects"]),
                }
            )

        ordered_prospects = sorted(
            record["ordered_prospects"],
            key=lambda item: (item["group_rank"], int(item["object_number"])),
        )
        record["ordered_prospects"] = ordered_prospects
        permitted, record["unexamined_prospects"] = first_twenty_prospects(ordered_prospects)
        anchor_by_rank = {item["rank"]: item for item in selected}
        for sequence, prospect in enumerate(permitted, 1):
            run._deadline_check()
            group_rank = prospect["group_rank"]
            item = anchor_by_rank[group_rank]
            stage_b_record = {
                "prospect_id": prospect["prospect_id"],
                "group_rank": group_rank,
                "window_id": prospect["window_id"],
                "object_number": prospect["object_number"],
                "ordered_prospect_index": sequence,
                "status": "running",
            }
            record["stage_b"].append(stage_b_record)
            prior_group_result = run.group_science.get(group_rank)
            if prior_group_result is not None and prior_group_result[0] is None:
                stage_b_record.update(
                    {
                        "status": "inconclusive",
                        "failure": prior_group_result[1],
                        "inherited_group_product_failure": True,
                    }
                )
                run.checkpoint(
                    {
                        "event": "stage_b_prospect_inherited_product_failure",
                        "prospect_id": prospect["prospect_id"],
                    }
                )
                continue
            if prior_group_result is None:
                geometries = []
                try:
                    for row in item["rows"]:
                        identity = observation_identity(row)
                        if identity in run.product_geometries:
                            geometries.append(run.product_geometries[identity])
                            continue
                        path, product = run._archive(phase00, row)
                        geometry = run.product_geometries.get(identity)
                        if geometry is None:
                            geometry = _load_science_geometry(path, row, root)
                            run.product_geometries[identity] = geometry
                        geometries.append(geometry)
                        stage_b_record.setdefault("science_products", []).append(product.copy())
                    run.group_science[group_rank] = (geometries, None)
                except Exception as error:
                    run.group_science[group_rank] = (None, str(error))
                    stage_b_record.update(
                        {
                            "status": "inconclusive",
                            "failure": {"error_code": type(error).__name__, "message": str(error)},
                        }
                    )
                    record["failures"].append(
                        {
                            "stage": "stage_b_science_wcs",
                            "group_rank": group_rank,
                            "prospect_id": prospect["prospect_id"],
                            "error_code": type(error).__name__,
                            "message": str(error),
                        }
                    )
                    record["products"] = list(run.products.values())
                    run.checkpoint(
                        {
                            "event": "stage_b_science_wcs_failed",
                            "prospect_id": prospect["prospect_id"],
                            "error": str(error),
                        }
                    )
                    if isinstance(error, DiagnosticResourceError):
                        record["disposition"] = "D3"
                        record["disposition_reason"] = str(error)
                        raise _RecordedDisposition from error
                    continue
            else:
                geometries = prior_group_result[0]
            mids = [geometry.midpoint_utc for geometry in geometries]
            params = horizons_params(int(prospect["object_number"]), mids)
            try:
                truth_path, truth_evidence = run._get_truth(
                    "horizons",
                    params,
                    group_rank=group_rank,
                    object_number=int(prospect["object_number"]),
                )
                if truth_path is None:
                    raise ValueError("horizons_response_artifact_missing")
                response_bytes = truth_path.read_bytes()
                observer = verify_horizons_observer(
                    response_bytes, source_bytes=observer_bytes, source_evidence=observer_evidence
                )
                truth_rows = parse_horizons_ephemeris(
                    response_bytes,
                    expected_number=int(prospect["object_number"]),
                    requested_utc=mids,
                )
                anchor_geometry = geometries[0]
                anchor_center = anchor_geometry.wcs.pixel_to_world_values(
                    (anchor_geometry.width - 1) / 2.0,
                    (anchor_geometry.height - 1) / 2.0,
                )
                eligibility = assess_horizons_geometry(truth_rows, geometries, anchor_center)
                stage_b_record.update(
                    {
                        "status": "verified_opportunity"
                        if eligibility["verified_retained_domain_opportunity"]
                        else "checked_not_eligible",
                        "horizons": {
                            "request_url": HORIZONS_URL,
                            "parameters": [list(pair) for pair in params],
                            "response": _truth_source_record(
                                truth_path, truth_evidence, root, "horizons"
                            ),
                            "observer": "I41@399",
                            "observer_metadata": observer,
                            "coordinate_frame": "ICRF quantity 1",
                            "time_scale": "UTC exact canonical science midpoint",
                            "quantities": "1,9,36,37",
                            "exposures": [
                                {
                                    "row_identity": _row_product_identity(geometry.row),
                                    "science_sha256": geometry.digest,
                                    "midpoint_utc": geometry.midpoint_utc.isot + "Z",
                                    "midpoint_tai_mjd": float(geometry.midpoint_tai.mjd),
                                    "exptime_seconds": geometry.exptime_seconds,
                                    "timestamp_evidence": geometry.timestamp_evidence,
                                    "prediction": truth,
                                }
                                for geometry, truth in zip(geometries, truth_rows, strict=True)
                            ],
                        },
                        "eligibility": eligibility,
                    }
                )
                if eligibility["verified_retained_domain_opportunity"]:
                    record["disposition"] = "D1"
                    record["disposition_reason"] = "first_verified_retained_domain_opportunity"
                    record["first_verified_opportunity"] = {
                        "prospect_id": prospect["prospect_id"],
                        "window_id": prospect["window_id"],
                        "group_rank": group_rank,
                        "eligibility_facts": eligibility,
                    }
                    run.checkpoint(
                        {
                            "event": "first_verified_opportunity",
                            "prospect_id": prospect["prospect_id"],
                            "window_id": prospect["window_id"],
                        }
                    )
                    break
            except Exception as error:
                stage_b_record.update(
                    {
                        "status": "inconclusive",
                        "failure": {"error_code": type(error).__name__, "message": str(error)},
                    }
                )
                record["failures"].append(
                    {
                        "stage": "stage_b_horizons",
                        "group_rank": group_rank,
                        "prospect_id": prospect["prospect_id"],
                        "error_code": type(error).__name__,
                        "message": str(error),
                    }
                )
                if isinstance(error, DiagnosticResourceError):
                    record["disposition"] = "D3"
                    record["disposition_reason"] = str(error)
                    raise _RecordedDisposition from error
            run.checkpoint(
                {
                    "event": "stage_b_prospect_finished",
                    "prospect_id": prospect["prospect_id"],
                    "status": stage_b_record["status"],
                }
            )

        if record["disposition"] is None:
            record["disposition"] = diagnostic_disposition(record["stage_a"], record["stage_b"])
            unresolved = record["disposition"] == "D3"
            record["disposition_reason"] = (
                "bounded_run_has_unresolved_service_product_or_geometry_evidence"
                if unresolved
                else (
                    "first_20_ordered_prospects_exhausted_under_authorized_cap"
                    if record["unexamined_prospects"]
                    else "all_eight_groups_and_permitted_prospects_exhausted"
                )
            )
        record["status"] = record["disposition"]
    except _RecordedDisposition:
        record["status"] = record.get("disposition") or "D3"
        record["disposition"] = record.get("disposition") or "D3"
        record["disposition_reason"] = (
            record.get("disposition_reason") or "inconclusive_resource_or_service_failure"
        )
    except KeyboardInterrupt:
        record["status"] = "D3"
        record["disposition"] = "D3"
        record["disposition_reason"] = "operator_interrupted_diagnostic"
        record["failures"].append(
            {"stage": "diagnostic", "error_code": "KeyboardInterrupt", "message": "interrupted"}
        )
    except Exception as error:  # noqa: BLE001 - diagnostic boundary must persist D3 evidence.
        record["status"] = "D3"
        record["disposition"] = "D3"
        record["disposition_reason"] = str(error)
        record["failures"].append(
            {"stage": "diagnostic", "error_code": type(error).__name__, "message": str(error)}
        )
    finally:
        record["finished_at_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        record["products"] = list(run.products.values())
        run.checkpoint({"event": "diagnostic_finished", "disposition": record["disposition"]})
        if run.archive_client is not None:
            run.archive_client = None
        if run.truth_client is not None:
            run.truth_client.close()
    return record


def _verified_historical_204_groups(root: Path) -> tuple[dict, list[dict]]:
    """Verify the six immutable historical SkyBoT 204s without repeating them."""
    path = root / HISTORICAL_DIAGNOSTIC_DIRECTORY
    events_path = path.with_name("events.jsonl")
    if sha256_file(path)[0] != HISTORICAL_DIAGNOSTIC_SHA256:
        raise ValueError("historical_retained_diagnostic_digest_mismatch")
    if sha256_file(events_path)[0] != HISTORICAL_EVENTS_SHA256:
        raise ValueError("historical_retained_diagnostic_events_digest_mismatch")
    prior = json.loads(path.read_text("utf-8"))
    expected_ranks = [28, 46, 47, 48, 50, 52]
    interpreted = []
    for rank in expected_ranks:
        group = next((item for item in prior["stage_a"] if item["rank"] == rank), None)
        request = next(
            (
                item
                for item in prior["truth_requests"]
                if item.get("service") == "skybot" and item.get("group_rank") == rank
            ),
            None,
        )
        evidence = (request or {}).get("attempt_evidence", [])
        attempts = evidence[0].get("attempts", []) if evidence else []
        if (
            group is None
            or group.get("window_id") is None
            or not request
            or request.get("status") != "failed"
            or len(attempts) != 1
            or attempts[0].get("status") != 204
            or attempts[0].get("bytes") != 0
            or request.get("request_url") != SKYBOT_URL
        ):
            raise ValueError(f"historical_skybot_204_evidence_invalid:{rank}")
        interpreted.append(
            {
                "rank": rank,
                "window_id": group["window_id"],
                "request_key": hashlib.sha256(
                    json.dumps(
                        [request["request_url"], request["request_params"]],
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest(),
                "http_status": 204,
                "response_bytes": 0,
                "semantic_interpretation": "complete_empty_http_204",
                "interpretation_source": "https://ssp.imcce.fr/webservices/skybot/release_notes/",
                "requeried": False,
            }
        )
    return prior, interpreted


def run_skybot_204_retry(
    root: Path,
    census_path: Path,
    *,
    archive_transport=None,
    truth_transport=None,
) -> dict:
    """Run only the reviewer-authorized fresh retry for census ranks 25 and 45."""
    root = root.resolve()
    census_path = census_path.resolve(strict=True)
    run_dir = root / RETRY_DIRECTORY
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError("skybot_204_retry_already_started; preserve existing attempt")
    run_dir.mkdir(parents=True)
    run = _DiagnosticRun(
        root,
        run_dir,
        census_path,
        archive_transport=archive_transport,
        truth_transport=truth_transport,
        mode="retry",
    )
    record = run.record
    record.update(
        {
            "schema_name": "phase03_retained_domain_skybot_204_retry",
            "execution_id": "skybot-204-retry-01",
            "historical_diagnostic": {
                "path": HISTORICAL_DIAGNOSTIC_DIRECTORY.as_posix(),
                "sha256": HISTORICAL_DIAGNOSTIC_SHA256,
                "events_sha256": HISTORICAL_EVENTS_SHA256,
            },
            "historical_interpretation": [],
            "stage_a": [],
            "ordered_prospects": [],
            "stage_b": [],
            "no_detector_or_linker_executed": True,
            "masks_or_difference_products_used": False,
            "blind_benchmark_or_scoring_performed": False,
            "metadata_census_requests": 0,
        }
    )
    try:
        _historical, record["historical_interpretation"] = _verified_historical_204_groups(root)
        if sha256_file(census_path)[0] != CENSUS_SHA256:
            raise ValueError("retained_census_digest_mismatch")
        census = json.loads(census_path.read_text("utf-8"))
        if (
            not isinstance(census, dict)
            or census.get("schema_name") != "phase02_expanded_metadata_census"
            or census.get("schema_version") != 1
            or census.get("plan_id") != "phase-02"
            or census.get("plan_sha256") != CENSUS_PLAN_SHA256
            or census.get("failures") != []
            or census.get("products_downloaded") != 0
            or not isinstance(census.get("rows"), list)
        ):
            raise ValueError("retained_census_schema_invalid")
        selected = select_authorized_groups(census["rows"], expected_groups=RETRY_GROUPS)
        phase00 = load_phase00_config(root / "configs/phase00.toml", root)
        phase02 = load_phase02_config(root / "configs/phase02/detect-link.toml", root)
        phase03 = load_benchmark_config(root / "configs/phase03/benchmark.toml", root)
        if (
            sha256_file(root / phase03.raw["engine"]["config_path"])[0]
            != phase03.raw["engine"]["config_sha256"]
            or int(phase02.values["preparation"]["roi_pixels"]) != ROI_PIXELS
            or int(phase03.raw["selection"]["central_roi_margin_px"]) != ROI_MARGIN_PIXELS
            or int(phase02.values["linking"]["min_members"]) != MIN_MEMBERS
            or float(phase02.values["linking"]["min_span_minutes"]) != MIN_SPAN_MINUTES
            or float(phase02.values["linking"]["min_speed_arcsec_min"]) != MIN_SPEED_ARCSEC_PER_MIN
            or float(phase02.values["linking"]["max_speed_arcsec_min"]) != MAX_SPEED_ARCSEC_PER_MIN
        ):
            raise ValueError("accepted_phase02_geometry_or_motion_cuts_mismatch")
        census_copy = run_dir / "retained-census.json"
        census_copy.write_bytes(census_path.read_bytes())
        record.update(
            {
                "source_census": {
                    "path": RETRY_DIRECTORY.joinpath("retained-census.json").as_posix(),
                    "sha256": CENSUS_SHA256,
                    "size_bytes": census_copy.stat().st_size,
                    "retained_metadata_query_count": len(census.get("queries", [])),
                    "new_metadata_queries": 0,
                },
                "code_identity": source_identity(root),
                "environment": environment_identity(root),
                "phase00_config_sha256": sha256_file(root / "configs/phase00.toml")[0],
                "phase02_engine_config_sha256": phase02.normalized_sha256,
                "phase03_benchmark_config_sha256": phase03.sha256,
                "selection_policy": {
                    "authorized_ranks": [25, 45],
                    "group_order": "ascending retained-census rank",
                    "window_policy": "exact first deterministic cadence-qualified window only",
                    "no_substitutions_or_new_census": True,
                    "truth_or_image_outcome_selection": False,
                    "stage_a_roi": "accepted Phase 02 central 1024x1024 anchor-centered crop with 20-pixel margin",
                    "observer": "I41",
                },
            }
        )
        record["selected_groups"] = [
            {
                "rank": item["rank"],
                "group": item["group"],
                "window_id": item["window_id"],
                "exposures": [
                    {
                        "row_identity": _row_product_identity(row),
                        "observation_identity": list(observation_identity(row)),
                        "obsjd": row["obsjd"],
                        "obsdate": row["obsdate"],
                        "exptime_metadata_seconds": row["exptime"],
                        "science_url": ScienceExposure(row).product_url_for("science"),
                    }
                    for row in item["rows"]
                ],
                "skipped_intervening_exposures": _skipped_rows(item["rows"], groups=census["rows"]),
            }
            for item in selected
        ]
        _observer_bytes, observer_evidence = load_i41_observatory_source(root)
        record["i41_observer_source"] = {
            "sha256": observer_evidence["sha256"],
            "size_bytes": observer_evidence["size_bytes"],
            "source_uri": observer_evidence["source_uri"],
            "source_documentation_uri": observer_evidence["source_documentation_uri"],
            "path": "data/reference/mpc-observatory-codes.json",
        }
        run.checkpoint(
            {"event": "retry_started", "authorized_ranks": [25, 45], "new_census_queries": 0}
        )
        for item in selected:
            run._deadline_check()
            group_record = {
                "rank": item["rank"],
                "group": item["group"],
                "window_id": item["window_id"],
                "status": "running",
                "science_products": [],
                "skybot": None,
                "prospects": [],
            }
            record["stage_a"].append(group_record)
            try:
                first_row = item["rows"][0]
                _path, product = run._archive(phase00, first_row)
                geometry = run.product_geometries[observation_identity(first_row)]
                cone = skybot_cone(geometry.wcs, (geometry.height, geometry.width), item["rows"])
                group_record["science_products"].append(product.copy())
                group_record["first_science_geometry"] = {
                    "artifact_sha256": product["sha256"],
                    "selected_image_hdu": geometry.hdu_index,
                    "shape_yx": [geometry.height, geometry.width],
                    "roi": _roi_geometry(geometry.wcs, (geometry.height, geometry.width)),
                    "timestamp_evidence": geometry.timestamp_evidence,
                    "canonical_start_utc": geometry.timestamp_evidence.get("normalized_utc"),
                    "exptime_seconds": geometry.exptime_seconds,
                }
                params = skybot_params(
                    Time(cone["epoch_utc"].removesuffix("Z"), format="isot", scale="utc"),
                    cone["center_icrs_deg"][0],
                    cone["center_icrs_deg"][1],
                    cone["radius_deg"],
                )
                truth_path, truth_evidence = run._get_truth(
                    "skybot", params, group_rank=item["rank"]
                )
                if truth_evidence.get("response_semantics") == "complete_empty_http_204":
                    sky_rows = []
                    skybot_status = "complete_empty_http_204"
                else:
                    if truth_path is None:
                        raise ValueError("skybot_nonempty_response_artifact_missing")
                    response_bytes = truth_path.read_bytes()
                    if len(response_bytes) >= MAX_RESPONSE_BYTES:
                        raise ValueError("skybot_response_at_maximum_byte_size_inconclusive")
                    sky_rows = parse_skybot(response_bytes)
                    skybot_status = "complete_response" if sky_rows else "complete_empty_http_200"
                prospects = screen_skybot_rows(sky_rows, cone)
                group_record["skybot"] = {
                    "status": skybot_status,
                    "request": {
                        "url": SKYBOT_URL,
                        "parameters": [list(pair) for pair in params],
                        "epoch_utc": cone["epoch_utc"],
                        "observer": "I41",
                        "asteroid_filter": "-objFilter=100",
                        "coordinate_system": "EQJ2000",
                        "positional_error_filter": "-filter=0",
                    },
                    "response": _truth_source_record(truth_path, truth_evidence, root, "skybot"),
                    "numbered_asteroid_rows": len(sky_rows),
                    "prospect_count": len(prospects),
                    "cone": cone,
                }
                group_record["prospects"] = prospects
                group_record["status"] = (
                    "prospects_found"
                    if prospects
                    else "diagnostic_negative_within_returned_response"
                )
                for prospect in prospects:
                    record["ordered_prospects"].append(
                        {
                            "group_rank": item["rank"],
                            "window_id": item["window_id"],
                            "object_number": prospect["number"],
                            "prospect_id": hashlib.sha256(
                                f"phase03-skybot-204-retry|{item['rank']}|{item['window_id']}|{prospect['number']}".encode()
                            ).hexdigest()[:24],
                            "screen": prospect,
                        }
                    )
            except Exception as error:  # noqa: BLE001 - bounded diagnostic persists failures.
                group_record["status"] = "inconclusive"
                group_record["failure"] = {
                    "error_code": type(error).__name__,
                    "message": str(error),
                }
                record["failures"].append(
                    {
                        "stage": "stage_a",
                        "group_rank": item["rank"],
                        "window_id": item["window_id"],
                        "error_code": type(error).__name__,
                        "message": str(error),
                    }
                )
                if isinstance(error, DiagnosticResourceError) and "combined_active_time" in str(
                    error
                ):
                    record["disposition_reason"] = str(error)
                    run.checkpoint({"event": "active_time_cap_reached", "rank": item["rank"]})
                    break
            record["products"] = list(run.products.values())
            run.checkpoint(
                {
                    "event": "retry_stage_a_group_finished",
                    "rank": item["rank"],
                    "status": group_record["status"],
                    "prospects": len(group_record["prospects"]),
                }
            )

        ordered = sorted(
            record["ordered_prospects"],
            key=lambda entry: (int(entry["group_rank"]), int(entry["object_number"])),
        )
        record["ordered_prospects"] = ordered
        permitted, record["unexamined_prospects"] = first_twenty_prospects(ordered)
        group_by_rank = {item["rank"]: item for item in selected}
        try:
            _observer_bytes, observer_evidence = load_i41_observatory_source(root)
        except Exception as error:  # noqa: BLE001 - observer source failure is a D3 record.
            record["failures"].append(
                {"stage": "i41_source", "error_code": type(error).__name__, "message": str(error)}
            )
            permitted = []
        for sequence, prospect in enumerate(permitted, 1):
            try:
                run._deadline_check()
            except DiagnosticResourceError as error:
                record["failures"].append(
                    {"stage": "stage_b", "error_code": type(error).__name__, "message": str(error)}
                )
                record["disposition_reason"] = str(error)
                break
            rank = int(prospect["group_rank"])
            item = group_by_rank[rank]
            stage_b = {
                "prospect_id": prospect["prospect_id"],
                "group_rank": rank,
                "window_id": prospect["window_id"],
                "object_number": int(prospect["object_number"]),
                "ordered_prospect_index": sequence,
                "status": "running",
            }
            record["stage_b"].append(stage_b)
            prior_group = run.group_science.get(rank)
            if prior_group is None:
                try:
                    geometries = []
                    for row in item["rows"]:
                        identity = observation_identity(row)
                        if identity in run.product_geometries:
                            geometries.append(run.product_geometries[identity])
                            continue
                        _science_path, product = run._archive(phase00, row)
                        geometry = run.product_geometries[identity]
                        geometries.append(geometry)
                        stage_b.setdefault("science_products", []).append(product.copy())
                    run.group_science[rank] = (geometries, None)
                except Exception as error:  # noqa: BLE001 - preserve this prospect failure.
                    run.group_science[rank] = (None, str(error))
                    stage_b.update(
                        {
                            "status": "inconclusive",
                            "failure": {"error_code": type(error).__name__, "message": str(error)},
                        }
                    )
                    record["failures"].append(
                        {
                            "stage": "stage_b_science_wcs",
                            "group_rank": rank,
                            "prospect_id": prospect["prospect_id"],
                            "error_code": type(error).__name__,
                            "message": str(error),
                        }
                    )
                    record["products"] = list(run.products.values())
                    run.checkpoint(
                        {
                            "event": "retry_stage_b_wcs_failed",
                            "prospect_id": prospect["prospect_id"],
                        }
                    )
                    continue
            else:
                geometries = prior_group[0]
            mids = [geometry.midpoint_utc for geometry in geometries]
            params = horizons_params(int(prospect["object_number"]), mids)
            try:
                truth_path, truth_evidence = run._get_truth(
                    "horizons",
                    params,
                    group_rank=rank,
                    object_number=int(prospect["object_number"]),
                )
                if truth_path is None:
                    raise ValueError("horizons_response_artifact_missing")
                response_bytes = truth_path.read_bytes()
                verify_horizons_observer(
                    response_bytes, source_bytes=_observer_bytes, source_evidence=observer_evidence
                )
                truth_rows = parse_horizons_ephemeris(
                    response_bytes,
                    expected_number=int(prospect["object_number"]),
                    requested_utc=mids,
                )
                anchor = geometries[0].wcs.pixel_to_world_values(
                    (geometries[0].width - 1) / 2.0,
                    (geometries[0].height - 1) / 2.0,
                )
                eligibility = assess_horizons_geometry(truth_rows, geometries, anchor)
                stage_b.update(
                    {
                        "status": "verified_opportunity"
                        if eligibility["verified_retained_domain_opportunity"]
                        else "checked_not_eligible",
                        "horizons": {
                            "request_url": HORIZONS_URL,
                            "parameters": [list(pair) for pair in params],
                            "response": _truth_source_record(
                                truth_path, truth_evidence, root, "horizons"
                            ),
                            "observer": "I41@399",
                            "coordinate_frame": "ICRF quantity 1",
                            "time_scale": "UTC exact canonical science midpoint",
                            "quantities": "1,9,36,37",
                            "exposures": [
                                {
                                    "row_identity": _row_product_identity(geometry.row),
                                    "science_sha256": geometry.digest,
                                    "midpoint_utc": geometry.midpoint_utc.isot + "Z",
                                    "midpoint_tai_mjd": float(geometry.midpoint_tai.mjd),
                                    "exptime_seconds": geometry.exptime_seconds,
                                    "timestamp_evidence": geometry.timestamp_evidence,
                                    "prediction": truth,
                                }
                                for geometry, truth in zip(geometries, truth_rows, strict=True)
                            ],
                        },
                        "eligibility": eligibility,
                    }
                )
                if eligibility["verified_retained_domain_opportunity"]:
                    record["disposition"] = "D1"
                    record["disposition_reason"] = "first_verified_retained_domain_opportunity"
                    record["first_verified_opportunity"] = {
                        "prospect_id": prospect["prospect_id"],
                        "window_id": prospect["window_id"],
                        "group_rank": rank,
                        "object_number": int(prospect["object_number"]),
                        "eligibility_facts": eligibility,
                    }
                    run.checkpoint(
                        {
                            "event": "first_verified_opportunity",
                            "prospect_id": prospect["prospect_id"],
                        }
                    )
                    break
            except Exception as error:  # noqa: BLE001 - preserve this truth request failure.
                stage_b.update(
                    {
                        "status": "inconclusive",
                        "failure": {"error_code": type(error).__name__, "message": str(error)},
                    }
                )
                record["failures"].append(
                    {
                        "stage": "stage_b_horizons",
                        "group_rank": rank,
                        "prospect_id": prospect["prospect_id"],
                        "error_code": type(error).__name__,
                        "message": str(error),
                    }
                )
            run.checkpoint(
                {
                    "event": "retry_stage_b_prospect_finished",
                    "prospect_id": prospect["prospect_id"],
                    "status": stage_b["status"],
                }
            )

        if record["disposition"] is None:
            stage_a_complete = len(record["stage_a"]) == 2 and all(
                item["status"]
                in ("diagnostic_negative_within_returned_response", "prospects_found")
                for item in record["stage_a"]
            )
            stage_b_complete = all(
                item["status"] == "checked_not_eligible" for item in record["stage_b"]
            )
            if (
                stage_a_complete
                and stage_b_complete
                and record["unexamined_prospects"] == 0
                and len(record["historical_interpretation"]) == 6
            ):
                record["disposition"] = "D2"
                record["disposition_reason"] = (
                    "all_eight_retained_groups_exhausted_without_verified_opportunity"
                )
            else:
                record["disposition"] = "D3"
                record["disposition_reason"] = (
                    record["disposition_reason"]
                    or "one_or_more_authorized_groups_or_prospects_remain_unresolved"
                )
        record["status"] = record["disposition"]
    except KeyboardInterrupt:
        record["status"] = "D3"
        record["disposition"] = "D3"
        record["disposition_reason"] = "operator_interrupted_retry_execution"
        record["failures"].append(
            {"stage": "diagnostic", "error_code": "KeyboardInterrupt", "message": "interrupted"}
        )
    except Exception as error:  # noqa: BLE001 - persist bounded failures as D3 evidence.
        record["status"] = "D3"
        record["disposition"] = "D3"
        record["disposition_reason"] = str(error)
        record["failures"].append(
            {"stage": "diagnostic", "error_code": type(error).__name__, "message": str(error)}
        )
    finally:
        record["finished_at_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        record["products"] = list(run.products.values())
        run.checkpoint({"event": "retry_finished", "disposition": record["disposition"]})
        if run.truth_client is not None:
            run.truth_client.close()
    return record


class _RecordedDisposition(Exception):
    """Abort a branch after a separately recorded terminal diagnostic outcome."""


def _skipped_rows(window: list[dict], *, groups: list[dict]) -> list[dict]:
    """Record intervening same-group rows omitted by temporal thinning."""
    if not window:
        return []
    target = _group_key(window[0])
    same = [row for row in groups if _group_key(row) == target]
    same.sort(key=lambda row: (float(row["obsjd"]), observation_identity(row), str(row["pid"])))
    indexes = {observation_identity(row): index for index, row in enumerate(same)}
    chosen = [indexes[observation_identity(row)] for row in window]
    skipped = []
    for left, right in itertools.pairwise(chosen):
        for row in same[left + 1 : right]:
            skipped.append({"row_identity": _row_product_identity(row), "obsjd": row["obsjd"]})
    return skipped
