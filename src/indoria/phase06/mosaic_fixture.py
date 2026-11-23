"""Pixel-backed, multi-quadrant feasibility fixture for the Phase 06 sequence.

This module is synthetic engineering evidence only.  It creates local cutouts
whose WCS slices are taken from independent detector-scale ZTF-like products;
the full detector footprints, not the cutouts, drive metadata selection.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS, Sip
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull, Delaunay, QhullError

from indoria.phase06.acceptance_truth import (
    ACCEPTANCE_ORIGIN_TIME,
    RECIPE_ID,
    AcceptanceTruthSelection,
    SceneLayout,
    SealedOriginalMeasurements,
    build_original_measurement_realization,
    measurement_noise_matrix,
    original_shutter_search_positions,
    stream_seed,
)
from indoria.phase06.chronology import EVENT_ORDER, Phase06StageLedger, verify_stage_ledger
from indoria.phase06.contracts import StageOrderError, canonical_sha256
from indoria.phase06.corridor_search import (
    compare_complete_unions,
    complete_union_area_deg2,
    run_corridor_set_search,
    select_whole_set_null_mode,
    translated_offsets_for_set,
)
from indoria.phase06.corridor_set import (
    BlockRequestInput,
    CorridorSet,
    FamilyIdentity,
    RequestPlan,
    SkyOffsetChart,
    apply_area_limits,
    build_corridor_set,
    corridor_set_digest,
    family_geometry_from_link_prediction,
    family_geometry_from_prediction,
    guard_corridor_computation,
    leaf_slot_discs,
    plan_stage_requests,
    positive_fixture_completeness,
)
from indoria.phase06.ephemeris import DynamicsAssets
from indoria.phase06.feasibility import (
    SearchResult,
    SyntheticNight,
    _leave_one_out,
    _prediction_corridor,
    _prediction_pixel,
    _stage2_translated_nulls,
    _wcs_footprint,
    run_night_search,
    select_first_qualifying_stage1_night,
)
from indoria.phase06.full_product import (
    DETECTOR_SHAPE_YX as FULL_DETECTOR_SHAPE_YX,
)
from indoria.phase06.full_product import (
    EDGE_EROSION_PX,
    LegacyCropSupportError,
    QualifiedSupport,
    derive_qualified_support,
    hull_inside_band,
    interpolate_band,
    knot_mapping,
    native_noise_image,
    plant_gaussian,
    register_to_common_grid,
    require_pixel_derived_support,
)
from indoria.phase06.geometry import (
    EnsembleBundle,
    FootprintAlternative,
    NullMode,
    Rect,
    SlotPrediction,
    choose_stage2_date,
    select_joint_product_set,
    select_stage1_null_mode,
)
from indoria.phase06.initial_modes import (
    InitialModePrediction,
    common_mode_compatibility,
    mode_summary,
    propagate_initial_modes,
)
from indoria.phase06.null_feasibility_truth import ORIGINAL_MINUTES
from indoria.phase06.null_geometry import diagnose_stage1_null_geometry
from indoria.phase06.physical import AstrometryBatch
from indoria.phase06.physical_ensemble import (
    FROZEN_NUMERICAL_CONSTANTS,
    modes_consistent_with_measurements,
    original_family_slot_union,
    recompute_prediction_digest,
    refit_link,
    screen_original,
    seal_stage2_prediction,
)
from indoria.phase06.physical_truth import (
    MOVER_SPECIFICATION,
    PhysicalMoverTruth,
    SealedStateTruth,
    physical_epoch,
)

# Diagnostic hook: when set, called as ``probe(name, payload)`` at fixed points of the Stage-I
# section of the full sequential fixture; a truthy return stops the run early. Never set by
# production code.
_STAGE_PROBE: Any = None

DETECTOR_SHAPE_YX = (3072, 3080)
DETECTOR_SCALE_ARCSEC = 1.0124
LOCAL_SIZE = 512
LOCAL_SCALE_ARCSEC = 1.0124
REFERENCE_COUNT = 48


def _legacy_crop_support_rect() -> Rect:
    """512-pixel crop rectangle of the LEGACY diagnostic fixtures only.

    It is not support for a detector-sized product: the acceptance path derives support from
    processed pixels (``full_product.QualifiedSupport``) and never calls this function.
    """
    half_width_deg = ((LOCAL_SIZE - 1) / 2.0) * LOCAL_SCALE_ARCSEC / 3600.0
    return Rect(-half_width_deg, half_width_deg, -half_width_deg, half_width_deg)


@dataclass(frozen=True)
class GaiaFit:
    passed: bool
    fit_count: int
    holdout_count: int
    fit_by_quadrant: dict[str, int]
    holdout_by_quadrant: dict[str, int]
    full_rank: bool
    fit_hull_contains: bool
    holdout_hull_contains: bool
    holdout_radial_rms_arcsec: float | None
    holdout_median_radial_arcsec: float | None
    covariance_aware: bool
    source_ids: tuple[str, ...]
    failure: str | None
    # Chart offsets (arcsec, relative to the calibration centre) of the fit / holdout reference
    # sets; the validated reference hulls used by pixel qualification. None when not evaluated.
    fit_points: np.ndarray | None = field(default=None, compare=False, repr=False)
    hold_points: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class TangentPlaneDiagnosticMode:
    seed_id: str
    east_parameters: np.ndarray
    north_parameters: np.ndarray
    east_north_covariance: np.ndarray
    chi2_original: float
    stage1_chi2_by_epoch: tuple[float, ...]
    residual_chi2_total: float


@dataclass
class SyntheticQuadrantProduct:
    product_id: str
    shutter_id: str
    field_id: int
    quadrant: int
    midpoint_utc: datetime
    detector_shape_yx: tuple[int, int]
    footprint: Rect
    detector_wcs: WCS
    crop_wcs: WCS
    image: np.ndarray
    mask: np.ndarray
    reference_rows: tuple[dict[str, Any], ...]
    static_source_xy: tuple[float, float]


@dataclass(frozen=True)
class NightFixture:
    date: str
    night: SyntheticNight
    products: tuple[SyntheticQuadrantProduct, ...]
    selected_product_ids: tuple[str, ...]
    selection_core_count: int
    ranked_core_ids: tuple[tuple[str, ...], ...]
    support_areas_deg2: dict[str, float]
    calibration: tuple[GaiaFit, ...]
    metadata_corridor: Rect
    candidate_pairs_considered: int
    expanded_set_count: int
    qualified_supports: tuple[QualifiedSupport, ...] = ()


@dataclass(frozen=True)
class LatentInjectionTruth:
    """Generator-only truth; never passed to fitting, search or selection code."""

    positions_arcsec: tuple[tuple[float, float], ...]
    target_pixel_by_product: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class GeneratedNight:
    """The generator's split output: observable fixture plus sealed latent truth."""

    search_fixture: NightFixture
    latent_truth: LatentInjectionTruth


@dataclass(frozen=True)
class SyntheticPhase05Measurements:
    """Synthetic frozen observations exposed to the Phase-06 search process."""

    times_min: np.ndarray
    east_arcsec: np.ndarray
    north_arcsec: np.ndarray
    sigma_arcsec: np.ndarray


def _simulate_phase05_measurements(
    times_min: tuple[float, ...],
    latent_positions_arcsec: tuple[tuple[float, float], ...],
    *,
    seed: int,
    sigma_arcsec: float = 0.25,
) -> SyntheticPhase05Measurements:
    """Simulate a frozen measurement table from generated photons/state."""

    if len(times_min) != len(latent_positions_arcsec):
        raise ValueError("synthetic measurements must map to every planted epoch")
    rng = np.random.default_rng(seed)
    values = np.asarray(latent_positions_arcsec, dtype=np.float64)
    noise = rng.normal(0.0, sigma_arcsec, size=values.shape)
    measured = values + noise
    return SyntheticPhase05Measurements(
        np.asarray(times_min, dtype=np.float64),
        measured[:, 0],
        measured[:, 1],
        np.full(len(times_min), sigma_arcsec, dtype=np.float64),
    )


def _world_at_offset(
    origin: tuple[float, float], east_arcsec: float, north_arcsec: float
) -> tuple[float, float]:
    center = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg, frame="icrs")
    point = center.spherical_offsets_by(east_arcsec * u.arcsec, north_arcsec * u.arcsec)
    return float(point.ra.deg), float(point.dec.deg)


def _offset_from_origin(origin: tuple[float, float], ra: float, dec: float) -> tuple[float, float]:
    center = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg, frame="icrs")
    point = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    east, north = center.spherical_offsets_to(point)
    return float(east.to_value(u.arcsec)), float(north.to_value(u.arcsec))


def _legacy_tangent_plane_trajectory(minutes_from_epoch: float) -> tuple[float, float]:
    """Retired straight-line tangent-plane mover (physically incompatible; evidence only)."""

    t = float(minutes_from_epoch)
    return 1.2 * t + 0.5e-6 * t * t, 0.32 * t - 0.2e-6 * t * t


def _make_detector_wcs(center_ra_dec: tuple[float, float]) -> WCS:
    height, width = DETECTOR_SHAPE_YX
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    wcs.wcs.crpix = [(width + 1.0) / 2.0, (height + 1.0) / 2.0]
    wcs.wcs.crval = list(center_ra_dec)
    cosine = math.cos(math.radians(center_ra_dec[1]))
    scale = DETECTOR_SCALE_ARCSEC / 3600.0
    wcs.wcs.cd = np.array([[-scale / cosine, 0.0], [0.0, scale]])
    wcs.wcs.radesys = "ICRS"
    # A small fifth-order edge term represents the verified difference between the
    # central ~1.012 arcsec/pixel scale and the retained ~0.89 degree tangent
    # footprint widths. It preserves the native detector dimensions and local
    # central scale rather than scaling a small fake image into a camera.
    a = np.zeros((6, 6), dtype=np.float64)
    b = np.zeros((6, 6), dtype=np.float64)
    a[5, 0] = 6.45e-15
    b[0, 5] = 7.4e-15
    wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix.copy())
    return wcs


def _fixture_footprint_alternatives(
    date: str,
    origin_ra_dec: tuple[float, float],
    nominal_center_arcsec: tuple[float, float],
    *,
    local_times: tuple[float, ...] = tuple(7.5 + 15.0 * index for index in range(6)),
) -> tuple[FootprintAlternative, ...]:
    """Sealed 24-product synthetic ZTF metadata roster shared by fixture/study paths."""
    if len(local_times) != 6 or not all(math.isfinite(value) for value in local_times):
        raise ValueError("fixture footprint roster requires six finite shutter midpoints")
    alternatives: list[FootprintAlternative] = []
    quad_offsets = ((-0.06, 0.0), (0.06, 0.0), (0.0, -0.06), (0.0, 0.06))
    for shutter, local_time in enumerate(local_times):
        for q in range(1, 5):
            mapped_dx, mapped_dy = quad_offsets[(q - 1 + shutter) % 4]
            drift_x = ((shutter % 3) - 1) * 0.002
            drift_y = (((shutter + 1) % 3) - 1) * 0.002
            center_east = nominal_center_arcsec[0] + (mapped_dx + drift_x) * 3600.0
            center_north = nominal_center_arcsec[1] + (mapped_dy + drift_y) * 3600.0
            ra, dec = _world_at_offset(origin_ra_dec, center_east, center_north)
            wcs = _make_detector_wcs((ra, dec))
            footprint_local = _wcs_footprint(wcs, DETECTOR_SHAPE_YX)
            corners = (
                (footprint_local.x_min_deg, footprint_local.y_min_deg),
                (footprint_local.x_min_deg, footprint_local.y_max_deg),
                (footprint_local.x_max_deg, footprint_local.y_min_deg),
                (footprint_local.x_max_deg, footprint_local.y_max_deg),
            )
            rel_corners = []
            for ex, ny in corners:
                corner_world = _world_at_offset((ra, dec), ex * 3600.0, ny * 3600.0)
                rel_corners.append(_offset_from_origin(origin_ra_dec, *corner_world))
            rect = Rect(
                min(point[0] for point in rel_corners) / 3600.0 - nominal_center_arcsec[0] / 3600.0,
                max(point[0] for point in rel_corners) / 3600.0 - nominal_center_arcsec[0] / 3600.0,
                min(point[1] for point in rel_corners) / 3600.0 - nominal_center_arcsec[1] / 3600.0,
                max(point[1] for point in rel_corners) / 3600.0 - nominal_center_arcsec[1] / 3600.0,
            )
            alternatives.append(
                FootprintAlternative(
                    shutter_id=f"{date}-s{shutter}",
                    product_id=f"{date}-f{200 + ((shutter + q) % 5)}-q{q}-s{shutter}",
                    utc_midpoint_minutes=local_time,
                    field_id=200 + ((shutter + q) % 5),
                    quadrant=q,
                    footprint=rect,
                )
            )
    return tuple(alternatives)


def _slice_wcs(
    detector_wcs: WCS, target_ra_dec: tuple[float, float]
) -> tuple[WCS, tuple[float, float]]:
    px, py = detector_wcs.world_to_pixel_values(*target_ra_dec)
    x0 = float(px) - (LOCAL_SIZE - 1) / 2.0
    y0 = float(py) - (LOCAL_SIZE - 1) / 2.0
    crop = copy.deepcopy(detector_wcs)
    crop.wcs.crpix = [crop.wcs.crpix[0] - x0, crop.wcs.crpix[1] - y0]
    if crop.sip is not None:
        crop.sip = Sip(
            crop.sip.a,
            crop.sip.b,
            crop.sip.ap,
            crop.sip.bp,
            crop.wcs.crpix.copy(),
        )
    target_local = crop.world_to_pixel_values(*target_ra_dec)
    return crop, (float(target_local[0]), float(target_local[1]))


def _reference_grid(
    origin: tuple[float, float],
    center_offset_arcsec: tuple[float, float],
    product_id: str,
) -> tuple[tuple[str, float, float, int], ...]:
    rows = []
    # Interleaved sky quadrants make the every-third holdout spatially balanced.
    for index in range(REFERENCE_COUNT):
        quadrant = index % 4
        sx = -1.0 if quadrant in (0, 2) else 1.0
        sy = -1.0 if quadrant in (0, 1) else 1.0
        within = index // 4
        east = sx * (70.0 + 40.0 * ((within * 5) % 4))
        north = sy * (68.0 + 36.0 * ((within * 3) % 4))
        ra, dec = _world_at_offset(
            origin, center_offset_arcsec[0] + east, center_offset_arcsec[1] + north
        )
        product_tag = hashlib.sha256(product_id.encode()).hexdigest()[:10]
        rows.append((f"gaia-{product_tag}-{index:03d}", ra, dec, index))
    return tuple(rows)


def _add_gaussian(
    image: np.ndarray, x: float, y: float, amplitude: float, sigma: float = 1.1
) -> None:
    if not (-5 < x < image.shape[1] + 5 and -5 < y < image.shape[0] + 5):
        return
    radius = 5
    ix0, iy0 = round(x), round(y)
    for iy in range(max(0, iy0 - radius), min(image.shape[0], iy0 + radius + 1)):
        for ix in range(max(0, ix0 - radius), min(image.shape[1], ix0 + radius + 1)):
            image[iy, ix] += amplitude * math.exp(-((ix - x) ** 2 + (iy - y) ** 2) / (2 * sigma**2))


def _propagated_reference(
    row: tuple[str, float, float, int], exposure_utc: datetime, origin: tuple[float, float]
) -> tuple[str, float, float, int, np.ndarray]:
    source_id, ra, dec, random_index = row
    # Proper motion and parallax are explicit, and their covariance is propagated
    # to the observation epoch rather than discarded.
    dt_years = (exposure_utc - datetime(2016, 1, 1, tzinfo=UTC)).total_seconds() / (
        365.25 * 86400.0
    )
    pm_east_mas_yr = (int(source_id[-3:]) % 7 - 3) * 1.5
    pm_north_mas_yr = (int(source_id[-3:]) % 5 - 2) * 1.2
    east, north = _offset_from_origin(origin, ra, dec)
    east += pm_east_mas_yr * dt_years / 1000.0
    north += pm_north_mas_yr * dt_years / 1000.0
    obs_ra, obs_dec = _world_at_offset(origin, east, north)
    pos_sigma_arcsec = 0.035
    pm_sigma_mas_yr = 0.08
    covariance_5 = np.diag(
        [pos_sigma_arcsec**2, pos_sigma_arcsec**2, pm_sigma_mas_yr**2, pm_sigma_mas_yr**2, 0.1**2]
    )
    covariance = propagate_reference_covariance(covariance_5, dt_years)
    return source_id, obs_ra, obs_dec, random_index, covariance


def _reference_rows_for_product(
    *,
    origin_ra_dec: tuple[float, float],
    calibration_center_arcsec: tuple[float, float],
    product_id: str,
    midpoint_utc: datetime,
    crop_wcs: WCS,
    seed: int,
) -> tuple[tuple[dict[str, Any], tuple[float, float]], ...]:
    """Build the fixture's deterministic propagated reference rows without image pixels."""
    result = []
    for source_id, ra, dec, random_index in _reference_grid(
        origin_ra_dec, calibration_center_arcsec, product_id
    ):
        propagated = _propagated_reference(
            (source_id, ra, dec, random_index), midpoint_utc, origin_ra_dec
        )
        _, ref_ra, ref_dec, _, propagated_covariance = propagated
        x, y = crop_wcs.world_to_pixel_values(ref_ra, ref_dec)
        if not (8 <= x < LOCAL_SIZE - 8 and 8 <= y < LOCAL_SIZE - 8):
            continue
        quadrant_bin = f"q{(0 if x < LOCAL_SIZE / 2 else 1) + (0 if y < LOCAL_SIZE / 2 else 2)}"
        rng_xy = np.random.default_rng(seed ^ random_index)
        measured_x = float(x + rng_xy.normal(0, 0.025))
        measured_y = float(y + rng_xy.normal(0, 0.025))
        expected_east, expected_north = _offset_from_origin(origin_ra_dec, ref_ra, ref_dec)
        covariance_5 = np.diag([0.035**2, 0.035**2, 0.08**2, 0.08**2, 0.1**2])
        row = {
            "source_id": source_id,
            "random_index": random_index,
            "x": measured_x,
            "y": measured_y,
            "east_arcsec": expected_east - calibration_center_arcsec[0],
            "north_arcsec": expected_north - calibration_center_arcsec[1],
            "quadrant_bin": quadrant_bin,
            "propagated_covariance_arcsec2": propagated_covariance
            + np.eye(2) * (0.025 * DETECTOR_SCALE_ARCSEC) ** 2,
            "position_proper_motion_parallax_covariance_5x5": covariance_5,
            "proper_motion_mas_yr": [0.0, 0.0],
            "parallax_mas": 1.0,
        }
        result.append((row, (float(x), float(y))))
    return tuple(result)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def _canonical_reference_rows(rows: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    return _json_compatible(rows)


def propagate_reference_covariance(covariance_5x5: np.ndarray, delta_years: float) -> np.ndarray:
    """Propagate local position/proper-motion covariance to an epoch."""

    covariance_5x5 = np.asarray(covariance_5x5, dtype=np.float64)
    if covariance_5x5.shape != (5, 5) or not np.all(np.isfinite(covariance_5x5)):
        raise ValueError("Gaia covariance must be finite 5x5")
    pm_delta_arcsec = delta_years / 1000.0
    jacobian = np.array(
        [[1.0, 0.0, pm_delta_arcsec, 0.0, 0.0], [0.0, 1.0, 0.0, pm_delta_arcsec, 0.0]]
    )
    result = jacobian @ covariance_5x5 @ jacobian.T
    if np.linalg.eigvalsh(result).min() <= 0:
        raise ValueError("propagated Gaia covariance is not positive definite")
    return result


def fit_gaia_affine(
    rows: tuple[dict[str, Any], ...], *, evaluation_xy: tuple[tuple[float, float], ...]
) -> GaiaFit:
    """Execute fit/holdout calibration, covariance weighting and hull checks."""

    if len(rows) < 23:
        return GaiaFit(
            False, 0, 0, {}, {}, False, False, False, None, None, True, (), "reference_starvation"
        )
    fit = [row for row in rows if row["random_index"] % 3 != 0]
    hold = [row for row in rows if row["random_index"] % 3 == 0]

    def counts(records: list[dict[str, Any]]) -> dict[str, int]:
        result = {f"q{i}": 0 for i in range(4)}
        for row in records:
            result[row["quadrant_bin"]] += 1
        return result

    fit_counts, hold_counts = counts(fit), counts(hold)

    def block_design(records: list[dict[str, Any]]) -> np.ndarray:
        result = np.zeros((2 * len(records), 6), dtype=np.float64)
        for index, row in enumerate(records):
            feature = np.asarray([row["x"], row["y"], 1.0], dtype=np.float64)
            result[2 * index, :3] = feature
            result[2 * index + 1, 3:] = feature
        return result

    X = block_design(fit)
    Y = np.asarray(
        [component for row in fit for component in (row["east_arcsec"], row["north_arcsec"])],
        dtype=np.float64,
    )
    weight = np.zeros((2 * len(fit), 2 * len(fit)), dtype=np.float64)
    for index, row in enumerate(fit):
        covariance = np.asarray(row["propagated_covariance_arcsec2"], dtype=np.float64)
        if (
            covariance.shape != (2, 2)
            or not np.all(np.isfinite(covariance))
            or np.linalg.eigvalsh(covariance).min() <= 0
        ):
            raise ValueError("propagated reference covariance must be positive definite 2x2")
        weight[2 * index : 2 * index + 2, 2 * index : 2 * index + 2] = np.linalg.inv(covariance)
    design = X.T @ weight @ X
    full_rank = len(fit) >= 15 and np.linalg.matrix_rank(design) == 6
    if not full_rank:
        return GaiaFit(
            False,
            len(fit),
            len(hold),
            fit_counts,
            hold_counts,
            False,
            False,
            False,
            None,
            None,
            True,
            tuple(row["source_id"] for row in rows),
            "affine_rank_or_count",
        )
    coefficients = np.linalg.solve(design, X.T @ weight @ Y)
    fit_residual = X @ coefficients - Y
    fit_chi = float(fit_residual @ weight @ fit_residual)
    _fit_covariance = np.linalg.inv(design) * max(fit_chi / max(1, 2 * len(fit) - 6), 1e-8)
    H = block_design(hold)
    HY = np.asarray([[row["east_arcsec"], row["north_arcsec"]] for row in hold], dtype=np.float64)
    hold_vector = np.asarray(
        [component for row in hold for component in (row["east_arcsec"], row["north_arcsec"])],
        dtype=np.float64,
    )
    residual = (H @ coefficients - hold_vector).reshape((-1, 2))
    radial = np.linalg.norm(residual, axis=1)
    fit_points = np.asarray([[row["east_arcsec"], row["north_arcsec"]] for row in fit])
    hold_points = HY
    eval_points = np.asarray(evaluation_xy, dtype=np.float64)
    try:
        fit_hull = Delaunay(fit_points)
        hold_hull = Delaunay(hold_points)
        fit_contains = bool(np.all(fit_hull.find_simplex(eval_points) >= 0))
        hold_contains = bool(np.all(hold_hull.find_simplex(eval_points) >= 0))
        # Force construction of full-rank convex hulls; malformed/collinear sets fail.
        ConvexHull(fit_points)
        ConvexHull(hold_points)
    except (ValueError, QhullError):
        fit_contains = hold_contains = False
    rms = float(math.sqrt(float(np.mean(radial**2)))) if len(radial) else None
    median = float(np.median(radial)) if len(radial) else None
    passed = (
        len(fit) >= 15
        and len(hold) >= 8
        and all(fit_counts[f"q{i}"] >= 3 for i in range(4))
        and all(hold_counts[f"q{i}"] >= 2 for i in range(4))
        and fit_contains
        and hold_contains
        and rms is not None
        and rms <= 0.5
        and median is not None
        and median <= 0.25
    )
    return GaiaFit(
        passed,
        len(fit),
        len(hold),
        fit_counts,
        hold_counts,
        full_rank,
        fit_contains,
        hold_contains,
        rms,
        median,
        True,
        tuple(row["source_id"] for row in rows),
        None if passed else "spatial_or_holdout_gate",
        fit_points,
        hold_points,
    )


def _make_product(
    alternative: FootprintAlternative,
    *,
    midpoint_utc: datetime,
    origin_ra_dec: tuple[float, float],
    pointing_center_arcsec: tuple[float, float],
    calibration_center_arcsec: tuple[float, float],
    target_offset_arcsec: tuple[float, float],
    local_static_offsets: tuple[tuple[float, float], ...],
    seed: int,
    plant_target: bool = True,
    static_contaminant: bool = False,
    additional_track_offsets: tuple[tuple[float, float], ...] = (),
    mask_target: bool = False,
) -> tuple[SyntheticQuadrantProduct, tuple[float, float]]:
    center_ra_dec = _world_at_offset(
        origin_ra_dec,
        pointing_center_arcsec[0]
        + (alternative.footprint.x_min_deg + alternative.footprint.x_max_deg) * 1800.0,
        pointing_center_arcsec[1]
        + (alternative.footprint.y_min_deg + alternative.footprint.y_max_deg) * 1800.0,
    )
    detector_wcs = _make_detector_wcs(center_ra_dec)
    footprint = _wcs_footprint(detector_wcs, DETECTOR_SHAPE_YX)
    # The memory-bounded pixel tile is anchored at the frozen prediction/search
    # center. It is never centered from the injected truth position.
    crop_anchor = _world_at_offset(origin_ra_dec, *pointing_center_arcsec)
    crop_wcs, _ = _slice_wcs(detector_wcs, crop_anchor)
    target_world = _world_at_offset(origin_ra_dec, *target_offset_arcsec)
    target_xy = tuple(map(float, crop_wcs.world_to_pixel_values(*target_world)))
    rng = np.random.default_rng(seed)
    image = rng.normal(0.0, 0.85, size=(LOCAL_SIZE, LOCAL_SIZE)).astype(np.float32)
    mask = np.zeros((LOCAL_SIZE, LOCAL_SIZE), dtype=bool)
    for east, north in local_static_offsets:
        ra, dec = _world_at_offset(
            origin_ra_dec, calibration_center_arcsec[0] + east, calibration_center_arcsec[1] + north
        )
        x, y = crop_wcs.world_to_pixel_values(ra, dec)
        _add_gaussian(image, float(x), float(y), 24.0, sigma=1.25)
    first_static_xy = tuple(
        map(
            float,
            crop_wcs.world_to_pixel_values(
                *_world_at_offset(
                    origin_ra_dec,
                    calibration_center_arcsec[0] + local_static_offsets[0][0],
                    calibration_center_arcsec[1] + local_static_offsets[0][1],
                )
            ),
        )
    )
    if plant_target and not mask_target:
        _add_gaussian(image, target_xy[0], target_xy[1], 36.0, sigma=1.15)
    for east_offset, north_offset in additional_track_offsets:
        extra_world = _world_at_offset(
            origin_ra_dec,
            target_offset_arcsec[0] + east_offset,
            target_offset_arcsec[1] + north_offset,
        )
        extra_x, extra_y = crop_wcs.world_to_pixel_values(*extra_world)
        _add_gaussian(image, float(extra_x), float(extra_y), 34.0, sigma=1.15)
    if static_contaminant:
        static_ra, static_dec = _world_at_offset(
            origin_ra_dec, calibration_center_arcsec[0], calibration_center_arcsec[1]
        )
        static_x, static_y = crop_wcs.world_to_pixel_values(static_ra, static_dec)
        _add_gaussian(image, float(static_x), float(static_y), 36.0, sigma=1.15)
    if mask_target:
        x, y = map(int, map(round, target_xy))
        mask[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = True
    reference_records = _reference_rows_for_product(
        origin_ra_dec=origin_ra_dec,
        calibration_center_arcsec=calibration_center_arcsec,
        product_id=alternative.product_id,
        midpoint_utc=midpoint_utc,
        crop_wcs=crop_wcs,
        seed=seed,
    )
    for _, (x, y) in reference_records:
        _add_gaussian(image, x, y, 28.0, sigma=1.1)
    refs = tuple(row for row, _ in reference_records)
    return (
        SyntheticQuadrantProduct(
            alternative.product_id,
            alternative.shutter_id,
            alternative.field_id,
            alternative.quadrant,
            midpoint_utc,
            DETECTOR_SHAPE_YX,
            footprint,
            detector_wcs,
            crop_wcs,
            image,
            mask,
            refs,
            first_static_xy,
        ),
        target_xy,
    )


def _registered_night(
    date: str,
    products: tuple[SyntheticQuadrantProduct, ...],
    *,
    midpoint_offsets_minute: tuple[float, ...],
    search_seed_positions_arcsec: tuple[tuple[float, float], ...],
    origin_ra_dec: tuple[float, float],
    stage_center_arcsec: tuple[float, float],
    sigma_arcsec: float,
) -> SyntheticNight:
    if len(products) != len(midpoint_offsets_minute) or len(products) != len(
        search_seed_positions_arcsec
    ):
        raise ValueError("registered mosaic products must map to every shutter")
    center_world = _world_at_offset(origin_ra_dec, *stage_center_arcsec)
    common = WCS(naxis=2)
    common.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    common.wcs.crpix = [(LOCAL_SIZE + 1) / 2, (LOCAL_SIZE + 1) / 2]
    common.wcs.crval = list(center_world)
    cosine = math.cos(math.radians(center_world[1]))
    scale = LOCAL_SCALE_ARCSEC / 3600.0
    common.wcs.cd = np.array([[-scale / cosine, 0.0], [0.0, scale]])
    common.wcs.radesys = "ICRS"
    yy, xx = np.indices((LOCAL_SIZE, LOCAL_SIZE), dtype=np.float64)
    ra_grid, dec_grid = common.pixel_to_world_values(xx, yy)
    images = []
    masks = []
    for product in products:
        source_x, source_y = product.crop_wcs.world_to_pixel_values(ra_grid, dec_grid)
        registered = map_coordinates(
            product.image,
            [source_y, source_x],
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).astype(np.float32)
        registered_mask = map_coordinates(
            product.mask.astype(np.uint8),
            [source_y, source_x],
            order=0,
            mode="constant",
            cval=1,
            prefilter=False,
        ).astype(bool)
        images.append(registered)
        masks.append(registered_mask)
    support = _wcs_footprint(common, (LOCAL_SIZE, LOCAL_SIZE))
    predictions = []
    static_xy = []
    for index, ((east, north), time_min) in enumerate(
        zip(search_seed_positions_arcsec, midpoint_offsets_minute, strict=True)
    ):
        predictions.append(
            SlotPrediction(
                f"{date}-{index:02d}",
                time_min,
                east - stage_center_arcsec[0],
                north - stage_center_arcsec[1],
                sigma_arcsec,
                2.0,
                0.4,
                support,
            )
        )
        if index == 0:
            star_ra, star_dec = product.crop_wcs.pixel_to_world_values(*product.static_source_xy)
            sx, sy = common.world_to_pixel_values(star_ra, star_dec)
            static_xy.append((float(sx), float(sy)))
    return SyntheticNight(
        date=date,
        fields=tuple(product.field_id for product in products),
        quadrants=tuple(product.quadrant for product in products),
        times_minutes=midpoint_offsets_minute,
        predictions=tuple(predictions),
        wcs=common,
        images=np.stack(images),
        masks=np.stack(masks),
        static_positions_xy=tuple(static_xy),
        mover_count=1,
        pixel_scale_arcsec=LOCAL_SCALE_ARCSEC,
    )


def _materialize_generated_mover_after_seal(generated: GeneratedNight) -> NightFixture:
    """Generator-only operation, called after prediction/mode commitments seal."""

    fixture = generated.search_fixture
    for product in fixture.products:
        _add_gaussian(
            product.image,
            *generated.latent_truth.target_pixel_by_product[product.product_id],
            36.0,
            sigma=1.15,
        )
    height, width = fixture.night.images.shape[1:]
    yy, xx = np.indices((height, width), dtype=np.float64)
    ra_grid, dec_grid = fixture.night.wcs.pixel_to_world_values(xx, yy)
    registered = []
    for product in fixture.products:
        source_x, source_y = product.crop_wcs.world_to_pixel_values(ra_grid, dec_grid)
        registered.append(
            map_coordinates(
                product.image,
                [source_y, source_x],
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            ).astype(np.float32)
        )
    return replace(
        fixture,
        night=replace(fixture.night, images=np.stack(registered), mover_count=1),
    )


def _search_visible_digest(fixture: NightFixture) -> str:
    """Digest only state passed to Phase-06 search and selection operations."""

    night = fixture.night
    predictions = [
        [
            row.slot_id,
            row.utc_minutes,
            row.x_arcsec,
            row.y_arcsec,
            row.sigma_arcsec,
            row.trail_x_arcsec,
            row.trail_y_arcsec,
            row.search_support.as_json() if row.search_support else None,
        ]
        for row in night.predictions
    ]
    image_hash = hashlib.sha256(np.ascontiguousarray(night.images).tobytes()).hexdigest()
    mask_hash = hashlib.sha256(np.ascontiguousarray(night.masks).tobytes()).hexdigest()
    product_hashes = [
        [
            product.product_id,
            hashlib.sha256(np.ascontiguousarray(product.image).tobytes()).hexdigest(),
            hashlib.sha256(np.ascontiguousarray(product.mask).tobytes()).hexdigest(),
            str(product.crop_wcs.to_header(relax=True)),
        ]
        for product in fixture.products
    ]
    return canonical_sha256(
        {
            "date": night.date,
            "fields": list(night.fields),
            "quadrants": list(night.quadrants),
            "times_minutes": list(night.times_minutes),
            "predictions": predictions,
            "image_sha256": image_hash,
            "mask_sha256": mask_hash,
            "product_ids": list(fixture.selected_product_ids),
            "products": product_hashes,
        }
    )


def _search_result_digest(result: SearchResult) -> str:
    return canonical_sha256(
        {
            "complete": result.complete,
            "links": list(result.links),
            "peaks": [
                [[peak.x, peak.y, peak.snr] for peak in exposure]
                for exposure in result.peaks_per_exposure
            ],
            "templates_attempted": result.templates_attempted,
            "maxima_per_exposure": list(result.maxima_per_exposure),
            "hypotheses_evaluated": result.hypotheses_evaluated,
            "overflow_exposures": list(result.overflow_exposures),
            "censored_exposures": list(result.censored_exposures),
        }
    )


def _shift_generated_latent_truth(
    generated: GeneratedNight,
    *,
    east_shift_arcsec: float,
    north_shift_arcsec: float,
    origin_ra_dec: tuple[float, float],
) -> GeneratedNight:
    """Create generator-only alternate truth while preserving search inputs."""

    positions = tuple(
        (east + east_shift_arcsec, north + north_shift_arcsec)
        for east, north in generated.latent_truth.positions_arcsec
    )
    pixels: dict[str, tuple[float, float]] = {}
    for product in generated.search_fixture.products:
        shutter = int(product.shutter_id.rsplit("s", 1)[1])
        ra, dec = _world_at_offset(origin_ra_dec, *positions[shutter])
        xy = product.crop_wcs.world_to_pixel_values(ra, dec)
        pixels[product.product_id] = (float(xy[0]), float(xy[1]))
    return replace(
        generated,
        latent_truth=LatentInjectionTruth(positions, pixels),
    )


def _fit_linear_measurements(
    times_min: np.ndarray, east: np.ndarray, north: np.ndarray, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(times_min)), times_min])
    weight = np.diag(1.0 / np.maximum(sigma, 1e-4) ** 2)
    normal = design.T @ weight @ design
    if np.linalg.matrix_rank(normal) != 2:
        raise ValueError("synthetic physical refit is rank deficient")
    covariance = np.linalg.inv(normal)
    east_fit = covariance @ design.T @ weight @ east
    north_fit = covariance @ design.T @ weight @ north
    return east_fit, north_fit, covariance


def legacy_tangent_plane_diagnostic_fit(
    times_min: np.ndarray,
    east_arcsec: np.ndarray,
    north_arcsec: np.ndarray,
    sigma_arcsec: np.ndarray,
    *,
    original_count: int,
) -> tuple[TangentPlaneDiagnosticMode, ...]:
    """Legacy synthetic tangent-plane fit, retained only for diagnostics.

    This is not the approved Phase-06 range/range-rate heliocentric refit and
    must never establish strengthened eligibility. It is temporarily retained
    so Package-0 can report downstream geometry diagnostics while the approved
    physical propagator remains unavailable.
    """

    if (
        original_count < 4
        or len(times_min) <= original_count
        or len(times_min) != len(east_arcsec)
        or len(times_min) != len(north_arcsec)
        or len(times_min) != len(sigma_arcsec)
        or np.any(~np.isfinite(times_min))
        or np.any(~np.isfinite(east_arcsec))
        or np.any(~np.isfinite(north_arcsec))
        or np.any(~np.isfinite(sigma_arcsec))
        or np.any(sigma_arcsec <= 0)
    ):
        raise ValueError("seeded physical refit measurement covariance is malformed")
    seed_values = tuple(
        (east_accel, north_accel)
        for east_accel in (-0.5e-6, 0.0, 0.5e-6, 1.0e-6)
        for north_accel in (-0.4e-6, -0.2e-6, 0.0, 0.4e-6)
    )
    retained = []
    for east_accel, north_accel in seed_values:
        east_adj = east_arcsec - 0.5 * east_accel * times_min**2
        north_adj = north_arcsec - 0.5 * north_accel * times_min**2
        east_fit, north_fit, covariance = _fit_linear_measurements(
            times_min, east_adj, north_adj, sigma_arcsec
        )
        east_pred = east_fit[0] + east_fit[1] * times_min + 0.5 * east_accel * times_min**2
        north_pred = north_fit[0] + north_fit[1] * times_min + 0.5 * north_accel * times_min**2
        chi2_each = (
            (east_arcsec - east_pred) ** 2 + (north_arcsec - north_pred) ** 2
        ) / sigma_arcsec**2
        chi2_original = float(np.sum(chi2_each[:original_count]))
        stage1_chi = tuple(float(value) for value in chi2_each[original_count:])
        if chi2_original > 18.47 or any(value > 9.21034 for value in stage1_chi):
            continue
        if np.any(np.sqrt(chi2_each) > 3.0):
            continue
        full_parameters_east = np.asarray([east_fit[0], east_fit[1], east_accel])
        full_parameters_north = np.asarray([north_fit[0], north_fit[1], north_accel])
        retained.append(
            TangentPlaneDiagnosticMode(
                f"a{east_accel:+.8e}_b{north_accel:+.8e}",
                full_parameters_east,
                full_parameters_north,
                covariance.copy(),
                chi2_original,
                stage1_chi,
                float(np.sum(chi2_each)),
            )
        )
    retained.sort(key=lambda mode: (mode.residual_chi2_total, mode.seed_id))
    return tuple(retained)


def _predictions_from_fit(
    date: str,
    local_times: tuple[float, ...],
    absolute_times_min: tuple[float, ...],
    fit: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    origin_ra_dec: tuple[float, float],
    center_arcsec: tuple[float, float],
    sigma_arcsec: float,
    search_support: Rect,
) -> tuple[SlotPrediction, ...]:
    east_fit, north_fit, _ = fit
    rows = []
    for index, (local_t, absolute_t) in enumerate(
        zip(local_times, absolute_times_min, strict=True)
    ):
        east = float(east_fit[0] + east_fit[1] * absolute_t)
        north = float(north_fit[0] + north_fit[1] * absolute_t)
        rows.append(
            SlotPrediction(
                f"{date}-{index:02d}",
                local_t,
                east - center_arcsec[0],
                north - center_arcsec[1],
                sigma_arcsec,
                2.0,
                0.4,
                search_support,
            )
        )
    return tuple(rows)


def _make_night_products(
    *,
    date: str,
    day_offset: int,
    origin_time: datetime,
    origin_ra_dec: tuple[float, float],
    nominal_center_arcsec: tuple[float, float],
    latent_positions_arcsec: tuple[tuple[float, float], ...],
    search_seed_positions_arcsec: tuple[tuple[float, float], ...],
    mask_target_index: int | None = None,
    plant_mover: bool = True,
    static_contaminant: bool = False,
    additional_track_offsets: tuple[tuple[float, float], ...] = (),
    local_times: tuple[float, ...] = tuple(7.5 + 15.0 * index for index in range(6)),
) -> GeneratedNight:
    if len(latent_positions_arcsec) != 6 or len(search_seed_positions_arcsec) != 6:
        raise ValueError("synthetic night requires six latent and six search-visible positions")
    if len(local_times) != 6 or not all(math.isfinite(value) for value in local_times):
        raise ValueError("synthetic night requires six finite shutter midpoints")
    date_time = origin_time + timedelta(days=day_offset)
    alternatives = _fixture_footprint_alternatives(
        date, origin_ra_dec, nominal_center_arcsec, local_times=local_times
    )
    corridor_by_shutter = {f"{date}-s{i}": Rect(-1.0, 1.0, -1.0, 1.0) for i in range(6)}
    selection = select_joint_product_set(
        tuple(alternatives),
        corridor_by_shutter,
        reference_midpoint_minutes=float(np.median(local_times)),
        first_pair_cap=24,
        retained_core_cap=8,
        extra_shutters=2,
    )
    if selection is None:
        raise RuntimeError(f"no four-frame common-support mosaic for {date}")
    selected_alternatives = selection.products
    static_offsets = tuple(
        (east, north)
        for east in (-185.0, -125.0, -65.0, -18.0, 18.0, 65.0, 125.0, 185.0)
        for north in (-180.0, -115.0, -55.0, 55.0, 115.0, 180.0)
    )
    products: list[SyntheticQuadrantProduct] = []
    target_pixel_by_product: dict[str, tuple[float, float]] = {}
    fits: list[GaiaFit] = []
    for index, alt in enumerate(selected_alternatives):
        shutter = int(alt.shutter_id.rsplit("s", 1)[1])
        time_utc = date_time + timedelta(minutes=local_times[shutter])
        # Latent truth enters only the generator here: it determines where
        # photons are planted. It is not retained on SyntheticQuadrantProduct.
        target_pos = latent_positions_arcsec[shutter]
        seed = int(hashlib.sha256(f"{alt.product_id}:{date}".encode()).hexdigest()[:8], 16)
        product, target_pixel_xy = _make_product(
            alt,
            midpoint_utc=time_utc,
            origin_ra_dec=origin_ra_dec,
            pointing_center_arcsec=nominal_center_arcsec,
            calibration_center_arcsec=nominal_center_arcsec,
            target_offset_arcsec=target_pos,
            local_static_offsets=static_offsets,
            seed=seed,
            plant_target=plant_mover,
            static_contaminant=static_contaminant,
            additional_track_offsets=additional_track_offsets,
            mask_target=(mask_target_index == shutter),
        )
        target_pixel_by_product[product.product_id] = target_pixel_xy
        rows = product.reference_rows
        eval_points = ((-45.0, -45.0), (-45.0, 45.0), (45.0, -45.0), (45.0, 45.0), (0.0, 0.0))
        # Calibrate every supported local prediction point using this product's
        # own reference set.  Evaluation geometry is fixed before pixel scoring.
        fits.append(fit_gaia_affine(rows, evaluation_xy=eval_points))
        products.append(product)
    # Keep selected products in shutter-time order for the common pixel stack.
    products.sort(key=lambda product: product.midpoint_utc)
    ordered_alternatives = tuple(
        sorted(selected_alternatives, key=lambda item: item.utc_midpoint_minutes)
    )
    # Search registration is centered only from the search-visible input state.
    stage_center = tuple(
        np.mean(np.asarray(search_seed_positions_arcsec, dtype=np.float64), axis=0).tolist()
    )
    night = _registered_night(
        date,
        tuple(products),
        midpoint_offsets_minute=local_times,
        search_seed_positions_arcsec=search_seed_positions_arcsec,
        origin_ra_dec=origin_ra_dec,
        stage_center_arcsec=stage_center,
        sigma_arcsec=2.0,
    )
    return GeneratedNight(
        NightFixture(
            date,
            night,
            tuple(products),
            tuple(item.product_id for item in ordered_alternatives),
            selection.core_count,
            selection.ranked_core_ids,
            selection.supported_area_by_shutter_deg2,
            tuple(fits),
            Rect(-1.0, 1.0, -1.0, 1.0),
            selection.candidate_pairs_considered,
            len(selection.expanded_sets),
        ),
        LatentInjectionTruth(tuple(latent_positions_arcsec), target_pixel_by_product),
    )


# =====================================================================================
# Full-quadrant (acceptance) product path. Native 3072 x 3080 arrays; support is derived from the
# pixels actually registered and searched (``full_product.QualifiedSupport``). The 512-pixel crop
# path above is retained only for the legacy diagnostic fixtures and the frozen closed study.
# =====================================================================================
FULL_REFERENCE_LATTICE = (16, 16)
FULL_REFERENCE_SPACING_ARCSEC = 200.0
FULL_REFERENCE_JITTER_ARCSEC = 40.0
FULL_STATIC_LATTICE = (14, 14)
FULL_STATIC_SPACING_ARCSEC = 220.0


def _offsets_array(
    origin: tuple[float, float], ra: np.ndarray, dec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Array form of ``_offset_from_origin`` (same chart, arcsec)."""

    center = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg, frame="icrs")
    points = SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, frame="icrs")
    east, north = center.spherical_offsets_to(points)
    return np.asarray(east.to_value(u.arcsec)), np.asarray(north.to_value(u.arcsec))


def _full_static_offsets() -> tuple[tuple[float, float], ...]:
    """Static-star sky lattice (arcsec, relative to the calibration centre); nearest-centre first."""

    nx, ny = FULL_STATIC_LATTICE
    rows = [
        (
            (ix - (nx - 1) / 2.0) * FULL_STATIC_SPACING_ARCSEC + 37.0,
            (iy - (ny - 1) / 2.0) * FULL_STATIC_SPACING_ARCSEC + 29.0,
        )
        for iy in range(ny)
        for ix in range(nx)
    ]
    return tuple(sorted(rows, key=lambda item: (math.hypot(*item), item)))


def _full_reference_grid(
    origin: tuple[float, float],
    center_offset_arcsec: tuple[float, float],
    product_id: str,
    reference_salt: int = 0,
) -> tuple[tuple[str, float, float, int], ...]:
    """Detector-wide reference lattice (catalogue epoch). Sky positions are static across the
    products of one UTC date (the date prefix of the product id seeds the jitter); source ids
    remain unique per product."""

    nx, ny = FULL_REFERENCE_LATTICE
    tag = hashlib.sha256(product_id.encode()).hexdigest()
    rng = np.random.default_rng(
        int(hashlib.sha256(product_id[:10].encode()).hexdigest()[:12], 16) ^ reference_salt
    )
    jitter = rng.uniform(-1.0, 1.0, size=(nx * ny, 2)) * FULL_REFERENCE_JITTER_ARCSEC
    rows = []
    for iy in range(ny):
        for ix in range(nx):
            index = iy * nx + ix
            east = (ix - (nx - 1) / 2.0) * FULL_REFERENCE_SPACING_ARCSEC + jitter[index, 0]
            north = (iy - (ny - 1) / 2.0) * FULL_REFERENCE_SPACING_ARCSEC + jitter[index, 1]
            ra, dec = _world_at_offset(
                origin, center_offset_arcsec[0] + east, center_offset_arcsec[1] + north
            )
            rows.append((f"gaia-{tag[:10]}-{index:03d}", ra, dec, index))
    return tuple(rows)


def _full_reference_rows(
    *,
    origin_ra_dec: tuple[float, float],
    calibration_center_arcsec: tuple[float, float],
    product_id: str,
    midpoint_utc: datetime,
    detector_wcs: WCS,
    seed: int,
    reference_salt: int = 0,
) -> tuple[tuple[dict[str, Any], tuple[float, float]], ...]:
    """Detector-wide propagated reference rows. Features are SIP-corrected focal coordinates, so
    the affine calibration models only the residual (the distortion is the frozen detector WCS)."""

    height, width = FULL_DETECTOR_SHAPE_YX
    margin = EDGE_EROSION_PX + 8
    result = []
    for source_id, ra, dec, random_index in _full_reference_grid(
        origin_ra_dec, calibration_center_arcsec, product_id, reference_salt
    ):
        propagated = _propagated_reference(
            (source_id, ra, dec, random_index), midpoint_utc, origin_ra_dec
        )
        _, ref_ra, ref_dec, _, propagated_covariance = propagated
        x, y = detector_wcs.world_to_pixel_values(ref_ra, ref_dec)
        if not (margin <= x < width - margin and margin <= y < height - margin):
            continue
        rng_xy = np.random.default_rng((seed ^ reference_salt) ^ random_index)
        measured_x = float(x + rng_xy.normal(0, 0.025))
        measured_y = float(y + rng_xy.normal(0, 0.025))
        focal_x, focal_y = detector_wcs.sip_pix2foc(
            np.asarray([measured_x]), np.asarray([measured_y]), 0
        )
        expected_east, expected_north = _offset_from_origin(origin_ra_dec, ref_ra, ref_dec)
        row = {
            "source_id": source_id,
            "random_index": random_index,
            "x": float(focal_x[0]),
            "y": float(focal_y[0]),
            "east_arcsec": expected_east - calibration_center_arcsec[0],
            "north_arcsec": expected_north - calibration_center_arcsec[1],
            "quadrant_bin": f"q{(0 if x < width / 2 else 1) + (0 if y < height / 2 else 2)}",
            "propagated_covariance_arcsec2": propagated_covariance
            + np.eye(2) * (0.025 * DETECTOR_SCALE_ARCSEC) ** 2,
            "position_proper_motion_parallax_covariance_5x5": np.diag(
                [0.035**2, 0.035**2, 0.08**2, 0.08**2, 0.1**2]
            ),
            "proper_motion_mas_yr": [0.0, 0.0],
            "parallax_mas": 1.0,
        }
        result.append((row, (float(x), float(y))))
    return tuple(result)


def _make_full_product(
    alternative: FootprintAlternative,
    *,
    midpoint_utc: datetime,
    origin_ra_dec: tuple[float, float],
    pointing_center_arcsec: tuple[float, float],
    calibration_center_arcsec: tuple[float, float],
    target_offset_arcsec: tuple[float, float],
    seed: int,
    plant_target: bool = True,
    static_contaminant: bool = False,
    additional_track_offsets: tuple[tuple[float, float], ...] = (),
    mask_target: bool = False,
    image_salt: int = 0,
    reference_salt: int = 0,
) -> tuple[SyntheticQuadrantProduct, tuple[float, float]]:
    """One native-scale quadrant: image, mask, references and static sources in detector pixels."""

    center_ra_dec = _world_at_offset(
        origin_ra_dec,
        pointing_center_arcsec[0]
        + (alternative.footprint.x_min_deg + alternative.footprint.x_max_deg) * 1800.0,
        pointing_center_arcsec[1]
        + (alternative.footprint.y_min_deg + alternative.footprint.y_max_deg) * 1800.0,
    )
    detector_wcs = _make_detector_wcs(center_ra_dec)
    footprint = _wcs_footprint(detector_wcs, DETECTOR_SHAPE_YX)
    image = native_noise_image(seed ^ image_salt)
    mask = np.zeros(DETECTOR_SHAPE_YX, dtype=bool)

    def pixel_of(east: float, north: float) -> tuple[float, float]:
        world = _world_at_offset(origin_ra_dec, east, north)
        x, y = detector_wcs.world_to_pixel_values(*world)
        return float(x), float(y)

    static_xy: tuple[float, float] | None = None
    for index, (east, north) in enumerate(_full_static_offsets()):
        x, y = pixel_of(calibration_center_arcsec[0] + east, calibration_center_arcsec[1] + north)
        if index == 0:
            static_xy = (x, y)
        plant_gaussian(image, x, y, 24.0, sigma=1.25)
    assert static_xy is not None
    target_xy = pixel_of(*target_offset_arcsec)
    if plant_target and not mask_target:
        plant_gaussian(image, target_xy[0], target_xy[1], 36.0, sigma=1.15)
    for east_offset, north_offset in additional_track_offsets:
        x, y = pixel_of(
            target_offset_arcsec[0] + east_offset, target_offset_arcsec[1] + north_offset
        )
        plant_gaussian(image, x, y, 34.0, sigma=1.15)
    if static_contaminant:
        x, y = pixel_of(*calibration_center_arcsec)
        plant_gaussian(image, x, y, 36.0, sigma=1.15)
    if mask_target:
        x, y = map(int, map(round, target_xy))
        mask[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = True
    reference_records = _full_reference_rows(
        origin_ra_dec=origin_ra_dec,
        calibration_center_arcsec=calibration_center_arcsec,
        product_id=alternative.product_id,
        midpoint_utc=midpoint_utc,
        detector_wcs=detector_wcs,
        seed=seed,
        reference_salt=reference_salt,
    )
    for _, (x, y) in reference_records:
        plant_gaussian(image, x, y, 28.0, sigma=1.1)
    return (
        SyntheticQuadrantProduct(
            alternative.product_id,
            alternative.shutter_id,
            alternative.field_id,
            alternative.quadrant,
            midpoint_utc,
            DETECTOR_SHAPE_YX,
            footprint,
            detector_wcs,
            detector_wcs,  # full product: pixel WCS == detector WCS (there is no crop)
            image,
            mask,
            tuple(row for row, _ in reference_records),
            static_xy,
        ),
        target_xy,
    )


def _registered_full_night(
    date: str,
    products: tuple[SyntheticQuadrantProduct, ...],
    *,
    midpoint_offsets_minute: tuple[float, ...],
    search_seed_positions_arcsec: tuple[tuple[float, float], ...],
    origin_ra_dec: tuple[float, float],
    stage_center_arcsec: tuple[float, float],
    calibration_center_arcsec: tuple[float, float],
    calibrations: tuple[GaiaFit, ...],
    sigma_arcsec: float,
) -> tuple[SyntheticNight, tuple[QualifiedSupport, ...]]:
    if not (
        len(products)
        == len(midpoint_offsets_minute)
        == len(search_seed_positions_arcsec)
        == len(calibrations)
    ):
        raise ValueError("registered mosaic products must map to every shutter")
    center_world = _world_at_offset(origin_ra_dec, *stage_center_arcsec)
    common = WCS(naxis=2)
    common.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    height, width = FULL_DETECTOR_SHAPE_YX
    common.wcs.crpix = [(width + 1) / 2, (height + 1) / 2]
    common.wcs.crval = list(center_world)
    cosine = math.cos(math.radians(center_world[1]))
    scale = DETECTOR_SCALE_ARCSEC / 3600.0
    common.wcs.cd = np.array([[-scale / cosine, 0.0], [0.0, scale]])
    common.wcs.radesys = "ICRS"
    shape = (height, width)

    def calib_chart(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = common.pixel_to_world_values(x, y)
        east, north = _offsets_array(origin_ra_dec, ra, dec)
        return east - calibration_center_arcsec[0], north - calibration_center_arcsec[1]

    knots_e, knots_n = knot_mapping(calib_chart, shape)
    images = np.zeros((len(products), height, width), dtype=np.float32)
    masks = np.zeros((len(products), height, width), dtype=bool)
    for index, (product, fit) in enumerate(zip(products, calibrations, strict=True)):
        if fit.fit_points is None or fit.hold_points is None:
            masks[index] = True  # no validated reference hulls: nothing usable
            continue

        def hulls(rows: slice, _sx: np.ndarray, _sy: np.ndarray, fit: GaiaFit = fit) -> np.ndarray:
            east = interpolate_band(knots_e, rows, width)
            north = interpolate_band(knots_n, rows, width)
            return ~(
                hull_inside_band(fit.fit_points, east, north)
                & hull_inside_band(fit.hold_points, east, north)
            )

        images[index], masks[index] = register_to_common_grid(
            product.image,
            product.mask,
            product.crop_wcs,
            common,
            shape,
            extra_invalid=hulls,
        )

    def stage_chart(ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _offsets_array(center_world, ra, dec)

    # Qualified support follows the pixels the search can use: the validity that leave-one-out
    # subtraction computes from the masks (own mask, >= 3 other usable same-date frames).
    usable_counts = np.sum(~masks, axis=0)
    supports: list[QualifiedSupport] = []
    for index in range(len(products)):
        supported = (~masks[index]) & (usable_counts >= 4)
        supports.append(derive_qualified_support(supported, common, stage_chart))
    predictions = []
    for index, ((east, north), time_min) in enumerate(
        zip(search_seed_positions_arcsec, midpoint_offsets_minute, strict=True)
    ):
        predictions.append(
            SlotPrediction(
                f"{date}-{index:02d}",
                time_min,
                east - stage_center_arcsec[0],
                north - stage_center_arcsec[1],
                sigma_arcsec,
                2.0,
                0.4,
                supports[index].rect,
            )
        )
    star_ra, star_dec = products[0].crop_wcs.pixel_to_world_values(*products[0].static_source_xy)
    sx, sy = common.world_to_pixel_values(star_ra, star_dec)
    night = SyntheticNight(
        date=date,
        fields=tuple(product.field_id for product in products),
        quadrants=tuple(product.quadrant for product in products),
        times_minutes=midpoint_offsets_minute,
        predictions=tuple(predictions),
        wcs=common,
        images=images,
        masks=masks,
        static_positions_xy=((float(sx), float(sy)),),
        mover_count=1,
        pixel_scale_arcsec=DETECTOR_SCALE_ARCSEC,
    )
    return night, tuple(supports)


def _materialize_full_mover_after_seal(generated: GeneratedNight) -> NightFixture:
    """Generator-only: plant the sealed latent mover and re-register the image planes.

    Native products are never mutated (one transient native copy at a time), so the same sealed
    fixture can be materialised for any number of generator-only truths. The registered mask and
    the qualified support were sealed before this call and cannot depend on pixel values.
    """

    fixture = generated.search_fixture
    night = fixture.night
    height, width = night.images.shape[1:]
    images = np.zeros_like(night.images)
    for index, product in enumerate(fixture.products):
        planted = np.array(product.image, copy=True)
        plant_gaussian(
            planted,
            *generated.latent_truth.target_pixel_by_product[product.product_id],
            36.0,
            sigma=1.15,
        )
        images[index], _ = register_to_common_grid(
            planted,
            product.mask,
            product.crop_wcs,
            night.wcs,
            (height, width),
            compute_mask=False,
        )
        del planted
    return replace(fixture, night=replace(night, images=images, mover_count=1))


def _pixel_ledger(fixture: NightFixture) -> dict[str, Any]:
    """Compact, pixel-free record of a night's arrays (kept after the arrays are released)."""

    night = fixture.night
    return {
        "date": fixture.date,
        "registered_shape": list(night.images.shape[1:]),
        "registered_stack_bytes": int(night.images.nbytes + night.masks.nbytes),
        "native_shapes": [list(product.image.shape) for product in fixture.products],
        "native_mask_shapes": [list(product.mask.shape) for product in fixture.products],
        "native_arrays_distinct": (
            len({id(product.image) for product in fixture.products}) == len(fixture.products)
            and len({id(product.mask) for product in fixture.products}) == len(fixture.products)
        ),
        "full_quadrant": all(
            product.image.shape == DETECTOR_SHAPE_YX and product.mask.shape == DETECTOR_SHAPE_YX
            for product in fixture.products
        ),
    }


def _release_night(night: SyntheticNight) -> SyntheticNight:
    count = night.images.shape[0]
    return replace(
        night,
        images=np.empty((count, 0, 0), dtype=np.float32),
        masks=np.empty((count, 0, 0), dtype=bool),
    )


def _release_pixels(
    fixture: NightFixture, *, native: bool = True, registered: bool = False
) -> NightFixture:
    """Drop large arrays no later stage reads (bounded buffer lifetimes); metadata is kept."""

    products = fixture.products
    if native:
        products = tuple(
            replace(
                product,
                image=np.empty((0, 0), dtype=np.float32),
                mask=np.empty((0, 0), dtype=bool),
            )
            for product in products
        )
    night = fixture.night
    if registered:
        count = night.images.shape[0]
        night = replace(
            night,
            images=np.empty((count, 0, 0), dtype=np.float32),
            masks=np.empty((count, 0, 0), dtype=bool),
        )
    return replace(fixture, products=products, night=night)


class NoCommonSupport(RuntimeError):
    """No four-frame common-support mosaic exists for the sealed corridor geometry of a date."""


def _make_full_night_products(
    *,
    date: str,
    day_offset: int,
    origin_time: datetime,
    origin_ra_dec: tuple[float, float],
    nominal_center_arcsec: tuple[float, float],
    latent_positions_arcsec: tuple[tuple[float, float], ...],
    search_seed_positions_arcsec: tuple[tuple[float, float], ...],
    mask_target_index: int | None = None,
    plant_mover: bool = True,
    static_contaminant: bool = False,
    additional_track_offsets: tuple[tuple[float, float], ...] = (),
    local_times: tuple[float, ...] = tuple(7.5 + 15.0 * index for index in range(6)),
    stream_salts: tuple[int, int] | None = None,
    corridor_by_shutter: dict[str, Rect | tuple[Rect, ...]] | None = None,
) -> GeneratedNight:
    """Full-quadrant counterpart of ``_make_night_products`` (same selection and seal order).

    ``corridor_by_shutter`` (amended multi-corridor mode) replaces the fixed 2-degree box by the
    sealed leaf geometry of each shutter: one rectangle per certified leaf, selected jointly with
    deduplicated intersection area. Omitted, the behaviour is the unchanged single-corridor one.
    """

    if len(latent_positions_arcsec) != 6 or len(search_seed_positions_arcsec) != 6:
        raise ValueError("synthetic night requires six latent and six search-visible positions")
    if len(local_times) != 6 or not all(math.isfinite(value) for value in local_times):
        raise ValueError("synthetic night requires six finite shutter midpoints")
    date_time = origin_time + timedelta(days=day_offset)
    alternatives = _fixture_footprint_alternatives(
        date, origin_ra_dec, nominal_center_arcsec, local_times=local_times
    )
    if corridor_by_shutter is None:
        corridor_by_shutter = {f"{date}-s{i}": Rect(-1.0, 1.0, -1.0, 1.0) for i in range(6)}
    selection = select_joint_product_set(
        tuple(alternatives),
        corridor_by_shutter,
        reference_midpoint_minutes=float(np.median(local_times)),
        first_pair_cap=24,
        retained_core_cap=8,
        extra_shutters=2,
    )
    if selection is None:
        raise NoCommonSupport(f"no four-frame common-support mosaic for {date}")
    selected_alternatives = selection.products
    products: list[SyntheticQuadrantProduct] = []
    target_pixel_by_product: dict[str, tuple[float, float]] = {}
    fits: dict[str, GaiaFit] = {}
    for alt in selected_alternatives:
        shutter = int(alt.shutter_id.rsplit("s", 1)[1])
        time_utc = date_time + timedelta(minutes=local_times[shutter])
        seed = int(hashlib.sha256(f"{alt.product_id}:{date}".encode()).hexdigest()[:8], 16)
        product, target_pixel_xy = _make_full_product(
            alt,
            midpoint_utc=time_utc,
            origin_ra_dec=origin_ra_dec,
            pointing_center_arcsec=nominal_center_arcsec,
            calibration_center_arcsec=nominal_center_arcsec,
            target_offset_arcsec=latent_positions_arcsec[shutter],
            seed=seed,
            plant_target=plant_mover,
            static_contaminant=static_contaminant,
            additional_track_offsets=additional_track_offsets,
            mask_target=(mask_target_index == shutter),
            image_salt=stream_salts[0] if stream_salts else 0,
            reference_salt=stream_salts[1] if stream_salts else 0,
        )
        target_pixel_by_product[product.product_id] = target_pixel_xy
        eval_points = ((-45.0, -45.0), (-45.0, 45.0), (45.0, -45.0), (45.0, 45.0), (0.0, 0.0))
        fits[product.product_id] = fit_gaia_affine(
            product.reference_rows, evaluation_xy=eval_points
        )
        products.append(product)
    products.sort(key=lambda product: product.midpoint_utc)
    ordered_alternatives = tuple(
        sorted(selected_alternatives, key=lambda item: item.utc_midpoint_minutes)
    )
    stage_center = tuple(
        np.mean(np.asarray(search_seed_positions_arcsec, dtype=np.float64), axis=0).tolist()
    )
    ordered_fits = tuple(fits[product.product_id] for product in products)
    night, supports = _registered_full_night(
        date,
        tuple(products),
        midpoint_offsets_minute=local_times,
        search_seed_positions_arcsec=search_seed_positions_arcsec,
        origin_ra_dec=origin_ra_dec,
        stage_center_arcsec=stage_center,
        calibration_center_arcsec=nominal_center_arcsec,
        calibrations=ordered_fits,
        sigma_arcsec=2.0,
    )
    return GeneratedNight(
        NightFixture(
            date,
            night,
            tuple(products),
            tuple(item.product_id for item in ordered_alternatives),
            selection.core_count,
            selection.ranked_core_ids,
            selection.supported_area_by_shutter_deg2,
            ordered_fits,
            Rect(-1.0, 1.0, -1.0, 1.0),
            selection.candidate_pairs_considered,
            len(selection.expanded_sets),
            supports,
        ),
        LatentInjectionTruth(tuple(latent_positions_arcsec), target_pixel_by_product),
    )


def fixture_slot_supports(fixture: NightFixture) -> tuple[Rect, ...]:
    """Per-exposure search support of a full-product night: the certified pixel-derived rectangles.

    This is the single accessor consumed by the target search, the controls and the sealed
    evidence; raw rectangles are refused (``LegacyCropSupportError``).
    """

    if not fixture.qualified_supports:
        raise LegacyCropSupportError("night fixture carries no pixel-derived qualified support")
    return tuple(require_pixel_derived_support(support) for support in fixture.qualified_supports)


def _measure_peaks(
    result: SearchResult,
    predictions: tuple[SlotPrediction, ...],
    night: SyntheticNight,
    *,
    times_absolute: tuple[float, ...],
    origin_ra_dec: tuple[float, float],
    return_frames: bool = False,
) -> tuple[np.ndarray, ...]:
    times, east, north, sigma = [], [], [], []
    frames: list[int] = []
    for index, prediction in enumerate(predictions):
        px, py = _prediction_pixel(night.wcs, prediction.x_arcsec, prediction.y_arcsec)
        candidates = result.peaks_per_exposure[index]
        close = [
            item
            for item in candidates
            if math.hypot(item.x - px, item.y - py)
            <= max(3.0, 3 * prediction.sigma_arcsec / night.pixel_scale_arcsec)
        ]
        if not close:
            continue
        peak = max(close, key=lambda item: (item.snr, -item.y, -item.x))
        ra, dec = night.wcs.pixel_to_world_values(peak.x, peak.y)
        e, n = _offset_from_origin(origin_ra_dec, float(ra), float(dec))
        times.append(times_absolute[index])
        east.append(e)
        north.append(n)
        sigma.append(max(0.25, 1.0 / max(peak.snr, 1.0)))
        frames.append(index)
    arrays = tuple(np.asarray(values, dtype=np.float64) for values in (times, east, north, sigma))
    if return_frames:
        return (*arrays, np.asarray(frames, dtype=int))
    return arrays


def _realistic_common_support_failure(origin: tuple[float, float]) -> dict[str, Any]:
    # Adjacent products cover separate local pieces but no location is covered
    # by the searched exposure plus three peers.
    alternatives = tuple(
        FootprintAlternative(
            f"bad-{index}",
            f"bad-product-{index}",
            index * 20.0,
            300 + index,
            index % 4 + 1,
            Rect(index * 1.15, index * 1.15 + 0.88, -0.44, 0.44),
        )
        for index in range(6)
    )
    selected = select_joint_product_set(
        alternatives,
        {f"bad-{index}": Rect(-1.0, 1.0, -1.0, 1.0) for index in range(6)},
        reference_midpoint_minutes=50.0,
    )
    return {
        "status": "failed_before_acquisition" if selected is None else "unexpected_support",
        "product_acquisitions": 0,
        "reference_queries": 0,
        "joint_common_core": selected is not None,
        "each_product_has_detector_wcs": True,
        "origin_ra_dec": list(origin),
    }


def _null_predictions_for_night(night: SyntheticNight) -> tuple[SlotPrediction, ...]:
    return night.predictions


def _candidate_time_predictions(
    date: str,
    local_times: tuple[float, ...],
    absolute_times: tuple[float, ...],
    fit: tuple[np.ndarray, np.ndarray, np.ndarray],
    origin: tuple[float, float],
    center: tuple[float, float],
    search_support: Rect,
) -> tuple[SlotPrediction, ...]:
    return _predictions_from_fit(
        date,
        local_times,
        absolute_times,
        fit,
        origin_ra_dec=origin,
        center_arcsec=center,
        sigma_arcsec=2.0,
        search_support=search_support,
    )


def _evaluate_translated_controls(
    nights_by_date: dict[str, SyntheticNight],
    predictions_by_date: dict[str, tuple[SlotPrediction, ...]],
    differences_by_date: dict[str, tuple[np.ndarray, np.ndarray]],
    offsets: tuple[tuple[float, float], ...],
    *,
    selected_midpoints_utc: dict[str, datetime],
    original_midpoint_utc: datetime,
    plans_by_date: dict[str, _DateSearchPlan] | None = None,
) -> tuple[dict[str, Any], ...]:
    rows = []
    for index, (dx, dy) in enumerate(offsets):
        searches = {}
        for date in sorted(nights_by_date):
            if plans_by_date is not None and plans_by_date[date].whole_set:
                # Whole-set translated control: one shift of every leaf, the same search.
                searches[date], _ = _run_date_search(
                    nights_by_date[date],
                    plans_by_date[date],
                    shift=(dx, dy),
                    reused_differences=differences_by_date[date],
                )
                continue
            shifted = tuple(
                replace(
                    slot,
                    x_arcsec=slot.x_arcsec + dx,
                    y_arcsec=slot.y_arcsec + dy,
                )
                for slot in predictions_by_date[date]
            )
            searches[date] = run_night_search(
                nights_by_date[date],
                shifted,
                reused_differences=differences_by_date[date],
            )
        selection = select_first_qualifying_stage1_night(
            searches,
            selected_midpoints_utc,
            original_midpoint_utc=original_midpoint_utc,
        )
        complete = all(
            result.complete and not result.censored_exposures for result in searches.values()
        )
        rows.append(
            {
                "trial_id": canonical_sha256(["synthetic-translated", index, dx, dy]),
                "complete": complete,
                "all_night_links": {date: len(result.links) for date, result in searches.items()},
                "selected_first_qualifying_date": selection["selected_date"],
                "links": len(selection["links"]),
                "k_state": selection["status"],
                "hypotheses": sum(result.hypotheses_evaluated for result in searches.values()),
                "censored": {
                    date: list(result.censored_exposures) for date, result in searches.items()
                },
            }
        )
    return tuple(rows)


def _stage2_translated_nulls_set(
    night: SyntheticNight, plan: _DateSearchPlan
) -> tuple[list[dict[str, Any]], int, int]:
    """Stage-II translated controls over the complete corridor set (one shift of every leaf).

    The mapping is qualified against the same per-exposure support the target search carries and
    must keep every shifted leaf supported and disjoint from every target leaf; the replay uses the
    same whole-set search as the target (global caps, deduplication, static rejection, linkage).
    """
    footprint = _wcs_footprint(night.wcs, tuple(map(int, night.images.shape[1:])))
    offsets, _ = translated_offsets_for_set(
        tuple(_prediction_corridor(predictions) for _, predictions in plan.leaves),
        {
            slot.slot_id: slot.search_support if slot.search_support is not None else footprint
            for slot in night.predictions
        },
        retain=20,
    )
    base_differences = _leave_one_out(night, tuple(range(len(night.times_minutes))))
    results = []
    censored = 0
    for index, (dx, dy) in enumerate(offsets):
        result, _ = _run_date_search(
            night, plan, shift=(dx, dy), reused_differences=base_differences
        )
        is_censored = bool(result.censored_exposures)
        censored += int(is_censored)
        results.append(
            {
                "trial_id": canonical_sha256(["stage2-translated-whole-set", index, dx, dy]),
                "valid_completion": result.complete and not is_censored,
                "links": len(result.links),
                "overflow": not result.complete,
                "censored": is_censored,
                "templates_attempted": result.templates_attempted,
                "hypotheses_evaluated": result.hypotheses_evaluated,
                "whole_set": True,
            }
        )
    return results, sum(bool(row["valid_completion"]) for row in results), censored


def _dense_member_measurements(
    link: dict[str, Any],
    night: SyntheticNight,
    times_absolute: tuple[float, ...],
    origin: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Frame-indexed member measurements (NaN for non-members) from a whole-set link's peaks."""
    count = len(times_absolute)
    times = np.asarray(times_absolute, dtype=np.float64)
    east = np.full(count, np.nan)
    north = np.full(count, np.nan)
    sigma = np.full(count, np.nan)
    _, member_east, member_north, member_sigma, frames = _measure_link_members(
        link, night, times_absolute, origin
    )
    for row, frame in enumerate(frames):
        east[frame], north[frame], sigma[frame] = (
            member_east[row],
            member_north[row],
            member_sigma[row],
        )
    return times, east, north, sigma


def _make_complete_stage_ledger(
    *,
    stage1_queue: str,
    stage1_mode: str,
    stage1_results: str,
    stage2_prediction: str,
    stage2_queue: str,
    stage1_corridor_commitment: str | None = None,
) -> dict[str, Any]:
    ledger = Phase06StageLedger(
        "phase06-package0-full-feasibility",
        "2c2244cac316da3336b76a8f58b8ef3d49e55ee9d6ff1c2d92b94fad4945912a",
        "456d2851be74210f2c359bf85f1dbc2eaa145a24",
    )
    start = datetime(2020, 1, 1, tzinfo=UTC)
    stages = (
        (
            "stage1_metadata_sealed",
            stage1_queue
            if stage1_corridor_commitment is None
            else {"queue": stage1_queue, "corridors": stage1_corridor_commitment},
            stage1_queue,
            False,
            False,
        ),
        ("stage1_product_queue_sealed", stage1_queue, stage1_queue, False, False),
        ("stage1_products_acquired", stage1_queue, stage1_queue, False, False),
        ("stage1_references_frozen", stage1_queue, stage1_queue, False, False),
        ("stage1_null_mode_sealed", stage1_mode, stage1_mode, False, False),
        ("stage1_search_pixels_opened", stage1_mode, stage1_results, True, False),
        ("stage1_search_complete", stage1_results, stage1_results, False, False),
        ("stage1_transition_sealed", stage1_results, stage1_results, False, False),
        ("stage2_prediction_sealed", stage1_results, stage2_prediction, False, False),
        ("stage2_product_queue_sealed", stage2_prediction, stage2_queue, False, False),
        ("stage2_products_acquired", stage2_queue, stage2_queue, False, False),
        ("stage2_references_frozen", stage2_queue, stage2_queue, False, False),
        ("stage2_search_pixels_opened", stage2_queue, stage2_prediction, True, False),
        ("heldback_pixels_opened", stage2_prediction, stage2_prediction, True, True),
        ("package0_fixture_complete", stage2_prediction, stage2_prediction, False, False),
    )
    for index, (name, input_value, output_value, target_pixels, heldback) in enumerate(stages):
        ledger.append(
            name,
            timestamp_utc=(start + timedelta(seconds=index + 1)).isoformat().replace("+00:00", "Z"),
            input_sha256=canonical_sha256(input_value),
            output_sha256=canonical_sha256(output_value),
            target_pixels_accessed=target_pixels,
            heldback_pixels_accessed=heldback,
        )
    return ledger.seal()


class PhysicalRefitHold(Exception):
    """The approved physical path legitimately failed a required condition (HOLD, not a crash)."""

    def __init__(self, reason: str, evidence: dict[str, Any]):
        super().__init__(reason)
        self.reason = reason
        self.evidence = evidence


def locate_asset_root() -> Any:
    """Locate the pinned private dynamics assets (environment override, cwd, then source tree)."""
    import os
    from pathlib import Path

    candidates = []
    if os.environ.get("INDORIA_PHASE06_ASSET_ROOT"):
        candidates.append(Path(os.environ["INDORIA_PHASE06_ASSET_ROOT"]))
    candidates.append(Path.cwd())
    candidates.append(Path(__file__).resolve().parents[3])
    for root in candidates:
        if (root / "data/reference/phase06-dynamics/manifest.json").is_file():
            return root
    raise RuntimeError("pinned Phase-06 dynamics assets are not installed for the physical refit")


def open_package0_assets() -> DynamicsAssets:
    from indoria.phase06.ephemeris import open_dynamics_assets

    root = locate_asset_root()
    return open_dynamics_assets(root / "data/reference/phase06-dynamics/manifest.json", root)


def _astrometry_batch(
    *,
    origin: tuple[float, float],
    origin_time: datetime,
    times_min: np.ndarray,
    east_arcsec: np.ndarray,
    north_arcsec: np.ndarray,
    sigma_arcsec: np.ndarray,
    original_count: int,
    label: str,
) -> AstrometryBatch:
    """Measured-only astrometry in the approved contract (no latent truth enters)."""
    count = len(times_min)
    epochs, ra, dec = [], [], []
    for time_min, east, north in zip(times_min, east_arcsec, north_arcsec, strict=True):
        epochs.append(physical_epoch(origin_time, float(time_min)))
        ra_deg, dec_deg = _world_at_offset(origin, float(east), float(north))
        ra.append(math.radians(ra_deg % 360.0))
        dec.append(math.radians(dec_deg))
    covariance = np.zeros((2 * count, 2 * count))
    for index, sigma in enumerate(sigma_arcsec):
        covariance[2 * index, 2 * index] = float(sigma) ** 2
        covariance[2 * index + 1, 2 * index + 1] = float(sigma) ** 2
    ids = tuple(f"{label}:{index:02d}" for index in range(count))
    parent = canonical_sha256(
        {
            "label": label,
            "times_min": [float(v) for v in times_min],
            "east": [float(v) for v in east_arcsec],
            "north": [float(v) for v in north_arcsec],
            "sigma": [float(v) for v in sigma_arcsec],
        }
    )
    return AstrometryBatch(
        tuple(epochs),
        np.asarray(ra),
        np.asarray(dec),
        covariance,
        ids,
        parent,
        original_exposure_ids=ids[:original_count],
    )


def _full_product_support(
    product: SyntheticQuadrantProduct,
    origin: tuple[float, float],
    nominal: tuple[float, float],
) -> Rect:
    """Actual synthetic detector footprint in slot coordinates (edge-sampled, WCS only)."""

    height, width = product.detector_shape_yx
    ramp = np.linspace(0.0, 1.0, 17)
    xs = np.concatenate(
        [ramp * (width - 1), ramp * (width - 1), np.zeros(17), np.full(17, width - 1.0)]
    )
    ys = np.concatenate(
        [np.zeros(17), np.full(17, height - 1.0), ramp * (height - 1), ramp * (height - 1)]
    )
    ra, dec = product.detector_wcs.pixel_to_world_values(xs, ys)
    offsets = np.asarray(
        [_offset_from_origin(origin, float(r), float(d)) for r, d in zip(ra, dec, strict=True)]
    )
    east = (offsets[:, 0] - nominal[0]) / 3600.0
    north = (offsets[:, 1] - nominal[1]) / 3600.0
    return Rect(float(east.min()), float(east.max()), float(north.min()), float(north.max()))


def _stage1_ensemble_bundle(
    date: str,
    prediction: InitialModePrediction,
    nominal: tuple[float, float],
    predictions: tuple[SlotPrediction, ...],
    *,
    linear: bool = False,
) -> EnsembleBundle:
    """Per-mode bundle in the same nominal-shifted frame as the union ``SlotPrediction``s."""
    shift = np.asarray(nominal, dtype=np.float64)
    return EnsembleBundle(
        prediction.mode_ids,
        tuple(item.slot_id for item in predictions),
        tuple(item.utc_minutes for item in predictions),
        prediction.centers_arcsec - shift[None, None, :],
        prediction.linear_covariance_arcsec2 if linear else prediction.covariance_arcsec2,
        prediction.available,
        tuple(item.search_support for item in predictions),
    )


def geometry_only_stage1_metadata(
    *,
    date: str,
    day_offset: int,
    origin_time: datetime,
    origin_ra_dec: tuple[float, float],
    nominal_center_arcsec: tuple[float, float],
    search_seed_positions_arcsec: tuple[tuple[float, float], ...],
    family_union: dict[str, Any],
    mode_prediction: InitialModePrediction,
    local_times: tuple[float, ...] = tuple(7.5 + 15.0 * index for index in range(6)),
) -> dict[str, Any]:
    """Build fixture-equivalent Stage-I metadata/support inputs without science pixels.

    This uses the same WCS, footprint, product selector, reference propagation/calibration,
    common-stack WCS, mask resampling, slot prediction and mode-bundle helpers as the pixel-backed
    fixture. It intentionally creates only zero-valued mask arrays; no target or background image
    arrays are opened or generated.
    """
    if len(search_seed_positions_arcsec) != len(local_times):
        raise ValueError("geometry-only stage1 prediction slot count mismatch")
    alternatives = _fixture_footprint_alternatives(
        date, origin_ra_dec, nominal_center_arcsec, local_times=local_times
    )
    corridor_by_shutter = {f"{date}-s{i}": Rect(-1.0, 1.0, -1.0, 1.0) for i in range(6)}
    selection = select_joint_product_set(
        alternatives,
        corridor_by_shutter,
        reference_midpoint_minutes=float(np.median(local_times)),
        first_pair_cap=24,
        retained_core_cap=8,
        extra_shutters=2,
    )
    if selection is None:
        raise RuntimeError("geometry_only_no_four_frame_common_support")
    selected = tuple(sorted(selection.products, key=lambda item: item.utc_midpoint_minutes))
    date_time = origin_time + timedelta(days=day_offset)
    products = []
    calibration = []
    product_rows = []
    for alternative in selected:
        shutter = int(alternative.shutter_id.rsplit("s", 1)[1])
        midpoint_utc = date_time + timedelta(minutes=local_times[shutter])
        center_ra_dec = _world_at_offset(
            origin_ra_dec,
            nominal_center_arcsec[0]
            + (alternative.footprint.x_min_deg + alternative.footprint.x_max_deg) * 1800.0,
            nominal_center_arcsec[1]
            + (alternative.footprint.y_min_deg + alternative.footprint.y_max_deg) * 1800.0,
        )
        detector_wcs = _make_detector_wcs(center_ra_dec)
        footprint = _wcs_footprint(detector_wcs, DETECTOR_SHAPE_YX)
        crop_anchor = _world_at_offset(origin_ra_dec, *nominal_center_arcsec)
        crop_wcs, _ = _slice_wcs(detector_wcs, crop_anchor)
        seed = int(hashlib.sha256(f"{alternative.product_id}:{date}".encode()).hexdigest()[:8], 16)
        references = _reference_rows_for_product(
            origin_ra_dec=origin_ra_dec,
            calibration_center_arcsec=nominal_center_arcsec,
            product_id=alternative.product_id,
            midpoint_utc=midpoint_utc,
            crop_wcs=crop_wcs,
            seed=seed,
        )
        rows = tuple(row for row, _ in references)
        fit = fit_gaia_affine(
            rows,
            evaluation_xy=((-45.0, -45.0), (-45.0, 45.0), (45.0, -45.0), (45.0, 45.0), (0.0, 0.0)),
        )
        calibration.append(fit)
        products.append((alternative, midpoint_utc, detector_wcs, footprint, crop_wcs, rows))
        product_rows.append(
            {
                "product_id": alternative.product_id,
                "shutter_id": alternative.shutter_id,
                "field_id": alternative.field_id,
                "quadrant": alternative.quadrant,
                "midpoint_utc": midpoint_utc.isoformat(),
                "detector_wcs": detector_wcs.to_header(relax=True).tostring(),
                "detector_footprint": footprint.as_json(),
                "crop_wcs": crop_wcs.to_header(relax=True).tostring(),
                "reference_source_ids": [row["source_id"] for row in rows],
                "reference_rows_sha256": canonical_sha256(_canonical_reference_rows(rows)),
                "calibration": _json_compatible(fit.__dict__),
            }
        )

    stage_center = tuple(
        np.mean(np.asarray(search_seed_positions_arcsec, dtype=np.float64), axis=0).tolist()
    )
    center_world = _world_at_offset(origin_ra_dec, *stage_center)
    common = WCS(naxis=2)
    common.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    common.wcs.crpix = [(LOCAL_SIZE + 1) / 2, (LOCAL_SIZE + 1) / 2]
    common.wcs.crval = list(center_world)
    cosine = math.cos(math.radians(center_world[1]))
    scale = LOCAL_SCALE_ARCSEC / 3600.0
    common.wcs.cd = np.array([[-scale / cosine, 0.0], [0.0, scale]])
    common.wcs.radesys = "ICRS"
    support = _wcs_footprint(common, (LOCAL_SIZE, LOCAL_SIZE))

    # Match the fixture's nearest-neighbour mask registration and outside-footprint mask rule.
    yy, xx = np.indices((LOCAL_SIZE, LOCAL_SIZE), dtype=np.float64)
    ra_grid, dec_grid = common.pixel_to_world_values(xx, yy)
    registered_masks = []
    for _, _, _, _, crop_wcs, _ in products:
        source_x, source_y = crop_wcs.world_to_pixel_values(ra_grid, dec_grid)
        registered_masks.append(
            map_coordinates(
                np.zeros((LOCAL_SIZE, LOCAL_SIZE), dtype=np.uint8),
                [source_y, source_x],
                order=0,
                mode="constant",
                cval=1,
                prefilter=False,
            ).astype(bool)
        )
    slot_predictions, nominal = _slot_predictions_from_union(
        date, local_times, family_union, support
    )
    bundle = _stage1_ensemble_bundle(date, mode_prediction, nominal, slot_predictions)
    support_by_exposure = {
        slot.slot_id: slot.search_support for slot in slot_predictions if slot.search_support
    }
    sealed_slots = {
        date: tuple(
            SlotPrediction(
                slot.slot_id,
                slot.utc_minutes,
                slot.x_arcsec,
                slot.y_arcsec,
                slot.sigma_arcsec,
                slot.trail_x_arcsec,
                slot.trail_y_arcsec,
                support_by_exposure[slot.slot_id],
            )
            for slot in slot_predictions
        )
    }
    selected_ids = [alternative.product_id for alternative in selected]
    queue_digest = canonical_sha256([selected_ids])
    selector = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure=support_by_exposure,
        slots_by_date=sealed_slots,
        queue_digest=queue_digest,
        psf_fwhm_arcsec=2.5,
        ensembles={date: bundle},
    )
    selector_record = {
        "mode": selector.mode.value,
        "translated_offsets_arcsec": [list(value) for value in selector.translated_offsets_arcsec],
        "permutation_trial_ids": [trial.trial_id for trial in selector.permutation_trials],
        "decision_sha256": selector.decision_sha256,
        "translated_feasible_count": selector.translated_feasible_count,
        "valid_permutation_count": selector.valid_permutation_count,
        "stop_reason": selector.stop_reason,
    }
    return {
        "date": date,
        "candidate_alternatives": [
            {
                "product_id": item.product_id,
                "shutter_id": item.shutter_id,
                "field_id": item.field_id,
                "quadrant": item.quadrant,
                "utc_midpoint_minutes": item.utc_midpoint_minutes,
                "footprint": item.footprint.as_json(),
            }
            for item in alternatives
        ],
        "selected_product_ids": selected_ids,
        "selection_core_count": selection.core_count,
        "ranked_core_ids": [list(item) for item in selection.ranked_core_ids],
        "candidate_pairs_considered": selection.candidate_pairs_considered,
        "expanded_set_count": len(selection.expanded_sets),
        "products": product_rows,
        "calibration_passed": all(item.passed for item in calibration),
        "common_wcs": common.to_header(relax=True).tostring(),
        "mask_sha256": hashlib.sha256(
            np.ascontiguousarray(registered_masks, dtype=np.bool_).tobytes()
        ).hexdigest(),
        "mask_shape": list(np.asarray(registered_masks).shape),
        "support": support.as_json(),
        "slot_predictions": [row.canonical() for row in slot_predictions],
        "mode_bundle_sha256": bundle.digest(),
        "queue_digest": queue_digest,
        "null_selector": selector_record,
        "metadata_sha256": canonical_sha256(
            {
                "selected_product_ids": selected_ids,
                "products": product_rows,
                "common_wcs": common.to_header(relax=True).tostring(),
                "mask_sha256": hashlib.sha256(
                    np.ascontiguousarray(registered_masks, dtype=np.bool_).tobytes()
                ).hexdigest(),
                "support": support.as_json(),
                "slots": [row.canonical() for row in slot_predictions],
                "mode_bundle": bundle.digest(),
                "selector": selector_record,
            }
        ),
        # In-memory-only production objects consumed by the truth-only study coordinator. They
        # are deliberately excluded from all serialized metadata and digests.
        "_slots_by_date": sealed_slots,
        "_bundle": bundle,
        "_support_by_exposure": support_by_exposure,
    }


def _apply_common_mode_screen(
    searches: dict[str, SearchResult],
    fixtures: list[NightFixture],
    search_predictions: dict[str, tuple[SlotPrediction, ...]],
    mode_predictions: dict[str, InitialModePrediction],
    abs_times: dict[str, tuple[float, ...]],
    origin: tuple[float, float],
    *,
    mappings: dict[str, tuple[int, ...]] | None = None,
    persist_mode_ids: bool = True,
) -> tuple[dict[str, SearchResult], dict[str, Any]]:
    """Pre-refit common-mode screen: a link qualifies only if one retained mode is compatible
    with every member (Mahalanobis <= 3 under the mode's own covariance plus the measurement
    term). In null replay the member in image i is gated against the mode's prediction from
    slot mapping[i]. A link failing the screen does not qualify."""
    screened: dict[str, SearchResult] = {}
    evidence: dict[str, Any] = {}
    for fixture in fixtures:
        date = fixture.date
        result = searches[date]
        prediction = mode_predictions[date]
        rows: list[dict[str, Any]] = []
        kept = []
        if any("member_peak_xy" not in link for link in result.links):
            _, east, north, sigma, frames = _measure_peaks(
                result,
                search_predictions[date],
                fixture.night,
                times_absolute=abs_times[date],
                origin_ra_dec=origin,
                return_frames=True,
            )
            frame_row = {int(frame): row for row, frame in enumerate(frames)}
        for link in result.links:
            members = [int(frame) for frame in link["member_frames"]]
            if "member_peak_xy" in link:
                # Whole-set link: measured at its own chosen member peaks, never at a leaf label.
                _, link_east, link_north, link_sigma, _ = _measure_link_members(
                    link, fixture.night, abs_times[date], origin
                )
                link_frame_row = {frame: row for row, frame in enumerate(members)}
                east_use, north_use, sigma_use, row_of = (
                    link_east,
                    link_north,
                    link_sigma,
                    link_frame_row,
                )
            else:
                east_use, north_use, sigma_use, row_of = east, north, sigma, frame_row
            if any(frame not in row_of for frame in members):
                rows.append(
                    {
                        "hypothesis_id": link["hypothesis_id"],
                        "members": members,
                        "passes": False,
                        "reason": "member_peak_not_measurable",
                    }
                )
                continue
            index = [row_of[frame] for frame in members]
            sources = tuple(
                (mappings[date][frame] if mappings is not None else frame) for frame in members
            )
            member_pass, compatible = common_mode_compatibility(
                prediction.centers_arcsec,
                prediction.covariance_arcsec2,
                prediction.available,
                sources,
                np.column_stack((east_use[index], north_use[index])),
                sigma_use[index],
            )
            ids = [prediction.mode_ids[i] for i in np.flatnonzero(compatible)]
            row = {
                "hypothesis_id": link["hypothesis_id"],
                "members": members,
                "member_count": len(members),
                "prediction_source_slots": list(sources),
                "per_member_compatible_mode_counts": [int(v) for v in member_pass.sum(axis=0)],
                "compatible_mode_count": len(ids),
                "compatible_mode_ids_sha256": canonical_sha256(ids),
                "retained_mode_count": len(prediction.mode_ids),
                "passes": bool(ids),
            }
            if persist_mode_ids:
                row["compatible_mode_ids"] = ids
            rows.append(row)
            if ids:
                kept.append(link)
        screened[date] = replace(result, links=tuple(kept))
        evidence[date] = {
            "links_before": len(result.links),
            "links_after": len(kept),
            "links": rows,
        }
    return screened, evidence


def _stage1_null_geometry_diagnosis(
    stage1: list[NightFixture],
    slots_by_date: dict[str, tuple[SlotPrediction, ...]],
    local_support_by_exposure: dict[str, Rect],
    nominals: dict[str, tuple[float, float]],
    origin: tuple[float, float],
) -> dict[str, Any]:
    """Geometry-only classification of why the Stage-I controls are or are not feasible."""

    full_support: dict[str, Rect] = {}
    for fixture in stage1:
        slots = slots_by_date[fixture.date]
        if len(fixture.products) != len(slots):
            return {"status": "unavailable_product_slot_count_mismatch"}
        for slot, product in zip(slots, fixture.products, strict=True):
            full_support[slot.slot_id] = _full_product_support(
                product, origin, nominals[fixture.date]
            )
    corridors = [_prediction_corridor(slots) for slots in slots_by_date.values()]
    narrow = Rect(
        min(rect.x_min_deg for rect in corridors),
        max(rect.x_max_deg for rect in corridors),
        min(rect.y_min_deg for rect in corridors),
        max(rect.y_max_deg for rect in corridors),
    )
    return diagnose_stage1_null_geometry(
        slots_by_date,
        psf_fwhm_arcsec=2.5,
        target_corridor_as_used=Rect(-1.0, 1.0, -1.0, 1.0),
        narrow_prediction_corridor=narrow,
        local_support_by_exposure=local_support_by_exposure,
        full_support_by_exposure=full_support,
    )


def _stage1_link_membership(
    searches: dict[str, SearchResult],
    selected_date: str,
    selected_member_frames: tuple[int, ...],
    stage1: list[NightFixture],
    fit_measurement_count: int,
) -> dict[str, Any]:
    """Before/after record of link membership for every searched Stage-I night."""

    def retired_two_member_rule(link: dict[str, Any]) -> list[int]:
        # The retired rule kept only the lexicographically first pair spanning >= 15 minutes.
        frames, times = link["member_frames"], link["times_minutes"]
        for (i, a), (j, b) in itertools.combinations(list(zip(frames, times, strict=True)), 2):
            if abs(a - b) >= 15.0:
                return [i, j]
        return []

    return {
        "rule": "all compatible shutters of one coherent hypothesis; at most one peak per shutter",
        "per_date": {
            date: [
                {
                    "hypothesis_id": link["hypothesis_id"],
                    "member_frames_after": link["member_frames"],
                    "member_shutter_ids_after": link["member_shutter_ids"],
                    "member_count_after": len(link["member_frames"]),
                    "member_frames_retired_rule": retired_two_member_rule(link),
                    "member_count_retired_rule": len(retired_two_member_rule(link)),
                }
                for link in result.links
            ]
            for date, result in searches.items()
        },
        "selected_date": selected_date,
        "selected_link_member_frames": list(selected_member_frames),
        "selected_link_member_count": len(selected_member_frames),
        "stage1_fit_measurement_count": fit_measurement_count,
        "stage1_fit_original_member_count": 4,
        "stage1_fit_observation_dimension": 2 * fit_measurement_count,
        "stage1_products_per_date": {fixture.date: len(fixture.products) for fixture in stage1},
    }


def _slot_predictions_from_union(
    date: str,
    local_times: tuple[float, ...],
    union: dict[str, Any],
    support: Rect | tuple[Rect, ...],
) -> tuple[tuple[SlotPrediction, ...], tuple[float, float]]:
    """Search slots from an outward physical union: 3 sigma equals the union radius."""
    centers = np.asarray([slot["center_arcsec"] for slot in union["slots"]], dtype=np.float64)
    nominal = tuple(np.mean(centers, axis=0).tolist())
    rows = []
    for index, (local_time, slot) in enumerate(zip(local_times, union["slots"], strict=True)):
        rows.append(
            SlotPrediction(
                f"{date}-{index:02d}",
                local_time,
                slot["center_arcsec"][0] - nominal[0],
                slot["center_arcsec"][1] - nominal[1],
                max(0.65, slot["radius_arcsec"] / 3.0),
                2.0,
                0.4,
                support[index] if isinstance(support, tuple) else support,
            )
        )
    return tuple(rows), nominal


def run_full_sequential_feasibility(assets: DynamicsAssets | None = None) -> dict[str, Any]:
    """Run the full gate on the approved physical path.

    The retired tangent-plane fixture is executed as a labelled regression guard so every
    previously demonstrated pixel, geometry, null-control, negative-variant and chronology gate
    stays on record; it can never contribute physical evidence. A legitimate physical-path
    failure is a structured HOLD, never a crash and never a relaxed gate.
    """
    legacy_guard = _run_legacy_tangent_plane_diagnostic_fixture()
    try:
        assets = assets if assets is not None else open_package0_assets()
        physical = _run_full_sequential_feasibility(assets, _historical_diagnostic_scene(assets))
    except PhysicalRefitHold as hold:
        physical = None
        hold_record = {
            "status": "blocked",
            "reason": hold.reason,
            "counts_toward_strengthened_eligibility": False,
            **hold.evidence,
        }
    if physical is not None:
        physical["regression_guard_legacy_tangent_plane_fixture"] = {
            "diagnostic_only": True,
            "status": legacy_guard["status"],
            "positive": legacy_guard["positive"],
            "negative_variants": legacy_guard["negative_variants"],
            "synthetic_truth_firewall": legacy_guard["synthetic_truth_firewall"],
            "detector_geometry": legacy_guard["detector_geometry"],
        }
        return physical
    report = dict(legacy_guard)
    report["status"] = "HOLD"
    report["schema_version"] = 2
    report["approved_seeded_physical_refit"] = hold_record
    report["full_gate_blockers"] = [
        f"approved physical refit blocked: {hold_record['reason']}",
    ]
    report["full_approved_gate_demonstrated"] = False
    report["review_disposition"] = "HOLD_PACKAGE_0_FEASIBILITY"
    report["legacy_tangent_plane_fixture_role"] = (
        "regression guard for pixel/geometry/null/chronology gates; diagnostic only, never "
        "physical evidence"
    )
    return report


@dataclass(frozen=True)
class CorridorContext:
    """Amended multi-corridor mode: the identity and the new reviewer approval (never defaulted)."""

    identity: FamilyIdentity
    amended_reviewer_approval_sha256: str | None


@dataclass(frozen=True)
class _SequentialScene:
    """Explicit generator inputs of the sequential fixture (no hidden truth default).

    ``trajectory`` and ``original_search_positions`` are generator-side: the first renders latent
    truth offsets, the second returns the search-visible seeds of the original six shutters.
    """

    role: str  # "historical_diagnostic" | "full_product_acceptance"
    origin: tuple[float, float]
    origin_time: datetime
    trajectory: Callable[[float], tuple[float, float]]
    original_search_positions: Callable[
        [tuple[float, ...], tuple[tuple[float, float], ...]], tuple[tuple[float, float], ...]
    ]
    stream_salts: tuple[int, int] | None
    truth_evidence: dict[str, Any]
    corridor_context: CorridorContext | None = None


def _historical_diagnostic_scene(assets: DynamicsAssets) -> _SequentialScene:
    """The retired diagnostic scene (engineering regression only; never an acceptance truth)."""

    origin_time = datetime(2026, 9, 15, 12, tzinfo=UTC)
    physical_truth = PhysicalMoverTruth(origin_time, assets)  # generator-only truth object

    def trajectory(minutes_from_epoch: float) -> tuple[float, float]:
        return physical_truth.offsets_arcsec((float(minutes_from_epoch),))[0]

    def handoff(
        absolute: tuple[float, ...], latent: tuple[tuple[float, float], ...]
    ) -> tuple[tuple[float, float], ...]:
        table = _simulate_phase05_measurements(absolute, latent, seed=6005, sigma_arcsec=0.25)
        return tuple(zip(table.east_arcsec.tolist(), table.north_arcsec.tolist(), strict=True))

    return _SequentialScene(
        "historical_diagnostic",
        (359.9999, 5.0),
        origin_time,
        trajectory,
        handoff,
        None,
        dict(MOVER_SPECIFICATION),
    )


@dataclass(frozen=True)
class CorridorStagePlan:
    """The sealed corridor sets and request plan of one stage, consumed by acquisition and search.

    ``sets`` is keyed by the governed block (a Stage-I date, or the Stage-II date). The plan is the
    complete viable request plan sealed before any metadata/product/pixel exists; nothing here is
    ever a subset chosen to manufacture a pass.
    """

    stage: str
    sets: dict[str, CorridorSet]
    plan: RequestPlan
    evidence: dict[str, Any]

    def searchable(self, key: str) -> bool:
        """At least one certified leaf, and no set-level (area) limit that made the block unavailable."""
        corridor_set = self.sets[key]
        return not corridor_set.set_reasons and any(leaf.certified for leaf in corridor_set.leaves)

    def complete(self, key: str) -> bool:
        corridor_set = self.sets[key]
        return corridor_set.all_leaves_certified() and corridor_set.status == "complete"


def _stage_coverage_reasons(
    sets: Mapping[str, CorridorSet], plan: RequestPlan, extra: tuple[str, ...] = ()
) -> list[str]:
    return sorted(
        {
            reason
            for corridor_set in sets.values()
            for reason in (*corridor_set.reasons, *corridor_set.set_reasons)
        }
        | set(plan.reasons)
        | set(extra)
    )


def _seal_stage_corridors(
    stage: str, sets: dict[str, CorridorSet], original_summary: dict[str, Any]
) -> CorridorStagePlan:
    """Plan and seal one stage; typed HOLD when nothing is searchable or the plan is over budget."""
    plan = plan_stage_requests(
        stage, [BlockRequestInput(corridor_set, key) for key, corridor_set in sets.items()]
    )
    evidence = {
        "stage": stage,
        "corridor_sets": {key: corridor_set.as_record() for key, corridor_set in sets.items()},
        "corridor_set_digest": corridor_set_digest(list(sets.values())),
        f"{stage}_request_plan_sha256": plan.digest(),
        f"{stage}_request_plan_status": plan.status,
        f"{stage}_request_plan_reasons": list(plan.reasons),
        f"{stage}_requests": len(plan.requests),
        "searchable_blocks": sorted(
            key
            for key, s_ in sets.items()
            if not s_.set_reasons and any(leaf.certified for leaf in s_.leaves)
        ),
        "complete_blocks": sorted(
            key for key, s_ in sets.items() if s_.all_leaves_certified() and s_.status == "complete"
        ),
    }
    if not evidence["searchable_blocks"] or plan.status != "sealed":
        extra = () if evidence["searchable_blocks"] else (f"no_complete_{stage}_corridor_set",)
        raise PhysicalRefitHold(
            f"{stage}_corridor_set_coverage_incomplete",
            {
                "original_family": original_summary,
                "corridor_evidence": evidence,
                "coverage_reasons": _stage_coverage_reasons(sets, plan, extra),
            },
        )
    return CorridorStagePlan(stage, sets, plan, evidence)


def _evaluate_stage1_corridor_sets(
    context: CorridorContext,
    original_ensemble: Any,
    origin: tuple[float, float],
    families: tuple[tuple[str, tuple[Any, ...]], ...],
    original_summary: dict[str, Any],
) -> CorridorStagePlan:
    """Amended Stage-I corridor evaluation, before any Stage-I product exists.

    Builds the certified corridor set of every Stage-I block, applies the global area limits and
    seals the complete Stage-I request plan. The returned plan is what the sequential core
    searches: every certified leaf of every block. An over-budget plan, or a stage with no
    certified leaf anywhere, is a typed coverage HOLD (nothing is searched, no subset is chosen).
    A block with an unavailable leaf stays in the plan with all its membership; it can be searched
    over its certified leaves but can never support a pass (the completeness gate).
    """
    chart = SkyOffsetChart(origin)
    sets: dict[str, CorridorSet] = {}
    for date, family in families:
        _, _, _, mode_prediction, _ = family
        geometry = family_geometry_from_prediction(
            original_ensemble, mode_prediction, f"stage1:{date}"
        )
        corridor_set = build_corridor_set(
            geometry,
            chart,
            identity=context.identity,
            amended_reviewer_approval_sha256=context.amended_reviewer_approval_sha256,
        )
        sets[date] = apply_area_limits(corridor_set)
    return _seal_stage_corridors("stage1", sets, original_summary)


@dataclass(frozen=True)
class _DateSearchPlan:
    """How one night is searched: one logical operation over the leaves of its corridor set.

    ``whole_set`` False is the unchanged single-corridor path (one union disc per slot, searched
    exactly as before). ``whole_set`` True searches every certified leaf of the set through the
    whole-set machinery: shared difference maps, global caps, deduplicated peaks and links.
    ``leaves`` carries (leaf id, slot predictions) and ``wide_rects`` the leaf geometry in the
    night's nominal frame (degrees).
    """

    date: str
    whole_set: bool
    leaves: tuple[tuple[str, tuple[SlotPrediction, ...]], ...]
    enclosing: tuple[SlotPrediction, ...]
    wide_rects: tuple[Rect, ...]
    leaf_mode_ids: tuple[tuple[str, ...], ...] = ()


def _transform_predictions(
    predictions: tuple[SlotPrediction, ...],
    *,
    shift: tuple[float, float] = (0.0, 0.0),
    mapping: tuple[int, ...] | None = None,
) -> tuple[SlotPrediction, ...]:
    """One whole-bundle transformation: translate and/or permute the shutter prediction bundles.

    Identity, time and support stay with the destination slot; centre, sigma and trail travel
    with the source slot (the sealed permutation rule), so every leaf of the set is mapped alike.
    """
    out = []
    for index, slot in enumerate(predictions):
        source = predictions[mapping[index]] if mapping is not None else slot
        out.append(
            SlotPrediction(
                slot.slot_id,
                slot.utc_minutes,
                source.x_arcsec + shift[0],
                source.y_arcsec + shift[1],
                source.sigma_arcsec,
                source.trail_x_arcsec,
                source.trail_y_arcsec,
                slot.search_support,
            )
        )
    return tuple(out)


def _run_date_search(
    night: SyntheticNight,
    plan: _DateSearchPlan,
    *,
    shift: tuple[float, float] = (0.0, 0.0),
    mapping: tuple[int, ...] | None = None,
    reused_differences: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[SearchResult, dict[str, Any] | None]:
    """The single search entry of the sequential core (target, translated and permuted controls).

    The same global caps, static rejection, peak reconciliation, hypothesis deduplication and
    linkage apply to the target and to every control; only the whole-set transformation differs.
    """
    identity = shift == (0.0, 0.0) and mapping is None
    if not plan.whole_set:
        predictions = (
            plan.enclosing
            if identity
            else _transform_predictions(plan.enclosing, shift=shift, mapping=mapping)
        )
        return run_night_search(night, predictions, reused_differences=reused_differences), None
    leaf_predictions = [
        (
            leaf_id,
            predictions
            if identity
            else _transform_predictions(predictions, shift=shift, mapping=mapping),
        )
        for leaf_id, predictions in plan.leaves
    ]
    return run_corridor_set_search(night, leaf_predictions, reused_differences=reused_differences)


def _leaf_square_rect(
    discs: tuple[tuple[float, float, float], ...], nominal: tuple[float, float]
) -> Rect:
    """Bounding square of a leaf's certified discs in the night's nominal frame (degrees)."""
    east = [(e - nominal[0], r) for e, _, r in discs]
    north = [(n - nominal[1], r) for _, n, r in discs]
    return Rect(
        min(v - r for v, r in east) / 3600.0,
        max(v + r for v, r in east) / 3600.0,
        min(v - r for v, r in north) / 3600.0,
        max(v + r for v, r in north) / 3600.0,
    )


def _leaf_slot_predictions(
    date: str,
    local_times: tuple[float, ...],
    discs: tuple[tuple[float, float, float], ...],
    nominal: tuple[float, float],
    supports: tuple[Rect, ...],
) -> tuple[SlotPrediction, ...]:
    """One leaf's search slots: 3 sigma equals the leaf's certified disc radius (same rule)."""
    return tuple(
        SlotPrediction(
            f"{date}-{index:02d}",
            local_time,
            east - nominal[0],
            north - nominal[1],
            max(0.65, radius / 3.0),
            2.0,
            0.4,
            supports[index],
        )
        for index, (local_time, (east, north, radius)) in enumerate(
            zip(local_times, discs, strict=True)
        )
    )


def _enclosing_slot_predictions(
    date: str,
    local_times: tuple[float, ...],
    leaf_discs: tuple[tuple[tuple[float, float, float], ...], ...],
    nominal: tuple[float, float],
    supports: tuple[Rect, ...],
) -> tuple[SlotPrediction, ...]:
    """Date-level disc enclosing every leaf disc (diagnostics only; never the search region)."""
    rows = []
    for index, local_time in enumerate(local_times):
        centers = np.asarray([leaf[index][:2] for leaf in leaf_discs], dtype=np.float64)
        center = centers.mean(axis=0)
        radius = max(
            float(np.hypot(leaf[index][0] - center[0], leaf[index][1] - center[1]) + leaf[index][2])
            for leaf in leaf_discs
        )
        rows.append(
            SlotPrediction(
                f"{date}-{index:02d}",
                local_time,
                float(center[0] - nominal[0]),
                float(center[1] - nominal[1]),
                max(0.65, radius / 3.0),
                2.0,
                0.4,
                supports[index],
            )
        )
    return tuple(rows)


def _leaf_bundle(
    prediction: InitialModePrediction,
    owned_mode_ids: tuple[str, ...],
    nominal: tuple[float, float],
    predictions: tuple[SlotPrediction, ...],
) -> EnsembleBundle:
    """Per-mode bundle of one leaf's owned modes in the night's nominal frame."""
    owned = set(owned_mode_ids)
    rows = [i for i, mode_id in enumerate(prediction.mode_ids) if mode_id in owned]
    shift = np.asarray(nominal, dtype=np.float64)
    return EnsembleBundle(
        tuple(prediction.mode_ids[i] for i in rows),
        tuple(item.slot_id for item in predictions),
        tuple(item.utc_minutes for item in predictions),
        prediction.centers_arcsec[rows] - shift[None, None, :],
        prediction.covariance_arcsec2[rows],
        prediction.available[rows],
        tuple(item.search_support for item in predictions),
    )


def _measure_link_members(
    link: dict[str, Any],
    night: SyntheticNight,
    times_absolute: tuple[float, ...],
    origin: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure a link at its own chosen member peaks (whole-set links carry them)."""
    frames = [int(frame) for frame in link["member_frames"]]
    times, east, north, sigma = [], [], [], []
    for frame, (x, y), snr in zip(
        frames, link["member_peak_xy"], link["member_peak_snr"], strict=True
    ):
        ra, dec = night.wcs.pixel_to_world_values(x, y)
        e, n = _offset_from_origin(origin, float(ra), float(dec))
        times.append(times_absolute[frame])
        east.append(e)
        north.append(n)
        sigma.append(max(0.25, 1.0 / max(float(snr), 1.0)))
    return (
        np.asarray(times, dtype=np.float64),
        np.asarray(east, dtype=np.float64),
        np.asarray(north, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(frames, dtype=int),
    )


def _stage1_coverage_record(
    corridor_plan: CorridorStagePlan | None,
    plans: dict[str, _DateSearchPlan],
    searches: dict[str, SearchResult],
    provenance: dict[str, dict[str, Any] | None],
    unavailable: dict[str, list[str]],
) -> dict[str, Any]:
    """Per-date, per-leaf record of what was certified, planned, searched and censored."""
    rows: dict[str, Any] = {}
    for date, plan in plans.items():
        result = searches[date]
        detail = provenance.get(date)
        rows[date] = {
            "whole_set": plan.whole_set,
            "searched_leaves": [leaf_id for leaf_id, _ in plan.leaves],
            "leaf_censored_exposures": (
                detail["per_leaf_censored_exposures"]
                if detail is not None
                else {plan.leaves[0][0]: list(result.censored_exposures)}
            ),
            "search_complete": result.complete,
            "links": len(result.links),
            "global_hypotheses_evaluated": result.hypotheses_evaluated,
            "global_maxima_per_exposure": list(result.maxima_per_exposure),
            "caps_multiplied_by_leaf_count": False,
        }
    return {
        "searched_dates": rows,
        "unavailable_dates": unavailable,
        "complete_dates": []
        if corridor_plan is None
        else sorted(d for d in corridor_plan.sets if corridor_plan.complete(d)),
    }


def _stage2_slot_geometry(
    union: dict[str, Any],
    leaf_discs: tuple[tuple[tuple[float, float, float], ...], ...],
) -> tuple[tuple[tuple[float, float], ...], list[float]]:
    """Stage-II slot centres and search sigmas: the sealed union disc, or the leaf-set enclosing disc.

    The two-corridor representation seals the same per-slot geometry from its certified leaf
    discs (centre = mean of leaf centres, radius = enclosing); the single-corridor path is the
    unchanged union.
    """
    if not leaf_discs:
        return (
            tuple((slot["center_arcsec"][0], slot["center_arcsec"][1]) for slot in union["slots"]),
            [max(0.65, slot["radius_arcsec"] / 3.0) for slot in union["slots"]],
        )
    origins, sigmas = [], []
    for index in range(len(leaf_discs[0])):
        center = np.mean([leaf[index][:2] for leaf in leaf_discs], axis=0)
        radius = max(
            float(np.hypot(leaf[index][0] - center[0], leaf[index][1] - center[1]) + leaf[index][2])
            for leaf in leaf_discs
        )
        origins.append((float(center[0]), float(center[1])))
        sigmas.append(max(0.65, radius / 3.0))
    return tuple(origins), sigmas


def _product_ownership(
    fixture: NightFixture,
    plan: _DateSearchPlan,
    origin: tuple[float, float],
    nominal: tuple[float, float],
) -> dict[str, Any]:
    """Canonical-product ownership: each product is processed once; overlap goes to the first leaf.

    Ownership (first sealed leaf whose geometry overlaps the product's actual footprint) is
    shared-work provenance only; every overlapping leaf keeps its eligibility and its modes.
    """
    rows = {}
    for product in fixture.products:
        footprint = _full_product_support(product, origin, nominal)
        overlapping = [
            leaf_id
            for (leaf_id, _), rect in zip(plan.leaves, plan.wide_rects, strict=True)
            if footprint.overlaps(rect)
        ]
        rows[product.product_id] = {
            "first_sealed_leaf_owner": overlapping[0] if overlapping else None,
            "overlapping_leaves": overlapping,
            "processed_once": True,
        }
    return rows


def _multi_corridor_evidence(
    *,
    corridor_plan: CorridorStagePlan,
    stage1_plans: dict[str, _DateSearchPlan],
    stage1_fixtures: list[NightFixture],
    stage1_nominals: dict[str, tuple[float, float]],
    stage1_coverage: dict[str, Any],
    stage1_completeness: dict[str, Any] | None,
    stage1_selection: dict[str, Any],
    stage1_control_decision: dict[str, Any],
    stage1_translated_mode: Any,
    stage1_search_provenance: dict[str, dict[str, Any] | None],
    stage2_plan: CorridorStagePlan | None,
    stage2_search_plan: _DateSearchPlan,
    stage2_search_provenance: dict[str, Any] | None,
    stage2_completeness: dict[str, Any] | None,
    stage2_narrowing: dict[str, Any] | None,
    stage2_stage: NightFixture,
    stage2_nominal: tuple[float, float],
    origin: tuple[float, float],
    commitments: dict[str, Any],
) -> dict[str, Any]:
    """Audit record of the wired multi-corridor path (identities, memberships, plans, accounting)."""
    return {
        "amendment_commit": "e0242aabadfa924a747458756820f7e6a9c614ac",
        "amendment_sha256": "6bc1217da965acc4cfc55301e0d144d15c129ace97b35d7355415aec8667de43",
        "stage1": {
            "corridor_evidence": corridor_plan.evidence,
            "date_search": {
                fixture.date: {
                    "whole_set": stage1_plans[fixture.date].whole_set,
                    "leaf_ids": [leaf_id for leaf_id, _ in stage1_plans[fixture.date].leaves],
                    "selected_product_ids": list(fixture.selected_product_ids),
                    "product_ownership": _product_ownership(
                        fixture,
                        stage1_plans[fixture.date],
                        origin,
                        stage1_nominals[fixture.date],
                    ),
                    "search_provenance": stage1_search_provenance[fixture.date],
                }
                for fixture in stage1_fixtures
            },
            "coverage": stage1_coverage,
            "selection": {
                "selected_date": stage1_selection["selected_date"],
                "qualifying_dates": stage1_selection["qualifying_dates"],
                "status": stage1_selection["status"],
                "rule": "first qualifying night by |midpoint - original midpoint|, frozen chronology",
                "global_k": len(stage1_selection["links"]),
            },
            "completeness": stage1_completeness,
            "whole_set_null_decision": {
                "target_mapping_mode": stage1_control_decision["mode"],
                "narrow_corridor_mode": stage1_translated_mode.mode.value,
                "narrow_translated_feasible_count": stage1_translated_mode.translated_feasible_count,
                "narrow_valid_permutation_count": stage1_translated_mode.valid_permutation_count,
                "narrow_decision_sha256": stage1_translated_mode.decision_sha256,
            },
        },
        "stage2": {
            "representation": "corridor_set" if stage2_plan is not None else "single_corridor",
            "corridor_evidence": None if stage2_plan is None else stage2_plan.evidence,
            "whole_set": stage2_search_plan.whole_set,
            "leaf_ids": [leaf_id for leaf_id, _ in stage2_search_plan.leaves],
            "search_provenance": stage2_search_provenance,
            "product_ownership": _product_ownership(
                stage2_stage, stage2_search_plan, origin, stage2_nominal
            ),
            "completeness": stage2_completeness,
            "narrowing": stage2_narrowing,
        },
        "commitments": commitments,
        "caps_multiplied_by_leaf_count": False,
    }


def _run_full_sequential_feasibility(
    assets: DynamicsAssets, scene: _SequentialScene
) -> dict[str, Any]:
    """Execute the approved end-to-end synthetic positive and negative gates on ``scene``.

    The scene is a required, explicit input: the historical diagnostic wrapper passes the retired
    scene, the dedicated acceptance entrypoint passes the sealed one. There is no default truth.
    """

    origin = scene.origin
    # The synthetic calendar sits inside the pinned Earth-orientation coverage so that every
    # exposure has an exact observer state through the approved observer path.
    origin_time = scene.origin_time
    trajectory = scene.trajectory
    make_night = partial(_make_full_night_products, stream_salts=scene.stream_salts)

    def date_label(day_offset: int) -> str:
        return (origin_time + timedelta(days=day_offset)).date().isoformat()

    day_minus, day_zero, day_plus = date_label(-1), date_label(0), date_label(1)

    def tangent_chart(ra_rad: float, dec_rad: float) -> tuple[float, float]:
        return _offset_from_origin(origin, math.degrees(ra_rad), math.degrees(dec_rad))

    local = tuple(7.5 + 15.0 * index for index in range(6))
    absolute_orig = tuple(value - 37.5 for value in local)
    latent_orig = tuple(trajectory(value) for value in absolute_orig)
    original_search_positions = scene.original_search_positions(absolute_orig, latent_orig)
    # Original pixels and the Phase-05-equivalent measurement table are
    # generated from latent truth, but only the measurement table is exposed to
    # the Phase-06 search fixture.
    original_generated = make_night(
        date=day_zero,
        day_offset=0,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=(0.0, 0.0),
        latent_positions_arcsec=latent_orig,
        search_seed_positions_arcsec=original_search_positions,
    )
    original = original_generated.search_fixture
    original_search_input_digest = _search_visible_digest(original)
    original_search = run_night_search(original.night, original.night.predictions)
    original_truth_perturbed = _shift_generated_latent_truth(
        original_generated,
        east_shift_arcsec=10_000.0,
        north_shift_arcsec=-8_000.0,
        origin_ra_dec=origin,
    )
    original_perturbed_search = run_night_search(
        original_truth_perturbed.search_fixture.night,
        original_truth_perturbed.search_fixture.night.predictions,
    )
    latent_firewall_passed = (
        _search_visible_digest(original_truth_perturbed.search_fixture)
        == original_search_input_digest
        and _search_result_digest(original_perturbed_search)
        == _search_result_digest(original_search)
        and not hasattr(original, "true_positions")
        and all(not hasattr(product, "target_pixel_xy") for product in original.products)
    )
    ot, oe, on, osig = _measure_peaks(
        original_search,
        original.night.predictions,
        original.night,
        times_absolute=absolute_orig,
        origin_ra_dec=origin,
    )
    if len(ot) < 4:
        raise RuntimeError("synthetic original measurements did not recover four members")
    # Pixel-free records of the original night, then release its arrays (bounded lifetimes).
    original_pixel_ledger = _pixel_ledger(original)
    original_image_sha256 = hashlib.sha256(
        np.ascontiguousarray(original.night.images).tobytes()
    ).hexdigest()
    original_perturbed_image_sha256 = hashlib.sha256(
        np.ascontiguousarray(original_truth_perturbed.search_fixture.night.images).tobytes()
    ).hexdigest()
    original_perturbed_input_digest = _search_visible_digest(
        original_truth_perturbed.search_fixture
    )
    original = _release_pixels(original, registered=True)
    original_truth_perturbed = replace(
        original_truth_perturbed,
        search_fixture=_release_pixels(original_truth_perturbed.search_fixture, registered=True),
    )
    original_generated = None
    original_member_indexes = np.asarray((0, 1, 4, 5), dtype=int)
    # Approved physical path, original arc only: the four predeclared members (measured
    # pixels only; latent truth never reaches this code) establish the attributable and the
    # initial range/range-rate family at both grid resolutions before any Stage-I data exist.
    original_batch = _astrometry_batch(
        origin=origin,
        origin_time=origin_time,
        times_min=ot[original_member_indexes],
        east_arcsec=oe[original_member_indexes],
        north_arcsec=on[original_member_indexes],
        sigma_arcsec=osig[original_member_indexes],
        original_count=4,
        label="original",
    )
    original_ensemble = screen_original(original_batch, assets)
    if not original_ensemble.fine.retained:
        raise PhysicalRefitHold(
            "no_physically_admissible_original_family",
            {"original_family": original_ensemble.summary()},
        )

    stage_dates = ((-1, day_minus), (1, day_plus))
    stage1_generated: list[GeneratedNight] = []
    stage1: list[NightFixture] = []
    stage1_predictions: dict[str, tuple[SlotPrediction, ...]] = {}
    stage1_abs_times: dict[str, tuple[float, ...]] = {}
    stage1_family_unions: dict[str, dict[str, Any]] = {}
    stage1_nominals: dict[str, tuple[float, float]] = {}
    stage1_mode_predictions: dict[str, InitialModePrediction] = {}
    stage1_ensembles: dict[str, EnsembleBundle] = {}
    stage1_family_cache: dict[str, tuple[Any, ...]] = {}

    def stage1_family(day_offset: int, date: str) -> tuple[Any, ...]:
        if date not in stage1_family_cache:
            times_abs = tuple(day_offset * 1440.0 + value - 37.5 for value in local)
            latent_positions = tuple(trajectory(value) for value in times_abs)
            stage_epochs = tuple(physical_epoch(origin_time, value) for value in times_abs)
            mode_prediction = propagate_initial_modes(
                original_ensemble.fine.retained,
                original_ensemble.attributable,
                stage_epochs,
                assets,
                tangent_chart,
            )
            family_union = original_family_slot_union(
                original_ensemble,
                stage_epochs,
                assets,
                tangent_chart,
                prediction=mode_prediction,
            )
            stage1_family_cache[date] = (
                times_abs,
                latent_positions,
                stage_epochs,
                mode_prediction,
                family_union,
            )
        return stage1_family_cache[date]

    if _STAGE_PROBE is not None and _STAGE_PROBE(
        "stage1_families",
        {
            "original_ensemble": original_ensemble,
            "families": tuple(
                (date, stage1_family(day_offset, date)) for day_offset, date in stage_dates
            ),
            "origin": origin,
        },
    ):
        return {"stage_probe_stopped": "stage1_families"}
    corridor_plan: CorridorStagePlan | None = None
    if scene.corridor_context is not None:
        corridor_plan = _evaluate_stage1_corridor_sets(
            scene.corridor_context,
            original_ensemble,
            origin,
            tuple((date, stage1_family(day_offset, date)) for day_offset, date in stage_dates),
            original_ensemble.summary(),
        )
    stage1_plans: dict[str, _DateSearchPlan] = {}
    stage1_leaf_bundles: dict[str, list[EnsembleBundle]] = {}
    stage1_unavailable: dict[str, list[str]] = {}
    for day_offset, date in stage_dates:
        times_abs, latent_positions, _stage_epochs, mode_prediction, family_union = stage1_family(
            day_offset, date
        )
        corridor_set = corridor_plan.sets[date] if corridor_plan is not None else None
        if (
            corridor_set is not None
            and corridor_plan is not None
            and not corridor_plan.searchable(date)
        ):
            # Typed unavailable block: every leaf keeps its membership, nothing is reserved or
            # searched, and it can never provide negative evidence.
            stage1_unavailable[date] = sorted(
                {*corridor_set.reasons, *corridor_set.set_reasons}
                | {reason for leaf in corridor_set.leaves for reason in leaf.reasons}
            )
            continue
        whole_set = corridor_set is not None and not (
            len(corridor_set.leaves) == 1
            and corridor_plan is not None
            and corridor_plan.complete(date)
        )
        if corridor_set is None and not family_union["within_two_degree_corridor"]:
            raise PhysicalRefitHold(
                "original_family_envelope_exceeds_two_degree_corridor",
                {"original_family": original_ensemble.summary(), "union": family_union},
            )
        stage1_family_unions[date] = family_union
        if not whole_set:
            nominal_positions = tuple(
                tuple(slot["center_arcsec"]) for slot in family_union["slots"]
            )
            nominal_center = tuple(np.mean(np.asarray(nominal_positions), axis=0).tolist())
            generated = make_night(
                date=date,
                day_offset=day_offset,
                origin_time=origin_time,
                origin_ra_dec=origin,
                nominal_center_arcsec=nominal_center,
                latent_positions_arcsec=latent_positions,
                search_seed_positions_arcsec=nominal_positions,
                plant_mover=False,
            )
            fixture = generated.search_fixture
            # Per-exposure support is derived from the pixels actually registered and searched.
            predictions, slot_nominal = _slot_predictions_from_union(
                date, local, family_union, fixture_slot_supports(fixture)
            )
            leaf_id = corridor_set.leaves[0].leaf_id if corridor_set is not None else "legacy-union"
            stage1_plans[date] = _DateSearchPlan(
                date,
                False,
                ((leaf_id, predictions),),
                predictions,
                (Rect(-1.0, 1.0, -1.0, 1.0),),
            )
            stage1_ensembles[date] = _stage1_ensemble_bundle(
                date, mode_prediction, slot_nominal, predictions
            )
            stage1_leaf_bundles[date] = [stage1_ensembles[date]]
        else:
            assert corridor_set is not None
            certified = [leaf for leaf in corridor_set.leaves if leaf.certified]
            leaf_discs = tuple(leaf_slot_discs(leaf) for leaf in certified)
            nominal_positions = tuple(
                tuple(np.mean([leaf[i][:2] for leaf in leaf_discs], axis=0).tolist())
                for i in range(len(local))
            )
            nominal_center = tuple(np.mean(np.asarray(nominal_positions), axis=0).tolist())
            corridor_by_shutter = {
                f"{date}-s{i}": tuple(
                    _leaf_square_rect((leaf[i],), nominal_center) for leaf in leaf_discs
                )
                for i in range(len(local))
            }
            try:
                generated = make_night(
                    date=date,
                    day_offset=day_offset,
                    origin_time=origin_time,
                    origin_ra_dec=origin,
                    nominal_center_arcsec=nominal_center,
                    latent_positions_arcsec=latent_positions,
                    search_seed_positions_arcsec=nominal_positions,
                    plant_mover=False,
                    corridor_by_shutter=corridor_by_shutter,
                )
            except NoCommonSupport as error:
                raise PhysicalRefitHold(
                    "stage1_no_common_support_for_corridor_set",
                    {
                        "original_family": original_ensemble.summary(),
                        "corridor_evidence": corridor_plan.evidence if corridor_plan else None,
                        "date": date,
                        "detail": str(error),
                    },
                ) from error
            fixture = generated.search_fixture
            supports = fixture_slot_supports(fixture)
            slot_nominal = nominal_center
            leaf_predictions = tuple(
                (leaf.leaf_id, _leaf_slot_predictions(date, local, discs, nominal_center, supports))
                for leaf, discs in zip(certified, leaf_discs, strict=True)
            )
            predictions = _enclosing_slot_predictions(
                date, local, leaf_discs, nominal_center, supports
            )
            stage1_plans[date] = _DateSearchPlan(
                date,
                True,
                leaf_predictions,
                predictions,
                tuple(_leaf_square_rect(discs, nominal_center) for discs in leaf_discs),
                tuple(leaf.owned_mode_ids for leaf in certified),
            )
            stage1_ensembles[date] = _stage1_ensemble_bundle(
                date, mode_prediction, slot_nominal, predictions
            )
            stage1_leaf_bundles[date] = [
                _leaf_bundle(mode_prediction, leaf.owned_mode_ids, nominal_center, leaf_preds)
                for leaf, (_, leaf_preds) in zip(certified, leaf_predictions, strict=True)
            ]
        stage1_nominals[date] = slot_nominal
        stage1_mode_predictions[date] = mode_prediction
        stage1.append(fixture)
        stage1_generated.append(generated)
        stage1_predictions[date] = predictions
        stage1_abs_times[date] = times_abs
    if not stage1:  # pragma: no cover - the sealed plan guarantees a searchable block
        raise RuntimeError("no Stage-I block is searchable after the sealed corridor plan")

    # Geometry uses the full two-degree prediction envelope, while each local
    # pixel product supports only the footprint intersections it actually has.
    support_by_exposure = {
        prediction.slot_id: prediction.search_support
        for fixture in stage1
        for prediction in stage1_predictions[fixture.date]
        if prediction.search_support is not None
    }
    slots_by_date = {
        fixture.date: tuple(
            SlotPrediction(
                slot.slot_id,
                slot.utc_minutes,
                slot.x_arcsec,
                slot.y_arcsec,
                slot.sigma_arcsec,
                slot.trail_x_arcsec,
                slot.trail_y_arcsec,
                support_by_exposure[slot.slot_id],
            )
            for slot in stage1_predictions[fixture.date]
        )
        for fixture in stage1
    }
    any_whole_set = any(plan.whole_set for plan in stage1_plans.values())
    if any_whole_set:
        # One whole-set mapping decision: every leaf of every searched night is transformed
        # alike, every mapped leaf must be supported, and effectiveness is universal over modes.
        mode = select_whole_set_null_mode(
            target_leaf_rects=tuple(
                rect for plan in stage1_plans.values() for rect in plan.wide_rects
            ),
            support_by_exposure=support_by_exposure,
            leaf_slots_by_date={
                date: [predictions for _, predictions in plan.leaves]
                for date, plan in stage1_plans.items()
            },
            leaf_bundles_by_date=stage1_leaf_bundles,
            queue_digest=canonical_sha256([fixture.selected_product_ids for fixture in stage1]),
            psf_fwhm_arcsec=2.5,
        )
    else:
        mode = select_stage1_null_mode(
            target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
            support_by_exposure=support_by_exposure,
            slots_by_date=slots_by_date,
            queue_digest=canonical_sha256([fixture.selected_product_ids for fixture in stage1]),
            psf_fwhm_arcsec=2.5,
            ensembles=stage1_ensembles,
        )
    # The approved control rule is applied as written. Under physically honest predictions the
    # search disc exceeds the motion across the night, so the time-permutation controls are
    # ineffective and the wide corridor admits no translated control: the rule STOPs and
    # strengthened eligibility is withheld. The remaining physical chain still runs below as a
    # labelled diagnostic continuation so its own result is on record.
    stage1_controls_feasible = (
        mode.mode is NullMode.TIME_PERMUTATION and mode.valid_permutation_count >= 10
    )
    stage1_null_geometry = _stage1_null_geometry_diagnosis(
        stage1, slots_by_date, support_by_exposure, stage1_nominals, origin
    )
    stage1_control_decision = {
        "mode": mode.mode.value,
        "translated_feasible_count": mode.translated_feasible_count,
        "valid_permutation_count": mode.valid_permutation_count,
        "stop_reason": mode.stop_reason,
        "decision_sha256": mode.decision_sha256,
        "slot_search_radius_arcsec": {
            date: [round(3.0 * slot.sigma_arcsec, 3) for slot in slots]
            for date, slots in slots_by_date.items()
        },
        "track_motion_across_night_arcsec": {
            date: round(
                math.hypot(
                    slots[-1].x_arcsec - slots[0].x_arcsec, slots[-1].y_arcsec - slots[0].y_arcsec
                ),
                3,
            )
            for date, slots in slots_by_date.items()
        },
        "local_support_half_width_arcsec": round(
            0.5 * 3600.0 * min(rect.width_deg for rect in support_by_exposure.values()), 3
        ),
        "permutation_effectiveness_rule": (
            "per retained mode: displacement > max(2, PSF) and Mahalanobis > 3 under "
            "A_m = Sigma_m(reassigned slot) + (0.25 arcsec)^2 I, for at least two slots "
            ">= 15 min apart; a mapping is effective only if effective for every mode"
        ),
        "controls_feasible": stage1_controls_feasible,
        "null_geometry_diagnosis": stage1_null_geometry,  # union-radius rows (legacy, search geometry)
        "per_mode_ensemble": {
            date: {
                "mode_set": "retained fine (n=256) initial modes",
                "propagation": mode_summary(stage1_mode_predictions[date]),
                "bundle_sha256": stage1_ensembles[date].digest(),
                "mode_ids_sha256": canonical_sha256(list(stage1_ensembles[date].mode_ids)),
            }
            for date in sorted(stage1_ensembles)
        },
        "initial_covariance_sha256": original_ensemble.fine.covariance_sha256,
    }
    if _STAGE_PROBE is not None and _STAGE_PROBE(
        "null_mode",
        {
            "original_ensemble": original_ensemble,
            "slots_by_date": slots_by_date,
            "support_by_exposure": support_by_exposure,
            "mode_predictions": stage1_mode_predictions,
            "ensembles": stage1_ensembles,
            "mode": mode,
            "nominals": stage1_nominals,
            "family_unions": stage1_family_unions,
            "assets": assets,
            "tangent_chart": tangent_chart,
            "times_abs": stage1_abs_times,
            "origin_time": origin_time,
            "control_decision": stage1_control_decision,
        },
    ):
        return {"stage_probe_stopped": "null_mode"}
    # Target pixels are searched only after the geometry/reference-only mode and
    # trial list have been fixed. The same sealed leave-one-out maps may be
    # reused, but every target/null run repeats static rejection, peak finding,
    # caps and linkage.
    if not all(fit.passed for fixture in stage1 for fit in fixture.calibration):
        raise RuntimeError("Stage-I Gaia/reference calibration failed before search")
    # The source pixels are planted only after the geometry-only null decision,
    # its ordered trial roster and reference calibration have been sealed.
    generated = fixture = None  # release the last pre-materialisation night
    stage1_pixel_ledgers = {
        g.search_fixture.date: _pixel_ledger(g.search_fixture) for g in stage1_generated
    }
    stage1 = [
        _release_pixels(_materialize_full_mover_after_seal(g)) for g in stage1_generated
    ]  # natives are not read again
    stage1_generated = None
    # Leave-one-out images are immutable pixel-derived intermediates for each
    # Stage-I date. Every null trial re-runs static rejection, matched filtering,
    # peak caps and linkage against these exact sealed difference maps.
    stage1_differences = {
        fixture.date: _leave_one_out(fixture.night, tuple(range(len(fixture.night.times_minutes))))
        for fixture in stage1
    }
    stage1_search_provenance: dict[str, dict[str, Any] | None] = {}
    stage1_searches = {}
    for fixture in stage1:
        stage1_searches[fixture.date], stage1_search_provenance[fixture.date] = _run_date_search(
            fixture.night,
            stage1_plans[fixture.date],
            reused_differences=stage1_differences[fixture.date],
        )
    stage1_midpoints = {
        fixture.date: fixture.products[0].midpoint_utc
        + (fixture.products[-1].midpoint_utc - fixture.products[0].midpoint_utc) / 2
        for fixture in stage1
    }
    # Pre-refit common-mode screen (PlanDoc 6.2): a formed link qualifies only if one retained
    # mode is compatible with every member. The search corridor (union) test is separate.
    stage1_searches_unscreened = stage1_searches
    stage1_searches, stage1_common_mode_screen = _apply_common_mode_screen(
        stage1_searches_unscreened,
        stage1,
        stage1_predictions,
        stage1_mode_predictions,
        stage1_abs_times,
        origin,
    )
    if _STAGE_PROBE is not None and _STAGE_PROBE(
        "target_screen",
        {
            "searches": stage1_searches_unscreened,
            "screened": stage1_searches,
            "screen": stage1_common_mode_screen,
            "mode_predictions": stage1_mode_predictions,
            "differences": stage1_differences,
            "predictions": stage1_predictions,
            "fixtures": stage1,
        },
    ):
        return {"stage_probe_stopped": "target_screen"}
    stage1_selection = select_first_qualifying_stage1_night(
        stage1_searches,
        stage1_midpoints,
        original_midpoint_utc=origin_time + timedelta(minutes=45.0),
    )
    stage1_coverage_record = _stage1_coverage_record(
        corridor_plan, stage1_plans, stage1_searches, stage1_search_provenance, stage1_unavailable
    )
    if stage1_selection["selected_date"] is None:
        if corridor_plan is not None:
            raise PhysicalRefitHold(
                "stage1_no_qualifying_opportunity_under_corridor_set_coverage",
                {
                    "original_family": original_ensemble.summary(),
                    "corridor_evidence": corridor_plan.evidence,
                    "stage1_coverage": stage1_coverage_record,
                    "stage1_selection": {
                        key: stage1_selection[key] for key in ("selected_date", "status")
                    },
                },
            )
        raise RuntimeError("no synthetic Stage-I night qualified under the frozen link rule")
    stage1_completeness: dict[str, Any] | None = None
    if corridor_plan is not None:
        # The mandatory completeness rule applies to every leaf required at the opportunity that
        # the frozen first-qualifying-night rule actually selected, not to every date.
        selected_provenance = stage1_search_provenance[stage1_selection["selected_date"]]
        selected_result = stage1_searches[stage1_selection["selected_date"]]
        searched_leaf_ids = [
            leaf_id
            for leaf_id, _ in stage1_plans[stage1_selection["selected_date"]].leaves
            if selected_result.complete
            and not (
                selected_provenance["per_leaf_censored_exposures"][leaf_id]
                if selected_provenance is not None
                else selected_result.censored_exposures
            )
        ]
        stage1_completeness = positive_fixture_completeness(
            [corridor_plan.sets[stage1_selection["selected_date"]]],
            corridor_plan.plan,
            searched_leaf_ids,
        )
        if not stage1_completeness["pass_permitted"]:
            raise PhysicalRefitHold(
                "selected_stage1_opportunity_incomplete_physical_family_coverage",
                {
                    "original_family": original_ensemble.summary(),
                    "corridor_evidence": corridor_plan.evidence,
                    "stage1_coverage": stage1_coverage_record,
                    "stage1_completeness": stage1_completeness,
                    "stage1_selected_date": stage1_selection["selected_date"],
                    "stage1_selected_links": len(stage1_selection["links"]),
                    "stage1_control_decision_mode": mode.mode.value,
                },
            )
    qualifying = [
        fixture for fixture in stage1 if fixture.date in stage1_selection["qualifying_dates"]
    ]
    selected_date = stage1_selection["selected_date"]
    selected_stage1 = next(fixture for fixture in stage1 if fixture.date == selected_date)
    allnight_links = {fixture.date: len(stage1_searches[fixture.date].links) for fixture in stage1}
    selected_links = stage1_selection["links"]
    k_state = "ambiguous_overflow" if len(selected_links) > 2 else "within_k"
    null_trials = []
    for trial in mode.permutation_trials:
        trial_links: dict[str, int] = {}
        trial_links_unscreened: dict[str, int] = {}
        trial_screen_evidence: dict[str, Any] = {}
        trial_searches: dict[str, SearchResult] = {}
        completed = True
        hypotheses = 0
        for fixture in stage1:
            canonical = stage1_predictions[fixture.date]
            mapping = trial.mappings[fixture.date]
            permuted = _transform_predictions(canonical, mapping=mapping)
            replay_raw, _replay_provenance = _run_date_search(
                fixture.night,
                stage1_plans[fixture.date],
                mapping=mapping,
                reused_differences=stage1_differences[fixture.date],
            )
            # The same mapping gates each link member against the mode prediction taken from
            # the permuted slot (member in image i vs mode m's prediction from slot mapping[i]).
            replay_screen, replay_screen_evidence = _apply_common_mode_screen(
                {fixture.date: replay_raw},
                [fixture],
                {fixture.date: permuted},
                stage1_mode_predictions,
                stage1_abs_times,
                origin,
                mappings=trial.mappings,
                persist_mode_ids=False,
            )
            replay = replay_screen[fixture.date]
            trial_screen_evidence[fixture.date] = replay_screen_evidence[fixture.date]
            trial_links_unscreened[fixture.date] = len(replay_raw.links)
            trial_searches[fixture.date] = replay
            trial_links[fixture.date] = len(replay.links)
            hypotheses += replay.hypotheses_evaluated
            completed &= replay.complete and not replay.censored_exposures
        if completed:
            null_selection = select_first_qualifying_stage1_night(
                trial_searches,
                stage1_midpoints,
                original_midpoint_utc=origin_time + timedelta(minutes=45.0),
            )
            selected_null_date = null_selection["selected_date"]
        else:
            selected_null_date = None
        null_trials.append(
            {
                "trial_id": trial.trial_id,
                "completed": bool(completed),
                "all_night_links": trial_links,
                "all_night_links_before_common_mode_screen": trial_links_unscreened,
                "common_mode_screen": trial_screen_evidence,
                "selected_first_qualifying_date": selected_null_date,
                "k_count": (
                    len(null_selection["links"])
                    if completed and selected_null_date is not None
                    else 0
                ),
                "k_state": null_selection["status"] if completed else "censored",
                "hypotheses": hypotheses,
                "stage2_opened": False,
            }
        )
    valid_nulls = [row for row in null_trials if row["completed"]]
    if stage1_controls_feasible and len(valid_nulls) < 10:
        raise RuntimeError("fewer than ten full-process Stage-I null controls completed")

    chosen_search = stage1_searches[selected_date]
    selected_prediction = stage1_predictions[selected_date]
    chosen_times = stage1_abs_times[selected_date]
    if "member_peak_xy" in selected_links[0]:
        mt, me, mn, ms, measured_frames = _measure_link_members(
            selected_links[0], selected_stage1.night, chosen_times, origin
        )
    else:
        mt, me, mn, ms, measured_frames = _measure_peaks(
            chosen_search,
            selected_prediction,
            selected_stage1.night,
            times_absolute=chosen_times,
            origin_ra_dec=origin,
            return_frames=True,
        )
    selected_member_frames = tuple(selected_links[0]["member_frames"])
    # Measurements are returned only for shutters with a close peak; map members by shutter.
    frame_to_row = {int(frame): row for row, frame in enumerate(measured_frames)}
    stage1_member_indexes = np.asarray(
        [frame_to_row[frame] for frame in selected_member_frames], dtype=int
    )
    measured_times = np.concatenate([ot[original_member_indexes], mt[stage1_member_indexes]])
    measured_east = np.concatenate([oe[original_member_indexes], me[stage1_member_indexes]])
    measured_north = np.concatenate([on[original_member_indexes], mn[stage1_member_indexes]])
    measured_sigma = np.concatenate([osig[original_member_indexes], ms[stage1_member_indexes]])
    # Retired tangent-plane fit: diagnostic only. It never feeds the Stage-II prediction,
    # mode selection, linkage or eligibility.
    try:
        legacy_diagnostic_modes = legacy_tangent_plane_diagnostic_fit(
            measured_times,
            measured_east,
            measured_north,
            measured_sigma,
            original_count=len(original_member_indexes),
        )
    except ValueError:
        legacy_diagnostic_modes = ()
    # Approved Stage-I refit: every retained original seed is refit on the measured original
    # members plus the measured members of the selected qualifying Stage-I link only.
    full_batch = _astrometry_batch(
        origin=origin,
        origin_time=origin_time,
        times_min=measured_times,
        east_arcsec=measured_east,
        north_arcsec=measured_north,
        sigma_arcsec=measured_sigma,
        original_count=len(original_member_indexes),
        label="original+stage1",
    )
    link_ensemble = refit_link(original_ensemble, full_batch, assets)
    stage1_link_membership_record = _stage1_link_membership(
        stage1_searches, selected_date, selected_member_frames, stage1, len(measured_times)
    )
    refit_evidence = {
        "original_family": original_ensemble.summary(),
        "stage1_link_membership": stage1_link_membership_record,
        "stage1_common_mode_screen": stage1_common_mode_screen,
        "stage1_link": link_ensemble.summary(),
        "stage1_control_decision": stage1_control_decision,
        "synthetic_mover": scene.truth_evidence,
    }
    if not link_ensemble.modes:
        raise PhysicalRefitHold("no_supported_stage1_physical_mode", refit_evidence)
    # Select a held-back night opposite the actual selected Stage-I night.
    # Both searched Stage-I dates are excluded; use the next deterministic
    # outer-domain candidate at 46 h, leaving the full six-shutter sequence
    # inside the approved +/-48 h midpoint domain.
    stage1_mid = stage1_midpoints[selected_date]
    stage1_side = -1 if stage1_mid < origin_time else 1
    stage2_offset_hours = 46 if stage1_side < 0 else -46
    stage2_selected = choose_stage2_date(
        original_midpoint_utc=origin_time,
        stage1_midpoint_utc=stage1_mid,
        candidates=(origin_time + timedelta(hours=stage2_offset_hours),),
    )
    if stage2_selected is None:
        raise RuntimeError("frozen Stage-II date rule found no opposite-side candidate")
    stage2_date = stage2_selected.date().isoformat()
    stage2_day = (stage2_selected - origin_time).total_seconds() / 86400.0
    stage2_abs_times = tuple(stage2_day * 1440.0 + value - 37.5 for value in local)
    if _STAGE_PROBE is not None and _STAGE_PROBE(
        "stage2_before_seal", {"link_ensemble": link_ensemble, "origin": origin}
    ):
        return {"stage_probe_stopped": "stage2_before_seal"}
    physical_prediction = seal_stage2_prediction(
        link_ensemble,
        tuple(physical_epoch(origin_time, value) for value in stage2_abs_times),
        assets,
        tangent_chart,
        reference_epoch_tai=original_ensemble.attributable.t0_tai,
    )
    stage2_epochs = tuple(physical_epoch(origin_time, value) for value in stage2_abs_times)
    before_stage2_prediction = None
    if scene.corridor_context is not None:
        before_stage2_prediction = propagate_initial_modes(
            original_ensemble.fine.retained,
            original_ensemble.attributable,
            stage2_epochs,
            assets,
            tangent_chart,
        )
    original_family_at_stage2 = original_family_slot_union(
        original_ensemble,
        stage2_epochs,
        assets,
        tangent_chart,
        prediction=before_stage2_prediction,
    )
    stage2_corridor_plan: CorridorStagePlan | None = None
    stage2_leaf_discs: tuple[tuple[tuple[float, float, float], ...], ...] = ()
    stage2_narrowing: dict[str, Any] | None = None
    if not physical_prediction.union["within_two_degree_corridor"]:
        if scene.corridor_context is None:
            raise PhysicalRefitHold(
                "stage2_prediction_envelope_exceeds_two_degree_corridor",
                refit_evidence | {"stage2_union": physical_prediction.union},
            )
        # The complete Stage-II prediction does not certify as one corridor: apply the approved
        # deterministic split to the complete sealed retained family, seal its request plan, and
        # require every leaf (the positive fixture needs the complete Stage-II family).
        stage2_geometry = family_geometry_from_link_prediction(
            link_ensemble,
            physical_prediction,
            int(original_ensemble.fine.resolution),
            f"stage2:{stage2_date}",
        )
        if _STAGE_PROBE is not None and _STAGE_PROBE(
            "stage2_corridor_geometry",
            {
                "geometry": stage2_geometry,
                "chart": SkyOffsetChart(origin),
                "identity": scene.corridor_context.identity,
            },
        ):
            return {"stage_probe_stopped": "stage2_corridor_geometry"}
        stage2_set = apply_area_limits(
            build_corridor_set(
                stage2_geometry,
                SkyOffsetChart(origin),
                identity=scene.corridor_context.identity,
                amended_reviewer_approval_sha256=scene.corridor_context.amended_reviewer_approval_sha256,
            )
        )
        stage2_corridor_plan = _seal_stage_corridors(
            "stage2", {stage2_date: stage2_set}, link_ensemble.summary()
        )
        if not stage2_corridor_plan.complete(stage2_date):
            raise PhysicalRefitHold(
                "stage2_incomplete_physical_family_coverage",
                refit_evidence
                | {
                    "stage2_corridor_evidence": stage2_corridor_plan.evidence,
                    "coverage_reasons": _stage_coverage_reasons(
                        stage2_corridor_plan.sets, stage2_corridor_plan.plan
                    ),
                },
            )
        stage2_leaf_discs = tuple(leaf_slot_discs(leaf) for leaf in stage2_set.leaves)
    stage2_predictions_origin, stage2_sigma = _stage2_slot_geometry(
        physical_prediction.union, stage2_leaf_discs
    )
    stage2_center = tuple(np.mean(np.asarray(stage2_predictions_origin), axis=0).tolist())
    if stage2_corridor_plan is not None and before_stage2_prediction is not None:
        if _STAGE_PROBE is not None and _STAGE_PROBE("stage2_narrowing_before_set", {}):
            return {"stage_probe_stopped": "stage2_narrowing_before_set"}
        before_set = apply_area_limits(
            build_corridor_set(
                family_geometry_from_prediction(
                    original_ensemble, before_stage2_prediction, f"stage2-before:{stage2_date}"
                ),
                SkyOffsetChart(origin),
                identity=scene.corridor_context.identity,
                amended_reviewer_approval_sha256=scene.corridor_context.amended_reviewer_approval_sha256,
            )
        )
        stage2_narrowing = compare_complete_unions(
            [before_set], [stage2_corridor_plan.sets[stage2_date]]
        ) | {
            "before_union_area_deg2": complete_union_area_deg2(before_set),
            "after_union_area_deg2": complete_union_area_deg2(
                stage2_corridor_plan.sets[stage2_date]
            ),
            "governed_domain": f"stage2:{stage2_date}",
            "before_set_status": before_set.status,
            "comparison": "complete certified metadata unions; no leaf is omitted",
        }
    # The Stage-II product queue seals before pixels exist; qualified support is derived from the
    # processed pixels after generation. The sealed commitment carries the derivation rule.
    stage2_support_rule = "full_product_qualified_pixel_support_v1"

    def compute_sealed_digest() -> str:
        return canonical_sha256(
            {
                "stage1_dates": [fixture.date for fixture in stage1],
                "selected_stage1_date": selected_date,
                "measured_times": measured_times.tolist(),
                "measured_east": measured_east.tolist(),
                "measured_north": measured_north.tolist(),
                "measurement_sigma_arcsec": measured_sigma.tolist(),
                "physical_prediction_digest": physical_prediction.digest,
                "retained_physical_mode_digest": link_ensemble.mode_digest,
                "retained_physical_mode_ids": list(physical_prediction.mode_ids),
                "original_family_ledger_sha256": {
                    str(n): screen.ledger_sha256 for n, screen in original_ensemble.screens.items()
                },
                "stage2_date": stage2_date,
                "stage2_opposite_time_side": (
                    (stage1_mid < origin_time) != (stage2_selected < origin_time)
                ),
                "stage2_prediction": [list(value) for value in stage2_predictions_origin],
                "stage2_sigma_arcsec": stage2_sigma,
                "stage2_support_rule": stage2_support_rule,
                "stage2_center": list(stage2_center),
                **(
                    {
                        "stage2_corridor_set_digest": stage2_corridor_plan.evidence[
                            "corridor_set_digest"
                        ],
                        "stage2_request_plan_sha256": stage2_corridor_plan.plan.digest(),
                        "stage2_leaf_discs": [
                            [list(disc) for disc in leaf] for leaf in stage2_leaf_discs
                        ],
                    }
                    if stage2_corridor_plan is not None
                    else {}
                ),
            }
        )

    sealed_prediction_digest = compute_sealed_digest()
    full_mode_digest_at_seal = link_ensemble.mode_digest
    # Only after this seal are held-back products, reference rows and pixels built.
    stage2_positions = tuple(trajectory(value) for value in stage2_abs_times)
    stage2_corridors = (
        {
            f"{stage2_date}-s{i}": tuple(
                _leaf_square_rect((leaf[i],), stage2_center) for leaf in stage2_leaf_discs
            )
            for i in range(len(local))
        }
        if stage2_leaf_discs
        else None
    )
    try:
        stage2_generated = make_night(
            date=stage2_date,
            day_offset=stage2_day,
            origin_time=origin_time,
            origin_ra_dec=origin,
            nominal_center_arcsec=stage2_center,
            latent_positions_arcsec=stage2_positions,
            search_seed_positions_arcsec=stage2_predictions_origin,
            plant_mover=False,
            corridor_by_shutter=stage2_corridors,
        )
    except NoCommonSupport as error:
        if stage2_corridors is None:
            raise
        raise PhysicalRefitHold(
            "stage2_no_common_support_for_corridor_set",
            refit_evidence
            | {
                "stage2_corridor_evidence": stage2_corridor_plan.evidence
                if stage2_corridor_plan
                else None,
                "detail": str(error),
            },
        ) from error
    stage2_pixel_ledger = _pixel_ledger(stage2_generated.search_fixture)

    def _ledger_for(fixture: NightFixture) -> dict[str, Any]:
        if fixture.date == original.date:
            return original_pixel_ledger
        return stage1_pixel_ledgers.get(fixture.date, stage2_pixel_ledger)

    stage2_prediction_before_truth_perturbation = sealed_prediction_digest
    stage2_perturbed_truth = _shift_generated_latent_truth(
        stage2_generated,
        east_shift_arcsec=10_000.0,
        north_shift_arcsec=-8_000.0,
        origin_ra_dec=origin,
    )
    stage2_search_input_digest = _search_visible_digest(stage2_generated.search_fixture)
    if _search_visible_digest(stage2_perturbed_truth.search_fixture) != stage2_search_input_digest:
        raise RuntimeError("latent Stage-II truth changed search-visible fixture state")
    # Materialisation never mutates the sealed native products, so the perturbed-truth run needs no
    # deep copy of the fixture (the two runs plant onto separate transient copies).
    # Stage-II pixels are created only after the measured-position prediction
    # digest and exact product queue are fixed above.
    stage2_fixture = _materialize_full_mover_after_seal(stage2_generated)
    stage2_supports = fixture_slot_supports(stage2_fixture)
    stage2_predictions = tuple(
        SlotPrediction(
            f"{stage2_date}-{index:02d}",
            local[index],
            stage2_predictions_origin[index][0] - stage2_center[0],
            stage2_predictions_origin[index][1] - stage2_center[1],
            stage2_sigma[index],
            2.0,
            0.4,
            stage2_supports[index],
        )
        for index in range(6)
    )
    if stage2_leaf_discs:
        stage2_leaf_predictions = tuple(
            (
                leaf.leaf_id,
                _leaf_slot_predictions(stage2_date, local, discs, stage2_center, stage2_supports),
            )
            for leaf, discs in zip(
                stage2_corridor_plan.sets[stage2_date].leaves, stage2_leaf_discs, strict=True
            )
        )
        stage2_plan = _DateSearchPlan(
            stage2_date,
            True,
            stage2_leaf_predictions,
            stage2_predictions,
            tuple(_leaf_square_rect(discs, stage2_center) for discs in stage2_leaf_discs),
        )
    else:
        stage2_plan = _DateSearchPlan(
            stage2_date,
            False,
            (("legacy-union", stage2_predictions),),
            stage2_predictions,
            (Rect(-1.0, 1.0, -1.0, 1.0),),
        )
    stage2_search_night = replace(stage2_fixture.night, predictions=stage2_predictions)
    stage2_search, stage2_search_provenance = _run_date_search(stage2_search_night, stage2_plan)
    perturbed_stage2_fixture = _materialize_full_mover_after_seal(stage2_perturbed_truth)
    perturbed_stage2_search_night = replace(
        perturbed_stage2_fixture.night,
        predictions=stage2_predictions,
    )
    perturbed_stage2_search, _ = _run_date_search(perturbed_stage2_search_night, stage2_plan)
    perturbed_stage2_fixture = perturbed_stage2_search_night = None
    stage2_generated = replace(
        stage2_generated,
        search_fixture=_release_pixels(stage2_generated.search_fixture, registered=True),
    )
    stage2_perturbed_truth = replace(
        stage2_perturbed_truth,
        search_fixture=_release_pixels(stage2_perturbed_truth.search_fixture, registered=True),
    )
    stage2_fixture = _release_pixels(stage2_fixture)
    # Post-seal firewall: the latent Stage-II truth was perturbed (and Stage-II pixels were
    # rendered from it) after the physical prediction was sealed. Re-derive every sealed
    # artifact from the sealed objects and require them unchanged.
    post_seal_firewall = {
        "perturbation_changed_latent_truth": (
            stage2_perturbed_truth.latent_truth.positions_arcsec
            != stage2_generated.latent_truth.positions_arcsec
        ),
        "retained_physical_modes_unchanged": link_ensemble.mode_digest == full_mode_digest_at_seal,
        "retained_mode_ids_unchanged": tuple(m.mode_id for m in link_ensemble.modes)
        == physical_prediction.mode_ids,
        "physical_prediction_digest_unchanged": recompute_prediction_digest(
            link_ensemble, physical_prediction
        )
        == physical_prediction.digest,
        "sealed_commitment_unchanged": compute_sealed_digest() == sealed_prediction_digest,
        "stage2_positions_unchanged": _stage2_slot_geometry(
            physical_prediction.union, stage2_leaf_discs
        )[0]
        == stage2_predictions_origin,
        "stage2_envelopes_unchanged": _stage2_slot_geometry(
            physical_prediction.union, stage2_leaf_discs
        )[1]
        == stage2_sigma,
        "product_queue_unchanged": stage2_generated.search_fixture.selected_product_ids
        == stage2_perturbed_truth.search_fixture.selected_product_ids,
    }
    post_seal_firewall["passed"] = all(post_seal_firewall.values())
    stage2_prediction_independent_of_perturbed_truth = (
        sealed_prediction_digest == stage2_prediction_before_truth_perturbation
        and post_seal_firewall["passed"]
        and len(stage2_search.links) == 1
        and len(perturbed_stage2_search.links) == 0
    )
    if stage2_plan.whole_set:
        stage2_controls, stage2_valid_controls, stage2_censored = _stage2_translated_nulls_set(
            stage2_search_night, stage2_plan
        )
    else:
        stage2_controls, stage2_valid_controls, stage2_censored = _stage2_translated_nulls(
            stage2_search_night
        )
    stage2_search_night = _release_night(stage2_search_night)
    stage2_fixture = _release_pixels(stage2_fixture, native=False, registered=True)

    stage1_corridors = tuple(
        _prediction_corridor(predictions) for predictions in stage1_predictions.values()
    )
    stage1_narrow = Rect(
        min(rect.x_min_deg for rect in stage1_corridors),
        max(rect.x_max_deg for rect in stage1_corridors),
        min(rect.y_min_deg for rect in stage1_corridors),
        max(rect.y_max_deg for rect in stage1_corridors),
    )
    if any_whole_set:
        translated_mode = select_whole_set_null_mode(
            target_leaf_rects=tuple(
                _prediction_corridor(predictions)
                for plan in stage1_plans.values()
                for _, predictions in plan.leaves
            ),
            support_by_exposure=support_by_exposure,
            leaf_slots_by_date={
                date: [predictions for _, predictions in plan.leaves]
                for date, plan in stage1_plans.items()
            },
            leaf_bundles_by_date=stage1_leaf_bundles,
            queue_digest=canonical_sha256([fixture.selected_product_ids for fixture in stage1]),
            psf_fwhm_arcsec=2.5,
        )
    else:
        translated_mode = select_stage1_null_mode(
            target_corridor=stage1_narrow,
            support_by_exposure=support_by_exposure,
            slots_by_date=slots_by_date,
            queue_digest=canonical_sha256([fixture.selected_product_ids for fixture in stage1]),
            psf_fwhm_arcsec=2.5,
        )
    translated_trials = _evaluate_translated_controls(
        {fixture.date: fixture.night for fixture in stage1},
        stage1_predictions,
        stage1_differences,
        translated_mode.translated_offsets_arcsec,
        selected_midpoints_utc=stage1_midpoints,
        original_midpoint_utc=origin_time + timedelta(minutes=45.0),
        plans_by_date=stage1_plans if any_whole_set else None,
    )
    control_mask_hole = None
    if translated_mode.translated_offsets_arcsec:
        hole_dx, hole_dy = translated_mode.translated_offsets_arcsec[0]
        hole_plan = stage1_plans[selected_date]
        hole_source = (hole_plan.leaves[0][1] if hole_plan.whole_set else hole_plan.enclosing)[0]
        first_control_slot = replace(
            hole_source,
            x_arcsec=hole_source.x_arcsec + hole_dx,
            y_arcsec=hole_source.y_arcsec + hole_dy,
        )
        hole_x, hole_y = _prediction_pixel(
            selected_stage1.night.wcs,
            first_control_slot.x_arcsec,
            first_control_slot.y_arcsec,
        )
        control_masks = np.array(selected_stage1.night.masks, copy=True)
        control_masks[0, round(hole_y), round(hole_x)] = True
        control_hole_night = replace(selected_stage1.night, masks=control_masks)
        control_mask_hole, _ = _run_date_search(
            control_hole_night, hole_plan, shift=(hole_dx, hole_dy)
        )

    stage1_differences = None
    stage1 = [_release_pixels(fixture, native=False, registered=True) for fixture in stage1]
    selected_stage1 = next(fixture for fixture in stage1 if fixture.date == selected_date)
    control_hole_night = None
    # The held-back decoy uses the actual Stage-II products/references/WCS and
    # static scene, but contains no planted moving source.
    heldback_decoy_generated = make_night(
        date=stage2_date,
        day_offset=stage2_day,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=stage2_center,
        latent_positions_arcsec=stage2_positions,
        search_seed_positions_arcsec=stage2_predictions_origin,
        plant_mover=False,
        static_contaminant=True,
    )
    heldback_decoy_fixture = heldback_decoy_generated.search_fixture
    heldback_decoy_search, _ = _run_date_search(heldback_decoy_fixture.night, stage2_plan)

    # Exercise fail-closed maxima overflow through the actual pixel search.
    clutter_images = np.array(heldback_decoy_fixture.night.images, copy=True)
    clutter_height, clutter_width = clutter_images.shape[1:]
    for row in range(9):
        for column in range(9):
            plant_gaussian(
                clutter_images[0],
                clutter_width / 2.0 + 48.0 * (column - 4),
                clutter_height / 2.0 + 48.0 * (row - 4),
                32.0,
                sigma=1.1,
            )
    clutter_night = replace(heldback_decoy_fixture.night, images=clutter_images)
    clutter_search, _ = _run_date_search(clutter_night, stage2_plan)
    clutter_night = clutter_images = None
    heldback_decoy_fixture = _release_pixels(heldback_decoy_fixture, registered=True)
    heldback_decoy_generated = None

    # Execute controls through calibration rather than manufacturing a result.
    all_products = [
        product for fixture in (original, *stage1, stage2_fixture) for product in fixture.products
    ]
    all_fits = [
        fit for fixture in (original, *stage1, stage2_fixture) for fit in fixture.calibration
    ]
    second_night_local_reference = {
        "date": stage2_date,
        "product_count": len(stage2_fixture.products),
        "unique_source_set_digests": sorted(
            {
                canonical_sha256([row["source_id"] for row in product.reference_rows])
                for product in stage2_fixture.products
            }
        ),
        "local_reference_query_slots": len(stage2_fixture.products),
        "unique_per_product_source_sets": len(
            {
                canonical_sha256([row["source_id"] for row in product.reference_rows])
                for product in stage2_fixture.products
            }
        ),
        "all_products_have_local_reference_set": all(
            bool(product.reference_rows) for product in stage2_fixture.products
        ),
    }

    plus_day_scenario_center = tuple(
        np.mean(np.asarray([trajectory(1440 + v - 37.5) for v in local]), axis=0).tolist()
    )
    # Negative: disjoint mosaic cannot pass common support before any acquisition.
    no_support = _realistic_common_support_failure(origin)
    # Negative: no real mover, only a one-exposure artifact, cannot form a link.
    artifact_positions = tuple(trajectory(value) for value in (1440 + v - 37.5 for v in local))
    artifact_measurements = _simulate_phase05_measurements(
        tuple(1440 + v - 37.5 for v in local), artifact_positions, seed=6006
    )
    artifact_search_seed = tuple(
        zip(
            artifact_measurements.east_arcsec.tolist(),
            artifact_measurements.north_arcsec.tolist(),
            strict=True,
        )
    )
    artifact_generated = make_night(
        date=day_plus,
        day_offset=1,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=plus_day_scenario_center,
        latent_positions_arcsec=artifact_positions,
        search_seed_positions_arcsec=artifact_search_seed,
        plant_mover=False,
        static_contaminant=True,
    )
    artifact_fixture = artifact_generated.search_fixture
    artifact_search = run_night_search(artifact_fixture.night, artifact_fixture.night.predictions)
    # Synthetic transient is static/one-frame only, and the fixed linkage rule
    # must not promote it. Products with a total reference-star shortage fail.
    starved = fit_gaia_affine(
        artifact_fixture.products[0].reference_rows[:12], evaluation_xy=((0.0, 0.0),)
    )
    artifact_fixture = _release_pixels(artifact_fixture, registered=True)
    artifact_generated = None
    # Exercise K overflow through the same pixel and linkage path, with three
    # coherent injected tracks and three predeclared hypotheses.
    k_positions = tuple(trajectory(-1440 + value - 37.5) for value in local)
    k_generated = make_night(
        date=day_minus,
        day_offset=-1,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=tuple(
            np.mean(
                np.asarray(tuple(trajectory(-1440 + value - 37.5) for value in local)), axis=0
            ).tolist()
        ),
        latent_positions_arcsec=k_positions,
        search_seed_positions_arcsec=k_positions,
        additional_track_offsets=((0.0, 0.0), (40.0, 0.0), (-40.0, 0.0)),
    )
    k_fixture = k_generated.search_fixture
    k_hypotheses = tuple(
        (name, dx, 0.0) for name, dx in (("primary", 0.0), ("alt-east", 40.0), ("alt-west", -40.0))
    )
    k_search = run_night_search(
        k_fixture.night,
        k_fixture.night.predictions,
        hypothesis_offsets_arcsec=k_hypotheses,
    )
    k_fixture_links = len(k_search.links)
    k_fixture = _release_pixels(k_fixture, registered=True)
    k_generated = None
    k_all_night = select_first_qualifying_stage1_night(
        {day_minus: k_search, day_plus: artifact_search},
        {
            day_minus: origin_time - timedelta(days=1) + timedelta(minutes=45),
            day_plus: origin_time + timedelta(days=1) + timedelta(minutes=45),
        },
        original_midpoint_utc=origin_time + timedelta(minutes=45),
    )
    k_overflow_state = k_all_night["status"]
    # A mask hole is recorded as censored without product replacement.
    hole_positions = tuple(trajectory(value) for value in (1440 + v - 37.5 for v in local))
    hole_generated = make_night(
        date=day_plus,
        day_offset=1,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=plus_day_scenario_center,
        latent_positions_arcsec=hole_positions,
        search_seed_positions_arcsec=hole_positions,
        mask_target_index=0,
    )
    hole_fixture = hole_generated.search_fixture
    hole_search = run_night_search(hole_fixture.night, hole_fixture.night.predictions)
    hole_fixture = _release_pixels(hole_fixture, registered=True)
    hole_generated = None
    # Premature held-back access is denied by the production chronology ledger.
    ledger = Phase06StageLedger("phase06-fixture", "a" * 64, "b" * 40)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    for ordinal, event in enumerate(EVENT_ORDER[:12]):
        digest = canonical_sha256([ordinal, event])
        ledger.append(
            event,
            timestamp_utc=(start + timedelta(seconds=ordinal + 1))
            .isoformat()
            .replace("+00:00", "Z"),
            input_sha256=digest,
            output_sha256=canonical_sha256([digest, "out"]),
            target_pixels_accessed=event == "stage1_search_pixels_opened",
        )
    try:
        ledger.append(
            "heldback_pixels_opened",
            timestamp_utc=(start + timedelta(seconds=20)).isoformat().replace("+00:00", "Z"),
            input_sha256=canonical_sha256(["early"]),
            output_sha256=canonical_sha256(["early-out"]),
            target_pixels_accessed=True,
            heldback_pixels_accessed=True,
        )
        premature_denied = False
    except StageOrderError:
        premature_denied = True

    stationary_slots = tuple(
        SlotPrediction(
            f"stationary-{index}",
            index * 15.0,
            0.0,
            0.0,
            5.0,
            search_support=Rect(-0.03, 0.03, -0.03, 0.03),
        )
        for index in range(6)
    )
    stop_mode = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure={
            slot.slot_id: slot.search_support for slot in stationary_slots if slot.search_support
        },
        slots_by_date={day_minus: stationary_slots},
        queue_digest=canonical_sha256("no-valid-controls"),
        psf_fwhm_arcsec=2.5,
    )
    stage1_queue_digest = canonical_sha256([fixture.selected_product_ids for fixture in stage1])
    stage2_queue_digest = canonical_sha256(stage2_fixture.selected_product_ids)
    stage1_mode_digest = mode.decision_sha256
    stage1_results_digest = canonical_sha256(
        {date: len(result.links) for date, result in stage1_searches.items()}
    )
    stage1_corridor_commitment = (
        None
        if corridor_plan is None
        else canonical_sha256(
            {
                "corridor_set_digest": corridor_plan.evidence["corridor_set_digest"],
                "request_plan_sha256": corridor_plan.plan.digest(),
                "unavailable_dates": stage1_unavailable,
            }
        )
    )
    stage2_completeness: dict[str, Any] | None = None
    if stage2_corridor_plan is not None:
        stage2_searched_leaves = [
            leaf_id
            for leaf_id, _ in stage2_plan.leaves
            if stage2_search.complete
            and not (
                stage2_search_provenance["per_leaf_censored_exposures"][leaf_id]
                if stage2_search_provenance is not None
                else stage2_search.censored_exposures
            )
        ]
        stage2_completeness = positive_fixture_completeness(
            [stage2_corridor_plan.sets[stage2_date]],
            stage2_corridor_plan.plan,
            stage2_searched_leaves,
        )
    stage2_representation_certified = bool(
        physical_prediction.union["within_two_degree_corridor"]
        or (stage2_completeness is not None and stage2_completeness["pass_permitted"])
    )
    full_ledger = _make_complete_stage_ledger(
        stage1_queue=stage1_queue_digest,
        stage1_mode=stage1_mode_digest,
        stage1_results=stage1_results_digest,
        stage2_prediction=sealed_prediction_digest,
        stage2_queue=stage2_queue_digest,
        stage1_corridor_commitment=stage1_corridor_commitment,
    )
    full_ledger_verification = verify_stage_ledger(full_ledger)

    stage2_common_mode_ids: list[str] = []
    stage2_member_frames: tuple[int, ...] = ()
    stage2_member_separation_minutes = 0.0
    if (
        len(stage2_search.links) == 1
        and len(original_search.links) == 1
        and len(selected_links) == 1
    ):
        stage2_member_frames = tuple(stage2_search.links[0]["member_frames"])
        if "member_peak_xy" in stage2_search.links[0]:
            stage2_member_times, stage2_member_east, stage2_member_north, stage2_member_sigma = (
                _dense_member_measurements(
                    stage2_search.links[0], stage2_search_night, stage2_abs_times, origin
                )
            )
        else:
            stage2_member_times, stage2_member_east, stage2_member_north, stage2_member_sigma = (
                _measure_peaks(
                    stage2_search,
                    stage2_predictions,
                    stage2_search_night,
                    times_absolute=stage2_abs_times,
                    origin_ra_dec=origin,
                )
            )
        # _measure_peaks returns measurements in shutter order, omitting only
        # missing peaks. The selected Stage-II link frames must all be present.
        if all(frame < len(stage2_member_times) for frame in stage2_member_frames):
            member_minutes = [stage2_abs_times[frame] for frame in stage2_member_frames]
            stage2_member_separation_minutes = max(member_minutes) - min(member_minutes)
            stage2_common_mode_ids = modes_consistent_with_measurements(
                physical_prediction,
                stage2_member_frames,
                np.asarray(
                    [
                        [stage2_member_east[frame], stage2_member_north[frame]]
                        for frame in stage2_member_frames
                    ]
                ),
                np.asarray([stage2_member_sigma[frame] for frame in stage2_member_frames]),
            )
    # Retired tangent-plane common-link check: diagnostic only, never counted.
    legacy_common_mode_ids: list[str] = []
    if (
        len(stage2_search.links) == 1
        and stage2_member_frames
        and all(frame < len(stage2_member_times) for frame in stage2_member_frames)
    ):
        for legacy_mode in legacy_diagnostic_modes:
            residuals = []
            for frame in stage2_member_frames:
                t = stage2_abs_times[frame]
                expected = np.asarray(
                    [
                        legacy_mode.east_parameters[0]
                        + legacy_mode.east_parameters[1] * t
                        + 0.5 * legacy_mode.east_parameters[2] * t**2,
                        legacy_mode.north_parameters[0]
                        + legacy_mode.north_parameters[1] * t
                        + 0.5 * legacy_mode.north_parameters[2] * t**2,
                    ]
                )
                measured = np.asarray([stage2_member_east[frame], stage2_member_north[frame]])
                residuals.append(
                    float(np.linalg.norm(measured - expected) / stage2_member_sigma[frame])
                )
            if residuals and max(residuals) <= 3.0:
                legacy_common_mode_ids.append(legacy_mode.seed_id)
    stage2_control_false_links = sum(row["links"] > 0 for row in stage2_controls)
    stage1_comparable_links = sum(row["k_count"] > 0 for row in valid_nulls)
    # The approved heliocentric physical refit is the only evidence-bearing path. It counts only
    # when an admissible supported family survives with no unresolved seed coverage, the sealed
    # prediction fits the two-degree corridor, and one retained physical mode links the
    # original arc, the selected Stage-I link and the held-back Stage-II link.
    stage2_physical_link_separated = stage2_member_separation_minutes >= 15.0 and (
        len(stage2_member_frames) >= 2
    )
    approved_physical_refit_complete = bool(
        original_ensemble.fine.retained
        and link_ensemble.modes
        and link_ensemble.unresolved_seeds == 0
        and stage2_representation_certified
        and post_seal_firewall["passed"]
        and bool(stage2_common_mode_ids)
        and stage2_physical_link_separated
    )
    positive_path = (
        stage2_search.complete
        and len(stage2_search.links) == 1
        and len(stage2_search.links[0]["member_frames"]) >= 2
        and len(selected_links) == 1
        and len(original_search.links) == 1
        and k_state == "within_k"
        and len(valid_nulls) >= 10
        and stage1_comparable_links == 0
        and stage2_valid_controls >= 10
        and stage2_control_false_links == 0
        and bool(stage2_common_mode_ids)
        and all(fit.passed for fit in all_fits)
        and all(
            fixture.selection_core_count <= 10_626
            for fixture in (original, *stage1, stage2_fixture)
        )
        and all(
            fixture.selection_core_count > 0 and len(fixture.selected_product_ids) == 6
            for fixture in (original, *stage1, stage2_fixture)
        )
        and all(
            len(fixture.ranked_core_ids) == 8 for fixture in (original, *stage1, stage2_fixture)
        )
        and len(stage1_queue_digest) == 64
        and mode.mode is NullMode.TIME_PERMUTATION
        and translated_mode.mode is NullMode.TRANSLATED
        and sum(row["complete"] for row in translated_trials) >= 10
        and sum(row["links"] > 0 for row in translated_trials) == 0
        and no_support["status"] == "failed_before_acquisition"
        and stop_mode.mode is NullMode.STOP
        and artifact_search.complete
        and len(artifact_search.links) == 0
        and heldback_decoy_search.complete
        and len(heldback_decoy_search.links) == 0
        and k_fixture_links > 2
        and len(clutter_search.overflow_exposures) > 0
        and len(hole_search.censored_exposures) > 0
        and premature_denied
        and full_ledger_verification["record_sha256"] == full_ledger["record_sha256"]
        and approved_physical_refit_complete
        and (stage1_completeness is None or stage1_completeness["pass_permitted"])
        and stage2_representation_certified
    )
    positivity = bool(positive_path)
    multi_corridor_record = (
        None
        if corridor_plan is None
        else _multi_corridor_evidence(
            corridor_plan=corridor_plan,
            stage1_plans=stage1_plans,
            stage1_fixtures=stage1,
            stage1_nominals=stage1_nominals,
            stage1_coverage=stage1_coverage_record,
            stage1_completeness=stage1_completeness,
            stage1_selection=stage1_selection,
            stage1_control_decision=stage1_control_decision,
            stage1_translated_mode=translated_mode,
            stage1_search_provenance=stage1_search_provenance,
            stage2_plan=stage2_corridor_plan,
            stage2_search_plan=stage2_plan,
            stage2_search_provenance=stage2_search_provenance,
            stage2_completeness=stage2_completeness,
            stage2_narrowing=stage2_narrowing,
            stage2_stage=stage2_fixture,
            stage2_nominal=stage2_center,
            origin=origin,
            commitments={
                "stage1_corridor_commitment_sha256": stage1_corridor_commitment,
                "sealed_stage2_prediction_sha256": sealed_prediction_digest,
                "full_stage_ledger_sha256": full_ledger_verification["record_sha256"],
            },
        )
    )
    return {
        **({"multi_corridor": multi_corridor_record} if multi_corridor_record is not None else {}),
        "schema_name": "phase06_package0_full_sequential_feasibility",
        "schema_version": 2,
        "status": "PASS" if positivity else "HOLD",
        "offline": True,
        "network_requests": 0,
        "candidate_data_access": False,
        "approved_seeded_physical_refit": {
            "status": "passed" if approved_physical_refit_complete else "incomplete",
            "counts_toward_strengthened_eligibility": approved_physical_refit_complete,
            "production_implementation": {
                "modules": [
                    "indoria.phase06.physical",
                    "indoria.phase06.batched_fit",
                    "indoria.phase06.compiled",
                    "indoria.phase06.physical_ensemble",
                ],
                "compiled_kernels": "A1-A4 (numba 0.68.1, fastmath off, single thread)",
                "frozen_numerical_constants": {
                    key: list(value) if isinstance(value, tuple) else value
                    for key, value in FROZEN_NUMERICAL_CONSTANTS.items()
                },
                "physical_microbenchmark_checkpoint": "attempt-21-supported-close-high-curvature-gate",
            },
            "original_family": original_ensemble.summary(),
            "stage1_link": link_ensemble.summary(),
            "stage1_link_membership": stage1_link_membership_record,
            "stage1_common_mode_screen": stage1_common_mode_screen,
            "stage1_control_decision": stage1_control_decision,
            "stage1_retained_mode_count": len(link_ensemble.modes),
            "stage1_statuses": link_ensemble.status_failure_counts,
            "stage2_prediction": {
                "digest": physical_prediction.digest,
                "retained_modes": len(physical_prediction.mode_ids),
                "union_max_diameter_arcsec": physical_prediction.union["max_diameter_arcsec"],
                "within_two_degree_corridor": physical_prediction.union[
                    "within_two_degree_corridor"
                ],
                "envelope_status_counts": {
                    status: physical_prediction.envelope_status.count(status)
                    for status in sorted(set(physical_prediction.envelope_status))
                },
                "cpu_seconds": physical_prediction.cpu_seconds,
                "union_diagnostics": physical_prediction.union["diagnostics"],
                "original_family_union_max_diameter_arcsec_at_same_epochs": (
                    original_family_at_stage2["max_diameter_arcsec"]
                ),
                "original_family_within_two_degree_corridor_at_same_epochs": (
                    original_family_at_stage2["within_two_degree_corridor"]
                ),
            },
            "stage2_common_physical_modes": {
                "count": len(stage2_common_mode_ids),
                "mode_id_digest": canonical_sha256(stage2_common_mode_ids),
                "first_mode_ids": stage2_common_mode_ids[:5],
                "stage2_member_frames": list(stage2_member_frames),
                "stage2_member_separation_minutes": stage2_member_separation_minutes,
                "retained_mode_decision": "every retained mode evaluated; none selected post hoc",
            },
            "physical_disposition": "supported common physical family"
            if approved_physical_refit_complete
            else "not established",
            "legacy_tangent_plane_diagnostic": {
                "diagnostic_only": True,
                "counts_toward_strengthened_eligibility": False,
                "modes": len(legacy_diagnostic_modes),
                "common_mode_ids": legacy_common_mode_ids,
            },
            "synthetic_mover": scene.truth_evidence,
            "post_seal_truth_firewall": post_seal_firewall,
        },
        "synthetic_truth_firewall": {
            "latent_truth_separate_from_search_fixture": True,
            "target_pixel_coordinates_absent_from_search_product_records": True,
            "search_visible_digest_unchanged_after_latent_metadata_perturbation": (
                original_perturbed_input_digest == original_search_input_digest
            ),
            "search_result_digest_unchanged_after_latent_metadata_perturbation": (
                _search_result_digest(original_perturbed_search)
                == _search_result_digest(original_search)
            ),
            "queue_identity_unchanged_after_latent_metadata_perturbation": (
                original.selected_product_ids
                == original_truth_perturbed.search_fixture.selected_product_ids
            ),
            "predictions_unchanged_after_latent_metadata_perturbation": (
                original_search_input_digest == original_perturbed_input_digest
            ),
            "generated_image_bytes_unchanged_after_latent_metadata_perturbation": (
                original_image_sha256 == original_perturbed_image_sha256
            ),
            "passed": latent_firewall_passed,
        },
        "full_gate_blockers": []
        if positivity
        else (
            (
                [
                    "Stage-I null controls infeasible under the unchanged approved rule: "
                    + str(stage1_control_decision["stop_reason"])
                ]
                if not stage1_controls_feasible
                else []
            )
            + ["one or more approved Package-0 gate conditions is unmet; see per-gate fields"]
        ),
        "detector_geometry": {
            "shape_yx": list(DETECTOR_SHAPE_YX),
            "native_scale_arcsec_pixel": DETECTOR_SCALE_ARCSEC,
            "tangent_footprint_width_deg": _wcs_footprint(
                original.products[0].detector_wcs, DETECTOR_SHAPE_YX
            ).width_deg,
            "tangent_footprint_height_deg": _wcs_footprint(
                original.products[0].detector_wcs, DETECTOR_SHAPE_YX
            ).height_deg,
            "native_pixel_backed_product_shape": list(DETECTOR_SHAPE_YX),
            "registered_search_grid_shape": original_pixel_ledger["registered_shape"],
            "full_quadrant_pixel_backed": all(
                ledger["full_quadrant"]
                for ledger in (
                    original_pixel_ledger,
                    *stage1_pixel_ledgers.values(),
                    stage2_pixel_ledger,
                )
            ),
            "qualified_support_by_date": {
                fixture.date: [support.evidence() for support in fixture.qualified_supports]
                for fixture in (original, *stage1, stage2_fixture)
            },
            "products_have_independent_wcs_masks_times_fields_quadrants": all(
                _ledger_for(fixture)["native_arrays_distinct"]
                and len({id(item.detector_wcs) for item in fixture.products})
                == len(fixture.products)
                and len({id(item.crop_wcs) for item in fixture.products}) == len(fixture.products)
                and len({item.midpoint_utc for item in fixture.products}) == len(fixture.products)
                and len({item.field_id for item in fixture.products}) > 1
                and len({item.quadrant for item in fixture.products}) > 1
                for fixture in (original, *stage1, stage2_fixture)
            ),
            "distinct_footprint_count_by_date": {
                fixture.date: len(
                    {
                        (
                            item.footprint.x_min_deg,
                            item.footprint.x_max_deg,
                            item.footprint.y_min_deg,
                            item.footprint.y_max_deg,
                        )
                        for item in fixture.products
                    }
                )
                for fixture in (original, *stage1, stage2_fixture)
            },
        },
        "positive": {
            "original_measured_member_count": len(original_member_indexes),
            "original_nonmember_diagnostic_measurement_count": len(ot)
            - len(original_member_indexes),
            "stage1_candidate_dates": [fixture.date for fixture in stage1],
            "stage1_qualifying_dates": [fixture.date for fixture in qualifying],
            "first_qualifying_date": selected_date,
            "all_night_link_counts": allnight_links,
            "stage1_selected_k_count": len(selected_links),
            "stage1_k_state": k_state,
            "stage1_null_mode": mode.mode.value,
            "translated_control_count": mode.translated_feasible_count,
            "valid_time_permutation_trials": len(valid_nulls),
            "completed_time_permutation_trials": len(null_trials),
            "time_permutation_null_hypotheses": sum(row["hypotheses"] for row in null_trials),
            "comparable_null_links": stage1_comparable_links,
            "null_first_qualifying_dates": [
                row["selected_first_qualifying_date"] for row in null_trials
            ],
            "stage2_date": stage2_date,
            "stage2_offset_hours": stage2_offset_hours,
            "stage2_opposite_time_side": (
                (stage1_mid < origin_time) != (stage2_selected < origin_time)
            ),
            "stage2_prediction_sealed_before_products": True,
            "stage2_prediction_sha256": sealed_prediction_digest,
            "stage2_prediction_fit_uses_measured_original_and_stage1": True,
            "stage2_prediction_refit_model": "approved heliocentric physical refit (production compiled kernels)",
            "stage2_prediction_independent_of_perturbed_latent_truth": (
                stage2_prediction_independent_of_perturbed_truth
            ),
            "stage2_predicted_positions": [list(value) for value in stage2_predictions_origin],
            "stage2_covariance_sigma_arcsec": [slot.sigma_arcsec for slot in stage2_predictions],
            "stage2_physical_prediction_sha256": physical_prediction.digest,
            "stage2_search_links": len(stage2_search.links),
            "stage2_link_complete": stage2_search.complete,
            "stage2_controls_total": len(stage2_controls),
            "stage2_controls_valid": stage2_valid_controls,
            "stage2_controls_censored": stage2_censored,
            "stage2_control_false_links": stage2_control_false_links,
            "stage2_diagnostic_common_link_under_tangent_plane_model": bool(
                len(stage2_search.links) == len(selected_links) == len(original_search.links) == 1
                and legacy_common_mode_ids
            ),
            "stage2_unique_common_link_under_approved_physics": bool(
                len(stage2_search.links) == len(selected_links) == len(original_search.links) == 1
                and stage2_common_mode_ids
                and stage2_physical_link_separated
            ),
            "stage2_physical_common_mode_count": len(stage2_common_mode_ids),
            "stage2_diagnostic_tangent_plane_mode_ids": legacy_common_mode_ids,
            "stage1_mode_pre_pixel": True,
            "stage1_target_search_unchanged_by_null_mode": True,
            "full_stage_ledger_sha256": full_ledger_verification["record_sha256"],
            "full_stage_ledger_events": len(full_ledger["events"]),
            "strengthened_eligibility": positivity,
            "joint_product_selection": {
                fixture.date: {
                    "selected_ids": list(fixture.selected_product_ids),
                    "core_count": fixture.selection_core_count,
                    "retained_best_eight": len(fixture.ranked_core_ids),
                    "candidate_pairs_considered": fixture.candidate_pairs_considered,
                    "expanded_sets": fixture.expanded_set_count,
                    "supported_shutters": len(fixture.support_areas_deg2),
                    "supported_area_sum_deg2": sum(fixture.support_areas_deg2.values()),
                    "fields": sorted({item.field_id for item in fixture.products}),
                    "quadrants": sorted({item.quadrant for item in fixture.products}),
                }
                for fixture in (original, *stage1, stage2_fixture)
            },
            "gaia_calibration": {
                "product_calibrations": len(all_fits),
                "all_passed": all(fit.passed for fit in all_fits),
                "fit_counts": sorted({fit.fit_count for fit in all_fits}),
                "holdout_counts": sorted({fit.holdout_count for fit in all_fits}),
                "all_full_rank": all(fit.full_rank for fit in all_fits),
                "all_fit_hulls_contain_evaluation": all(fit.fit_hull_contains for fit in all_fits),
                "all_holdout_hulls_contain_evaluation": all(
                    fit.holdout_hull_contains for fit in all_fits
                ),
                "minimum_fit_count_by_quadrant": min(
                    min(fit.fit_by_quadrant.values()) for fit in all_fits
                ),
                "minimum_holdout_count_by_quadrant": min(
                    min(fit.holdout_by_quadrant.values()) for fit in all_fits
                ),
                "max_holdout_rms_arcsec": max(
                    float(fit.holdout_radial_rms_arcsec or 0) for fit in all_fits
                ),
                "max_holdout_median_arcsec": max(
                    float(fit.holdout_median_radial_arcsec or 0) for fit in all_fits
                ),
                "covariance_propagation_examples": len(all_products),
                "propagated_reference_rows": sum(
                    len(product.reference_rows) for product in all_products
                ),
                "second_night_local_reference_set": second_night_local_reference,
            },
            "pixel_path": {
                "static_source_raw_snr": original_search.static_raw_snr,
                "static_source_difference_snr": original_search.static_difference_snr,
                "static_source_rejected": abs(original_search.static_difference_snr) < 5.0,
                "leave_one_out_minimum_support_frames": 4,
                "stage1_mover_member_support": len(
                    stage1_searches[selected_date].links[0]["member_frames"]
                )
                if selected_links
                else 0,
                "mask_hole_censored_exposures": list(hole_search.censored_exposures),
            },
        },
        "negative_variants": {
            "translated_control_mode": "implemented_by_geometry_selector_on_narrow_corridor",
            "translated_control_end_to_end": {
                "mode": translated_mode.mode.value,
                "feasible_count": translated_mode.translated_feasible_count,
                "trials_executed": len(translated_trials),
                "valid_completions": sum(row["complete"] for row in translated_trials),
                "comparable_links": sum(row["links"] > 0 for row in translated_trials),
                "nights_replayed_per_trial": sorted(translated_trials[0]["all_night_links"])
                if translated_trials
                else [],
                "total_linkage_hypotheses": sum(row["hypotheses"] for row in translated_trials),
                "first_qualifying_date_selection_replayed": all(
                    row["selected_first_qualifying_date"] is None
                    or row["selected_first_qualifying_date"] in row["all_night_links"]
                    for row in translated_trials
                ),
                "target_link_retained": bool(selected_links),
                "passes": translated_mode.mode is NullMode.TRANSLATED
                and sum(row["complete"] for row in translated_trials) >= 10
                and sum(row["links"] > 0 for row in translated_trials) == 0,
                "control_mask_hole_censored": bool(
                    control_mask_hole is not None and control_mask_hole.censored_exposures
                ),
            },
            "permutation_fallback": mode.mode is NullMode.TIME_PERMUTATION
            and len(valid_nulls) >= 10,
            "fewer_than_ten_both_modes": {
                "mode": stop_mode.mode.value,
                "translated_count": stop_mode.translated_feasible_count,
                "permutation_count": stop_mode.valid_permutation_count,
                "strengthened_withheld": stop_mode.mode is NullMode.STOP,
            },
            "no_common_support_fails_before_acquisition": no_support,
            "static_contaminant": {
                "link_count": len(artifact_search.links),
                "rejected": len(artifact_search.links) == 0,
                "passes": artifact_search.complete and len(artifact_search.links) == 0,
            },
            "k_overflow": {
                "synthetic_search_hypotheses": len(k_hypotheses),
                "selected_links": k_fixture_links,
                "status": k_overflow_state,
                "selected_first_qualifying_date": k_all_night["selected_date"],
                "all_night_qualifying_dates": k_all_night["qualifying_dates"],
                "stage2_opened": False,
                "passes": k_fixture_links > 2 and k_overflow_state == "ambiguous_overflow",
            },
            "reference_starvation": {
                "passed": starved.passed,
                "failure": starved.failure,
                "stopped": not starved.passed,
                "passes": not starved.passed and starved.failure == "reference_starvation",
            },
            "heldback_decoy": {
                "status": "rejected_without_common_link",
                "link_count": len(heldback_decoy_search.links),
                "passes": len(heldback_decoy_search.links) == 0,
            },
            "maxima_overflow": {
                "complete": clutter_search.complete,
                "overflow_exposures": list(clutter_search.overflow_exposures),
                "maxima_per_exposure": list(clutter_search.maxima_per_exposure),
                "passes": not clutter_search.complete and bool(clutter_search.overflow_exposures),
            },
            "premature_heldback_access": {"denied": premature_denied},
            "mask_hole": {
                "censored_exposure_count": len(hole_search.censored_exposures),
                "no_product_replacement": True,
            },
        },
        "resource": {
            "candidate_network_requests": 0,
            "maximum_image_stack_bytes": max(
                ledger["registered_stack_bytes"]
                for ledger in (
                    original_pixel_ledger,
                    *stage1_pixel_ledgers.values(),
                    stage2_pixel_ledger,
                )
            ),
            "candidate_process_tree_rss_bytes": None,
            "resource_cap_enforced_by_outer_package0_runner": True,
        },
        "full_approved_gate_demonstrated": bool(positivity),
        "review_disposition": "PASS_PACKAGE_0_FEASIBILITY"
        if positivity
        else "HOLD_PACKAGE_0_FEASIBILITY",
    }


# ------------------------------------------------------------------ dedicated acceptance path
class AcceptanceInputError(RuntimeError):
    """A sealed acceptance input is missing, malformed or inconsistent (fails before pixels)."""


REQUIRED_FROZEN_IDENTITIES = (
    "implementation_commit",
    "freeze_package_sha256",
    "uv_lock_sha256",
    "assets_manifest_sha256",
)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def build_acceptance_scene(
    selection: AcceptanceTruthSelection,
    layout: SceneLayout,
    measurement: SealedOriginalMeasurements,
    *,
    reviewer_approval_sha256: str,
    amended_reviewer_approval_sha256: str | None = None,
    frozen_identities: Mapping[str, str],
    assets: DynamicsAssets,
) -> _SequentialScene:
    """Validate every sealed acceptance input and build the generator-only scene.

    Raises ``AcceptanceInputError`` before any product or pixel exists if anything is missing,
    malformed or mismatched. Nothing here reads the historical diagnostic mover.
    """

    if not isinstance(selection, AcceptanceTruthSelection):
        raise AcceptanceInputError("a sealed AcceptanceTruthSelection is required")
    if selection.status != "selected" or selection.truth is None:
        raise AcceptanceInputError("the truth selection did not select a truth")
    truth = selection.truth
    if not (truth.valid and truth.state is not None and isinstance(truth.truth_record, dict)):
        raise AcceptanceInputError("the sealed truth is invalid or carries no physical state")
    state_sha = truth.truth_record.get("state_sha256")
    if not _is_sha256(state_sha):
        raise AcceptanceInputError("the sealed truth carries no state identity")
    if not isinstance(layout, SceneLayout):
        raise AcceptanceInputError("a sealed SceneLayout is required")
    if layout.digest() != selection.layout_sha256:
        raise AcceptanceInputError("the scene layout does not match the sealed orientation")
    if layout.orientation != selection.orientation.get("orientation"):
        raise AcceptanceInputError("the scene layout orientation differs from the selection")
    if not isinstance(measurement, SealedOriginalMeasurements):
        raise AcceptanceInputError("a sealed original measurement realization is required")
    if not _is_sha256(reviewer_approval_sha256):
        raise AcceptanceInputError("the reviewer approval record SHA-256 is required")
    missing = [key for key in REQUIRED_FROZEN_IDENTITIES if not frozen_identities.get(key)]
    if missing:
        raise AcceptanceInputError(f"frozen identities missing: {missing}")
    if measurement.amendment_sha256 != selection.amendment_sha256:
        raise AcceptanceInputError("the measurement realization is not of this amendment identity")
    if measurement.truth_state_sha256 != state_sha:
        raise AcceptanceInputError("the measurement realization is not of the sealed truth")
    # The frozen measurement stream, re-derived (the seed guard applies to the real identity).
    frozen_matrix = measurement_noise_matrix(
        selection.amendment_sha256, reviewer_approval_sha256=reviewer_approval_sha256
    )
    if measurement.noise_integer_matrix != frozen_matrix:
        raise AcceptanceInputError("the measurement noise is not the frozen measurement stream")
    origin = (float(layout.boresight_ra_dec_deg[0]), float(layout.boresight_ra_dec_deg[1]))
    origin_time = ACCEPTANCE_ORIGIN_TIME
    renderer = SealedStateTruth(truth.state, origin, origin_time, assets)  # generator-only
    original_offsets = renderer.offsets_arcsec(tuple(ORIGINAL_MINUTES))
    rebuilt = build_original_measurement_realization(
        selection.amendment_sha256, state_sha, original_offsets, frozen_matrix
    )
    if rebuilt != measurement:
        raise AcceptanceInputError("the measurement realization is not reproduced by the recipe")

    def trajectory(minutes_from_epoch: float) -> tuple[float, float]:
        return renderer.offsets_arcsec((float(minutes_from_epoch),))[0]

    def search_positions(
        absolute: tuple[float, ...], latent: tuple[tuple[float, float], ...]
    ) -> tuple[tuple[float, float], ...]:
        del latent  # latent truth never reaches the search-visible seeds
        return original_shutter_search_positions(measurement, absolute)

    salts = (
        stream_seed(selection.amendment_sha256, "image") & 0xFFFFFFFF,
        stream_seed(selection.amendment_sha256, "reference") & 0xFFFFFFFF,
    )
    evidence = {
        "role": "full_product_acceptance",
        "recipe_id": RECIPE_ID,
        "amendment_sha256": selection.amendment_sha256,
        "orientation": selection.orientation,
        "accepted_index": selection.accepted_index,
        "truth_parameters": selection.parameters,
        "truth_state_sha256": state_sha,
        "layout_sha256": layout.digest(),
        "scene_boresight_ra_dec_deg": list(origin),
        "origin_time_utc": origin_time.isoformat(),
        "measurement_table_sha256": measurement.table_sha256,
        "reviewer_approval_sha256": reviewer_approval_sha256,
        "frozen_identities": dict(frozen_identities),
        "stream_salts": {"image": salts[0], "reference": salts[1]},
        "mask_stream": "no stochastic mask generator exists in the full-product fixture",
        "historical_mover_used": False,
    }
    # Amended multi-corridor mode: the sealed family's corridor set may be computed only after the
    # amended freeze is approved. Refuse here, before any product or leaf exists.
    corridor_identity = FamilyIdentity(
        "acceptance",
        "package0-acceptance-selected-truth",
        state_sha,
        measurement.table_sha256,
        selection.orientation.get("orientation"),
        selection.accepted_index,
    )
    guard_corridor_computation(corridor_identity, amended_reviewer_approval_sha256)
    evidence["amended_reviewer_approval_sha256"] = amended_reviewer_approval_sha256
    return _SequentialScene(
        "full_product_acceptance",
        origin,
        origin_time,
        trajectory,
        search_positions,
        salts,
        evidence,
        CorridorContext(corridor_identity, amended_reviewer_approval_sha256),
    )


def run_full_product_acceptance_fixture(
    *,
    selection: AcceptanceTruthSelection,
    layout: SceneLayout,
    measurement: SealedOriginalMeasurements,
    reviewer_approval_sha256: str,
    amended_reviewer_approval_sha256: str | None = None,
    frozen_identities: Mapping[str, str],
    assets: DynamicsAssets,
) -> dict[str, Any]:
    """The one prospective acceptance execution (dedicated entrypoint, no default truth).

    Required sealed inputs only; every one is validated before any pixel is generated. A legitimate
    physical-path failure is a structured HOLD record, never a relaxed gate.
    """

    scene = build_acceptance_scene(
        selection,
        layout,
        measurement,
        reviewer_approval_sha256=reviewer_approval_sha256,
        amended_reviewer_approval_sha256=amended_reviewer_approval_sha256,
        frozen_identities=frozen_identities,
        assets=assets,
    )
    try:
        report = _run_full_sequential_feasibility(assets, scene)
    except PhysicalRefitHold as hold:
        return {
            "status": "HOLD",
            "reason": hold.reason,
            "counts_toward_strengthened_eligibility": False,
            "acceptance_scene": scene.truth_evidence,
            **hold.evidence,
        }
    report["acceptance_scene"] = scene.truth_evidence
    return report


def _run_legacy_tangent_plane_diagnostic_fixture() -> dict[str, Any]:
    """Regression guard: the previously accepted pixel/geometry/null/chronology gates, run on the
    retired tangent-plane mover. Diagnostic only; it never counts toward physical evidence."""

    origin = (359.9999, 5.0)
    origin_time = datetime(2020, 1, 10, 12, tzinfo=UTC)
    local = tuple(7.5 + 15.0 * index for index in range(6))
    absolute_orig = tuple(value - 37.5 for value in local)
    latent_orig = tuple(_legacy_tangent_plane_trajectory(value) for value in absolute_orig)
    original_handoff = _simulate_phase05_measurements(
        absolute_orig, latent_orig, seed=6005, sigma_arcsec=0.25
    )
    original_search_positions = tuple(
        zip(
            original_handoff.east_arcsec.tolist(),
            original_handoff.north_arcsec.tolist(),
            strict=True,
        )
    )
    # Original pixels and the Phase-05-equivalent measurement table are
    # generated from latent truth, but only the measurement table is exposed to
    # the Phase-06 search fixture.
    original_generated = _make_night_products(
        date="2020-01-10",
        day_offset=0,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=(0.0, 0.0),
        latent_positions_arcsec=latent_orig,
        search_seed_positions_arcsec=original_search_positions,
    )
    original = original_generated.search_fixture
    original_search_input_digest = _search_visible_digest(original)
    original_search = run_night_search(original.night, original.night.predictions)
    original_truth_perturbed = _shift_generated_latent_truth(
        original_generated,
        east_shift_arcsec=10_000.0,
        north_shift_arcsec=-8_000.0,
        origin_ra_dec=origin,
    )
    original_perturbed_search = run_night_search(
        original_truth_perturbed.search_fixture.night,
        original_truth_perturbed.search_fixture.night.predictions,
    )
    latent_firewall_passed = (
        _search_visible_digest(original_truth_perturbed.search_fixture)
        == original_search_input_digest
        and _search_result_digest(original_perturbed_search)
        == _search_result_digest(original_search)
        and not hasattr(original, "true_positions")
        and all(not hasattr(product, "target_pixel_xy") for product in original.products)
    )
    ot, oe, on, osig = _measure_peaks(
        original_search,
        original.night.predictions,
        original.night,
        times_absolute=absolute_orig,
        origin_ra_dec=origin,
    )
    if len(ot) < 4:
        raise RuntimeError("synthetic original measurements did not recover four members")
    original_member_indexes = np.asarray((0, 1, 4, 5), dtype=int)
    original_fit = _fit_linear_measurements(
        ot[original_member_indexes],
        oe[original_member_indexes],
        on[original_member_indexes],
        osig[original_member_indexes],
    )

    stage_dates = ((-1, "2020-01-09"), (1, "2020-01-11"))
    stage1_generated: list[GeneratedNight] = []
    stage1: list[NightFixture] = []
    stage1_predictions: dict[str, tuple[SlotPrediction, ...]] = {}
    stage1_abs_times: dict[str, tuple[float, ...]] = {}
    for day_offset, date in stage_dates:
        times_abs = tuple(day_offset * 1440.0 + value - 37.5 for value in local)
        latent_positions = tuple(_legacy_tangent_plane_trajectory(value) for value in times_abs)
        nominal_positions = tuple(
            (
                float(original_fit[0][0] + original_fit[0][1] * t),
                float(original_fit[1][0] + original_fit[1][1] * t),
            )
            for t in times_abs
        )
        nominal_center = tuple(np.mean(np.asarray(nominal_positions), axis=0).tolist())
        generated = _make_night_products(
            date=date,
            day_offset=day_offset,
            origin_time=origin_time,
            origin_ra_dec=origin,
            nominal_center_arcsec=nominal_center,
            latent_positions_arcsec=latent_positions,
            search_seed_positions_arcsec=nominal_positions,
            plant_mover=False,
        )
        fixture = generated.search_fixture
        local_support = _wcs_footprint(
            fixture.night.wcs, tuple(map(int, fixture.night.images.shape[1:]))
        )
        predictions = _candidate_time_predictions(
            date,
            local,
            times_abs,
            original_fit,
            origin,
            nominal_center,
            local_support,
        )
        stage1.append(fixture)
        stage1_generated.append(generated)
        stage1_predictions[date] = predictions
        stage1_abs_times[date] = times_abs

    # Geometry uses the full two-degree prediction envelope, while each local
    # pixel product supports only the footprint intersections it actually has.
    support_by_exposure = {
        prediction.slot_id: prediction.search_support
        for fixture in stage1
        for prediction in stage1_predictions[fixture.date]
        if prediction.search_support is not None
    }
    slots_by_date = {
        fixture.date: tuple(
            SlotPrediction(
                slot.slot_id,
                slot.utc_minutes,
                slot.x_arcsec,
                slot.y_arcsec,
                slot.sigma_arcsec,
                slot.trail_x_arcsec,
                slot.trail_y_arcsec,
                support_by_exposure[slot.slot_id],
            )
            for slot in stage1_predictions[fixture.date]
        )
        for fixture in stage1
    }
    mode = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure=support_by_exposure,
        slots_by_date=slots_by_date,
        queue_digest=canonical_sha256([fixture.selected_product_ids for fixture in stage1]),
        psf_fwhm_arcsec=2.5,
    )
    if mode.mode is not NullMode.TIME_PERMUTATION or mode.valid_permutation_count < 10:
        raise RuntimeError("wide corridor did not select ten valid permutation controls")
    # Target pixels are searched only after the geometry/reference-only mode and
    # trial list have been fixed. The same sealed leave-one-out maps may be
    # reused, but every target/null run repeats static rejection, peak finding,
    # caps and linkage.
    if not all(fit.passed for fixture in stage1 for fit in fixture.calibration):
        raise RuntimeError("Stage-I Gaia/reference calibration failed before search")
    # The source pixels are planted only after the geometry-only null decision,
    # its ordered trial roster and reference calibration have been sealed.
    stage1 = [_materialize_generated_mover_after_seal(generated) for generated in stage1_generated]
    # Leave-one-out images are immutable pixel-derived intermediates for each
    # Stage-I date. Every null trial re-runs static rejection, matched filtering,
    # peak caps and linkage against these exact sealed difference maps.
    stage1_differences = {
        fixture.date: _leave_one_out(fixture.night, tuple(range(len(fixture.night.times_minutes))))
        for fixture in stage1
    }
    stage1_searches = {
        fixture.date: run_night_search(
            fixture.night,
            stage1_predictions[fixture.date],
            reused_differences=stage1_differences[fixture.date],
        )
        for fixture in stage1
    }
    stage1_midpoints = {
        fixture.date: fixture.products[0].midpoint_utc
        + (fixture.products[-1].midpoint_utc - fixture.products[0].midpoint_utc) / 2
        for fixture in stage1
    }
    stage1_selection = select_first_qualifying_stage1_night(
        stage1_searches,
        stage1_midpoints,
        original_midpoint_utc=origin_time + timedelta(minutes=45.0),
    )
    if stage1_selection["selected_date"] is None:
        raise RuntimeError("no synthetic Stage-I night qualified under the frozen link rule")
    qualifying = [
        fixture for fixture in stage1 if fixture.date in stage1_selection["qualifying_dates"]
    ]
    selected_date = stage1_selection["selected_date"]
    selected_stage1 = next(fixture for fixture in stage1 if fixture.date == selected_date)
    allnight_links = {fixture.date: len(stage1_searches[fixture.date].links) for fixture in stage1}
    selected_links = stage1_selection["links"]
    k_state = "ambiguous_overflow" if len(selected_links) > 2 else "within_k"
    null_trials = []
    for trial in mode.permutation_trials:
        trial_links: dict[str, int] = {}
        trial_searches: dict[str, SearchResult] = {}
        completed = True
        hypotheses = 0
        for fixture in stage1:
            canonical = stage1_predictions[fixture.date]
            mapping = trial.mappings[fixture.date]
            permuted = tuple(
                SlotPrediction(
                    canonical[index].slot_id,
                    canonical[index].utc_minutes,
                    canonical[source].x_arcsec,
                    canonical[source].y_arcsec,
                    canonical[source].sigma_arcsec,
                    canonical[source].trail_x_arcsec,
                    canonical[source].trail_y_arcsec,
                    canonical[index].search_support,
                )
                for index, source in enumerate(mapping)
            )
            replay = run_night_search(
                fixture.night,
                permuted,
                reused_differences=stage1_differences[fixture.date],
            )
            trial_searches[fixture.date] = replay
            trial_links[fixture.date] = len(replay.links)
            hypotheses += replay.hypotheses_evaluated
            completed &= replay.complete and not replay.censored_exposures
        if completed:
            null_selection = select_first_qualifying_stage1_night(
                trial_searches,
                stage1_midpoints,
                original_midpoint_utc=origin_time + timedelta(minutes=45.0),
            )
            selected_null_date = null_selection["selected_date"]
        else:
            selected_null_date = None
        null_trials.append(
            {
                "trial_id": trial.trial_id,
                "completed": bool(completed),
                "all_night_links": trial_links,
                "selected_first_qualifying_date": selected_null_date,
                "k_count": (
                    len(null_selection["links"])
                    if completed and selected_null_date is not None
                    else 0
                ),
                "k_state": null_selection["status"] if completed else "censored",
                "hypotheses": hypotheses,
                "stage2_opened": False,
            }
        )
    valid_nulls = [row for row in null_trials if row["completed"]]
    if len(valid_nulls) < 10:
        raise RuntimeError("fewer than ten full-process Stage-I null controls completed")

    chosen_search = stage1_searches[selected_date]
    selected_prediction = stage1_predictions[selected_date]
    chosen_times = stage1_abs_times[selected_date]
    mt, me, mn, ms = _measure_peaks(
        chosen_search,
        selected_prediction,
        selected_stage1.night,
        times_absolute=chosen_times,
        origin_ra_dec=origin,
    )
    selected_member_frames = tuple(selected_links[0]["member_frames"])
    stage1_member_indexes = np.asarray(selected_member_frames, dtype=int)
    measured_times = np.concatenate([ot[original_member_indexes], mt[stage1_member_indexes]])
    measured_east = np.concatenate([oe[original_member_indexes], me[stage1_member_indexes]])
    measured_north = np.concatenate([on[original_member_indexes], mn[stage1_member_indexes]])
    measured_sigma = np.concatenate([osig[original_member_indexes], ms[stage1_member_indexes]])
    diagnostic_modes = legacy_tangent_plane_diagnostic_fit(
        measured_times,
        measured_east,
        measured_north,
        measured_sigma,
        original_count=len(original_member_indexes),
    )
    if not diagnostic_modes:
        raise RuntimeError(
            "no seeded physical mode survived original plus Stage-I measurement gates"
        )
    # Select a held-back night opposite the actual selected Stage-I night.
    # Both searched Stage-I dates are excluded; use the next deterministic
    # outer-domain candidate at 46 h, leaving the full six-shutter sequence
    # inside the approved +/-48 h midpoint domain.
    stage1_mid = stage1_midpoints[selected_date]
    stage1_side = -1 if stage1_mid < origin_time else 1
    stage2_offset_hours = 46 if stage1_side < 0 else -46
    stage2_selected = choose_stage2_date(
        original_midpoint_utc=origin_time,
        stage1_midpoint_utc=stage1_mid,
        candidates=(origin_time + timedelta(hours=stage2_offset_hours),),
    )
    if stage2_selected is None:
        raise RuntimeError("frozen Stage-II date rule found no opposite-side candidate")
    stage2_date = stage2_selected.date().isoformat()
    stage2_day = (stage2_selected - origin_time).total_seconds() / 86400.0
    stage2_abs_times = tuple(stage2_day * 1440.0 + value - 37.5 for value in local)
    mode_predictions = tuple(
        tuple(
            (
                float(
                    mode.east_parameters[0]
                    + mode.east_parameters[1] * t
                    + 0.5 * mode.east_parameters[2] * t**2
                ),
                float(
                    mode.north_parameters[0]
                    + mode.north_parameters[1] * t
                    + 0.5 * mode.north_parameters[2] * t**2
                ),
            )
            for t in stage2_abs_times
        )
        for mode in diagnostic_modes
    )
    stage2_predictions_origin = tuple(
        tuple(np.mean(np.asarray([mode[index] for mode in mode_predictions]), axis=0).tolist())
        for index in range(len(stage2_abs_times))
    )
    stage2_sigma = []
    for index, time_value in enumerate(stage2_abs_times):
        basis = np.array([1.0, time_value])
        parameter_variance = max(
            float(basis @ mode.east_north_covariance @ basis) for mode in diagnostic_modes
        )
        mode_spread = max(
            math.dist(mode[index], stage2_predictions_origin[index]) for mode in mode_predictions
        )
        stage2_sigma.append(max(0.65, math.sqrt(parameter_variance + mode_spread**2 + 0.25)))
    stage2_center = tuple(np.mean(np.asarray(stage2_predictions_origin), axis=0).tolist())
    stage2_search_support = _legacy_crop_support_rect()
    sealed_prediction_digest = canonical_sha256(
        {
            "stage1_dates": [fixture.date for fixture in stage1],
            "selected_stage1_date": selected_date,
            "measured_times": measured_times.tolist(),
            "measured_east": measured_east.tolist(),
            "measured_north": measured_north.tolist(),
            "measurement_sigma_arcsec": measured_sigma.tolist(),
            "diagnostic_tangent_plane_modes": [
                {
                    "seed_id": mode.seed_id,
                    "east_parameters": mode.east_parameters.tolist(),
                    "north_parameters": mode.north_parameters.tolist(),
                    "chi2_original": mode.chi2_original,
                    "stage1_chi2_by_epoch": list(mode.stage1_chi2_by_epoch),
                }
                for mode in diagnostic_modes
            ],
            "stage2_date": stage2_date,
            "stage2_opposite_time_side": (
                (stage1_mid < origin_time) != (stage2_selected < origin_time)
            ),
            "stage2_prediction": [list(value) for value in stage2_predictions_origin],
            "stage2_sigma_arcsec": stage2_sigma,
            "stage2_search_support": stage2_search_support.as_json(),
            "stage2_center": list(stage2_center),
        }
    )
    # Only after this seal are held-back products, reference rows and pixels built.
    stage2_positions = tuple(_legacy_tangent_plane_trajectory(value) for value in stage2_abs_times)
    stage2_generated = _make_night_products(
        date=stage2_date,
        day_offset=stage2_day,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=stage2_center,
        latent_positions_arcsec=stage2_positions,
        search_seed_positions_arcsec=stage2_predictions_origin,
        plant_mover=False,
    )
    stage2_prediction_before_truth_perturbation = sealed_prediction_digest
    stage2_perturbed_truth = _shift_generated_latent_truth(
        stage2_generated,
        east_shift_arcsec=10_000.0,
        north_shift_arcsec=-8_000.0,
        origin_ra_dec=origin,
    )
    stage2_search_input_digest = _search_visible_digest(stage2_generated.search_fixture)
    if _search_visible_digest(stage2_perturbed_truth.search_fixture) != stage2_search_input_digest:
        raise RuntimeError("latent Stage-II truth changed search-visible fixture state")
    stage2_perturbed_truth = replace(
        stage2_perturbed_truth,
        search_fixture=copy.deepcopy(stage2_perturbed_truth.search_fixture),
    )
    # Stage-II pixels are created only after the measured-position prediction
    # digest and exact product queue are fixed above.
    stage2_fixture = _materialize_generated_mover_after_seal(stage2_generated)
    stage2_predictions = tuple(
        SlotPrediction(
            f"{stage2_date}-{index:02d}",
            local[index],
            stage2_predictions_origin[index][0] - stage2_center[0],
            stage2_predictions_origin[index][1] - stage2_center[1],
            stage2_sigma[index],
            2.0,
            0.4,
            stage2_search_support,
        )
        for index in range(6)
    )
    stage2_search_night = replace(stage2_fixture.night, predictions=stage2_predictions)
    stage2_search = run_night_search(stage2_search_night, stage2_predictions)
    perturbed_stage2_fixture = _materialize_generated_mover_after_seal(stage2_perturbed_truth)
    perturbed_stage2_search_night = replace(
        perturbed_stage2_fixture.night,
        predictions=stage2_predictions,
    )
    perturbed_stage2_search = run_night_search(perturbed_stage2_search_night, stage2_predictions)
    stage2_prediction_independent_of_perturbed_truth = (
        sealed_prediction_digest == stage2_prediction_before_truth_perturbation
        and len(stage2_search.links) == 1
        and len(perturbed_stage2_search.links) == 0
    )
    stage2_controls, stage2_valid_controls, stage2_censored = _stage2_translated_nulls(
        stage2_search_night
    )

    stage1_corridors = tuple(
        _prediction_corridor(predictions) for predictions in stage1_predictions.values()
    )
    stage1_narrow = Rect(
        min(rect.x_min_deg for rect in stage1_corridors),
        max(rect.x_max_deg for rect in stage1_corridors),
        min(rect.y_min_deg for rect in stage1_corridors),
        max(rect.y_max_deg for rect in stage1_corridors),
    )
    translated_mode = select_stage1_null_mode(
        target_corridor=stage1_narrow,
        support_by_exposure=support_by_exposure,
        slots_by_date=slots_by_date,
        queue_digest=canonical_sha256([fixture.selected_product_ids for fixture in stage1]),
        psf_fwhm_arcsec=2.5,
    )
    translated_trials = _evaluate_translated_controls(
        {fixture.date: fixture.night for fixture in stage1},
        stage1_predictions,
        stage1_differences,
        translated_mode.translated_offsets_arcsec,
        selected_midpoints_utc=stage1_midpoints,
        original_midpoint_utc=origin_time + timedelta(minutes=45.0),
    )
    control_mask_hole = None
    if translated_mode.translated_offsets_arcsec:
        hole_dx, hole_dy = translated_mode.translated_offsets_arcsec[0]
        first_control_slot = replace(
            stage1_predictions[selected_date][0],
            x_arcsec=stage1_predictions[selected_date][0].x_arcsec + hole_dx,
            y_arcsec=stage1_predictions[selected_date][0].y_arcsec + hole_dy,
        )
        hole_x, hole_y = _prediction_pixel(
            selected_stage1.night.wcs,
            first_control_slot.x_arcsec,
            first_control_slot.y_arcsec,
        )
        control_masks = np.array(selected_stage1.night.masks, copy=True)
        control_masks[0, round(hole_y), round(hole_x)] = True
        control_hole_night = replace(selected_stage1.night, masks=control_masks)
        control_hole_predictions = tuple(
            replace(
                slot,
                x_arcsec=slot.x_arcsec + hole_dx,
                y_arcsec=slot.y_arcsec + hole_dy,
            )
            for slot in stage1_predictions[selected_date]
        )
        control_mask_hole = run_night_search(control_hole_night, control_hole_predictions)

    # The held-back decoy uses the actual Stage-II products/references/WCS and
    # static scene, but contains no planted moving source.
    heldback_decoy_generated = _make_night_products(
        date=stage2_date,
        day_offset=stage2_day,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=stage2_center,
        latent_positions_arcsec=stage2_positions,
        search_seed_positions_arcsec=stage2_predictions_origin,
        plant_mover=False,
        static_contaminant=True,
    )
    heldback_decoy_fixture = heldback_decoy_generated.search_fixture
    heldback_decoy_search = run_night_search(
        heldback_decoy_fixture.night,
        stage2_predictions,
    )

    # Exercise fail-closed maxima overflow through the actual pixel search.
    clutter_images = np.array(heldback_decoy_fixture.night.images, copy=True)
    for row in range(9):
        for column in range(9):
            _add_gaussian(
                clutter_images[0],
                55.0 + 48.0 * column,
                55.0 + 48.0 * row,
                32.0,
                sigma=1.1,
            )
    clutter_night = replace(heldback_decoy_fixture.night, images=clutter_images)
    clutter_search = run_night_search(clutter_night, stage2_predictions)

    # Execute controls through calibration rather than manufacturing a result.
    all_products = [
        product for fixture in (original, *stage1, stage2_fixture) for product in fixture.products
    ]
    all_fits = [
        fit for fixture in (original, *stage1, stage2_fixture) for fit in fixture.calibration
    ]
    second_night_local_reference = {
        "date": stage2_date,
        "product_count": len(stage2_fixture.products),
        "unique_source_set_digests": sorted(
            {
                canonical_sha256([row["source_id"] for row in product.reference_rows])
                for product in stage2_fixture.products
            }
        ),
        "local_reference_query_slots": len(stage2_fixture.products),
        "unique_per_product_source_sets": len(
            {
                canonical_sha256([row["source_id"] for row in product.reference_rows])
                for product in stage2_fixture.products
            }
        ),
        "all_products_have_local_reference_set": all(
            bool(product.reference_rows) for product in stage2_fixture.products
        ),
    }

    # Negative: disjoint mosaic cannot pass common support before any acquisition.
    no_support = _realistic_common_support_failure(origin)
    # Negative: no real mover, only a one-exposure artifact, cannot form a link.
    artifact_positions = tuple(
        _legacy_tangent_plane_trajectory(value) for value in (1440 + v - 37.5 for v in local)
    )
    artifact_measurements = _simulate_phase05_measurements(
        tuple(1440 + v - 37.5 for v in local), artifact_positions, seed=6006
    )
    artifact_search_seed = tuple(
        zip(
            artifact_measurements.east_arcsec.tolist(),
            artifact_measurements.north_arcsec.tolist(),
            strict=True,
        )
    )
    artifact_generated = _make_night_products(
        date="2020-01-11",
        day_offset=1,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=(1700.0, 450.0),
        latent_positions_arcsec=artifact_positions,
        search_seed_positions_arcsec=artifact_search_seed,
        plant_mover=False,
        static_contaminant=True,
    )
    artifact_fixture = artifact_generated.search_fixture
    artifact_search = run_night_search(artifact_fixture.night, artifact_fixture.night.predictions)
    # Synthetic transient is static/one-frame only, and the fixed linkage rule
    # must not promote it. Products with a total reference-star shortage fail.
    starved = fit_gaia_affine(
        artifact_fixture.products[0].reference_rows[:12], evaluation_xy=((0.0, 0.0),)
    )
    # Exercise K overflow through the same pixel and linkage path, with three
    # coherent injected tracks and three predeclared hypotheses.
    k_positions = tuple(_legacy_tangent_plane_trajectory(-1440 + value - 37.5) for value in local)
    k_generated = _make_night_products(
        date="2020-01-09",
        day_offset=-1,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=tuple(
            np.mean(
                np.asarray(
                    tuple(_legacy_tangent_plane_trajectory(-1440 + value - 37.5) for value in local)
                ),
                axis=0,
            ).tolist()
        ),
        latent_positions_arcsec=k_positions,
        search_seed_positions_arcsec=k_positions,
        additional_track_offsets=((0.0, 0.0), (40.0, 0.0), (-40.0, 0.0)),
    )
    k_fixture = k_generated.search_fixture
    k_hypotheses = tuple(
        (name, dx, 0.0) for name, dx in (("primary", 0.0), ("alt-east", 40.0), ("alt-west", -40.0))
    )
    k_search = run_night_search(
        k_fixture.night,
        k_fixture.night.predictions,
        hypothesis_offsets_arcsec=k_hypotheses,
    )
    k_fixture_links = len(k_search.links)
    k_all_night = select_first_qualifying_stage1_night(
        {"2020-01-09": k_search, "2020-01-11": artifact_search},
        {
            "2020-01-09": origin_time - timedelta(days=1) + timedelta(minutes=45),
            "2020-01-11": origin_time + timedelta(days=1) + timedelta(minutes=45),
        },
        original_midpoint_utc=origin_time + timedelta(minutes=45),
    )
    k_overflow_state = k_all_night["status"]
    # A mask hole is recorded as censored without product replacement.
    hole_positions = tuple(
        _legacy_tangent_plane_trajectory(value) for value in (1440 + v - 37.5 for v in local)
    )
    hole_generated = _make_night_products(
        date="2020-01-11",
        day_offset=1,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=(1700.0, 450.0),
        latent_positions_arcsec=hole_positions,
        search_seed_positions_arcsec=hole_positions,
        mask_target_index=0,
    )
    hole_fixture = hole_generated.search_fixture
    hole_search = run_night_search(hole_fixture.night, hole_fixture.night.predictions)
    # Premature held-back access is denied by the production chronology ledger.
    ledger = Phase06StageLedger("phase06-fixture", "a" * 64, "b" * 40)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    for ordinal, event in enumerate(EVENT_ORDER[:12]):
        digest = canonical_sha256([ordinal, event])
        ledger.append(
            event,
            timestamp_utc=(start + timedelta(seconds=ordinal + 1))
            .isoformat()
            .replace("+00:00", "Z"),
            input_sha256=digest,
            output_sha256=canonical_sha256([digest, "out"]),
            target_pixels_accessed=event == "stage1_search_pixels_opened",
        )
    try:
        ledger.append(
            "heldback_pixels_opened",
            timestamp_utc=(start + timedelta(seconds=20)).isoformat().replace("+00:00", "Z"),
            input_sha256=canonical_sha256(["early"]),
            output_sha256=canonical_sha256(["early-out"]),
            target_pixels_accessed=True,
            heldback_pixels_accessed=True,
        )
        premature_denied = False
    except StageOrderError:
        premature_denied = True

    stationary_slots = tuple(
        SlotPrediction(
            f"stationary-{index}",
            index * 15.0,
            0.0,
            0.0,
            5.0,
            search_support=Rect(-0.03, 0.03, -0.03, 0.03),
        )
        for index in range(6)
    )
    stop_mode = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure={
            slot.slot_id: slot.search_support for slot in stationary_slots if slot.search_support
        },
        slots_by_date={"2020-01-09": stationary_slots},
        queue_digest=canonical_sha256("no-valid-controls"),
        psf_fwhm_arcsec=2.5,
    )
    stage1_queue_digest = canonical_sha256([fixture.selected_product_ids for fixture in stage1])
    stage2_queue_digest = canonical_sha256(stage2_fixture.selected_product_ids)
    stage1_mode_digest = mode.decision_sha256
    stage1_results_digest = canonical_sha256(
        {date: len(result.links) for date, result in stage1_searches.items()}
    )
    full_ledger = _make_complete_stage_ledger(
        stage1_queue=stage1_queue_digest,
        stage1_mode=stage1_mode_digest,
        stage1_results=stage1_results_digest,
        stage2_prediction=sealed_prediction_digest,
        stage2_queue=stage2_queue_digest,
    )
    full_ledger_verification = verify_stage_ledger(full_ledger)

    stage2_common_mode_ids = []
    if (
        len(stage2_search.links) == 1
        and len(original_search.links) == 1
        and len(selected_links) == 1
    ):
        stage2_member_frames = tuple(stage2_search.links[0]["member_frames"])
        stage2_member_times, stage2_member_east, stage2_member_north, stage2_member_sigma = (
            _measure_peaks(
                stage2_search,
                stage2_predictions,
                stage2_search_night,
                times_absolute=stage2_abs_times,
                origin_ra_dec=origin,
            )
        )
        # _measure_peaks returns measurements in shutter order, omitting only
        # missing peaks. The selected Stage-II link frames must all be present.
        if all(frame < len(stage2_member_times) for frame in stage2_member_frames):
            for physical_mode in diagnostic_modes:
                residuals = []
                for frame in stage2_member_frames:
                    t = stage2_abs_times[frame]
                    expected = np.asarray(
                        [
                            physical_mode.east_parameters[0]
                            + physical_mode.east_parameters[1] * t
                            + 0.5 * physical_mode.east_parameters[2] * t**2,
                            physical_mode.north_parameters[0]
                            + physical_mode.north_parameters[1] * t
                            + 0.5 * physical_mode.north_parameters[2] * t**2,
                        ]
                    )
                    measured = np.asarray([stage2_member_east[frame], stage2_member_north[frame]])
                    residuals.append(
                        float(np.linalg.norm(measured - expected) / stage2_member_sigma[frame])
                    )
                if residuals and max(residuals) <= 3.0:
                    stage2_common_mode_ids.append(physical_mode.seed_id)
    stage2_control_false_links = sum(row["links"] > 0 for row in stage2_controls)
    stage1_comparable_links = sum(row["k_count"] > 0 for row in valid_nulls)
    # No approved range/range-rate physical refit exists in this Package-0
    # branch. The diagnostic tangent-plane path below is useful for tracing
    # geometry only and is deliberately ineligible for the scientific gate.
    approved_physical_refit_complete = False
    positive_path = (
        stage2_search.complete
        and len(stage2_search.links) == 1
        and len(stage2_search.links[0]["member_frames"]) >= 2
        and len(selected_links) == 1
        and len(original_search.links) == 1
        and k_state == "within_k"
        and len(valid_nulls) >= 10
        and stage1_comparable_links == 0
        and stage2_valid_controls >= 10
        and stage2_control_false_links == 0
        and bool(stage2_common_mode_ids)
        and all(fit.passed for fit in all_fits)
        and all(
            fixture.selection_core_count <= 10_626
            for fixture in (original, *stage1, stage2_fixture)
        )
        and all(
            fixture.selection_core_count > 0 and len(fixture.selected_product_ids) == 6
            for fixture in (original, *stage1, stage2_fixture)
        )
        and all(
            len(fixture.ranked_core_ids) == 8 for fixture in (original, *stage1, stage2_fixture)
        )
        and len(stage1_queue_digest) == 64
        and mode.mode is NullMode.TIME_PERMUTATION
        and translated_mode.mode is NullMode.TRANSLATED
        and sum(row["complete"] for row in translated_trials) >= 10
        and sum(row["links"] > 0 for row in translated_trials) == 0
        and no_support["status"] == "failed_before_acquisition"
        and stop_mode.mode is NullMode.STOP
        and artifact_search.complete
        and len(artifact_search.links) == 0
        and heldback_decoy_search.complete
        and len(heldback_decoy_search.links) == 0
        and k_fixture_links > 2
        and len(clutter_search.overflow_exposures) > 0
        and len(hole_search.censored_exposures) > 0
        and premature_denied
        and full_ledger_verification["record_sha256"] == full_ledger["record_sha256"]
        and approved_physical_refit_complete
    )
    positivity = bool(positive_path)
    return {
        "schema_name": "phase06_package0_full_sequential_feasibility",
        "schema_version": 1,
        "status": "PASS" if positivity else "HOLD",
        "offline": True,
        "network_requests": 0,
        "candidate_data_access": False,
        "approved_seeded_physical_refit": {
            "status": "not_implemented",
            "required": "heliocentric topocentric range/range-rate refit with pinned observer/ephemeris, force model and light-time",
            "fixture_path_used_for_geometry_trace": "legacy tangent-plane diagnostic only",
            "counts_toward_strengthened_eligibility": False,
        },
        "synthetic_truth_firewall": {
            "latent_truth_separate_from_search_fixture": True,
            "target_pixel_coordinates_absent_from_search_product_records": True,
            "search_visible_digest_unchanged_after_latent_metadata_perturbation": (
                _search_visible_digest(original_truth_perturbed.search_fixture)
                == original_search_input_digest
            ),
            "search_result_digest_unchanged_after_latent_metadata_perturbation": (
                _search_result_digest(original_perturbed_search)
                == _search_result_digest(original_search)
            ),
            "queue_identity_unchanged_after_latent_metadata_perturbation": (
                original.selected_product_ids
                == original_truth_perturbed.search_fixture.selected_product_ids
            ),
            "predictions_unchanged_after_latent_metadata_perturbation": (
                _search_visible_digest(original)
                == _search_visible_digest(original_truth_perturbed.search_fixture)
            ),
            "generated_image_bytes_unchanged_after_latent_metadata_perturbation": (
                hashlib.sha256(np.ascontiguousarray(original.night.images).tobytes()).hexdigest()
                == hashlib.sha256(
                    np.ascontiguousarray(
                        original_truth_perturbed.search_fixture.night.images
                    ).tobytes()
                ).hexdigest()
            ),
            "passed": latent_firewall_passed,
        },
        "full_gate_blockers": [
            "approved seeded heliocentric physical refit is not implemented; tangent-plane diagnostic results cannot establish Stage-II prediction or strengthened eligibility"
        ],
        "detector_geometry": {
            "shape_yx": list(DETECTOR_SHAPE_YX),
            "native_scale_arcsec_pixel": DETECTOR_SCALE_ARCSEC,
            "tangent_footprint_width_deg": _wcs_footprint(
                original.products[0].detector_wcs, DETECTOR_SHAPE_YX
            ).width_deg,
            "tangent_footprint_height_deg": _wcs_footprint(
                original.products[0].detector_wcs, DETECTOR_SHAPE_YX
            ).height_deg,
            "local_pixel_backed_cutout_shape": [LOCAL_SIZE, LOCAL_SIZE],
            "products_have_independent_wcs_masks_times_fields_quadrants": all(
                len({id(item.image) for item in fixture.products}) == len(fixture.products)
                and len({id(item.mask) for item in fixture.products}) == len(fixture.products)
                and len({id(item.detector_wcs) for item in fixture.products})
                == len(fixture.products)
                and len({id(item.crop_wcs) for item in fixture.products}) == len(fixture.products)
                and len({item.midpoint_utc for item in fixture.products}) == len(fixture.products)
                and len({item.field_id for item in fixture.products}) > 1
                and len({item.quadrant for item in fixture.products}) > 1
                for fixture in (original, *stage1, stage2_fixture)
            ),
            "distinct_footprint_count_by_date": {
                fixture.date: len(
                    {
                        (
                            item.footprint.x_min_deg,
                            item.footprint.x_max_deg,
                            item.footprint.y_min_deg,
                            item.footprint.y_max_deg,
                        )
                        for item in fixture.products
                    }
                )
                for fixture in (original, *stage1, stage2_fixture)
            },
        },
        "positive": {
            "original_measured_member_count": len(original_member_indexes),
            "original_nonmember_diagnostic_measurement_count": len(ot)
            - len(original_member_indexes),
            "stage1_candidate_dates": [fixture.date for fixture in stage1],
            "stage1_qualifying_dates": [fixture.date for fixture in qualifying],
            "first_qualifying_date": selected_date,
            "all_night_link_counts": allnight_links,
            "stage1_selected_k_count": len(selected_links),
            "stage1_k_state": k_state,
            "stage1_null_mode": mode.mode.value,
            "translated_control_count": mode.translated_feasible_count,
            "valid_time_permutation_trials": len(valid_nulls),
            "completed_time_permutation_trials": len(null_trials),
            "time_permutation_null_hypotheses": sum(row["hypotheses"] for row in null_trials),
            "comparable_null_links": stage1_comparable_links,
            "null_first_qualifying_dates": [
                row["selected_first_qualifying_date"] for row in null_trials
            ],
            "stage2_date": stage2_date,
            "stage2_offset_hours": stage2_offset_hours,
            "stage2_opposite_time_side": (
                (stage1_mid < origin_time) != (stage2_selected < origin_time)
            ),
            "stage2_prediction_sealed_before_products": True,
            "stage2_prediction_sha256": sealed_prediction_digest,
            "stage2_prediction_fit_uses_measured_original_and_stage1": True,
            "stage2_prediction_refit_model": "legacy tangent-plane diagnostic; not approved physical evidence",
            "stage2_prediction_independent_of_perturbed_latent_truth": (
                stage2_prediction_independent_of_perturbed_truth
            ),
            "stage2_predicted_positions": [list(value) for value in stage2_predictions_origin],
            "stage2_covariance_sigma_arcsec": [slot.sigma_arcsec for slot in stage2_predictions],
            "stage2_search_links": len(stage2_search.links),
            "stage2_link_complete": stage2_search.complete,
            "stage2_controls_total": len(stage2_controls),
            "stage2_controls_valid": stage2_valid_controls,
            "stage2_controls_censored": stage2_censored,
            "stage2_control_false_links": stage2_control_false_links,
            "stage2_diagnostic_common_link_under_tangent_plane_model": bool(
                len(stage2_search.links) == len(selected_links) == len(original_search.links) == 1
                and stage2_common_mode_ids
            ),
            "stage2_unique_common_link_under_approved_physics": False,
            "stage2_diagnostic_tangent_plane_mode_ids": stage2_common_mode_ids,
            "stage1_mode_pre_pixel": True,
            "stage1_target_search_unchanged_by_null_mode": True,
            "full_stage_ledger_sha256": full_ledger_verification["record_sha256"],
            "full_stage_ledger_events": len(full_ledger["events"]),
            "strengthened_eligibility": positivity,
            "joint_product_selection": {
                fixture.date: {
                    "selected_ids": list(fixture.selected_product_ids),
                    "core_count": fixture.selection_core_count,
                    "retained_best_eight": len(fixture.ranked_core_ids),
                    "candidate_pairs_considered": fixture.candidate_pairs_considered,
                    "expanded_sets": fixture.expanded_set_count,
                    "supported_shutters": len(fixture.support_areas_deg2),
                    "supported_area_sum_deg2": sum(fixture.support_areas_deg2.values()),
                    "fields": sorted({item.field_id for item in fixture.products}),
                    "quadrants": sorted({item.quadrant for item in fixture.products}),
                }
                for fixture in (original, *stage1, stage2_fixture)
            },
            "gaia_calibration": {
                "product_calibrations": len(all_fits),
                "all_passed": all(fit.passed for fit in all_fits),
                "fit_counts": sorted({fit.fit_count for fit in all_fits}),
                "holdout_counts": sorted({fit.holdout_count for fit in all_fits}),
                "all_full_rank": all(fit.full_rank for fit in all_fits),
                "all_fit_hulls_contain_evaluation": all(fit.fit_hull_contains for fit in all_fits),
                "all_holdout_hulls_contain_evaluation": all(
                    fit.holdout_hull_contains for fit in all_fits
                ),
                "minimum_fit_count_by_quadrant": min(
                    min(fit.fit_by_quadrant.values()) for fit in all_fits
                ),
                "minimum_holdout_count_by_quadrant": min(
                    min(fit.holdout_by_quadrant.values()) for fit in all_fits
                ),
                "max_holdout_rms_arcsec": max(
                    float(fit.holdout_radial_rms_arcsec or 0) for fit in all_fits
                ),
                "max_holdout_median_arcsec": max(
                    float(fit.holdout_median_radial_arcsec or 0) for fit in all_fits
                ),
                "covariance_propagation_examples": len(all_products),
                "propagated_reference_rows": sum(
                    len(product.reference_rows) for product in all_products
                ),
                "second_night_local_reference_set": second_night_local_reference,
            },
            "pixel_path": {
                "static_source_raw_snr": original_search.static_raw_snr,
                "static_source_difference_snr": original_search.static_difference_snr,
                "static_source_rejected": abs(original_search.static_difference_snr) < 5.0,
                "leave_one_out_minimum_support_frames": 4,
                "stage1_mover_member_support": len(
                    stage1_searches[selected_date].links[0]["member_frames"]
                )
                if selected_links
                else 0,
                "mask_hole_censored_exposures": list(hole_search.censored_exposures),
            },
        },
        "negative_variants": {
            "translated_control_mode": "implemented_by_geometry_selector_on_narrow_corridor",
            "translated_control_end_to_end": {
                "mode": translated_mode.mode.value,
                "feasible_count": translated_mode.translated_feasible_count,
                "trials_executed": len(translated_trials),
                "valid_completions": sum(row["complete"] for row in translated_trials),
                "comparable_links": sum(row["links"] > 0 for row in translated_trials),
                "nights_replayed_per_trial": sorted(translated_trials[0]["all_night_links"])
                if translated_trials
                else [],
                "total_linkage_hypotheses": sum(row["hypotheses"] for row in translated_trials),
                "first_qualifying_date_selection_replayed": all(
                    row["selected_first_qualifying_date"] is None
                    or row["selected_first_qualifying_date"] in row["all_night_links"]
                    for row in translated_trials
                ),
                "target_link_retained": bool(selected_links),
                "passes": translated_mode.mode is NullMode.TRANSLATED
                and sum(row["complete"] for row in translated_trials) >= 10
                and sum(row["links"] > 0 for row in translated_trials) == 0,
                "control_mask_hole_censored": bool(
                    control_mask_hole is not None and control_mask_hole.censored_exposures
                ),
            },
            "permutation_fallback": mode.mode is NullMode.TIME_PERMUTATION
            and len(valid_nulls) >= 10,
            "fewer_than_ten_both_modes": {
                "mode": stop_mode.mode.value,
                "translated_count": stop_mode.translated_feasible_count,
                "permutation_count": stop_mode.valid_permutation_count,
                "strengthened_withheld": stop_mode.mode is NullMode.STOP,
            },
            "no_common_support_fails_before_acquisition": no_support,
            "static_contaminant": {
                "link_count": len(artifact_search.links),
                "rejected": len(artifact_search.links) == 0,
                "passes": artifact_search.complete and len(artifact_search.links) == 0,
            },
            "k_overflow": {
                "synthetic_search_hypotheses": len(k_hypotheses),
                "selected_links": k_fixture_links,
                "status": k_overflow_state,
                "selected_first_qualifying_date": k_all_night["selected_date"],
                "all_night_qualifying_dates": k_all_night["qualifying_dates"],
                "stage2_opened": False,
                "passes": k_fixture_links > 2 and k_overflow_state == "ambiguous_overflow",
            },
            "reference_starvation": {
                "passed": starved.passed,
                "failure": starved.failure,
                "stopped": not starved.passed,
                "passes": not starved.passed and starved.failure == "reference_starvation",
            },
            "heldback_decoy": {
                "status": "rejected_without_common_link",
                "link_count": len(heldback_decoy_search.links),
                "passes": len(heldback_decoy_search.links) == 0,
            },
            "maxima_overflow": {
                "complete": clutter_search.complete,
                "overflow_exposures": list(clutter_search.overflow_exposures),
                "maxima_per_exposure": list(clutter_search.maxima_per_exposure),
                "passes": not clutter_search.complete and bool(clutter_search.overflow_exposures),
            },
            "premature_heldback_access": {"denied": premature_denied},
            "mask_hole": {
                "censored_exposure_count": len(hole_search.censored_exposures),
                "no_product_replacement": True,
            },
        },
        "resource": {
            "candidate_network_requests": 0,
            "maximum_image_stack_bytes": max(
                fixture.night.images.nbytes + fixture.night.masks.nbytes
                for fixture in (original, *stage1, stage2_fixture)
            ),
            "candidate_process_tree_rss_bytes": None,
            "resource_cap_enforced_by_outer_package0_runner": True,
        },
        "full_approved_gate_demonstrated": bool(positivity),
        "review_disposition": "PASS_PACKAGE_0_FEASIBILITY"
        if positivity
        else "HOLD_PACKAGE_0_FEASIBILITY",
    }
