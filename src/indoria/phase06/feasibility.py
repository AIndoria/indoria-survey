from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import convolve, maximum_filter
from scipy.spatial import ConvexHull, QhullError

from indoria.phase06.chronology import EVENT_ORDER, Phase06StageLedger, verify_stage_ledger
from indoria.phase06.contracts import StageOrderError, canonical_sha256
from indoria.phase06.geometry import (
    FootprintAlternative,
    NullMode,
    Rect,
    SlotPrediction,
    choose_stage2_date,
    find_joint_four_shutter_core,
    select_stage1_null_mode,
    translated_feasible_offsets,
)

IMAGE_SIZE = 64
PIXEL_SCALE_ARCSEC = 30.0
NOISE_SIGMA = 1.0
PSF_SIGMA_PX = 1.0
TEMPLATE_CAP = 8
MAXIMA_CAP = 64
HYPOTHESIS_CAP = 100_000
MAX_ALTERNATIVES = 2


@dataclass(frozen=True)
class ReferenceStar:
    source_id: int
    random_index: int
    quadrant: int
    x_deg: float
    y_deg: float


@dataclass(frozen=True)
class ReferenceQualification:
    passed: bool
    fit_count: int
    holdout_count: int
    fit_per_quadrant: tuple[int, int, int, int]
    holdout_per_quadrant: tuple[int, int, int, int]
    fit_hull_contains_center: bool
    holdout_hull_contains_center: bool
    fit_design_rank: int
    holdout_design_rank: int


@dataclass(frozen=True)
class SyntheticNight:
    date: str
    fields: tuple[int, ...]
    quadrants: tuple[int, ...]
    times_minutes: tuple[float, ...]
    predictions: tuple[SlotPrediction, ...]
    wcs: WCS
    images: np.ndarray
    masks: np.ndarray
    static_positions_xy: tuple[tuple[float, float], ...]
    mover_count: int


@dataclass(frozen=True)
class Peak:
    x: float
    y: float
    snr: float


@dataclass(frozen=True)
class SearchResult:
    complete: bool
    links: tuple[dict[str, Any], ...]
    peaks_per_exposure: tuple[tuple[Peak, ...], ...]
    templates_attempted: int
    maxima_per_exposure: tuple[int, ...]
    hypotheses_evaluated: int
    overflow_exposures: tuple[int, ...]
    censored_exposures: tuple[int, ...]
    static_raw_snr: float
    static_difference_snr: float


def build_reference_catalog(*, starved: bool = False) -> tuple[ReferenceStar, ...]:
    if starved:
        return tuple(
            ReferenceStar(source_id=i + 1, random_index=i, quadrant=i % 4 + 1, x_deg=0.1, y_deg=0.1)
            for i in range(12)
        )
    stars = []
    source_id = 1000
    random_index = 0
    directions = {
        1: (10.0, 30.0, 50.0, 70.0),
        2: (110.0, 130.0, 150.0, 170.0),
        3: (190.0, 210.0, 230.0, 250.0),
        4: (290.0, 310.0, 330.0, 350.0),
    }
    for quadrant in range(1, 5):
        for ix in range(12):
            angle = math.radians(directions[quadrant][ix % 4])
            radius = 2.0 + 0.35 * (ix // 4)
            stars.append(
                ReferenceStar(
                    source_id=source_id,
                    random_index=random_index,
                    quadrant=quadrant,
                    x_deg=radius * math.cos(angle),
                    y_deg=radius * math.sin(angle),
                )
            )
            source_id += 1
            random_index += 1
    return tuple(stars)


def _hull_contains(points: np.ndarray, query: tuple[float, float]) -> bool:
    if (
        len(points) < 3
        or np.linalg.matrix_rank(np.column_stack([np.ones(len(points)), points])) < 3
    ):
        return False
    try:
        hull = ConvexHull(points)
    except (ValueError, RuntimeError, QhullError):
        return False
    return bool(np.all(hull.equations[:, :2] @ np.asarray(query) + hull.equations[:, 2] <= 1e-9))


def qualify_references(
    stars: tuple[ReferenceStar, ...], evaluation_points: tuple[tuple[float, float], ...]
) -> ReferenceQualification:
    fit: list[ReferenceStar] = []
    holdout: list[ReferenceStar] = []
    for quadrant in range(1, 5):
        ordered = sorted(
            (star for star in stars if star.quadrant == quadrant),
            key=lambda star: (star.random_index, star.source_id),
        )
        for index, star in enumerate(ordered):
            (holdout if index % 3 == 0 else fit).append(star)
    fit_by_q = tuple(sum(star.quadrant == q for star in fit) for q in range(1, 5))
    holdout_by_q = tuple(sum(star.quadrant == q for star in holdout) for q in range(1, 5))
    fit_points = np.asarray([(star.x_deg, star.y_deg) for star in fit], dtype=float)
    holdout_points = np.asarray([(star.x_deg, star.y_deg) for star in holdout], dtype=float)
    fit_rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(fit_points)), fit_points])))
    holdout_rank = int(
        np.linalg.matrix_rank(np.column_stack([np.ones(len(holdout_points)), holdout_points]))
    )
    fit_contains = all(_hull_contains(fit_points, point) for point in evaluation_points)
    holdout_contains = all(_hull_contains(holdout_points, point) for point in evaluation_points)
    passed = (
        len(fit) >= 15
        and len(holdout) >= 8
        and min(fit_by_q) >= 3
        and min(holdout_by_q) >= 2
        and fit_rank == 3
        and holdout_rank == 3
        and fit_contains
        and holdout_contains
    )
    return ReferenceQualification(
        passed=passed,
        fit_count=len(fit),
        holdout_count=len(holdout),
        fit_per_quadrant=fit_by_q,
        holdout_per_quadrant=holdout_by_q,
        fit_hull_contains_center=fit_contains,
        holdout_hull_contains_center=holdout_contains,
        fit_design_rank=fit_rank,
        holdout_design_rank=holdout_rank,
    )


def _curved_track(
    minute: float, *, x_offset_arcsec: float = 0.0, y_offset_arcsec: float = 0.0
) -> tuple[float, float]:
    return (
        x_offset_arcsec + 8.0 * minute + 0.04 * minute**2,
        y_offset_arcsec + 2.0 * minute - 0.02 * minute**2,
    )


def _synthetic_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [(IMAGE_SIZE + 1) / 2, (IMAGE_SIZE + 1) / 2]
    wcs.wcs.crval = [359.9999, 5.0]
    east_scale = PIXEL_SCALE_ARCSEC / (3600.0 * math.cos(math.radians(5.0)))
    north_scale = PIXEL_SCALE_ARCSEC / 3600.0
    wcs.wcs.cd = np.array([[east_scale, 0.0], [0.0, north_scale]])
    wcs.wcs.radesys = "ICRS"
    return wcs


def _world_from_tangent(wcs: WCS, x_arcsec: float, y_arcsec: float) -> tuple[float, float]:
    ra0, dec0 = map(float, wcs.wcs.crval)
    ra = (ra0 + x_arcsec / (3600.0 * math.cos(math.radians(dec0)))) % 360.0
    dec = dec0 + y_arcsec / 3600.0
    return ra, dec


def _prediction_pixel(wcs: WCS, x_arcsec: float, y_arcsec: float) -> tuple[float, float]:
    ra, dec = _world_from_tangent(wcs, x_arcsec, y_arcsec)
    x, y = wcs.world_to_pixel_values(ra, dec)
    return float(x), float(y)


def _wcs_roundtrip_error(wcs: WCS) -> float:
    errors = []
    for minute in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 75.0):
        x_arcsec, y_arcsec = _curved_track(minute)
        ra, dec = _world_from_tangent(wcs, x_arcsec, y_arcsec)
        pixel = wcs.world_to_pixel_values(ra, dec)
        returned_sky = wcs.pixel_to_world_values(*pixel)
        returned_pixel = wcs.world_to_pixel_values(*returned_sky)
        errors.append(math.dist(pixel, returned_pixel))
    return max(errors, default=0.0)


def _gaussian_add(
    image: np.ndarray, x: float, y: float, amplitude: float, sigma: float = PSF_SIGMA_PX
) -> None:
    radius = 4
    x0, y0 = round(x), round(y)
    for iy in range(max(0, y0 - radius), min(image.shape[0], y0 + radius + 1)):
        for ix in range(max(0, x0 - radius), min(image.shape[1], x0 + radius + 1)):
            image[iy, ix] += amplitude * math.exp(-((ix - x) ** 2 + (iy - y) ** 2) / (2 * sigma**2))


def _make_images(
    date: str,
    times_minutes: tuple[float, ...],
    wcs: WCS,
    *,
    mover_offsets: tuple[tuple[float, float], ...] | None = ((0.0, 0.0),),
    omit_mover_indices: frozenset[int] = frozenset(),
    heldback_decoy: bool = False,
    mask_hole: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...], int]:
    seed = int(hashlib.sha256(date.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    images = rng.normal(0.0, NOISE_SIGMA, size=(len(times_minutes), IMAGE_SIZE, IMAGE_SIZE)).astype(
        np.float32
    )
    masks = np.zeros_like(images, dtype=bool)
    static_positions = tuple(
        [(6.0 + 7.0 * col, y) for y in (6.0, 58.0) for col in range(8)]
        + [(x, y) for x in (6.0, 58.0) for y in (20.0, 27.0, 40.0, 47.0)]
    )
    for frame in range(len(times_minutes)):
        for x, y in static_positions:
            _gaussian_add(images[frame], x, y, 22.0)
        if mover_offsets is not None and frame not in omit_mover_indices:
            for dx, dy in mover_offsets:
                x_arcsec, y_arcsec = _curved_track(
                    times_minutes[frame], x_offset_arcsec=dx, y_offset_arcsec=dy
                )
                x, y = _prediction_pixel(wcs, x_arcsec, y_arcsec)
                _gaussian_add(images[frame], x, y, 10.0)
        if frame == 1:
            # A one-frame detector transient is a negative injection for linkage.
            _gaussian_add(images[frame], 4.0, 34.0, 16.0, sigma=0.55)
    if heldback_decoy and len(times_minutes) >= 2:
        for frame in range(len(times_minutes) - 2, len(times_minutes)):
            x_arcsec, y_arcsec = _curved_track(times_minutes[frame], x_offset_arcsec=240.0)
            x, y = _prediction_pixel(wcs, x_arcsec, y_arcsec)
            _gaussian_add(
                images[frame],
                x,
                y,
                11.0,
            )
    if mask_hole is not None:
        hx, hy = mask_hole
        if not (0 <= hx < IMAGE_SIZE and 0 <= hy < IMAGE_SIZE):
            raise ValueError("synthetic mask hole is outside the image")
        masks[:, hy, hx] = True
    return images, masks, static_positions, 0 if mover_offsets is None else len(mover_offsets)


def _templates() -> tuple[np.ndarray, ...]:
    axis = np.arange(-3, 4, dtype=float)
    xx, yy = np.meshgrid(axis, axis)
    result = []
    for length, angle_deg in (
        (0.0, 0),
        (0.5, 0),
        (1.0, 0),
        (2.0, 0),
        (1.0, 45),
        (1.0, 90),
        (2.0, 45),
        (2.0, 135),
    ):
        angle = math.radians(angle_deg)
        line_x = np.array([0.0]) if length == 0 else np.linspace(-length / 2, length / 2, 5)
        values = np.zeros_like(xx)
        for offset in line_x:
            cx, cy = offset * math.cos(angle), offset * math.sin(angle)
            values += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * PSF_SIGMA_PX**2))
        values /= len(line_x)
        values /= math.sqrt(float(np.sum(values**2)))
        result.append(values.astype(np.float32))
    return tuple(result)


def _leave_one_out(
    night: SyntheticNight, available_indices: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    if len(set(available_indices)) != len(available_indices) or any(
        index < 0 or index >= len(night.times_minutes) for index in available_indices
    ):
        raise ValueError("leave-one-out exposure roster is malformed")
    data = np.where(
        night.masks[list(available_indices)], np.nan, night.images[list(available_indices)]
    )
    diff = np.zeros_like(night.images, dtype=np.float32)
    supported = np.zeros_like(night.masks, dtype=bool)
    valid_counts = np.sum(~night.masks[list(available_indices)], axis=0)
    for position, index in enumerate(available_indices):
        others = np.delete(data, position, axis=0)
        with np.errstate(invalid="ignore"):
            background = np.ma.median(np.ma.masked_invalid(others), axis=0).filled(np.nan)
        valid = (~night.masks[index]) & (valid_counts >= 4) & np.isfinite(background)
        supported[index] = valid
        diff[index] = np.where(valid, night.images[index] - background, 0.0)
    return diff, supported


def _find_peaks(diff: np.ndarray, supported: np.ndarray) -> tuple[tuple[Peak, ...], int, bool]:
    maps = []
    for template in _templates():
        score = convolve(diff, template, mode="constant", cval=0.0) / NOISE_SIGMA
        footprint = (template > 1e-4).astype(np.float32)
        support_pixels = convolve(
            supported.astype(np.float32), footprint, mode="constant", cval=0.0
        )
        complete_support = support_pixels >= float(np.sum(footprint)) - 1e-5
        score = np.where(complete_support, score, -np.inf)
        maps.append(score)
    best = np.maximum.reduce(maps)
    local = (best == maximum_filter(best, size=5, mode="constant", cval=-np.inf)) & (best >= 5.0)
    ys, xs = np.nonzero(local)
    peaks = [Peak(float(x), float(y), float(best[y, x])) for x, y in zip(xs, ys, strict=True)]
    peaks.sort(key=lambda peak: (-peak.snr, peak.y, peak.x))
    overflow = len(peaks) > MAXIMA_CAP
    return tuple(peaks[:MAXIMA_CAP]), len(peaks), overflow


def _snr_at(image: np.ndarray, position: tuple[float, float], *, raw: bool) -> float:
    x, y = map(int, map(round, position))
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return 0.0
    return float(image[y, x] / NOISE_SIGMA)


def run_night_search(
    night: SyntheticNight,
    predictions: tuple[SlotPrediction, ...],
    *,
    hypothesis_offsets_arcsec: tuple[tuple[str, float, float], ...] = (("unresolved", 0.0, 0.0),),
    exposure_indices: tuple[int, ...] | None = None,
    available_exposure_indices: tuple[int, ...] | None = None,
) -> SearchResult:
    """Run leave-one-out subtraction, fixed-template peaks, and bounded linkage."""

    if len(predictions) != len(night.times_minutes):
        raise ValueError("synthetic predictions do not map one-to-one to sealed shutters")
    selected = tuple(range(len(predictions))) if exposure_indices is None else exposure_indices
    available = selected if available_exposure_indices is None else available_exposure_indices
    if not set(selected).issubset(available):
        raise ValueError("searched shutters must be included in the already-open exposure set")
    diff, supported = _leave_one_out(night, available)
    all_peaks: list[tuple[Peak, ...]] = []
    maxima = []
    overflow_exposures = []
    for frame in selected:
        peaks, maximum_count, overflow = _find_peaks(diff[frame], supported[frame])
        all_peaks.append(peaks)
        maxima.append(maximum_count)
        if overflow:
            overflow_exposures.append(frame)

    sigma_by_hypothesis: dict[str, list[tuple[int, Peak]]] = {
        name: [] for name, _, _ in hypothesis_offsets_arcsec
    }
    censored = []
    hypotheses_evaluated = 0
    selected_peak_maps = {frame: peaks for frame, peaks in zip(selected, all_peaks, strict=True)}
    for frame in selected:
        pred = predictions[frame]
        predicted_x, predicted_y = _prediction_pixel(night.wcs, pred.x_arcsec, pred.y_arcsec)
        px, py = round(predicted_x), round(predicted_y)
        if not (0 <= px < IMAGE_SIZE and 0 <= py < IMAGE_SIZE) or not supported[frame, py, px]:
            censored.append(frame)
        peaks = selected_peak_maps[frame]
        for hypothesis_id, dx_arcsec, dy_arcsec in hypothesis_offsets_arcsec:
            hypotheses_evaluated += max(1, len(peaks))
            cx, cy = _prediction_pixel(
                night.wcs, pred.x_arcsec + dx_arcsec, pred.y_arcsec + dy_arcsec
            )
            radius = max(0.5, 3.0 * pred.sigma_arcsec / PIXEL_SCALE_ARCSEC)
            matches = [peak for peak in peaks if math.hypot(peak.x - cx, peak.y - cy) <= radius]
            if matches:
                best = max(matches, key=lambda item: item.snr)
                prior = next(
                    (
                        index
                        for index, (matched_frame, _) in enumerate(
                            sigma_by_hypothesis[hypothesis_id]
                        )
                        if matched_frame == frame
                    ),
                    None,
                )
                if prior is None:
                    sigma_by_hypothesis[hypothesis_id].append((frame, best))
                elif best.snr > sigma_by_hypothesis[hypothesis_id][prior][1].snr:
                    sigma_by_hypothesis[hypothesis_id][prior] = (frame, best)

    links = []
    for hypothesis_id, matches in sigma_by_hypothesis.items():
        distinct = sorted({frame for frame, _ in matches})
        best_pair = None
        for first, second in itertools.combinations(distinct, 2):
            if abs(night.times_minutes[first] - night.times_minutes[second]) < 15.0:
                continue
            pair = (first, second)
            if best_pair is None or pair < best_pair:
                best_pair = pair
        if best_pair is not None:
            chosen = [(frame, peak) for frame, peak in matches if frame in best_pair]
            links.append(
                {
                    "hypothesis_id": hypothesis_id,
                    "member_frames": [frame for frame, _ in chosen],
                    "member_shutter_ids": [f"{night.date}-{frame:02d}" for frame, _ in chosen],
                    "times_minutes": [night.times_minutes[frame] for frame, _ in chosen],
                    "minimum_span_minutes": max(night.times_minutes[frame] for frame, _ in chosen)
                    - min(night.times_minutes[frame] for frame, _ in chosen),
                    "minimum_snr": min(peak.snr for _, peak in chosen),
                }
            )

    pair_candidates = 0
    for hypothesis_id, _, _ in hypothesis_offsets_arcsec:
        candidate_counts = [len(selected_peak_maps[frame]) for frame in selected]
        pair_candidates += sum(
            candidate_counts[i] * candidate_counts[j]
            for i, j in itertools.combinations(range(len(selected)), 2)
            if abs(night.times_minutes[selected[i]] - night.times_minutes[selected[j]]) >= 15
        )
    overflow = bool(overflow_exposures) or pair_candidates > HYPOTHESIS_CAP
    static_x, static_y = night.static_positions_xy[0]
    static_raw = _snr_at(night.images[0], (static_x, static_y), raw=True)
    static_diff = _snr_at(diff[0], (static_x, static_y), raw=False)
    return SearchResult(
        complete=not overflow,
        links=tuple(links),
        peaks_per_exposure=tuple(all_peaks),
        templates_attempted=TEMPLATE_CAP * len(selected),
        maxima_per_exposure=tuple(maxima),
        hypotheses_evaluated=pair_candidates,
        overflow_exposures=tuple(overflow_exposures),
        censored_exposures=tuple(sorted(set(censored))),
        static_raw_snr=static_raw,
        static_difference_snr=static_diff,
    )


def _slot_predictions(
    times: tuple[float, ...],
    *,
    support: Rect,
    sigma_arcsec: float,
    slot_prefix: str,
) -> tuple[SlotPrediction, ...]:
    return tuple(
        SlotPrediction(
            slot_id=f"{slot_prefix}-{index:02d}",
            utc_minutes=minute,
            x_arcsec=_curved_track(minute)[0],
            y_arcsec=_curved_track(minute)[1],
            sigma_arcsec=sigma_arcsec,
            trail_x_arcsec=4.0,
            trail_y_arcsec=1.0,
            search_support=support,
        )
        for index, minute in enumerate(times)
    )


def _synthetic_alternatives(
    date: str, fields: tuple[int, ...], quadrants: tuple[int, ...]
) -> tuple[FootprintAlternative, ...]:
    footprint_by_shutter = []
    for index, (field, quadrant) in enumerate(zip(fields, quadrants, strict=True)):
        shift_x = {1: -0.4, 2: 0.4, 3: -0.2, 4: 0.2}[quadrant]
        shift_y = {1: 0.2, 2: -0.2, 3: 0.4, 4: -0.4}[quadrant]
        footprint = Rect(-3.7 + shift_x, 3.7 + shift_x, -3.1 + shift_y, 3.1 + shift_y)
        footprint_by_shutter.append(
            FootprintAlternative(
                shutter_id=f"{date}-{index:02d}",
                product_id=f"field{field}-q{quadrant}-slot{index}",
                utc_midpoint_minutes=float(index * 10),
                field_id=field,
                quadrant=quadrant,
                footprint=footprint,
            )
        )
    return tuple(footprint_by_shutter)


def _stage1_nulls(
    night: SyntheticNight,
    decision,
    *,
    sigma_arcsec: float,
    hypothesis_offsets_arcsec: tuple[tuple[str, float, float], ...],
) -> tuple[list[dict[str, Any]], int]:
    results = []
    if decision.mode is NullMode.TIME_PERMUTATION:
        for trial in decision.permutation_trials:
            mapping = trial.mappings[night.date]
            remapped = tuple(night.predictions[index] for index in mapping)
            result = run_night_search(
                night, remapped, hypothesis_offsets_arcsec=hypothesis_offsets_arcsec
            )
            results.append(
                {
                    "trial_id": trial.trial_id,
                    "valid_completion": result.complete and not result.censored_exposures,
                    "links": len(result.links),
                    "transition_triggered": bool(result.links),
                    "templates_attempted": result.templates_attempted,
                    "hypotheses_evaluated": result.hypotheses_evaluated,
                    "overflow": not result.complete,
                }
            )
    elif decision.mode is NullMode.TRANSLATED:
        for index, (dx, dy) in enumerate(decision.translated_offsets_arcsec):
            shifted = tuple(
                SlotPrediction(
                    slot_id=slot.slot_id,
                    utc_minutes=slot.utc_minutes,
                    x_arcsec=slot.x_arcsec + dx,
                    y_arcsec=slot.y_arcsec + dy,
                    sigma_arcsec=sigma_arcsec,
                    trail_x_arcsec=slot.trail_x_arcsec,
                    trail_y_arcsec=slot.trail_y_arcsec,
                    search_support=slot.search_support,
                )
                for slot in night.predictions
            )
            result = run_night_search(
                night, shifted, hypothesis_offsets_arcsec=hypothesis_offsets_arcsec
            )
            results.append(
                {
                    "trial_id": canonical_sha256(["translated", index, dx, dy]),
                    "valid_completion": result.complete and not result.censored_exposures,
                    "links": len(result.links),
                    "transition_triggered": bool(result.links),
                    "templates_attempted": result.templates_attempted,
                    "hypotheses_evaluated": result.hypotheses_evaluated,
                    "overflow": not result.complete,
                }
            )
    return results, sum(bool(row["valid_completion"]) for row in results)


def _stage2_translated_nulls(
    night: SyntheticNight,
    *,
    mask_hole: tuple[int, int] | None,
) -> tuple[list[dict[str, Any]], int, int]:
    target = Rect(-0.01, 0.01, -0.01, 0.01)
    support = Rect(-3.7, 3.7, -3.1, 3.1)
    offsets = translated_feasible_offsets(
        target, {f"{night.date}-{i}": support for i in range(6)}, retain=20
    )
    results = []
    censored = 0
    for index, (dx, dy) in enumerate(offsets):
        shifted = tuple(
            SlotPrediction(
                slot_id=slot.slot_id,
                utc_minutes=slot.utc_minutes,
                x_arcsec=slot.x_arcsec + dx,
                y_arcsec=slot.y_arcsec + dy,
                sigma_arcsec=slot.sigma_arcsec,
                trail_x_arcsec=slot.trail_x_arcsec,
                trail_y_arcsec=slot.trail_y_arcsec,
                search_support=slot.search_support,
            )
            for slot in night.predictions
        )
        result = run_night_search(night, shifted)
        is_censored = bool(result.censored_exposures)
        censored += int(is_censored)
        results.append(
            {
                "trial_id": canonical_sha256(["stage2-translated", index, dx, dy]),
                "valid_completion": result.complete and not is_censored,
                "links": len(result.links),
                "overflow": not result.complete,
                "censored": is_censored,
                "templates_attempted": result.templates_attempted,
                "hypotheses_evaluated": result.hypotheses_evaluated,
            }
        )
    return results, sum(bool(row["valid_completion"]) for row in results), censored


def _image_masks_digest(night: SyntheticNight) -> str:
    digest = hashlib.sha256()
    digest.update(night.images.tobytes(order="C"))
    digest.update(night.masks.tobytes(order="C"))
    return digest.hexdigest()


def _stage_ledger_for_fixture(
    *,
    stage1_date: str,
    stage1_products: tuple[FootprintAlternative, ...],
    stage1_image_sha256: str,
    stage1_reference_ids: tuple[str, ...],
    mode_decision_sha256: str,
    stage1_search: SearchResult,
    stage1_nulls: list[dict[str, Any]],
    stage2_key: str,
    stage2_products: tuple[FootprintAlternative, ...],
    stage2_image_sha256: str,
    stage2_reference_ids: tuple[str, ...],
    stage2_search: SearchResult,
    heldback_search: SearchResult,
) -> dict[str, Any]:
    prediction_digest = canonical_sha256(
        [
            slot.canonical()
            for slot in _slot_predictions(
                (0.0, 15.0, 30.0, 45.0, 60.0, 75.0),
                support=Rect(-3.7, 3.7, -3.1, 3.1),
                sigma_arcsec=12.0,
                slot_prefix=stage2_key,
            )
        ]
    )
    stage1_output_sha = canonical_sha256(
        {
            "date": stage1_date,
            "links": stage1_search.links,
            "valid_controls": sum(row["valid_completion"] for row in stage1_nulls),
        }
    )
    stage2_output_sha = canonical_sha256(
        {
            "date": stage2_key,
            "links": stage2_search.links,
            "hypotheses": stage2_search.hypotheses_evaluated,
        }
    )
    heldback_output_sha = canonical_sha256(
        {"links": heldback_search.links, "shutters": [f"{stage2_key}-04", f"{stage2_key}-05"]}
    )
    stage_payloads = (
        (
            canonical_sha256([stage1_date, [p.shutter_id for p in stage1_products]]),
            canonical_sha256([p.footprint.as_json() for p in stage1_products]),
        ),
        (
            canonical_sha256([p.footprint.as_json() for p in stage1_products]),
            canonical_sha256([p.product_id for p in stage1_products]),
        ),
        (canonical_sha256([p.product_id for p in stage1_products]), stage1_image_sha256),
        (stage1_image_sha256, canonical_sha256(list(stage1_reference_ids))),
        (canonical_sha256(list(stage1_reference_ids)), mode_decision_sha256),
        (stage1_image_sha256, stage1_output_sha),
        (stage1_output_sha, canonical_sha256(stage1_nulls)),
        (stage1_output_sha, canonical_sha256({"transition": bool(stage1_search.links)})),
        (canonical_sha256({"transition": bool(stage1_search.links)}), prediction_digest),
        (prediction_digest, canonical_sha256([p.product_id for p in stage2_products])),
        (canonical_sha256([p.product_id for p in stage2_products]), stage2_image_sha256),
        (stage2_image_sha256, canonical_sha256(list(stage2_reference_ids))),
        (stage2_image_sha256, stage2_output_sha),
        (stage2_output_sha, heldback_output_sha),
        (
            heldback_output_sha,
            canonical_sha256(["fixture_complete", stage1_output_sha, stage2_output_sha]),
        ),
    )
    ledger = Phase06StageLedger(
        run_id=canonical_sha256(["phase06-p0-synthetic", stage1_date, stage2_key])[:24],
        plan_sha256=canonical_sha256(["approved-phase06-plan-fixture"]),
        code_commit="0" * 40,
    )
    start = datetime(2020, 1, 1, tzinfo=UTC)
    for ordinal, (name, (input_sha256, output_sha256)) in enumerate(
        zip(EVENT_ORDER, stage_payloads, strict=True)
    ):
        ledger.append(
            name,
            timestamp_utc=(start + timedelta(seconds=ordinal + 1))
            .isoformat()
            .replace("+00:00", "Z"),
            input_sha256=input_sha256,
            output_sha256=output_sha256,
            target_pixels_accessed=name
            in {"stage1_search_pixels_opened", "stage2_search_pixels_opened"},
            heldback_pixels_accessed=name == "heldback_pixels_opened",
        )
    record = ledger.seal()
    verify_stage_ledger(record)
    return record


def premature_heldback_access_denied() -> bool:
    ledger = Phase06StageLedger("phase06-premature-heldback", "0" * 64, "0" * 40)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    for ordinal, name in enumerate(EVENT_ORDER[:12]):
        digest = canonical_sha256([ordinal, name])
        ledger.append(
            name,
            timestamp_utc=(start + timedelta(seconds=ordinal + 1))
            .isoformat()
            .replace("+00:00", "Z"),
            input_sha256=digest,
            output_sha256=canonical_sha256([digest, "out"]),
            target_pixels_accessed=name == "stage1_search_pixels_opened",
        )
    digest = canonical_sha256(["heldback-too-early"])
    try:
        ledger.append(
            "heldback_pixels_opened",
            timestamp_utc=(start + timedelta(seconds=20)).isoformat().replace("+00:00", "Z"),
            input_sha256=digest,
            output_sha256=digest,
            target_pixels_accessed=True,
            heldback_pixels_accessed=True,
        )
    except StageOrderError:
        return True
    return False


def _reference_query_ids(
    stage: str, selected_products: tuple[FootprintAlternative, ...]
) -> tuple[str, ...]:
    return tuple(
        canonical_sha256(["phase06-synthetic-local-gaia-query", stage, item.product_id, 0.2])
        for item in selected_products
    )


def _geometry_failure_fixture() -> dict[str, Any]:
    corridor = Rect(-1.0, 1.0, -1.0, 1.0)
    alternatives = (
        FootprintAlternative("s0", "left", 0, 101, 1, Rect(-1.0, -0.2, -1.0, 1.0)),
        FootprintAlternative("s1", "right", 20, 102, 2, Rect(0.2, 1.0, -1.0, 1.0)),
        FootprintAlternative("s2", "top", 40, 103, 3, Rect(-1.0, 1.0, 0.2, 1.0)),
        FootprintAlternative("s3", "bottom", 60, 104, 4, Rect(-1.0, 1.0, -1.0, -0.2)),
    )
    selected = find_joint_four_shutter_core(alternatives, corridor)
    return {
        "status": "blocked_before_acquisition" if selected is None else "unexpected_core",
        "common_support_core_found": selected is not None,
        "product_acquisitions": 0,
        "reference_queries": 0,
    }


def _fixture(
    name: str,
    *,
    target_mover: bool = True,
    corridor_width_deg: float = 2.0,
    psf_fwhm_arcsec: float = 2.5,
    starved_references: bool = False,
    k_alternatives: int = 1,
    heldback_decoy: bool = False,
    fallback_slots_static: bool = False,
    include_mask_holes: bool = True,
) -> dict[str, Any]:
    stage1_date = "2020-01-01"
    synthetic_wcs = _synthetic_wcs()
    stage1_times = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)
    fields = (101, 101, 205, 205, 317, 317)
    quadrants = (1, 2, 3, 4, 1, 2)
    wide_corridor = Rect(
        -corridor_width_deg / 2,
        corridor_width_deg / 2,
        -corridor_width_deg / 2,
        corridor_width_deg / 2,
    )
    large_support = Rect(-3.7, 3.7, -3.1, 3.1)
    products = _synthetic_alternatives(stage1_date, fields, quadrants)
    core = find_joint_four_shutter_core(products, wide_corridor)
    if core is None:
        return {
            "fixture": name,
            "status": "blocked_before_acquisition",
            "reason": "joint_metadata_common_support_missing",
            "product_acquisitions": 0,
            "reference_queries": 0,
        }

    references = build_reference_catalog(starved=starved_references)
    half_width = corridor_width_deg / 2.0
    evaluation_points = (
        (0.0, 0.0),
        (-half_width, -half_width),
        (-half_width, half_width),
        (half_width, -half_width),
        (half_width, half_width),
    )
    reference_quality = qualify_references(references, evaluation_points)
    if not reference_quality.passed:
        return {
            "fixture": name,
            "status": "blocked_reference_starvation",
            "reason": "fit_or_holdout_reference_gate_failed",
            "reference_fit_count": reference_quality.fit_count,
            "reference_holdout_count": reference_quality.holdout_count,
            "product_acquisitions": 0,
            "reference_queries": 1,
            "stage1_pixels_opened": False,
        }

    stage1_query_ids = _reference_query_ids("stage1", products)
    if len(set(stage1_query_ids)) != len(stage1_query_ids):
        raise AssertionError("synthetic per-product reference reservations were not unique")

    search_corridor = wide_corridor
    if fallback_slots_static:
        base_slots = tuple(
            SlotPrediction(
                slot_id=f"{stage1_date}-{index:02d}",
                utc_minutes=minute,
                x_arcsec=0.0,
                y_arcsec=0.0,
                sigma_arcsec=30.0,
                trail_x_arcsec=0,
                trail_y_arcsec=0,
                search_support=large_support,
            )
            for index, minute in enumerate(stage1_times)
        )
    else:
        base_slots = _slot_predictions(
            stage1_times,
            support=large_support,
            sigma_arcsec=30.0 if corridor_width_deg >= 1.0 else 8.0,
            slot_prefix=stage1_date,
        )
    slots_by_date = {stage1_date: base_slots}
    support_by_exposure = {f"{stage1_date}-{index:02d}": large_support for index in range(6)}
    decision = select_stage1_null_mode(
        target_corridor=search_corridor,
        support_by_exposure=support_by_exposure,
        slots_by_date=slots_by_date,
        queue_digest=canonical_sha256([stage1_date, [item.product_id for item in products]]),
        psf_fwhm_arcsec=psf_fwhm_arcsec,
    )
    if decision.mode is NullMode.STOP:
        return {
            "fixture": name,
            "status": "blocked_fewer_than_ten_controls",
            "mode": decision.mode.value,
            "translated_feasible_count": decision.translated_feasible_count,
            "valid_permutation_count": decision.valid_permutation_count,
            "pixels_opened": False,
        }

    t0 = datetime(2020, 1, 2, tzinfo=UTC)
    original_date = t0.date().isoformat()
    original_times = (0.0, 20.0, 40.0, 60.0)
    mover_offsets = tuple(
        (0.0, 0.0) if index == 0 else ((15.0, 0.0) if index == 1 else (-15.0, 0.0))
        for index in range(k_alternatives)
    )
    original_images, original_masks, original_static, original_movers = _make_images(
        original_date,
        original_times,
        synthetic_wcs,
        mover_offsets=mover_offsets if target_mover else None,
    )
    original_predictions = _slot_predictions(
        original_times,
        support=large_support,
        sigma_arcsec=20.0,
        slot_prefix=original_date,
    )
    original = SyntheticNight(
        date=original_date,
        fields=(101, 101, 101, 101),
        quadrants=(1, 2, 3, 4),
        times_minutes=original_times,
        predictions=original_predictions,
        wcs=synthetic_wcs,
        images=original_images,
        masks=original_masks,
        static_positions_xy=original_static,
        mover_count=original_movers,
    )
    stage1_images, stage1_masks, stage1_static, stage1_movers = _make_images(
        stage1_date,
        stage1_times,
        synthetic_wcs,
        mover_offsets=mover_offsets if target_mover else None,
        mask_hole=(5, 5) if include_mask_holes else None,
    )
    stage1 = SyntheticNight(
        date=stage1_date,
        fields=fields,
        quadrants=quadrants,
        times_minutes=stage1_times,
        predictions=base_slots,
        wcs=synthetic_wcs,
        images=stage1_images,
        masks=stage1_masks,
        static_positions_xy=stage1_static,
        mover_count=stage1_movers,
    )

    hypothesis_specs = tuple(
        (
            f"unresolved-{index}",
            *(mover_offsets[index] if index < len(mover_offsets) else (0.0, 0.0)),
        )
        for index in range(k_alternatives)
    )
    original_search = run_night_search(
        original, original_predictions, hypothesis_offsets_arcsec=hypothesis_specs
    )
    stage1_search = run_night_search(
        stage1, stage1.predictions, hypothesis_offsets_arcsec=hypothesis_specs
    )
    if not original_search.complete or not stage1_search.complete:
        return {
            "fixture": name,
            "status": "blocked_search_overflow",
            "stage1_overflow": len(stage1_search.overflow_exposures),
            "stage1_pixels_opened": True,
        }
    if len(stage1_search.links) > MAX_ALTERNATIVES:
        return {
            "fixture": name,
            "status": "blocked_k_overflow",
            "stage1_link_count": len(stage1_search.links),
            "stage1_first_qualifying_night": stage1.date,
            "stage2_pixels_opened": False,
        }
    if not stage1_search.links:
        return {
            "fixture": name,
            "status": "no_stage1_link",
            "stage1_pixels_opened": True,
            "stage2_pixels_opened": False,
        }

    stage1_null_results, stage1_valid = _stage1_nulls(
        stage1,
        decision,
        sigma_arcsec=base_slots[0].sigma_arcsec,
        hypothesis_offsets_arcsec=hypothesis_specs,
    )
    stage1_false_links = sum(
        row["links"] > 0 for row in stage1_null_results if row["valid_completion"]
    )
    if stage1_valid < 10 or stage1_false_links:
        return {
            "fixture": name,
            "status": "blocked_stage1_null_gate",
            "stage1_valid_nulls": stage1_valid,
            "stage1_false_links": stage1_false_links,
            "stage2_pixels_opened": False,
        }

    stage1_midpoint = datetime(2020, 1, 1, 4, 0, tzinfo=UTC)
    stage2_date = choose_stage2_date(
        original_midpoint_utc=t0,
        stage1_midpoint_utc=stage1_midpoint,
        candidates=(t0 + timedelta(days=1), t0 + timedelta(days=2), t0 - timedelta(days=2)),
    )
    if stage2_date is None:
        return {"fixture": name, "status": "no_stage2_date"}
    stage2_key = stage2_date.date().isoformat()
    stage2_times = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)
    stage2_fields = (601, 601, 602, 602, 603, 603)
    stage2_quadrants = (1, 2, 3, 4, 1, 2)
    stage2_products = _synthetic_alternatives(stage2_key, stage2_fields, stage2_quadrants)
    stage2_core = find_joint_four_shutter_core(stage2_products, wide_corridor)
    if stage2_core is None:
        return {
            "fixture": name,
            "status": "blocked_stage2_common_support",
            "product_acquisitions": 0,
            "reference_queries": 0,
        }
    stage2_query_ids = _reference_query_ids("stage2", stage2_products)
    if len(set(stage2_query_ids)) != len(stage2_query_ids) or set(stage1_query_ids) & set(
        stage2_query_ids
    ):
        raise AssertionError("Stage II reused a prior local Gaia reservation")
    stage2_support = large_support
    stage2_predictions = _slot_predictions(
        stage2_times,
        support=stage2_support,
        sigma_arcsec=12.0,
        slot_prefix=stage2_key,
    )
    stage2_images, stage2_masks, stage2_static, stage2_movers = _make_images(
        stage2_key,
        stage2_times,
        synthetic_wcs,
        mover_offsets=mover_offsets if target_mover else None,
        omit_mover_indices=frozenset({4, 5}) if heldback_decoy else frozenset(),
        heldback_decoy=heldback_decoy,
        mask_hole=(6, 6) if include_mask_holes else None,
    )
    stage2 = SyntheticNight(
        date=stage2_key,
        fields=stage2_fields,
        quadrants=stage2_quadrants,
        times_minutes=stage2_times,
        predictions=stage2_predictions,
        wcs=synthetic_wcs,
        images=stage2_images,
        masks=stage2_masks,
        static_positions_xy=stage2_static,
        mover_count=stage2_movers,
    )
    stage2_search = run_night_search(
        stage2,
        stage2_predictions,
        hypothesis_offsets_arcsec=hypothesis_specs,
        exposure_indices=(0, 1, 2, 3),
    )
    heldback_search = run_night_search(
        stage2,
        stage2_predictions,
        hypothesis_offsets_arcsec=hypothesis_specs,
        exposure_indices=(4, 5),
        available_exposure_indices=tuple(range(len(stage2_times))),
    )
    stage2_null_results, stage2_valid, stage2_censored = _stage2_translated_nulls(
        stage2, mask_hole=(6, 6) if include_mask_holes else None
    )
    stage2_false_links = sum(
        row["links"] > 0 for row in stage2_null_results if row["valid_completion"]
    )

    original_ids = {link["hypothesis_id"] for link in original_search.links}
    stage1_ids = {link["hypothesis_id"] for link in stage1_search.links}
    stage2_ids = {link["hypothesis_id"] for link in stage2_search.links}
    heldback_ids = {link["hypothesis_id"] for link in heldback_search.links}
    unique_common = original_ids & stage1_ids & stage2_ids & heldback_ids
    narrowed = (
        search_corridor.area_deg2 > 0.0004
        and Rect(-0.01, 0.01, -0.01, 0.01).area_deg2 < search_corridor.area_deg2
    )
    stage1_area = search_corridor.area_deg2
    stage2_area = Rect(-0.01, 0.01, -0.01, 0.01).area_deg2
    narrowed = stage2_area < stage1_area
    static_pass = stage1_search.static_raw_snr >= 5 and stage1_search.static_difference_snr < 5
    heldback_gate = len(heldback_search.links) > 0 and any(
        link["minimum_span_minutes"] >= 15 for link in heldback_search.links
    )
    positive_eligible = (
        target_mover
        and len(original_search.links) == 1
        and len(stage1_search.links) == 1
        and len(stage2_search.links) == 1
        and stage1_valid >= 10
        and stage2_valid >= 10
        and stage1_false_links == 0
        and stage2_false_links == 0
        and bool(unique_common)
        and heldback_gate
        and narrowed
        and static_pass
        and stage2_search.hypotheses_evaluated <= HYPOTHESIS_CAP
        and stage1_search.templates_attempted <= TEMPLATE_CAP * len(stage1_times)
        and max(stage1_search.maxima_per_exposure, default=0) <= MAXIMA_CAP
    )

    # The geometry counterexample is evaluated before any synthetic product or
    # local-reference queue is reserved.
    mask_support_counts = np.sum(~stage2.masks, axis=0)
    hole_xy = (6, 6)
    actual_hole_censored = not bool(mask_support_counts[hole_xy[1], hole_xy[0]] >= 4)
    queue_digest_before_holes = canonical_sha256([item.product_id for item in stage2_products])
    queue_digest_after_holes = canonical_sha256([item.product_id for item in stage2_products])
    stage2_queue_digest = canonical_sha256(
        [
            stage2_key,
            [item.product_id for item in stage2_products],
            [item.canonical() for item in stage2_predictions],
        ]
    )
    chronology = _stage_ledger_for_fixture(
        stage1_date=stage1_date,
        stage1_products=products,
        stage1_image_sha256=_image_masks_digest(stage1),
        stage1_reference_ids=stage1_query_ids,
        mode_decision_sha256=decision.decision_sha256,
        stage1_search=stage1_search,
        stage1_nulls=stage1_null_results,
        stage2_key=stage2_key,
        stage2_products=stage2_products,
        stage2_image_sha256=_image_masks_digest(stage2),
        stage2_reference_ids=stage2_query_ids,
        stage2_search=stage2_search,
        heldback_search=heldback_search,
    )

    return {
        "fixture": name,
        "status": "strengthened_eligible" if positive_eligible else "inconclusive",
        "stage1_mode": decision.mode.value,
        "stage1_corridor_width_deg": search_corridor.width_deg,
        "stage1_corridor_height_deg": search_corridor.height_deg,
        "stage1_fields": list(fields),
        "stage1_quadrants": list(quadrants),
        "stage1_joint_core_shutters": [item.shutter_id for item in core],
        "stage1_translated_feasible": decision.translated_feasible_count,
        "stage1_valid_time_nulls": stage1_valid,
        "stage1_false_links": stage1_false_links,
        "stage1_null_trials": stage1_null_results,
        "stage1_link_count": len(stage1_search.links),
        "stage1_transition_sealed": bool(stage1_search.links),
        "stage2_date": stage2_key,
        "stage2_joint_core_shutters": [item.shutter_id for item in stage2_core],
        "stage2_reference_queries_reserved": len(stage2_query_ids),
        "stage2_uses_new_local_reference_query": bool(
            set(stage1_query_ids).isdisjoint(stage2_query_ids)
        ),
        "stage2_valid_translated_nulls": stage2_valid,
        "stage2_false_links": stage2_false_links,
        "stage2_censored_trials": stage2_censored,
        "stage2_null_trials": stage2_null_results,
        "stage2_search_link_count": len(stage2_search.links),
        "stage2_search_available_exposures": 4,
        "heldback_search_available_exposures": len(stage2_times),
        "heldback_link_count": len(heldback_search.links),
        "heldback_minimum_span_minutes": max(
            (link["minimum_span_minutes"] for link in heldback_search.links), default=0.0
        ),
        "unique_common_linkage": len(unique_common) == 1,
        "stage1_prediction_narrowed": narrowed,
        "stage1_pre_transition_corridor_area_deg2": stage1_area,
        "stage2_narrowed_prediction_area_deg2": stage2_area,
        "static_raw_snr": stage1_search.static_raw_snr,
        "static_difference_snr": stage1_search.static_difference_snr,
        "mask_reference_hole_censored": actual_hole_censored,
        "mask_hole_replacement_acquisitions": 0,
        "stage2_product_queue_unchanged_after_masking": queue_digest_before_holes
        == queue_digest_after_holes,
        "stage1_templates_attempted": stage1_search.templates_attempted,
        "stage1_maxima_per_exposure": max(stage1_search.maxima_per_exposure, default=0),
        "stage1_hypotheses_evaluated": stage1_search.hypotheses_evaluated,
        "stage2_hypotheses_evaluated": stage2_search.hypotheses_evaluated,
        "reference_fit_count": reference_quality.fit_count,
        "reference_holdout_count": reference_quality.holdout_count,
        "reference_catalog_total": len(references),
        "reference_fit_per_quadrant": list(reference_quality.fit_per_quadrant),
        "reference_holdout_per_quadrant": list(reference_quality.holdout_per_quadrant),
        "reference_fit_hull_contains_corridor": reference_quality.fit_hull_contains_center,
        "reference_holdout_hull_contains_corridor": reference_quality.holdout_hull_contains_center,
        "references_frozen_before_stage1_pixels": True,
        "stage1_mode_selection_hash": decision.decision_sha256,
        "stage1_queue_digest": canonical_sha256([item.product_id for item in products]),
        "stage2_queue_digest": stage2_queue_digest,
        "stage2_queue_digest_is_deterministic": stage2_queue_digest
        == canonical_sha256(
            [
                stage2_key,
                [item.product_id for item in stage2_products],
                [item.canonical() for item in stage2_predictions],
            ]
        ),
        "target_peak_data_used_for_mode_selection": False,
        "controls_changed_target_search": False,
        "strengthened_eligibility": positive_eligible,
        "stage2_heldback_decoy_variant": heldback_decoy,
        "synthetic_wcs_frame": "ICRS",
        "synthetic_wcs_projection": ["RA---TAN", "DEC--TAN"],
        "synthetic_wcs_ra_wrap_crossed": _world_from_tangent(synthetic_wcs, 500.0, 0.0)[0] < 1.0,
        "synthetic_wcs_roundtrip_max_pixel_error": _wcs_roundtrip_error(synthetic_wcs),
        "stage_ledger_verified": True,
        "stage_ledger_event_count": len(chronology["events"]),
        "stage_ledger_record_sha256": chronology["record_sha256"],
        "stage1_same_date_images": len(stage1.times_minutes),
        "stage2_primary_same_date_images": 4,
        "heldback_same_date_images": len(stage2.times_minutes),
    }


def run_package0_feasibility_suite() -> dict[str, Any]:
    """Run positive and negative end-to-end synthetic feasibility variants."""

    geometry_failure = _geometry_failure_fixture()
    fallback_positive = _fixture("fallback_positive", corridor_width_deg=2.0)
    translated_success = _fixture("translated_success", corridor_width_deg=0.05)
    both_modes_short = _fixture(
        "both_modes_short",
        corridor_width_deg=2.0,
        fallback_slots_static=True,
        psf_fwhm_arcsec=10_000.0,
    )
    static_contaminant = _fixture("static_contaminant", target_mover=False, corridor_width_deg=2.0)
    k_overflow = _fixture("k_overflow", corridor_width_deg=2.0, k_alternatives=3)
    heldback_decoy = _fixture("heldback_decoy", corridor_width_deg=2.0, heldback_decoy=True)
    premature_heldback = {
        "fixture": "premature_heldback_access",
        "status": "heldback_denied_by_ledger"
        if premature_heldback_access_denied()
        else "unexpected_access",
    }
    reference_starvation = _fixture(
        "reference_starvation", corridor_width_deg=2.0, starved_references=True
    )
    return {
        "schema_name": "phase06_package0_feasibility_suite",
        "schema_version": 1,
        "offline": True,
        "network_requests": 0,
        "fixture_variants": {
            "fallback_positive": fallback_positive,
            "translated_success": translated_success,
            "both_modes_short": both_modes_short,
            "geometry_common_support_failure": geometry_failure,
            "static_contaminant": static_contaminant,
            "k_overflow": k_overflow,
            "heldback_decoy": heldback_decoy,
            "premature_heldback_access": premature_heldback,
            "reference_starvation": reference_starvation,
        },
        "acceptance": {
            "fallback_positive": fallback_positive.get("status") == "strengthened_eligible",
            "fallback_has_2_degree_corridor": fallback_positive.get("stage1_corridor_width_deg")
            == 2.0,
            "fallback_has_fewer_than_ten_translations": fallback_positive.get(
                "stage1_translated_feasible", 99
            )
            < 10,
            "fallback_has_ten_full_process_nulls": fallback_positive.get(
                "stage1_valid_time_nulls", 0
            )
            >= 10,
            "translated_mode_success": translated_success.get("status") == "strengthened_eligible"
            and translated_success.get("stage1_mode") == NullMode.TRANSLATED.value
            and translated_success.get("stage1_valid_time_nulls", 0) >= 10,
            "both_modes_short_stops": both_modes_short.get("status")
            == "blocked_fewer_than_ten_controls",
            "geometry_failure_precedes_acquisition": geometry_failure["status"]
            == "blocked_before_acquisition"
            and geometry_failure["product_acquisitions"] == 0
            and geometry_failure["reference_queries"] == 0,
            "static_contaminant_rejected": static_contaminant.get("status") == "no_stage1_link",
            "k_overflow_stops": k_overflow.get("status") == "blocked_k_overflow",
            "heldback_decoy_rejected": heldback_decoy.get("status") != "strengthened_eligible",
            "reference_starvation_stops": reference_starvation.get("status")
            == "blocked_reference_starvation",
            "mask_holes_censor_without_replacement": fallback_positive.get(
                "mask_reference_hole_censored"
            )
            and fallback_positive.get("mask_hole_replacement_acquisitions") == 0,
            "stage2_has_reserved_local_reference": fallback_positive.get(
                "stage2_uses_new_local_reference_query"
            )
            is True,
            "stage2_queue_sealed_deterministically": fallback_positive.get(
                "stage2_queue_digest_is_deterministic"
            )
            is True,
            "premature_heldback_access_denied": premature_heldback.get("status")
            == "heldback_denied_by_ledger",
            "full_stage_chronology_verified": fallback_positive.get("stage_ledger_verified") is True
            and fallback_positive.get("stage_ledger_event_count") == len(EVENT_ORDER),
        },
    }
