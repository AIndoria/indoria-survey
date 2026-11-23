from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from scipy.ndimage import convolve, maximum_filter

from indoria.phase06.chronology import EVENT_ORDER, Phase06StageLedger
from indoria.phase06.contracts import StageOrderError, canonical_sha256
from indoria.phase06.geometry import (
    FootprintAlternative,
    Rect,
    SlotPrediction,
    find_joint_four_shutter_core,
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
    pixel_scale_arcsec: float = PIXEL_SCALE_ARCSEC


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


def _wcs_footprint(wcs: WCS, shape_yx: tuple[int, int]) -> Rect:
    """Return the image's actual WCS footprint in a local ICRS tangent plane."""

    height, width = shape_yx
    x = np.asarray([0.0, width - 1.0, width - 1.0, 0.0])
    y = np.asarray([0.0, 0.0, height - 1.0, height - 1.0])
    ra, dec = wcs.pixel_to_world_values(x, y)
    center = SkyCoord(
        ra=float(wcs.wcs.crval[0]) * u.deg, dec=float(wcs.wcs.crval[1]) * u.deg, frame="icrs"
    )
    corners = SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, frame="icrs")
    east, north = center.spherical_offsets_to(corners)
    east_deg = east.to_value(u.deg)
    north_deg = north.to_value(u.deg)
    return Rect(
        float(np.min(east_deg)),
        float(np.max(east_deg)),
        float(np.min(north_deg)),
        float(np.max(north_deg)),
    )


def select_first_qualifying_stage1_night(
    searches: dict[str, SearchResult],
    selected_midpoints_utc: dict[str, datetime],
    *,
    original_midpoint_utc: datetime,
    k_cap: int = MAX_ALTERNATIVES,
) -> dict[str, Any]:
    """Apply the sealed all-night ordering and preserve every selected-night link."""

    if (
        not isinstance(searches, dict)
        or not searches
        or set(searches) != set(selected_midpoints_utc)
        or original_midpoint_utc.tzinfo is None
        or type(k_cap) is not int
        or k_cap <= 0
    ):
        raise ValueError("Stage-I all-night selection inputs are malformed")
    original = original_midpoint_utc.astimezone(UTC)
    for date, midpoint in selected_midpoints_utc.items():
        try:
            parsed = datetime.fromisoformat(date).replace(tzinfo=UTC)
        except (TypeError, ValueError) as error:
            raise ValueError("Stage-I selection date is malformed") from error
        if midpoint.tzinfo is None or midpoint.astimezone(UTC).date() != parsed.date():
            raise ValueError("selected midpoint does not belong to its Stage-I UTC date")
    qualifying = [
        date
        for date, result in searches.items()
        if result.complete and not result.censored_exposures and result.links
    ]
    qualifying.sort(
        key=lambda date: (
            abs((selected_midpoints_utc[date].astimezone(UTC) - original).total_seconds()),
            date,
        )
    )
    if not qualifying:
        return {
            "selected_date": None,
            "qualifying_dates": [],
            "links": (),
            "status": "no_qualifying_night",
        }
    selected_date = qualifying[0]
    links = tuple(
        sorted(
            searches[selected_date].links,
            key=lambda link: (
                tuple(link.get("member_shutter_ids", ())),
                str(link.get("hypothesis_id", "")),
            ),
        )
    )
    return {
        "selected_date": selected_date,
        "qualifying_dates": qualifying,
        "links": links,
        "status": "ambiguous_overflow" if len(links) > k_cap else "within_k",
    }


def _prediction_corridor(predictions: tuple[SlotPrediction, ...]) -> Rect:
    if not predictions:
        raise ValueError("prediction corridor requires sealed slots")
    east = []
    north = []
    for slot in predictions:
        margin = 3.0 * slot.sigma_arcsec + 0.5 * math.hypot(
            slot.trail_x_arcsec, slot.trail_y_arcsec
        )
        east.extend((slot.x_arcsec - margin, slot.x_arcsec + margin))
        north.extend((slot.y_arcsec - margin, slot.y_arcsec + margin))
    return Rect(
        min(east) / 3600.0,
        max(east) / 3600.0,
        min(north) / 3600.0,
        max(north) / 3600.0,
    )


def _world_from_tangent(wcs: WCS, x_arcsec: float, y_arcsec: float) -> tuple[float, float]:
    ra0, dec0 = map(float, wcs.wcs.crval)
    ra = (ra0 + x_arcsec / (3600.0 * math.cos(math.radians(dec0)))) % 360.0
    dec = dec0 + y_arcsec / 3600.0
    return ra, dec


def _prediction_pixel(wcs: WCS, x_arcsec: float, y_arcsec: float) -> tuple[float, float]:
    ra, dec = _world_from_tangent(wcs, x_arcsec, y_arcsec)
    x, y = wcs.world_to_pixel_values(ra, dec)
    return float(x), float(y)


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


LEAVE_ONE_OUT_BAND_ROWS = 256


def _leave_one_out(
    night: SyntheticNight, available_indices: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    if len(set(available_indices)) != len(available_indices) or any(
        index < 0 or index >= len(night.times_minutes) for index in available_indices
    ):
        raise ValueError("leave-one-out exposure roster is malformed")
    indices = list(available_indices)
    diff = np.zeros_like(night.images, dtype=np.float32)
    supported = np.zeros_like(night.masks, dtype=bool)
    height = night.images.shape[1]
    # Row bands bound the transient masked-median buffers on native-scale products; every pixel's
    # median/validity depends only on that pixel's own column of exposures, so the band size cannot
    # change any value.
    for start in range(0, height, LEAVE_ONE_OUT_BAND_ROWS):
        rows = slice(start, min(height, start + LEAVE_ONE_OUT_BAND_ROWS))
        band_masks = night.masks[indices][:, rows]
        data = np.where(band_masks, np.nan, night.images[indices][:, rows])
        valid_counts = np.sum(~band_masks, axis=0)
        for position, index in enumerate(available_indices):
            others = np.delete(data, position, axis=0)
            with np.errstate(invalid="ignore"):
                background = np.ma.median(np.ma.masked_invalid(others), axis=0).filled(np.nan)
            valid = (~night.masks[index][rows]) & (valid_counts >= 4) & np.isfinite(background)
            supported[index][rows] = valid
            diff[index][rows] = np.where(valid, night.images[index][rows] - background, 0.0)
    return diff, supported


def _find_peaks(diff: np.ndarray, supported: np.ndarray) -> tuple[tuple[Peak, ...], int, bool]:
    best: np.ndarray | None = None
    for template in _templates():
        score = convolve(diff, template, mode="constant", cval=0.0) / NOISE_SIGMA
        footprint = (template > 1e-4).astype(np.float32)
        support_pixels = convolve(
            supported.astype(np.float32), footprint, mode="constant", cval=0.0
        )
        complete_support = support_pixels >= float(np.sum(footprint)) - 1e-5
        score = np.where(complete_support, score, -np.inf)
        # running maximum over the templates (identical to maximum.reduce; one map resident)
        best = score if best is None else np.maximum(best, score)
    assert best is not None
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
    reused_differences: tuple[np.ndarray, np.ndarray] | None = None,
    record_member_peaks: bool = False,
) -> SearchResult:
    """Run leave-one-out subtraction, fixed-template peaks, and bounded linkage.

    ``record_member_peaks`` (default off, so existing link records are byte-identical) adds the
    chosen peak position and SNR of every member to each link; the multi-corridor search uses it
    to measure and to deduplicate links by their actual members.
    """

    if len(predictions) != len(night.times_minutes):
        raise ValueError("synthetic predictions do not map one-to-one to sealed shutters")
    selected = tuple(range(len(predictions))) if exposure_indices is None else exposure_indices
    available = selected if available_exposure_indices is None else available_exposure_indices
    if not set(selected).issubset(available):
        raise ValueError("searched shutters must be included in the already-open exposure set")
    if reused_differences is None:
        diff, supported = _leave_one_out(night, available)
    else:
        diff, supported = reused_differences
        if (
            diff.shape != night.images.shape
            or supported.shape != night.masks.shape
            or supported.dtype != np.bool_
            or not np.all(np.isfinite(diff))
        ):
            raise ValueError("reused leave-one-out difference maps are malformed")
    all_peaks: list[tuple[Peak, ...]] = []
    maxima = []
    overflow_exposures = []
    for frame in selected:
        peaks, maximum_count, overflow = _find_peaks(diff[frame], supported[frame])
        all_peaks.append(peaks)
        maxima.append(maximum_count)
        if overflow:
            overflow_exposures.append(frame)
    static_raw = _snr_at(night.images[0], night.static_positions_xy[0], raw=True)
    static_diff = _snr_at(diff[0], night.static_positions_xy[0], raw=False)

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
        if not (0 <= px < night.images.shape[2] and 0 <= py < night.images.shape[1]) or (
            supported is not None and not supported[frame, py, px]
        ):
            censored.append(frame)
        peaks = selected_peak_maps[frame]
        for hypothesis_id, dx_arcsec, dy_arcsec in hypothesis_offsets_arcsec:
            hypotheses_evaluated += max(1, len(peaks))
            cx, cy = _prediction_pixel(
                night.wcs, pred.x_arcsec + dx_arcsec, pred.y_arcsec + dy_arcsec
            )
            radius = max(0.5, 3.0 * pred.sigma_arcsec / night.pixel_scale_arcsec)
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
        # One coherent hypothesis is one link. A link needs at least two
        # distinct shutters spanning >= 15 minutes (a minimum, not a maximum);
        # every compatible shutter of that hypothesis is retained, in sealed
        # shutter order, with at most one peak per shutter.
        by_frame = {frame: peak for frame, peak in matches}
        distinct = sorted(by_frame)
        spans_fifteen = any(
            abs(night.times_minutes[first] - night.times_minutes[second]) >= 15.0
            for first, second in itertools.combinations(distinct, 2)
        )
        if spans_fifteen:
            chosen = [(frame, by_frame[frame]) for frame in distinct]
            links.append(
                {
                    "hypothesis_id": hypothesis_id,
                    "member_frames": [frame for frame, _ in chosen],
                    "member_shutter_ids": [f"{night.date}-{frame:02d}" for frame, _ in chosen],
                    "times_minutes": [night.times_minutes[frame] for frame, _ in chosen],
                    "minimum_span_minutes": max(night.times_minutes[frame] for frame, _ in chosen)
                    - min(night.times_minutes[frame] for frame, _ in chosen),
                    "minimum_snr": min(peak.snr for _, peak in chosen),
                    **(
                        {
                            "member_peak_xy": [(float(p.x), float(p.y)) for _, p in chosen],
                            "member_peak_snr": [float(p.snr) for _, p in chosen],
                        }
                        if record_member_peaks
                        else {}
                    ),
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


def _stage2_translated_nulls(
    night: SyntheticNight,
) -> tuple[list[dict[str, Any]], int, int]:
    target = _prediction_corridor(night.predictions)
    footprint = _wcs_footprint(night.wcs, tuple(map(int, night.images.shape[1:])))
    # The translated mapping is qualified against the SAME per-exposure support object the target
    # search carries (pixel-derived for full products); the grid footprint is only the fallback
    # for legacy slots that carry no explicit support.
    offsets = translated_feasible_offsets(
        target,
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
        result = run_night_search(night, shifted, reused_differences=base_differences)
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


def _geometry_failure_fixture(quadrant_geometry: dict[str, Any] | None = None) -> dict[str, Any]:
    quadrant_geometry = quadrant_geometry or {
        "footprint_width_deg_min_max": [0.897, 0.897],
        "footprint_height_deg_min_max": [0.899, 0.899],
    }
    width_values = quadrant_geometry.get("footprint_width_deg_min_max", [])
    height_values = quadrant_geometry.get("footprint_height_deg_min_max", [])
    if len(width_values) != 2 or len(height_values) != 2:
        raise ValueError("header-only quadrant geometry summary is malformed")
    width = sum(map(float, width_values)) / 2.0
    height = sum(map(float, height_values)) / 2.0
    half_width, half_height = width / 2.0, height / 2.0
    corridor = Rect(-1.0, 1.0, -1.0, 1.0)
    alternatives = (
        FootprintAlternative(
            "s0",
            "left-quadrant",
            0,
            101,
            1,
            Rect(-half_width - 0.55, half_width - 0.55, -half_height, half_height),
        ),
        FootprintAlternative(
            "s1",
            "right-quadrant",
            20,
            102,
            2,
            Rect(-half_width + 0.55, half_width + 0.55, -half_height, half_height),
        ),
        FootprintAlternative(
            "s2",
            "upper-quadrant",
            40,
            103,
            3,
            Rect(-half_width, half_width, -half_height + 0.568, half_height + 0.568),
        ),
        FootprintAlternative(
            "s3",
            "lower-quadrant",
            60,
            104,
            4,
            Rect(-half_width, half_width, -half_height - 0.568, half_height - 0.568),
        ),
    )
    selected = find_joint_four_shutter_core(alternatives, corridor)
    return {
        "status": "blocked_before_acquisition" if selected is None else "unexpected_core",
        "common_support_core_found": selected is not None,
        "geometry_basis": "representative retained quadrant dimensions; synthetic relative tile centers",
        "spatially_consistent_real_mosaic_demonstrated": False,
        "representative_quadrant_width_deg": width,
        "representative_quadrant_height_deg": height,
        "product_acquisitions": 0,
        "reference_queries": 0,
    }


def run_package0_feasibility_suite(
    *, quadrant_geometry: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Run the detector-scale WCS mosaic and complete sequential offline fixture."""

    # Keep the previously reviewed geometry counterexample available to callers,
    # but the gate itself is the full independent-product pixel fixture.
    from indoria.phase06.mosaic_fixture import run_full_sequential_feasibility

    report = run_full_sequential_feasibility()
    if quadrant_geometry is not None:
        report["retained_geometry_metadata_summary"] = quadrant_geometry
    report["schema_name"] = "phase06_package0_feasibility_suite"
    report["schema_version"] = 3
    report["demonstrated_checks"] = [
        "detector-scale independent product WCS footprints with local pixel-backed cutouts",
        "joint first-24 metadata product selection with edge erosion, four-shutter cores, best-eight retention, greedy expansion and local four-frame support",
        "two-degree metadata envelope with locally supported mixed field/quadrant mosaic and unsupported regions left uncovered",
        "per-product propagated Gaia covariance affine fit, spatial sampling and independent holdout gates",
        "Stage-I all-night linkage, first-qualifying-night and K=2 selection before transition",
        "full time-permutation fallback controls rerunning all-night peak/link selection",
        "approved heliocentric physical refit on measured-only inputs: original-arc range/range-rate ensemble at n=128 and n=256, six-parameter Stage-I refit of every retained seed, mode-preserving sealed Stage-II prediction; the legacy tangent-plane fit is diagnostic only",
        "physical-path blockers reported as structured evidence (Stage-I control feasibility and the two-degree envelope cap) rather than relaxed gates",
        "leave-one-out static subtraction, translated controls, mask holes, caps, and negative sequential variants",
        "complete chronology ledger and premature held-back access rejection",
    ]
    report["not_demonstrated"] = (
        [] if report["status"] == "PASS" else list(report.get("full_gate_blockers", []))
    )
    return report
