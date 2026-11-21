"""Prediction-envelope semantics (implementation specification §5 and PlanDoc §6.1).

This module turns per-mode nonlinear sigma-point prediction samples
(:class:`~indoria.phase06.physical.PredictionEnvelopeWork`) into certified, outward-bounded
spherical envelopes. It never shrinks the linear contribution, never substitutes a best orbit and
never promotes an uncertified block: a block that cannot be certified is ``insufficient`` and a
required rectangle wider or higher than the approved 2 degrees is ``unavailable``.

Semantics implemented here:

* certified between-sample containment (``interval_angular_rate_bound``): a verified bound on the
  angular rate of every trajectory in the checked set over an hourly interval, from the force model's
  own acceleration bound and certified distance lower bounds (no finite point cloud argument);
* outward, wrap-safe spherical bounding (``bound_caps``) and per-mode unions (``mode_block_envelope``);
* grid-discreteness contribution (``grid_discreteness_margin``) and the coarse/fine comparison
  (``coarse_fine_comparison``) with ``|A_c - A_f| / max(A_c, A_f) <= 10%``;
* cross-mode union (``union_modes``) and the original-versus-Stage-II comparison
  (``compare_original_to_stage2``);
* nonlinear sigma containment with recorded edge occupancy (carried on each sample).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from indoria.phase06.ephemeris import C_KM_S

ARCSEC_RAD = math.pi / (180.0 * 3600.0)
MAXIMUM_ENVELOPE_WIDTH_RAD = math.radians(2.0)
NUMERICAL_TOLERANCE_RAD = 0.01 * ARCSEC_RAD
COARSE_FINE_AREA_LIMIT = 0.10
BODY_SPEED_CAP_KM_S = 70.0
OBSERVER_SPEED_MARGIN_KM_S = 0.5
SPEED_CHANGE_CAP_KM_S = 100.0
SET_EXTENT_FACTOR = math.sqrt(6.0)  # box/ellipsoid extent over the 6 sigma-point columns


@dataclass(frozen=True)
class Rectangle:
    """Outward spherical rectangle; RA is stored relative to ``ra_reference_rad``."""

    ra_reference_rad: float
    ra_offset_min_rad: float
    ra_offset_max_rad: float
    dec_min_rad: float
    dec_max_rad: float

    @property
    def ra_width_rad(self) -> float:
        return self.ra_offset_max_rad - self.ra_offset_min_rad

    @property
    def height_rad(self) -> float:
        return self.dec_max_rad - self.dec_min_rad

    @property
    def sky_width_rad(self) -> float:
        # The rectangle is widest (on the sky) at the latitude nearest the equator.
        if self.dec_min_rad <= 0.0 <= self.dec_max_rad:
            factor = 1.0
        else:
            factor = math.cos(min(abs(self.dec_min_rad), abs(self.dec_max_rad)))
        return self.ra_width_rad * factor

    @property
    def area_sr(self) -> float:
        return self.ra_width_rad * (math.sin(self.dec_max_rad) - math.sin(self.dec_min_rad))


@dataclass(frozen=True)
class BlockEnvelope:
    status: str  # certified | insufficient | unavailable
    rectangle: Rectangle | None
    reasons: tuple[str, ...] = ()
    maximum_between_sample_margin_rad: float = 0.0
    edge_occupancy: float = 0.0
    sample_count: int = 0
    linear_contribution_rad: float = 0.0

    @property
    def area_sr(self) -> float | None:
        return None if self.rectangle is None else self.rectangle.area_sr


def _wrap(angle: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi


def angular_separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Haversine separation, stable at small angles and across the RA wrap."""
    d_dec = dec2 - dec1
    d_ra = float(_wrap(ra2 - ra1))
    a = math.sin(d_dec / 2.0) ** 2 + math.cos(dec1) * math.cos(dec2) * math.sin(d_ra / 2.0) ** 2
    return 2.0 * math.asin(min(1.0, math.sqrt(max(a, 0.0))))


_FULL_TURN_ARCSEC = 360.0 * 3600.0
_HALF_TURN_ARCSEC = 180.0 * 3600.0


def chart_displacement_arcsec(first, second) -> float:
    """Wrap-safe chart displacement (arcsec) between two spherical-offset chart points.

    Points are ``(east, north)`` spherical-offset longitude/latitude in arcsec. The east
    coordinate lives on a branch, so a plain coordinate subtraction can contribute close to a
    full turn for two angularly adjacent points on opposite sides of the branch cut. The east
    difference is reduced to its shortest representative in ``[-180, 180]`` degrees before the
    Euclidean chart norm is taken, so the result is independent of adding or subtracting a full
    turn to either point. For ordinary geometry (``|d_east| <= 180`` degrees) it is bit-identical
    to the plain coordinate difference. Non-finite data and latitudes beyond +-90 degrees are not
    chart points and fail closed (``inf``). No latitude or separation threshold is introduced.
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.shape != (2,) or b.shape != (2,) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return math.inf
    if max(abs(float(a[1])), abs(float(b[1]))) > 90.0 * 3600.0:
        return math.inf
    d_east = float(b[0] - a[0])
    if abs(d_east) > _HALF_TURN_ARCSEC:
        d_east -= _FULL_TURN_ARCSEC * math.floor(d_east / _FULL_TURN_ARCSEC + 0.5)
    return float(np.linalg.norm(np.asarray([d_east, b[1] - a[1]])))


def unwrap_chart_branch(east_arcsec: np.ndarray) -> np.ndarray:
    """Place chart east coordinates on one canonical continuous branch (smallest enclosing arc).

    Every coordinate is first reduced to ``[-180, 180)`` degrees (values already there are
    returned bit-identically), then the circle is cut at its largest empty gap so the family
    occupies the smallest arc that contains it. The result is invariant to adding or subtracting
    full turns to any input and is the identity for a family that does not straddle the cut. A
    family straddling the cut is returned continuous (some values above 180 degrees). Non-finite
    entries are left unchanged and ignored when locating the gap.
    """
    values = np.asarray(east_arcsec, dtype=np.float64)
    finite = np.isfinite(values)
    reduced = values.copy()
    turns = np.floor((values[finite] + _HALF_TURN_ARCSEC) / _FULL_TURN_ARCSEC)
    reduced[finite] = values[finite] - _FULL_TURN_ARCSEC * turns
    if finite.sum() < 2:
        return reduced
    ordered = np.sort(reduced[finite])
    gaps = np.diff(ordered)
    wrap_gap = ordered[0] + _FULL_TURN_ARCSEC - ordered[-1]
    if gaps.size == 0 or wrap_gap >= gaps.max():
        return reduced  # ordinary: the existing branch already cuts at the largest gap
    cut_after = ordered[int(np.argmax(gaps))]
    out = reduced.copy()
    shift = finite & (reduced <= cut_after)
    out[shift] += _FULL_TURN_ARCSEC
    return out


def bound_caps(
    ra: np.ndarray, dec: np.ndarray, radius: np.ndarray
) -> tuple[Rectangle | None, str | None]:
    """Smallest outward wrap-safe spherical rectangle enclosing every cap.

    Returns ``(None, reason)`` if a cap reaches a pole, a radius is invalid, or the union spans
    half the circle in RA (the rectangle would no longer be a certified bound).
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    if (
        ra.ndim != 1
        or ra.size == 0
        or ra.shape != dec.shape
        or ra.shape != radius.shape
        or not (np.isfinite(ra).all() and np.isfinite(dec).all() and np.isfinite(radius).all())
        or np.any(radius < 0.0)
    ):
        return None, "envelope_cap_input_invalid"
    if np.any(np.abs(dec) + radius >= math.pi / 2.0):
        return None, "envelope_cap_reaches_pole"
    reference = math.atan2(float(np.mean(np.sin(ra))), float(np.mean(np.cos(ra))))
    half_width = np.arcsin(np.sin(radius) / np.cos(dec))
    if not np.isfinite(half_width).all():
        return None, "envelope_cap_reaches_pole"
    offsets = _wrap(ra - reference)
    low = float(np.min(offsets - half_width))
    high = float(np.max(offsets + half_width))
    if high - low >= math.pi:
        return None, "envelope_right_ascension_span_not_certifiable"
    return (
        Rectangle(
            reference,
            low,
            high,
            float(np.min(dec - radius)),
            float(np.max(dec + radius)),
        ),
        None,
    )


def union_rectangles(rectangles: list[Rectangle]) -> tuple[Rectangle | None, str | None]:
    """Outward union of rectangles (wrap-safe), never smaller than any member."""
    if not rectangles:
        return None, "envelope_union_empty"
    reference = math.atan2(
        float(np.mean([math.sin(r.ra_reference_rad) for r in rectangles])),
        float(np.mean([math.cos(r.ra_reference_rad) for r in rectangles])),
    )
    lows, highs = [], []
    for rectangle in rectangles:
        shift = float(_wrap(rectangle.ra_reference_rad - reference))
        lows.append(rectangle.ra_offset_min_rad + shift)
        highs.append(rectangle.ra_offset_max_rad + shift)
    low, high = min(lows), max(highs)
    if high - low >= math.pi:
        return None, "envelope_right_ascension_span_not_certifiable"
    return (
        Rectangle(
            reference,
            low,
            high,
            min(r.dec_min_rad for r in rectangles),
            max(r.dec_max_rad for r in rectangles),
        ),
        None,
    )


def interval_angular_rate_bound(
    first,
    second,
    interval_seconds: float,
    gm_km3_s2: np.ndarray,
) -> tuple[float | None, str | None]:
    """Certified upper bound on |d direction/dt| over [t_i, t_i+1] for the checked trajectory set.

    ``first``/``second`` are :class:`PredictionEnvelopeSample` objects carrying, for the central
    mode and the twelve sigma trajectories, the speed, topocentric range, offset from the central
    trajectory and distances to the ten force bodies at the retarded emission epochs. The chain is:

    * every trajectory of the continuous 3-sigma set lies within ``sqrt(6)`` times the largest
      sampled sigma offset of the central trajectory (position and velocity);
    * body distances over the interval are bounded below using speed caps, then the force-model
      acceleration bound ``sum GM / d_min^2`` bounds the speed change, which is verified not to
      exceed the cap that the distance bound assumed;
    * the topocentric range is bounded below with the resulting speed bound, and the retarded
      time derivative factor ``(1 + V_obs/c)/(1 - V/c)`` multiplies the object speed.

    Any non-positive distance bound, non-finite datum or violated cap makes the interval
    uncertifiable (``None``), never a guess.
    """
    h = float(interval_seconds)
    if not math.isfinite(h) or h <= 0.0:
        return None, "interval_duration_invalid"
    try:
        speed = np.concatenate([first.trajectory_speed_km_s, second.trajectory_speed_km_s])
        ranges = np.concatenate([first.trajectory_range_km, second.trajectory_range_km])
        position_offset = np.concatenate(
            [first.trajectory_position_offset_km, second.trajectory_position_offset_km]
        )
        velocity_offset = np.concatenate(
            [first.trajectory_velocity_offset_km_s, second.trajectory_velocity_offset_km_s]
        )
        body_distance = np.vstack(
            [first.trajectory_body_distance_km, second.trajectory_body_distance_km]
        )
    except (TypeError, ValueError):
        return None, "trajectory_data_missing"
    if (
        speed.size == 0
        or not all(np.isfinite(a).all() for a in (speed, ranges, position_offset, velocity_offset))
        or not np.isfinite(body_distance).all()
        or body_distance.shape[1] != len(gm_km3_s2)
    ):
        return None, "trajectory_data_invalid"
    set_position = SET_EXTENT_FACTOR * float(position_offset.max())
    set_velocity = SET_EXTENT_FACTOR * float(velocity_offset.max())
    central_speed = float(max(first.trajectory_speed_km_s[0], second.trajectory_speed_km_s[0]))
    speed_set = central_speed + set_velocity
    observer_speed = max(first.observer_speed_km_s, second.observer_speed_km_s)
    observer_speed += OBSERVER_SPEED_MARGIN_KM_S
    assumed_speed = speed_set + SPEED_CHANGE_CAP_KM_S
    drift = (assumed_speed + BODY_SPEED_CAP_KM_S) * h
    distance_floor = body_distance.min(axis=0) - set_position - drift
    if np.any(distance_floor <= 0.0):
        return None, "force_body_distance_not_certifiable"
    acceleration = float(np.sum(np.asarray(gm_km3_s2) / distance_floor**2))
    speed_change = acceleration * h
    if speed_change > SPEED_CHANGE_CAP_KM_S:
        return None, "speed_change_cap_exceeded"
    speed_max = speed_set + speed_change
    if speed_max >= 0.5 * C_KM_S:
        return None, "speed_not_certifiable"
    range_floor = float(ranges.min()) - set_position - (speed_max + observer_speed) * h / 2.0
    if range_floor <= 0.0:
        return None, "topocentric_range_not_certifiable"
    kappa = (1.0 + observer_speed / C_KM_S) / (1.0 - speed_max / C_KM_S)
    return (speed_max * kappa + observer_speed) / range_floor, None


def block_caps(
    work,
    gm_km3_s2: np.ndarray,
    interval_seconds: float,
    first_index: int,
    last_index: int,
    *,
    grid_margin_rad: float = 0.0,
) -> dict:
    """Per-sample outward cap parameters for samples ``first_index..last_index`` inclusive.

    The cap at sample ``k`` has radius ``3*sqrt(lambda_max(Sigma_k))`` (the covariance already
    carries the nonlinear outward scale, so the linear contribution is never shrunk), plus the
    certified between-sample margin of the adjacent intervals, the grid-discreteness margin and the
    numerical tolerance. ``reasons`` is non-empty when any ingredient is uncertifiable.
    """
    samples = work.samples[first_index : last_index + 1]
    reasons: list[str] = []
    if len(samples) < 1:
        return {"samples": samples, "reasons": ["block_has_no_samples"]}
    if work.status not in (
        "linear_ellipse_contains_sigma_points",
        "nonlinear_sigma_points_require_outward_expansion",
    ):
        reasons.append("sigma_point_status_unknown")
    ra = np.asarray([s.center_ra_rad for s in samples], dtype=np.float64)
    dec = np.asarray([s.center_dec_rad for s in samples], dtype=np.float64)
    radius = np.empty(len(samples), dtype=np.float64)
    for index, sample in enumerate(samples):
        covariance = np.asarray(sample.covariance_east_north_rad2, dtype=np.float64)
        if covariance.shape != (2, 2) or not np.isfinite(covariance).all():
            reasons.append("sample_covariance_invalid")
            radius[index] = math.nan
            continue
        eigen = float(np.linalg.eigvalsh((covariance + covariance.T) / 2.0)[-1])
        radius[index] = 3.0 * math.sqrt(max(eigen, 0.0))
    margins = np.zeros(len(samples), dtype=np.float64)
    for position in range(len(samples) - 1):
        rate, reason = interval_angular_rate_bound(
            samples[position], samples[position + 1], interval_seconds, gm_km3_s2
        )
        if rate is None:
            reasons.append(f"between_sample_bound_uncertifiable:{reason}")
            continue
        margin = rate * interval_seconds / 2.0
        margins[position] = max(margins[position], margin)
        margins[position + 1] = max(margins[position + 1], margin)
    return {
        "samples": samples,
        "ra": ra,
        "dec": dec,
        "linear_radius": radius,
        "margins": margins,
        "caps": radius + margins + grid_margin_rad + NUMERICAL_TOLERANCE_RAD,
        "reasons": list(dict.fromkeys(reasons)),
    }


def mode_block_envelope(
    work,
    gm_km3_s2: np.ndarray,
    interval_seconds: float,
    first_index: int,
    last_index: int,
    *,
    grid_margin_rad: float = 0.0,
) -> BlockEnvelope:
    """Certified outward envelope of one mode over a block (see ``block_caps``)."""
    parts = block_caps(
        work,
        gm_km3_s2,
        interval_seconds,
        first_index,
        last_index,
        grid_margin_rad=grid_margin_rad,
    )
    samples = parts["samples"]
    if len(samples) < 1:
        return BlockEnvelope("insufficient", None, ("block_has_no_samples",))
    occupancy = max((s.sigma_point_edge_occupancy for s in samples), default=0.0)
    radius = parts.get("linear_radius")
    linear = float(np.nanmax(radius)) if radius is not None and np.isfinite(radius).any() else 0.0
    if parts["reasons"]:
        return BlockEnvelope(
            "insufficient",
            None,
            tuple(parts["reasons"]),
            edge_occupancy=occupancy,
            sample_count=len(samples),
            linear_contribution_rad=linear,
        )
    rectangle, reason = bound_caps(parts["ra"], parts["dec"], parts["caps"])
    if rectangle is None:
        return BlockEnvelope(
            "insufficient",
            None,
            (str(reason),),
            sample_count=len(samples),
            linear_contribution_rad=linear,
        )
    reasons: list[str] = []
    status = "certified"
    if (
        rectangle.sky_width_rad > MAXIMUM_ENVELOPE_WIDTH_RAD
        or rectangle.height_rad > MAXIMUM_ENVELOPE_WIDTH_RAD
    ):
        status = "unavailable"
        reasons.append("envelope_exceeds_2_degrees")
    return BlockEnvelope(
        status,
        rectangle,
        tuple(reasons),
        maximum_between_sample_margin_rad=float(parts["margins"].max()),
        edge_occupancy=occupancy,
        sample_count=len(samples),
        linear_contribution_rad=linear,
    )


def union_modes(envelopes: list[BlockEnvelope]) -> BlockEnvelope:
    """Cross-mode union. A single non-certified mode makes the union non-certified (never dropped)."""
    if not envelopes:
        return BlockEnvelope("insufficient", None, ("no_modes",))
    reasons = tuple(dict.fromkeys(reason for envelope in envelopes for reason in envelope.reasons))
    if any(envelope.status == "insufficient" for envelope in envelopes):
        return BlockEnvelope(
            "insufficient",
            None,
            reasons or ("a_mode_is_insufficient",),
            edge_occupancy=max(e.edge_occupancy for e in envelopes),
            sample_count=sum(e.sample_count for e in envelopes),
        )
    rectangle, reason = union_rectangles(
        [e.rectangle for e in envelopes if e.rectangle is not None]
    )
    if rectangle is None:
        return BlockEnvelope("insufficient", None, (str(reason),) + reasons)
    status = "certified"
    if any(e.status == "unavailable" for e in envelopes) or (
        rectangle.sky_width_rad > MAXIMUM_ENVELOPE_WIDTH_RAD
        or rectangle.height_rad > MAXIMUM_ENVELOPE_WIDTH_RAD
    ):
        status = "unavailable"
        reasons += ("envelope_exceeds_2_degrees",)
    return BlockEnvelope(
        status,
        rectangle,
        tuple(dict.fromkeys(reasons)),
        maximum_between_sample_margin_rad=max(
            e.maximum_between_sample_margin_rad for e in envelopes
        ),
        edge_occupancy=max(e.edge_occupancy for e in envelopes),
        sample_count=sum(e.sample_count for e in envelopes),
        linear_contribution_rad=max(e.linear_contribution_rad for e in envelopes),
    )


@dataclass(frozen=True)
class GridMargin:
    margin_rad: float
    boundary_uncertainty_unresolved: bool
    boundary_cells: int
    reasons: tuple[str, ...] = ()


def grid_discreteness_margin(
    neighbor_differences_rad: np.ndarray,
    boundary_cells_with_unproven_neighbors: int = 0,
    unsupported_neighbor_count: int = 0,
) -> GridMargin:
    """Conservative contribution of the finite grid.

    ``neighbor_differences_rad`` are angular differences between the predictions of adjacent
    supported cells (ordered along each grid axis). The excursion between two nodes is bounded by
    the largest observed neighbor difference, inflated by the largest observed growth ratio of
    consecutive differences (a curvature allowance). Boundary cells whose missing/unsupported
    neighbor cannot be excluded keep the margin and are reported as unresolved: they are never
    promoted to a nominal supported mode.
    """
    differences = np.asarray(neighbor_differences_rad, dtype=np.float64)
    if differences.size == 0:
        return GridMargin(
            math.inf,
            True,
            boundary_cells_with_unproven_neighbors,
            ("no_adjacent_supported_cells",),
        )
    if not np.isfinite(differences).all() or np.any(differences < 0.0):
        return GridMargin(
            math.inf, True, boundary_cells_with_unproven_neighbors, ("neighbor_difference_invalid",)
        )
    largest = float(differences.max())
    growth = 1.0
    if differences.size > 1:
        previous = differences[:-1]
        following = differences[1:]
        positive = previous > 0.0
        if np.any(positive):
            growth = max(1.0, float(np.max(following[positive] / previous[positive])))
    unresolved = boundary_cells_with_unproven_neighbors > 0 or unsupported_neighbor_count > 0
    reasons = ("boundary_uncertainty_cannot_be_excluded",) if unresolved else ()
    return GridMargin(largest * growth, unresolved, boundary_cells_with_unproven_neighbors, reasons)


def coarse_fine_comparison(
    coarse_area_sr: float | None,
    fine_area_sr: float | None,
    *,
    fine_modes_materially_uncovered: bool = False,
) -> dict:
    """Approved ``|A_c - A_f| / max(A_c, A_f) <= 10%`` rule with empty/nonempty handling."""
    coarse_empty = coarse_area_sr is None or coarse_area_sr == 0.0
    fine_empty = fine_area_sr is None or fine_area_sr == 0.0
    if coarse_empty and fine_empty:
        return {"status": "resolved", "relative_difference": 0.0, "reasons": ()}
    if coarse_empty != fine_empty:
        return {
            "status": "unresolved",
            "relative_difference": None,
            "reasons": ("empty_nonempty_mismatch",),
        }
    difference = abs(coarse_area_sr - fine_area_sr) / max(coarse_area_sr, fine_area_sr)
    reasons = []
    if fine_modes_materially_uncovered:
        reasons.append("fine_modes_materially_uncovered")
    if difference > COARSE_FINE_AREA_LIMIT:
        reasons.append("coarse_fine_area_difference_exceeds_10_percent")
    return {
        "status": "resolved" if not reasons else "unresolved",
        "relative_difference": difference,
        "reasons": tuple(reasons),
    }


def _area_tolerance(rectangle: Rectangle) -> float:
    eps = NUMERICAL_TOLERANCE_RAD
    return (rectangle.ra_width_rad + 2 * eps) * (
        math.sin(min(rectangle.dec_max_rad + eps, math.pi / 2))
        - math.sin(max(rectangle.dec_min_rad - eps, -math.pi / 2))
    ) - rectangle.area_sr


@dataclass(frozen=True)
class NarrowingComparison:
    narrowed: bool
    strictly_smaller_blocks: int
    not_larger_everywhere: bool
    unresolved_blocks: tuple[int, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = ()


def compare_original_to_stage2(
    original: list[BlockEnvelope], stage2: list[BlockEnvelope]
) -> NarrowingComparison:
    """Strictly smaller on at least one block and not larger on every block, beyond the
    numerical uncertainty of the outward rectangles; non-certified blocks stay unresolved."""
    if len(original) != len(stage2) or not original:
        return NarrowingComparison(False, 0, False, (), ("block_sets_differ",))
    smaller = 0
    not_larger = True
    unresolved: list[int] = []
    for index, (first, second) in enumerate(zip(original, stage2, strict=True)):
        if (
            first.status != "certified"
            or second.status != "certified"
            or first.rectangle is None
            or second.rectangle is None
        ):
            unresolved.append(index)
            continue
        tolerance = max(_area_tolerance(first.rectangle), _area_tolerance(second.rectangle))
        if second.rectangle.area_sr > first.rectangle.area_sr + tolerance:
            not_larger = False
        if second.rectangle.area_sr < first.rectangle.area_sr - tolerance:
            smaller += 1
    narrowed = smaller >= 1 and not_larger and not unresolved
    reasons = []
    if unresolved:
        reasons.append("non_certified_blocks_unresolved")
    if not not_larger:
        reasons.append("stage2_larger_on_a_block")
    if smaller == 0:
        reasons.append("no_block_strictly_smaller_beyond_numerical_uncertainty")
    return NarrowingComparison(narrowed, smaller, not_larger, tuple(unresolved), tuple(reasons))
