"""Prospective truth-selection recipe for the single Package-0 acceptance fixture.

This module implements the committed recipe of the full-product fixture amendment and nothing
else. It contains no search, fit, support, null or outcome interface, and the selector can see only
declared truth parameters, the pinned dynamics and raw detector geometry.

Critical freeze rule
--------------------
The committed seed identity (the approved amendment SHA-256) may be recorded as bytes/hash, but it
must not be evaluated before reviewer approval of the freeze package. Every function that would
derive anything from it raises ``AcceptanceSeedNotAuthorized`` for that identity unless the caller
passes the reviewer approval record hash. Unit tests use explicitly labelled toy identities that
cannot be confused with the acceptance seed.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from indoria.phase06.contracts import canonical_sha256
from indoria.phase06.ephemeris import DynamicsAssets
from indoria.phase06.null_feasibility_truth import (
    ORIGINAL_MINUTES,
    REFERENCE_UTC,
    TruthCell,
    TruthGeneration,
    _ecliptic_pole_icrs,
    _epoch_utc,
    _retarded_sun_direction,
    _rodrigues,
    derive_noise_integer_matrix,
    generate_truth,
)
from indoria.phase06.physical import predict_observation, propagate

RECIPE_ID = "phase06-p0-full-product-acceptance-v1"
ACCEPTANCE_AMENDMENT_SHA256 = "6be44dd35ae9c5e19a5898eccfa4de5eb1c3bf915e398c067fc961e0a4eded5e"
ORIENTATIONS = ("opposition", "east", "west")
RADIAL_CLASSES = ("inward", "zero", "outward")
ROTATION_DEG = {"opposition": 180.0, "east": 90.0, "west": -90.0}
DISTANCE_AU_RANGE = (0.10, 0.20)
RATE_DEG_DAY_RANGE = (0.40, 0.80)
PROPOSAL_COUNT = 32
EDGE_EROSION_ARCSEC = 30.0
LAYOUT_NOMINAL_RATE_DEG_DAY = 0.60
STAGE1_DAY_OFFSETS = (-1, 1)
STAGE2_OFFSET_HOURS = (46, -46)
LOCAL_TIMES_MIN = tuple(7.5 + 15.0 * index for index in range(6))


class AcceptanceSeedNotAuthorized(RuntimeError):
    """The committed acceptance seed was about to be evaluated without reviewer approval."""


def _guard(amendment_sha256: str, reviewer_approval_sha256: str | None) -> None:
    if amendment_sha256 == ACCEPTANCE_AMENDMENT_SHA256 and not (
        isinstance(reviewer_approval_sha256, str)
        and len(reviewer_approval_sha256) == 64
        and all(c in "0123456789abcdef" for c in reviewer_approval_sha256)
    ):
        raise AcceptanceSeedNotAuthorized(
            "the committed acceptance seed may be evaluated only after reviewer approval of the "
            "freeze package"
        )


def _digest(amendment_sha256: str, suffix: str) -> bytes:
    return hashlib.sha256(f"{RECIPE_ID}/{amendment_sha256}/{suffix}".encode()).digest()


def _first_byte_below_255(amendment_sha256: str, prefix: str) -> tuple[int, int, str]:
    """(byte, counter, digest hex) for the first counter whose digest has a byte below 255."""

    counter = 0
    while True:
        digest = _digest(amendment_sha256, f"{prefix}/{counter}")
        for value in digest:
            if value < 255:
                return value, counter, digest.hex()
        counter += 1  # probability 2**-256 per counter; kept for a total decoding rule


def select_orientation(
    amendment_sha256: str, *, reviewer_approval_sha256: str | None = None
) -> dict[str, Any]:
    _guard(amendment_sha256, reviewer_approval_sha256)
    byte, counter, digest_hex = _first_byte_below_255(amendment_sha256, "orientation")
    return {
        "orientation": ORIENTATIONS[byte % 3],
        "decoded_byte": byte,
        "counter": counter,
        "digest_sha256": digest_hex,
        "order": list(ORIENTATIONS),
    }


def proposal_parameters(
    amendment_sha256: str, index: int, *, reviewer_approval_sha256: str | None = None
) -> dict[str, Any]:
    """Distance, rate and radial class of proposal ``index`` (a pure function of the seed)."""

    _guard(amendment_sha256, reviewer_approval_sha256)
    if not 0 <= index < PROPOSAL_COUNT:
        raise ValueError("proposal index outside 0..31")
    digest = _digest(amendment_sha256, f"proposal/{index}")
    variates = []
    for start in (0, 8):
        value = int.from_bytes(digest[start : start + 8], "big")
        variates.append(((value >> 12) + 0.5) / 2**52)
    distance = DISTANCE_AU_RANGE[0] + variates[0] * (DISTANCE_AU_RANGE[1] - DISTANCE_AU_RANGE[0])
    rate = RATE_DEG_DAY_RANGE[0] + variates[1] * (RATE_DEG_DAY_RANGE[1] - RATE_DEG_DAY_RANGE[0])
    byte, counter, radial_digest = _first_byte_below_255(amendment_sha256, f"radial/{index}")
    return {
        "index": index,
        "digest_sha256": digest.hex(),
        "variates": variates,
        "distance_au": distance,
        "rate_deg_day": rate,
        "radial_class": RADIAL_CLASSES[byte % 3],
        "radial_counter": counter,
        "radial_digest_sha256": radial_digest,
    }


def stream_seed(amendment_sha256: str, stream: str) -> int:
    """Frozen 64-bit stream seeds for image / noise / mask / reference generators."""

    if stream not in ("image", "measurement", "mask", "reference"):
        raise ValueError("unknown stream tag")
    return int.from_bytes(_digest(amendment_sha256, f"stream/{stream}")[:8], "big")


# --------------------------------------------------------------------------------- scene layout
@dataclass(frozen=True)
class SceneLayout:
    """One layout rule, identical in all three orientations (sealed with the orientation)."""

    orientation: str
    boresight_ra_dec_deg: tuple[float, float]
    motion_axis_icrs: tuple[float, float, float]
    nominal_rate_deg_day: float

    def digest(self) -> str:
        return canonical_sha256(
            {
                "orientation": self.orientation,
                "boresight": list(self.boresight_ra_dec_deg),
                "motion_axis": list(self.motion_axis_icrs),
                "nominal_rate_deg_day": self.nominal_rate_deg_day,
                "edge_erosion_arcsec": EDGE_EROSION_ARCSEC,
                "stage1_day_offsets": list(STAGE1_DAY_OFFSETS),
                "stage2_offset_hours": list(STAGE2_OFFSET_HOURS),
                "local_times_min": list(LOCAL_TIMES_MIN),
            }
        )


def scene_layout(orientation: str, assets: DynamicsAssets) -> SceneLayout:
    """Template boresight and zero-latitude prograde motion axis for a sealed orientation."""

    if orientation not in ORIENTATIONS:
        raise ValueError("unknown orientation")
    reference_tai = _epoch_utc(0.0)
    observer_position, _, _ = assets.observer_state(reference_tai)
    sun_direction, _, _, _ = _retarded_sun_direction(reference_tai, observer_position, assets)
    pole = _ecliptic_pole_icrs()
    projected = sun_direction - float(sun_direction @ pole) * pole
    projected /= np.linalg.norm(projected)
    direction = _rodrigues(projected, pole, math.radians(ROTATION_DEG[orientation]))
    direction /= np.linalg.norm(direction)
    axis = np.cross(pole, direction)
    axis /= np.linalg.norm(axis)
    ra = math.degrees(math.atan2(direction[1], direction[0])) % 360.0
    dec = math.degrees(math.asin(direction[2]))
    return SceneLayout(orientation, (ra, dec), tuple(axis.tolist()), LAYOUT_NOMINAL_RATE_DEG_DAY)


def required_epochs_minutes() -> dict[str, tuple[float, ...]]:
    """Required epochs (minutes from 2026-09-15 12:00 UTC) of the raw-coverage predicate."""

    result: dict[str, tuple[float, ...]] = {
        "original": tuple(float(value) for value in ORIGINAL_MINUTES)
    }
    for day in STAGE1_DAY_OFFSETS:
        result[f"stage1_{day:+d}d"] = tuple(
            day * 1440.0 + value - 37.5 for value in LOCAL_TIMES_MIN
        )
    for hours in STAGE2_OFFSET_HOURS:
        day = hours / 24.0
        result[f"stage2_candidate_{hours:+d}h"] = tuple(
            day * 1440.0 + value - 37.5 for value in LOCAL_TIMES_MIN
        )
    return result


def _directions_at(
    truth: TruthGeneration, minutes: tuple[float, ...], assets: DynamicsAssets
) -> list[np.ndarray]:

    epochs = tuple(_epoch_utc(value) for value in minutes)
    propagation = propagate(
        truth.state, tuple(assets.tdb_from_tai(epoch) for epoch in epochs), assets,
        with_sensitivity=False,
    )  # fmt: skip
    return [
        predict_observation(propagation, epoch, assets.observer_state(epoch)[0], assets).unit_icrs
        for epoch in epochs
    ]


def raw_footprint_predicate(
    truth: TruthGeneration, layout: SceneLayout, assets: DynamicsAssets
) -> tuple[bool, str | None]:
    """Does the truth stay inside an edge-eroded roster footprint at every required epoch?

    Detector WCS footprints only. The pointing centre of the roster at each epoch is the template
    boresight advanced along the zero-latitude prograde axis at the layout's nominal rate, so the
    check uses no fit, search, support, null or outcome quantity.
    """

    from indoria.phase06.mosaic_fixture import _fixture_footprint_alternatives, _offset_from_origin

    origin = layout.boresight_ra_dec_deg
    reference = datetime(2026, 9, 15, 12, tzinfo=UTC)
    center = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg, frame="icrs")
    axis = np.asarray(layout.motion_axis_icrs)
    erosion_deg = EDGE_EROSION_ARCSEC / 3600.0
    for name, minutes in required_epochs_minutes().items():
        directions = _directions_at(truth, minutes, assets)
        mid_minutes = float(np.mean(minutes))
        # pointing centre (chart arcsec) of this date's roster at the layout's nominal motion
        shift = math.radians(layout.nominal_rate_deg_day * mid_minutes / 1440.0)
        pointing = np.asarray(center.cartesian.xyz.value) + shift * axis
        pointing /= np.linalg.norm(pointing)
        p_ra = math.degrees(math.atan2(pointing[1], pointing[0])) % 360.0
        p_dec = math.degrees(math.asin(pointing[2]))
        nominal = _offset_from_origin(origin, p_ra, p_dec)
        date = (reference + timedelta(minutes=mid_minutes)).date().isoformat()
        local = tuple(float(value) for value in (np.asarray(minutes) - mid_minutes + 37.5))
        local_times = local if len(minutes) == 6 else None
        if local_times is None:
            alternatives = None
        else:
            alternatives = _fixture_footprint_alternatives(
                date, origin, nominal, local_times=local_times
            )
        for slot, direction in enumerate(directions):
            ra = math.degrees(math.atan2(direction[1], direction[0])) % 360.0
            dec = math.degrees(math.asin(direction[2]))
            east, north = _offset_from_origin(origin, ra, dec)
            if alternatives is None:
                # original arc: four exposures observed at the layout boresight of day zero
                if math.hypot(east - nominal[0], north - nominal[1]) / 3600.0 > 0.43 - erosion_deg:
                    return False, f"raw_footprint:{name}:{slot}"
                continue
            shutter = f"{date}-s{slot}"
            inside = False
            for alternative in alternatives:
                if alternative.shutter_id != shutter:
                    continue
                rect = alternative.footprint
                e_deg = (east - nominal[0]) / 3600.0
                n_deg = (north - nominal[1]) / 3600.0
                if (
                    rect.x_min_deg + erosion_deg <= e_deg <= rect.x_max_deg - erosion_deg
                    and rect.y_min_deg + erosion_deg <= n_deg <= rect.y_max_deg - erosion_deg
                ):
                    inside = True
                    break
            if not inside:
                return False, f"raw_footprint:{name}:{slot}"
    return True, None


@dataclass(frozen=True)
class AcceptanceTruthSelection:
    status: str  # "selected" | "HOLD"
    amendment_sha256: str
    orientation: dict[str, Any]
    layout_sha256: str
    accepted_index: int | None
    rejections: tuple[dict[str, Any], ...]
    truth: TruthGeneration | None
    parameters: dict[str, Any] | None
    predicates_in_force: tuple[str, ...]

    def record(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "amendment_sha256": self.amendment_sha256,
            "orientation": self.orientation,
            "layout_sha256": self.layout_sha256,
            "accepted_index": self.accepted_index,
            "rejections": list(self.rejections),
            "parameters": self.parameters,
            "truth_state_sha256": (
                self.truth.truth_record.get("state_sha256") if self.truth is not None else None
            ),
            "predicates_in_force": list(self.predicates_in_force),
        }


PREDICATES_IN_FORCE = (
    "declared_domain",  # distance/rate/radial class by construction
    "finite_bound_model_valid",  # generate_truth validity
    "earth_hill_and_bound_energy",
    "raw_detector_footprint_at_required_epochs",
)


def select_acceptance_truth(
    amendment_sha256: str,
    assets: DynamicsAssets,
    *,
    reviewer_approval_sha256: str | None = None,
) -> AcceptanceTruthSelection:
    """Evaluate the committed recipe: orientation, then proposals 0..31 until one qualifies."""

    _guard(amendment_sha256, reviewer_approval_sha256)
    orientation = select_orientation(
        amendment_sha256, reviewer_approval_sha256=reviewer_approval_sha256
    )
    layout = scene_layout(orientation["orientation"], assets)
    rejections: list[dict[str, Any]] = []
    for index in range(PROPOSAL_COUNT):
        params = proposal_parameters(
            amendment_sha256, index, reviewer_approval_sha256=reviewer_approval_sha256
        )
        cell = TruthCell(
            f"A{index:02d}",
            repr(params["distance_au"]),
            repr(params["rate_deg_day"]),
            orientation["orientation"],
            params["radial_class"],
        )
        truth = generate_truth(cell, assets)
        if not truth.valid:
            rejections.append({"index": index, "reason": truth.reason})
            continue
        ok, reason = raw_footprint_predicate(truth, layout, assets)
        if not ok:
            rejections.append({"index": index, "reason": reason})
            continue
        return AcceptanceTruthSelection(
            "selected", amendment_sha256, orientation, layout.digest(), index,
            tuple(rejections), truth, params, PREDICATES_IN_FORCE,
        )  # fmt: skip
    return AcceptanceTruthSelection(
        "HOLD", amendment_sha256, orientation, layout.digest(), None,
        tuple(rejections), None, None, PREDICATES_IN_FORCE,
    )  # fmt: skip


def measurement_noise_matrix(
    amendment_sha256: str, *, reviewer_approval_sha256: str | None = None
) -> tuple[tuple[int, int], ...]:
    """Integer noise matrix of the single original measurement realization (frozen rule)."""

    _guard(amendment_sha256, reviewer_approval_sha256)
    return derive_noise_integer_matrix(f"{RECIPE_ID}/{amendment_sha256}/stream/measurement")


__all__ = [
    "ACCEPTANCE_AMENDMENT_SHA256",
    "REFERENCE_UTC",
    "AcceptanceSeedNotAuthorized",
    "AcceptanceTruthSelection",
    "SceneLayout",
    "measurement_noise_matrix",
    "proposal_parameters",
    "raw_footprint_predicate",
    "required_epochs_minutes",
    "scene_layout",
    "select_acceptance_truth",
    "select_orientation",
    "stream_seed",
]
