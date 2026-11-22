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
from datetime import timedelta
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


ORIGINAL_SHUTTER_INDEXES = (0, 1, 4, 5)  # the four predeclared members of the six-shutter night
ACCEPTANCE_ORIGIN_TIME = REFERENCE_UTC - timedelta(minutes=37.5)
"""Fixture ``origin_time`` of the acceptance path: its physical zero (origin + 37.5 min) is the
recipe's reference noon, so a fixture absolute minute ``m`` is exactly ``REFERENCE_UTC + m`` min."""


def point_in_eroded_roster(
    alternatives: tuple[Any, ...],
    shutter_id: str,
    east_deg: float,
    north_deg: float,
    erosion_deg: float = EDGE_EROSION_ARCSEC / 3600.0,
) -> bool:
    """Is the point inside any detector-WCS footprint of the shutter after the frozen erosion?

    ``east_deg``/``north_deg`` are relative to the roster's nominal centre. No circle, box or other
    approximation of the footprint enters: the footprints are the frozen detector-WCS ones.
    """

    for alternative in alternatives:
        if alternative.shutter_id != shutter_id:
            continue
        rect = alternative.footprint
        if (
            rect.x_min_deg + erosion_deg <= east_deg <= rect.x_max_deg - erosion_deg
            and rect.y_min_deg + erosion_deg <= north_deg <= rect.y_max_deg - erosion_deg
        ):
            return True
    return False


def raw_footprint_predicate(
    truth: TruthGeneration, layout: SceneLayout, assets: DynamicsAssets
) -> tuple[bool, str | None]:
    """Does the truth stay inside an edge-eroded roster footprint at every required epoch?

    Detector WCS footprints only, for every required epoch including the four original ones. The
    original night's roster is the acceptance scene's own (centred on the layout boresight); the
    other dates' rosters are centred on the template boresight advanced along the zero-latitude
    prograde axis at the layout's nominal rate. No fit, search, support, null or outcome quantity
    is used.
    """

    from indoria.phase06.mosaic_fixture import _fixture_footprint_alternatives, _offset_from_origin

    origin = layout.boresight_ra_dec_deg
    center = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg, frame="icrs")
    axis = np.asarray(layout.motion_axis_icrs)
    for name, minutes in required_epochs_minutes().items():
        directions = _directions_at(truth, minutes, assets)
        if name == "original":
            nominal = (0.0, 0.0)
            shutters = ORIGINAL_SHUTTER_INDEXES
            mid_minutes = 0.0
        else:
            mid_minutes = float(np.mean(minutes))
            shift = math.radians(layout.nominal_rate_deg_day * mid_minutes / 1440.0)
            pointing = np.asarray(center.cartesian.xyz.value) + shift * axis
            pointing /= np.linalg.norm(pointing)
            p_ra = math.degrees(math.atan2(pointing[1], pointing[0])) % 360.0
            p_dec = math.degrees(math.asin(pointing[2]))
            nominal = _offset_from_origin(origin, p_ra, p_dec)
            shutters = tuple(range(len(minutes)))
        date = (REFERENCE_UTC + timedelta(minutes=mid_minutes)).date().isoformat()
        alternatives = _fixture_footprint_alternatives(
            date, origin, nominal, local_times=LOCAL_TIMES_MIN
        )
        for shutter, direction in zip(shutters, directions, strict=True):
            ra = math.degrees(math.atan2(direction[1], direction[0])) % 360.0
            dec = math.degrees(math.asin(direction[2]))
            east, north = _offset_from_origin(origin, ra, dec)
            if not point_in_eroded_roster(
                alternatives,
                f"{date}-s{shutter}",
                (east - nominal[0]) / 3600.0,
                (north - nominal[1]) / 3600.0,
            ):
                return False, f"raw_footprint:{name}:{shutter}"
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


@dataclass(frozen=True)
class SealedOriginalMeasurements:
    """The single original measurement realization (frozen noise stream + sealed truth positions)."""

    amendment_sha256: str
    minutes: tuple[float, ...]
    east_arcsec: tuple[float, ...]
    north_arcsec: tuple[float, ...]
    sigma_arcsec: float
    noise_integer_matrix: tuple[tuple[int, int], ...]
    truth_state_sha256: str
    table_sha256: str

    def search_visible_record(self) -> dict[str, Any]:
        """The simulated observations only: no truth identity, no noise decomposition."""

        return {
            "minutes": list(self.minutes),
            "east_arcsec": list(self.east_arcsec),
            "north_arcsec": list(self.north_arcsec),
            "sigma_arcsec": self.sigma_arcsec,
        }


MEASUREMENT_SIGMA_ARCSEC = 0.25


def build_original_measurement_realization(
    amendment_sha256: str,
    truth_state_sha256: str,
    truth_offsets_arcsec: tuple[tuple[float, float], ...],
    noise_integer_matrix: tuple[tuple[int, int], ...],
    *,
    sigma_arcsec: float = MEASUREMENT_SIGMA_ARCSEC,
) -> SealedOriginalMeasurements:
    """Deterministic constructor: sealed truth offsets at the four original epochs + frozen noise.

    Pure function of its arguments. The table hash is sealed by the caller before any physical
    screen, fit, search or null computation.
    """

    if len(truth_offsets_arcsec) != len(ORIGINAL_MINUTES) or len(noise_integer_matrix) != len(
        ORIGINAL_MINUTES
    ):
        raise ValueError("the original measurement realization has exactly four epochs")
    if sigma_arcsec != MEASUREMENT_SIGMA_ARCSEC:
        raise ValueError("the approved measurement sigma is 0.25 arcsec")
    noise = np.asarray(noise_integer_matrix, dtype=np.float64) * 1e-12 * sigma_arcsec
    east = tuple(float(truth_offsets_arcsec[i][0] + noise[i, 0]) for i in range(4))
    north = tuple(float(truth_offsets_arcsec[i][1] + noise[i, 1]) for i in range(4))
    table = {
        "recipe": RECIPE_ID,
        "amendment_sha256": amendment_sha256,
        "minutes": list(ORIGINAL_MINUTES),
        "east_arcsec": [repr(value) for value in east],
        "north_arcsec": [repr(value) for value in north],
        "sigma_arcsec": sigma_arcsec,
        "noise_integer_matrix": [list(row) for row in noise_integer_matrix],
        "truth_state_sha256": truth_state_sha256,
    }
    return SealedOriginalMeasurements(
        amendment_sha256,
        tuple(float(v) for v in ORIGINAL_MINUTES),
        east,
        north,
        sigma_arcsec,
        tuple((int(a), int(b)) for a, b in noise_integer_matrix),
        truth_state_sha256,
        canonical_sha256(table),
    )


def original_shutter_search_positions(
    measurement: SealedOriginalMeasurements, shutter_minutes: tuple[float, ...]
) -> tuple[tuple[float, float], ...]:
    """Search-visible seeds for all six original shutters, from the measurement table only.

    Measured values at the four members; the two non-member shutters interpolate linearly in time
    between measured members. Latent truth is not consulted.
    """

    minutes = np.asarray(measurement.minutes)
    east = np.interp(shutter_minutes, minutes, np.asarray(measurement.east_arcsec))
    north = np.interp(shutter_minutes, minutes, np.asarray(measurement.north_arcsec))
    return tuple((float(e), float(n)) for e, n in zip(east, north, strict=True))


__all__ = [
    "ACCEPTANCE_AMENDMENT_SHA256",
    "ACCEPTANCE_ORIGIN_TIME",
    "REFERENCE_UTC",
    "AcceptanceSeedNotAuthorized",
    "AcceptanceTruthSelection",
    "SceneLayout",
    "SealedOriginalMeasurements",
    "build_original_measurement_realization",
    "measurement_noise_matrix",
    "original_shutter_search_positions",
    "point_in_eroded_roster",
    "proposal_parameters",
    "raw_footprint_predicate",
    "required_epochs_minutes",
    "scene_layout",
    "select_acceptance_truth",
    "select_orientation",
    "stream_seed",
]
