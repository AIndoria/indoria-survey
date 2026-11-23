from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from datetime import date as calendar_date
from enum import StrEnum
from typing import Any

import numpy as np

from indoria.phase06.contracts import ProvenanceError, SchemaError, canonical_sha256

LATTICE_STEP_ARCSEC = 30.0
LATTICE_INDEX_MIN = -120
LATTICE_INDEX_MAX = 120
NULL_MODE_TAG = "phase06-stage1-time-null-v1"


class NullMode(StrEnum):
    TRANSLATED = "translated"
    TIME_PERMUTATION = "time_permutation"
    STOP = "stop"


@dataclass(frozen=True, order=True)
class Rect:
    """Axis-aligned tangent-plane rectangle in degrees."""

    x_min_deg: float
    x_max_deg: float
    y_min_deg: float
    y_max_deg: float

    def __post_init__(self) -> None:
        vals = (self.x_min_deg, self.x_max_deg, self.y_min_deg, self.y_max_deg)
        if not all(math.isfinite(float(value)) for value in vals):
            raise SchemaError("geometry rectangle contains non-finite bounds")
        if self.x_min_deg >= self.x_max_deg or self.y_min_deg >= self.y_max_deg:
            raise SchemaError("geometry rectangle has non-positive area")

    @property
    def area_deg2(self) -> float:
        return (self.x_max_deg - self.x_min_deg) * (self.y_max_deg - self.y_min_deg)

    @property
    def width_deg(self) -> float:
        return self.x_max_deg - self.x_min_deg

    @property
    def height_deg(self) -> float:
        return self.y_max_deg - self.y_min_deg

    def translated(self, dx_deg: float, dy_deg: float) -> Rect:
        return Rect(
            self.x_min_deg + dx_deg,
            self.x_max_deg + dx_deg,
            self.y_min_deg + dy_deg,
            self.y_max_deg + dy_deg,
        )

    def intersection(self, other: Rect) -> Rect | None:
        x0, x1 = max(self.x_min_deg, other.x_min_deg), min(self.x_max_deg, other.x_max_deg)
        y0, y1 = max(self.y_min_deg, other.y_min_deg), min(self.y_max_deg, other.y_max_deg)
        if x0 >= x1 or y0 >= y1:
            return None
        return Rect(x0, x1, y0, y1)

    def overlaps(self, other: Rect) -> bool:
        return self.intersection(other) is not None

    def contains(self, other: Rect, *, tolerance_deg: float = 1e-12) -> bool:
        return (
            self.x_min_deg <= other.x_min_deg + tolerance_deg
            and self.x_max_deg >= other.x_max_deg - tolerance_deg
            and self.y_min_deg <= other.y_min_deg + tolerance_deg
            and self.y_max_deg >= other.y_max_deg - tolerance_deg
        )

    def as_json(self) -> list[float]:
        return [self.x_min_deg, self.x_max_deg, self.y_min_deg, self.y_max_deg]


@dataclass(frozen=True)
class SlotPrediction:
    slot_id: str
    utc_minutes: float
    x_arcsec: float
    y_arcsec: float
    sigma_arcsec: float
    trail_x_arcsec: float = 0.0
    trail_y_arcsec: float = 0.0
    search_support: Rect | None = None

    def __post_init__(self) -> None:
        values = (
            self.utc_minutes,
            self.x_arcsec,
            self.y_arcsec,
            self.sigma_arcsec,
            self.trail_x_arcsec,
            self.trail_y_arcsec,
        )
        if (
            not isinstance(self.slot_id, str)
            or not self.slot_id
            or any(isinstance(value, bool) for value in values)
            or not all(
                isinstance(value, (int, float)) and math.isfinite(float(value)) for value in values
            )
        ):
            raise SchemaError("prediction bundle is incomplete or non-finite")
        if self.sigma_arcsec <= 0:
            raise SchemaError("prediction uncertainty must be positive")

    def canonical(self) -> list[Any]:
        return [
            self.slot_id,
            round(self.utc_minutes, 9),
            round(self.x_arcsec, 9),
            round(self.y_arcsec, 9),
            round(self.sigma_arcsec, 9),
            round(self.trail_x_arcsec, 9),
            round(self.trail_y_arcsec, 9),
        ]


@dataclass(frozen=True)
class TimePermutationTrial:
    trial_id: str
    mappings: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class NullModeDecision:
    mode: NullMode
    translated_offsets_arcsec: tuple[tuple[float, float], ...]
    permutation_trials: tuple[TimePermutationTrial, ...]
    decision_sha256: str
    translated_feasible_count: int
    valid_permutation_count: int
    stop_reason: str | None


def lattice_offsets() -> tuple[tuple[int, int], ...]:
    """Integer index lattice: each index is a 30-arcsec step; full span is 2 degrees."""

    return tuple(
        (x_index, y_index)
        for x_index in range(LATTICE_INDEX_MIN, LATTICE_INDEX_MAX + 1)
        for y_index in range(LATTICE_INDEX_MIN, LATTICE_INDEX_MAX + 1)
    )


def translated_feasible_offsets(
    target_corridor: Rect,
    supports_by_exposure: dict[str, Rect],
    *,
    already_used_arcsec: tuple[tuple[float, float], ...] = (),
    minimum_separation_arcsec: float = 0.0,
    retain: int = 20,
) -> tuple[tuple[float, float], ...]:
    placements, _ = _enumerate_translated_offsets(
        target_corridor,
        supports_by_exposure,
        already_used_arcsec=already_used_arcsec,
        minimum_separation_arcsec=minimum_separation_arcsec,
        retain=retain,
    )
    return placements


def _enumerate_translated_offsets(
    target_corridor: Rect,
    supports_by_exposure: dict[str, Rect],
    *,
    already_used_arcsec: tuple[tuple[float, float], ...] = (),
    minimum_separation_arcsec: float = 0.0,
    retain: int = 20,
) -> tuple[tuple[tuple[float, float], ...], int]:
    if (
        not isinstance(target_corridor, Rect)
        or not supports_by_exposure
        or not isinstance(supports_by_exposure, dict)
        or any(not isinstance(value, Rect) for value in supports_by_exposure.values())
        or type(retain) is not int
        or retain <= 0
    ):
        raise SchemaError("translated-control geometry requires support and a positive cap")
    if (
        isinstance(minimum_separation_arcsec, bool)
        or not isinstance(minimum_separation_arcsec, (int, float))
        or not math.isfinite(float(minimum_separation_arcsec))
        or minimum_separation_arcsec < 0
    ):
        raise SchemaError("translated-control cap/separation is malformed")
    if (LATTICE_INDEX_MIN, LATTICE_INDEX_MAX, LATTICE_STEP_ARCSEC) != (-120, 120, 30.0):
        raise ProvenanceError("approved translated lattice definition changed")
    candidates: list[tuple[float, float, Rect]] = []
    for ix, iy in lattice_offsets():
        dx = ix * LATTICE_STEP_ARCSEC
        dy = iy * LATTICE_STEP_ARCSEC
        if ix == 0 and iy == 0:
            continue
        shifted = target_corridor.translated(dx / 3600.0, dy / 3600.0)
        if target_corridor.overlaps(shifted):
            continue
        if any(
            math.hypot(dx - old_x, dy - old_y) < minimum_separation_arcsec
            for old_x, old_y in already_used_arcsec
        ):
            continue
        if not all(support.contains(shifted) for support in supports_by_exposure.values()):
            continue
        if any(
            shifted.overlaps(target_corridor.translated(*_arcsec_to_deg(*offset)))
            for offset in already_used_arcsec
        ):
            continue
        candidates.append((dx, dy, shifted))

    # The approved rule orders the geometrically admissible lattice first,
    # then performs greedy pairwise-disjoint retention in that order. Greedy
    # selection in raw ix/iy iteration order can prefer distant controls and
    # change the frozen null population.
    candidates.sort(key=lambda item: (item[0] ** 2 + item[1] ** 2, item[0], item[1]))
    selected: list[tuple[float, float]] = []
    accepted_corridors: list[Rect] = []
    for dx, dy, shifted in candidates:
        if any(shifted.overlaps(previous) for previous in accepted_corridors):
            continue
        selected.append((dx, dy))
        accepted_corridors.append(shifted)
        if len(selected) == retain:
            break
    return tuple(selected), len(selected)


def _arcsec_to_deg(x_arcsec: float, y_arcsec: float) -> tuple[float, float]:
    return x_arcsec / 3600.0, y_arcsec / 3600.0


MINIMUM_EFFECTIVE_SPAN_MINUTES = 15.0
PERMUTATION_MEASUREMENT_FLOOR_ARCSEC = 0.25


@dataclass(frozen=True, eq=False)
class EnsembleBundle:
    """Immutable per-date bundle of per-mode predictions at the sealed slot epochs.

    ``centers_arcsec`` [mode, slot, 2] and ``covariances_arcsec2`` [mode, slot, 2, 2] are in
    the same local east/north frame as the union ``SlotPrediction`` centres. ``available`` marks
    mode-epochs whose prediction could be evaluated; an unavailable mode-epoch makes any
    permutation touching it ineffective for that mode (conservative) and is reported.
    """

    mode_ids: tuple[str, ...]
    slot_ids: tuple[str, ...]
    utc_minutes: tuple[float, ...]
    centers_arcsec: np.ndarray
    covariances_arcsec2: np.ndarray
    available: np.ndarray
    supports: tuple[Rect | None, ...]

    def __post_init__(self) -> None:
        n, s = len(self.mode_ids), len(self.slot_ids)
        if (
            len(self.utc_minutes) != s
            or len(self.supports) != s
            or self.centers_arcsec.shape != (n, s, 2)
            or self.covariances_arcsec2.shape != (n, s, 2, 2)
            or self.available.shape != (n, s)
            or len(set(self.mode_ids)) != n
        ):
            raise SchemaError("ensemble bundle shape is inconsistent")
        for array in (self.centers_arcsec, self.covariances_arcsec2, self.available):
            array.setflags(write=False)

    def permuted_digest(self, permutation: tuple[int, ...]) -> str:
        index = list(permutation)
        centers = np.nan_to_num(self.centers_arcsec[:, index])
        covariances = np.nan_to_num(self.covariances_arcsec2[:, index])
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(centers, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(covariances, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(self.available[:, index]).tobytes())
        return digest.hexdigest()

    def digest(self) -> str:
        return self.permuted_digest(tuple(range(len(self.slot_ids))))


def bundle_from_slots(slots: tuple[SlotPrediction, ...]) -> EnsembleBundle:
    """The scalar path: one isotropic mode with covariance sigma^2 I per slot."""
    count = len(slots)
    centers = np.asarray([[[slot.x_arcsec, slot.y_arcsec] for slot in slots]], dtype=np.float64)
    covariances = np.zeros((1, count, 2, 2))
    for index, slot in enumerate(slots):
        covariances[0, index] = np.eye(2) * slot.sigma_arcsec**2
    return EnsembleBundle(
        ("scalar",),
        tuple(slot.slot_id for slot in slots),
        tuple(slot.utc_minutes for slot in slots),
        centers,
        covariances,
        np.ones((1, count), dtype=bool),
        tuple(slot.search_support for slot in slots),
    )


def effectiveness_table(
    bundle: EnsembleBundle, psf_fwhm_arcsec: float, measurement_floor_arcsec: float
) -> np.ndarray:
    """effective[m, dest, source]: slot ``dest`` moved to ``source``'s prediction, per mode.

    True iff the displacement exceeds max(2 arcsec, PSF FWHM) and the nominal position lies
    outside the reassigned 3 sigma acceptance region A_m = Sigma_m(source) + floor^2 I
    (Mahalanobis radius > 3).
    """
    centers = bundle.centers_arcsec
    delta = centers[:, :, None, :] - centers[:, None, :, :]  # [m, dest, source, 2]
    area = bundle.covariances_arcsec2[:, None, :, :, :] + (
        measurement_floor_arcsec**2 * np.eye(2)
    )  # indexed by source on axis 2
    area = np.broadcast_to(area, delta.shape[:3] + (2, 2))
    a, b, c = area[..., 0, 0], area[..., 0, 1], area[..., 1, 1]
    determinant = a * c - b * b
    with np.errstate(invalid="ignore", divide="ignore"):
        mahalanobis2 = (
            c * delta[..., 0] ** 2
            - 2.0 * b * delta[..., 0] * delta[..., 1]
            + a * delta[..., 1] ** 2
        ) / determinant
        mahalanobis = np.sqrt(mahalanobis2)
    displacement = np.hypot(delta[..., 0], delta[..., 1])
    # A mode whose prediction cannot be evaluated at every sealed slot is never effective
    # (conservative); it is kept in the bundle and reported, not dropped.
    mode_ok = bundle.available.all(axis=1)
    valid = (
        mode_ok[:, None, None]
        & bundle.available[:, :, None]
        & bundle.available[:, None, :]
        & np.isfinite(mahalanobis)
        & (determinant > 0)
    )
    return valid & (displacement > max(2.0, psf_fwhm_arcsec)) & (mahalanobis > 3.0)


def per_mode_permutation_effective(
    table: np.ndarray, utc_minutes: tuple[float, ...], permutation: tuple[int, ...]
) -> np.ndarray:
    """Bool [mode]: >= 2 effective slots at least 15 minutes apart under this mapping."""
    index = np.arange(len(permutation))
    source = np.asarray(permutation)
    moved = index != source
    slot_effective = table[:, index, source] & moved[None, :]
    times = np.asarray(utc_minutes)
    spans = np.abs(times[:, None] - times[None, :]) >= MINIMUM_EFFECTIVE_SPAN_MINUTES
    return np.any(slot_effective & ((slot_effective.astype(int) @ spans.astype(int)) > 0), axis=1)


def ensemble_permutation_effective(
    bundle: EnsembleBundle,
    permutation: tuple[int, ...],
    psf_fwhm_arcsec: float,
    measurement_floor_arcsec: float = PERMUTATION_MEASUREMENT_FLOOR_ARCSEC,
    *,
    table: np.ndarray | None = None,
) -> bool:
    """Universal over retained modes: the mapping is effective only if it is for every mode."""
    if not len(bundle.mode_ids):
        return False
    if table is None:
        table = effectiveness_table(bundle, psf_fwhm_arcsec, measurement_floor_arcsec)
    return bool(per_mode_permutation_effective(table, bundle.utc_minutes, permutation).all())


def _permutation_is_effective(
    slots: tuple[SlotPrediction, ...], permutation: tuple[int, ...], psf_fwhm_arcsec: float
) -> bool:
    """Scalar path: the n=1 isotropic special case of the ensemble rule (no measurement term)."""
    return ensemble_permutation_effective(
        bundle_from_slots(slots), permutation, psf_fwhm_arcsec, 0.0
    )


def per_mode_permutation_supported(
    bundle: EnsembleBundle,
    permutation: tuple[int, ...],
    measurement_floor_arcsec: float = PERMUTATION_MEASUREMENT_FLOOR_ARCSEC,
) -> np.ndarray:
    """Report-only: mode m's permuted 3 sigma square lies inside each image's support."""
    result = np.ones(len(bundle.mode_ids), dtype=bool)
    for destination, source in enumerate(permutation):
        support = bundle.supports[destination]
        for mode in range(len(bundle.mode_ids)):
            if support is None or not bundle.available[mode, source]:
                result[mode] = False
                continue
            area = bundle.covariances_arcsec2[mode, source] + measurement_floor_arcsec**2 * np.eye(
                2
            )
            margin = 3.0 * math.sqrt(max(float(np.linalg.eigvalsh(area)[-1]), 0.0)) / 3600.0
            x, y = bundle.centers_arcsec[mode, source] / 3600.0
            if not support.contains(Rect(x - margin, x + margin, y - margin, y + margin)):
                result[mode] = False
    return result


def _permutation_supported(slots: tuple[SlotPrediction, ...], permutation: tuple[int, ...]) -> bool:
    for destination, source in enumerate(permutation):
        support = slots[destination].search_support
        reassigned = slots[source]
        if support is None:
            return False
        margin = 3.0 * reassigned.sigma_arcsec / 3600.0
        corridor = Rect(
            (reassigned.x_arcsec / 3600.0) - margin,
            (reassigned.x_arcsec / 3600.0) + margin,
            (reassigned.y_arcsec / 3600.0) - margin,
            (reassigned.y_arcsec / 3600.0) + margin,
        )
        if not support.contains(corridor):
            return False
    return True


def build_time_permutation_trials(
    slots_by_date: dict[str, tuple[SlotPrediction, ...]],
    *,
    queue_digest: str,
    psf_fwhm_arcsec: float,
    retain: int = 20,
    ensembles: dict[str, EnsembleBundle] | None = None,
    measurement_floor_arcsec: float = PERMUTATION_MEASUREMENT_FLOOR_ARCSEC,
    support_predicate: Callable[[str, tuple[int, ...]], bool] | None = None,
) -> tuple[TimePermutationTrial, ...]:
    if len(queue_digest) != 64 or any(char not in "0123456789abcdef" for char in queue_digest):
        raise SchemaError("sealed queue digest is malformed")
    if not math.isfinite(psf_fwhm_arcsec) or psf_fwhm_arcsec <= 0:
        raise SchemaError("effective PSF width must be finite and positive")
    if not slots_by_date or retain < 1:
        raise SchemaError("time-permutation roster is empty")
    dates = tuple(sorted(slots_by_date))
    for date_key in dates:
        if not isinstance(date_key, str):
            raise SchemaError("time-permutation date keys must be ISO UTC calendar dates")
        try:
            calendar_date.fromisoformat(date_key)
        except ValueError as error:
            raise SchemaError("time-permutation date key is malformed") from error
    per_date_perms: list[list[tuple[int, ...]]] = []
    for date in dates:
        slots = slots_by_date[date]
        if not isinstance(slots, tuple) or len(slots) < 3 or len(slots) > 6:
            raise SchemaError("each UTC date must provide three to six sealed shutter slots")
        if len({slot.slot_id for slot in slots}) != len(slots):
            raise ProvenanceError("a date repeats a shutter identity")
        times = [slot.utc_minutes for slot in slots]
        if any(right <= left for left, right in itertools.pairwise(times)):
            raise ProvenanceError("sealed shutter slots are not in strictly increasing UTC order")
        if any(slot.search_support is None for slot in slots):
            raise ProvenanceError("time permutation lacks frozen qualified-support geometry")
        values = [tuple(item) for item in itertools.permutations(range(len(slots)))]

        def supported(permutation: tuple[int, ...], *, _date=date, _slots=slots) -> bool:
            # A whole-corridor-set caller supplies the qualification of every required corridor.
            if support_predicate is not None:
                return support_predicate(_date, permutation)
            return _permutation_supported(_slots, permutation)

        if ensembles is None:
            valid = [
                permutation
                for permutation in values
                if all(destination != source for destination, source in enumerate(permutation))
                and supported(permutation)
                and _permutation_is_effective(slots, permutation, psf_fwhm_arcsec)
            ]
        else:
            bundle = ensembles.get(date)
            if bundle is None or bundle.slot_ids != tuple(slot.slot_id for slot in slots):
                raise ProvenanceError("ensemble bundle does not match the sealed date slots")
            table = effectiveness_table(bundle, psf_fwhm_arcsec, measurement_floor_arcsec)
            valid = [
                permutation
                for permutation in values
                if all(destination != source for destination, source in enumerate(permutation))
                and supported(permutation)
                and ensemble_permutation_effective(
                    bundle, permutation, psf_fwhm_arcsec, measurement_floor_arcsec, table=table
                )
            ]
        per_date_perms.append(valid)

    ranked: list[tuple[str, dict[str, tuple[int, ...]], tuple[Any, ...]]] = []
    seen_result_bundles: set[str] = set()
    for combined in itertools.product(*per_date_perms):
        mappings = {
            date: tuple(permutation) for date, permutation in zip(dates, combined, strict=True)
        }
        result_bundle: dict[str, Any] = {
            date: [slots_by_date[date][index].canonical() for index in mappings[date]]
            for date in dates
        }
        if ensembles is not None:
            for date in dates:
                result_bundle[date] = [
                    result_bundle[date],
                    ensembles[date].permuted_digest(mappings[date]),
                ]
        dedupe = canonical_sha256(result_bundle)
        if dedupe in seen_result_bundles:
            continue
        seen_result_bundles.add(dedupe)
        compact = json.dumps(
            [queue_digest, NULL_MODE_TAG, {date: list(mappings[date]) for date in dates}],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        digest = hashlib.sha256(compact).hexdigest()
        row = (digest, mappings, tuple(combined))
        if len(ranked) < retain:
            ranked.append(row)
            ranked.sort(key=lambda item: (item[0], item[2]))
        elif (digest, tuple(combined)) < (ranked[-1][0], ranked[-1][2]):
            ranked[-1] = row
            ranked.sort(key=lambda item: (item[0], item[2]))
    return tuple(
        TimePermutationTrial(trial_id=digest, mappings=mappings)
        for digest, mappings, _ in ranked[:retain]
    )


def select_stage1_null_mode(
    *,
    target_corridor: Rect,
    support_by_exposure: dict[str, Rect],
    slots_by_date: dict[str, tuple[SlotPrediction, ...]],
    queue_digest: str,
    psf_fwhm_arcsec: float,
    already_used_arcsec: tuple[tuple[float, float], ...] = (),
    minimum_separation_arcsec: float = 0.0,
    ensembles: dict[str, EnsembleBundle] | None = None,
    measurement_floor_arcsec: float = PERMUTATION_MEASUREMENT_FLOOR_ARCSEC,
) -> NullModeDecision:
    translated, translated_count = _enumerate_translated_offsets(
        target_corridor,
        support_by_exposure,
        already_used_arcsec=already_used_arcsec,
        minimum_separation_arcsec=minimum_separation_arcsec,
        retain=20,
    )
    permutation_trials = ()
    stop_reason = None
    if translated_count >= 10:
        mode = NullMode.TRANSLATED
    else:
        permutation_trials = build_time_permutation_trials(
            slots_by_date,
            queue_digest=queue_digest,
            psf_fwhm_arcsec=psf_fwhm_arcsec,
            retain=20,
            ensembles=ensembles,
            measurement_floor_arcsec=measurement_floor_arcsec,
        )
        if len(permutation_trials) >= 10:
            mode = NullMode.TIME_PERMUTATION
        else:
            mode = NullMode.STOP
            stop_reason = "fewer_than_ten_valid_translated_and_time_permutation_trials"
    payload = {
        "mode": mode.value,
        "target_corridor": target_corridor.as_json(),
        "support_by_exposure": {
            key: value.as_json() for key, value in sorted(support_by_exposure.items())
        },
        "translated_offsets_arcsec": [list(value) for value in translated],
        "permutation_trial_ids": [trial.trial_id for trial in permutation_trials],
        "translated_feasible_count": translated_count,
        "valid_permutation_count": len(permutation_trials),
        "stop_reason": stop_reason,
    }
    if ensembles is not None:
        payload["ensemble_digests"] = {
            key: value.digest() for key, value in sorted(ensembles.items())
        }
        payload["ensemble_mode_ids_sha256"] = canonical_sha256(
            {key: list(value.mode_ids) for key, value in sorted(ensembles.items())}
        )
    return NullModeDecision(
        mode=mode,
        translated_offsets_arcsec=translated,
        permutation_trials=permutation_trials,
        decision_sha256=canonical_sha256(payload),
        translated_feasible_count=translated_count,
        valid_permutation_count=len(permutation_trials),
        stop_reason=stop_reason,
    )


@dataclass(frozen=True)
class FootprintAlternative:
    shutter_id: str
    product_id: str
    utc_midpoint_minutes: float
    field_id: int
    quadrant: int
    footprint: Rect

    def __post_init__(self) -> None:
        if (
            not isinstance(self.shutter_id, str)
            or not self.shutter_id
            or not isinstance(self.product_id, str)
            or not self.product_id
            or type(self.field_id) is not int
            or self.field_id <= 0
            or type(self.quadrant) is not int
            or not 1 <= self.quadrant <= 4
            or isinstance(self.utc_midpoint_minutes, bool)
            or not isinstance(self.utc_midpoint_minutes, (int, float))
            or not math.isfinite(float(self.utc_midpoint_minutes))
            or not isinstance(self.footprint, Rect)
        ):
            raise SchemaError("product footprint alternative is malformed")


def find_joint_four_shutter_core(
    alternatives: tuple[FootprintAlternative, ...], corridor: Rect
) -> tuple[FootprintAlternative, ...] | None:
    """Return one deterministic four-shutter core with positive common area."""

    if len(alternatives) > 24:
        raise SchemaError("joint product alternatives exceed the Phase 06 per-date cap")
    by_shutter: dict[str, list[FootprintAlternative]] = {}
    product_ids: set[str] = set()
    for item in alternatives:
        if not item.shutter_id or not item.product_id or not 1 <= item.quadrant <= 4:
            raise SchemaError("joint product alternative is malformed")
        if item.product_id in product_ids:
            raise ProvenanceError("joint product roster repeats a product identity")
        product_ids.add(item.product_id)
        by_shutter.setdefault(item.shutter_id, []).append(item)
    shutters = sorted(by_shutter)
    if len(shutters) < 4:
        return None
    passing = []
    for chosen_shutters in itertools.combinations(shutters, 4):
        for chosen in itertools.product(*(by_shutter[shutter] for shutter in chosen_shutters)):
            common = corridor
            for item in chosen:
                common = common.intersection(item.footprint)
                if common is None:
                    break
            if common is None or common.area_deg2 <= 0:
                continue
            span = max(item.utc_midpoint_minutes for item in chosen) - min(
                item.utc_midpoint_minutes for item in chosen
            )
            if span < 15.0 or len({item.quadrant for item in chosen}) != 4:
                continue
            key = (
                -common.area_deg2,
                -span,
                tuple((item.utc_midpoint_minutes, item.product_id) for item in chosen),
            )
            passing.append((key, tuple(chosen)))
    if not passing:
        return None
    passing.sort(key=lambda row: row[0])
    return passing[0][1]


@dataclass(frozen=True)
class JointProductSelection:
    """Deterministic metadata-only Stage-I/II product selection result."""

    products: tuple[FootprintAlternative, ...]
    supported_by_shutter: dict[str, Rect | tuple[Rect, ...]]
    supported_area_by_shutter_deg2: dict[str, float]
    core_count: int
    ranked_core_ids: tuple[tuple[str, ...], ...]
    expanded_sets: tuple[tuple[str, ...], ...]
    candidate_pairs_considered: int


def _rect_union_area_deg2(rects: tuple[Rect, ...]) -> float:
    """Deduplicated area of axis-aligned rectangles (a single rectangle returns its own area)."""
    if len(rects) == 1:
        return rects[0].area_deg2
    xs = sorted({value for rect in rects for value in (rect.x_min_deg, rect.x_max_deg)})
    ys = sorted({value for rect in rects for value in (rect.y_min_deg, rect.y_max_deg)})
    total = 0.0
    for x0, x1 in itertools.pairwise(xs):
        for y0, y1 in itertools.pairwise(ys):
            if any(
                rect.x_min_deg <= x0
                and rect.x_max_deg >= x1
                and rect.y_min_deg <= y0
                and rect.y_max_deg >= y1
                for rect in rects
            ):
                total += (x1 - x0) * (y1 - y0)
    return total


def select_joint_product_set(
    alternatives: tuple[FootprintAlternative, ...],
    corridor_by_shutter: dict[str, Rect | tuple[Rect, ...]],
    *,
    reference_midpoint_minutes: float,
    edge_erosion_arcsec: float = 30.0,
    first_pair_cap: int = 24,
    retained_core_cap: int = 8,
    extra_shutters: int = 2,
) -> JointProductSelection | None:
    """Apply the approved joint common-support ranking before acquisition.

    Each shutter contributes at most one quadrant/product.  A searched shutter
    is supported where its eroded footprint and corridor overlap at least three
    other selected shutter footprints.  Product alternatives are first ordered
    by midpoint then canonical product identity and capped before core search.
    """

    if (
        not alternatives
        or type(first_pair_cap) is not int
        or first_pair_cap <= 0
        or type(retained_core_cap) is not int
        or retained_core_cap <= 0
        or type(extra_shutters) is not int
        or not 0 <= extra_shutters <= 2
        or isinstance(edge_erosion_arcsec, bool)
        or not isinstance(edge_erosion_arcsec, (int, float))
        or not math.isfinite(float(edge_erosion_arcsec))
        or edge_erosion_arcsec < 0
    ):
        raise SchemaError("joint product selection contract is malformed")
    by_shutter: dict[str, list[FootprintAlternative]] = {}
    product_ids: set[str] = set()
    for item in alternatives:
        if item.product_id in product_ids:
            raise ProvenanceError("joint product alternatives repeat a product identity")
        product_ids.add(item.product_id)
        if item.shutter_id not in corridor_by_shutter:
            raise SchemaError("every shutter requires a presealed prediction corridor")
        by_shutter.setdefault(item.shutter_id, []).append(item)
    if not math.isfinite(reference_midpoint_minutes):
        raise SchemaError("joint product reference midpoint is malformed")
    ordered = sorted(
        alternatives,
        key=lambda item: (
            abs(item.utc_midpoint_minutes - reference_midpoint_minutes),
            item.utc_midpoint_minutes,
            item.product_id,
        ),
    )[:first_pair_cap]
    by_shutter = {}
    for item in ordered:
        by_shutter.setdefault(item.shutter_id, []).append(item)
    shutters = tuple(sorted(by_shutter))
    if len(shutters) < 4:
        return None
    erosion_deg = float(edge_erosion_arcsec) / 3600.0

    def eroded(rect: Rect) -> Rect | None:
        x0, x1 = rect.x_min_deg + erosion_deg, rect.x_max_deg - erosion_deg
        y0, y1 = rect.y_min_deg + erosion_deg, rect.y_max_deg - erosion_deg
        return Rect(x0, x1, y0, y1) if x0 < x1 and y0 < y1 else None

    def score_set(
        chosen: tuple[FootprintAlternative, ...],
    ) -> tuple[tuple[Any, ...], dict[str, Rect | tuple[Rect, ...]], dict[str, float]] | None:
        support: dict[str, Rect | tuple[Rect, ...]] = {}
        areas: dict[str, float] = {}
        for item in chosen:
            own = eroded(item.footprint)
            if own is None:
                continue
            declared = corridor_by_shutter[item.shutter_id]
            multi = not isinstance(declared, Rect)
            corridors: tuple[Rect, ...] = tuple(declared) if multi else (declared,)
            best: tuple[Rect, ...] | None = None
            best_area = 0.0
            others = [other for other in chosen if other.shutter_id != item.shutter_id]
            if len(others) < 3:
                continue
            for peers in itertools.combinations(others, 3):
                commons: list[Rect] = []
                for search_corridor in corridors:
                    common: Rect | None = own.intersection(search_corridor)
                    for peer in peers:
                        peer_footprint = eroded(peer.footprint)
                        if common is None or peer_footprint is None:
                            common = None
                            break
                        common = common.intersection(peer_footprint)
                    if common is not None:
                        commons.append(common)
                if commons:
                    area = _rect_union_area_deg2(tuple(commons))
                    if best is None or area > best_area:
                        best, best_area = tuple(commons), area
            if best is not None and best_area > 0:
                support[item.shutter_id] = best if multi else best[0]
                areas[item.shutter_id] = best_area
        searched = len(support)
        supported_times = [
            item.utc_midpoint_minutes for item in chosen if item.shutter_id in support
        ]
        if searched < 2 or max(supported_times) - min(supported_times) < 15.0:
            return None
        times = [item.utc_midpoint_minutes for item in chosen]
        span = max(times) - min(times)
        if span < 15.0:
            return None
        ordered_tuple = tuple((item.utc_midpoint_minutes, item.product_id) for item in chosen)
        rank = (-searched, -sum(areas.values()), -span, ordered_tuple)
        return rank, support, areas

    cores: list[tuple[tuple[Any, ...], tuple[FootprintAlternative, ...]]] = []
    core_count = 0
    for chosen_shutters in itertools.combinations(shutters, 4):
        for chosen in itertools.product(*(by_shutter[shutter] for shutter in chosen_shutters)):
            core_count += 1
            evaluated = score_set(tuple(chosen))
            if evaluated is not None:
                cores.append((evaluated[0], tuple(chosen)))
    if not cores:
        return None
    cores.sort(key=lambda row: row[0])
    retained = cores[:retained_core_cap]
    best_complete: (
        tuple[tuple[Any, ...], tuple[FootprintAlternative, ...], dict[str, Rect], dict[str, float]]
        | None
    ) = None
    expanded_ids: list[tuple[str, ...]] = []
    for _, core in retained:
        current = core
        current_eval = score_set(current)
        assert current_eval is not None
        for _ in range(extra_shutters):
            used = {item.shutter_id for item in current}
            candidates: list[
                tuple[
                    tuple[Any, ...],
                    tuple[FootprintAlternative, ...],
                    dict[str, Rect],
                    dict[str, float],
                ]
            ] = []
            for shutter in shutters:
                if shutter in used:
                    continue
                for item in by_shutter[shutter]:
                    candidate = tuple(
                        sorted((*current, item), key=lambda value: value.utc_midpoint_minutes)
                    )
                    evaluated = score_set(candidate)
                    if evaluated is not None:
                        candidates.append((evaluated[0], candidate, evaluated[1], evaluated[2]))
            if not candidates:
                break
            candidates.sort(key=lambda row: row[0])
            _, current, support, areas = candidates[0]
            current_eval = (candidates[0][0], support, areas)
        expanded_ids.append(tuple(item.product_id for item in current))
        if best_complete is None or current_eval[0] < best_complete[0]:
            best_complete = (current_eval[0], current, current_eval[1], current_eval[2])
    assert best_complete is not None
    return JointProductSelection(
        products=best_complete[1],
        supported_by_shutter=best_complete[2],
        supported_area_by_shutter_deg2=best_complete[3],
        core_count=core_count,
        ranked_core_ids=tuple(tuple(item.product_id for item in row[1]) for row in retained),
        expanded_sets=tuple(expanded_ids),
        candidate_pairs_considered=len(ordered),
    )


def choose_stage2_date(
    *,
    original_midpoint_utc: datetime,
    stage1_midpoint_utc: datetime,
    candidates: tuple[datetime, ...],
) -> datetime | None:
    """Pick the first eligible opposite-side date under the sealed chronology rule."""

    if original_midpoint_utc.tzinfo is None or stage1_midpoint_utc.tzinfo is None:
        raise SchemaError("stage date selection requires timezone-aware UTC values")
    original = original_midpoint_utc.astimezone(UTC)
    stage1 = stage1_midpoint_utc.astimezone(UTC)
    stage1_side = 1 if stage1 >= original else -1
    eligible = [
        value.astimezone(UTC)
        for value in candidates
        if value.tzinfo is not None
        and value.astimezone(UTC).date() not in {original.date(), stage1.date()}
    ]
    opposite = [value for value in eligible if (1 if value >= original else -1) == -stage1_side]
    if not opposite:
        return None
    opposite.sort(key=lambda value: (-abs((value - original).total_seconds()), value.date()))
    return opposite[0]
