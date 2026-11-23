"""Bounded multi-corridor representation for the amended Package-0 fixture.

Implements the approved amendment (``PHASE-06-PACKAGE-0-MULTI-CORRIDOR-AMENDMENT``):

* a *corridor set* is the certified representation of one governed block's retained family;
* the deterministic one-split algorithm (longer index axis, tie to range, ``floor((min+max)/2)``,
  midpoint to the lower child, lower leaf first) with at most two leaves per block;
* per-leaf certification that keeps every owned mode's covariance, nonlinear augmentation and
  measurement padding, and derives grid and boundary allowances from the *unpartitioned*
  original retained grid (cross-cut pairs are charged to both leaves; a partition edge is never
  a physical boundary);
* the local 2 degree rule (disk diameter and outward-rounded metadata rectangle) and the global
  area limits (pi deg^2 deduplicated search area per time, 4 deg^2 deduplicated metadata
  rectangle union per block);
* complete-plan request sealing with typed budget-limited results (never a chosen subset);
* the Package-0 positive-fixture completeness gate;
* the fail-closed arming guard for the sealed acceptance family.

Nothing here reads the sealed acceptance case. Engineering callers must use identities that are
unmistakably non-acceptance (``engineering_identity``).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from indoria.phase06.contracts import canonical_sha256
from indoria.phase06.envelope import (
    ARCSEC_RAD,
    MAXIMUM_ENVELOPE_WIDTH_RAD,
    NUMERICAL_TOLERANCE_RAD,
    Rectangle,
    bound_caps,
    chart_displacement_arcsec,
    unwrap_chart_branch,
)

SCHEMA = "phase06-package0-multi-corridor-set-v1"
CORRIDOR_DISK_CAP_ARCSEC = 2.0 * 3600.0
MAX_LEAVES_PER_BLOCK = 2
SEARCH_AREA_CAP_DEG2 = math.pi
BLOCK_METADATA_AREA_CAP_DEG2 = 4.0
RECT_ROUNDING_DEG = 1.0e-4
MEASUREMENT_PADDING_ARCSEC = 3.0 * 0.25
STAGE_I_IBE_RESERVE = 14
STAGE_II_IBE_RESERVE = 4
LOGICAL_REQUEST_LIMIT = 198
ATTEMPT_LIMIT = 396
ATTEMPTS_PER_LOGICAL_REQUEST = 2
_AREA_RELATIVE_TOLERANCE = 1.0e-12

# --- sealed acceptance identities (public; the guard does not rely on secrecy) -----------------
SEALED_ACCEPTANCE_ORIENTATION = "east"
SEALED_ACCEPTANCE_PROPOSAL = 1
SEALED_TRUTH_STATE_SHA256 = "72819a07b167d41d9051ccbdf5001b56011a68ad1471cdce419e19322542edef"
SEALED_MEASUREMENT_TABLE_SHA256 = "38251b63ca2e0ffe0c9feb533426e1a64ca7b98a0a9ff3196f72a569b1ee5504"
AMENDMENT_COMMIT = "e0242aabadfa924a747458756820f7e6a9c614ac"
AMENDMENT_SHA256 = "6bc1217da965acc4cfc55301e0d144d15c129ace97b35d7355415aec8667de43"
ENGINEERING_IDENTITY_PREFIX = "ENGINEERING-NONACCEPTANCE:"


class CorridorAcceptanceNotAuthorized(RuntimeError):
    """The sealed acceptance family's corridor set may not be computed before approval."""


class CorridorInputError(ValueError):
    """Malformed corridor input (distinct from an uncertifiable family, which is recorded)."""


# ------------------------------------------------------------------------------------------------
# Identity / arming guard
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FamilyIdentity:
    kind: str  # "engineering" | "acceptance"
    label: str
    truth_state_sha256: str | None = None
    measurement_table_sha256: str | None = None
    orientation: str | None = None
    proposal_index: int | None = None

    def is_sealed_acceptance_family(self) -> bool:
        return (
            self.kind != "engineering"
            or self.truth_state_sha256 == SEALED_TRUTH_STATE_SHA256
            or self.measurement_table_sha256 == SEALED_MEASUREMENT_TABLE_SHA256
            or (
                self.orientation == SEALED_ACCEPTANCE_ORIENTATION
                and self.proposal_index == SEALED_ACCEPTANCE_PROPOSAL
            )
            or not self.label.startswith(ENGINEERING_IDENTITY_PREFIX)
        )

    def as_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "truth_state_sha256": self.truth_state_sha256,
            "measurement_table_sha256": self.measurement_table_sha256,
            "orientation": self.orientation,
            "proposal_index": self.proposal_index,
        }


def engineering_identity(name: str) -> FamilyIdentity:
    """Unmistakably non-acceptance identity for synthetic regressions."""
    return FamilyIdentity("engineering", ENGINEERING_IDENTITY_PREFIX + name)


def acceptance_identity() -> FamilyIdentity:
    """The sealed acceptance family. Using it requires the new reviewer approval."""
    return FamilyIdentity(
        "acceptance",
        "sealed-package0-acceptance-east-proposal-1",
        SEALED_TRUTH_STATE_SHA256,
        SEALED_MEASUREMENT_TABLE_SHA256,
        SEALED_ACCEPTANCE_ORIENTATION,
        SEALED_ACCEPTANCE_PROPOSAL,
    )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def guard_corridor_computation(
    identity: FamilyIdentity, amended_reviewer_approval_sha256: str | None
) -> None:
    """Single chokepoint: refuse the sealed family unless the amended freeze is approved."""
    if not isinstance(identity, FamilyIdentity):
        raise CorridorInputError("a FamilyIdentity is required")
    if identity.is_sealed_acceptance_family():
        forbidden = {
            SEALED_TRUTH_STATE_SHA256,
            SEALED_MEASUREMENT_TABLE_SHA256,
            AMENDMENT_SHA256,
            AMENDMENT_COMMIT,
        }
        if (
            not _is_sha256(amended_reviewer_approval_sha256)
            or amended_reviewer_approval_sha256 in forbidden
            or set(amended_reviewer_approval_sha256) == {"0"}
        ):
            raise CorridorAcceptanceNotAuthorized(
                "the sealed acceptance family's corridor set requires the amended reviewer "
                "approval record SHA-256; none was supplied"
            )


# ------------------------------------------------------------------------------------------------
# Geometry input
# ------------------------------------------------------------------------------------------------
class LonLatOffsetChart:
    """Chart whose (east, north) arcsec coordinates are longitude/latitude offsets."""

    def __init__(self, ra0_rad: float, dec0_rad: float) -> None:
        self.ra0_rad = float(ra0_rad)
        self.dec0_rad = float(dec0_rad)

    def to_sky(self, east_arcsec: np.ndarray, north_arcsec: np.ndarray):
        return (
            self.ra0_rad + np.asarray(east_arcsec, dtype=np.float64) * ARCSEC_RAD,
            self.dec0_rad + np.asarray(north_arcsec, dtype=np.float64) * ARCSEC_RAD,
        )


class SkyOffsetChart:
    """Production chart: spherical (east, north) offsets from the scene origin (astropy frame).

    Sky positions of chart points are recovered exactly with ``spherical_offsets_by``. The chart
    metric never exceeds the sky metric by the factor cos(latitude offset) <= 1 in the east
    direction, so chart disk radii and chart areas remain outward bounds on the sky.
    """

    def __init__(self, origin_ra_dec_deg: tuple[float, float]) -> None:
        self.origin_ra_dec_deg = (float(origin_ra_dec_deg[0]), float(origin_ra_dec_deg[1]))

    def to_sky(self, east_arcsec: np.ndarray, north_arcsec: np.ndarray):
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        center = SkyCoord(
            ra=self.origin_ra_dec_deg[0] * u.deg,
            dec=self.origin_ra_dec_deg[1] * u.deg,
            frame="icrs",
        )
        point = center.spherical_offsets_by(
            np.atleast_1d(np.asarray(east_arcsec, dtype=np.float64)) * u.arcsec,
            np.atleast_1d(np.asarray(north_arcsec, dtype=np.float64)) * u.arcsec,
        )
        return np.radians(point.ra.deg), np.radians(point.dec.deg)


@dataclass(frozen=True, eq=False)
class FamilyGeometry:
    """Retained family of one governed block with its per-mode evaluated predictions."""

    block_id: str
    grid_resolution: int
    mode_ids: tuple[str, ...]
    grid_indices: tuple[tuple[int, int], ...]
    points_arcsec: np.ndarray  # [mode, slot, 2] (branch-unwrapped chart)
    covariance_arcsec2: np.ndarray  # [mode, slot, 2, 2] (nonlinear outward)
    linear_covariance_arcsec2: np.ndarray
    outward_scale: np.ndarray  # [mode, slot]
    available: np.ndarray  # [mode, slot]
    prediction_digest: str = ""
    slot_ids: tuple[str, ...] = ()
    identity_failure: str | None = None

    @property
    def slot_count(self) -> int:
        return int(self.points_arcsec.shape[1])


def family_geometry_from_prediction(ensemble, prediction, block_id: str) -> FamilyGeometry:
    """Adapt an ``OriginalEnsemble`` plus its initial-mode prediction (existing semantics)."""
    cells = tuple(sorted(ensemble.fine.retained, key=lambda c: (c.range_index, c.rate_index)))
    failure = None
    if not cells or tuple(prediction.mode_ids) != tuple(cell.mode_id for cell in cells):
        failure = "retained_mode_identity_mismatch_or_empty"
    count = len(cells)
    slots = int(np.asarray(prediction.centers_arcsec).shape[1]) if count else 0
    centers = np.asarray(prediction.centers_arcsec, dtype=np.float64).copy()
    if centers.ndim == 3 and centers.shape[-1] == 2 and centers.size:
        centers[..., 0] = unwrap_chart_branch(centers[..., 0].reshape(-1)).reshape(
            centers.shape[:-1]
        )
    return FamilyGeometry(
        block_id=block_id,
        grid_resolution=int(ensemble.fine.resolution),
        mode_ids=tuple(cell.mode_id for cell in cells),
        grid_indices=tuple((cell.range_index, cell.rate_index) for cell in cells),
        points_arcsec=centers,
        covariance_arcsec2=np.asarray(prediction.covariance_arcsec2, dtype=np.float64),
        linear_covariance_arcsec2=np.asarray(
            prediction.linear_covariance_arcsec2, dtype=np.float64
        ),
        outward_scale=np.asarray(prediction.outward_scale, dtype=np.float64),
        available=np.asarray(prediction.available, dtype=bool),
        prediction_digest=str(getattr(prediction, "digest", "")),
        slot_ids=tuple(f"s{i}" for i in range(slots)),
        identity_failure=failure,
    )


def family_geometry_from_link_prediction(
    link, prediction, grid_resolution: int, block_id: str
) -> FamilyGeometry:
    """Adapt a Stage-II sealed prediction (link ensemble) to the corridor-set geometry.

    Every retained link mode keeps the fine-grid cell of the original seed it was refit from; that
    verified physical-grid index mapping is what lets the same partition algorithm apply. A family
    without a unique verified cell per mode is marked unavailable (``identity_failure``), never
    approximated. The prediction covariance is already outward-scaled; the linear covariance is
    recovered by the recorded per-mode scale.
    """
    order = sorted(range(len(link.modes)), key=lambda k: tuple(link.modes[k].seed_cell))
    modes = [link.modes[k] for k in order]
    failure = None
    cells = tuple((int(m.seed_cell[0]), int(m.seed_cell[1])) for m in modes)
    if (
        not modes
        or tuple(prediction.mode_ids) != tuple(m.mode_id for m in link.modes)
        or len(set(cells)) != len(cells)
    ):
        failure = "stage2_family_lacks_verified_physical_grid_mapping"
    index = np.asarray(order, dtype=int)
    count = len(modes)
    centers = np.asarray(prediction.tangent_centers_arcsec, dtype=np.float64)[index].copy()
    if centers.ndim == 3 and centers.shape[-1] == 2 and centers.size:
        centers[..., 0] = unwrap_chart_branch(centers[..., 0].reshape(-1)).reshape(
            centers.shape[:-1]
        )
    covariance = (
        np.asarray(prediction.covariance_east_north_rad2, dtype=np.float64)[index] / ARCSEC_RAD**2
    )
    scale = np.asarray(prediction.outward_scale, dtype=np.float64)[index]
    with np.errstate(divide="ignore", invalid="ignore"):
        linear = covariance / (scale[:, :, None, None] ** 2)
    slots = int(centers.shape[1]) if count else 0
    return FamilyGeometry(
        block_id=block_id,
        grid_resolution=int(grid_resolution),
        mode_ids=tuple(m.mode_id for m in modes),
        grid_indices=cells,
        points_arcsec=centers,
        covariance_arcsec2=covariance,
        linear_covariance_arcsec2=linear,
        outward_scale=scale,
        available=np.ones((count, slots), dtype=bool),
        prediction_digest=str(getattr(prediction, "digest", "")),
        slot_ids=tuple(f"s{i}" for i in range(slots)),
        identity_failure=failure,
    )


def leaf_slot_discs(leaf: LeafCertificate) -> tuple[tuple[float, float, float], ...]:
    """(east, north, radius) arcsec of every certified slot of a leaf (the certified search discs)."""
    return tuple(
        (float(r["center_arcsec"][0]), float(r["center_arcsec"][1]), float(r["radius_arcsec"]))
        for r in leaf.slots
    )


# ------------------------------------------------------------------------------------------------
# Per-leaf certification
# ------------------------------------------------------------------------------------------------
def _growth_factor(values: np.ndarray) -> float:
    growth = 1.0
    if values.size > 1:
        previous, following = values[:-1], values[1:]
        positive = previous > 0.0
        if np.any(positive):
            growth = max(1.0, float(np.max(following[positive] / previous[positive])))
    return growth


@dataclass(frozen=True)
class _SlotGrid:
    """Original (unpartitioned) governed pairs and line growth factors at one slot."""

    pairs: dict[str, list[tuple[int, int, int, float]]]  # axis -> (a, b, line, displacement)
    growth: dict[str, dict[int, float]]  # axis -> line -> growth factor
    invalid_lines: dict[str, set[int]]


def _slot_grid(geometry: FamilyGeometry, slot: int, cell_by_index) -> _SlotGrid:
    points = geometry.points_arcsec[:, slot]
    pairs: dict[str, list[tuple[int, int, int, float]]] = {"range": [], "rate": []}
    for a, (ri, ci) in enumerate(geometry.grid_indices):
        for axis, neighbour in (("range", (ri + 1, ci)), ("rate", (ri, ci + 1))):
            b = cell_by_index.get(neighbour)
            if b is not None:
                line = ci if axis == "range" else ri
                pairs[axis].append((a, b, line, chart_displacement_arcsec(points[b], points[a])))
    growth: dict[str, dict[int, float]] = {"range": {}, "rate": {}}
    invalid: dict[str, set[int]] = {"range": set(), "rate": set()}
    for axis in ("range", "rate"):
        lines: dict[int, list[tuple[int, float]]] = {}
        for a, _b, line, value in pairs[axis]:
            coordinate = geometry.grid_indices[a][0 if axis == "range" else 1]
            lines.setdefault(line, []).append((coordinate, value))
        for line, entries in lines.items():
            ordered = np.asarray([value for _, value in sorted(entries)])
            if not np.isfinite(ordered).all() or np.any(ordered < 0.0):
                invalid[axis].add(line)
                growth[axis][line] = math.inf
            else:
                growth[axis][line] = _growth_factor(ordered)
    return _SlotGrid(pairs, growth, invalid)


def _certify_slot(
    geometry: FamilyGeometry,
    slot: int,
    owned: np.ndarray,
    owner_of: np.ndarray,
    grid: _SlotGrid,
    cell_by_index: dict[tuple[int, int], int],
) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
    """Certify one slot for the owned modes. Returns the slot record and charged pairs."""
    n = geometry.grid_resolution
    mode_count = len(geometry.mode_ids)
    points = geometry.points_arcsec[:, slot]
    covariances = geometry.covariance_arcsec2[:, slot]
    linear = geometry.linear_covariance_arcsec2[:, slot]
    scales = geometry.outward_scale[:, slot]
    available = geometry.available[:, slot]
    own = np.flatnonzero(owned)
    reasons: list[str] = []
    if not available[own].all():
        reasons.append("retained_mode_prediction_unavailable")
    if (
        points.shape != (mode_count, 2)
        or not np.isfinite(points[own]).all()
        or covariances.shape != (mode_count, 2, 2)
        or not np.isfinite(covariances[own]).all()
        or not np.isfinite(linear[own]).all()
        or not np.isfinite(scales[own]).all()
        or np.any(scales[own] < 1.0)
    ):
        reasons.append("per_mode_covariance_or_centre_uncertifiable")
    elif not np.allclose(
        covariances[own],
        linear[own] * scales[own][:, None, None] ** 2,
        rtol=1e-12,
        atol=1e-12,
    ):
        reasons.append("nonlinear_covariance_augmentation_mismatch")

    semimajor = np.full(mode_count, np.nan)
    if not reasons:
        for mode_index in own:
            eigenvalues = np.linalg.eigvalsh(
                (covariances[mode_index] + covariances[mode_index].T) / 2.0
            )
            if eigenvalues[0] <= 0.0:
                reasons.append("per_mode_covariance_not_positive_definite")
                break
            semimajor[mode_index] = 3.0 * math.sqrt(float(eigenvalues[1]))

    grid_margins: dict[str, float] = {}
    boundary_margins: dict[str, float] = {"range": 0.0, "rate": 0.0}
    boundary_mode_ids: set[str] = set()
    boundary_faces: dict[str, set[str]] = {"range": set(), "rate": set()}
    charged: list[tuple[str, int, int]] = []
    for axis, step in (("range", (1, 0)), ("rate", (0, 1))):
        incident = [
            (a, b, line, value) for a, b, line, value in grid.pairs[axis] if owned[a] or owned[b]
        ]
        if not incident:
            reasons.append(f"grid_{axis}_neighbors_uncertifiable")
            continue
        charged.extend((axis, a, b) for a, b, _l, _v in incident)
        per_line: dict[int, float] = {}
        for _a, _b, line, value in incident:
            if line in grid.invalid_lines[axis] or not math.isfinite(value):
                reasons.append("neighbor_difference_invalid")
                continue
            per_line[line] = max(per_line.get(line, 0.0), value)
        if not per_line:
            reasons.append(f"grid_{axis}_margin_uncertifiable")
            continue
        grid_margins[axis] = max(
            value * grid.growth[axis][line] for line, value in per_line.items()
        )

        di, dj = step
        differences: list[float] = []
        for mode_index in own:
            ri, ci = geometry.grid_indices[mode_index]
            coordinate = ri if axis == "range" else ci
            if coordinate == 0 or coordinate == n - 1:
                boundary_mode_ids.add(geometry.mode_ids[mode_index])
                low = coordinate == 0
                boundary_faces[axis].add("low" if low else "high")
                neighbour = (ri + di, ci + dj) if low else (ri - di, ci - dj)
                other = cell_by_index.get(neighbour)
                if other is not None:
                    differences.append(chart_displacement_arcsec(points[other], points[mode_index]))
                else:
                    reasons.append(
                        f"grid_{axis}_physical_{'low' if low else 'high'}_boundary_unresolved"
                    )
                continue
            minus = cell_by_index.get((ri - di, ci - dj))
            plus = cell_by_index.get((ri + di, ci + dj))
            if (minus is not None) != (plus is not None):
                other = minus if minus is not None else plus
                differences.append(chart_displacement_arcsec(points[other], points[mode_index]))
            elif minus is None and plus is None:
                reasons.append(f"grid_{axis}_boundary_has_no_resolved_neighbor")
        if not all(math.isfinite(value) for value in differences):
            reasons.append(f"grid_{axis}_boundary_displacement_uncertifiable")
        elif differences:
            boundary_margins[axis] = max(differences)

    grid_margin = sum(grid_margins.values())
    boundary_margin = sum(boundary_margins.values())
    status = "certified"
    center = radius = lower_bound = None
    certificates: list[dict[str, Any]] = []
    chart_factor = None
    if reasons:
        status = "uncertifiable"
    else:
        lower, upper = points[own].min(axis=0), points[own].max(axis=0)
        centre_array = (lower + upper) / 2.0
        center = [float(centre_array[0]), float(centre_array[1])]
        base = np.linalg.norm(points[own] - centre_array[None, :], axis=1) + semimajor[own]
        lower_bound = 2.0 * (
            float(base.max()) + grid_margin + boundary_margin + MEASUREMENT_PADDING_ARCSEC
        )
        if lower_bound > CORRIDOR_DISK_CAP_ARCSEC:
            status = "over_cap"
        else:
            north_extent = (
                float(np.max(np.abs(points[own][:, 1])))
                + float(np.max(semimajor[own]))
                + grid_margin
                + boundary_margin
                + MEASUREMENT_PADDING_ARCSEC
            ) * ARCSEC_RAD
            if north_extent >= math.radians(2.0):
                status = "uncertifiable"
                reasons.append("tangent_chart_extent_exceeds_certified_two_degree_domain")
            else:
                chart_factor = 1.0 / math.cos(north_extent)
                reaches = (
                    np.linalg.norm(points[own] - centre_array[None, :], axis=1)
                    + semimajor[own] * chart_factor
                )
                radius = (
                    float(reaches.max())
                    + grid_margin
                    + boundary_margin
                    + MEASUREMENT_PADDING_ARCSEC
                )
                if 2.0 * radius > CORRIDOR_DISK_CAP_ARCSEC:
                    status = "over_cap"
                margins = radius - reaches
                for k, mode_index in enumerate(own):
                    certificates.append(
                        {
                            "mode_id": geometry.mode_ids[mode_index],
                            "owner": int(owner_of[mode_index]),
                            "signed_containment_margin_arcsec": float(margins[k]),
                            "three_sigma_semimajor_arcsec": float(semimajor[mode_index]),
                            "nonlinear_outward_scale": float(scales[mode_index]),
                            "fine_grid_index": list(geometry.grid_indices[mode_index]),
                        }
                    )
    record = {
        "slot_index": slot,
        "status": status,
        "reasons": sorted(set(reasons)),
        "center_arcsec": center,
        "radius_arcsec": radius,
        "minimum_diameter_lower_bound_arcsec": lower_bound,
        "owned_modes": int(own.size),
        "grid_discreteness_components_arcsec": grid_margins,
        "grid_discreteness_margin_arcsec": grid_margin if grid_margins else None,
        "boundary_uncertainty_components_arcsec": boundary_margins,
        "boundary_uncertainty_margin_arcsec": boundary_margin,
        "measurement_padding_arcsec": MEASUREMENT_PADDING_ARCSEC,
        "chart_distortion_factor": chart_factor,
        "containment_min_margin_arcsec": (
            None
            if not certificates
            else min(c["signed_containment_margin_arcsec"] for c in certificates)
        ),
        "per_mode_certificate_sha256": canonical_sha256(certificates) if certificates else None,
        "physical_grid_boundary_mode_ids": sorted(boundary_mode_ids),
        "physical_grid_boundary_faces": {a: sorted(f) for a, f in boundary_faces.items()},
    }
    return record, charged


# ------------------------------------------------------------------------------------------------
# Rectangles (outward rounded) and request keys
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RectKey:
    """Canonical rounded request rectangle in 1e-4 degree units (RA wrapped to [0, 360))."""

    ra_min_units: int
    ra_width_units: int
    dec_min_units: int
    dec_max_units: int

    @property
    def ra_width_deg(self) -> float:
        return self.ra_width_units * RECT_ROUNDING_DEG

    @property
    def height_deg(self) -> float:
        return (self.dec_max_units - self.dec_min_units) * RECT_ROUNDING_DEG

    def as_rectangle(self) -> Rectangle:
        quantum = math.radians(RECT_ROUNDING_DEG)
        return Rectangle(
            self.ra_min_units * quantum,
            0.0,
            self.ra_width_units * quantum,
            self.dec_min_units * quantum,
            self.dec_max_units * quantum,
        )

    def sky_width_deg(self) -> float:
        return math.degrees(self.as_rectangle().sky_width_rad)


def round_rectangle_outward(rectangle: Rectangle) -> RectKey:
    scale = 1.0 / RECT_ROUNDING_DEG
    ra_min = math.degrees(rectangle.ra_reference_rad + rectangle.ra_offset_min_rad)
    ra_max = math.degrees(rectangle.ra_reference_rad + rectangle.ra_offset_max_rad)
    ra_min_units = math.floor(ra_min * scale - 1e-6)
    ra_max_units = math.ceil(ra_max * scale + 1e-6)
    dec_min_units = math.floor(math.degrees(rectangle.dec_min_rad) * scale - 1e-6)
    dec_max_units = math.ceil(math.degrees(rectangle.dec_max_rad) * scale + 1e-6)
    turn = round(360.0 * scale)
    return RectKey(ra_min_units % turn, ra_max_units - ra_min_units, dec_min_units, dec_max_units)


def _leaf_rectangle(slots: Sequence[dict[str, Any]], chart) -> tuple[Rectangle | None, str | None]:
    centers = np.asarray([slot["center_arcsec"] for slot in slots], dtype=np.float64)
    radii = np.asarray([slot["radius_arcsec"] for slot in slots], dtype=np.float64)
    ra, dec = chart.to_sky(centers[:, 0], centers[:, 1])
    return bound_caps(ra, dec, radii * ARCSEC_RAD + NUMERICAL_TOLERANCE_RAD)


# ------------------------------------------------------------------------------------------------
# Leaf / set records
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CrossCutContribution:
    axis: str
    lower_mode_id: str
    upper_mode_id: str
    lower_leaf_id: str
    upper_leaf_id: str
    max_displacement_arcsec: float


@dataclass(frozen=True, eq=False)
class LeafCertificate:
    block_id: str
    leaf_id: str
    ordinal: int
    lineage: tuple[str, ...]
    owned_mode_ids: tuple[str, ...]
    owned_grid_indices: tuple[tuple[int, int], ...]
    status: str  # certified | over_cap | uncertifiable
    reasons: tuple[str, ...]
    slots: tuple[dict[str, Any], ...]
    cross_cut: tuple[CrossCutContribution, ...]
    metadata_rectangle: RectKey | None
    temporal_containment: dict[str, Any]
    area_certificate: dict[str, Any]
    charged_pairs: frozenset[tuple[str, str, str]]
    local_cap_evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def certified(self) -> bool:
        return self.status == "certified"

    def as_record(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "leaf_id": self.leaf_id,
            "ordinal": self.ordinal,
            "lineage": list(self.lineage),
            "owned_mode_ids": list(self.owned_mode_ids),
            "owned_grid_indices": [list(i) for i in self.owned_grid_indices],
            "status": self.status,
            "reasons": list(self.reasons),
            "slots": list(self.slots),
            "cross_cut": [c.__dict__ for c in self.cross_cut],
            "metadata_rectangle": None
            if self.metadata_rectangle is None
            else self.metadata_rectangle.__dict__,
            "temporal_containment": self.temporal_containment,
            "area_certificate": self.area_certificate,
            "local_cap_evidence": self.local_cap_evidence,
            "charged_pair_count": len(self.charged_pairs),
        }


@dataclass(frozen=True, eq=False)
class CorridorSet:
    identity: FamilyIdentity
    block_id: str
    mode_ids: tuple[str, ...]
    grid_indices: tuple[tuple[int, int], ...]
    root: LeafCertificate
    partition: dict[str, Any]
    leaves: tuple[LeafCertificate, ...]
    status: str  # complete | incomplete | unavailable
    reasons: tuple[str, ...]
    assignment_evidence: dict[str, Any]
    set_area_certificate: dict[str, Any] = field(default_factory=dict)
    set_reasons: tuple[str, ...] = ()

    def all_leaves_certified(self) -> bool:
        return (
            bool(self.leaves)
            and all(leaf.certified for leaf in self.leaves)
            and not self.set_reasons
        )

    def with_area(self, certificate: dict[str, Any]) -> CorridorSet:
        reasons = ()
        if not certificate.get("within_limits", False):
            reasons = tuple(
                sorted(set(certificate.get("reasons", ())) or {"area_limit_not_certified"})
            )
        return CorridorSet(
            self.identity,
            self.block_id,
            self.mode_ids,
            self.grid_indices,
            self.root,
            self.partition,
            self.leaves,
            "complete"
            if not reasons and self.status == "complete"
            else ("unavailable" if self.status == "unavailable" else "incomplete"),
            self.reasons,
            self.assignment_evidence,
            certificate,
            reasons,
        )

    def membership(self) -> tuple[str, ...]:
        """Complete retained-family membership reconstructed from the leaf records."""
        return tuple(sorted(mode for leaf in self.leaves for mode in leaf.owned_mode_ids))

    def as_record(self) -> dict[str, Any]:
        record = {
            "schema": SCHEMA,
            "identity": self.identity.as_record(),
            "block_id": self.block_id,
            "retained_mode_count": len(self.mode_ids),
            "root": self.root.as_record(),
            "partition": self.partition,
            "leaves": [leaf.as_record() for leaf in self.leaves],
            "status": self.status,
            "reasons": list(self.reasons),
            "assignment_evidence": self.assignment_evidence,
            "set_area_certificate": self.set_area_certificate,
            "set_reasons": list(self.set_reasons),
        }
        record["digest"] = canonical_sha256(record)
        return record


def reconstruct_membership(record: dict[str, Any]) -> tuple[str, ...]:
    """Reconstruct the retained family from a serialised corridor-set record alone."""
    return tuple(sorted(mode for leaf in record["leaves"] for mode in leaf["owned_mode_ids"]))


# ------------------------------------------------------------------------------------------------
# Certification driver
# ------------------------------------------------------------------------------------------------
def _certify_leaf(
    geometry: FamilyGeometry,
    owned: np.ndarray,
    owner_of: np.ndarray,
    leaf_id: str,
    ordinal: int,
    lineage: tuple[str, ...],
    slot_grids: list[_SlotGrid],
    cell_by_index,
    chart,
    leaf_ids: tuple[str, ...],
) -> LeafCertificate:
    slot_records: list[dict[str, Any]] = []
    charged: set[tuple[str, int, int]] = set()
    for slot in range(geometry.slot_count):
        record, pairs = _certify_slot(
            geometry, slot, owned, owner_of, slot_grids[slot], cell_by_index
        )
        slot_records.append(record)
        charged.update(pairs)
    statuses = [record["status"] for record in slot_records]
    reasons = sorted({reason for record in slot_records for reason in record["reasons"]})
    if not slot_records:
        status, reasons = "uncertifiable", ["no_certification_slots"]
    elif "uncertifiable" in statuses:
        status = "uncertifiable"
    elif "over_cap" in statuses:
        status = "over_cap"
        reasons.append("leaf_disk_diameter_exceeds_local_cap")
    else:
        status = "certified"
    rectangle_key = None
    evidence: dict[str, Any] = {
        "disk_cap_arcsec": CORRIDOR_DISK_CAP_ARCSEC,
        "max_disk_diameter_arcsec": (
            max(2.0 * r["radius_arcsec"] for r in slot_records)
            if all(r["radius_arcsec"] is not None for r in slot_records) and slot_records
            else None
        ),
    }
    if status == "certified":
        rectangle, failure = _leaf_rectangle(slot_records, chart)
        if rectangle is None:
            status = "uncertifiable"
            reasons.append(f"metadata_rectangle_uncertifiable:{failure}")
        else:
            rectangle_key = round_rectangle_outward(rectangle)
            sky_width = math.radians(rectangle_key.sky_width_deg())
            height = math.radians(rectangle_key.height_deg)
            evidence.update(
                {
                    "rectangle_sky_width_deg": math.degrees(sky_width),
                    "rectangle_height_deg": math.degrees(height),
                    "rectangle_cap_deg": 2.0,
                }
            )
            if sky_width > MAXIMUM_ENVELOPE_WIDTH_RAD or height > MAXIMUM_ENVELOPE_WIDTH_RAD:
                status = "over_cap"
                reasons.append("leaf_metadata_rectangle_exceeds_local_cap")
    own = np.flatnonzero(owned)
    owned_ids = tuple(geometry.mode_ids[i] for i in own)
    cross: list[CrossCutContribution] = []
    ids_by_owner = {int(o): leaf_ids[int(o)] for o in np.unique(owner_of)}
    for axis in ("range", "rate"):
        seen: dict[tuple[int, int], float] = {}
        for grid in slot_grids:
            for a, b, _line, value in grid.pairs[axis]:
                if owner_of[a] != owner_of[b] and (owned[a] or owned[b]):
                    seen[(a, b)] = max(seen.get((a, b), 0.0), value)
        for (a, b), value in sorted(seen.items()):
            low, high = (a, b) if owner_of[a] < owner_of[b] else (b, a)
            cross.append(
                CrossCutContribution(
                    axis,
                    geometry.mode_ids[low],
                    geometry.mode_ids[high],
                    ids_by_owner[int(owner_of[low])],
                    ids_by_owner[int(owner_of[high])],
                    float(value),
                )
            )
    own_slots_ok = all(r["status"] in ("certified", "over_cap") for r in slot_records)
    temporal = {
        "slots_checked": len(slot_records),
        "all_slots_certified": status == "certified",
        "between_sample_semantics": "carried_in_per_mode_nonlinear_outward_covariance",
        "nonlinear_augmentation_verified": own_slots_ok
        and not any(
            "nonlinear_covariance_augmentation_mismatch" in r["reasons"] for r in slot_records
        ),
        "measurement_padding_arcsec": MEASUREMENT_PADDING_ARCSEC,
    }
    area = {
        "per_slot_disk_area_deg2": [
            None if r["radius_arcsec"] is None else math.pi * (r["radius_arcsec"] / 3600.0) ** 2
            for r in slot_records
        ],
        "metadata_rectangle_area_deg2": (
            None if rectangle_key is None else rectangle_area_deg2([rectangle_key])
        ),
    }
    charged_labels = frozenset(
        (axis, geometry.mode_ids[a], geometry.mode_ids[b]) for axis, a, b in charged
    )
    return LeafCertificate(
        block_id=geometry.block_id,
        leaf_id=leaf_id,
        ordinal=ordinal,
        lineage=lineage,
        owned_mode_ids=owned_ids,
        owned_grid_indices=tuple(geometry.grid_indices[i] for i in own),
        status=status,
        reasons=tuple(sorted(set(reasons))),
        slots=tuple(slot_records),
        cross_cut=tuple(cross),
        metadata_rectangle=rectangle_key,
        temporal_containment=temporal,
        area_certificate=area,
        charged_pairs=charged_labels,
        local_cap_evidence=evidence,
    )


def plan_split(grid_indices: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """The deterministic one-split decision from occupied indices only (never from results)."""
    ranges = [index[0] for index in grid_indices]
    rates = [index[1] for index in grid_indices]
    range_span = max(ranges) - min(ranges)
    rate_span = max(rates) - min(rates)
    axis = "range" if range_span >= rate_span else "rate"
    values = ranges if axis == "range" else rates
    low, high = min(values), max(values)
    cut = (low + high) // 2
    lower = [i for i, value in enumerate(values) if value <= cut]
    upper = [i for i, value in enumerate(values) if value > cut]
    return {
        "axis": axis,
        "cut": cut,
        "range_span": range_span,
        "rate_span": rate_span,
        "tie_break": "range" if range_span == rate_span else None,
        "rule": "longer_index_axis;tie_range;floor_mid;midpoint_lower;lower_first",
        "lower_count": len(lower),
        "upper_count": len(upper),
        "lower_positions": lower,
        "upper_positions": upper,
    }


def _assignment_evidence(
    geometry: FamilyGeometry, leaves: Sequence[LeafCertificate], owner_of: np.ndarray, grids
) -> dict[str, Any]:
    """Independent re-derivation that every mode, gap, cut gap and boundary is enclosed."""
    owner_counts = {m: 0 for m in geometry.mode_ids}
    for leaf in leaves:
        for mode in leaf.owned_mode_ids:
            owner_counts[mode] += 1
    modes_ok = all(count == 1 for count in owner_counts.values())
    leaf_by_owner = {i: leaf for i, leaf in enumerate(leaves)}
    pairs_total = cut_pairs = unassigned = 0
    reasons: list[str] = []
    for grid in grids[:1]:
        for axis in ("range", "rate"):
            for a, b, _line, _value in grid.pairs[axis]:
                pairs_total += 1
                key = (axis, geometry.mode_ids[a], geometry.mode_ids[b])
                needed = {int(owner_of[a]), int(owner_of[b])}
                if len(needed) == 2:
                    cut_pairs += 1
                if any(key not in leaf_by_owner[o].charged_pairs for o in needed):
                    unassigned += 1
    # Physical-boundary extension: every edge cell is owned by exactly one leaf (checked above)
    boundary_cells = 0
    n = geometry.grid_resolution
    for index in geometry.grid_indices:
        if index[0] in (0, n - 1) or index[1] in (0, n - 1):
            boundary_cells += 1
    boundary_assigned = {
        mode
        for leaf in leaves
        for slot in leaf.slots[:1]
        for mode in slot["physical_grid_boundary_mode_ids"]
    }
    boundary_expected = {
        geometry.mode_ids[i]
        for i, index in enumerate(geometry.grid_indices)
        if index[0] in (0, n - 1) or index[1] in (0, n - 1)
    }
    boundary_ok = boundary_expected <= boundary_assigned or any(
        leaf.status == "uncertifiable" for leaf in leaves
    )
    if not modes_ok:
        reasons.append("mode_not_assigned_exactly_once")
    if unassigned:
        reasons.append("governed_pair_not_charged_to_every_incident_leaf")
    if not boundary_ok:
        reasons.append("physical_boundary_extension_not_assigned")
    return {
        "retained_modes": len(owner_counts),
        "modes_assigned_exactly_once": modes_ok,
        "governed_pairs": pairs_total,
        "cross_cut_pairs": cut_pairs,
        "pairs_not_charged_to_every_incident_leaf": unassigned,
        "physical_boundary_cells": boundary_cells,
        "physical_boundary_extensions_assigned": boundary_ok,
        "all_assigned_and_enclosed": not reasons,
        "reasons": reasons,
    }


def build_corridor_set(
    geometry: FamilyGeometry,
    chart,
    *,
    identity: FamilyIdentity,
    amended_reviewer_approval_sha256: str | None = None,
) -> CorridorSet:
    """Certify the root; if over cap and otherwise certifiable, apply the single split."""
    guard_corridor_computation(identity, amended_reviewer_approval_sha256)
    block = geometry.block_id
    leaf_ids = (f"{block}:L0", f"{block}:L1")
    count = len(geometry.mode_ids)
    if geometry.identity_failure or count == 0:
        placeholder = LeafCertificate(
            block,
            leaf_ids[0],
            0,
            ("root",),
            geometry.mode_ids,
            geometry.grid_indices,
            "uncertifiable",
            (geometry.identity_failure or "empty_retained_family",),
            (),
            (),
            None,
            {},
            {},
            frozenset(),
        )
        return CorridorSet(
            identity,
            block,
            geometry.mode_ids,
            geometry.grid_indices,
            placeholder,
            {"split_attempted": False, "reason": "no_retained_family"},
            (placeholder,),
            "unavailable",
            placeholder.reasons,
            {"all_assigned_and_enclosed": False},
        )
    cell_by_index = {index: i for i, index in enumerate(geometry.grid_indices)}
    grids = [_slot_grid(geometry, slot, cell_by_index) for slot in range(geometry.slot_count)]
    everyone = np.ones(count, dtype=bool)
    zero_owner = np.zeros(count, dtype=np.int64)
    root = _certify_leaf(
        geometry,
        everyone,
        zero_owner,
        leaf_ids[0],
        0,
        ("root",),
        grids,
        cell_by_index,
        chart,
        leaf_ids,
    )
    if root.status == "certified":
        evidence = _assignment_evidence(geometry, (root,), zero_owner, grids)
        return CorridorSet(
            identity,
            block,
            geometry.mode_ids,
            geometry.grid_indices,
            root,
            {"split_attempted": False, "reason": "root_within_local_cap"},
            (root,),
            "complete" if evidence["all_assigned_and_enclosed"] else "unavailable",
            (),
            evidence,
        )
    if root.status != "over_cap":
        evidence = _assignment_evidence(geometry, (root,), zero_owner, grids)
        return CorridorSet(
            identity,
            block,
            geometry.mode_ids,
            geometry.grid_indices,
            root,
            {"split_attempted": False, "reason": "root_uncertifiable_no_split"},
            (root,),
            "unavailable",
            root.reasons,
            evidence,
        )
    plan = plan_split(geometry.grid_indices)
    if plan["lower_count"] == 0 or plan["upper_count"] == 0:
        evidence = _assignment_evidence(geometry, (root,), zero_owner, grids)
        partition = {**plan, "split_attempted": False, "reason": "unsplittable_empty_child"}
        return CorridorSet(
            identity,
            block,
            geometry.mode_ids,
            geometry.grid_indices,
            root,
            partition,
            (root,),
            "unavailable",
            ("unsplittable_single_occupied_index",) + root.reasons,
            evidence,
        )
    owner_of = np.zeros(count, dtype=np.int64)
    owner_of[plan["upper_positions"]] = 1
    children = []
    for ordinal, side in enumerate(("lower", "upper")):
        owned = owner_of == ordinal
        children.append(
            _certify_leaf(
                geometry,
                owned,
                owner_of,
                leaf_ids[ordinal],
                ordinal,
                ("root", f"{plan['axis']}@{plan['cut']}:{side}"),
                grids,
                cell_by_index,
                chart,
                leaf_ids,
            )
        )
    evidence = _assignment_evidence(geometry, children, owner_of, grids)
    partition = {
        **{k: v for k, v in plan.items() if k not in ("lower_positions", "upper_positions")},
        "split_attempted": True,
        "second_split_attempted": False,
        "alternate_cut_attempted": False,
        "root_status": root.status,
    }
    child_failures = tuple(
        sorted({f"{leaf.leaf_id}:{leaf.status}" for leaf in children if not leaf.certified})
    )
    status = (
        "complete"
        if all(leaf.certified for leaf in children) and evidence["all_assigned_and_enclosed"]
        else "incomplete"
    )
    return CorridorSet(
        identity,
        block,
        geometry.mode_ids,
        geometry.grid_indices,
        root,
        partition,
        tuple(children),
        status,
        child_failures,
        evidence,
    )


# ------------------------------------------------------------------------------------------------
# Area accounting
# ------------------------------------------------------------------------------------------------
def rectangle_area_deg2(keys: Sequence[RectKey]) -> float:
    """Deduplicated sky area of rounded rectangles (exact union in (RA, sin dec))."""
    if not keys:
        return 0.0
    ref = keys[0].ra_min_units * RECT_ROUNDING_DEG
    spans: list[tuple[float, float, float, float]] = []
    for key in keys:
        start = key.ra_min_units * RECT_ROUNDING_DEG
        shift = ((start - ref + 180.0) % 360.0) - 180.0
        a0 = ref + shift
        spans.append(
            (
                a0,
                a0 + key.ra_width_deg,
                math.sin(math.radians(key.dec_min_units * RECT_ROUNDING_DEG)),
                math.sin(math.radians(key.dec_max_units * RECT_ROUNDING_DEG)),
            )
        )
    xs = sorted({v for s in spans for v in s[:2]})
    ys = sorted({v for s in spans for v in s[2:]})
    total = 0.0
    for x0, x1 in itertools.pairwise(xs):
        for y0, y1 in itertools.pairwise(ys):
            if any(s[0] <= x0 and s[1] >= x1 and s[2] <= y0 and s[3] >= y1 for s in spans):
                total += (x1 - x0) * (y1 - y0)
    # d(alpha)[deg] * d(sin dec) -> deg^2 via (180/pi): area = dalpha_rad * dsin * (180/pi)^2
    return total * (math.pi / 180.0) * (180.0 / math.pi) ** 2


def union_of_discs_area_arcsec2(discs: Sequence[tuple[float, float, float]]) -> float:
    """Exact area of a union of chart discs (x, y, r), wrap-safe in x."""
    if not discs:
        return 0.0
    x0 = discs[0][0]
    shifted = []
    for x, y, r in discs:
        d = ((x - x0 + 648000.0) % 1296000.0) - 648000.0
        shifted.append((x0 + d, float(y), float(r)))
    eps = 1e-9
    kept: list[tuple[float, float, float]] = []
    for i, (xi, yi, ri) in enumerate(shifted):
        dominated = False
        for j, (xj, yj, rj) in enumerate(shifted):
            if i == j:
                continue
            if math.hypot(xi - xj, yi - yj) + ri <= rj + eps and (rj > ri + eps or j < i):
                dominated = True
                break
        if not dominated:
            kept.append((xi, yi, ri))
    total = 0.0
    two_pi = 2.0 * math.pi
    for i, (xi, yi, ri) in enumerate(kept):
        covered: list[tuple[float, float]] = []
        for j, (xj, yj, rj) in enumerate(kept):
            if i == j:
                continue
            d = math.hypot(xj - xi, yj - yi)
            if d >= ri + rj:
                continue
            phi = math.atan2(yj - yi, xj - xi)
            half = math.acos(max(-1.0, min(1.0, (ri * ri + d * d - rj * rj) / (2.0 * ri * d))))
            lo, hi = phi - half, phi + half
            lo %= two_pi
            hi = lo + 2.0 * half
            if hi > two_pi:
                covered.append((lo, two_pi))
                covered.append((0.0, hi - two_pi))
            else:
                covered.append((lo, hi))
        covered.sort()
        merged: list[list[float]] = []
        for lo, hi in covered:
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        cursor = 0.0
        arcs: list[tuple[float, float]] = []
        for lo, hi in merged:
            if lo > cursor:
                arcs.append((cursor, lo))
            cursor = max(cursor, hi)
        if cursor < two_pi:
            arcs.append((cursor, two_pi))
        for a, b in arcs:
            total += 0.5 * (
                ri * ri * (b - a)
                + xi * ri * (math.sin(b) - math.sin(a))
                - yi * ri * (math.cos(b) - math.cos(a))
            )
    return min(total, sum(math.pi * r * r for _, _, r in kept))


def search_area_certificate(
    sets: Sequence[CorridorSet],
    extra_discs_by_slot: dict[int, Sequence[tuple[float, float, float]]] | None = None,
) -> dict[str, Any]:
    """Deduplicated search area at every certified time across all leaves and alternatives.

    The chart is longitude/latitude (or tangent) so planar chart area is an upper bound on the
    spherical area (the metric factor cos(dec) <= 1); this is the stated conservative bound.
    """
    slot_count = max((len(leaf.slots) for s in sets for leaf in s.leaves), default=0)
    per_time: list[dict[str, Any]] = []
    reasons: list[str] = []
    worst = 0.0
    for slot in range(slot_count):
        discs: list[tuple[float, float, float]] = []
        for corridor_set in sets:
            for leaf in corridor_set.leaves:
                record = leaf.slots[slot] if slot < len(leaf.slots) else None
                if record is None or record["radius_arcsec"] is None:
                    continue
                discs.append((*record["center_arcsec"], record["radius_arcsec"]))
        discs.extend((extra_discs_by_slot or {}).get(slot, ()))
        area = union_of_discs_area_arcsec2(discs) / 3600.0**2
        worst = max(worst, area)
        per_time.append({"slot": slot, "disks": len(discs), "union_area_deg2": area})
    if worst > SEARCH_AREA_CAP_DEG2 * (1.0 + _AREA_RELATIVE_TOLERANCE):
        reasons.append("search_area_exceeds_pi_deg2")
    return {
        "per_time": per_time,
        "max_union_area_deg2": worst,
        "cap_deg2": SEARCH_AREA_CAP_DEG2,
        "deduplicated": True,
        "chart_area_bound": "planar_lonlat_chart_area_upper_bounds_spherical_area",
        "between_sample_accounting": "carried_in_per_mode_nonlinear_outward_covariance",
        "within_limits": not reasons,
        "reasons": reasons,
    }


def block_metadata_area_certificate(corridor_set: CorridorSet) -> dict[str, Any]:
    keys = [leaf.metadata_rectangle for leaf in corridor_set.leaves if leaf.metadata_rectangle]
    area = rectangle_area_deg2(keys)
    reasons = (
        []
        if area <= BLOCK_METADATA_AREA_CAP_DEG2 * (1.0 + _AREA_RELATIVE_TOLERANCE)
        else ["block_metadata_union_exceeds_4_deg2"]
    )
    return {
        "block_id": corridor_set.block_id,
        "requests": len(keys),
        "union_area_deg2": area,
        "cap_deg2": BLOCK_METADATA_AREA_CAP_DEG2,
        "within_limits": not reasons,
        "reasons": reasons,
    }


def apply_area_limits(
    corridor_set: CorridorSet,
    other_sets_at_same_times: Sequence[CorridorSet] = (),
    extra_discs_by_slot: dict[int, Sequence[tuple[float, float, float]]] | None = None,
) -> CorridorSet:
    """Attach the global area certificate; overflow marks the set unavailable (retained)."""
    search = search_area_certificate((corridor_set, *other_sets_at_same_times), extra_discs_by_slot)
    metadata = block_metadata_area_certificate(corridor_set)
    combined = {
        "search": search,
        "metadata": metadata,
        "within_limits": search["within_limits"] and metadata["within_limits"],
        "reasons": search["reasons"] + metadata["reasons"],
    }
    return corridor_set.with_area(combined)


# ------------------------------------------------------------------------------------------------
# Request planning
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CanonicalRequest:
    rectangle: RectKey
    time_window_id: str
    filters: tuple[str, ...]

    def key(self) -> tuple:
        return (
            self.rectangle.ra_min_units,
            self.rectangle.ra_width_units,
            self.rectangle.dec_min_units,
            self.rectangle.dec_max_units,
            self.time_window_id,
            self.filters,
        )


@dataclass(frozen=True)
class BlockRequestInput:
    corridor_set: CorridorSet
    time_window_id: str
    filters: tuple[str, ...] = ("any",)


@dataclass(frozen=True)
class RequestPlan:
    stage: str
    status: str  # sealed | budget_limited
    reserve: int
    requests: tuple[CanonicalRequest, ...]
    owners: dict[tuple, tuple[str, ...]]
    required_leaf_ids: tuple[str, ...]
    incomplete_blocks: tuple[str, ...]
    reasons: tuple[str, ...]
    searched: bool = False

    def digest(self) -> str:
        return canonical_sha256(
            {
                "stage": self.stage,
                "status": self.status,
                "reserve": self.reserve,
                "requests": [list(request.key()) for request in self.requests],
                "owners": {repr(k): list(v) for k, v in sorted(self.owners.items(), key=repr)},
                "required_leaf_ids": list(self.required_leaf_ids),
                "incomplete_blocks": list(self.incomplete_blocks),
                "reasons": list(self.reasons),
            }
        )


def plan_stage_requests(
    stage: str,
    blocks: Sequence[BlockRequestInput],
    *,
    reserve: int | None = None,
    logical_requests_remaining: int = LOGICAL_REQUEST_LIMIT,
    attempts_remaining: int = ATTEMPT_LIMIT,
) -> RequestPlan:
    """Seal the complete viable request plan before any metadata request.

    Every certified leaf of every block, in sealed block order then lower-before-upper, gets one
    canonical rectangle request; identical canonical requests are shared. If the complete plan
    exceeds the stage reserve (or the logical/attempt limits) the result is budget_limited and no
    subset is ever selected or searched.
    """
    if reserve is None:
        reserve = {"stage1": STAGE_I_IBE_RESERVE, "stage2": STAGE_II_IBE_RESERVE}[stage]
    requests: list[CanonicalRequest] = []
    owners: dict[tuple, list[str]] = {}
    required: list[str] = []
    incomplete: list[str] = []
    for block in blocks:
        corridor_set = block.corridor_set
        if not corridor_set.all_leaves_certified():
            incomplete.append(corridor_set.block_id)
        if corridor_set.set_reasons:
            continue  # an area-limit overflow makes the block unavailable: it reserves nothing
        for leaf in corridor_set.leaves:
            if not leaf.certified or leaf.metadata_rectangle is None:
                continue
            request = CanonicalRequest(leaf.metadata_rectangle, block.time_window_id, block.filters)
            required.append(leaf.leaf_id)
            if request.key() not in owners:
                owners[request.key()] = []
                requests.append(request)
            owners[request.key()].append(leaf.leaf_id)
    reasons: list[str] = []
    if len(requests) > reserve:
        reasons.append("stage_ibe_reserve_exceeded_by_complete_plan")
    if len(requests) > logical_requests_remaining:
        reasons.append("logical_request_limit_exceeded_by_complete_plan")
    if len(requests) * ATTEMPTS_PER_LOGICAL_REQUEST > attempts_remaining:
        reasons.append("attempt_limit_exceeded_by_complete_plan")
    return RequestPlan(
        stage=stage,
        status="sealed" if not reasons else "budget_limited",
        reserve=reserve,
        requests=tuple(requests),
        owners={k: tuple(v) for k, v in owners.items()},
        required_leaf_ids=tuple(required),
        incomplete_blocks=tuple(incomplete),
        reasons=tuple(reasons),
    )


# ------------------------------------------------------------------------------------------------
# Package-0 positive-fixture completeness gate
# ------------------------------------------------------------------------------------------------
def positive_fixture_completeness(
    required_sets: Sequence[CorridorSet],
    plan: RequestPlan | None,
    searched_leaf_ids: Sequence[str],
) -> dict[str, Any]:
    """Every leaf required to represent the complete retained family must be certified, planned
    and searched; otherwise ``PASS_PACKAGE_0_FEASIBILITY`` is impossible (typed reasons)."""
    reasons: list[str] = []
    planned = set() if plan is None else set(plan.required_leaf_ids)
    searched = set(searched_leaf_ids)
    if plan is None:
        reasons.append("request_plan_missing")
    elif plan.status != "sealed":
        reasons.append("budget_limited_coverage")
    if not required_sets:
        reasons.append("no_required_corridor_set")
    for corridor_set in required_sets:
        if corridor_set.set_reasons:
            reasons.extend(f"{corridor_set.block_id}:{r}" for r in corridor_set.set_reasons)
        if corridor_set.status == "unavailable" and not corridor_set.leaves:
            reasons.append(f"{corridor_set.block_id}:block_unavailable")
        for leaf in corridor_set.leaves:
            if leaf.status == "over_cap":
                reasons.append(f"{leaf.leaf_id}:over_local_cap")
            elif leaf.status == "uncertifiable":
                reasons.append(f"{leaf.leaf_id}:uncertified_or_unavailable")
            if leaf.certified and leaf.leaf_id not in planned:
                reasons.append(f"{leaf.leaf_id}:omitted_by_request_plan")
            if leaf.certified and leaf.leaf_id not in searched:
                reasons.append(f"{leaf.leaf_id}:unsearched")
    reasons = sorted(set(reasons))
    return {
        "complete": not reasons,
        "pass_permitted": not reasons,
        "reasons": reasons,
        "required_leaves": [leaf.leaf_id for s in required_sets for leaf in s.leaves],
    }


def corridor_set_digest(sets: Sequence[CorridorSet]) -> str:
    return canonical_sha256([s.as_record() for s in sets])
