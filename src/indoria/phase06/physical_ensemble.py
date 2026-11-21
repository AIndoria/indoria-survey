"""Sequential-design orchestration over the approved heliocentric physical refit.

Layers (no path or image access, no orbit fitter of its own):

* ``screen_original``   - initial range/range-rate ensemble on the four original members
                          (n=128 then n=256 grids, per-resolution chi2_min, original cuts and
                          the chi2-chi2_min <= 11.83 window);
* ``refit_link``        - six-parameter Stage-I refit of every retained fine seed on original
                          plus measured Stage-I members, retaining all supported modes;
* ``original_family_slot_union`` / ``seal_stage2_prediction`` - outward, mode-preserving
                          slot predictions and the Stage-II commitment.

Only production fits are used (compiled batched kernels). The generator-only
``physical_truth`` module is never imported here (enforced by a unit test).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.time import Time

from indoria.phase06.batched_fit import (
    _chart_seed_parameters,
    fit_initial_range_row,
    fit_stage1_batch,
)
from indoria.phase06.contracts import canonical_sha256
from indoria.phase06.envelope import (
    chart_displacement_arcsec,
    grid_discreteness_margin,
    unwrap_chart_branch,
)
from indoria.phase06.ephemeris import DynamicsAssets
from indoria.phase06.physical import (
    ARCSEC_RAD,
    AstrometryBatch,
    Attributable,
    FitRecord,
    PhysicalState,
    build_attributable,
    predict_observation,
    propagate,
    propagate_sigma_point_envelope,
    stage1_mode_state_covariance,
)

# Frozen production numerical constants (planning evidence attempt-15, reproduced exactly by
# the attempt-16 .. attempt-21 full preflights; growth ratio 1.0).
FROZEN_NUMERICAL_CONSTANTS: dict[str, Any] = {
    "delta_r_initial": 4.976980019937951e-07,
    "m_chi_initial": 0.0,
    "delta_r_stage1": 8.443612759454357e-07,
    "m_chi_stage1": 0.0,
    "delta_j_stage1": (
        7.210109743353393e-06,
        4.7360343147249575e-06,
        7.4921176558260875e-06,
        5.217738519058804e-06,
        0.0020338324069120177,
        2.8665836817632516e-05,
    ),
    "relative_rank_cutoff": 4.087155485300988e-06,
}
ORIGINAL_CHI2_WINDOW = 11.83
GRID_RESOLUTIONS = (128, 256)
RANGE_BOUNDS_AU = (0.01, 50.0)
RATE_BOUNDS_KM_S = (-80.0, 80.0)
CORRIDOR_LIMIT_ARCSEC = 2.0 * 3600.0
ADMISSIBLE_INITIAL_FAILURES = (
    None,
    "original_joint_chi2_gate",
    "original_member_standardized_radial_gate",
)
STATUS_CODES = {"supported": 0, "rejected": 1, "excluded": 2, "insufficient": 3}
_INITIAL_PARAMETER_SCALE = np.asarray(
    [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0]
)
_STAGE1_PARAMETER_SCALE = np.asarray(
    [ARCSEC_RAD, ARCSEC_RAD, ARCSEC_RAD / 3600.0, ARCSEC_RAD / 3600.0, 1.0, 1.0]
)


@dataclass(frozen=True)
class RetainedCell:
    range_index: int
    rate_index: int
    range_au: float
    range_rate_km_s: float
    chi2: float
    rank: int
    state: PhysicalState
    # Per-mode fit evidence (never part of the frozen ledger digest). ``covariance`` is the
    # conditional 4x4 covariance C=(J^T J)^-1 of the fixed-cell fit in the physical units of
    # the fitted chart (rad, rad, rad/h, rad/h); ``chart_parameters`` are the fitted chart
    # coordinates. A missing or non-finite covariance is kept and flagged, never invented.
    covariance: np.ndarray | None = None
    chart_parameters: np.ndarray | None = None
    covariance_status: str = "covariance_unavailable"

    @property
    def mode_id(self) -> str:
        return f"i:{self.range_index:03d}:{self.rate_index:03d}"


def _covariance_status(covariance: np.ndarray | None) -> str:
    if covariance is None:
        return "covariance_unavailable"
    values = np.asarray(covariance, dtype=np.float64)
    if values.shape != (4, 4) or not np.isfinite(values).all():
        return "covariance_unavailable"
    return "ok"


def covariance_digest(cells: tuple[RetainedCell, ...]) -> str:
    """Digest of the per-mode initial covariances (separate from the frozen ledger digest)."""
    digest = hashlib.sha256()
    for cell in cells:
        digest.update(np.asarray([cell.range_index, cell.rate_index], dtype=np.int64).tobytes())
        digest.update(cell.covariance_status.encode())
        if cell.covariance is not None and cell.covariance_status == "ok":
            digest.update(np.ascontiguousarray(cell.covariance, dtype=np.float64).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ResolutionScreen:
    resolution: int
    cells: int
    counts: dict[str, int]
    chi2_min: float
    admissible_converged_cells: int
    retained: tuple[RetainedCell, ...]
    ledger_sha256: str
    cpu_seconds: float
    numerical_floor_converged_cells: int
    covariance_sha256: str = ""
    # Row-major compact cell diagnostics for exact adjacent-boundary accounting. These avoid
    # retaining per-cell state/Jacobian objects while preserving resolved exclusions.
    diagnostic_statuses: tuple[str, ...] = ()
    diagnostic_failures: tuple[str | None, ...] = ()
    diagnostic_chi2: np.ndarray | None = None
    diagnostic_ranks: np.ndarray | None = None
    retained_mask: np.ndarray | None = None


@dataclass(frozen=True)
class OriginalEnsemble:
    attributable: Attributable
    input_sha256: str
    screens: dict[int, ResolutionScreen]
    constants: dict[str, Any]

    @property
    def fine(self) -> ResolutionScreen:
        return self.screens[max(self.screens)]

    def summary(self) -> dict[str, Any]:
        return {
            "input_sha256": self.input_sha256,
            "resolutions": {
                str(n): {
                    "cells": screen.cells,
                    "status_failure_counts": screen.counts,
                    "chi2_min": screen.chi2_min,
                    "admissible_converged_cells": screen.admissible_converged_cells,
                    "retained_cells": len(screen.retained),
                    "numerical_floor_converged_cells": screen.numerical_floor_converged_cells,
                    "ledger_sha256": screen.ledger_sha256,
                    "covariance_sha256": screen.covariance_sha256,
                    "covariance_unavailable_retained_cells": sum(
                        c.covariance_status != "ok" for c in screen.retained
                    ),
                    "retained_range_au": [
                        min((c.range_au for c in screen.retained), default=None),
                        max((c.range_au for c in screen.retained), default=None),
                    ],
                    "retained_range_rate_km_s": [
                        min((c.range_rate_km_s for c in screen.retained), default=None),
                        max((c.range_rate_km_s for c in screen.retained), default=None),
                    ],
                    "cpu_seconds": screen.cpu_seconds,
                }
                for n, screen in sorted(self.screens.items())
            },
            "constants": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in self.constants.items()
            },
        }


def batch_sha256(batch: AstrometryBatch) -> str:
    return canonical_sha256(
        {
            "tai": [[float(e.tai.jd1), float(e.tai.jd2)] for e in batch.tai_epochs],
            "ra_rad": [float(v) for v in np.asarray(batch.ra_rad)],
            "dec_rad": [float(v) for v in np.asarray(batch.dec_rad)],
            "covariance_arcsec2": np.asarray(batch.covariance_arcsec2).reshape(-1).tolist(),
            "ids": list(batch.exposure_ids),
            "original_ids": list(batch.original_exposure_ids),
            "parent": batch.parent_sha256,
            "convention": batch.astrometric_convention,
        }
    )


def screen_original(
    batch: AstrometryBatch,
    assets: DynamicsAssets,
    *,
    resolutions: tuple[int, ...] = GRID_RESOLUTIONS,
    constants: dict[str, Any] | None = None,
) -> OriginalEnsemble:
    """Initial heliocentric range/range-rate ensemble for the original measurements."""
    constants = dict(constants or FROZEN_NUMERICAL_CONSTANTS)
    attributable = build_attributable(batch, assets)
    screens: dict[int, ResolutionScreen] = {}
    for n in resolutions:
        ranges = np.geomspace(RANGE_BOUNDS_AU[0], RANGE_BOUNDS_AU[1], n)
        rates = np.linspace(RATE_BOUNDS_KM_S[0], RATE_BOUNDS_KM_S[1], n)
        start = time.process_time()
        counts: dict[str, int] = {}
        digest = hashlib.sha256()
        admissible: list[tuple[float, int, int, FitRecord]] = []
        supported: list[tuple[int, int, FitRecord]] = []
        cell_statuses: list[str] = []
        cell_failures: list[str | None] = []
        cell_chi2: list[float] = []
        cell_ranks: list[int] = []
        floor_cells = 0
        for range_index, range_au in enumerate(ranges):
            work = fit_initial_range_row(
                batch,
                attributable,
                float(range_au),
                rates,
                assets,
                relative_rank_cutoff=constants["relative_rank_cutoff"],
                numerical_floor_delta_r=constants["delta_r_initial"],
                numerical_floor_objective_margin=constants["m_chi_initial"],
            )
            for rate_index, record in enumerate(work.records):
                cell_statuses.append(str(record.status))
                cell_failures.append(record.failure)
                cell_chi2.append(math.nan if record.chi2 is None else float(record.chi2))
                cell_ranks.append(int(record.rank))
                key = f"{record.status}:{record.failure}"
                counts[key] = counts.get(key, 0) + 1
                floor_cells += int(record.convergence == "converged_numerical_floor")
                chi2 = math.nan if record.chi2 is None else float(record.chi2)
                digest.update(
                    np.asarray(
                        [
                            range_index,
                            rate_index,
                            STATUS_CODES.get(record.status, 9),
                            chi2,
                            record.rank,
                        ],
                        dtype=np.float64,
                    ).tobytes()
                )
                digest.update(str(record.failure).encode())
                if record.state is not None and record.failure in ADMISSIBLE_INITIAL_FAILURES:
                    admissible.append((float(record.chi2), range_index, rate_index, record))
                if record.status == "supported":
                    supported.append((range_index, rate_index, record))
        if not admissible:
            raise RuntimeError("no converged physically admissible initial fit at resolution")
        chi2_min = min(item[0] for item in admissible)
        retained = tuple(
            RetainedCell(
                range_index,
                rate_index,
                float(ranges[range_index]),
                float(rates[rate_index]),
                float(record.chi2),
                int(record.rank),
                record.state,
                None if record.covariance is None else np.array(record.covariance, dtype=float),
                attributable.chart_parameters
                + np.asarray(record.parameters_scaled, dtype=float) * _INITIAL_PARAMETER_SCALE,
                _covariance_status(record.covariance),
            )
            for range_index, rate_index, record in supported
            if record.chi2 - chi2_min <= ORIGINAL_CHI2_WINDOW
        )
        retained_mask = np.zeros((n, n), dtype=bool)
        for cell in retained:
            retained_mask[cell.range_index, cell.rate_index] = True
        diagnostic_chi2 = np.asarray(cell_chi2, dtype=np.float64).reshape((n, n))
        diagnostic_ranks = np.asarray(cell_ranks, dtype=np.int16).reshape((n, n))
        retained_mask.setflags(write=False)
        diagnostic_chi2.setflags(write=False)
        diagnostic_ranks.setflags(write=False)
        screens[n] = ResolutionScreen(
            n,
            n * n,
            dict(sorted(counts.items())),
            chi2_min,
            len(admissible),
            retained,
            digest.hexdigest(),
            time.process_time() - start,
            floor_cells,
            covariance_digest(retained),
            tuple(cell_statuses),
            tuple(cell_failures),
            diagnostic_chi2,
            diagnostic_ranks,
            retained_mask,
        )
    return OriginalEnsemble(attributable, batch_sha256(batch), screens, constants)


def _central_directions(
    state: PhysicalState, epochs_tai: tuple[Time, ...], assets: DynamicsAssets
) -> np.ndarray:
    propagation = propagate(
        state,
        tuple(assets.tdb_from_tai(epoch) for epoch in epochs_tai),
        assets,
        with_sensitivity=False,
    )
    rows = []
    for epoch in epochs_tai:
        observer, _, _ = assets.observer_state(epoch)
        prediction = predict_observation(propagation, epoch, observer, assets)
        rows.append((prediction.ra_rad, prediction.dec_rad))
    return np.asarray(rows)


def original_family_slot_union(
    ensemble: OriginalEnsemble,
    epochs_tai: tuple[Time, ...],
    assets: DynamicsAssets,
    offsets_to_tangent,
    *,
    prediction=None,
) -> dict[str, Any]:
    """Certified outward union of every retained mode's 3-sigma region at each slot.

    ``initial_modes.propagate_initial_modes`` supplies each retained mode's own propagated
    centre, conditional covariance, and validated nonlinear outward augmentation. The union
    encloses a disk of radius 3*sqrt(lambda_max) around every mode, so it contains the complete
    per-mode ellipse (with a conservative chart-distortion factor). Grid interpolation and
    retained-family boundary terms are calculated from adjacent grid cells and recorded
    separately. This is search geometry only; it never changes the per-mode scientific gates.
    """
    cells = ensemble.fine.retained
    if not cells:
        raise RuntimeError("no retained original physical family")
    # ``initial_modes`` imports the retained-cell record from this module, so keep this import
    # local to avoid a module initialization cycle.
    from indoria.phase06.initial_modes import propagate_initial_modes

    if prediction is None:
        prediction = propagate_initial_modes(
            cells, ensemble.attributable, epochs_tai, assets, offsets_to_tangent
        )
    elif tuple(prediction.epochs_tai) != tuple(epochs_tai):
        raise ValueError("original_family_prediction_epoch_mismatch")
    return _original_family_slot_union_from_prediction(ensemble, prediction)


def _original_family_slot_union_from_prediction(
    ensemble: OriginalEnsemble, prediction
) -> dict[str, Any]:
    """Pure union/certificate builder, split out for adversarial geometry regressions."""
    cells = tuple(sorted(ensemble.fine.retained, key=lambda c: (c.range_index, c.rate_index)))
    if not cells or prediction.mode_ids != tuple(cell.mode_id for cell in cells):
        return {
            "status": "insufficient",
            "reason": "retained_mode_identity_mismatch_or_empty",
            "slots": [],
            "max_diameter_arcsec": None,
            "within_two_degree_corridor": False,
        }
    n = ensemble.fine.resolution
    cell_by_index = {(cell.range_index, cell.rate_index): i for i, cell in enumerate(cells)}
    slots: list[dict[str, Any]] = []
    # The chart east coordinate lives on a branch. Place every mode centre of this date on one
    # canonical continuous branch (smallest enclosing arc, shared by all slots) before any
    # centre/extent arithmetic, so the union is invariant to full-turn coordinate representation.
    branch_centers = np.asarray(prediction.centers_arcsec, dtype=np.float64).copy()
    if branch_centers.ndim == 3 and branch_centers.shape[-1] == 2:
        branch_centers[..., 0] = unwrap_chart_branch(branch_centers[..., 0].reshape(-1)).reshape(
            branch_centers.shape[:-1]
        )
    for slot_index in range(len(prediction.epochs_tai)):
        available = np.asarray(prediction.available[:, slot_index], dtype=bool)
        points = branch_centers[:, slot_index]
        covariances = np.asarray(prediction.covariance_arcsec2[:, slot_index], dtype=np.float64)
        linear_covariances = np.asarray(
            prediction.linear_covariance_arcsec2[:, slot_index], dtype=np.float64
        )
        outward_scales = np.asarray(prediction.outward_scale[:, slot_index], dtype=np.float64)
        reasons: list[str] = []
        if not available.all():
            reasons.append("retained_mode_prediction_unavailable")
        if (
            points.shape != (len(cells), 2)
            or not np.isfinite(points).all()
            or covariances.shape != (len(cells), 2, 2)
            or not np.isfinite(covariances).all()
            or not np.isfinite(linear_covariances).all()
            or not np.isfinite(outward_scales).all()
            or np.any(outward_scales < 1.0)
        ):
            reasons.append("per_mode_covariance_or_centre_uncertifiable")
        elif not np.allclose(
            covariances,
            linear_covariances * outward_scales[:, None, None] ** 2,
            rtol=1e-12,
            atol=1e-12,
        ):
            reasons.append("nonlinear_covariance_augmentation_mismatch")

        eigenvalues = np.full((len(cells), 2), np.nan)
        semimajor = np.full(len(cells), np.nan)
        if not reasons:
            for mode_index, covariance in enumerate(covariances):
                symmetric = (covariance + covariance.T) / 2.0
                eigenvalues[mode_index] = np.linalg.eigvalsh(symmetric)
                if eigenvalues[mode_index, 0] <= 0.0:
                    reasons.append("per_mode_covariance_not_positive_definite")
                    break
                semimajor[mode_index] = 3.0 * math.sqrt(float(eigenvalues[mode_index, 1]))

        # Use the approved grid primitive independently on each parameter axis. Only direct
        # adjacent retained fine-grid cells contribute interpolation differences.
        axis_differences: dict[str, list[tuple[tuple[int, int], int, float]]] = {
            "range": [],
            "rate": [],
        }
        for cell in cells:
            here = (cell.range_index, cell.rate_index)
            here_index = cell_by_index[here]
            for axis, neighbor in (
                ("range", (cell.range_index + 1, cell.rate_index)),
                ("rate", (cell.range_index, cell.rate_index + 1)),
            ):
                there_index = cell_by_index.get(neighbor)
                if there_index is not None:
                    difference = chart_displacement_arcsec(points[there_index], points[here_index])
                    line = cell.rate_index if axis == "range" else cell.range_index
                    axis_differences[axis].append((here, line, difference))

        grid_margins: dict[str, float] = {}
        boundary_margins: dict[str, float] = {"range": 0.0, "rate": 0.0}
        physical_boundary_mode_ids: set[str] = set()
        physical_boundary_faces: dict[str, set[str]] = {"range": set(), "rate": set()}
        for axis, step in (("range", (1, 0)), ("rate", (0, 1))):
            differences = axis_differences[axis]
            if not differences:
                reasons.append(f"grid_{axis}_neighbors_uncertifiable")
                continue
            lines: dict[int, list[tuple[int, float]]] = {}
            for index, line, value in differences:
                coordinate = index[0] if axis == "range" else index[1]
                lines.setdefault(line, []).append((coordinate, value))
            line_margins = []
            for values in lines.values():
                ordered = [value for _, value in sorted(values)]
                margin = grid_discreteness_margin(np.asarray(ordered) * ARCSEC_RAD)
                if margin.boundary_uncertainty_unresolved or not math.isfinite(margin.margin_rad):
                    reasons.extend(margin.reasons or (f"grid_{axis}_margin_uncertifiable",))
                else:
                    line_margins.append(margin.margin_rad / ARCSEC_RAD)
            if not line_margins:
                reasons.append(f"grid_{axis}_margin_uncertifiable")
                continue
            grid_margins[axis] = max(line_margins)

            di, dj = step
            boundary_differences: list[float] = []
            for cell in cells:
                index = (cell.range_index, cell.rate_index)
                coordinate = cell.range_index if axis == "range" else cell.rate_index
                if coordinate == 0:
                    physical_boundary_mode_ids.add(cell.mode_id)
                    physical_boundary_faces[axis].add("low")
                    neighbor = (index[0] + di, index[1] + dj)
                    if neighbor in cell_by_index:
                        boundary_differences.append(
                            chart_displacement_arcsec(
                                points[cell_by_index[neighbor]], points[cell_by_index[index]]
                            )
                        )
                    else:
                        reasons.append(f"grid_{axis}_physical_low_boundary_unresolved")
                    continue
                if coordinate == n - 1:
                    physical_boundary_mode_ids.add(cell.mode_id)
                    physical_boundary_faces[axis].add("high")
                    neighbor = (index[0] - di, index[1] - dj)
                    if neighbor in cell_by_index:
                        boundary_differences.append(
                            chart_displacement_arcsec(
                                points[cell_by_index[neighbor]], points[cell_by_index[index]]
                            )
                        )
                    else:
                        reasons.append(f"grid_{axis}_physical_high_boundary_unresolved")
                    continue
                minus = (index[0] - di, index[1] - dj)
                plus = (index[0] + di, index[1] + dj)
                has_minus, has_plus = minus in cell_by_index, plus in cell_by_index
                if has_minus != has_plus:
                    neighbor = minus if has_minus else plus
                    delta = chart_displacement_arcsec(
                        points[cell_by_index[neighbor]], points[cell_by_index[index]]
                    )
                    boundary_differences.append(delta)
                elif not has_minus and not has_plus:
                    reasons.append(f"grid_{axis}_boundary_has_no_resolved_neighbor")
            if not all(math.isfinite(value) for value in boundary_differences):
                reasons.append(f"grid_{axis}_boundary_displacement_uncertifiable")
            elif boundary_differences:
                # A full one-sided adjacent-cell displacement is added at the retained-family
                # edge. This is independent of the covariance ellipse and interior grid term.
                boundary_margins[axis] = max(boundary_differences)

        grid_margin_arcsec = sum(grid_margins.values())
        boundary_margin_arcsec = sum(boundary_margins.values())
        measurement_padding_arcsec = 3.0 * 0.25
        center = None
        radius = None
        minimum_diameter_lower_bound = None
        certificates: list[dict[str, Any]] = []
        known_cap_exceeded = False
        if not reasons:
            lower, upper = points.min(axis=0), points.max(axis=0)
            center_array = (lower + upper) / 2.0
            center = [float(center_array[0]), float(center_array[1])]
            uninflated_reaches = np.linalg.norm(points - center_array[None, :], axis=1) + semimajor
            minimum_radius = (
                float(uninflated_reaches.max())
                + grid_margin_arcsec
                + boundary_margin_arcsec
                + measurement_padding_arcsec
            )
            minimum_diameter_lower_bound = 2.0 * minimum_radius
            if minimum_diameter_lower_bound > CORRIDOR_LIMIT_ARCSEC:
                known_cap_exceeded = True
                reasons.append("minimum_outward_union_diameter_exceeds_two_degree_corridor")
            # The propagated covariance is in each mode's local east/north basis. The fixture
            # chart uses spherical offsets; over a ≤2 degree certified chart footprint its
            # coordinate distortion is bounded by sec(latitude extent). Apply the factor to the
            # covariance radii only; grid and boundary terms already live in the chart.
            north_extent = (
                float(np.max(np.abs(points[:, 1])))
                + float(np.max(semimajor))
                + grid_margin_arcsec
                + boundary_margin_arcsec
                + measurement_padding_arcsec
            ) * ARCSEC_RAD
            if not known_cap_exceeded and north_extent >= math.radians(2.0):
                reasons.append("tangent_chart_extent_exceeds_certified_two_degree_domain")
            elif not known_cap_exceeded:
                chart_factor = 1.0 / math.cos(north_extent)
                reaches = (
                    np.linalg.norm(points - center_array[None, :], axis=1)
                    + semimajor * chart_factor
                )
                base_radius = float(reaches.max())
                radius = (
                    base_radius
                    + grid_margin_arcsec
                    + boundary_margin_arcsec
                    + measurement_padding_arcsec
                )
                signed_margins = radius - reaches
                binding_index = int(np.argmin(signed_margins))
                for mode_index, cell in enumerate(cells):
                    certificates.append(
                        {
                            "mode_id": prediction.mode_ids[mode_index],
                            "center_arcsec": [float(v) for v in points[mode_index]],
                            "linear_covariance_arcsec2": linear_covariances[mode_index].tolist(),
                            "outward_covariance_arcsec2": covariances[mode_index].tolist(),
                            "nonlinear_outward_scale": float(outward_scales[mode_index]),
                            "three_sigma_semimajor_arcsec": float(semimajor[mode_index]),
                            "chart_expansion_arcsec": float(
                                reaches[mode_index]
                                - np.linalg.norm(points[mode_index] - center_array)
                                - semimajor[mode_index]
                            ),
                            "signed_containment_margin_arcsec": float(signed_margins[mode_index]),
                            "fine_grid_index": [cell.range_index, cell.rate_index],
                        }
                    )
        slot_status = (
            "unavailable"
            if known_cap_exceeded
            else ("certified" if not reasons else "insufficient")
        )
        slot = {
            "slot_index": slot_index,
            "status": slot_status,
            "reasons": sorted(set(reasons)),
            "center_arcsec": center,
            "radius_arcsec": radius,
            "minimum_diameter_lower_bound_arcsec": minimum_diameter_lower_bound,
            "member_cells": len(cells),
            "per_mode_certificates": certificates,
            "per_mode_certificate_sha256": canonical_sha256(certificates) if certificates else None,
            "grid_discreteness_components_arcsec": grid_margins,
            "grid_discreteness_margin_arcsec": grid_margin_arcsec if grid_margins else None,
            "boundary_uncertainty_components_arcsec": boundary_margins,
            "boundary_uncertainty_margin_arcsec": boundary_margin_arcsec,
            "measurement_padding_arcsec": measurement_padding_arcsec,
            "chart_distortion_factor": (
                None
                if center is None or known_cap_exceeded
                else float(1.0 / math.cos(north_extent))
            ),
            "containment_min_margin_arcsec": (
                None
                if not certificates
                else min(c["signed_containment_margin_arcsec"] for c in certificates)
            ),
            "containment_binding_mode_id": (
                None if not certificates else certificates[binding_index]["mode_id"]
            ),
            "physical_grid_boundary_cells": len(physical_boundary_mode_ids),
            "physical_grid_boundary_mode_ids": sorted(physical_boundary_mode_ids),
            "physical_grid_boundary_faces": {
                axis: sorted(faces) for axis, faces in physical_boundary_faces.items()
            },
        }
        slots.append(slot)

    certified = bool(slots) and all(slot["status"] == "certified" for slot in slots)
    unavailable = any(slot["status"] == "unavailable" for slot in slots)
    max_diameter = (
        None if not certified else 2.0 * max(float(slot["radius_arcsec"]) for slot in slots)
    )
    within = bool(certified and max_diameter is not None and max_diameter <= CORRIDOR_LIMIT_ARCSEC)
    if certified and not within:
        for slot in slots:
            slot["status"] = "unavailable"
            slot["reasons"] = ["original_family_union_exceeds_two_degree_corridor"]
    result = {
        "status": "certified"
        if within
        else ("unavailable" if certified or unavailable else "insufficient"),
        "slots": slots,
        "max_diameter_arcsec": max_diameter,
        "within_two_degree_corridor": within,
        "diagnostics": {
            "retained_modes": len(cells),
            "initial_mode_prediction_digest": prediction.digest,
            "mode_ids_sha256": canonical_sha256(list(prediction.mode_ids)),
            "grid_resolution": n,
            "grid_margin_rule": "approved_envelope.grid_discreteness_margin_per_axis",
            "boundary_rule": "one_sided_full_adjacent_displacement; physical-domain-edge-mode-is-unavailable",
            "covariance_rule": "outward_three_sigma_semimajor_disk_per_mode",
            "measurement_padding_arcsec": 0.75,
            "corridor_limit_arcsec": CORRIDOR_LIMIT_ARCSEC,
        },
    }
    result["digest"] = canonical_sha256(result)
    return result


@dataclass(frozen=True)
class StageIMode:
    mode_id: str
    seed_cell: tuple[int, int]
    record: FitRecord
    state: PhysicalState
    covariance_state: np.ndarray


@dataclass(frozen=True)
class LinkEnsemble:
    input_sha256: str
    original_input_sha256: str
    modes: tuple[StageIMode, ...]
    seeds: int
    status_failure_counts: dict[str, int]
    unresolved_seeds: int
    cpu_seconds: float
    ledger_sha256: str

    @property
    def mode_digest(self) -> str:
        return canonical_sha256(
            [
                {
                    "mode_id": mode.mode_id,
                    "state": np.concatenate(
                        [mode.state.position_barycentric_km, mode.state.velocity_barycentric_km_s]
                    ).tolist(),
                    "epoch_tdb": [float(mode.state.epoch_tdb.jd1), float(mode.state.epoch_tdb.jd2)],
                    "covariance": mode.covariance_state.reshape(-1).tolist(),
                }
                for mode in self.modes
            ]
        )

    def summary(self) -> dict[str, Any]:
        ranks = sorted({int(mode.record.rank) for mode in self.modes})
        return {
            "input_sha256": self.input_sha256,
            "seeds": self.seeds,
            "status_failure_counts": self.status_failure_counts,
            "retained_supported_modes": len(self.modes),
            "unresolved_seeds": self.unresolved_seeds,
            "ranks": ranks,
            "covariances_finite": bool(
                all(np.isfinite(mode.covariance_state).all() for mode in self.modes)
            ),
            "chi2_min": min((m.record.chi2 for m in self.modes), default=None),
            "chi2_max": max((m.record.chi2 for m in self.modes), default=None),
            "mode_digest": self.mode_digest,
            "ledger_sha256": self.ledger_sha256,
            "cpu_seconds": self.cpu_seconds,
        }


def refit_link(
    ensemble: OriginalEnsemble,
    full_batch: AstrometryBatch,
    assets: DynamicsAssets,
) -> LinkEnsemble:
    """Six-parameter refit of every retained fine seed on original plus Stage-I members."""
    constants = ensemble.constants
    seeds = tuple(cell.state for cell in ensemble.fine.retained)
    if len(seeds) > 65_536:
        raise RuntimeError("oversized Stage-I seed ledger is a structural error")
    start = time.process_time()
    work = fit_stage1_batch(
        full_batch,
        ensemble.attributable,
        seeds,
        assets,
        relative_rank_cutoff=constants["relative_rank_cutoff"],
        numerical_floor_delta_r_stage1=constants["delta_r_stage1"],
        numerical_floor_objective_margin_stage1=constants["m_chi_stage1"],
        numerical_floor_deltaJ_j_absolute_l2=np.asarray(constants["delta_j_stage1"]),
    )
    counts: dict[str, int] = {}
    digest = hashlib.sha256()
    modes: list[StageIMode] = []
    unresolved = 0
    for index, (cell, record) in enumerate(zip(ensemble.fine.retained, work.records, strict=True)):
        key = f"{record.status}:{record.failure}"
        counts[key] = counts.get(key, 0) + 1
        digest.update(
            np.asarray(
                [index, STATUS_CODES.get(record.status, 9), record.rank, record.chi2 or math.nan],
                dtype=np.float64,
            ).tobytes()
        )
        digest.update(str(record.failure).encode())
        if record.status == "supported":
            parameters = (
                _chart_seed_parameters(seeds[index], ensemble.attributable, assets)
                + record.parameters_scaled * _STAGE1_PARAMETER_SCALE
            )
            state, covariance = stage1_mode_state_covariance(
                ensemble.attributable, parameters, record.covariance, assets
            )
            modes.append(
                StageIMode(
                    f"s1:{cell.range_index:03d}:{cell.rate_index:03d}",
                    (cell.range_index, cell.rate_index),
                    record,
                    state,
                    covariance,
                )
            )
        elif record.status == "insufficient" or (
            record.status == "rejected" and record.failure in ("iteration_limit",)
        ):
            unresolved += 1
    return LinkEnsemble(
        batch_sha256(full_batch),
        ensemble.input_sha256,
        tuple(modes),
        len(seeds),
        dict(sorted(counts.items())),
        unresolved,
        time.process_time() - start,
        digest.hexdigest(),
    )


@dataclass(frozen=True)
class PhysicalPrediction:
    epochs_tai: tuple[Time, ...]
    mode_ids: tuple[str, ...]
    centers_ra_dec_rad: np.ndarray  # [mode, slot, 2]
    covariance_east_north_rad2: np.ndarray  # [mode, slot, 2, 2], outward-scaled
    outward_scale: np.ndarray  # [mode, slot]
    envelope_status: tuple[str, ...]
    tangent_centers_arcsec: np.ndarray  # [mode, slot, 2]
    union: dict[str, Any]
    digest: str
    input_sha256: str
    cpu_seconds: float


def _prediction_digest(
    link: LinkEnsemble,
    epochs_tai: tuple[Time, ...],
    mode_ids: tuple[str, ...],
    tangent_array: np.ndarray,
    covariance_array: np.ndarray,
    scale_array: np.ndarray,
    union: dict[str, Any],
) -> str:
    return canonical_sha256(
        {
            "link_input_sha256": link.input_sha256,
            "original_input_sha256": link.original_input_sha256,
            "mode_digest": link.mode_digest,
            "epochs_tai": [[float(e.jd1), float(e.jd2)] for e in epochs_tai],
            "mode_ids": list(mode_ids),
            "tangent_centers_arcsec": tangent_array.reshape(-1).tolist(),
            "covariance_east_north_rad2": covariance_array.reshape(-1).tolist(),
            "outward_scale": scale_array.reshape(-1).tolist(),
            "union": union,
            "constants": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in FROZEN_NUMERICAL_CONSTANTS.items()
            },
        }
    )


def recompute_prediction_digest(link: LinkEnsemble, prediction: PhysicalPrediction) -> str:
    """Re-derive the commitment from the sealed objects (used by post-seal assertions)."""
    return _prediction_digest(
        link,
        prediction.epochs_tai,
        prediction.mode_ids,
        prediction.tangent_centers_arcsec,
        prediction.covariance_east_north_rad2,
        prediction.outward_scale,
        prediction.union,
    )


def seal_stage2_prediction(
    link: LinkEnsemble,
    epochs_tai: tuple[Time, ...],
    assets: DynamicsAssets,
    offsets_to_tangent,
    *,
    reference_epoch_tai: Time,
) -> PhysicalPrediction:
    """Mode-preserving, outward Stage-II prediction commitment (no averaging of modes)."""
    if not link.modes:
        raise RuntimeError("no supported physical mode: link rejected")
    start = time.process_time()
    centers, covariances, scales, statuses, tangents = [], [], [], [], []
    for mode in link.modes:
        work = propagate_sigma_point_envelope(
            mode.state, mode.covariance_state, (reference_epoch_tai, *epochs_tai), assets
        )
        samples = work.samples[1:]
        centers.append([(s.center_ra_rad, s.center_dec_rad) for s in samples])
        covariances.append([s.covariance_east_north_rad2 for s in samples])
        scales.append([s.outward_scale for s in samples])
        statuses.append(work.status)
        tangents.append([offsets_to_tangent(s.center_ra_rad, s.center_dec_rad) for s in samples])
    centers_array = np.asarray(centers)
    covariance_array = np.asarray(covariances)
    tangent_array = np.asarray(tangents)
    scale_array = np.asarray(scales)
    # Wrap-safe union construction (the established original-family semantics): every mode centre
    # of the date is placed on one canonical continuous east branch (smallest enclosing arc) before
    # any min/max or centre/reach arithmetic. The stored tangent array is unchanged; for a family
    # that does not straddle the branch cut the placement is bit-identical to the raw values.
    branch_tangent = tangent_array.astype(np.float64, copy=True)
    if branch_tangent.ndim == 3 and branch_tangent.shape[-1] == 2:
        branch_tangent[..., 0] = unwrap_chart_branch(branch_tangent[..., 0].reshape(-1)).reshape(
            branch_tangent.shape[:-1]
        )
    slots = []
    for slot in range(len(epochs_tai)):
        points = branch_tangent[:, slot, :]
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower + upper) / 2.0
        radius = 0.0
        for mode_index in range(len(link.modes)):
            eigen = float(np.linalg.eigvalsh(covariance_array[mode_index, slot])[-1])
            radius = max(
                radius,
                float(np.linalg.norm(points[mode_index] - center))
                + 3.0 * math.sqrt(max(eigen, 0.0)) / ARCSEC_RAD,
            )
        slots.append(
            {
                "center_arcsec": [float(center[0]), float(center[1])],
                "radius_arcsec": radius,
            }
        )
    linear_three_sigma = np.asarray(
        [
            [
                3.0
                * math.sqrt(max(float(np.linalg.eigvalsh(covariance_array[m, s])[-1]), 0.0))
                / ARCSEC_RAD
                / scale_array[m, s]
                for s in range(len(epochs_tai))
            ]
            for m in range(len(link.modes))
        ]
    )
    union = {
        "slots": slots,
        "max_diameter_arcsec": 2.0 * max(slot["radius_arcsec"] for slot in slots),
        "within_two_degree_corridor": 2.0 * max(slot["radius_arcsec"] for slot in slots)
        <= CORRIDOR_LIMIT_ARCSEC,
        "diagnostics": {
            "retained_modes": len(link.modes),
            "mode_center_spread_arcsec_first_slot": [
                float(np.ptp(tangent_array[:, 0, axis])) for axis in range(2)
            ],
            "linear_three_sigma_arcsec_first_slot_quantiles": [
                float(v) for v in np.quantile(linear_three_sigma[:, 0], [0.0, 0.5, 1.0])
            ],
            "nonlinear_outward_scale_first_slot_quantiles": [
                float(v) for v in np.quantile(scale_array[:, 0], [0.0, 0.5, 1.0])
            ],
            "corridor_limit_arcsec": CORRIDOR_LIMIT_ARCSEC,
        },
    }
    mode_ids = tuple(mode.mode_id for mode in link.modes)
    digest = _prediction_digest(
        link, epochs_tai, mode_ids, tangent_array, covariance_array, scale_array, union
    )
    return PhysicalPrediction(
        epochs_tai,
        mode_ids,
        centers_array,
        covariance_array,
        scale_array,
        tuple(statuses),
        tangent_array,
        union,
        digest,
        link.input_sha256,
        time.process_time() - start,
    )


def modes_consistent_with_measurements(
    prediction: PhysicalPrediction,
    slot_indices: tuple[int, ...],
    measured_tangent_arcsec: np.ndarray,
    measurement_sigma_arcsec: np.ndarray,
    *,
    limit: float = 3.0,
) -> list[str]:
    """Retained modes whose own prediction contains every measured Stage-II member.

    Standardized radial residual uses the mode's outward-scaled prediction covariance plus the
    measurement covariance (rotated to arcsec). Every retained mode is evaluated: no mode is
    selected after the fact because it happens to match.
    """
    consistent = []
    for mode_index, mode_id in enumerate(prediction.mode_ids):
        worst = 0.0
        for slot, measured, sigma in zip(
            slot_indices, measured_tangent_arcsec, measurement_sigma_arcsec, strict=True
        ):
            residual = measured - prediction.tangent_centers_arcsec[mode_index, slot]
            covariance = (
                prediction.covariance_east_north_rad2[mode_index, slot] / ARCSEC_RAD**2
                + np.eye(2) * float(sigma) ** 2
            )
            worst = max(worst, math.sqrt(float(residual @ np.linalg.solve(covariance, residual))))
        if worst <= limit:
            consistent.append(mode_id)
    return consistent
