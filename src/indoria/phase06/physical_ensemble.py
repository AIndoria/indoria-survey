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
from scipy.spatial import cKDTree

from indoria.phase06.batched_fit import (
    _chart_seed_parameters,
    fit_initial_range_row,
    fit_stage1_batch,
)
from indoria.phase06.contracts import canonical_sha256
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
) -> dict[str, Any]:
    """Outward union of the retained fine-resolution original family at each slot epoch.

    ``offsets_to_tangent(ra_rad, dec_rad) -> (east_arcsec, north_arcsec)`` is the fixture's
    tangent-plane chart. The union is the bounding disc of every retained cell's central
    prediction, grown by the largest neighbouring-cell spacing (grid discreteness) and the
    measurement floor; it is never squeezed or recentred toward any later measurement.
    """
    cells = ensemble.fine.retained
    if not cells:
        raise RuntimeError("no retained original physical family")
    tracks = np.zeros((len(cells), len(epochs_tai), 2))
    for index, cell in enumerate(cells):
        directions = _central_directions(cell.state, epochs_tai, assets)
        for slot, (ra, dec) in enumerate(directions):
            tracks[index, slot] = offsets_to_tangent(float(ra), float(dec))
    slots = []
    for slot in range(len(epochs_tai)):
        points = tracks[:, slot, :]
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower + upper) / 2.0
        distance = np.linalg.norm(points - center[None, :], axis=1)
        spacing = 0.0
        if len(points) > 1:
            neighbours, _ = cKDTree(points).query(points, k=2)
            spacing = float(np.max(neighbours[:, 1]))
        radius = float(distance.max() + 2.0 * spacing + 3.0 * 0.25)
        slots.append(
            {
                "center_arcsec": [float(center[0]), float(center[1])],
                "radius_arcsec": radius,
                "grid_discreteness_margin_arcsec": 2.0 * spacing,
                "member_cells": len(cells),
            }
        )
    return {
        "slots": slots,
        "max_diameter_arcsec": 2.0 * max(slot["radius_arcsec"] for slot in slots),
        "within_two_degree_corridor": 2.0 * max(slot["radius_arcsec"] for slot in slots)
        <= CORRIDOR_LIMIT_ARCSEC,
        "digest": canonical_sha256(slots),
    }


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
    slots = []
    for slot in range(len(epochs_tai)):
        points = tangent_array[:, slot, :]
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
