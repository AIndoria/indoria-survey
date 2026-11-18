"""Self-tests for the compiled (A1-A4) production path.

These routines are used by the unit tests and by the numerical preflight. They never relax a
threshold: a failed check is reported in ``violations`` and the caller fails closed.

* ``scalar_rhs_bitwise_selftest`` (A2) requires the compiled scalar RHS to equal the Python RHS
  bit for bit, including typed failures.
* ``ShadowComparison`` (A1/A3/A4) replays every compiled ``_predict_batch`` call through the
  retained NumPy reference at identical inputs, immediately and before the fit loop can mutate the
  returned arrays, and compares residuals, Jacobians, refinement decisions, fallback sets,
  light-time iteration counts and typed failures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Self

import numpy as np

from indoria.phase06 import batched_fit as _bf
from indoria.phase06 import compiled as _compiled
from indoria.phase06.contracts import SchemaError
from indoria.phase06.ephemeris import AU_KM, DynamicsAssets
from indoria.phase06.physical import _rhs_factory

# Named Stage-I regressions on the frozen timed population (regime, range index, rate index).
NAMED_STAGE1_REGRESSIONS = (
    ("neo_0p05_au", 51, 170),
    ("neo_0p05_au", 34, 204),
    ("near_0p0102_au_extreme_rate", 221, 204),
)

# Hard (status, failure, rank) outcomes of the named regressions, as established by the armed
# NumPy reference on the frozen timed population (reviewer evidence, planning c916ae6).
NAMED_STAGE1_EXPECTED_HARD = {
    ("neo_0p05_au", 51, 170): ("supported", None, 6),
    ("neo_0p05_au", 34, 204): ("supported", None, 6),
    ("near_0p0102_au_extreme_rate", 221, 204): (
        "excluded",
        "unbound_heliocentric_energy_at_e0",
        6,
    ),
}

_TYPED = (SchemaError, FloatingPointError, ValueError, np.linalg.LinAlgError)


def _bits_equal(left: np.ndarray, right: np.ndarray) -> bool:
    left = np.ascontiguousarray(left, dtype=np.float64)
    right = np.ascontiguousarray(right, dtype=np.float64)
    return left.shape == right.shape and bool(
        np.array_equal(left.view(np.uint64), right.view(np.uint64))
    )


def _exception_signature(error: BaseException | None) -> tuple[str, str] | None:
    return None if error is None else (type(error).__name__, str(error))


def scalar_rhs_bitwise_selftest(
    assets: DynamicsAssets,
    cases: list[tuple[float, float, np.ndarray, np.ndarray, bool]],
) -> dict:
    """A2: ``cases`` are ``(epoch_jd1, epoch_jd2, position_au_scaled_state, seconds, with_sens)``.

    Each case is ``(jd1, jd2, y, seconds, with_sensitivity)`` flattened below. Every case is
    evaluated by the Python RHS and by the compiled RHS and must match bit for bit, or raise the
    identical typed exception.
    """
    # Local imports keep the module importable without the astropy time machinery.
    from astropy.time import Time

    violations: list[dict] = []
    compared = 0
    exceptions_matched = 0
    for jd1, jd2, y, seconds, with_sensitivity in cases:
        epoch = Time(jd1, jd2, format="jd", scale="tdb")
        with _compiled.reference_implementation():
            python_rhs, _ = _rhs_factory(assets, epoch, with_sensitivity=with_sensitivity)
            try:
                reference, ref_error = python_rhs(seconds, y), None
            except _TYPED + (Exception,) as error:  # typed failures must match, others recorded
                reference, ref_error = None, error
        compiled_rhs, _ = _rhs_factory(assets, epoch, with_sensitivity=with_sensitivity)
        try:
            result, error = compiled_rhs(seconds, y), None
        except _TYPED + (Exception,) as caught:
            result, error = None, caught
        compared += 1
        if _exception_signature(ref_error) != _exception_signature(error):
            violations.append(
                {
                    "case": compared,
                    "reference_exception": _exception_signature(ref_error),
                    "compiled_exception": _exception_signature(error),
                }
            )
        elif ref_error is not None:
            exceptions_matched += 1
        elif not _bits_equal(reference, result):
            violations.append(
                {
                    "case": compared,
                    "max_abs_difference": float(np.max(np.abs(reference - result))),
                    "seconds": float(seconds),
                    "with_sensitivity": bool(with_sensitivity),
                }
            )
    return {
        "name": "A2_scalar_rhs_bitwise",
        "cases": compared,
        "typed_failures_matched": exceptions_matched,
        "violations": violations,
        "passed": not violations and compared > 0,
    }


def scalar_rhs_cases(assets: DynamicsAssets) -> list[tuple]:
    """Deterministic A2 cases: low/high range, close/fast, boundaries, sensitivity on/off,
    ephemeris record and segment edges, and non-finite / singular failure paths."""
    segment = assets.segments[(0, 10)]
    jd1 = float(segment.initial_jd)
    span = float(segment.end_jd - segment.initial_jd)
    record = float(segment.interval_days)
    sun_position, _ = assets.body_state(10, (jd1 + 0.5 * span, 0.0))
    states: list[np.ndarray] = []
    for radius_au in (0.0102, 0.05, 0.3, 1.0, 3.2, 12.0, 50.0):
        for speed_km_s in (0.0, 7.5, 30.0, 80.0):
            direction = np.asarray([0.82, 0.53, 0.21])
            direction /= np.linalg.norm(direction)
            transverse = np.cross([0.0, 0.0, 1.0], direction)
            transverse /= np.linalg.norm(transverse)
            position = sun_position + radius_au * AU_KM * direction
            velocity = speed_km_s * transverse
            y = np.concatenate((position / AU_KM, velocity / 30.0))
            states.append(y)
    cases: list[tuple] = []
    mid = jd1 + 0.5 * span
    offsets_seconds = (
        0.0,
        3600.0,
        -3600.0,
        86400.0 * 2.5,
        -86400.0 * 17.0,
        record * 86400.0,
        -record * 86400.0,
        0.5 * record * 86400.0,
    )
    for index, y in enumerate(states):
        for seconds in offsets_seconds[: 2 + index % (len(offsets_seconds) - 1)]:
            sensitivity = np.concatenate(
                (y, (np.eye(6) + 1e-3 * np.arange(36).reshape(6, 6)).ravel() * 1.0)
            )
            cases.append((mid, 0.0, sensitivity, float(seconds), True))
            cases.append((mid, 0.0, y.copy(), float(seconds), False))
    # Ephemeris record / segment edges (kernel boundary conditions).
    for edge_jd in (jd1, jd1 + record, jd1 + span - record, jd1 + span):
        y = states[len(states) // 2]
        cases.append((edge_jd, 0.0, y.copy(), 0.0, False))
        cases.append((edge_jd, 0.0, np.concatenate((y, np.eye(6).ravel())), 0.0, True))
    # Failure paths: singular (state at the Sun), outside the cached segment, non-finite state.
    singular = np.concatenate((sun_position / AU_KM, np.zeros(3)))
    cases.append((mid, 0.0, singular, 0.0, False))
    cases.append((mid, 0.0, np.concatenate((singular, np.eye(6).ravel())), 0.0, True))
    cases.append((jd1 + span + 5.0, 0.0, states[0].copy(), 0.0, False))
    cases.append((jd1 - 5.0, 0.0, states[0].copy(), 0.0, False))
    nonfinite = states[3].copy()
    nonfinite[0] = np.nan
    cases.append((mid, 0.0, nonfinite, 0.0, False))
    return [(c[0], c[1], c[2], c[3], c[4]) for c in cases]


@dataclass
class ShadowComparison:
    """Context manager comparing every compiled prediction call with the NumPy reference."""

    delta_r: float
    delta_j: np.ndarray | None
    relative_rank_cutoff: float
    calls: int = 0
    cells: int = 0
    exceptions_matched: int = 0
    violations: list[dict] = field(default_factory=list)
    max_residual_row_l2: float = 0.0
    max_jacobian_column_l2_over_deltaJ: float = 0.0
    max_relative_spectral: float = 0.0
    residual_elements: int = 0
    residual_bitwise_elements: int = 0
    jacobian_elements: int = 0
    jacobian_bitwise_elements: int = 0
    light_time_iterations: int = 0
    _original: object = None

    def __enter__(self) -> Self:
        self._original = _bf._predict_batch
        outer = self

        def shadow(*args, **kwargs):
            return outer._compare(*args, **kwargs)

        _bf._predict_batch = shadow
        return self

    def __exit__(self, *exc_info) -> None:
        _bf._predict_batch = self._original

    def _violate(self, kind: str, **detail) -> None:
        if len(self.violations) < 50:
            self.violations.append({"call": self.calls, "kind": kind, **detail})

    def _compare(self, *args, **kwargs):
        self.calls += 1
        try:
            compiled_out, compiled_error = self._original(*args, **kwargs), None
        except _TYPED as error:
            compiled_out, compiled_error = None, error
        with _compiled.reference_implementation():
            try:
                reference_out, reference_error = self._original(*args, **kwargs), None
            except _TYPED as error:
                reference_out, reference_error = None, error
        if _exception_signature(compiled_error) != _exception_signature(reference_error):
            self._violate(
                "typed_failure_mismatch",
                compiled=_exception_signature(compiled_error),
                reference=_exception_signature(reference_error),
            )
        elif compiled_error is not None:
            self.exceptions_matched += 1
        else:
            self._compare_outputs(compiled_out, reference_out)
        if compiled_error is not None:
            raise compiled_error
        return compiled_out

    def _compare_outputs(self, got, reference) -> None:
        (g_r, g_j, g_rhs, g_int, g_light, g_fac, g_fb, g_fail) = got
        (r_r, r_j, r_rhs, r_int, r_light, r_fac, r_fb, r_fail) = reference
        count = g_r.shape[0]
        self.cells += count
        self.light_time_iterations += int(g_light)
        for name, left, right in (
            ("rhs_calls", g_rhs, r_rhs),
            ("integrations", g_int, r_int),
            ("light_time_iterations", g_light, r_light),
            ("fallback_indices", tuple(g_fb), tuple(r_fb)),
            ("fallback_failures", g_fail, r_fail),
        ):
            if left != right:
                self._violate("decision_mismatch", field=name, compiled=left, reference=right)
        if not np.array_equal(np.asarray(g_fac), np.asarray(r_fac)):
            self._violate("refinement_factor_mismatch")
        if not np.array_equal(np.isnan(g_r), np.isnan(r_r)):
            self._violate("residual_nan_pattern_mismatch")
            return
        if not np.array_equal(np.isnan(g_j), np.isnan(r_j)):
            self._violate("jacobian_nan_pattern_mismatch")
            return
        finite_rows = np.flatnonzero(np.isfinite(r_r).all(axis=1))
        for row in finite_rows:
            self.residual_elements += r_r[row].size
            self.residual_bitwise_elements += int(
                np.sum(g_r[row].view(np.uint64) == r_r[row].view(np.uint64))
            )
            delta = float(np.linalg.norm(g_r[row] - r_r[row]))
            self.max_residual_row_l2 = max(self.max_residual_row_l2, delta)
            if delta > self.delta_r / 10.0:
                self._violate("residual_delta_exceeds_deltar_over_10", row=int(row), delta=delta)
            if r_j.shape[2]:
                jg, jr = g_j[row], r_j[row]
                self.jacobian_elements += jr.size
                self.jacobian_bitwise_elements += int(
                    np.sum(jg.view(np.uint64) == jr.view(np.uint64))
                )
                columns = np.linalg.norm(jg - jr, axis=0)
                if self.delta_j is not None and len(self.delta_j) == jr.shape[1]:
                    ratio = float(np.max(columns / np.maximum(self.delta_j, 1e-300)))
                    self.max_jacobian_column_l2_over_deltaJ = max(
                        self.max_jacobian_column_l2_over_deltaJ, ratio
                    )
                    if np.any(columns > self.delta_j / 10.0):
                        self._violate("jacobian_column_exceeds_deltaJ_over_10", row=int(row))
                scale = float(np.linalg.norm(jr, ord=2))
                spectral = float(np.linalg.norm(jg - jr, ord=2)) / scale if scale > 0 else 0.0
                self.max_relative_spectral = max(self.max_relative_spectral, spectral)
                if spectral > self.relative_rank_cutoff / 10.0:
                    self._violate("relative_spectral_exceeds_rank_cutoff_over_10", row=int(row))

    def summary(self) -> dict:
        def fraction(numerator: int, denominator: int) -> float | None:
            return None if denominator == 0 else numerator / denominator

        return {
            "name": "A1_A3_A4_shadow_comparison",
            "calls": self.calls,
            "cells": self.cells,
            "typed_failures_matched": self.exceptions_matched,
            "light_time_iterations_compared": self.light_time_iterations,
            "max_whitened_residual_row_l2_delta": self.max_residual_row_l2,
            "residual_delta_limit_deltar_over_10": self.delta_r / 10.0,
            "residual_bitwise_fraction": fraction(
                self.residual_bitwise_elements, self.residual_elements
            ),
            "max_jacobian_column_l2_over_deltaJ_j": self.max_jacobian_column_l2_over_deltaJ,
            "jacobian_bitwise_fraction": fraction(
                self.jacobian_bitwise_elements, self.jacobian_elements
            ),
            "max_relative_spectral_jacobian_delta": self.max_relative_spectral,
            "relative_spectral_limit": self.relative_rank_cutoff / 10.0,
            "violations": self.violations,
            "passed": self.calls > 0 and not self.violations,
        }


def governed_equivalent(left, right) -> bool:
    """Two valid converged fits whose labels are ``ordinary`` or ``converged_numerical_floor``."""
    labels = {"ordinary", "converged_numerical_floor"}

    def valid(record) -> bool:
        return bool(
            record.state is not None
            and np.asarray(record.residual_whitened).size > 0
            and record.jacobian is not None
            and record.convergence in labels
        )

    return valid(left) and valid(right)


def compare_fit_records(compiled_record, reference_record) -> dict:
    """Hard checks for a compiled/reference fit pair (status, failure, rank are hard failures)."""
    hard = (
        compiled_record.status == reference_record.status
        and compiled_record.failure == reference_record.failure
        and compiled_record.rank == reference_record.rank
    )
    same_path = (
        compiled_record.attempted_steps == reference_record.attempted_steps
        and compiled_record.accepted_steps == reference_record.accepted_steps
        and compiled_record.convergence == reference_record.convergence
    )
    label_ok = same_path or governed_equivalent(compiled_record, reference_record)
    return {
        "status": (compiled_record.status, reference_record.status),
        "failure": (compiled_record.failure, reference_record.failure),
        "rank": (compiled_record.rank, reference_record.rank),
        "convergence": (compiled_record.convergence, reference_record.convergence),
        "attempted_accepted": (
            (compiled_record.attempted_steps, compiled_record.accepted_steps),
            (reference_record.attempted_steps, reference_record.accepted_steps),
        ),
        "hard_parity": bool(hard),
        "label_or_path_equivalent": bool(label_ok),
        "passed": bool(hard and label_ok),
    }


def finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0
