"""Parity-gate conformance for the Phase 06 batched preflight script."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/phase06_batched_microbenchmark.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("phase06_batched_microbenchmark_gates", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _failed_pair(**overrides):
    row = {
        "status_match": True,
        "failure_match": True,
        "state_presence_match": True,
        "actual_state_present": False,
        "reference_state_present": False,
        "covariance_presence_match": True,
        "jacobian_presence_match": True,
        "residual_presence_match": True,
        "rank_match": True,
        "actual_failure": "predicted_direction_outside_observation_chart",
        "reference_failure": "predicted_direction_outside_observation_chart",
        "actual_status": "rejected",
        "reference_status": "rejected",
        "state_direction_delta_arcsec": None,
        "along_track_time_equivalent_seconds": None,
        "actual_earth_hill_margin_km": None,
        "reference_earth_hill_margin_km": None,
    }
    row.update(overrides)
    return row


def test_identical_typed_failure_is_a_valid_parity_outcome(script):
    row = _failed_pair()
    assert script._identical_typed_failure(row)
    assert script._direction_row_passed(row)
    assert script._margins_not_ambiguous(row, 1.0, 1.0)


@pytest.mark.parametrize(
    "override",
    [
        {"failure_match": False, "reference_failure": "iteration_limit"},
        {"state_presence_match": False, "actual_state_present": True},
        {"status_match": False, "reference_status": "excluded"},
        {"residual_presence_match": False},
        {"actual_failure": None, "reference_failure": None},
    ],
)
def test_single_sided_differing_or_partial_failure_is_not_identical(script, override):
    row = _failed_pair(**override)
    assert not script._identical_typed_failure(row)
    assert not script._direction_row_passed(row)


def test_completed_rows_still_require_direction_and_along_track(script):
    good = _failed_pair(
        actual_state_present=True,
        reference_state_present=True,
        state_direction_delta_arcsec=0.001,
        along_track_time_equivalent_seconds=0.01,
    )
    assert script._direction_row_passed(good)
    bad = dict(good, state_direction_delta_arcsec=0.5)
    assert not script._direction_row_passed(bad)


def test_downstream_initial_family_checks_consume_only_armed_rows():
    source = SCRIPT.read_text()
    start = source.index('"initial-armed-optimizer-parity"')
    end = source.index("# Scalar-only prequalification of Stage-I complete-fit parity seeds")
    downstream = source[start:end]
    forbidden = re.compile(
        r"(?<![A-Za-z_])(parity_rows|tightened_differences|refined_differences"
        r"|alternate_shape_differences)\b"
    )
    assert not forbidden.search(downstream)
    assert 'row["role"] == "withheld"] ' not in downstream
    assert '[row for row in armed_rows if row["role"] == "withheld"]' in downstream


def test_identical_iteration_limit_failures_with_no_output_pass_parity(script):
    row = _failed_pair(actual_failure="iteration_limit", reference_failure="iteration_limit")
    assert script._identical_typed_failure(row)


def test_iteration_limit_one_sided_or_differing_failure_still_fails_parity(script):
    one_sided = _failed_pair(
        actual_failure="iteration_limit",
        reference_failure=None,
        failure_match=False,
        status_match=False,
        reference_status="supported",
        reference_state_present=True,
        state_presence_match=False,
    )
    differing = _failed_pair(
        actual_failure="iteration_limit",
        reference_failure="no_accepted_step",
        failure_match=False,
    )
    leaked = _failed_pair(
        actual_failure="iteration_limit",
        reference_failure="iteration_limit",
        residual_presence_match=False,
    )
    for row in (one_sided, differing, leaked):
        assert not script._identical_typed_failure(row)


def test_timed_stage1_parity_pairs_land_on_the_timed_seed_axis(script):
    import json

    config = json.loads(script.CONFIG_PATH.read_text())
    axis = [int(value) for value in config["stage1_seeds"]["indices_per_axis"]]
    timed = {(ri, rri) for ri in axis for rri in axis}
    pairs = script._timed_stage1_parity_pairs(
        config["scalar_parity"]["stage1_seed_pairs_per_regime"], axis
    )
    assert pairs == [(0, 0), (119, 119), (255, 255)]
    assert all(pair in timed for pair in pairs)
    # deterministic, tie to the lower index, no duplicates
    assert script._timed_stage1_parity_pairs([[127, 127], [127, 127]], [119, 136]) == [(119, 119)]
