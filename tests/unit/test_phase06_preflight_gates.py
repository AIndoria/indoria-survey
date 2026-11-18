"""Parity-gate conformance for the Phase 06 batched preflight script."""

from __future__ import annotations

import importlib.util
import json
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


def _stratum_rows(costs, attempts):
    return [
        {"attributed_cpu_seconds": cost, "attempted_steps": attempt}
        for cost, attempt in zip(costs, attempts, strict=True)
    ]


def test_projection_statistic_uses_order_statistics_and_the_tail_mean(script):
    # n=20: k=19. Attempts: 7x2, 6x3, 6x10, 17x1 (a lone exact-bucket cell), 25x2.
    attempts = [2] * 7 + [3] * 6 + [4] * 4 + [16, 17, 25]
    costs = [0.01] * 17 + [0.30, 0.05, 0.08]
    statistic = script.projection_statistic(_stratum_rows(costs, attempts), "t")
    assert statistic["n"] == 20 and statistic["k"] == 19
    assert statistic["P_all"] == sorted(costs)[18]
    assert statistic["A95"] == sorted(attempts)[18] == 17
    assert statistic["tail_count"] == 2
    assert statistic["C_tail"] == (0.05 + 0.08) / 2
    assert statistic["S"] == max(statistic["P_all"], statistic["C_tail"])
    assert statistic["tail_max"] == 0.08


def test_projection_statistic_never_turns_a_missing_bucket_into_zero(script):
    # No row has exactly the 95th-percentile attempt count under the legacy rule: the legacy
    # value is None but S is still defined from the tail.
    rows = _stratum_rows([0.01] * 18 + [0.2, 0.3], [3] * 18 + [10, 12])
    statistic = script.projection_statistic(rows, "t")
    assert statistic["S"] > 0.0 and statistic["tail_count"] >= 1


@pytest.mark.parametrize("bad", [[], [float("nan")], [-1.0]])
def test_projection_statistic_fails_closed_on_empty_or_nonfinite(script, bad):
    with pytest.raises(RuntimeError, match="projection_statistic"):
        script.projection_statistic(_stratum_rows(bad, [3] * len(bad)), "t")


def test_attributed_cost_charges_fallback_directly_and_reconciles(script):
    from types import SimpleNamespace

    import numpy as np

    operations = [
        {
            "active_cell_indices": "0,1,2,3",
            "cpu_seconds": 0.4,
            "fallback_cpu_seconds": 0.2,
            "fallback_cell_indices": "2",
        },
        {
            "active_cell_indices": "0,1",
            "cpu_seconds": 0.2,
            "fallback_cpu_seconds": 0.0,
            "fallback_cell_indices": "",
        },
    ]
    work = SimpleNamespace(
        shared_operations=operations,
        elapsed_cpu_seconds=0.7,
        fallback_cpu_seconds_by_cell={2: 0.2},
        fallback_calls_by_cell={2: 1},
        fallback_failure_types_by_cell={},
        batch_composition_digest="d",
        maximum_batch_size=4,
        batch_formation_policy="p",
    )
    attributed, accounting = script._attributed_batch_cost(work, 4)
    # shared 0.2/4 each + 0.2/2 for cells 0,1; fallback 0.2 only to cell 2; remainder 0.1/4.
    expected = np.array([0.05 + 0.1, 0.05 + 0.1, 0.05 + 0.2, 0.05]) + 0.1 / 4
    assert np.allclose(attributed, expected)
    assert abs(sum(attributed) - 0.7) < 1e-12
    assert accounting["fallback_cells"] == [2]
    assert accounting["scalar_fallback_direct_cpu_seconds"] == pytest.approx(0.2)


def _projection_fixture(script, *, stage1_seconds, semantics_complete):
    config = json.loads(script.CONFIG_PATH.read_text())
    statistic = {
        "S": stage1_seconds,
        "n": 256,
        "A95": 25,
        "k": 244,
        "P_all": stage1_seconds,
        "C_tail": stage1_seconds,
        "tail_count": 5,
        "tail_max": stage1_seconds,
        "label": "x",
    }
    initial = {"S": 0.003, **{k: v for k, v in statistic.items() if k != "S"}}
    cpu = {"p95_at_measured_p95_attempt_count": 0.003, "sum": 5.0}
    rows = [_failed_pair(), *[_failed_pair() for _ in range(8)]]
    semantics = {
        name: {"implemented": semantics_complete, "validated": semantics_complete}
        for name in script.ENVELOPE_SEMANTICS
    }
    summary = {
        "initial_by_regime": {
            r: {"cpu_seconds": cpu, "projection_statistic": initial} for r in "abc"
        },
        "stage1_by_regime": {
            r: {
                "cpu_seconds": {"p95_at_measured_p95_attempt_count": stage1_seconds, "sum": 3.0},
                "population_cpu_seconds": 3.0,
                "projection_statistic": statistic,
            }
            for r in "abc"
        },
        "prediction_envelopes": {
            "measured_mode_cpu_p95": 0.4,
            "measured_mode_cpu_sum": 25.0,
            "measured_mode_count": 64,
            "rows": [{"mode_cpu_seconds": 0.45}],
            "includes_close_high_curvature": True,
            "complete_approved_path": semantics_complete,
            "scaling_population_complete": True,
            "semantics": semantics,
        },
        "initial_cells_completed": 6144,
        "stage1_seeds_completed": 768,
        "append_jsonl_cpu_seconds": 0.5,
        "campaign_cpu_seconds": 100.0,
        "replay_manifest_verification": {"process_cpu_seconds": 0.02},
        "stage1_scalar_parity": rows,
        "jit_warmup_cpu_seconds": 3.0,
    }
    return config, summary, {"status": "preflight_passed", "progressive_stage_accounting": []}


def test_gate_reasons_are_separate_and_envelope_flag_is_derived(script):
    config, summary, preflight = _projection_fixture(
        script, stage1_seconds=0.02, semantics_complete=False
    )
    result = script._project_full_workload(config, summary, preflight)
    assert result["gate"] == "HOLD"
    assert result["gate_reasons"] == ["prediction_envelope_semantics_incomplete"]
    assert result["performance_band"] in ("GO", "REVIEW")
    assert result["population_complete"] and result["numerical_scientific_parity_passed"]
    assert result["complete_approved_envelope_path"] is False
    config, summary, preflight = _projection_fixture(
        script, stage1_seconds=0.02, semantics_complete=True
    )
    result = script._project_full_workload(config, summary, preflight)
    assert result["gate_reasons"] == [] and result["gate"] == result["performance_band"]
    assert result["complete_approved_envelope_path"] is True
    config, summary, preflight = _projection_fixture(
        script, stage1_seconds=1.0, semantics_complete=True
    )
    result = script._project_full_workload(config, summary, preflight)
    assert result["gate_reasons"] == ["cpu_projection_above_limit"]
    assert result["gate"] == "HOLD"


def test_projection_fails_closed_when_a_stratum_statistic_is_missing(script):
    config, summary, preflight = _projection_fixture(
        script, stage1_seconds=0.02, semantics_complete=True
    )
    summary["stage1_by_regime"]["a"]["projection_statistic"] = None
    with pytest.raises(RuntimeError, match="projection_statistic_missing"):
        script._project_full_workload(config, summary, preflight)


def test_projection_requires_a_supported_close_high_curvature_mode(script):
    config, summary, preflight = _projection_fixture(
        script, stage1_seconds=0.02, semantics_complete=True
    )
    summary["prediction_envelopes"]["includes_close_high_curvature"] = False
    result = script._project_full_workload(config, summary, preflight)
    assert result["population_complete"] is False and result["gate"] == "HOLD"
    config, summary, preflight = _projection_fixture(
        script, stage1_seconds=0.02, semantics_complete=True
    )
    summary["prediction_envelopes"]["complete_approved_path"] = False
    result = script._project_full_workload(config, summary, preflight)
    assert result["complete_approved_envelope_path"] is False and result["gate"] == "HOLD"
