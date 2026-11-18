"""Compiled (A1-A4) production-path self-tests and named regressions."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from indoria.phase06 import compiled as compiled_module
from indoria.phase06 import compiled_selftest as selftest
from indoria.phase06.batched import integrate_batched
from indoria.phase06.batched_fit import fit_initial_range_row, fit_stage1_batch
from indoria.phase06.contracts import SchemaError
from indoria.phase06.ephemeris import AU_KM, open_dynamics_assets
from indoria.phase06.physical import build_attributable

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/phase06_batched_microbenchmark.py"
ASSET_MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"

# Frozen attempt-15 values (planning evidence attempt-15-preflight-passed-timed-hold).
DELTA_R_STAGE1 = 8.443612759454357e-07
DELTA_J = np.asarray(
    [
        7.210109743353393e-06,
        4.7360343147249575e-06,
        7.4921176558260875e-06,
        5.217738519058804e-06,
        0.0020338324069120177,
        2.8665836817632516e-05,
    ]
)
RANK_CUTOFF = 4.087155485300988e-06
DELTA_R_INITIAL = 4.976980019937951e-07
FLOOR = {
    "numerical_floor_delta_r_stage1": DELTA_R_STAGE1,
    "numerical_floor_objective_margin_stage1": 0.0,
    "numerical_floor_deltaJ_j_absolute_l2": DELTA_J,
}


@pytest.fixture(scope="module")
def dynamics():
    if not ASSET_MANIFEST.is_file():
        pytest.skip("private pinned Phase-06 reference assets are not installed")
    return open_dynamics_assets(ASSET_MANIFEST, ROOT)


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("phase06_bench_compiled_tests", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def regimes(bench, dynamics):
    config = json.loads(bench.CONFIG_PATH.read_text())
    scenarios = bench._scenarios(config, dynamics, bench._sha256_file(bench.CONFIG_PATH))
    return config, scenarios


def _stage1_population(bench, dynamics, regimes, regime: str, pairs=None):
    config, scenarios = regimes
    _, original, full = scenarios[regime]
    attributable = build_attributable(original, dynamics)
    fine_ranges = np.geomspace(0.01, 50.0, 256)
    fine_rates = np.linspace(-80.0, 80.0, 256)
    axis = [int(v) for v in config["stage1_seeds"]["indices_per_axis"]]
    if pairs is None:
        pairs = [(ri, rri) for ri in axis for rri in axis]
    seeds = tuple(
        bench.seed_state(attributable, float(fine_ranges[ri]), float(fine_rates[rri]), dynamics)
        for ri, rri in pairs
    )
    return full, attributable, pairs, seeds


def test_numba_environment_is_single_thread_and_recorded():
    observed = compiled_module.require_single_thread()
    assert set(observed.values()) == {"1"}
    identity = compiled_module.environment_identity()
    assert identity["numba"] == "0.68.1" and identity["llvmlite"] == "0.50.0"
    assert identity["kernel_flags"] == {
        "cache": True,
        "fastmath": False,
        "parallel": False,
        "nopython": True,
    }
    assert identity["cpu_isa_flags"] and identity["numpy_blas"]


def test_missing_numba_fails_closed_instead_of_selecting_numpy():
    code = (
        "import sys; sys.modules['numba'] = None\n"
        "try:\n"
        "    import indoria.phase06.batched\n"
        "except RuntimeError as error:\n"
        "    print('FAILED_CLOSED', error)\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        env={"PATH": "", "PYTHONPATH": str(ROOT / "src"), "HOME": str(Path.home())},
        check=False,
    )
    assert "FAILED_CLOSED numba is required" in result.stdout, result.stderr


def test_a2_scalar_rhs_is_bitwise_equal_including_typed_failures(dynamics):
    result = selftest.scalar_rhs_bitwise_selftest(dynamics, selftest.scalar_rhs_cases(dynamics))
    assert result["cases"] > 250
    assert result["typed_failures_matched"] >= 4
    assert result["violations"] == []
    assert result["passed"]


def test_a1_integrator_matches_numpy_reference_decisions(dynamics):
    rng = np.random.default_rng(20261118)
    count = 12
    sun, _ = dynamics.body_state(10, (2461300.5, 0.0))
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    radius = np.geomspace(0.05, 40.0, count)[:, None] * AU_KM
    position = sun + radius * direction
    velocity = rng.normal(size=(count, 3)) * 5.0
    jd1 = np.full(count, 2461300.5)
    jd2 = np.zeros(count)
    sens = np.repeat(np.eye(6)[None, :, :4], count, axis=0)
    low = np.linspace(-9e4, -2e4, count)
    high = np.linspace(2e4, 9e4, count)
    compiled = integrate_batched(position, velocity, jd1, jd2, sens, low, high, dynamics)
    with compiled_module.reference_implementation():
        reference = integrate_batched(position, velocity, jd1, jd2, sens, low, high, dynamics)
    assert np.array_equal(compiled.selected_factors, reference.selected_factors)
    assert compiled.fallback_indices == reference.fallback_indices
    assert compiled.refinement_counts == reference.refinement_counts
    assert compiled.rhs_calls == reference.rhs_calls
    seconds = np.linspace(low.max() * 0.5, high.min() * 0.5, count)
    got, got_sens = compiled.sample(seconds, allow_fallback=True)
    ref, ref_sens = reference.sample(seconds, allow_fallback=True)
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.allclose(got_sens, ref_sens, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_a1_singular_state_raises_the_validated_typed_failure(dynamics):
    sun, _ = dynamics.body_state(10, (2461300.5, 0.0))
    args = (
        sun.reshape(1, 3),
        np.zeros((1, 3)),
        np.asarray([2461300.5]),
        np.asarray([0.0]),
        None,
        np.asarray([-100.0]),
        np.asarray([100.0]),
        dynamics,
    )
    with pytest.raises(FloatingPointError, match="physical_singularity") as compiled_error:
        integrate_batched(*args)
    with compiled_module.reference_implementation(), pytest.raises(FloatingPointError) as ref:
        integrate_batched(*args)
    assert str(compiled_error.value) == str(ref.value)


def test_shadow_comparison_stage1_and_initial_paths(bench, dynamics, regimes):
    full, attributable, _pairs, seeds = _stage1_population(
        bench,
        dynamics,
        regimes,
        "near_0p0102_au_extreme_rate",
        pairs=[(0, 0), (51, 51), (221, 204)],
    )
    with selftest.ShadowComparison(DELTA_R_STAGE1, DELTA_J, RANK_CUTOFF) as shadow:
        fit_stage1_batch(
            full, attributable, seeds, dynamics, relative_rank_cutoff=RANK_CUTOFF, **FLOOR
        )
        _, original, _full = regimes[1]["near_0p0102_au_extreme_rate"]
        fit_initial_range_row(
            original,
            attributable,
            0.5,
            np.linspace(-80.0, 80.0, 8),
            dynamics,
            relative_rank_cutoff=RANK_CUTOFF,
            numerical_floor_delta_r=DELTA_R_INITIAL,
        )
    summary = shadow.summary()
    assert summary["calls"] > 10 and summary["cells"] > 30
    assert summary["violations"] == []
    assert summary["passed"]


NAMED = {
    ("neo_0p05_au", 51, 170): ("supported", None, 6, "converged_numerical_floor", 25, 20),
    ("near_0p0102_au_extreme_rate", 221, 204): (
        "excluded",
        "unbound_heliocentric_energy_at_e0",
        6,
        "converged_numerical_floor",
        10,
        10,
    ),
}


@pytest.mark.parametrize("regime", ["neo_0p05_au", "near_0p0102_au_extreme_rate"])
def test_named_regressions_on_the_frozen_timed_population(bench, dynamics, regimes, regime):
    full, attributable, pairs, seeds = _stage1_population(bench, dynamics, regimes, regime)
    work = fit_stage1_batch(
        full, attributable, seeds, dynamics, relative_rank_cutoff=RANK_CUTOFF, **FLOOR
    )
    by_pair = dict(zip(pairs, work.records, strict=True))
    for (name, ri, rri), expected in NAMED.items():
        if name != regime:
            continue
        record = by_pair[(ri, rri)]
        got = (
            record.status,
            record.failure,
            record.rank,
            record.convergence,
            record.attempted_steps,
            record.accepted_steps,
        )
        assert got == expected, (name, ri, rri)
    if regime == "neo_0p05_au":
        record = by_pair[(34, 204)]
        assert (record.status, record.rank) == ("supported", 6)
        assert (record.convergence, record.attempted_steps, record.accepted_steps) in {
            ("converged_numerical_floor", 10, 10),
            ("ordinary", 9, 9),
        }


def test_compiled_kernel_status_codes_map_to_existing_exceptions():
    assert (
        compiled_module.OBSERVATION_MESSAGES[8] == "predicted_direction_outside_observation_chart"
    )
    assert issubclass(SchemaError, Exception)


def test_batch_composition_digest_is_deterministic_and_composition_sensitive(
    bench, dynamics, regimes
):
    full, attributable, _pairs, seeds = _stage1_population(
        bench, dynamics, regimes, "neo_0p05_au", pairs=[(0, 0), (51, 51), (119, 119)]
    )

    def fit(subset):
        return fit_stage1_batch(
            full, attributable, subset, dynamics, relative_rank_cutoff=RANK_CUTOFF, **FLOOR
        )

    first, second, other = fit(seeds), fit(seeds), fit(seeds[:2])
    assert first.batch_composition_digest == second.batch_composition_digest
    assert len(first.batch_composition_digest) == 64
    assert first.batch_composition_digest != other.batch_composition_digest
    assert first.maximum_batch_size == 3 and other.maximum_batch_size == 2
    assert "original index order" in first.batch_formation_policy


def test_scalar_fallback_cpu_is_recorded_for_the_triggering_trajectory(monkeypatch):
    import time
    from types import SimpleNamespace

    from indoria.phase06 import batched_fit as module

    def slow_fallback(*_args, **_kwargs):
        end = time.process_time() + 0.005
        while time.process_time() < end:
            pass
        return (np.zeros(8), np.zeros((8, 6)), None, np.zeros(8), 3, 1, 1)

    monkeypatch.setattr(module, "_evaluate_stage1_parameters", slow_fallback)
    batch = SimpleNamespace(
        _phase06_is_stage1=True,
        _phase06_fallback_parameters={1: np.zeros(6)},
        _phase06_attributable=None,
        _phase06_parameter_scale=np.ones(6),
    )
    propagation = SimpleNamespace(
        fallback_indices=(1,),
        rhs_calls=0,
        refinement_counts={},
        selected_factors=np.ones(2, dtype=np.int64),
    )
    observed = (None, None, None, np.eye(8), ())
    module._finish_prediction(
        batch,
        4,
        [None, None],
        None,
        observed,
        propagation,
        np.full((2, 8), np.nan),
        np.full((2, 8, 6), np.nan),
        np.asarray([0]),
        0,
        6,
    )
    assert set(batch._phase06_fallback_cpu) == {1}
    assert batch._phase06_fallback_cpu[1] >= 0.004
