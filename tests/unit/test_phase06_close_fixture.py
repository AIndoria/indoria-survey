"""Supported close/high-curvature requirement: gate semantics and the synthetic fixture."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from indoria.phase06 import envelope as env
from indoria.phase06 import envelope_validation as validation
from indoria.phase06.batched_fit import fit_stage1_batch
from indoria.phase06.ephemeris import open_dynamics_assets
from indoria.phase06.physical import (
    BODY_FORCE_ORDER,
    build_attributable,
    propagate_sigma_point_envelope,
    stage1_mode_state_covariance,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/phase06_batched_microbenchmark.py"
ASSET_MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"
NAMED = validation.NAMED_CLOSE_HIGH_CURVATURE_REGIME
FIXTURE_ID = "close_high_curvature_bound_0p02_au"
CLOSE = (NAMED, FIXTURE_ID)
FLOOR = {
    "numerical_floor_delta_r_stage1": 8.443612759454357e-07,
    "numerical_floor_objective_margin_stage1": 0.0,
    "numerical_floor_deltaJ_j_absolute_l2": np.asarray(
        [
            7.210109743353393e-06,
            4.7360343147249575e-06,
            7.4921176558260875e-06,
            5.217738519058804e-06,
            0.0020338324069120177,
            2.8665836817632516e-05,
        ]
    ),
}
RANK_CUTOFF = 4.087155485300988e-06


def _row(regime, status, cost_only, ordinal=0):
    return {
        "ordinal": ordinal,
        "regime": regime,
        "mode_fit_status": status,
        "cost_measurement_mode_unsupported": cost_only,
    }


def test_excluded_cost_measurement_modes_never_satisfy_the_supported_requirement():
    excluded = [_row(NAMED, "excluded", True, i) for i in range(5)]
    assert validation.supported_close_high_curvature_rows(excluded, CLOSE) == []
    # A mislabelled row (status excluded but not flagged) and a flagged "supported" row both fail.
    assert (
        validation.supported_close_high_curvature_rows([_row(NAMED, "excluded", False)], CLOSE)
        == []
    )
    assert (
        validation.supported_close_high_curvature_rows([_row(NAMED, "supported", True)], CLOSE)
        == []
    )
    assert validation.supported_close_high_curvature_rows([{"regime": NAMED}], CLOSE) == []
    # Ordinary regimes never count, however supported.
    assert (
        validation.supported_close_high_curvature_rows(
            [_row("neo_0p05_au", "supported", False)], CLOSE
        )
        == []
    )
    supported = [*excluded, _row(FIXTURE_ID, "supported", False, 9)]
    assert [
        r["ordinal"] for r in validation.supported_close_high_curvature_rows(supported, CLOSE)
    ] == [9]
    assert validation.supported_close_high_curvature_rows([_row(NAMED, "supported", False)], CLOSE)


def _fixture_evidence(**overrides):
    base = {
        "stage1_supported_full_rank_finite_covariance": True,
        "production_path_exercised": True,
        "between_sample_checked": True,
        "between_sample_contained": True,
        "qualifies": True,
    }
    return base | overrides


def _checklist(close_rows, **fixture):
    semantics = {n: {"implemented": True, "validated": True} for n in ("a", "b")}
    return validation.completeness_checklist(
        semantics=semantics,
        measured_mode_count=64,
        required_mode_count=8,
        scaling_population_complete=True,
        close_rows=close_rows,
        fixture=_fixture_evidence(**fixture),
    )


def test_completeness_is_not_derived_from_the_semantic_validators_alone():
    items, complete = _checklist([_row(FIXTURE_ID, "supported", False)])
    assert complete and all(item["satisfied"] for item in items)
    items, complete = _checklist([])  # all six-style validators true, no supported close mode
    assert not complete
    assert [i["condition"] for i in items if not i["satisfied"]] == [
        "supported_close_high_curvature_mode_present"
    ]
    for key, condition in (
        (
            "stage1_supported_full_rank_finite_covariance",
            "close_mode_stage1_supported_full_rank_finite_covariance",
        ),
        ("production_path_exercised", "close_mode_production_envelope_path_exercised"),
        ("between_sample_contained", "close_mode_between_sample_containment_checked"),
        ("qualifies", "close_mode_qualifies_objectively"),
    ):
        items, complete = _checklist([_row(FIXTURE_ID, "supported", False)], **{key: False})
        assert not complete
        assert [i["condition"] for i in items if not i["satisfied"]] == [condition]


@pytest.fixture(scope="module")
def dynamics():
    if not ASSET_MANIFEST.is_file():
        pytest.skip("private pinned Phase-06 reference assets are not installed")
    return open_dynamics_assets(ASSET_MANIFEST, ROOT)


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("phase06_bench_close_fixture_tests", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_supported_close_high_curvature_fixture_runs_the_production_envelope_path(bench, dynamics):
    config = json.loads(bench.CONFIG_PATH.read_text())
    fixture = config["close_high_curvature_supported_fixture"]
    assert fixture["regime_id"] == FIXTURE_ID
    assert set(config["synthetic_regimes"]) == {"main_belt_like", NAMED, "neo_0p05_au"}
    sha = bench._sha256_file(bench.CONFIG_PATH)
    _, original, full = bench._previous_helpers()._make_batch(
        FIXTURE_ID, fixture["settings"], config, dynamics, sha
    )
    attributable = build_attributable(original, dynamics)
    fine_ranges = np.geomspace(0.01, 50.0, 256)
    fine_rates = np.linspace(-80.0, 80.0, 256)
    pairs = [(0, 102), (0, 119)]  # members of the frozen Stage-I seed axes
    seeds = tuple(
        bench.seed_state(attributable, float(fine_ranges[i]), float(fine_rates[j]), dynamics)
        for i, j in pairs
    )
    work = fit_stage1_batch(
        full, attributable, seeds, dynamics, relative_rank_cutoff=RANK_CUTOFF, **FLOOR
    )
    scale = np.asarray(
        [
            bench.ARCSEC_RAD,
            bench.ARCSEC_RAD,
            bench.ARCSEC_RAD / 3600.0,
            bench.ARCSEC_RAD / 3600.0,
            1.0,
            1.0,
        ]
    )
    t0 = Time(config["t0_tai"], scale="tai")
    hours = tuple(t0 + TimeDelta(h * 3600.0, format="sec") for h in range(-48, 49))
    gm = np.asarray([dynamics.gm_km3_s2[b] for b in BODY_FORCE_ORDER])
    record = work.records[0]
    assert record.status == "supported" and record.rank == 6
    assert record.covariance is not None and np.isfinite(record.covariance).all()
    parameters = bench._chart_seed_parameters(seeds[0], attributable, dynamics)
    parameters = parameters + record.parameters_scaled * scale
    state, covariance = stage1_mode_state_covariance(
        attributable, parameters, record.covariance, dynamics
    )
    mode = propagate_sigma_point_envelope(state, covariance, hours, dynamics)
    block = env.mode_block_envelope(mode, gm, 3600.0, 48, 54)
    # A genuine output of the approved algorithm, not a missing-mode artefact.
    assert block.rectangle is not None
    assert block.status in {"certified", "unavailable"}
    hourly = tuple(t0 + TimeDelta(h * 3600.0, format="sec") for h in range(-4, 5))
    fine = tuple(t0 + TimeDelta(m * 600.0, format="sec") for m in range(-24, 25))
    coarse = propagate_sigma_point_envelope(state, covariance, (t0, *hourly), dynamics)
    dense = propagate_sigma_point_envelope(state, covariance, (t0, *fine), dynamics)
    coarse = dataclasses.replace(coarse, samples=coarse.samples[1:])
    dense = dataclasses.replace(dense, samples=dense.samples[1:])
    check = validation.fine_sample_containment(coarse, dense, gm, 4)
    assert check["checked"] > 0 and check["contained"]
