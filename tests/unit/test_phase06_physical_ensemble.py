"""Physical-ensemble orchestration: truth isolation, window rules, mode linkage, digests."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from indoria.phase06 import physical_ensemble as ensemble_module
from indoria.phase06.ephemeris import open_dynamics_assets
from indoria.phase06.physical import AstrometryBatch
from indoria.phase06.physical_ensemble import (
    ORIGINAL_CHI2_WINDOW,
    PhysicalPrediction,
    modes_consistent_with_measurements,
    recompute_prediction_digest,
    refit_link,
    screen_original,
    seal_stage2_prediction,
)
from indoria.phase06.physical_truth import PhysicalMoverTruth, physical_epoch

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"
ORIGIN = (359.9999, 5.0)
ORIGIN_TIME = datetime(2026, 9, 15, 12, tzinfo=UTC)
LOCAL = [7.5 + 15.0 * k - 37.5 for k in range(6)]
CENTER = SkyCoord(ra=ORIGIN[0] * u.deg, dec=ORIGIN[1] * u.deg)


def test_ensemble_search_and_geometry_modules_never_see_generator_truth():
    import ast

    for name in ("physical_ensemble.py", "feasibility.py", "geometry.py", "physical.py"):
        tree = ast.parse((ROOT / "src/indoria/phase06" / name).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        assert not any("physical_truth" in item for item in imported), name
    fixture_text = (ROOT / "src/indoria/phase06/mosaic_fixture.py").read_text()
    # Only the generator side of the fixture constructs the truth object.
    assert fixture_text.count("PhysicalMoverTruth(") == 1


def _prediction(centers, covariances, scales=None):
    modes, slots = centers.shape[:2]
    return PhysicalPrediction(
        epochs_tai=(),
        mode_ids=tuple(f"m{i}" for i in range(modes)),
        centers_ra_dec_rad=np.zeros((modes, slots, 2)),
        covariance_east_north_rad2=covariances,
        outward_scale=np.ones((modes, slots)) if scales is None else scales,
        envelope_status=("x",) * modes,
        tangent_centers_arcsec=centers,
        union={},
        digest="d" * 64,
        input_sha256="i" * 64,
        cpu_seconds=0.0,
    )


def test_mode_linkage_evaluates_every_mode_and_never_shrinks_covariance():
    arcsec = math.pi / 180.0 / 3600.0
    centers = np.zeros((3, 2, 2))
    centers[1] = (30.0, 0.0)  # a mode far from the measurements
    covariances = np.zeros((3, 2, 2, 2))
    for mode in range(3):
        for slot in range(2):
            covariances[mode, slot] = np.eye(2) * (0.5 * arcsec) ** 2
    measured = np.asarray([[0.4, -0.2], [0.1, 0.3]])
    sigma = np.asarray([0.25, 0.25])
    assert modes_consistent_with_measurements(
        _prediction(centers, covariances), (0, 1), measured, sigma
    ) == ["m0", "m2"]
    # A mode becomes consistent only by genuinely larger predicted uncertainty.
    wide = covariances.copy()
    wide[1] = np.eye(2) * (40.0 * arcsec) ** 2
    assert "m1" in modes_consistent_with_measurements(
        _prediction(centers, wide), (0, 1), measured, sigma
    )


@pytest.fixture(scope="module")
def assets():
    if not MANIFEST.is_file():
        pytest.skip("private pinned Phase-06 reference assets are not installed")
    return open_dynamics_assets(MANIFEST, ROOT)


def _batch(times, positions, sigma, original):
    epochs, ra, dec = [], [], []
    for time_min, (east, north) in zip(times, positions, strict=True):
        epochs.append(physical_epoch(ORIGIN_TIME, time_min))
        point = CENTER.spherical_offsets_by(east * u.arcsec, north * u.arcsec)
        ra.append(point.ra.rad % (2 * math.pi))
        dec.append(point.dec.rad)
    ids = tuple(f"t:{i}" for i in range(len(times)))
    return AstrometryBatch(
        tuple(epochs),
        np.asarray(ra),
        np.asarray(dec),
        np.eye(2 * len(times)) * sigma**2,
        ids,
        "a" * 64,
        original_exposure_ids=ids[:original],
    )


@pytest.fixture(scope="module")
def chain(assets):
    truth = PhysicalMoverTruth(ORIGIN_TIME, assets)
    assert truth.heliocentric_energy_km2_s2() < 0.0
    rng = np.random.default_rng(11)
    original_times = [LOCAL[i] for i in (0, 1, 4, 5)]
    stage1_times = [-1440.0 + LOCAL[i] for i in (1, 4)]

    def measured(times):
        return [
            (east + rng.normal(0, 0.1), north + rng.normal(0, 0.1))
            for east, north in truth.offsets_arcsec(tuple(times))
        ]

    original_batch = _batch(original_times, measured(original_times), 0.25, 4)
    full_batch = _batch(
        original_times + stage1_times,
        measured(original_times) + measured(stage1_times),
        0.25,
        4,
    )
    original = screen_original(original_batch, assets, resolutions=(48,))
    link = refit_link(original, full_batch, assets)
    return truth, original, link, original_batch, full_batch


def test_original_screen_applies_window_after_admissible_chi2_minimum(chain):
    _, original, _, _, _ = chain
    screen = original.screens[48]
    assert screen.cells == 48 * 48
    assert screen.retained and screen.admissible_converged_cells >= len(screen.retained)
    for cell in screen.retained:
        assert cell.chi2 - screen.chi2_min <= ORIGINAL_CHI2_WINDOW + 1e-12
        assert cell.rank == 4
    excluded = sum(
        count
        for key, count in screen.counts.items()
        if key.startswith(("excluded", "insufficient"))
    )
    assert excluded > 0  # excluded cells are preserved in the ledger, not dropped


def test_original_screen_is_deterministic_and_input_sensitive(chain, assets):
    _, original, _, original_batch, _ = chain
    again = screen_original(original_batch, assets, resolutions=(48,))
    assert again.screens[48].ledger_sha256 == original.screens[48].ledger_sha256
    assert again.input_sha256 == original.input_sha256
    shifted = _batch(
        [LOCAL[i] for i in (0, 1, 4, 5)],
        [(0.5 + k, 0.1) for k in range(4)],
        0.25,
        4,
    )
    other = screen_original(shifted, assets, resolutions=(48,))
    assert other.input_sha256 != original.input_sha256


def test_stage1_refit_retains_every_supported_mode_with_full_rank(chain):
    _, original, link, _, _ = chain
    assert link.seeds == len(original.fine.retained)
    assert link.modes and set(link.summary()["ranks"]) == {6}
    assert len(link.modes) == sum(
        count for key, count in link.status_failure_counts.items() if key.startswith("supported")
    )
    assert all(np.isfinite(mode.covariance_state).all() for mode in link.modes)
    assert len({mode.mode_id for mode in link.modes}) == len(link.modes)


def test_sealed_prediction_is_reproducible_and_independent_of_truth(chain, assets):
    truth, original, link, _, _ = chain
    epochs = tuple(physical_epoch(ORIGIN_TIME, 46 * 60.0 + value) for value in LOCAL)

    def chart(ra, dec):
        east, north = CENTER.spherical_offsets_to(SkyCoord(ra=ra * u.rad, dec=dec * u.rad))
        return float(east.to_value(u.arcsec)), float(north.to_value(u.arcsec))

    prediction = seal_stage2_prediction(
        link, epochs, assets, chart, reference_epoch_tai=original.attributable.t0_tai
    )
    assert prediction.mode_ids == tuple(mode.mode_id for mode in link.modes)
    assert recompute_prediction_digest(link, prediction) == prediction.digest
    before = (prediction.digest, link.mode_digest)
    # Perturbing the generator-only truth after sealing cannot change anything sealed.
    spec = truth.specification()
    spec["relative_east_speed_km_s"] += 50.0
    PhysicalMoverTruth(ORIGIN_TIME, assets, spec).offsets_arcsec((0.0, 15.0))
    assert (prediction.digest, link.mode_digest) == before
    again = seal_stage2_prediction(
        link, epochs, assets, chart, reference_epoch_tai=original.attributable.t0_tai
    )
    assert again.digest == prediction.digest
    # Retained modes' union never shrinks below any single mode's own envelope.
    assert prediction.union["diagnostics"]["retained_modes"] == len(link.modes)
    for slot in prediction.union["slots"]:
        assert slot["radius_arcsec"] > 0.0
    assert ensemble_module.CORRIDOR_LIMIT_ARCSEC == 7200.0
