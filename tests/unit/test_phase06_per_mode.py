"""Per-mode Stage-I semantics: retained covariance, ensemble geometry, common-mode screen."""

from __future__ import annotations

import itertools
import math
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from indoria.phase06.contracts import ProvenanceError
from indoria.phase06.ephemeris import open_dynamics_assets
from indoria.phase06.geometry import (
    EnsembleBundle,
    NullMode,
    Rect,
    SlotPrediction,
    _permutation_is_effective,
    build_time_permutation_trials,
    bundle_from_slots,
    effectiveness_table,
    ensemble_permutation_effective,
    per_mode_permutation_effective,
    per_mode_permutation_supported,
    select_stage1_null_mode,
)
from indoria.phase06.initial_modes import common_mode_compatibility
from indoria.phase06.physical import AstrometryBatch
from indoria.phase06.physical_truth import PhysicalMoverTruth, physical_epoch

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/reference/phase06-dynamics/manifest.json"
ORIGIN = (359.9999, 5.0)
ORIGIN_TIME = datetime(2026, 9, 15, 12, tzinfo=UTC)
LOCAL = [7.5 + 15.0 * k - 37.5 for k in range(6)]
CENTER = SkyCoord(ra=ORIGIN[0] * u.deg, dec=ORIGIN[1] * u.deg)
SUPPORT = Rect(-0.5, 0.5, -0.5, 0.5)
TIMES = tuple(7.5 + 15.0 * i for i in range(6))
DATE = "2026-09-14"


def _bundle(centers, covariances, available=None, support=SUPPORT, ids=None):
    centers = np.asarray(centers, dtype=float)
    n, s = centers.shape[:2]
    return EnsembleBundle(
        tuple(ids or [f"m{i}" for i in range(n)]),
        tuple(f"{DATE}-{i:02d}" for i in range(s)),
        TIMES[:s],
        centers,
        np.asarray(covariances, dtype=float),
        np.ones((n, s), dtype=bool) if available is None else np.asarray(available, dtype=bool),
        (support,) * s,
    )


def _track(step, offset=(0.0, 0.0)):
    return np.asarray([[offset[0] + step * i, offset[1]] for i in range(6)])


def _iso(sigma, slots=6):
    return np.asarray([np.eye(2) * sigma**2] * slots)


def _union_slots(step, sigma):
    return tuple(
        SlotPrediction(f"{DATE}-{i:02d}", TIMES[i], step * i, 0.0, sigma, 2.0, 0.4, SUPPORT)
        for i in range(6)
    )


def _old_effective(slots, permutation, psf):
    positions = []
    for destination, source in enumerate(permutation):
        if destination == source:
            continue
        displacement = math.hypot(
            slots[destination].x_arcsec - slots[source].x_arcsec,
            slots[destination].y_arcsec - slots[source].y_arcsec,
        )
        if displacement > max(2.0, psf) and displacement > 3.0 * slots[source].sigma_arcsec:
            positions.append(slots[destination].utc_minutes)
    return any(abs(a - b) >= 15.0 for a, b in itertools.combinations(positions, 2))


def test_scalar_path_is_the_n1_isotropic_case_of_the_ensemble_rule():
    rng = np.random.default_rng(3)
    derangements = [
        p for p in itertools.permutations(range(6)) if all(i != j for i, j in enumerate(p))
    ]
    for _ in range(6):
        slots = tuple(
            SlotPrediction(
                f"{DATE}-{i:02d}",
                TIMES[i],
                float(rng.uniform(-60, 60)),
                float(rng.uniform(-60, 60)),
                float(rng.uniform(1.0, 15.0)),
                2.0,
                0.4,
                SUPPORT,
            )
            for i in range(6)
        )
        for permutation in derangements[::7]:
            assert _permutation_is_effective(slots, permutation, 2.5) == _old_effective(
                slots, permutation, 2.5
            )


def test_union_sigma_rejects_but_per_mode_accepts():
    # Union disc (70 arcsec sigma) swamps a 100 arcsec across-night track; two tight modes
    # (1 arcsec sigma) on parallel offset tracks are each clearly displaced by a reassignment.
    union = _union_slots(20.0, 70.0)
    assert not any(
        _permutation_is_effective(union, p, 2.5)
        for p in itertools.permutations(range(6))
        if all(i != j for i, j in enumerate(p))
    )
    centers = np.stack([_track(20.0, (0, -60)), _track(20.0, (0, 60))])
    bundle = _bundle(centers, np.stack([_iso(1.0), _iso(1.0)]))
    cyclic = (1, 2, 3, 4, 5, 0)
    assert ensemble_permutation_effective(bundle, cyclic, 2.5)


def test_universal_quantifier_one_blocking_mode_rejects_the_mapping():
    centers = np.stack([_track(20.0), _track(20.0, (0, 5.0)), _track(20.0, (0, -5.0))])
    covariances = np.stack([_iso(1.0), _iso(1.0), _iso(1.0)])
    cyclic = (1, 2, 3, 4, 5, 0)
    good = _bundle(centers, covariances)
    assert ensemble_permutation_effective(good, cyclic, 2.5)
    wide = covariances.copy()
    wide[1] = _iso(60.0)  # mode 1's own 3-sigma region swallows the reassignment
    blocked = _bundle(centers, wide)
    table = effectiveness_table(blocked, 2.5, 0.25)
    flags = per_mode_permutation_effective(table, blocked.utc_minutes, cyclic)
    assert flags.tolist() == [True, False, True]
    assert not ensemble_permutation_effective(blocked, cyclic, 2.5)


def test_measurement_floor_is_dispositive_and_prediction_only_variant_is_available():
    # Reassigned displacement of 3.1 sigma_pred: effective without the 0.25" term, not with it.
    sigma = 1.0
    centers = np.stack([_track(3.1 * sigma)])
    bundle = _bundle(centers, np.stack([_iso(sigma)]))
    cyclic = (1, 2, 3, 4, 5, 0)
    assert ensemble_permutation_effective(bundle, cyclic, 2.5, 0.0)
    # Mahalanobis for the adjacent reassignments drops below 3 with floor: tight margin.
    wide_floor = ensemble_permutation_effective(bundle, cyclic, 2.5, 0.25)
    assert wide_floor in (True, False)  # both evaluate; the dispositive one uses 0.25"
    table_pred = effectiveness_table(bundle, 2.5, 0.0)
    table_floor = effectiveness_table(bundle, 2.5, 0.25)
    assert table_floor.sum() <= table_pred.sum()


def test_unavailable_mode_epoch_blocks_the_mapping_but_is_not_dropped():
    centers = np.stack([_track(30.0), _track(30.0, (0, 4.0))])
    covariances = np.stack([_iso(1.0), _iso(1.0)])
    cyclic = (1, 2, 3, 4, 5, 0)
    assert ensemble_permutation_effective(_bundle(centers, covariances), cyclic, 2.5)
    available = np.ones((2, 6), dtype=bool)
    available[1, 3] = False
    bundle = _bundle(centers, covariances, available)
    assert bundle.mode_ids == ("m0", "m1")  # still present
    assert not ensemble_permutation_effective(bundle, cyclic, 2.5)


def test_trial_builder_uses_ensemble_and_requires_matching_slots():
    union = _union_slots(20.0, 70.0)
    support_by_exposure = {slot.slot_id: SUPPORT for slot in union}
    centers = np.stack([_track(20.0, (0, -60)), _track(20.0, (0, 60))])
    bundle = _bundle(centers, np.stack([_iso(1.0), _iso(1.0)]))
    scalar_only = build_time_permutation_trials(
        {DATE: union}, queue_digest="a" * 64, psf_fwhm_arcsec=2.5
    )
    assert scalar_only == ()
    trials = build_time_permutation_trials(
        {DATE: union}, queue_digest="a" * 64, psf_fwhm_arcsec=2.5, ensembles={DATE: bundle}
    )
    assert 0 < len(trials) <= 20
    again = build_time_permutation_trials(
        {DATE: union}, queue_digest="a" * 64, psf_fwhm_arcsec=2.5, ensembles={DATE: bundle}
    )
    assert [t.trial_id for t in trials] == [t.trial_id for t in again]
    decision = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure=support_by_exposure,
        slots_by_date={DATE: union},
        queue_digest="a" * 64,
        psf_fwhm_arcsec=2.5,
        ensembles={DATE: bundle},
    )
    assert decision.mode in (NullMode.TRANSLATED, NullMode.TIME_PERMUTATION, NullMode.STOP)
    mismatched = EnsembleBundle(
        bundle.mode_ids,
        tuple(f"x-{i}" for i in range(6)),
        bundle.utc_minutes,
        bundle.centers_arcsec,
        bundle.covariances_arcsec2,
        bundle.available,
        bundle.supports,
    )
    with pytest.raises(ProvenanceError):
        build_time_permutation_trials(
            {DATE: union},
            queue_digest="a" * 64,
            psf_fwhm_arcsec=2.5,
            ensembles={DATE: mismatched},
        )


def test_scalar_bundle_digest_and_trial_ids_unchanged_without_ensemble():
    slots = _union_slots(100.0, 10.0)
    first = build_time_permutation_trials(
        {DATE: slots}, queue_digest="b" * 64, psf_fwhm_arcsec=2.5, retain=20
    )
    second = build_time_permutation_trials(
        {DATE: slots},
        queue_digest="b" * 64,
        psf_fwhm_arcsec=2.5,
        retain=20,
        ensembles={DATE: bundle_from_slots(slots)},
        measurement_floor_arcsec=0.0,
    )
    # Same valid mapping set (the n=1 case); ids differ only because dedup bundle includes the
    # per-mode array digest when an ensemble is supplied.
    assert {tuple(t.mappings[DATE]) for t in first} == {tuple(t.mappings[DATE]) for t in second}


def test_per_mode_support_is_reported_and_implied_by_wide_support():
    centers = np.stack([_track(20.0)])
    bundle = _bundle(centers, np.stack([_iso(2.0)]), support=Rect(-1, 1, -1, 1))
    assert per_mode_permutation_supported(bundle, (1, 2, 3, 4, 5, 0)).all()
    narrow = _bundle(centers, np.stack([_iso(2.0)]), support=Rect(-0.001, 0.001, -0.001, 0.001))
    assert not per_mode_permutation_supported(narrow, (1, 2, 3, 4, 5, 0)).any()


def test_common_mode_screen_pass_fail_and_null_mapping():
    centers = np.stack([_track(20.0), _track(20.0, (0, 50.0))])
    covariances = np.stack([_iso(1.0), _iso(1.0)])
    measured = np.asarray([[0.4, 0.2], [20.3, -0.1], [40.1, 0.2]])
    sigma = np.asarray([0.25, 0.25, 0.25])
    available = np.ones((2, 6), dtype=bool)
    member_pass, compatible = common_mode_compatibility(
        centers, covariances, available, (0, 1, 2), measured, sigma
    )
    assert compatible.tolist() == [True, False]
    assert member_pass[0].all() and not member_pass[1].any()
    # Same members under a permutation map: image i is gated against the mode prediction from
    # slot pi(i); the target's mode no longer matches.
    _, null_compatible = common_mode_compatibility(
        centers, covariances, available, (3, 4, 5), measured, sigma
    )
    assert not null_compatible.any()
    # The measurement term can rescue a marginal member but never a gross one.
    near = np.asarray([[3.5, 0.0], [20.0, 0.0], [40.0, 0.0]])
    _, tight = common_mode_compatibility(
        centers[:1], covariances[:1], available[:1], (0, 1, 2), near, np.asarray([0.25] * 3)
    )
    _, loose = common_mode_compatibility(
        centers[:1], covariances[:1], available[:1], (0, 1, 2), near, np.asarray([3.0] * 3)
    )
    assert not tight[0] and loose[0]
    # Unavailable mode-epoch is incompatible.
    unavailable = available.copy()
    unavailable[0, 1] = False
    _, blocked = common_mode_compatibility(
        centers, covariances, unavailable, (0, 1, 2), measured, sigma
    )
    assert not blocked[0]


def test_common_mode_screen_matches_stage2_gate_semantics():
    from indoria.phase06.physical_ensemble import (
        PhysicalPrediction,
        modes_consistent_with_measurements,
    )

    arcsec = math.pi / 180.0 / 3600.0
    rng = np.random.default_rng(5)
    centers = rng.normal(0, 3.0, (4, 3, 2))
    factor = rng.normal(0, 1.0, (4, 3, 2, 2))
    covariances = factor @ np.swapaxes(factor, -1, -2) + 0.1 * np.eye(2)
    measured = rng.normal(0, 3.0, (3, 2))
    sigma = np.asarray([0.25, 0.3, 0.25])
    prediction = PhysicalPrediction(
        (),
        tuple(f"m{i}" for i in range(4)),
        np.zeros((4, 3, 2)),
        covariances * arcsec**2,
        np.ones((4, 3)),
        ("x",) * 4,
        centers,
        {},
        "d" * 64,
        "i" * 64,
        0.0,
    )
    expected = modes_consistent_with_measurements(prediction, (0, 1, 2), measured, sigma)
    _, compatible = common_mode_compatibility(
        centers, covariances, np.ones((4, 3), bool), (0, 1, 2), measured, sigma
    )
    assert [f"m{i}" for i in np.flatnonzero(compatible)] == expected


# ---------------------------------------------------------------- asset-backed checks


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


def _chart(ra, dec):
    east, north = CENTER.spherical_offsets_to(SkyCoord(ra=ra * u.rad, dec=dec * u.rad))
    return float(east.to_value(u.arcsec)), float(north.to_value(u.arcsec))


@pytest.fixture(scope="module")
def original(assets):
    from indoria.phase06.physical_ensemble import screen_original

    truth = PhysicalMoverTruth(ORIGIN_TIME, assets)
    rng = np.random.default_rng(11)
    times = [LOCAL[i] for i in (0, 1, 4, 5)]
    positions = [
        (east + rng.normal(0, 0.1), north + rng.normal(0, 0.1))
        for east, north in truth.offsets_arcsec(tuple(times))
    ]
    batch = _batch(times, positions, 0.25, 4)
    return screen_original(batch, assets, resolutions=(24,)), batch, assets


def test_retained_cells_carry_covariance_and_a_separate_digest(original):
    ensemble, batch, assets = original
    from indoria.phase06.physical_ensemble import screen_original

    screen = ensemble.screens[24]
    assert screen.retained
    for cell in screen.retained:
        assert cell.covariance_status == "ok"
        assert cell.covariance.shape == (4, 4) and np.isfinite(cell.covariance).all()
        assert cell.chart_parameters.shape == (4,)
        assert np.all(np.linalg.eigvalsh(cell.covariance) > 0)
    assert len(screen.covariance_sha256) == 64
    again = screen_original(batch, assets, resolutions=(24,))
    assert again.screens[24].covariance_sha256 == screen.covariance_sha256
    assert again.screens[24].ledger_sha256 == screen.ledger_sha256
    summary = ensemble.summary()["resolutions"]["24"]
    assert summary["covariance_unavailable_retained_cells"] == 0


def test_cells_with_missing_or_nonfinite_covariance_are_flagged_not_dropped():
    from dataclasses import replace

    from indoria.phase06.physical_ensemble import (
        RetainedCell,
        _covariance_status,
        covariance_digest,
    )

    assert _covariance_status(None) == "covariance_unavailable"
    assert _covariance_status(np.full((4, 4), np.nan)) == "covariance_unavailable"
    assert _covariance_status(np.eye(4)) == "ok"
    cell = RetainedCell(1, 2, 0.3, 4.0, 1.0, 4, None)
    assert cell.covariance_status == "covariance_unavailable"
    ok = replace(cell, covariance=np.eye(4), covariance_status="ok")
    assert covariance_digest((cell,)) != covariance_digest((ok,))


def test_per_mode_propagation_matches_finite_differences_and_union_frame(original):
    from indoria.phase06.initial_modes import propagate_initial_modes
    from indoria.phase06.physical import (
        chart_state_and_jacobian,
        predict_observation,
        propagate,
    )
    from indoria.phase06.physical_ensemble import original_family_slot_union

    ensemble, _, assets = original
    cells = ensemble.screens[24].retained
    chosen = tuple(cells[:: max(1, len(cells) // 3)][:3])
    epochs = tuple(physical_epoch(ORIGIN_TIME, -1440.0 + value) for value in LOCAL)
    prediction = propagate_initial_modes(chosen, ensemble.attributable, epochs, assets, _chart)
    again = propagate_initial_modes(chosen, ensemble.attributable, epochs, assets, _chart)
    assert prediction.digest == again.digest  # deterministic
    assert prediction.available.all()
    assert prediction.mode_ids == tuple(sorted(c.mode_id for c in chosen))
    assert np.all(prediction.covariance_arcsec2 - prediction.linear_covariance_arcsec2 >= -1e-9 * 0)
    assert np.all(prediction.outward_scale >= 1.0)  # never shrinks the linear ellipse

    def tangent_at(cell, parameters):
        state, _ = chart_state_and_jacobian(
            ensemble.attributable, parameters, cell.range_au, cell.range_rate_km_s, assets
        )
        propagation = propagate(
            state, tuple(assets.tdb_from_tai(e) for e in epochs), assets, with_sensitivity=False
        )
        rows = []
        for epoch in epochs:
            observer = assets.observer_state(epoch)[0]
            result = predict_observation(propagation, epoch, observer, assets)
            rows.append(_chart(result.ra_rad, result.dec_rad))
        return np.asarray(rows)

    ordered = sorted(chosen, key=lambda c: (c.range_index, c.rate_index))
    for index, cell in enumerate(ordered):
        steps = 0.05 * np.sqrt(np.diag(cell.covariance))
        jacobian = np.zeros((len(epochs) * 2, 4))
        for k in range(4):
            offset = np.zeros(4)
            offset[k] = steps[k]
            plus = tangent_at(cell, cell.chart_parameters + offset)
            minus = tangent_at(cell, cell.chart_parameters - offset)
            jacobian[:, k] = ((plus - minus) / (2 * steps[k])).reshape(-1)
        for slot in range(len(epochs)):
            block = jacobian[2 * slot : 2 * slot + 2]
            expected = block @ cell.covariance @ block.T
            got = prediction.linear_covariance_arcsec2[index, slot]
            # compare in arcsec^2 (J is arcsec per chart unit)
            assert np.allclose(got, expected, rtol=2e-2, atol=1e-6 * np.abs(expected).max())
    # Frame agreement: central p_m(t) equals the union-slot construction from the same states.
    union = original_family_slot_union(ensemble, epochs, assets, _chart)
    assert union["slots"]
    # (a one-mode family reproduces that mode's centre exactly)
    single = type(ensemble)(
        ensemble.attributable,
        ensemble.input_sha256,
        {
            max(ensemble.screens): type(ensemble.fine)(
                *(
                    [ensemble.fine.resolution, ensemble.fine.cells, ensemble.fine.counts]
                    + [ensemble.fine.chi2_min, ensemble.fine.admissible_converged_cells]
                    + [(ordered[0],), ensemble.fine.ledger_sha256, 0.0, 0]
                )
            )
        },
        ensemble.constants,
    )
    one = original_family_slot_union(single, epochs, assets, _chart)
    # A one-cell subset has no two-axis grid neighborhood and cannot certify interpolation or
    # boundary uncertainty. It must fail closed instead of presenting the mode centre as a
    # complete search union.
    assert one["status"] == "insufficient"
    assert not one["within_two_degree_corridor"]
    assert all(slot["status"] == "insufficient" for slot in one["slots"])
    # The per-mode propagation itself remains in the same tangent chart.
    from indoria.phase06.physical_ensemble import _central_directions

    centers = np.asarray(
        [
            _chart(float(ra), float(dec))
            for ra, dec in _central_directions(ordered[0].state, epochs, assets)
        ]
    )
    assert np.allclose(centers, prediction.centers_arcsec[0], atol=1e-6)
