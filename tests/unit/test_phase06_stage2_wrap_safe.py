"""Stage-II prediction union: branch-representation invariance (focused conformance tests)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.time import Time

import indoria.phase06.physical_ensemble as pe

FULL_TURN = 360.0 * 3600.0
EPOCHS = tuple(Time(2461000.0 + 0.01 * k, format="jd", scale="tai") for k in range(3))


def _link(n_modes):
    modes = tuple(
        SimpleNamespace(mode_id=f"m{i}", state=np.zeros(6), covariance_state=np.eye(6))
        for i in range(n_modes)
    )
    return SimpleNamespace(
        modes=modes, input_sha256="i" * 64, original_input_sha256="o" * 64, mode_digest="d" * 64
    )


def _install(monkeypatch, east_by_mode_slot, north=0.0, sigma_arcsec=1.0):
    """Fake propagation: the 'sample' carries its own tangent east so the chart is controlled."""
    calls = iter(range(10**6))

    def fake_propagate(state, cov, epochs, assets):
        mode = next(calls) % len(east_by_mode_slot)
        samples = []
        for slot in range(len(epochs) - 1):
            samples.append(
                SimpleNamespace(
                    center_ra_rad=float(mode),
                    center_dec_rad=float(slot),
                    covariance_east_north_rad2=np.eye(2) * (sigma_arcsec * pe.ARCSEC_RAD) ** 2,
                    outward_scale=1.0,
                )
            )
        return SimpleNamespace(samples=[None, *samples], status="ok")

    monkeypatch.setattr(pe, "propagate_sigma_point_envelope", fake_propagate)

    def chart(ra, dec):
        return float(east_by_mode_slot[int(ra)][int(dec)]), float(north) + 0.0

    return chart


def _run(monkeypatch, east):
    east = np.asarray(east, dtype=np.float64)
    chart = _install(monkeypatch, east)
    return pe.seal_stage2_prediction(
        _link(east.shape[0]), EPOCHS, None, chart, reference_epoch_tai=EPOCHS[0]
    )


def _union_numbers(prediction):
    return [
        (slot["center_arcsec"][0] % FULL_TURN, slot["center_arcsec"][1], slot["radius_arcsec"])
        for slot in prediction.union["slots"]
    ]


def test_branch_crossing_compact_family_stays_compact(monkeypatch):
    # Modes straddle the +/-180 deg cut: raw min/max would span ~360 deg.
    half = 180.0 * 3600.0
    east = [[half - 5.0, half - 4.0], [-half + 5.0, -half + 4.0], [half - 2.0, half - 1.0]]
    east = np.asarray([[v, v, v] for v in np.asarray(east)[:, 0]])  # three slots
    prediction = _run(monkeypatch, east)
    for slot in prediction.union["slots"]:
        assert slot["radius_arcsec"] < 50.0
    assert prediction.union["within_two_degree_corridor"] is True


def test_union_is_invariant_to_plus_minus_360_representation(monkeypatch):
    base = np.asarray([[100.0, 101.0, 102.0], [104.0, 105.0, 106.0]])
    reference = _union_numbers(_run(monkeypatch, base))
    for shift in ((1, 0), (0, 1), (-1, 1), (1, -1), (2, 0)):
        shifted = base + np.asarray(shift)[:, None] * FULL_TURN
        got = _union_numbers(_run(monkeypatch, shifted))
        np.testing.assert_allclose(got, reference, atol=1e-6)


def test_branch_crossing_union_equals_the_same_family_away_from_the_branch(monkeypatch):
    half = 180.0 * 3600.0
    away = np.asarray([[10.0, 11.0, 12.0], [14.0, 15.0, 16.0], [12.0, 13.0, 14.0]])
    crossing = away - 10.0 + half - 7.0  # same shape placed across +180 deg
    crossing[1] -= FULL_TURN  # one mode represented on the other branch
    a, b = _run(monkeypatch, away), _run(monkeypatch, crossing)
    for sa, sb in zip(a.union["slots"], b.union["slots"], strict=True):
        assert sb["radius_arcsec"] == pytest.approx(sa["radius_arcsec"], abs=1e-6)
        assert sb["center_arcsec"][1] == pytest.approx(sa["center_arcsec"][1], abs=1e-9)
        delta = sb["center_arcsec"][0] - sa["center_arcsec"][0] - (half - 17.0)
        assert abs((delta + half) % FULL_TURN - half) < 1e-6
    assert a.union["max_diameter_arcsec"] == pytest.approx(
        b.union["max_diameter_arcsec"], abs=1e-6
    )


def test_ordinary_non_branch_geometry_is_bit_identical_to_the_raw_arithmetic(monkeypatch):
    east = np.asarray([[-300.0, -299.0, -298.0], [200.0, 205.0, 210.0], [10.0, 11.0, 12.0]])
    prediction = _run(monkeypatch, east)
    for slot_index, slot in enumerate(prediction.union["slots"]):
        points = np.stack([east[:, slot_index], np.zeros(3)], axis=1)
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower + upper) / 2.0
        assert slot["center_arcsec"] == [float(center[0]), float(center[1])]
    # the stored tangent array is the untouched chart output
    np.testing.assert_array_equal(prediction.tangent_centers_arcsec[..., 0], east)


def test_genuinely_broad_family_stays_broad_and_exceeds_the_two_degree_cap(monkeypatch):
    east = np.asarray([[0.0, 0.0, 0.0], [9000.0, 9000.0, 9000.0]])  # 2.5 deg apart
    prediction = _run(monkeypatch, east)
    assert prediction.union["within_two_degree_corridor"] is False
    assert prediction.union["max_diameter_arcsec"] > 7200.0


def test_modes_states_covariance_and_cap_are_untouched(monkeypatch):
    east = np.asarray([[50.0, 51.0, 52.0], [53.0, 54.0, 55.0]])
    prediction = _run(monkeypatch, east)
    assert pe.CORRIDOR_LIMIT_ARCSEC == 7200.0
    assert prediction.mode_ids == ("m0", "m1")
    np.testing.assert_allclose(
        prediction.covariance_east_north_rad2[0, 0], np.eye(2) * pe.ARCSEC_RAD**2
    )
    assert pe.recompute_prediction_digest(_link(2), prediction) == prediction.digest
