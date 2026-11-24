"""Measured registration scatter: V4 max(0.2, measured) semantics, fail-closed quality limits."""

import numpy as np
import pytest
from discovery_synthetic import make_window

from indoria.discovery import registration as reg
from indoria.discovery.config import FROZEN
from indoria.discovery.differencing import background_subtract
from indoria.discovery.frontend_a import run_arm_a


def _measure(exposures):
    subs = [background_subtract(e.image, e.mask, FROZEN.registration) for e in exposures]
    return reg.measure_registration(exposures, subs)


def test_module_constants_equal_the_frozen_configuration():
    r = FROZEN.registration
    assert (reg.FLOOR_ARCSEC, reg.MAX_OFFSET_ARCSEC, reg.MIN_MATCHES, reg.MATCH_RADIUS_ARCSEC, reg.MIN_PEAK_SNR) == (
        r.scatter_floor_arcsec, r.scatter_max_arcsec, r.scatter_min_matches, r.scatter_match_radius_arcsec, r.scatter_min_peak_snr)


def test_well_registered_window_uses_the_0p2_floor():
    exposures, _ = make_window(n_stars=120, seed=21)
    m = _measure(exposures)
    assert m.scatter_arcsec < 0.2 and m.effective_arcsec == 0.2
    assert len(m.per_exposure) == 5 and all(p["matches"] >= 20 for p in m.per_exposure)


def test_registration_scatter_above_the_floor_is_passed_to_extraction():
    exposures, _ = make_window(n_stars=150, seed=22, star_jitter_px=(0, 0, 0.3, 0, 0, 0))
    m = _measure(exposures)
    assert 0.2 < m.scatter_arcsec < 0.5 and m.effective_arcsec == m.scatter_arcsec
    result = run_arm_a(exposures, link=False)
    assert result.registration["effective_arcsec"] == pytest.approx(m.effective_arcsec)
    assert result.registration["scatter_arcsec"] > 0.2


def test_bulk_offset_beyond_half_arcsec_fails_closed():
    exposures, _ = make_window(n_stars=120, seed=23, bulk_shift_arcsec=(0, 0, 0.9, 0, 0, 0))
    with pytest.raises(reg.RegistrationError):
        _measure(exposures)


def test_too_few_stars_fails_closed():
    exposures, _ = make_window(n_stars=8, seed=24)
    with pytest.raises(reg.RegistrationError):
        _measure(exposures)


def test_measurement_is_deterministic():
    exposures, _ = make_window(n_stars=120, seed=25, star_jitter_px=(0, 0.25, 0, 0, 0, 0))
    a, b = _measure(exposures), _measure(exposures)
    assert a.scatter_arcsec == b.scatter_arcsec and a.per_exposure == b.per_exposure
    assert a.effective_arcsec == max(0.2, a.scatter_arcsec)
