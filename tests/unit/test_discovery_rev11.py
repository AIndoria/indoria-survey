"""Revision 11: the objective stationary predicate counts only comparison epochs a track-following source has cleared.

Regression encoded: Rev-10 Arm-B candidate 628f5790 (a slow bright mover observed in four exposures within ~6 minutes, a fifth at
~20 minutes) was declared stationary because the mover's own light still fell inside the fixed aperture at the neighbouring epochs.
"""

from __future__ import annotations

import math

from discovery_synthetic import make_window

from indoria.discovery import stationary
from indoria.discovery.frontend_a import run_arm_a
from indoria.discovery.packet import AP_R, build_candidate_packet

# Per-row summaries of the consumed Rev-10 candidates (packet rows rebuilt from the saved Rev-10 products; values rounded).
REV10_ARM_B_628F5790 = [{'row': 1, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 3, 'own_epoch_scaled_raw_flux': 7909.5, 'median_other_epoch_scaled_raw_flux': 6950.7, 'cleared_epochs_measured': 1, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': -133.7}, {'row': 2, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 3, 'own_epoch_scaled_raw_flux': 7993.7, 'median_other_epoch_scaled_raw_flux': 7621.1, 'cleared_epochs_measured': 1, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': -80.0}, {'row': 3, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 3, 'own_epoch_scaled_raw_flux': 7988.0, 'median_other_epoch_scaled_raw_flux': 7620.1, 'cleared_epochs_measured': 0, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': None}, {'row': 4, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 4, 'own_epoch_scaled_raw_flux': 7968.3, 'median_other_epoch_scaled_raw_flux': 7143.0, 'cleared_epochs_measured': 0, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': None}, {'row': 5, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 2, 'own_epoch_scaled_raw_flux': 7875.6, 'median_other_epoch_scaled_raw_flux': 232.2, 'cleared_epochs_measured': 2, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': 127.8}]
REV10_ARM_A_CA020D37 = [{'row': 1, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 2, 'own_epoch_scaled_raw_flux': 1515.6, 'median_other_epoch_scaled_raw_flux': 145.1, 'cleared_epochs_measured': 1, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': -111.7}, {'row': 2, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 2, 'own_epoch_scaled_raw_flux': 1443.6, 'median_other_epoch_scaled_raw_flux': 594.5, 'cleared_epochs_measured': 1, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': -180.3}, {'row': 3, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 3, 'own_epoch_scaled_raw_flux': 1585.5, 'median_other_epoch_scaled_raw_flux': 987.7, 'cleared_epochs_measured': 0, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': None}, {'row': 4, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 2, 'own_epoch_scaled_raw_flux': 1607.1, 'median_other_epoch_scaled_raw_flux': 410.8, 'cleared_epochs_measured': 0, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': None}, {'row': 5, 'other_epochs_measured': 4, 'other_epochs_raw_snr_ge_3': 0, 'own_epoch_scaled_raw_flux': 1728.3, 'median_other_epoch_scaled_raw_flux': 47.4, 'cleared_epochs_measured': 2, 'cleared_epochs_raw_snr_ge_3': 0, 'median_cleared_epoch_scaled_raw_flux': -26.7}]
V2_ONLY = ("cleared_epochs_measured", "cleared_epochs_raw_snr_ge_3", "median_cleared_epoch_scaled_raw_flux")


def _v1(rows):
    return [{k: v for k, v in r.items() if k not in V2_ONLY} for r in rows]


def test_rev10_arm_b_slow_bright_mover_is_stationary_under_v1_but_not_v2():
    assert stationary.evaluate(_v1(REV10_ARM_B_628F5790))["objective_stationary_chain"] is True  # the Rev-10 finding, unchanged reading
    ev = stationary.evaluate(REV10_ARM_B_628F5790)
    assert ev["objective_stationary_chain"] is None and ev["status"] == "NOT_EVALUABLE" and ev["reason"] == "insufficient_cleared_epochs"
    assert ev["static_rows"] == 0 and ev["decidable_rows"] == 0 and ev["measured_rows"] == 5 and ev["static_rows_required"] == 4
    assert {r["reason"] for r in ev["rows"]} == {"too_few_cleared_epochs"}


def test_rev10_arm_a_candidate_is_not_evaluable_under_v2():
    assert stationary.evaluate(_v1(REV10_ARM_A_CA020D37))["objective_stationary_chain"] is False
    ev = stationary.evaluate(REV10_ARM_A_CA020D37)  # geometry cannot decide: not evaluable rather than a definite False
    assert ev["objective_stationary_chain"] is None and ev["status"] == "NOT_EVALUABLE" and ev["reason"] == "insufficient_cleared_epochs"
    assert ev["static_rows"] == 0 and ev["decidable_rows"] == 0


def _row(r, n_cleared, k, own, other):
    return {"row": r, "other_epochs_measured": 4, "other_epochs_raw_snr_ge_3": k, "own_epoch_scaled_raw_flux": own,
            "median_other_epoch_scaled_raw_flux": other, "cleared_epochs_measured": n_cleared, "cleared_epochs_raw_snr_ge_3": k,
            "median_cleared_epoch_scaled_raw_flux": other}


def test_a_static_source_present_at_cleared_epochs_is_still_a_stationary_chain():
    rows = [_row(r, 4, 4, 100.0, 98.0) for r in range(1, 6)]
    assert stationary.evaluate(rows)["objective_stationary_chain"] is True
    rows[0] = _row(1, 4, 3, 100.0, 98.0)  # one cleared epoch without persistence is tolerated, as in v1
    assert stationary.evaluate(rows)["objective_stationary_chain"] is True
    rows[0] = _row(1, 3, 3, 100.0, 98.0)  # exactly three cleared epochs still decide a row
    assert stationary.row_is_static(rows[0])[0] is True
    assert stationary.row_is_static(_row(1, 2, 2, 100.0, 98.0)) == (False, "too_few_cleared_epochs")


def test_clearance_is_aperture_plus_seeing_and_inclusive():
    others = [{"exposure": e, "raw_snr": 50.0, "raw_flux": 10.0, "photometric_scale": 1.0} for e in ("e1", "e2", "e3")]
    times = {"own": 0.0, "e1": 10.0, "e2": 20.0, "e3": 30.0}
    clear = {e: AP_R + 3.0 for e in times}  # aperture radius + seeing FWHM of 3 px = 6 px
    f = stationary.clearance_fields(others, 0.0, times, 0.6, clear)  # separations 6, 12, 18 px: all cleared, the first exactly at the limit
    assert f["cleared_epochs_measured"] == 3 and f["cleared_epochs_raw_snr_ge_3"] == 3
    assert stationary.clearance_fields(others, 0.0, times, 0.5999, clear)["cleared_epochs_measured"] == 2
    assert stationary.clearance_fields(others, 0.0, times, 0.0, clear)["cleared_epochs_measured"] == 0  # a stationary track never clears
    assert math.isclose(f["track_speed_px_min"], 0.6)


def test_track_speed_is_the_least_squares_straight_track():
    t = [0.0, 3.0, 6.0, 9.0]
    assert math.isclose(stationary.fit_track_speed([(10 + 0.3 * x, 5 - 0.4 * x) for x in t], t), 0.5)
    assert stationary.fit_track_speed([(1.0, 1.0)], [0.0]) == 0.0
    assert stationary.fit_track_speed([(1.0, 1.0), (2.0, 2.0)], [4.0, 4.0]) == 0.0


def test_packet_rows_carry_clearance_and_a_constructed_static_chain_is_still_flagged(tmp_path):
    exposures, stars = make_window(movers=[], n_stars=30, seed=5)
    ref = sorted(exposures, key=lambda e: e.midpoint_tai_mjd)[0]
    ordered = sorted(exposures, key=lambda e: e.midpoint_tai_mjd)
    sky = [[float(v) for v in ref.wcs.pixel_to_world_values(x, y)] for x, y, _ in stars[:4]]
    cand = {"candidate_id": "staticchain", "member_detection_ids": [], "member_sky_icrs_deg": sky,
            "member_exposure_ids": [e.exposure_id for e in ordered[:4]]}
    result = run_arm_a(exposures)
    rows = build_candidate_packet(exposures, result, cand, tmp_path)["rows"]
    assert all("cleared_epochs_measured" in r and r["track_speed_px_min"] > 0 for r in rows)
    assert stationary.evaluate(rows)["objective_stationary_chain"] is True


SLOW_MINUTES = (0, 2, 4, 6, 20)  # Rev-10-like cadence: four exposures within ~6 minutes, a fifth at ~20
SLOW_TRACK = (800.0, 700.0, 0.30, 0.15)


def _slow_candidate_rows(tmp_path, **window_kw):
    exposures, _ = make_window(n_stars=40, seed=11, minutes=SLOW_MINUTES, **window_kw)
    ordered = sorted(exposures, key=lambda e: e.midpoint_tai_mjd)
    ref = ordered[0]
    x0, y0, vx, vy = SLOW_TRACK
    sky = [[float(v) for v in ref.wcs.pixel_to_world_values(x0 + vx * t, y0 + vy * t)] for t in SLOW_MINUTES]
    cand = {"candidate_id": "slowtrack", "member_detection_ids": [], "member_sky_icrs_deg": sky,
            "member_exposure_ids": [e.exposure_id for e in ordered]}
    return build_candidate_packet(exposures, run_arm_a(exposures), cand, tmp_path)["rows"]


def test_slow_mover_packet_is_stationary_under_v1_and_cleared_epoch_counts_match_rev10(tmp_path):
    rows = _slow_candidate_rows(tmp_path, movers=[(800, 700, 0.30, 0.15, 60000.0)])
    assert stationary.evaluate(_v1(rows))["static_rows"] >= 4  # v1 mistakes the mover's own persisting light for a static source
    ev = stationary.evaluate(rows)
    assert [r["cleared_epochs_measured"] for r in rows] == [1, 1, 0, 0, 2]
    assert ev["static_rows"] == 0 and ev["objective_stationary_chain"] is not True


def test_slow_static_chain_is_flagged_by_v1_and_not_evaluable_under_v2(tmp_path):
    x0, y0, vx, vy = SLOW_TRACK
    rows = _slow_candidate_rows(tmp_path, movers=[], extra_static=[(x0 + vx * t, y0 + vy * t, 12000.0) for t in SLOW_MINUTES])
    assert stationary.evaluate(_v1(rows))["objective_stationary_chain"] is True
    ev = stationary.evaluate(rows)
    assert ev["objective_stationary_chain"] is None and ev["status"] == "NOT_EVALUABLE" and ev["reason"] == "insufficient_cleared_epochs"


def test_not_evaluable_never_replaces_true_and_v1_rows_have_no_decidable_count():
    rows = [_row(r, 4, 4, 100.0, 98.0) for r in range(1, 6)]
    ev = stationary.evaluate(rows)
    assert ev["status"] == "EVALUATED" and ev["objective_stationary_chain"] is True and ev["decidable_rows"] == 5
    assert stationary.evaluate(_v1(rows))["decidable_rows"] is None
    few = stationary.evaluate(rows[:2])  # fewer than min_measured_rows: unchanged EVALUATED False
    assert few["status"] == "EVALUATED" and few["objective_stationary_chain"] is False
