"""Candidate sanity packet: a stationary chain is falsifiable from the packet, a mover is not."""

from __future__ import annotations

import json

import numpy as np
from discovery_synthetic import make_window

from indoria.discovery.frontend_a import run_arm_a
from indoria.discovery.packet import build_candidate_packet
from indoria.discovery.records import candidate_row


def _static_chain_candidate(exposures, stars, result, ids):
    """Four different bright static stars, one per exposure, presented as a 'tracklet'."""
    ref = sorted(exposures, key=lambda e: e.midpoint_tai_mjd)[0]
    sky, times, exp_ids = [], [], []
    for k, (x, y, _) in zip(range(4), stars[:4], strict=True):
        e = sorted(exposures, key=lambda e: e.midpoint_tai_mjd)[k]
        ra, dec = ref.wcs.pixel_to_world_values(x, y)
        sky.append([float(ra), float(dec)])
        times.append(e.midpoint_tai_mjd)
        exp_ids.append(e.exposure_id)
    return {"candidate_id": "staticchain", "member_detection_ids": ids, "member_sky_icrs_deg": sky,
            "member_times_tai_mjd": times, "member_exposure_ids": exp_ids}


def test_packet_separates_a_real_mover_from_a_stationary_chain(tmp_path):
    mover = (700.0, 500.0, 8.0, 3.0, 9000.0)
    exposures, stars = make_window(movers=[mover], n_stars=30, seed=5)
    result = run_arm_a(exposures)
    tracks = [t for t in result.link.tracklets if t.speed_arcsec_min > 5]
    assert len(tracks) == 1
    lookup = {d.detection_id: d for d in result.detections}
    cand = candidate_row(tracks[0], lookup)
    summary = build_candidate_packet(exposures, result, cand, tmp_path)
    names = set(summary["files"])
    assert {"fixed-position-raw.png", "fixed-position-diff.png", "fixed-position-measurements.csv",
            "fixed-position-blink-first-row.gif", "packet-summary.json"} <= names
    for row in summary["rows"]:
        assert row["own_epoch_diff_snr"] > 8.0
        assert row["median_other_epoch_diff_snr"] < 4.0
        assert row["other_epochs_raw_snr_ge_3"] <= 1  # a mover is not present at its own fixed positions
    fake = _static_chain_candidate(exposures, stars, result, [f"x{i}" for i in range(4)])
    summary2 = build_candidate_packet(exposures, result, fake, tmp_path)
    for row in summary2["rows"]:
        assert row["own_epoch_diff_snr"] is None or abs(row["own_epoch_diff_snr"]) < 8.0
        assert row["other_epochs_raw_snr_ge_3"] >= 4  # a static star persists in every other frame


def test_packet_is_reporting_only_and_json_clean(tmp_path):
    exposures, _ = make_window(n_stars=20, seed=9, movers=[(300.0, 300.0, 6.0, 2.0, 9000.0)])
    result = run_arm_a(exposures)
    lookup = {d.detection_id: d for d in result.detections}
    cand = candidate_row(result.link.tracklets[0], lookup)
    build_candidate_packet(exposures, result, cand, tmp_path)
    data = json.loads((tmp_path / cand["candidate_id"] / "packet-summary.json").read_text())
    assert "veto" not in json.dumps(data).replace("not a veto", "")
    assert np.isfinite([r["other_epochs_measured"] for r in data["rows"]]).all()


def test_packet_has_native_zoom_blinks_reference_mask_context_and_psf_comparison_without_vetoes(tmp_path):
    mover = (700.0, 500.0, 8.0, 3.0, 9000.0)
    exposures, _ = make_window(movers=[mover], n_stars=60, seed=5)
    result = run_arm_a(exposures)
    tracks = [t for t in result.link.tracklets if t.speed_arcsec_min > 5]
    cand = candidate_row(tracks[0], {d.detection_id: d for d in result.detections})
    summary = build_candidate_packet(exposures, result, cand, tmp_path)
    names = set(summary["files"])
    row1 = summary["native_evidence"]["rows"]["1"]
    for f in ("science-blink-row1.gif", "arm-a-residual-blink-row1.gif", "reference-context-blink-row1.gif", "native-zoom-row1.png"):
        assert f in names, f
    assert row1["files"]["arm-b-difference"] == "UNAVAILABLE"  # no archive difference supplied: explicit, not substituted
    assert row1["mask_values_in_31x31"] == [] and row1["candidate_native_morphology"]["peak_over_flux5"] > 0
    assert row1["comparison_stars"], "similar-brightness same-exposure comparison stars are reported"
    assert all(0.5 * row1["candidate_native_morphology"]["aperture3_flux"] <= s["aperture3_flux"] <= 2.0 * row1["candidate_native_morphology"]["aperture3_flux"] for s in row1["comparison_stars"])
    from PIL import Image
    assert Image.open(tmp_path / cand["candidate_id"] / "science-blink-row1.gif").n_frames == 6
    assert "advisory" in row1["note"] and "veto" not in json.dumps(summary).lower().replace("rejection rule", "")


def test_native_morphology_distinguishes_a_two_pixel_spike_from_a_psf_without_rejecting_it():
    from indoria.discovery.packet import native_morphology

    yy, xx = np.mgrid[-15:16, -15:16]
    star = 1000.0 * np.exp(-(xx**2 + yy**2) / (2 * 1.3**2))
    spike = np.zeros_like(star)
    spike[15, 15], spike[15, 16] = 1000.0, 800.0
    ms, mk = native_morphology(star), native_morphology(spike)
    assert mk["peak_over_flux5"] > 1.5 * ms["peak_over_flux5"] and mk["second_moment_sigma_px"] < ms["second_moment_sigma_px"]
    assert set(mk) == set(ms)  # same descriptive numbers, no pass/fail field
    assert not any("reject" in k or "veto" in k or "pass" in k for k in mk)
