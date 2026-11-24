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
