"""Arm A tiling, seams, differencing and sanity tests on deterministic synthetic windows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from discovery_synthetic import make_window

from indoria.discovery.config import FROZEN, TilingConfig
from indoria.discovery.frontend_a import run_arm_a
from indoria.discovery.tiling import coverage_report, plan_tiles

SHAPE = (1600, 1792)


def test_tiles_partition_the_real_quadrant_exactly_once():
    for ny, nx in [(3080, 3072), (3072, 3080), (1600, 1792), (1024, 1024), (500, 300)]:
        tiles = plan_tiles(ny, nx)
        report = coverage_report(ny, nx, tiles)
        assert report["complete_exactly_once"], report
        for t in tiles:
            assert t.core[0] % 64 == 0 or t.core[0] == 0
    assert len(plan_tiles(3080, 3072)) == 9


def test_tile_ownership_is_half_open_and_unique():
    tiles = plan_tiles(*SHAPE)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, [SHAPE[1], SHAPE[0]], size=(2000, 2))
    edge = [(t.core[1], t.core[2]) for t in tiles] + [(0.0, 0.0), (SHAPE[1] - 1e-9, SHAPE[0] - 1e-9)]
    for x, y in [*pts.tolist(), *edge]:
        if x >= SHAPE[1] or y >= SHAPE[0]:
            continue
        assert sum(t.owns(x, y) for t in tiles) == 1


def _detection_keys(result, *, snr_min=0.0):
    return sorted(
        (d.exposure_id, round(d.x, 2), round(d.y, 2)) for d in result.detections if d.snr >= snr_min
    )


def test_tiled_extraction_equals_monolithic_and_has_no_duplicates():
    mover = (700.0, 500.0, 8.0, 3.0, 9000.0)  # crosses the x seam at ~896 px
    exposures, _ = make_window(movers=[mover])
    tiled = run_arm_a(exposures, link=False)
    mono_cfg = replace(FROZEN, tiling=TilingConfig(core_target_px=100_000, halo_px=0))
    mono = run_arm_a(exposures, mono_cfg, link=False)
    assert len(plan_tiles(*SHAPE)) == 4 and mono.coverage["tiles"] == 1
    # Every source above the frozen SNR floor is identical; only SNR<3 noise peaks can differ
    # (different spline crop / background-mesh edge arithmetic changes marginal 3-sigma peaks).
    kt, km = _detection_keys(tiled, snr_min=5.0), _detection_keys(mono, snr_min=5.0)
    assert len(kt) == len(km) > 100
    assert [k[0] for k in kt] == [k[0] for k in km]
    assert np.allclose([k[1:] for k in kt], [k[1:] for k in km], atol=0.02)
    assert abs(len(tiled.detections) - len(mono.detections)) <= 0.005 * len(mono.detections)
    for exposure in tiled.exposures:
        pos = np.array([[d.x, d.y] for d in tiled.detections if d.exposure_id == exposure])
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1) + 1e9 * np.eye(len(pos))
        assert d2.min() > 0.5**2, "a source near a seam was counted twice"


def test_mover_crossing_a_seam_is_linked_exactly_once_and_static_stars_are_not():
    mover = (700.0, 500.0, 8.0, 3.0, 9000.0)
    exposures, _ = make_window(movers=[mover])
    result = run_arm_a(exposures)
    assert result.coverage["complete_exactly_once"]
    tracks = result.link.tracklets
    speeds = sorted(round(t.speed_arcsec_min, 1) for t in tracks)
    expected = round(np.hypot(8.0, 3.0) * 1.012, 1)
    assert speeds.count(expected) == 1, speeds
    assert not any(t.speed_arcsec_min < 1.0 for t in tracks), "a static star was linked"
    members = [m for t in tracks for m in t.member_ids]
    assert len(members) == len(set(members)), "a detection belongs to two tracklets"


def test_flickering_static_stars_do_not_create_movers():
    exposures, _ = make_window(flicker=True, n_stars=200, seed=11)
    result = run_arm_a(exposures)
    assert len(result.link.tracklets) == 0
    assert result.link.exact_admissible_seed_pairs >= 0


def test_resource_accounting_is_complete():
    exposures, _ = make_window(n_stars=40, seed=3)
    r = run_arm_a(exposures)
    assert {"background_subtract", "scales", "tiles", "stationary", "link", "total"} <= set(r.timings)
    assert r.peak_rss_bytes > 0 and len(r.tiles) == 4
    assert all(len(t["per_exposure"]) == 6 for t in r.tiles)
    assert set(r.accounting) == set(r.exposures)
    assert r.config_sha256 == FROZEN.sha256()
