"""Extraction defect regressions: flags, silent drops, allocation, matched-filter clean mismatch."""

from __future__ import annotations

import tracemalloc
from dataclasses import replace

import numpy as np
from discovery_synthetic import make_wcs, render

from indoria.discovery.config import ExtractionConfig
from indoria.discovery.extraction import (
    ExtractionAccounting,
    classify_flags,
    extract_difference_detections,
)


def _extract(img, cfg=ExtractionConfig(), accounting=None):
    return extract_difference_detections(
        img, np.zeros(img.shape, bool), make_wcs(img.shape), exposure_id="e", time_tai_mjd=61000.0,
        seeing_fwhm_px=2.6, registration_scatter_arcsec=0.2, exposure_seconds=30.0, time_source="T",
        config_sha256="a" * 64, cfg=cfg, accounting=accounting,
    )


def test_obj_merged_is_routine_but_other_flags_are_fatal():
    assert classify_flags(1, 0)[0] is False and classify_flags(1, 0)[1]["routine_obj_merged"]
    assert classify_flags(0, 0)[0] is False
    assert classify_flags(2, 0)[0] and classify_flags(0, 32)[0] and classify_flags(0, 16)[0]
    assert classify_flags(1 | 4, 0)[0] and classify_flags(16, 0)[0]
    assert classify_flags(0, 256)[0], "unknown aperture bits must stay fatal"


def test_deblended_pair_stays_eligible_under_v4_but_would_not_under_historical_semantics():
    rng = np.random.default_rng(1)
    img = render((300, 300), [(100.0, 100.0, 60000.0), (105.5, 100.0, 40000.0)], rng)
    dets = _extract(img)
    merged = [d for d in dets if d.flags & 1]
    assert merged, "the close pair must be deblended (SEP_OBJ_MERGED)"
    assert any(d.eligible for d in merged)
    assert all("extraction_flags" not in d.quality_reasons for d in merged)


def test_clean_false_recovers_faint_sources_near_a_bright_star_that_clean_true_erases():
    """sep 1.4.1 clean=True compares matched-filter peaks to an unscaled threshold (audit finding)."""
    def hits(clean):
        n = 0
        for seed in range(8):
            rng = np.random.default_rng(seed)
            img = render((400, 400), [(150.0, 150.0, 40000.0), (172.0, 150.0, 300.0)], rng, noise=8.0)
            n += any(abs(d.x - 172.0) < 1.5 and abs(d.y - 150.0) < 1.5 for d in _extract(img, ExtractionConfig(clean=clean)))
        return n
    assert hits(False) >= hits(True) + 3, (hits(False), hits(True))


def test_every_drop_is_counted_and_retained():
    rng = np.random.default_rng(3)
    img = render((300, 300), [(60.0 + 40 * i, 150.0, 4000.0) for i in range(5)], rng)
    acct = ExtractionAccounting()
    dets = _extract(img, accounting=acct)
    assert acct.sep_objects >= len(dets)
    assert acct.sep_objects == len(dets) + sum(acct.dropped.values())
    assert len(acct.dropped_objects) == sum(acct.dropped.values())


def test_no_per_object_full_image_allocation():
    rng = np.random.default_rng(4)
    stars = [(float(x), float(y), 3000.0) for x in range(30, 900, 40) for y in range(30, 900, 40)]  # ~500 objects
    img = render((900, 900), stars, rng)
    tracemalloc.start()
    dets = _extract(img)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(dets) > 300
    assert peak < 12 * img.nbytes, f"peak {peak / img.nbytes:.1f} images (historical path: ~4 images per object)"


def test_detection_ids_are_independent_of_tile_order():
    from indoria.discovery.extraction import renumber
    rng = np.random.default_rng(5)
    dets = _extract(render((300, 300), [(80.0, 90.0, 5000.0), (200.0, 40.0, 5000.0), (150.0, 220.0, 5000.0)], rng))
    a = renumber(dets, "e", "a" * 64)
    b = renumber(list(reversed(dets)), "e", "a" * 64)
    assert [d.detection_id for d in a] == [d.detection_id for d in b]
    assert [round(d.x, 3) for d in a] == [round(d.x, 3) for d in b]
    assert replace(a[0], eligible=True)


def test_fully_masked_mesh_cells_are_masked_and_counted_not_fatal():
    """Archive differences contain large NaN regions; historical code raised 'invalid background rms'."""
    rng = np.random.default_rng(6)
    img = render((384, 384), [(300.0, 300.0, 6000.0)], rng)
    bad = np.zeros(img.shape, bool)
    bad[0:128, 0:128] = True  # several whole 64-px mesh cells
    img[128:256, 0:128] = 0.0  # an unmasked constant (zero-variance) patch: rms == 0 in those cells
    acct = ExtractionAccounting()
    dets = extract_difference_detections(
        np.where(bad, 0.0, img), bad, make_wcs(img.shape), exposure_id="e", time_tai_mjd=61000.0,
        seeing_fwhm_px=2.6, registration_scatter_arcsec=0.2, exposure_seconds=30.0, time_source="T",
        config_sha256="a" * 64, cfg=ExtractionConfig(), accounting=acct,
    )
    assert acct.invalid_rms_masked_pixels > 0
    assert any(abs(d.x - 300) < 1.5 for d in dets)
    assert not any(d.x < 128 and d.y < 128 for d in dets)
