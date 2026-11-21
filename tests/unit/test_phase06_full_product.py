"""Full-quadrant products and pixel-derived qualified support (Package 0 fixture amendment)."""

from __future__ import annotations

import resource
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS

from indoria.phase06 import feasibility
from indoria.phase06 import full_product as fp
from indoria.phase06 import mosaic_fixture as mf
from indoria.phase06.feasibility import SyntheticNight, _leave_one_out, run_night_search
from indoria.phase06.geometry import Rect, translated_feasible_offsets

ORIGIN = (359.9999, 5.0)
T0 = datetime(2026, 9, 15, 12, tzinfo=UTC)
TOY_TRACK = tuple((10.0 * k, 4.0 * k) for k in range(6))  # engineering toy; not an acceptance truth
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def generated():
    return mf._make_full_night_products(
        date="2026-09-14",
        day_offset=-1,
        origin_time=T0,
        origin_ra_dec=ORIGIN,
        nominal_center_arcsec=(0.0, 0.0),
        latent_positions_arcsec=TOY_TRACK,
        search_seed_positions_arcsec=TOY_TRACK,
        plant_mover=False,
    )


def _small_night(masks, images=None, scale=1.0):
    n, h, w = masks.shape
    rng = np.random.default_rng(3)
    if images is None:
        images = rng.normal(0, 0.85, size=masks.shape).astype(np.float32)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [(w + 1) / 2, (h + 1) / 2]
    wcs.wcs.crval = [10.0, 5.0]
    wcs.wcs.cd = np.array([[-scale / 3600.0, 0.0], [0.0, scale / 3600.0]])
    return SyntheticNight(
        "d", (1,) * n, (1,) * n, tuple(15.0 * i for i in range(n)), (), wcs, images, masks,
        ((5.0, 5.0),), 1, scale,
    )  # fmt: skip


def _chart(wcs):
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    center = SkyCoord(ra=wcs.wcs.crval[0] * u.deg, dec=wcs.wcs.crval[1] * u.deg)

    def offsets(ra, dec):
        east, north = center.spherical_offsets_to(SkyCoord(ra=ra * u.deg, dec=dec * u.deg))
        return east.to_value(u.arcsec), north.to_value(u.arcsec)

    return offsets


# 1 ------------------------------------------------------------------ pixel-backed full products
def test_full_detector_dimensions_are_genuinely_pixel_backed(generated):
    fixture = generated.search_fixture
    assert fp.DETECTOR_SHAPE_YX == (3072, 3080) and fp.DETECTOR_SCALE_ARCSEC == 1.0124
    assert len(fixture.products) == 6
    for product in fixture.products:
        assert product.image.shape == (3072, 3080) and product.image.dtype == np.float32
        assert product.mask.shape == (3072, 3080) and product.mask.dtype == np.bool_
        assert product.detector_shape_yx == product.image.shape
        assert product.crop_wcs is product.detector_wcs  # there is no crop
        assert np.isfinite(product.image).all() and float(product.image.std()) > 0.5
    assert fixture.night.images.shape == (6, 3072, 3080)
    assert fixture.night.masks.shape == (6, 3072, 3080)
    assert len({id(p.image) for p in fixture.products}) == 6


# 2, 12 ------------------------------------------------ metadata/crop can never become support
def test_metadata_footprint_or_crop_cannot_create_search_support(generated):
    metadata_rect = generated.search_fixture.products[0].footprint
    with pytest.raises(fp.LegacyCropSupportError):
        fp.require_pixel_derived_support(metadata_rect)
    with pytest.raises(fp.LegacyCropSupportError):
        fp.require_pixel_derived_support(mf._legacy_crop_support_rect())
    legacy = replace(generated.search_fixture, qualified_supports=())
    with pytest.raises(fp.LegacyCropSupportError):
        mf.fixture_slot_supports(legacy)
    empty = fp.derive_qualified_support(
        np.zeros((64, 64), bool),
        _small_night(np.zeros((1, 64, 64), bool)).wcs,
        lambda ra, dec: (ra, dec),
    )
    assert empty.rect is None and not empty.rect_certified
    with pytest.raises(fp.LegacyCropSupportError):
        fp.require_pixel_derived_support(empty)


def test_acceptance_runner_never_uses_the_512_crop_as_support():
    source = (ROOT / "src/indoria/phase06/mosaic_fixture.py").read_text()
    start = source.index("def _run_full_sequential_feasibility(")
    end = source.index("def _run_legacy_tangent_plane_diagnostic_fixture(")
    body = source[start:end]
    for forbidden in ("_legacy_crop_support_rect", "LOCAL_SIZE", "_make_night_products(",
                      "_materialize_generated_mover_after_seal(", "_slice_wcs("):  # fmt: skip
        assert forbidden not in body, forbidden
    assert "_make_full_night_products(" in body and "fixture_slot_supports(" in body
    assert mf.LOCAL_SIZE == 512  # legacy diagnostics only
    full = source[source.index("def _make_full_product(") : source.index("def _measure_peaks(")]
    assert "LOCAL_SIZE" not in full and "_slice_wcs" not in full


def test_production_support_object_is_the_certified_pixel_rectangle(generated):
    fixture = generated.search_fixture
    rects = mf.fixture_slot_supports(fixture)
    for index, (rect, qualified) in enumerate(zip(rects, fixture.qualified_supports, strict=True)):
        assert qualified.rect_certified and qualified.rect == rect
        assert fixture.night.predictions[index].search_support == rect
        assert fp.rect_all_true(qualified.mask, qualified.rect_pixel_bounds)
        assert 0.7 < qualified.qualified_pixels / qualified.total_pixels < 1.0
        # a rectangle never exceeds the actual product footprint
        assert rect.width_deg < fixture.products[index].footprint.width_deg


# 3, 6 ------------------------------------------------------- support follows registered pixels
def test_leave_one_out_banding_is_bit_identical_to_the_unbanded_algorithm():
    rng = np.random.default_rng(11)
    masks = rng.random((6, 40, 33)) < 0.15
    images = rng.normal(0, 1, size=masks.shape).astype(np.float32)
    night = _small_night(masks, images)

    def reference(night, available):
        data = np.where(night.masks[list(available)], np.nan, night.images[list(available)])
        diff = np.zeros_like(night.images, dtype=np.float32)
        supported = np.zeros_like(night.masks, dtype=bool)
        counts = np.sum(~night.masks[list(available)], axis=0)
        for position, index in enumerate(available):
            others = np.delete(data, position, axis=0)
            with np.errstate(invalid="ignore"):
                background = np.ma.median(np.ma.masked_invalid(others), axis=0).filled(np.nan)
            valid = (~night.masks[index]) & (counts >= 4) & np.isfinite(background)
            supported[index] = valid
            diff[index] = np.where(valid, night.images[index] - background, 0.0)
        return diff, supported

    for band in (1, 7, 256):
        feasibility.LEAVE_ONE_OUT_BAND_ROWS = band
        diff, supported = _leave_one_out(night, tuple(range(6)))
        expected_diff, expected_supported = reference(night, tuple(range(6)))
        np.testing.assert_array_equal(supported, expected_supported)
        np.testing.assert_array_equal(diff, expected_diff)
    feasibility.LEAVE_ONE_OUT_BAND_ROWS = 256


def test_four_frame_common_support_is_preserved_and_matches_the_mask_derivation():
    masks = np.zeros((6, 30, 30), dtype=bool)
    masks[0:3, :, :15] = True  # left half: only three usable frames -> unsupported
    masks[0, :, 15:20] = True  # columns 15-19: five usable frames
    night = _small_night(masks)
    _, supported = _leave_one_out(night, tuple(range(6)))
    assert not supported[:, :, :15].any()  # 3 usable frames can never form a four-frame core
    assert supported[3:, :, :15].any() is np.bool_(False)
    assert supported[1, :, 20:].all() and not supported[0, :, 15:20].any()
    # the mask-only derivation used at registration time equals the leave-one-out validity
    counts = np.sum(~masks, axis=0)
    for index in range(6):
        np.testing.assert_array_equal((~masks[index]) & (counts >= 4), supported[index])


def test_support_follows_actual_registered_pixel_availability(generated):
    fixture = generated.search_fixture
    night = fixture.night
    counts = np.sum(~night.masks, axis=0)
    for index, qualified in enumerate(fixture.qualified_supports):
        supported = (~night.masks[index]) & (counts >= 4)
        np.testing.assert_array_equal(qualified.mask, fp.qualified_pixels(supported))
        assert qualified.mask_sha256 == fp.mask_digest(qualified.mask)
        # no claimed support where the product has no registered, usable pixel
        assert not (qualified.mask & night.masks[index]).any()
    _, searched = _leave_one_out(night, tuple(range(6)))
    for index, qualified in enumerate(fixture.qualified_supports):
        assert not (qualified.mask & ~searched[index]).any()


# 4 -------------------------------------------------------------- masks / holes reduce support
def test_masked_pixels_and_holes_reduce_qualified_support_and_the_certified_rectangle():
    wcs = _small_night(np.zeros((1, 80, 96), bool)).wcs
    full = np.ones((80, 96), dtype=bool)
    clean = fp.derive_qualified_support(full, wcs, _chart(wcs))
    holed = full.copy()
    holed[30:40, 40:50] = False
    reduced = fp.derive_qualified_support(holed, wcs, _chart(wcs))
    assert reduced.qualified_pixels < clean.qualified_pixels
    assert reduced.rect_certified and clean.rect_certified
    assert (
        reduced.rect.width_deg * reduced.rect.height_deg
        < clean.rect.width_deg * clean.rect.height_deg
    )
    y0, y1, x0, x1 = reduced.rect_pixel_bounds
    assert not (y0 <= 39 and y1 >= 30 and x0 <= 49 and x1 >= 40)  # the rectangle avoids the hole
    assert fp.rect_all_true(reduced.mask, reduced.rect_pixel_bounds)
    assert not fp.rect_all_true(reduced.mask, (0, 79, 0, 95))  # a bounding box is not support


def test_target_masked_pixels_are_excluded_from_registered_support():
    wcs = _small_night(np.zeros((1, 64, 64), bool)).wcs
    masks = np.zeros((6, 64, 64), dtype=bool)
    masks[0, 28:36, 28:36] = True
    counts = np.sum(~masks, axis=0)
    support = fp.derive_qualified_support((~masks[0]) & (counts >= 4), wcs, _chart(wcs))
    assert not support.mask[30:34, 30:34].any()
    assert support.qualified_pixels < support.total_pixels


# 5 ---------------------------------------------------------- reference/calibration invalidity
def test_reference_calibration_invalidity_reduces_qualified_support(generated):
    fixture = generated.search_fixture
    base_fraction = [s.qualified_pixels for s in fixture.qualified_supports]
    products = fixture.products
    shrunk = []
    for fit in fixture.calibration:
        scale = 0.5
        shrunk.append(
            replace(fit, fit_points=fit.fit_points * scale, hold_points=fit.hold_points * scale)
        )
    night, supports = mf._registered_full_night(
        "2026-09-14", products, midpoint_offsets_minute=fixture.night.times_minutes,
        search_seed_positions_arcsec=TOY_TRACK, origin_ra_dec=ORIGIN,
        stage_center_arcsec=tuple(np.mean(np.asarray(TOY_TRACK), axis=0).tolist()),
        calibration_center_arcsec=(0.0, 0.0), calibrations=tuple(shrunk), sigma_arcsec=2.0,
    )  # fmt: skip
    for before, after in zip(base_fraction, supports, strict=True):
        assert after.qualified_pixels < 0.5 * before
    # an uncalibrated product contributes nothing
    none_fit = [replace(f, fit_points=None, hold_points=None) for f in fixture.calibration]
    night2, supports2 = mf._registered_full_night(
        "2026-09-14", products, midpoint_offsets_minute=fixture.night.times_minutes,
        search_seed_positions_arcsec=TOY_TRACK, origin_ra_dec=ORIGIN,
        stage_center_arcsec=(0.0, 0.0), calibration_center_arcsec=(0.0, 0.0),
        calibrations=tuple(none_fit), sigma_arcsec=2.0,
    )  # fmt: skip
    assert all(s.rect is None and s.qualified_pixels == 0 for s in supports2)
    assert night.masks.all(axis=(1, 2)).sum() == 0 and night2.masks.all()


# 7, 8 ------------------------------------------------------- target / null support parity
def test_target_and_null_consume_the_identical_support_representation(generated, monkeypatch):
    fixture = generated.search_fixture
    night = fixture.night
    supports = mf.fixture_slot_supports(fixture)
    assert tuple(p.search_support for p in night.predictions) == supports
    seen = {}

    def capture(target, supports_by_exposure, retain):
        seen.update(supports_by_exposure)
        return []

    monkeypatch.setattr(feasibility, "translated_feasible_offsets", capture)
    small = replace(
        night,
        images=night.images[:, :64, :64],
        masks=night.masks[:, :64, :64],
    )
    feasibility._stage2_translated_nulls(small)
    assert seen == {p.slot_id: p.search_support for p in night.predictions}
    for slot_id, rect in seen.items():  # exactly the sealed object, no enlarged/special support
        assert any(rect is s or rect == s for s in supports), slot_id


def test_null_cannot_use_an_unprocessed_part_of_the_detector():
    target = Rect(-0.10, 0.10, -0.10, 0.10)
    processed = Rect(-0.30, 0.30, -0.20, 0.20)
    metadata_footprint = Rect(-0.90, 0.90, -0.45, 0.45)
    on_pixels = translated_feasible_offsets(target, {"s0": processed}, retain=20)
    on_metadata = translated_feasible_offsets(target, {"s0": metadata_footprint}, retain=20)
    for dx, dy in on_pixels:
        assert processed.contains(target.translated(dx / 3600.0, dy / 3600.0))
    assert len(on_pixels) <= len(on_metadata)
    reachable = {
        (dx, dy)
        for dx, dy in on_metadata
        if not processed.contains(target.translated(dx / 3600.0, dy / 3600.0))
    }
    assert reachable  # the metadata footprint would have admitted corridors the pixels cannot back
    assert reachable.isdisjoint(set(on_pixels))


# 9 ------------------------------------------------------------- WCS / SIP / edge erosion
def test_edge_erosion_and_masks_in_registration():
    wcs = _small_night(np.zeros((1, 200, 220), bool)).wcs
    image = np.ones((200, 220), dtype=np.float32)
    mask = np.zeros((200, 220), dtype=bool)
    mask[100:104, 100:104] = True
    registered, invalid = fp.register_to_common_grid(image, mask, wcs, wcs, (200, 220))
    erosion = fp.EDGE_EROSION_PX
    assert (
        fp.EDGE_EROSION_PX == 30
        and abs(fp.EDGE_EROSION_ARCSEC / fp.DETECTOR_SCALE_ARCSEC - 29.6) < 0.1
    )
    assert invalid[:erosion, :].all() and invalid[:, :erosion].all()
    assert invalid[-erosion:, :].all() and invalid[:, -erosion:].all()
    assert not invalid[erosion + 1 : -erosion - 1, erosion + 1 : -erosion - 1][:60, :60].any()
    assert invalid[101:103, 101:103].all()  # masked native pixels stay masked
    assert np.allclose(registered[50:150, 50:150], 1.0, atol=1e-5)


def test_sip_registration_reproduces_world_positions_on_a_native_product(generated):
    product = generated.search_fixture.products[2]
    night = generated.search_fixture.night
    plain = np.zeros(product.image.shape, dtype=np.float32)
    star_world = night.wcs.pixel_to_world_values(1500.0, 1400.0)
    x, y = product.detector_wcs.world_to_pixel_values(*star_world)
    fp.plant_gaussian(plain, float(x), float(y), 100.0, sigma=1.5)
    registered, _ = fp.register_to_common_grid(
        plain, product.mask, product.detector_wcs, night.wcs, night.images.shape[1:],
        compute_mask=False,
    )  # fmt: skip
    window = registered[1390:1411, 1490:1511]
    yy, xx = np.mgrid[1390:1411, 1490:1511]
    cx = float((window * xx).sum() / window.sum())
    cy = float((window * yy).sum() / window.sum())
    assert abs(cx - 1500.0) < 0.15 and abs(cy - 1400.0) < 0.15


def test_inscribed_rectangle_is_all_true_and_maximal_on_a_known_shape():
    mask = np.zeros((96, 128), dtype=bool)
    mask[16:80, 8:104] = True
    mask[40:48, 56:64] = False
    bounds = fp.largest_inscribed_rect_px(mask)
    assert bounds is not None and fp.rect_all_true(mask, bounds)
    y0, y1, x0, x1 = bounds
    area = (y1 - y0 + 1) * (x1 - x0 + 1)
    assert area >= 64 * 48  # at least the half-plane rectangle beside the hole
    assert not fp.rect_all_true(mask, (y0, y1 + 8, x0, x1))


# 10 ---------------------------------------------------------------- monolithic resource envelope
def test_monolithic_full_quadrant_search_fits_the_process_tree_rss_budget():
    script = (
        "import resource, numpy as np\n"
        "from indoria.phase06.feasibility import SyntheticNight, _leave_one_out, _find_peaks\n"
        "H,W=3072,3080\n"
        "rng=np.random.default_rng(7)\n"
        "img=(rng.standard_normal((6,H,W),dtype=np.float32)*0.85)\n"
        "msk=np.zeros((6,H,W),bool)\n"
        "n=SyntheticNight('d',(1,)*6,(1,)*6,tuple(15.0*i for i in range(6)),(),None,img,msk,((1.,1.),),1)\n"
        "d,s=_leave_one_out(n,tuple(range(6)))\n"
        "for f in range(6): _find_peaks(d[f],s[f])\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True,
        cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin",
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )  # fmt: skip
    peak_mib = int(result.stdout.strip().splitlines()[-1]) / 1024.0
    assert peak_mib < 4096.0  # 4 GiB process-tree allowance (measured ~1.2 GiB)


def test_no_tiling_is_in_force_for_monolithic_products():
    assert fp.DETECTOR_SHAPE_YX == (3072, 3080)
    assert not hasattr(fp, "TILE_SIZE_PX")  # monolithic arrays: no tiling architecture
    assert resource.getrlimit(resource.RLIMIT_AS) is not None


# 13 -------------------------------------------------------- unchanged scientific search semantics
def test_search_semantics_and_thresholds_are_unchanged_on_a_full_product(generated):
    from indoria.phase06 import feasibility as f

    assert (f.MAXIMA_CAP, f.HYPOTHESIS_CAP, f.TEMPLATE_CAP, f.NOISE_SIGMA) == (64, 100_000, 8, 1.0)
    night = generated.search_fixture.night
    result = run_night_search(night, night.predictions)
    assert result.complete and not result.overflow_exposures
    assert max(result.maxima_per_exposure) <= f.MAXIMA_CAP
    assert result.censored_exposures == ()
