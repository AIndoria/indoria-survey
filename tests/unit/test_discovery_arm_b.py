"""Arm B (archive difference products) contract, availability and non-substitution tests."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from discovery_synthetic import make_window

from indoria.discovery import frontend_b
from indoria.discovery.config import FROZEN


def _write_diff(path, exposure, reference_mean, status=1, shape=None):
    img = exposure.image.astype(np.float32) - np.float32(reference_mean)  # science minus reference
    img[:5, :] = np.nan  # archive NaNs mark bad pixels
    hdu = fits.PrimaryHDU(img, header=exposure.wcs.to_header())
    hdu.header["STATUS"] = status
    hdu.writeto(path, overwrite=True)  # no MAGZP: not part of the availability contract


def test_difference_url_follows_the_verified_ibe_pattern():
    sci = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2018/0712/286736/ztf_20180712286736_000283_zr_c01_o_q1_sciimg.fits"
    assert frontend_b.difference_url(sci).endswith("ztf_20180712286736_000283_zr_c01_o_q1_scimrefdiffimg.fits.fz")
    with pytest.raises(ValueError):
        frontend_b.difference_url(sci.replace("sciimg.fits", "mskimg.fits"))


def test_missing_or_status_zero_products_make_the_arm_unavailable_not_substituted(tmp_path):
    exposures, _ = make_window(n_stars=15, seed=2)
    paths = {}
    for k, e in enumerate(exposures):
        p = tmp_path / f"{e.exposure_id}.fits"
        _write_diff(p, e, 200.0, status=0 if k < 3 else 1)
        paths[e.exposure_id] = p
    out = frontend_b.run_arm_b(exposures, paths)
    assert isinstance(out, dict) and out["available"] is False and out["status"] == "ARM_B_UNAVAILABLE"
    assert out["usable_exposure_ids"] == [] and out["usable_exposures"] == 3
    assert sorted(set(out["products"].values())) == ["ok", "status_not_1"]
    paths2 = {e.exposure_id: tmp_path / "nope.fits" for e in exposures}
    assert frontend_b.run_arm_b(exposures, paths2)["products"][exposures[0].exposure_id] == "missing"


def test_shape_mismatch_is_rejected(tmp_path):
    exposures, _ = make_window(n_stars=10, seed=2)
    p = tmp_path / "bad.fits"
    fits.PrimaryHDU(np.zeros((10, 10), np.float32)).writeto(p)
    data, reason, _ = frontend_b.load_difference(p, exposures[0].image.shape)
    assert data is None and reason == "shape_mismatch"


def test_arm_b_links_a_mover_from_archive_style_differences(tmp_path):
    mover = (500.0, 400.0, 7.0, 3.0, 9000.0)
    with_m, _ = make_window(movers=[mover], n_stars=30, seed=4)
    without, _ = make_window(movers=[], n_stars=30, seed=4)
    paths = {}
    for e, base in zip(with_m, without, strict=True):  # reference = the mover-free static sky
        p = tmp_path / f"{e.exposure_id}.fits"
        noise = np.random.default_rng(int(e.exposure_id)).normal(0.0, 11.0, e.image.shape)
        img = (e.image - base.image + noise).astype(np.float32)
        hdu = fits.PrimaryHDU(img, header=e.wcs.to_header())
        hdu.header["STATUS"] = 1
        hdu.writeto(p)
        paths[e.exposure_id] = p
    result = frontend_b.run_arm_b(with_m, paths)
    assert result.arm == "B" and result.config_sha256 == FROZEN.sha256()
    speeds = [round(t.speed_arcsec_min, 1) for t in result.link.tracklets]
    assert round(float(np.hypot(7, 3)) * 1.012, 1) in speeds
    assert result.coverage["complete_exactly_once"]


def test_both_arms_share_extraction_and_linking_configuration():
    import inspect

    from indoria.discovery import frontend_a
    assert "cfg.extraction" in inspect.getsource(frontend_b) and "cfg.extraction" in inspect.getsource(frontend_a)
    assert "cfg.linking" in inspect.getsource(frontend_b) or "lk = cfg.linking" in inspect.getsource(frontend_b)


def _diff_files(tmp_path, exposures, *, bad=(), wcs_shift=None):
    paths = {}
    for k, e in enumerate(exposures):
        p = tmp_path / f"{e.exposure_id}.fits"
        header = e.wcs.to_header()
        if wcs_shift is not None and k in bad:
            header["CRVAL1"] = header["CRVAL1"] + wcs_shift / 3600.0
        hdu = fits.PrimaryHDU((e.image - 200.0).astype(np.float32), header=header)
        hdu.header["STATUS"] = 1
        hdu.writeto(p)
        if k not in bad or wcs_shift is not None:
            paths[e.exposure_id] = p
    return paths


def test_wcs_compatible_and_mismatch_fail_closed(tmp_path):
    exposures, _ = make_window(n_stars=15, seed=2)
    ok = _diff_files(tmp_path, exposures)
    data, reason, meta = frontend_b.load_difference(ok[exposures[0].exposure_id], exposures[0].image.shape, exposures[0].wcs)
    assert reason == "ok" and meta["wcs_max_disagreement_arcsec"] < 1e-6
    sub = tmp_path / "mis"
    sub.mkdir()
    bad = _diff_files(sub, exposures, bad=(0,), wcs_shift=0.5)  # 0.5 arcsec in RA
    _, reason, meta = frontend_b.load_difference(bad[exposures[0].exposure_id], exposures[0].image.shape, exposures[0].wcs)
    assert reason == "wcs_incompatible" and meta["wcs_max_disagreement_arcsec"] > FROZEN.arm_b.wcs_tolerance_arcsec
    # a product without any celestial WCS is also incompatible rather than assumed equal
    nowcs = tmp_path / "nowcs.fits"
    fits.PrimaryHDU(np.zeros(exposures[0].image.shape, np.float32), header=fits.Header({"STATUS": 1})).writeto(nowcs)
    assert frontend_b.load_difference(nowcs, exposures[0].image.shape, exposures[0].wcs)[1] == "wcs_incompatible"


@pytest.mark.parametrize("n_missing,expected_status", [(0, "ok"), (1, "ok"), (2, "ok"), (3, "ARM_B_UNAVAILABLE")])
def test_four_five_six_usable_products_are_evaluable_fewer_is_unavailable(tmp_path, n_missing, expected_status):
    exposures, _ = make_window(n_stars=60, seed=6, movers=[(500.0, 400.0, 7.0, 3.0, 9000.0)])
    paths = _diff_files(tmp_path, exposures)
    for e in exposures[len(exposures) - n_missing:]:
        paths.pop(e.exposure_id)
    out = frontend_b.run_arm_b(exposures, paths)
    if expected_status == "ok":
        assert out.arm == "B" and len(out.exposures) == 6 - n_missing
        assert sorted(out.exposures) == sorted(e.exposure_id for e in exposures[: 6 - n_missing])
    else:
        assert out["status"] == "ARM_B_UNAVAILABLE" and out["usable_exposure_ids"] == []


def test_arm_b_proxy_rule_is_the_documented_frozen_one():
    assert FROZEN.arm_b.reference_proxy == "background_subtracted_science_image"
    assert FROZEN.dipole.reference_to_peak_ratio == 1.5 and FROZEN.arm_b.magzp_required is False
    import inspect
    assert "sub_native[e.exposure_id]" in inspect.getsource(frontend_b.run_arm_b)


def test_invalid_rms_masked_pixels_counted_once(tmp_path):
    exposures, _ = make_window(n_stars=30, seed=8)
    exposures[0].image[256:384, 0:128] = 0.0  # zero-variance patch -> invalid rms cells
    paths = _diff_files(tmp_path, exposures)
    out = frontend_b.run_arm_b(exposures, paths, link=False)
    n = out.accounting[exposures[0].exposure_id]["invalid_rms_masked_pixels"]
    assert 0 < n <= 2 * 128 * 128 * 4  # per-tile counts summed once, not doubled
    assert n % 1 == 0
