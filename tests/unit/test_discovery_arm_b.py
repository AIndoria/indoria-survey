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
    hdu = fits.ImageHDU(img) if False else fits.PrimaryHDU(img)
    hdu.header["STATUS"] = status
    hdu.header["MAGZP"] = 26.0
    hdu.writeto(path, overwrite=True)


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
    assert isinstance(out, dict) and out["available"] is False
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
        hdu = fits.PrimaryHDU(img)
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
