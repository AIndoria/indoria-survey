import json
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from indoria.images.preparation import prepare_exposure
from indoria.motion.extract import Detection, extract_candidates, mask_from_ztf_bits
from indoria.motion.link import bounded_link_result, suppress_stationary


def _detection(index, minute, east, north=0.0, *, exposure=None):
    origin = SkyCoord(359.999, 80.0, unit="deg")
    sky = origin.spherical_offsets_by(east * u.arcsec, north * u.arcsec)
    return Detection(
        f"d{index}",
        exposure or f"e{index}",
        61000 + minute / 1440,
        sky.ra.deg,
        sky.dec.deg,
        ((0.04, 0.0), (0.0, 0.04)),
        east,
        north,
        1000,
        10,
        100,
        2.8,
        1.1,
        0,
        (0, 0, 0),
    )


def _wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [128, 128]
    wcs.wcs.crval = [359.999, 80.0]
    wcs.wcs.cd = np.array([[-1 / 3600, 0], [0, 1 / 3600]])
    return wcs


def test_hot_pixel_is_removed_cosmic_event_cannot_form_tracklet_and_streak_is_rejected():
    rng = np.random.default_rng(1337)
    base = 500 + rng.normal(0, 3, (256, 256))
    raw_mask = np.zeros((256, 256), dtype=np.uint16)
    raw_mask[90, 90] = 1  # bit zero: documented bad pixel
    mask, _ = mask_from_ztf_bits(raw_mask)
    hot = base.copy()
    hot[90, 90] += 5000
    hot_records = extract_candidates(
        hot,
        mask,
        _wcs(),
        exposure_id="hot",
        time_tai_mjd=61000,
        seeing_fwhm_px=2.8,
        registration_scatter_arcsec=0.2,
        exposure_seconds=30,
    )
    assert not any(d.eligible and np.hypot(d.x - 90, d.y - 90) < 2 for d in hot_records)

    unmasked = base.copy()
    unmasked[120, 120] += 8000
    unmasked_records = extract_candidates(
        unmasked,
        np.zeros_like(mask),
        _wcs(),
        exposure_id="unmasked-single-pixel",
        time_tai_mjd=61000,
        seeing_fwhm_px=2.8,
        registration_scatter_arcsec=0.2,
        exposure_seconds=30,
    )
    assert any(
        "shape_fwhm_ratio" in d.quality_reasons
        for d in unmasked_records
        if np.hypot(d.x - 120, d.y - 120) < 2
    )

    cosmic = base.copy()
    cosmic[110:113, 110:113] += 3000
    cosmic_records = extract_candidates(
        cosmic,
        np.zeros_like(mask),
        _wcs(),
        exposure_id="cosmic",
        time_tai_mjd=61000,
        seeing_fwhm_px=2.8,
        registration_scatter_arcsec=0.2,
        exposure_seconds=30,
    )
    assert any(d.eligible for d in cosmic_records)  # a single positive event may be point-like
    assert bounded_link_result(cosmic_records).tracklets == ()

    streak = base.copy()
    streak[150:153, 80:180] += 500
    streak_records = extract_candidates(
        streak,
        np.zeros_like(mask),
        _wcs(),
        exposure_id="streak",
        time_tai_mjd=61000,
        seeing_fwhm_px=2.8,
        registration_scatter_arcsec=0.2,
        exposure_seconds=30,
    )
    assert any("shape_axis_ratio" in d.quality_reasons for d in streak_records)
    assert bounded_link_result(streak_records).tracklets == ()


def test_noise_only_and_recurrent_subtraction_artifact_controls():
    rng = np.random.default_rng(2026)
    noise = 600 + rng.normal(0, 4, (256, 256))
    found = extract_candidates(
        noise,
        np.zeros_like(noise, dtype=bool),
        _wcs(),
        exposure_id="noise",
        time_tai_mjd=61000,
        seeing_fwhm_px=2.8,
        registration_scatter_arcsec=0.2,
        exposure_seconds=30,
    )
    assert not any(d.eligible for d in found)
    assert bounded_link_result(found).tracklets == ()

    recurrent = [
        _detection(500 + i, i * 10, 0.02 * (-1) ** i, 0.03 * i, exposure=f"artifact-{i}")
        for i in range(5)
    ]
    stationary, groups, _ = suppress_stationary(recurrent)
    assert len(stationary) == 5
    assert len(groups) == 1
    assert (
        bounded_link_result([d for d in recurrent if d.detection_id not in stationary]).tracklets
        == ()
    )


def test_candidate_extraction_accepts_noncontiguous_crop_mask():
    rng = np.random.default_rng(20261105)
    image = 500 + rng.normal(0, 3, (256, 256))
    mask = np.zeros((256, 512), dtype=bool)[:, ::2]
    assert mask.shape == image.shape
    assert not mask.flags.c_contiguous
    detections = extract_candidates(
        image,
        mask,
        _wcs(),
        exposure_id="noncontiguous-mask",
        time_tai_mjd=61000,
        seeing_fwhm_px=2.8,
        registration_scatter_arcsec=0.2,
        exposure_seconds=30,
    )
    assert isinstance(detections, list)


def test_missing_detection_is_not_filled_and_timestamps_remain_ordered():
    complete = [_detection(600 + i, i * 10, i * 10, exposure=f"drop-{i}") for i in (0, 1, 3, 4)]
    result = bounded_link_result(complete)
    assert len(result.tracklets) == 1
    assert result.tracklets[0].member_ids == tuple(f"d{600 + i}" for i in (0, 1, 3, 4))
    inconsistent = [_detection(700 + i, i * 10, i * 10, exposure=f"bad-time-{i}") for i in range(4)]
    inconsistent[2] = _detection(702, 5, 20, exposure="bad-time-2")
    assert bounded_link_result(inconsistent).tracklets == ()


def test_accelerated_motion_is_rejected_and_strict_subsets_are_recorded():
    accelerated = [
        _detection(750 + i, i * 10, (0, 10, 30, 60)[i], exposure=f"accel-{i}") for i in range(4)
    ]
    assert bounded_link_result(accelerated).tracklets == ()
    linear = [_detection(760 + i, i * 10, i * 10, exposure=f"linear-{i}") for i in range(5)]
    result = bounded_link_result(linear)
    assert len(result.tracklets) == 1 and len(result.tracklets[0].member_ids) == 5
    assert result.discarded_subsets
    assert all(x["reason"] == "passing_strict_superset" for x in result.discarded_subsets)


def test_common_absolute_wcs_shift_does_not_change_relative_motion_and_bad_pair_is_rejected(
    tmp_path,
):
    baseline = [_detection(790 + i, i * 10, i * 10, 0, exposure=f"base-{i}") for i in range(4)]
    values = [_detection(800 + i, i * 10, i * 10 + 120, 0, exposure=f"shift-{i}") for i in range(4)]
    base_link = bounded_link_result(baseline)
    link = bounded_link_result(values)
    assert len(link.tracklets) == 1
    assert abs(link.tracklets[0].speed_arcsec_min - base_link.tracklets[0].speed_arcsec_min) < 0.005

    fixture_dir = Path(__file__).parents[2] / "data/fixtures/phase02"
    science = next(fixture_dir.glob("exposure-00-science.fits"))
    mask = next(fixture_dir.glob("exposure-00-mask.fits"))
    bad_mask = tmp_path / "shifted-mask.fits"
    with fits.open(mask) as hdus:
        hdus[0].header["CRVAL2"] += 2 / 3600
        hdus.writeto(bad_mask)
    row = json.loads((fixture_dir / "observation-set.json").read_text())["exposures"][0]["row"]
    with pytest.raises(ValueError, match="science/mask WCS registration"):
        prepare_exposure(science, bad_mask, row, exposure_id="bad-wcs")
