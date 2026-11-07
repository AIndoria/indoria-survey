from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from indoria.benchmark.curate import _speed_and_geometry
from indoria.experiments.workflow import _crop_set
from indoria.images.preparation import PreparedExposure


def _prepared(exposure_index: int) -> PreparedExposure:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.crpix = [100.5, 100.5]
    # Small per-exposure WCS translation ensures each actual crop center is
    # derived from the anchor sky coordinate rather than one shared pixel point.
    wcs.wcs.crval = [150.0 - exposure_index * 2 / 3600, 20.0 + exposure_index / 3600]
    wcs.wcs.cd = np.array([[-1 / 3600, 0.0], [0.0, 1 / 3600]])
    image = np.zeros((200, 200), dtype=np.float64)
    mask = np.zeros((200, 200), dtype=bool)
    return PreparedExposure(
        exposure_id=f"e{exposure_index}",
        science_path=Path("science.fits"),
        mask_path=Path("mask.fits"),
        image=image,
        mask=mask,
        wcs=wcs,
        start_utc="2020-01-01T00:00:00Z",
        start_tai_mjd=58849.00042824074 + exposure_index / 144,
        midpoint_tai_mjd=58849.00060185185 + exposure_index / 144,
        exposure_seconds=30.0,
        seeing_fwhm_px=2.5,
        inspection={},
        mask_evidence={},
        quality={},
        science_sha256="a" * 64,
        mask_sha256="b" * 64,
    )


def test_multiexposure_geometry_uses_the_same_rounded_crop_and_pixel_frame():
    exposures = [_prepared(i) for i in range(6)]
    cropped, transforms = _crop_set(exposures, 100)
    assert len({(item.wcs.wcs.crpix[0], item.wcs.wcs.crpix[1]) for item in cropped}) > 1
    times = [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(minutes=10 * i) for i in range(6)]
    rows = []
    for i, item in enumerate(cropped):
        # Three pixels per ten minutes at one arcsecond per pixel is 0.3
        # arcsec/min, inside the frozen slow-speed boundary.
        ra, dec = item.wcs.pixel_to_world_values(35 + 3 * i, 50)
        rows.append({"ra_deg": float(ra), "dec_deg": float(dec)})
    config = SimpleNamespace(
        raw={
            "selection": {
                "central_roi_margin_px": 20,
                "minimum_speed_arcsec_min": 0.3,
                "maximum_speed_arcsec_min": 30.0,
            }
        }
    )
    result = _speed_and_geometry(exposures, rows, times, config, roi_pixels=100)
    assert result["usable_frames"] == 6
    assert result["geometrically_usable"] == [True] * 6
    assert abs(result["speed_arcsec_min"] - 0.3) < 0.01
    assert all(transform["width"] == 100 for transform in transforms)


def test_speed_fit_and_usable_span_use_tai_across_leap_second():
    from astropy.time import Time

    from indoria.benchmark.curate import _truth_times

    utc_times = [
        Time(value, format="isot", scale="utc")
        for value in (
            "2016-12-31T23:59:50",
            "2016-12-31T23:59:55",
            "2016-12-31T23:59:60",
            "2017-01-01T00:00:05",
            "2017-01-01T00:00:10",
            "2017-01-01T00:00:15",
        )
    ]
    exposures = [
        replace(
            _prepared(i),
            start_tai_mjd=float(value.tai.mjd),
            midpoint_tai_mjd=float(value.tai.mjd),
        )
        for i, value in enumerate(utc_times)
    ]
    _starts, mids, _ends = _truth_times(exposures)
    assert mids[2].isot.startswith("2016-12-31T23:59:60")

    cropped, _ = _crop_set(exposures, 100)
    tai_offsets_seconds = [(value.tai - utc_times[0].tai).to_value("sec") for value in utc_times]
    ra0, dec0 = cropped[0].wcs.pixel_to_world_values(50, 50)
    origin = SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg, frame="icrs")
    rows = []
    for seconds in tai_offsets_seconds:
        point = origin.spherical_offsets_by(10 * seconds / 60 * u.arcsec, 0 * u.arcsec)
        rows.append({"ra_deg": float(point.ra.deg), "dec_deg": float(point.dec.deg)})
    config = SimpleNamespace(
        raw={
            "selection": {
                "central_roi_margin_px": 20,
                "minimum_speed_arcsec_min": 0.3,
                "maximum_speed_arcsec_min": 30.0,
            }
        }
    )

    result = _speed_and_geometry(exposures, rows, mids, config, roi_pixels=100)

    assert abs(result["speed_arcsec_min"] - 10.0) < 0.1
    assert result["usable_frames"] == 6
    assert abs(result["usable_span_minutes"] - 26 / 60) < 1e-8
