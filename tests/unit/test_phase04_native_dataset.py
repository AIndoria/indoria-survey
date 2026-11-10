from __future__ import annotations

import pytest
from astropy.time import Time

from indoria.phase04.native_dataset import (
    NativeDatasetError,
    _exposure_product_identity,
    _truth_frames,
)


def _prospect(*, inside: bool = True, uncertainty: float = 0.01) -> dict:
    exposure_ids = [f"2018062435628{i}:385:1:1:zr" for i in range(6)]
    return {
        "status": "complete",
        "object_number": 123,
        "window_id": "window-1",
        "exact_magnitude_median": 18.0,
        "response": {"sha256": "a" * 64},
        "eligibility": {
            "truth_speed_arcsec_min": 1.5,
            "truth_uncertainty_qualified_by_exposure": [True] * 6,
            "projected_positions": [
                {
                    "exposure_id": exposure_id,
                    "inside_margin": inside,
                    "x_crop": 100 + index,
                    "y_crop": 200,
                }
                for index, exposure_id in enumerate(exposure_ids)
            ],
        },
        "ephemeris": [
            {
                "time_utc": f"2018-06-24T08:3{index}:00Z",
                "ra_deg": 10.0 + index / 3600,
                "dec_deg": -2.0,
                "predicted_v": 18.0,
                "ellipse_major_3sigma_arcsec": uncertainty,
                "coordinate_frame": "ICRF",
                "angular_units": "degrees",
                "uncertainty_semantics": "formal_3sigma",
            }
            for index in range(6)
        ],
    }


def test_truth_frames_keep_only_exact_roi_and_uncertainty_qualified_appearances():
    window = {
        "exposures": [
            {
                "exposure_id": f"2018062435628{i}:385:1:1:zr",
                "midpoint_tai_mjd": float(Time(f"2018-06-24T08:3{i}:00", scale="utc").tai.mjd),
            }
            for i in range(6)
        ]
    }
    frames, appearances = _truth_frames({"horizons_prospects": [_prospect()]}, {"window-1": window})
    assert len(appearances) == 6
    assert len(frames) == 6
    assert appearances[0]["object_number"] == 123
    assert appearances[0]["formal_3sigma_major_arcsec"] == 0.01
    outside, none = _truth_frames(
        {"horizons_prospects": [_prospect(inside=False)]}, {"window-1": window}
    )
    assert outside == {}
    assert none == []
    uncertain, none = _truth_frames(
        {"horizons_prospects": [_prospect(uncertainty=1.01)]}, {"window-1": window}
    )
    assert uncertain == {}
    assert none == []


def test_truth_frame_fails_closed_on_ephemeris_exposure_cardinality():
    prospect = _prospect()
    prospect["ephemeris"].pop()
    window = {
        "exposures": [
            {
                "exposure_id": f"2018062435628{i}:385:1:1:zr",
                "midpoint_tai_mjd": float(Time(f"2018-06-24T08:3{i}:00", scale="utc").tai.mjd),
            }
            for i in range(6)
        ]
    }
    with pytest.raises(NativeDatasetError, match="exposure_cardinality_mismatch"):
        _truth_frames({"horizons_prospects": [prospect]}, {"window-1": window})


def test_truth_frame_skips_only_recorded_missing_wcs_windows():
    prospect = _prospect()
    prospect["eligibility"] = {
        "available_science_wcs_count": 0,
        "missing_science_wcs": True,
        "eligibility_reasons": ["science_wcs_unavailable"],
    }
    assert _truth_frames({"horizons_prospects": [prospect]}, {"window-1": {}}) == ({}, [])


def test_exposure_identity_parser_is_strict():
    assert _exposure_product_identity("20180624356285:385:1:2:zr") == (
        "20180624356285",
        385,
        1,
        2,
        "zr",
    )
    with pytest.raises(NativeDatasetError, match="exposure_identity_invalid"):
        _exposure_product_identity("bad:identity")
