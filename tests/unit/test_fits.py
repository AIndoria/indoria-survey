from pathlib import Path

import pytest

from indoria.images.fits import inspect
from indoria.images.preparation import TimestampConsistencyError, _timestamp_consistency


def test_real_derived_fixture_checks_time_wcs_and_checksums():
    root = Path(__file__).parents[2]
    r = inspect(root / "data/fixtures/ztf-science/science-32.fits")
    assert r["selected_image"]["shape"] == [32, 32]
    assert r["selected_image"]["finite_pixel_count"] == 1024
    assert r["selected_image"]["fits_checksum"]["checksum_valid"] == 1
    assert any(
        t["source_keyword"] == "OBSJD" and t["interpretation"] == "exposure_start"
        for t in r["timestamps"]
    )
    assert r["selected_image"]["wcs"]["center_pixel_zero_based"] == [15.5, 15.5]


def test_malformed_fits_rejected(tmp_path):
    p = tmp_path / "bad.fits"
    p.write_bytes(b"broken")
    with pytest.raises(ValueError):
        inspect(p)


def test_fixture_manifest_artifacts_match():
    import json

    from indoria.provenance.hashing import sha256_file

    root = Path(__file__).parents[2] / "data/fixtures/ztf-science"
    m = json.loads((root / "manifest.json").read_text())
    assert m["manifest_type"] == "fixture" and m["parent_size_bytes"] == 37872000
    for name, record in m["files"].items():
        assert sha256_file(root / name) == (record["sha256"], record["size_bytes"])


def _clock(source, keyword, raw):
    return {
        "source_type": source,
        "source_keyword": keyword,
        "raw_keyword": keyword,
        "raw_value": raw,
        "normalized_utc": "valid",
        "interpretation": "exposure_start",
    }


def test_ztf_observed_exposure_start_hierarchy_accepts_documented_secondary_offset():
    inspection = {
        "timestamps": [
            _clock("fits_header", "OBSJD", 2458341.7527894),
            _clock("fits_header", "OBSMJD", 58341.2527894),
            _clock("fits_header", "SHUTOPEN", "2018-08-11T06:04:02.293"),
            _clock("fits_header", "DATE-OBS", "2018-08-11T06:04:01.651"),
            _clock("irsa_metadata", "obsjd", "2458341.752789400"),
            _clock("irsa_metadata", "obsdate", "2018-08-11T06:04:01.651"),
        ]
    }
    record = _timestamp_consistency(inspection, {})
    assert record["source_keyword"] == "OBSJD"
    assert record["normalized_utc"].startswith("2018-08-11T06:04:01.004")
    assert record["policy"] == "ztf-exposure-start-hierarchy-v2"
    assert record["warnings"] == ["secondary_clock_disagreement:SHUTOPEN"]
    deltas = {
        item["source_keyword"]: item["delta_seconds_signed"] for item in record["comparisons"]
    }
    assert abs(deltas["SHUTOPEN"] - 1.289) < 0.002
    assert abs(deltas["obsjd"]) < 0.0001


def test_timestamp_numeric_and_secondary_thresholds_are_distinct():
    base = _clock("fits_header", "OBSJD", 2458341.7527894)
    with pytest.raises(TimestampConsistencyError, match="primary exposure-start"):
        _timestamp_consistency(
            {"timestamps": [base, _clock("fits_header", "OBSMJD", 58341.25280)]}, {}
        )
    five_second = _clock("fits_header", "SHUTOPEN", "2018-08-11T06:04:06.004")
    accepted = _timestamp_consistency({"timestamps": [base, five_second]}, {})
    assert "secondary_clock_disagreement:SHUTOPEN" in accepted["warnings"]
    gross = _clock("fits_header", "SHUTOPEN", "2018-08-11T06:04:06.005")
    with pytest.raises(TimestampConsistencyError, match="gross secondary"):
        _timestamp_consistency({"timestamps": [base, gross]}, {})


def test_timestamp_fallback_prefers_shutopen_then_archive_numeric_then_date():
    shutopen = _clock("fits_header", "SHUTOPEN", "2018-08-11T06:04:02.293")
    archive_jd = _clock("irsa_metadata", "obsjd", "2458341.752789400")
    archive_date = _clock("irsa_metadata", "obsdate", "2018-08-11T06:04:01.651")
    result = _timestamp_consistency({"timestamps": [archive_jd, archive_date, shutopen]}, {})
    assert result["source_keyword"] == "SHUTOPEN"
    assert "secondary_clock_disagreement:obsjd" in result["warnings"]
    date_result = _timestamp_consistency({"timestamps": [archive_date]}, {})
    assert date_result["source_keyword"] == "obsdate"
