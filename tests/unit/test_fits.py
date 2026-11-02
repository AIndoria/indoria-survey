from pathlib import Path

from indoria.images.fits import inspect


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
    import pytest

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
