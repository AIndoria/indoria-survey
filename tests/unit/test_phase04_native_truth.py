import pytest

from indoria.phase04.native_truth import NativeTruthError, _product_maps, numbered_shortlist


def test_native_truth_shortlist_is_numeric_and_permutation_independent():
    rows = [
        {"number": 20, "ra_deg": 1.0, "dec_deg": 2.0},
        {"number": 3, "ra_deg": 1.1, "dec_deg": 2.1},
        {"number": 10, "ra_deg": 1.2, "dec_deg": 2.2},
    ]
    expected = [
        {"number": 3, "ra_deg": 1.1, "dec_deg": 2.1},
        {"number": 10, "ra_deg": 1.2, "dec_deg": 2.2},
    ]
    assert numbered_shortlist(rows) == expected
    assert numbered_shortlist(list(reversed(rows))) == expected
    assert numbered_shortlist(rows, limit=0) == []


def test_native_truth_shortlist_rejects_conflicting_duplicate_number():
    rows = [
        {"number": 3, "ra_deg": 1.0, "dec_deg": 2.0},
        {"number": 3, "ra_deg": 1.1, "dec_deg": 2.0},
    ]
    with pytest.raises(NativeTruthError, match="skybot_duplicate_number_conflicting_positions"):
        numbered_shortlist(rows)


def test_native_geometry_index_keeps_science_separate_from_mask():
    science = {
        "window_id": "window-1",
        "exposure_id": "exposure-1",
        "product_kind": "science",
        "path": "science.fits",
    }
    mask = {
        "window_id": "window-1",
        "exposure_id": "exposure-1",
        "product_kind": "mask",
        "path": "mask.fits",
    }
    indexed = _product_maps({"products": [science, mask]})

    assert indexed[("window-1", "exposure-1", "science")] == science
    assert indexed[("window-1", "exposure-1", "mask")] == mask
