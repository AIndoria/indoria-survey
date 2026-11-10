from __future__ import annotations

import numpy as np
import pytest

from indoria.phase04.leakage import (
    LeakageError,
    build_components,
    content_sha256,
    cross_epoch_source_edges,
    exposed_sample_ids_from_context,
    hamming_distance,
    make_split_manifest,
    near_duplicate_pairs,
    normalized_shift_correlation,
    perceptual_hash_64,
    split_components,
    verify_split_manifest,
)


def _sample(sample_id: str, **group_keys) -> dict:
    return {
        "sample_id": sample_id,
        "group_keys": group_keys,
        "exposed_status": False,
    }


def test_leakage_edges_are_transitive_and_hash_split_deterministic():
    rows = [
        _sample("a", observing_night="2018-01-01"),
        _sample("b", source_identity="source-7"),
        _sample("c", source_identity="source-7", observing_night="2018-01-02"),
        _sample("d", observing_night="2018-01-03"),
    ]
    components = build_components(rows, extra_edges=[("a", "b")])
    assert ("a", "b", "c") in components
    result = split_components(rows, exposed_sample_ids={"a"}, extra_edges=[("a", "b")])
    assert {result.assignments[key] for key in ("a", "b", "c")} == {"diagnostic_only"}
    assert (
        result.assignments
        == split_components(rows, exposed_sample_ids={"a"}, extra_edges=[("a", "b")]).assignments
    )
    assert len(set(result.component_ids.values())) == 2


def test_giant_component_is_never_cut_to_recover_sample_size():
    rows = [_sample(f"s{i:02d}", observing_night="same-night") for i in range(20)]
    result = split_components(rows)
    assert len(result.components) == 1
    assert len(set(result.assignments.values())) == 1
    assert len(set(result.component_ids.values())) == 1


def test_exposed_flag_propagates_to_entire_connected_component():
    rows = [
        {**_sample("exposed", field_id=22), "exposed_status": True},
        _sample("same-field", field_id=22),
        _sample("fresh", field_id=23),
    ]
    result = split_components(rows)
    assert result.assignments["exposed"] == "diagnostic_only"
    assert result.assignments["same-field"] == "diagnostic_only"
    assert result.assignments["fresh"] in {"train", "validation", "test"}


def test_phase02_phase03_exposure_context_excludes_connected_identity_edges():
    rows = [
        _sample(
            "same-night",
            observing_night="2018-07-25",
            field_id=999,
            exposure_ids=["new-exposure"],
        ),
        _sample(
            "same-field",
            observing_night="2018-07-26",
            field_id=726,
            exposure_ids=["newer-exposure"],
        ),
        _sample(
            "same-object",
            observing_night="2018-08-01",
            field_id=998,
            known_object_id="153002",
            window_id="new-window",
        ),
        _sample(
            "fresh",
            observing_night="2018-08-02",
            field_id=997,
            exposure_ids=["another-exposure"],
        ),
    ]
    excluded = exposed_sample_ids_from_context(
        rows,
        exposed_nights=["2018-07-25"],
        exposed_fields=[726],
        exposed_exposures=["unused-phase02-exposure"],
        exposed_windows=["old-window"],
        exposed_objects=[153002],
    )
    assert excluded == {"same-night", "same-field", "same-object"}


def test_cross_epoch_wcs_sources_connect_transitively_and_handle_ra_wrap():
    rows = [
        _sample(
            "east",
            exposure_ids=["e1"],
            source_position_icrs_deg={"ra_deg": 359.99999, "dec_deg": 10.0},
        ),
        _sample(
            "west",
            exposure_ids=["e2"],
            source_position_icrs_deg={"ra_deg": 0.00001, "dec_deg": 10.0},
        ),
        _sample(
            "far",
            exposure_ids=["e3"],
            source_position_icrs_deg={"ra_deg": 12.0, "dec_deg": 10.0},
        ),
    ]
    assert cross_epoch_source_edges(rows) == [("east", "west")]
    splits = make_split_manifest(rows)
    assert splits["component_count"] == 2
    assert splits["sample_assignments"]["east"] == splits["sample_assignments"]["west"]


def test_same_exposure_is_not_added_as_cross_epoch_wcs_edge():
    rows = [
        _sample(
            "one",
            exposure_ids=["shared"],
            source_position_icrs_deg={"ra_deg": 12.0, "dec_deg": 15.0},
        ),
        _sample(
            "two",
            exposure_ids=["shared"],
            source_position_icrs_deg={"ra_deg": 12.0, "dec_deg": 15.0},
        ),
    ]
    assert cross_epoch_source_edges(rows) == []


def test_extra_split_edges_fail_closed_on_malformed_input():
    rows = [_sample("one"), _sample("two")]
    with pytest.raises(LeakageError, match="shape"):
        make_split_manifest(rows, extra_edges=[("one", "two", "unexpected")])
    with pytest.raises(LeakageError, match="self_reference"):
        make_split_manifest(rows, extra_edges=[("one", "one")])


def test_split_manifest_freezes_components_edges_and_exclusions():
    rows = [
        _sample("a", observing_night="n1", field_id=1, exposure_ids=["e1"]),
        _sample("b", observing_night="n2", field_id=2, exposure_ids=["e2"]),
        _sample("c", observing_night="n3", field_id=3, exposure_ids=["e3"]),
    ]
    manifest = make_split_manifest(
        rows,
        exposed_sample_ids={"a"},
        extra_edges=[("b", "c")],
    )
    verify_split_manifest(rows, manifest)
    assert manifest["sample_assignments"]["a"] == "diagnostic_only"
    assert manifest["sample_assignments"]["b"] == manifest["sample_assignments"]["c"]
    changed = dict(manifest)
    changed["extra_edges"] = []
    with pytest.raises(LeakageError, match="replay_mismatch"):
        verify_split_manifest(rows, changed)


def test_pixel_content_hash_and_near_duplicate_confirmation():
    rng = np.random.default_rng(41)
    image = rng.normal(size=(31, 31)).astype(np.float32)
    mask = np.zeros((31, 31), dtype=bool)
    assert content_sha256(image, mask) == content_sha256(image.copy(), mask.copy())
    digest = perceptual_hash_64(image, mask)
    assert len(digest) == 16
    assert hamming_distance(digest, digest) == 0
    shifted = np.roll(image, 1, axis=0)
    corr = normalized_shift_correlation(image, shifted, mask, np.roll(mask, 1, axis=0))
    assert corr > 0.98
    pairs = near_duplicate_pairs(
        [
            {"sample_id": "one", "science": image, "mask": mask},
            {"sample_id": "two", "science": image.copy(), "mask": mask.copy()},
        ]
    )
    assert pairs == [("one", "two", pytest.approx(1.0))]


def test_perceptual_hash_is_only_a_candidate_key_without_pixel_confirmation():
    rows = [
        {**_sample("one"), "perceptual_hash": "0" * 16},
        {**_sample("two"), "perceptual_hash": "0" * 16},
    ]
    assert build_components(rows) == (("one",), ("two",))


def test_pixel_confirmation_fails_closed_on_shape_errors():
    with pytest.raises(LeakageError, match="shape"):
        content_sha256(np.ones((4, 4)), np.ones((3, 3)))
