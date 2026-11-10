from __future__ import annotations

import numpy as np
import pytest

from indoria.phase04.native_samples import (
    NativeSamplesError,
    attach_local_crowding,
    deterministic_sample_frame,
    high_confidence_truth_matches,
    inference_population,
    normalize_native_cutout,
)


def _candidate(sample_id: str, x: float, *, exposure: str = "exp-1", snr: float = 8.0) -> dict:
    return {
        "detection_id": sample_id,
        "exposure_id": exposure,
        "pixel_xy_zero_based": [x, 20.0],
        "ra_deg": 10.0 + x / 3600,
        "dec_deg": -2.0,
        "eligible": True,
        "stationary_group_id": None,
        "snr": snr,
    }


def test_inference_population_is_post_stationarity_only_and_stable():
    table = {
        "detections": [
            _candidate("kept", 10),
            {**_candidate("ineligible", 12), "eligible": False},
            {**_candidate("grouped", 14), "stationary_group_id": "stationary-1"},
            _candidate("suppressed", 16),
        ],
        "stationary_detection_ids": ["suppressed"],
    }
    assert [row["detection_id"] for row in inference_population([table])] == ["kept"]
    assert inference_population([table]) == inference_population([table])


def test_sample_frame_is_permutation_deterministic_and_reports_strata():
    rows = [_candidate(f"d-{i:03d}", float(i * 40), snr=float(i % 9 + 1)) for i in range(40)]
    rows = attach_local_crowding(rows)
    first = deterministic_sample_frame(rows, [], uniform_cap=5, per_quality_crowding_cell_cap=4)
    second = deterministic_sample_frame(
        list(reversed(rows)), [], uniform_cap=5, per_quality_crowding_cell_cap=4
    )
    assert [item["detection"]["detection_id"] for item in first["selected"]] == [
        item["detection"]["detection_id"] for item in second["selected"]
    ]
    assert first["frame_count"] == 40
    assert first["selected_count"] <= 21
    assert first["strata"]
    assert all(0 < row["inclusion_probability"] <= 1 for row in first["selected"])


def test_truth_association_is_one_to_one_at_frozen_radius():
    truths = {("w", "e"): [{"object_number": 42, "ra_deg": 10.0, "dec_deg": -2.0}]}
    candidates = {
        ("w", "e"): [
            {**_candidate("near", 0), "ra_deg": 10.0001},
            {**_candidate("far", 0), "ra_deg": 10.01},
        ]
    }
    output = high_confidence_truth_matches(truths, candidates)
    assert list(output) == ["near"]
    with pytest.raises(NativeSamplesError, match="radius_must_remain_2_arcsec"):
        high_confidence_truth_matches(truths, candidates, radius_arcsec=1.0)


def test_native_cutout_uses_fixed_channels_clipping_and_padding():
    image = np.arange(40 * 40, dtype=np.float32).reshape(40, 40)
    mask = np.zeros((40, 40), dtype=bool)
    background = np.zeros((40, 40), dtype=np.float32)
    rms = np.full((40, 40), 2.0, dtype=np.float32)
    image[20, 20] = 1000.0
    mask[21, 20] = True
    patch, metadata = normalize_native_cutout(image, mask, background, rms, 20.2, 20.1)
    assert patch is not None
    assert patch.shape == (31, 31, 2)
    assert patch.dtype == np.float32
    assert patch[15, 15, 0] == 1.0
    assert patch[16, 15, 1] == 1.0
    assert metadata["center_xy_rounded"] == [20, 20]
    assert metadata["channel_order"] == ["normalized_science", "bad_or_padded_mask"]
    padded, edge = normalize_native_cutout(image, mask, background, rms, 0, 0)
    assert padded is None
    assert edge["reason"] == "more_than_25_percent_invalid_or_padded"


def test_native_cutout_rejects_shape_and_nonfinite_center():
    image = np.zeros((40, 40))
    mask = np.zeros_like(image, dtype=bool)
    with pytest.raises(NativeSamplesError, match="array_shape_mismatch"):
        normalize_native_cutout(image, mask, np.zeros((39, 40)), np.ones_like(image), 20, 20)
    result, metadata = normalize_native_cutout(
        image, mask, image, np.ones_like(image), float("nan"), 20
    )
    assert result is None
    assert metadata["reason"] == "invalid_measured_center"
