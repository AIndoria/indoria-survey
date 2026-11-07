from types import SimpleNamespace

import numpy as np
from astropy.wcs import WCS

from indoria.benchmark.curate import (
    _crowding,
    _inventory_crowding_cut,
    _process_preordered_objects,
)


def test_preordered_object_failures_do_not_skip_later_identities():
    seen = []
    objects = [{"number": 2}, {"number": 7}, {"number": 11}]

    def process(obj):
        seen.append(obj["number"])
        if obj["number"] == 2:
            raise ValueError("malformed object response")
        return {
            "candidate": {"case_id": f"case-{obj['number']}"},
            "truth_artifact": {"sha256": str(obj["number"])},
            "request_evidence": [{"status": "ok"}],
        }

    completed, evidence, stop = _process_preordered_objects(objects, process)

    assert seen == [2, 7, 11]
    assert [item["candidate"]["case_id"] for item in completed] == ["case-7", "case-11"]
    assert [item["status"] for item in evidence] == ["failed", "curated", "curated"]
    assert evidence[0]["failure"]["reason"] == "malformed object response"
    assert stop is None


def test_budget_exhaustion_records_all_remaining_numbered_identities():
    seen = []
    objects = [{"number": 2}, {"number": 7}, {"number": 11}]

    def process(obj):
        seen.append(obj["number"])
        if obj["number"] == 7:
            raise RuntimeError("truth_request_cap_exceeded")
        return {
            "candidate": {"case_id": f"case-{obj['number']}"},
            "truth_artifact": {"sha256": str(obj["number"])},
        }

    completed, evidence, stop = _process_preordered_objects(objects, process)

    assert seen == [2, 7]
    assert len(completed) == 1
    assert [item["object_number"] for item in evidence] == [2, 7, 11]
    assert evidence[-1]["status"] == "not_processed"
    assert stop == "truth_request_cap_exceeded"


def test_inventory_crowding_cut_includes_zero_object_and_truth_failed_windows():
    windows = [
        {
            "window_id": "w1",
            "quality": {},
            "cases": [{"object_number": 1}],
            "crowding": {"fraction": 0.0},
        },
        {"window_id": "w2", "quality": {}, "cases": [], "crowding": {"fraction": 0.1}},
        {
            "window_id": "w3",
            "quality": {},
            "status": "truth_failed_after_preparation",
            "crowding": {"fraction": 0.2},
        },
        {
            "window_id": "w4",
            "quality": {},
            "cases": [{"object_number": 4}],
            "crowding": {"fraction": 0.3},
        },
    ]

    values, cut, complete, denominator = _inventory_crowding_cut(windows)

    assert values == {"w1": 0.0, "w2": 0.1, "w3": 0.2, "w4": 0.3}
    assert cut == 0.225
    assert complete is True
    assert denominator == 4


def test_crowding_denominator_uses_unmasked_pixels_without_truth_trajectory():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.crpix = [64.5, 64.5]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.cd = np.array([[-1 / 3600, 0.0], [0.0, 1 / 3600]])
    mask = np.zeros((128, 128), dtype=bool)
    mask[:8, :] = True
    exposure = SimpleNamespace(image=np.zeros((128, 128)), mask=mask, wcs=wcs)

    result = _crowding([exposure], [[]], config=SimpleNamespace())

    detail = result["exposures"][0]
    assert result["fraction"] == 0.0
    assert detail["trajectory_count"] == 0
    assert detail["unmasked_pixels"] == 120 * 128
    assert detail["denominator_unmasked_nontrajectory_pixels"] == 120 * 128
    assert result["no_truth_trajectory_behavior"].startswith("exclude no pixels")


def test_window_crowding_uses_pooled_pixel_denominator(monkeypatch):
    import sep

    class Background:
        def __init__(self, image, mask, bw, bh):
            self.shape = image.shape

        def back(self):
            return np.zeros(self.shape)

        def rms(self):
            return np.ones(self.shape)

    monkeypatch.setattr(sep, "Background", Background)
    first = np.zeros((64, 64))
    first[0, 0] = 10
    first_exposure = SimpleNamespace(image=first, mask=np.zeros(first.shape, dtype=bool), wcs=None)
    second = np.zeros((64, 64))
    second[0, 0] = 10
    second_mask = np.ones(second.shape, dtype=bool)
    second_mask[0, 0] = False
    second_exposure = SimpleNamespace(image=second, mask=second_mask, wcs=None)

    result = _crowding([first_exposure, second_exposure], [[], []], config=SimpleNamespace())

    assert result["denominator_unmasked_nontrajectory_pixels"] == 4097
    assert result["pixels_above_local_background_plus_5_rms"] == 2
    assert result["fraction"] == 2 / 4097
