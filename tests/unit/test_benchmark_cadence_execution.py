from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from indoria.benchmark.cadence_execution import (
    CadenceExecutionBudget,
    _broad_compatibility,
    _round_robin_bins,
    _select_cadence_cases,
    _shortlist_ranked_skybot_hits,
)
from indoria.provenance.storage import atomic_json


def _ranked_hit(number: int, bin_name: str, frames: int, distance: float) -> dict:
    return {
        "number": number,
        "magnitude_bin": bin_name,
        "broad_compatibility": {
            "alternatives": [
                {
                    "frames": frames,
                    "median_distance_arcsec": distance,
                }
            ]
        },
    }


def test_shortlist_preserves_two_per_bin_then_deterministic_global_fill():
    candidates = [
        _ranked_hit(1, "bright", 6, 1.0),
        _ranked_hit(2, "bright", 6, 2.0),
        _ranked_hit(3, "bright", 6, 3.0),
        _ranked_hit(4, "mid_bright", 6, 4.0),
        _ranked_hit(5, "mid_bright", 6, 5.0),
        _ranked_hit(6, "faint", 6, 6.0),
        _ranked_hit(7, "other", 6, 7.0),
        _ranked_hit(8, "other", 6, 8.0),
        _ranked_hit(9, "other", 6, 9.0),
    ]
    result = _shortlist_ranked_skybot_hits(candidates)
    assert len(result) == 8
    assert [row["number"] for row in result] == list(range(1, 9))


def test_round_robin_bins_uses_schedule_object_and_alternative_order():
    candidates = [
        {"magnitude_bin": "faint", "schedule_index": 1, "object_number": 9, "alternative_rank": 2},
        {"magnitude_bin": "bright", "schedule_index": 1, "object_number": 8, "alternative_rank": 1},
        {"magnitude_bin": "bright", "schedule_index": 0, "object_number": 4, "alternative_rank": 1},
        {"magnitude_bin": "faint", "schedule_index": 0, "object_number": 6, "alternative_rank": 1},
        {"magnitude_bin": "other", "schedule_index": 0, "object_number": 7, "alternative_rank": 1},
    ]
    result = _round_robin_bins(candidates)
    assert [
        (row["magnitude_bin"], row["schedule_index"], row["object_number"]) for row in result
    ] == [
        ("bright", 0, 4),
        ("faint", 0, 6),
        ("other", 0, 7),
        ("bright", 1, 8),
        ("faint", 1, 9),
    ]


def _case(index: int, *, strata: list[str], object_number: int | None = None) -> dict:
    night = f"2018-06-{16 + index // 2:02d}"
    identities = [
        [f"{night.replace('-', '')}{index:06d}{member:02d}", 284, 1, 1, "zr"] for member in range(6)
    ]
    start = datetime.fromisoformat(night + "T00:00:00+00:00") + timedelta(minutes=index)
    return {
        "case_id": f"case-{index}",
        "window_id": f"window-{index}",
        "physical_window_id": f"physical-{index}",
        "product_tuple": identities,
        "exposure_identities": identities,
        "detector_filter_night_group": [284, index + 1, 1, "zr", night],
        "utc_night": night,
        "window_start_utc": start.isoformat().replace("+00:00", "Z"),
        "object_number": object_number or index + 1,
        "strata": strata,
        "recovery_outcome": f"arbitrary-{index}",
    }


def test_case_selection_is_deterministic_and_meets_frozen_minimums():
    cases = [
        _case(0, strata=["slow"]),
        _case(1, strata=["fast"]),
        _case(2, strata=["faint"]),
        _case(3, strata=["crowded"]),
        _case(4, strata=["incomplete"]),
        _case(5, strata=["bright_clean"]),
        _case(6, strata=["bright_clean"]),
        _case(7, strata=["slow"]),
    ]
    selection = {
        "target_cases": 12,
        "minimum_cases": 8,
        "minimum_objects": 6,
        "minimum_windows": 6,
        "minimum_nights": 4,
        "minimum_strata": 3,
        "minimum_bright_clean": 2,
        "max_cases_per_object": 2,
        "max_cases_per_window": 1,
        "max_cases_per_night": 3,
    }
    result = _select_cadence_cases(cases, selection)
    permuted = _select_cadence_cases(list(reversed(cases)), selection)
    assert result["minimums_met"] is True
    assert result["selection_counts"]["cases"] == 8
    assert result["selection_counts"]["objects"] == 8
    assert result["selection_counts"]["windows"] == 8
    assert result["selection_counts"]["nights"] == 4
    assert result["selection_counts"]["bright_clean_cases"] == 2
    assert [row["case_id"] for row in result["cases"]] == [
        row["case_id"] for row in permuted["cases"]
    ]
    outcome_changed = [{**row, "recovery_outcome": "opposite-result"} for row in cases]
    changed_result = _select_cadence_cases(outcome_changed, selection)
    assert [row["case_id"] for row in result["cases"]] == [
        row["case_id"] for row in changed_result["cases"]
    ]


def test_case_selection_continues_past_rejected_candidate_in_same_stratum():
    cases = [
        _case(0, strata=["slow"]),
        _case(1, strata=["slow"]),
        _case(2, strata=["slow"]),
        _case(3, strata=["slow"]),
    ]
    cases[2]["exposure_identities"] = cases[0]["exposure_identities"]
    selection = {
        "target_cases": 3,
        "minimum_cases": 3,
        "minimum_objects": 3,
        "minimum_windows": 3,
        "minimum_nights": 2,
        "minimum_strata": 1,
        "minimum_bright_clean": 0,
        "max_cases_per_object": 2,
        "max_cases_per_window": 1,
        "max_cases_per_night": 3,
    }

    result = _select_cadence_cases(cases, selection)

    assert [row["case_id"] for row in result["cases"]] == ["case-0", "case-1", "case-3"]
    assert result["minimums_met"] is True
    assert {row["case_id"]: row["reason"] for row in result["quota_reasons"]}["case-2"] == (
        "overlapping_exposure_identity"
    )


def test_case_selection_has_no_per_stratum_or_exact_group_cap():
    cases = [_case(index, strata=["slow"]) for index in range(5)]
    # All candidates share the same detector/group label, but have distinct
    # physical windows, exposure identities, objects and nights.
    for case in cases:
        case["detector_filter_night_group"] = [284, 1, 1, "zr", "2018-06-15"]
    selection = {
        "target_cases": 5,
        "minimum_cases": 5,
        "minimum_objects": 5,
        "minimum_windows": 5,
        "minimum_nights": 4,
        "minimum_strata": 1,
        "minimum_bright_clean": 0,
        "max_cases_per_object": 2,
        "max_cases_per_window": 1,
        "max_cases_per_night": 3,
    }

    result = _select_cadence_cases(cases, selection)

    assert [row["case_id"] for row in result["cases"]] == [
        "case-0",
        "case-1",
        "case-2",
        "case-3",
        "case-4",
    ]
    assert result["selection_counts"]["primary_stratum_counts"]["slow"] == 5


def test_case_selection_uses_the_exact_product_tuple_without_string_coercion():
    earlier = _case(0, strata=["slow"])
    later = _case(1, strata=["slow"])
    shared_start = earlier["window_start_utc"]
    for item in (earlier, later):
        item["window_start_utc"] = shared_start
        item["object_number"] = 42
    earlier["product_tuple"] = [["pid", 2, 10, 1, "zr"]]
    later["product_tuple"] = [["pid", 10, 10, 1, "zr"]]
    selection = {
        "target_cases": 2,
        "minimum_cases": 1,
        "minimum_objects": 1,
        "minimum_windows": 1,
        "minimum_nights": 1,
        "minimum_strata": 1,
        "minimum_bright_clean": 0,
        "max_cases_per_object": 2,
        "max_cases_per_window": 1,
        "max_cases_per_night": 3,
    }

    result = _select_cadence_cases([later, earlier], selection)

    assert result["cases"][0]["case_id"] == earlier["case_id"]


def test_missing_skybot_position_error_uses_frozen_quarter_degree_substitute():
    from astropy.time import Time, TimeDelta

    mids = [
        Time("2018-06-15T00:00:00", scale="utc") + TimeDelta(10 * index * 60, format="sec")
        for index in range(6)
    ]
    rows = [{"ra": 0.0, "dec": 0.0} for _ in mids]
    alternative = {"ccdid": 10, "qid": 1}
    compatibility = _broad_compatibility(
        {
            "number": 42,
            "ra_deg": 0.5,
            "dec_deg": 0.0,
            "epoch": mids[0],
            "raw": {},
        },
        [alternative],
        [rows],
        mids,
    )
    assert compatibility["position_error_arcsec"] is None
    projected = compatibility["alternatives"][0]["projected"]
    assert projected[0]["threshold_arcsec"] == pytest.approx((0.35 + 0.25) * 3600)
    assert compatibility["alternatives"][0]["frames"] == 6


def test_failed_unknown_truth_transport_bytes_are_charged_conservatively(tmp_path: Path):
    budget = CadenceExecutionBudget(tmp_path, _source_info())
    try:
        operation = budget.reserve_truth(
            "skybot/unknown",
            "skybot",
            "e" * 64,
            "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",
            [("TIME", "2018-06-15 00:00:00")],
        )
        operation["transport_started"] = True
        budget.finish_truth("skybot/unknown", None, "unexpected transport failure")
        assert operation["bytes_charged"] == 15 * 1024**2
        assert budget.state["source_response_bytes_charged"] == 1234 + 15 * 1024**2
    finally:
        budget.close()


def test_failed_truth_before_transport_start_does_not_charge_unknown_bytes(tmp_path: Path):
    budget = CadenceExecutionBudget(tmp_path, _source_info())
    try:
        operation = budget.reserve_truth(
            "skybot/no-start",
            "skybot",
            "f" * 64,
            "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",
            [("TIME", "2018-06-15 00:00:00")],
        )
        budget.finish_truth("skybot/no-start", None, "deadline before transport")
        assert operation["bytes_charged"] == 0
        assert budget.state["source_response_bytes_charged"] == 1234
    finally:
        budget.close()


def test_cadence_curator_has_no_detector_or_linker_import_boundary():
    import ast

    source = Path("src/indoria/benchmark/cadence_execution.py").read_text("utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not any(
        name.startswith(("indoria.motion", "indoria.detector", "indoria.benchmark.score"))
        for name in imported
    )
    assert "run_phase02" not in source


def _source_info() -> dict:
    return {
        "freeze": {
            "plan_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "code_head": "c" * 40,
            "counters": {
                "source_response_bytes": 1234,
                "active_seconds": 10.0,
            },
        },
        "freeze_artifact": {"sha256": "d" * 64},
    }


def test_budget_persists_active_start_and_recovers_interrupted_interval(tmp_path: Path):
    budget = CadenceExecutionBudget(tmp_path, _source_info())
    assert budget.state["active_run_started_utc"] is not None
    prior_active = budget.state["active_seconds_charged"]
    budget.close()

    path = tmp_path / "data/derived/phase03-cadence-first-v1/execution-budget.json"
    state = json.loads(path.read_text("utf-8"))
    state["active_run_started_utc"] = (
        (datetime.now(UTC) - timedelta(seconds=2)).isoformat().replace("+00:00", "Z")
    )
    atomic_json(path, state)

    resumed = CadenceExecutionBudget(tmp_path, _source_info())
    assert resumed.state["active_seconds_charged"] >= prior_active + 1.0
    assert resumed.state["active_run_started_utc"] is not None
    resumed.close()
