import pytest

from indoria.benchmark.selection import (
    assign_strata,
    neutral_case_id,
    numeric_asteroids,
    select_object_aware_cases,
    select_stratified,
)


def test_sorted_numbered_objects_before_quota():
    assert [
        x["number"] for x in numeric_asteroids([{"number": 10}, {"number": 2}, {"number": None}])
    ] == [2, 10]


def test_case_id_has_no_truth_fields():
    assert neutral_case_id(["a", "b"]) == neutral_case_id(["a", "b"])
    assert neutral_case_id(["a", "b"]) != neutral_case_id(["a", "c"])


def test_overlapping_tags_and_order():
    assert assign_strata(
        {"speed_arcsec_min": 0.4, "predicted_v": 20, "crowded": True, "usable_frames": 4}
    ) == ("slow", "faint", "crowded", "incomplete")


@pytest.mark.parametrize(
    ("magnitude", "expected"),
    [
        (None, ()),
        (18.5, ("slow", "bright_clean")),
        (18.5001, ("slow",)),
        (19.0, ("slow", "faint")),
        (21.5, ("slow", "faint")),
        (21.5001, ()),
    ],
)
def test_magnitude_bounds_gate_all_strata(magnitude, expected):
    case = {
        "speed_arcsec_min": 0.4,
        "predicted_v": magnitude,
        "crowded": False,
        "usable_frames": 6,
    }
    assert assign_strata(case) == expected


def test_priority_assignment_does_not_reenter_full_lower_priority_quota():
    def case(number, window, start, tags):
        return {
            "object_number": number,
            "window_id": window,
            "window_start_utc": start,
            "strata": tags,
        }

    # Three slow+faint cases have the same first-priority category. Once the
    # slow quota is full, the third must not re-enter the faint quota ahead of
    # a genuinely faint-first case. The overlapping tags remain diagnostic.
    cases = [
        case(30, "w3", "2020-01-03", ["slow", "faint"]),
        case(20, "w2", "2020-01-02", ["slow", "faint"]),
        case(10, "w1", "2020-01-01", ["slow", "faint"]),
        case(40, "w4", "2020-01-04", ["faint"]),
        # This earlier duplicate object/window cannot displace the ordered
        # first case and verifies both fixed identity constraints.
        case(10, "w1", "2019-12-31", ["fast"]),
    ]

    selected = select_stratified(cases)

    assert [(c["object_number"], c["window_id"]) for c in selected["cases"]] == [
        (10, "w1"),
        (20, "w2"),
        (40, "w4"),
    ]
    assert selected["stratum_counts"]["slow"] == 2
    assert selected["stratum_counts"]["faint"] == 1
    assert selected["cases"][0]["strata"] == ["slow", "faint"]


def test_phase03_windows_exclude_only_exact_phase02_set():
    from indoria.benchmark.selection import ordered_phase03_windows

    rows = []
    # Six positions every 10 minutes form one exact Phase 02 window plus overlapping alternatives.
    for i, minute in enumerate((0, 10, 20, 30, 40, 50)):
        rows.append(
            {
                "field": "1",
                "ccdid": "1",
                "qid": "1",
                "filtercode": "zr",
                "filefracday": f"20180101{minute:06d}",
                "obsjd": str(2458119.5 + minute / 1440),
                "pid": str(i),
                "obsdate": "2018-01-01T00:00:00Z",
            }
        )
    identity = lambda row: (
        row["filefracday"],
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        row["filtercode"],
    )
    exact_window = tuple(identity(row) for row in rows)
    windows = ordered_phase03_windows(
        rows, max_groups=24, windows_per_group=3, excluded_windows={exact_window}
    )
    assert len(windows) == 3
    assert all(tuple(identity(row) for row in window) != exact_window for window in windows)
    assert all(any(identity(row) in exact_window for row in window) for window in windows)


def test_object_aware_quotas_enforce_independence_and_keep_outcomes_out():
    cases = []
    tags = [
        ["slow", "bright_clean"],
        ["slow", "bright_clean"],
        ["fast"],
        ["fast"],
        ["faint"],
        ["faint"],
        ["crowded"],
        ["incomplete"],
    ]
    for index, strata in enumerate(tags):
        day = index + 1
        cases.append(
            {
                "case_id": f"case-{index}",
                "object_number": index + 1,
                "window_id": f"window-{index}",
                "physical_window_id": f"window-{index}",
                "window_start_utc": f"2018-08-{day:02d}T00:00:00Z",
                "utc_night": f"2018-08-{day:02d}",
                "pool_hash_rank": f"{index:064x}",
                "product_tuple": [[f"201808{day:02d}000000", 540, 10, 1, "zr"]],
                "exposure_identities": [[f"201808{day:02d}000000", 540, 10, 1, "zr"]],
                "detector_filter_night_group": [540, 10, 1, "zr", f"2018-08-{day:02d}"],
                "strata": strata,
            }
        )
    result = select_object_aware_cases(cases)
    assert result["minimums_met"]
    assert len(result["cases"]) == 8
    assert result["bright_clean_cases"] == 2
    assert result["unique_objects"] == result["unique_windows"] == 8
    with pytest.raises(ValueError, match="cannot consume detector outcomes"):
        select_object_aware_cases([{**cases[0], "recovered": True}])


def test_object_aware_selection_continues_after_rejection_within_stratum():
    cases = []
    for index in range(4):
        day = index + 1
        exposure = [f"201808{day:02d}000000", 540, 10, 1, "zr"]
        cases.append(
            {
                "case_id": f"case-{index}",
                "object_number": index + 1,
                "window_id": f"window-{index}",
                "physical_window_id": f"window-{index}",
                "window_start_utc": f"2018-08-{day:02d}T00:00:00Z",
                "utc_night": f"2018-08-{day:02d}",
                "pool_hash_rank": f"{index:064x}",
                "product_tuple": [exposure],
                "exposure_identities": [exposure],
                "detector_filter_night_group": [540, 10, 1, "zr", f"2018-08-{day:02d}"],
                "strata": ["slow"],
            }
        )
    cases[2]["exposure_identities"] = cases[0]["exposure_identities"]

    result = select_object_aware_cases(
        cases,
        target_cases=3,
        minimum_cases=3,
        minimum_objects=3,
        minimum_windows=3,
        minimum_nights=2,
        minimum_strata=1,
        minimum_bright_clean=0,
    )

    assert [row["case_id"] for row in result["cases"]] == ["case-0", "case-1", "case-3"]
    assert result["minimums_met"] is True
    assert {row["case_id"]: row["reason"] for row in result["quota_reasons"]}["case-2"] == (
        "overlapping_exposure_identity"
    )
