from indoria.benchmark.selection import assign_strata, neutral_case_id, numeric_asteroids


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
