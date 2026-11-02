from indoria.archive.observation_sets import ordered_windows


def _row(index, minute, *, field="700", ccd="1", qid="1", filtercode="zr"):
    jd = 2460000 + minute / 1440
    return {
        "pid": str(index),
        "filefracday": f"20231105{100000 + index:06d}",
        "field": field,
        "ccdid": ccd,
        "qid": qid,
        "filtercode": filtercode,
        "imgtypecode": "o",
        "obsdate": "2023-11-05",
        "obsjd": str(jd),
        "exptime": "30",
    }


def test_observation_windows_keep_exact_grouping_and_earliest_valid_start():
    rows = [_row(i, minute) for i, minute in enumerate((0, 10, 20, 30, 40, 50))]
    rows.extend(
        (_row(20, 5, ccd="2"), _row(21, 15, ccd="2"), _row(22, 25, ccd="2"), _row(23, 35, ccd="2"))
    )
    windows = ordered_windows(rows)
    assert windows
    assert all(len(window) >= 4 for window in windows)
    assert windows[0][0]["obsjd"] == rows[0]["obsjd"]
    assert {row["ccdid"] for row in windows[0]} == {"1"}
    assert 20 <= (float(windows[0][-1]["obsjd"]) - float(windows[0][0]["obsjd"])) * 1440 <= 120


def test_observation_window_rejects_mixed_filter_or_out_of_range_gaps():
    valid = [_row(i, minute) for i, minute in enumerate((0, 10, 20, 30))]
    # A filter change and a 50 minute gap each split the exact query group.
    assert (
        ordered_windows(valid[:2] + [_row(2, 20, filtercode="zg"), _row(3, 30, filtercode="zg")])
        == []
    )
    assert ordered_windows([_row(i, minute) for i, minute in enumerate((0, 50, 100, 150))]) == []
