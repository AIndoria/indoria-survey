from itertools import pairwise

import pytest

from indoria.archive.irsa import ScienceExposure
from indoria.archive.observation_sets import (
    inherited_remote_failures,
    ordered_windows,
    retryable_terminal_request,
)
from indoria.experiments.schemas import _observation_selection_mode
from indoria.experiments.workflow import _query_metadata_rows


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


def test_metadata_only_query_parser_preserves_exact_requested_phase05_rows():
    columns = [
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "rcid",
        "filtercode",
        "nid",
        "expid",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "infobits",
    ]
    values = [
        "100",
        "20200102196597",
        "612",
        "1",
        "1",
        "0",
        "zr",
        "1",
        "100",
        "o",
        "2020-01-02",
        "2458850.69",
        "30",
        "0",
    ]
    body = (",".join(columns) + "\n" + ",".join(values) + "\n").encode()
    artifact = {"request_params": {"COLUMNS": ",".join(columns)}}

    parsed = _query_metadata_rows(body, artifact)

    assert parsed == [dict(zip(columns, values, strict=True))]


def test_metadata_only_query_parser_fails_closed_on_row_or_contract_mismatch():
    columns = [
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "rcid",
        "filtercode",
        "nid",
        "expid",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "infobits",
    ]
    values = [
        "100",
        "20200102196597",
        "612",
        "1",
        "1",
        "0",
        "zr",
        "1",
        "100",
        "o",
        "2020-01-02",
        "2458850.69",
        "30",
        "0",
    ]
    artifact = {"request_params": {"COLUMNS": ",".join(columns)}}
    with pytest.raises(ValueError, match="header differs"):
        _query_metadata_rows(
            (",".join(columns[:-1]) + "\n" + ",".join(values[:-1]) + "\n").encode(),
            artifact,
        )
    invalid = [*values]
    invalid[11] = "nan"
    with pytest.raises(ValueError, match="numeric value"):
        _query_metadata_rows(
            (",".join(columns) + "\n" + ",".join(invalid) + "\n").encode(),
            artifact,
        )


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


def test_dense_cadence_selection_is_deterministic_and_records_skippable_sequence():
    rows = [_row(i, 3 * i) for i in range(55)]
    first = ordered_windows(rows, limit=3)
    second = ordered_windows(list(reversed(rows)), limit=3)
    assert first == second
    assert len(first) == 3
    selected = first[0]
    assert len(selected) == 6
    assert [row["pid"] for row in selected] == ["0", "1", "2", "3", "4", "7"]
    selected_ids = {row["pid"] for row in selected}
    skipped = [
        row
        for row in rows
        if float(selected[0]["obsjd"]) <= float(row["obsjd"]) <= float(selected[-1]["obsjd"])
        and row["pid"] not in selected_ids
    ]
    assert [row["pid"] for row in skipped] == ["5", "6"]
    gaps = [
        (float(right["obsjd"]) - float(left["obsjd"])) * 1440 for left, right in pairwise(selected)
    ]
    assert all(2 <= gap <= 40 for gap in gaps)
    assert 20 <= (float(selected[-1]["obsjd"]) - float(selected[0]["obsjd"])) * 1440 <= 120


def test_cadence_first_observation_selection_schema_is_supported_and_strict():
    selection = {
        "method": "cadence_first_predeclared_six_exposure_v1",
        "member_count": 6,
        "selected_identities": [],
        "skipped_intervening": [],
    }
    assert _observation_selection_mode(selection) == "cadence_first_predeclared_six_exposure_v1"

    selection["unapproved_field"] = True
    with pytest.raises(ValueError, match="invalid temporal selection fields"):
        _observation_selection_mode(selection)
    with pytest.raises(ValueError, match="unsupported temporal selection method"):
        _observation_selection_mode({**selection, "method": "unapproved_method"})


def test_phase04_frozen_roster_selection_schema_is_supported_and_strict():
    selection = {
        "method": "phase04_frozen_roster_pretruth_v1",
        "member_count": 6,
        "selected_identities": [],
        "skipped_intervening": [],
    }
    assert _observation_selection_mode(selection) == "phase04_frozen_roster_pretruth_v1"

    selection["object_aware_ordering"] = {"pretruth_selection": True}
    with pytest.raises(ValueError, match="invalid temporal selection fields"):
        _observation_selection_mode(selection)


def test_terminal_retryable_product_failures_are_run_local_classifiable_evidence():
    assert retryable_terminal_request(
        {
            "error": "HTTPStatusError:503",
            "attempts": [
                {"status": 502, "error": "HTTPStatusError"},
                {"status": 503, "error": "HTTPStatusError"},
                {"status": 503, "error": "HTTPStatusError"},
            ],
        }
    )
    assert not retryable_terminal_request(
        {
            "error": "ConnectError:None",
            "attempts": [{"status": None, "error": "SSLError"}],
        }
    )
    assert not retryable_terminal_request(
        {
            "error": "HTTPStatusError:404",
            "attempts": [{"status": 404, "error": "HTTPStatusError"}],
        }
    )
    assert not retryable_terminal_request(
        {
            "error": "HTTPStatusError:503",
            "attempts": [
                {"status": 503, "error": "HTTPStatusError"},
                {"status": 503, "error": "HTTPStatusError"},
            ],
        }
    )


def test_remote_product_failure_is_inherited_without_cross_run_negative_cache():
    shared = _row(1, 0)
    exposure = ScienceExposure(shared)
    failure = {"code": "remote_unavailable", "product_url": exposure.product_url_for("science")}
    current_run = {failure["product_url"]: failure}
    first = inherited_remote_failures([shared], current_run)
    later_window = inherited_remote_failures([shared, _row(2, 10)], current_run)
    assert len(first) == 1
    assert len(later_window) == 1
    assert later_window[0]["failure"] == failure
    assert later_window[0]["product_kind"] == "science"
    assert inherited_remote_failures([shared], {}) == []
