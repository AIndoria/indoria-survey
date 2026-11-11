from dataclasses import replace

import pytest

from indoria.benchmark.cadence_first import CadenceGroupKey, metadata_query_params
from indoria.phase05.roster import (
    Phase05RosterError,
    WindowCandidate,
    _dense_segments,
    _positive_object_aware_groups,
    _rank_hash,
    _schedule_stratum,
    _select_candidates,
    _slots,
    _successful_truth_groups,
    _validate_request_params,
)


def _metadata_row(expid: int, minute: int, *, field: int = 700) -> dict:
    return {
        "expid": expid,
        "filefracday": f"20180615{minute:06d}",
        "field": field,
        "ccdid": 1,
        "qid": 1,
        "filtercode": "zr",
        "obsdate": "2018-06-15T00:00:00Z",
        "obsjd": str(2460000.0 + minute / 1440.0),
        "exptime": "30",
    }


def _candidate(field: int, night: str, stratum: str, base_expid: int) -> WindowCandidate:
    products = tuple((f"20180615{base_expid + index:06d}", field, 1, 1, "zr") for index in range(6))
    candidate = WindowCandidate(
        field_id=field,
        utc_night=night,
        ccdid=1,
        qid=1,
        stratum=stratum,
        exposure_ids=tuple(range(base_expid, base_expid + 6)),
        product_identities=products,
        start_obsjd=2460000.0,
        end_obsjd=2460000.03,
        objective_squared_minutes=0.0,
        queue_sha256="",
    )
    return replace(candidate, queue_sha256=_rank_hash(candidate))


def test_truth_freshness_uses_only_successful_nonempty_groups():
    rows = [
        {
            "response_semantics": "complete_nonempty",
            "group": ["2018-06-15", 700, "zr"],
        },
        {
            "response_semantics": "complete_empty_http_200",
            "group": ["2018-06-16", 701, "zr"],
        },
        {"response_semantics": "failed", "group": ["2018-06-17", 702, "zr"]},
    ]

    positive, statuses = _successful_truth_groups(rows)

    assert positive == {("2018-06-15", 700)}
    assert statuses == {
        "complete_nonempty": 1,
        "complete_empty_http_200": 1,
        "failed": 1,
    }


def test_retained_ibe_request_must_match_exact_metadata_contract():
    key = CadenceGroupKey("2018-06-15", 700)
    params = list(metadata_query_params(key, (0.0, 0.0)).items())

    _validate_request_params(params, key)

    wrong_filter = [
        (name, value.replace("filtercode='zr'", "filtercode='zg'") if name == "WHERE" else value)
        for name, value in params
    ]
    with pytest.raises(Phase05RosterError, match="request_contract_mismatch"):
        _validate_request_params(wrong_filter, key)
    with pytest.raises(Phase05RosterError, match="params_invalid"):
        _validate_request_params([["WHERE"]], key)


def test_object_aware_freshness_projects_positive_rows_without_object_ids():
    groups = _positive_object_aware_groups(
        [
            {
                "status": "complete",
                "hit_count": 2,
                "group": [700, 10, 1, "zr", "2018-06-15"],
                "object_number": 123,
            },
            {
                "status": "complete",
                "hit_count": 0,
                "group": [701, 10, 1, "zr", "2018-06-16"],
                "object_number": 456,
            },
            {
                "status": "failed",
                "hit_count": 9,
                "group": [702, 10, 1, "zr", "2018-06-17"],
                "object_number": 789,
            },
        ]
    )

    assert groups == {("2018-06-15", 700)}


def test_phase05_scheduler_is_truth_free_deterministic_and_respects_exclusions():
    rows = [_metadata_row(index, 2 * index) for index in range(40)]
    slots, inconsistent = _slots(rows)
    segments = _dense_segments(slots)
    assert inconsistent == []
    assert [len(segment) for segment in segments] == [40]

    short = _schedule_stratum(slots, segments, rows, "short", set(), set())
    short_permuted = _schedule_stratum(slots, segments, list(reversed(rows)), "short", set(), set())
    long = _schedule_stratum(slots, segments, rows, "long", set(), set())

    assert short == short_permuted
    assert short is not None and long is not None
    assert (short[1][0], short[1][-1]) == (0, 20)
    assert 20 <= (short[6] - short[5]) * 1440 < 50
    assert 50 <= (long[6] - long[5]) * 1440 <= 120

    excluded_identity = short[4][1]
    excluded_exposure = (rows[4]["filefracday"], 4)
    without_excluded = _schedule_stratum(
        slots,
        segments,
        rows,
        "short",
        {excluded_identity},
        {excluded_exposure},
    )
    assert without_excluded is not None
    assert excluded_identity not in without_excluded[4]
    assert 4 not in without_excluded[1]


def test_hash_rank_depends_only_on_frozen_window_identity():
    original = _candidate(700, "2018-06-15", "short", 100)
    alternate = replace(original, objective_squared_minutes=999.0)

    assert _rank_hash(original) == _rank_hash(alternate)


def test_global_selection_never_reuses_field_night_or_exposure():
    candidates = [
        _candidate(700, "2018-06-15", "short", 100),
        _candidate(700, "2018-06-16", "long", 200),
        _candidate(701, "2018-06-15", "long", 300),
        _candidate(702, "2018-06-17", "short", 400),
    ]

    selected, rejected = _select_candidates(candidates)

    assert len(selected) == 2
    assert len({item.field_id for item in selected}) == 2
    assert len({item.utc_night for item in selected}) == 2
    assert not set.intersection(*({x[0] for x in item.product_identities} for item in selected))
    assert len(rejected) == 2
    assert {reason for item in rejected for reason in item["reasons"]} == {
        "repeated_field",
        "repeated_utc_night",
    }


def test_global_selection_rank_order_does_not_depend_on_truth_fields():
    first = _candidate(701, "2018-06-16", "short", 500)
    second = _candidate(702, "2018-06-17", "short", 600)
    # Candidate records do not contain truth, detection or recovery values;
    # sorting is fully determined by the identity hash and frozen caps.
    assert _select_candidates([first, second]) == _select_candidates([second, first])
