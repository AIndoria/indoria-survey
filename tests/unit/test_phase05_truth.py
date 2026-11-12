from __future__ import annotations

import httpx
import pytest
from astropy.time import Time

from indoria.benchmark.truth import SKYBOT_URL, parse_skybot_response
from indoria.benchmark.truth_client import TruthClient, TruthRequestError
from indoria.phase05.truth import (
    MAX_RESPONSE_BYTES,
    RESOURCE_LEDGER_PATH,
    SKYBOT_QUEUE_PATH,
    SKYBOT_RESULTS_PATH,
    Phase05TruthError,
    _build_truth_inventory,
    _phase05_linker_totals,
    _phase05_window_workload_entry,
    _phase06_association_status,
    _reserve_request_row,
    _settle,
    _skybot_screen,
    _utc_midpoint_from_tai_mjd,
    _write,
)


def _geometry():
    return {
        "query_epoch_utc": "2020-01-01T00:00:00Z",
        "midpoint_utc": [
            "2020-01-01T00:00:00Z",
            "2020-01-01T00:10:00Z",
            "2020-01-01T00:20:00Z",
            "2020-01-01T00:30:00Z",
            "2020-01-01T00:40:00Z",
            "2020-01-01T00:50:00Z",
        ],
        "exposure_ids": [str(i) for i in range(6)],
        "roi_geometry": [
            {"center_icrs_deg": [0.01, 10.0], "roi_corner_radius_arcsec": 800.0} for _ in range(6)
        ],
    }


def test_skybot_bad_position_and_unknown_uncertainty_are_conservatively_retained():
    rows = parse_skybot_response(
        b'[{"Num":"123","Name":"test","RA (deg)":"bad","DEC (deg)":10}]',
        "complete_nonempty",
        preserve_invalid_positions=True,
    )
    assert rows[0]["number"] == 123
    assert rows[0]["ra_deg"] is None
    invalid = _skybot_screen(rows[0], _geometry())
    assert invalid["plausible"] is True
    assert invalid["position_status"] == "invalid_or_unavailable_conservatively_retained"
    assert len(invalid["exposure_decisions"]) == 6

    valid = _skybot_screen(
        {"number": 124, "ra_deg": 180.0, "dec_deg": 10.0, "raw": {}}, _geometry()
    )
    assert valid["plausible"] is True
    assert all(
        x["reason"] == "unknown_uncertainty_conservatively_retained"
        for x in valid["exposure_decisions"]
    )


def test_skybot_only_rejects_when_every_epoch_is_provably_outside():
    result = _skybot_screen(
        {
            "number": 12,
            "ra_deg": 180.0,
            "dec_deg": 10.0,
            "raw": {"Err (arcsec)": "0.1"},
        },
        _geometry(),
    )
    assert result["plausible"] is False
    assert len(result["exposure_decisions"]) == 6
    assert all(x["reason"] == "provably_outside_outer_bound" for x in result["exposure_decisions"])


def test_tolerant_skybot_parser_preserves_numbered_rows_and_is_permutation_stable():
    first = b'[{"Num":"2","Name":"b","RA (deg)":"bad","DEC (deg)":0},{"Num":"1","Name":"a","RA (deg)":1,"DEC (deg)":0}]'
    second = b'[{"Num":"1","Name":"a","RA (deg)":1,"DEC (deg)":0},{"Num":"2","Name":"b","RA (deg)":"bad","DEC (deg)":0}]'
    a = parse_skybot_response(first, "complete_nonempty", preserve_invalid_positions=True)
    b = parse_skybot_response(second, "complete_nonempty", preserve_invalid_positions=True)
    assert [(x["number"], x["position_status"]) for x in a] == [
        (x["number"], x["position_status"]) for x in b
    ]
    with pytest.raises(ValueError, match="invalid SkyBoT coordinate"):
        parse_skybot_response(first, "complete_nonempty")


def test_request_budget_is_reserved_before_transport_then_settled(tmp_path):
    ledger = {
        "skybot_logical_requests": 0,
        "horizons_logical_requests": 0,
        "source_response_bytes": 0,
        "truth_active_seconds": 0.0,
        "pre_truth_campaign_active_seconds": 10.0,
        "attempt_count": 0,
        "requests": [],
    }
    request = {
        "ordinal": 0,
        "window_id": "window-a",
        "request": {"request_sha256": "request-a", "url": "https://example.invalid", "params": []},
    }
    _reserve_request_row(tmp_path, ledger, "skybot", request)
    assert ledger["skybot_logical_requests"] == 1
    assert ledger["attempt_count"] == 3
    assert ledger["source_response_bytes"] == 3 * MAX_RESPONSE_BYTES
    assert ledger["truth_active_seconds"] == 4 * 60 * 60
    assert (tmp_path / RESOURCE_LEDGER_PATH).is_file()

    evidence = {
        "attempts": [{"bytes": 17, "status": 200}],
        "response_sha256": "a" * 64,
        "response_size_bytes": 17,
        "cache_hit": False,
    }
    _settle(tmp_path, ledger, "skybot", request, evidence, None, 2.0, 1000.0)
    assert ledger["attempt_count"] == 1
    assert ledger["source_response_bytes"] == 17
    assert ledger["truth_active_seconds"] == 2.0
    assert ledger["requests"][0]["status"] == "complete"
    assert ledger["requests"][0]["request_sha256"] == "request-a"
    from indoria.phase05.truth import _validate_resource_ledger

    _validate_resource_ledger(ledger)


def test_settlement_without_a_durable_reservation_fails_closed(tmp_path):
    with pytest.raises(Phase05TruthError, match="without_prior_reservation"):
        _settle(
            tmp_path,
            {"requests": []},
            "skybot",
            {"request": {"request_sha256": "missing"}},
            {"attempts": []},
            None,
            0.1,
            0.0,
        )


def test_phase06_handoff_distinguishes_incomplete_truth_from_scoped_nonassociation():
    no_edges = {"window-a": {"tracklets": {}, "alternatives": {}, "assignments": {}}}
    assert _phase06_association_status("track-a", no_edges, {"coverage_partial": True}) == (
        "truth_unavailable",
        [],
    )
    assert _phase06_association_status("track-a", no_edges, {"coverage_partial": False}) == (
        "unmatched",
        [],
    )


def test_phase05_score_workload_accepts_populated_and_null_summaries_without_inventing_counts():
    successful = {
        "ordinal": 0,
        "window_id": "window-success",
        "status": "success",
        "summary": {"linker_counts": {"seeds": 4, "hypotheses": 2}},
        "execution_provenance": {"elapsed_seconds": 12.5, "peak_rss_bytes": 4096},
    }
    failed = {
        "ordinal": 1,
        "window_id": "window-failed",
        "status": "failed",
        "failure_code": "linker_deadline",
        "failure_stage": "linking",
        "summary": None,
    }
    unavailable = {
        "ordinal": 2,
        "window_id": "window-unavailable",
        "status": "unavailable",
        "failure_code": "product_unavailable",
        "failure_stage": "preparation",
        "summary": None,
    }
    not_started = {
        "ordinal": 3,
        "window_id": "window-not-started",
        "status": "failed",
        "failure_code": "campaign_resource_cap",
        "failure_stage": "not_started_campaign_cap",
        "summary": None,
    }
    successful_table = {
        "candidate_table": {
            "detections": [{"eligible": True}, {"eligible": False}],
            "stationary_groups": [{"group_id": "stationary-1"}],
        },
        "tracklet_table": {"tracklets": [{"tracklet_id": "track-1"}]},
    }

    entries = [
        _phase05_window_workload_entry(successful, successful_table),
        _phase05_window_workload_entry(failed, None),
        _phase05_window_workload_entry(unavailable, None),
        _phase05_window_workload_entry(not_started, None),
    ]
    totals = _phase05_linker_totals([successful, failed, unavailable, not_started])

    assert entries[0]["linker_counters"] == {"seeds": 4, "hypotheses": 2}
    assert entries[0]["raw_detections"] == 2
    assert entries[0]["eligible_detections"] == 1
    assert entries[0]["stationary_groups"] == 1
    assert entries[0]["accepted_tracklets"] == 1
    assert entries[1] == {
        "ordinal": 1,
        "window_id": "window-failed",
        "execution_status": "failed",
        "failure_code": "linker_deadline",
        "failure_stage": "linking",
        "raw_detections": 0,
        "eligible_detections": 0,
        "stationary_groups": 0,
        "accepted_tracklets": 0,
        "linker_counters": {},
        "runtime_seconds": None,
        "peak_rss_bytes": None,
    }
    assert entries[2]["execution_status"] == "unavailable"
    assert entries[2]["failure_code"] == "product_unavailable"
    assert entries[2]["failure_stage"] == "preparation"
    assert entries[2]["raw_detections"] == 0
    assert entries[2]["accepted_tracklets"] == 0
    assert entries[2]["linker_counters"] == {}
    assert entries[3]["execution_status"] == "failed"
    assert entries[3]["failure_code"] == "campaign_resource_cap"
    assert entries[3]["failure_stage"] == "not_started_campaign_cap"
    assert entries[3]["raw_detections"] == 0
    assert entries[3]["eligible_detections"] == 0
    assert entries[3]["accepted_tracklets"] == 0
    assert entries[3]["linker_counters"] == {}
    assert totals == {"seeds": 4, "hypotheses": 2}
    assert _phase05_linker_totals([failed, unavailable, not_started]) == {}

    replay_a = {"windows": entries, "linker_counters": totals}
    replay_b = {
        "windows": [
            _phase05_window_workload_entry(successful, successful_table),
            _phase05_window_workload_entry(failed, None),
            _phase05_window_workload_entry(unavailable, None),
            _phase05_window_workload_entry(not_started, None),
        ],
        "linker_counters": _phase05_linker_totals([successful, failed, unavailable, not_started]),
    }
    assert replay_a == replay_b


def test_phase05_score_workload_rejects_missing_or_malformed_summaries():
    with pytest.raises(Phase05TruthError, match="freeze_b_case_summary_missing"):
        _phase05_window_workload_entry(
            {"ordinal": 0, "window_id": "missing", "status": "failed"}, None
        )

    with pytest.raises(Phase05TruthError, match="freeze_b_case_summary_not_object"):
        _phase05_window_workload_entry(
            {
                "ordinal": 1,
                "window_id": "malformed",
                "status": "failed",
                "summary": [],
            },
            None,
        )


@pytest.mark.parametrize("summary", ([], "bad", 0, False))
def test_phase05_score_workload_rejects_non_null_malformed_summary(summary):
    case = {
        "ordinal": 0,
        "window_id": "window-malformed",
        "status": "failed",
        "summary": summary,
    }
    with pytest.raises(Phase05TruthError, match="freeze_b_case_summary_not_object"):
        _phase05_window_workload_entry(case, None)
    with pytest.raises(Phase05TruthError, match="freeze_b_case_summary_not_object"):
        _phase05_linker_totals([case])


@pytest.mark.parametrize(
    "utc_stamp",
    (
        "2016-12-31T23:59:59.123",
        "2016-12-31T23:59:60.123",
        "2017-01-01T00:00:00.123",
        "2020-01-01T12:34:56.789",
    ),
)
def test_prepared_tai_midpoint_converts_to_canonical_utc_with_leap_and_ms(utc_stamp):
    original = Time(utc_stamp, format="isot", scale="utc")
    assert _utc_midpoint_from_tai_mjd(float(original.tai.mjd)) == utc_stamp + "Z"


def test_truth_inventory_window_scoping_preserves_queue_order_and_releases_preparation(
    tmp_path, monkeypatch
):
    import gc
    import weakref

    from indoria.phase05 import truth

    class PreparedProbe:
        pass

    prepared_refs = []
    prepare_calls = []

    def prepare_window(_root, window, _products, _rows):
        gc.collect()
        assert all(ref() is None for ref in prepared_refs)
        probe = PreparedProbe()
        prepared_refs.append(weakref.ref(probe))
        prepare_calls.append(window["window_id"])
        return [probe], [probe], []

    monkeypatch.setattr(truth, "_load_products", lambda _root, _freeze: ({}, {}))
    monkeypatch.setattr(truth, "_prepared_window", prepare_window)
    monkeypatch.setattr(
        truth,
        "_canonical_truth_rows",
        lambda _root, window, item, _prepared, _cropped: (
            [],
            {"eligibility": {"eligible": True}, "window_id": window["window_id"]},
        ),
    )
    _write(tmp_path / SKYBOT_QUEUE_PATH, {"queue": []})
    _write(tmp_path / SKYBOT_RESULTS_PATH, {"results": []})
    requests = []
    results = []
    for ordinal, window_id, object_number in (
        (0, "window-a", 101),
        (1, "window-b", 202),
        (2, "window-a", 303),
    ):
        request_sha = f"request-{ordinal}"
        requests.append(
            {
                "ordinal": ordinal,
                "window_id": window_id,
                "window_ordinal": 0 if window_id == "window-a" else 1,
                "object_number": object_number,
                "request": {"request_sha256": request_sha},
                "screening": {},
            }
        )
        results.append(
            {
                "ordinal": ordinal,
                "window_id": window_id,
                "object_number": object_number,
                "request_sha256": request_sha,
                "status": "complete",
                "ephemeris": [],
                "observer_metadata": {},
                "response_artifact": {},
            }
        )
    queue = {
        "ordered_requests": requests,
        "queue_sha256": "queue",
        "skybot_queue_sha256": "skybot-queue",
        "skybot_results_sha256": "skybot-results",
        "screening_by_window": {"window-a": {}, "window-b": {}},
    }
    inventory = _build_truth_inventory(
        tmp_path,
        {
            "ordered_windows": [
                {"window_id": "window-a"},
                {"window_id": "window-b"},
            ]
        },
        queue,
        results,
        tmp_path,
    )

    assert prepare_calls == ["window-a", "window-b"]
    assert [row["object_number"] for row in inventory["object_windows"]] == [101, 202, 303]


def test_truth_client_cache_preserves_invalid_numbered_skybot_positions(tmp_path):
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json=[{"Num": "456", "Name": "unknown position", "RA (deg)": "bad", "DEC (deg)": 0}],
        )

    client = TruthClient(
        tmp_path,
        cache_directory=tmp_path / "cache",
        preserve_invalid_skybot_positions=True,
        transport=httpx.MockTransport(respond),
    )
    try:
        body_path, evidence = client.get(SKYBOT_URL, [("TIME", "2020-01-01T00:00:00Z")])
        assert body_path is not None
        assert evidence["response_semantics"] == "complete_nonempty"
    finally:
        client.close()

    cached_client = TruthClient(
        tmp_path,
        cache_directory=tmp_path / "cache",
        preserve_invalid_skybot_positions=True,
        transport=httpx.MockTransport(respond),
    )
    try:
        cached_path, cached_evidence = cached_client.get(
            SKYBOT_URL, [("TIME", "2020-01-01T00:00:00Z")]
        )
        assert cached_path is not None
        assert cached_evidence["cache_hit"] is True
        assert calls and len(calls) == 1
        rows = parse_skybot_response(
            cached_path.read_bytes(),
            cached_evidence["response_semantics"],
            preserve_invalid_positions=True,
        )
        assert rows[0]["number"] == 456
        assert rows[0]["ra_deg"] is None
    finally:
        cached_client.close()


def test_truth_client_deadline_preflight_adds_request_local_zero_attempt_evidence(tmp_path):
    calls = []
    client = TruthClient(
        tmp_path,
        deadline_seconds=2.0,
        transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200, json=[])
        ),
    )
    client.deadline = -1.0
    try:
        with pytest.raises(TruthRequestError, match="truth_deadline_exceeded"):
            client.get(SKYBOT_URL, [("TIME", "2020-01-01T00:00:00Z")])
        assert calls == []
        assert len(client.evidence) == 1
        assert client.evidence[0]["attempts"] == []
        assert client.evidence[0]["status"] == "deadline_before_attempt"
    finally:
        client.close()
