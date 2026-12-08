import hashlib
import itertools
import json

import pytest
from discovery_synthetic import votable

from indoria.discovery import exclusions, metadata, operations
from indoria.discovery.selection import SelectionRule


def csv_row(pid, expid=None, field=100, ccd=7, qid=1, seeing=2.1, maglimit=20.4, obsjd=2459800.5, ra=150.0, dec=10.0,
            ffd="20220614012345", infobits=0, date="2022-06-14 00:30:00+00"):
    return f"{pid},{expid or pid + 1},{field},{ccd},{qid},zr,o,{infobits},{seeing},{maglimit},{obsjd},{date},{ra},{dec},{ffd}"


def test_adql_pins_endpoint_columns_and_constraints():
    rule = SelectionRule()
    q = metadata.build_adql(rule, 2459580.5, 2459610.5)
    for token in ("ztf.ztf_current_meta_sci", "filtercode='zr'", "imgtypecode='o'", "infobits=0", "ccdid IN (6,7,10,11)", "qid=1",
                  "seeing BETWEEN 1.5 AND 4.0", "maglimit>=19.5", "dec BETWEEN -39.0 AND 39.0", "ORDER BY obsjd, pid"):
        assert token in q, token
    assert metadata.TAP_URL == "https://irsa.ipac.caltech.edu/TAP/sync"
    params = dict(metadata.query_params(q))
    assert params["FORMAT"] == "votable" and params["MAXREC"] == str(metadata.MAXREC) == "200000" and params["QUERY"] == q


def test_chunks_cover_the_frozen_date_range_exactly_once():
    chunks = metadata.jd_chunks(SelectionRule())  # revision 10: 2020-02-02 .. 2021-12-30 (formatting only; nothing is queried)
    assert chunks[0][0] == pytest.approx(2458881.5) and chunks[-1][1] == pytest.approx(2459579.5)
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:], strict=False))


def test_malformed_rows_are_rejected_with_reasons_and_duplicates_resolved_deterministically():
    body = votable([csv_row(1), csv_row(2, seeing="x"), csv_row(3, ra=400.0), csv_row(4, ffd="123"),
                    csv_row(9, obsjd=2459800.6), csv_row(8, obsjd=2459800.6), csv_row(1), csv_row(5, infobits="")])
    r = metadata.parse_metadata(body)
    assert {x["pid"] for x in r.rows} == {"1", "8"}  # 9/8 share (field,ccd,qid,obsjd): smallest pid kept; repeated pid 1 dropped
    assert len(r.rejected) == 4 and {d["kept"] for d in r.duplicates} == {"8", "1"}
    with pytest.raises(ValueError):
        metadata.parse_metadata(b"a,b\n1,2")


def test_fetch_retains_every_raw_response_and_hashes_the_canonical_pool():
    stored, calls = {}, []

    def transport(url, params):
        calls.append(dict(params)["QUERY"])
        return 200, votable([csv_row(len(calls), obsjd=2459800.5 + len(calls))])

    result, log = metadata.fetch_metadata(SelectionRule(), transport, lambda d, b: stored.__setitem__(d, b))
    assert len(calls) == len(log) == len(metadata.jd_chunks(SelectionRule())) and len(stored) == len(log)
    assert all(hashlib.sha256(stored[x["sha256"]]).hexdigest() == x["sha256"] for x in log)
    pool = metadata.canonical_pool(result.rows)
    assert metadata.sha256_json(pool) == metadata.sha256_json(metadata.canonical_pool(list(reversed(result.rows))))


def test_http_failure_stops_before_selection_after_the_frozen_backoff_schedule():
    sleeps, calls = [], []

    def transport(u, p):
        calls.append(1)
        return 503, b""

    with pytest.raises(metadata.MetadataUnavailable) as err:
        metadata.fetch_metadata(SelectionRule(), transport, lambda d, b: None, sleep=sleeps.append)
    policy = operations.OPS.irsa_tap_metadata
    assert len(calls) == policy.max_attempts and sleeps == policy.schedule() == [10.0, 20.0, 40.0, 80.0, 160.0]
    chunk = err.value.log[0]
    assert [a["attempt"] for a in chunk["attempts"]] == list(range(1, policy.max_attempts + 1)) and all(a["status"] == 503 for a in chunk["attempts"])


def test_metadata_retries_transient_failures_deterministically_and_records_every_attempt():
    plan = {0: [503, "transport", 429]}  # first chunk: three transient failures then success
    seen, sleeps = {"n": 0}, []

    def transport(url, params):
        i = seen["n"]
        seen["n"] += 1
        if i < 3:
            if plan[0][i] == "transport":
                raise OSError("connection reset")
            return plan[0][i], b""
        return 200, votable([csv_row(i, obsjd=2459800.5 + i)])

    result, log = metadata.fetch_metadata(SelectionRule(), transport, lambda d, b: None, sleep=sleeps.append)
    first = log[0]["attempts"]
    assert [a["status"] for a in first] == [503, None, 429, 200] and "error" in first[1]
    assert sleeps[:3] == [10.0, 20.0, 40.0] and all(len(c["attempts"]) == 1 for c in log[1:])


def test_a_200_tap_error_document_is_a_retryable_failed_attempt_and_non_retryable_status_stops():
    sleeps = []
    with pytest.raises(metadata.MetadataUnavailable):
        metadata.fetch_metadata(SelectionRule(), lambda u, p: (200, votable([], statuses=("ERROR",), message="FATAL: no connection slots")), lambda d, b: None, sleep=sleeps.append)
    assert len(sleeps) == operations.OPS.irsa_tap_metadata.max_attempts - 1
    calls = []
    with pytest.raises(metadata.MetadataUnavailable):
        metadata.fetch_metadata(SelectionRule(), lambda u, p: calls.append(1) or (400, b""), lambda d, b: None, sleep=lambda s: None)
    assert len(calls) == 1


GOOD = votable([csv_row(1), csv_row(2, obsjd=2459800.6)])
UNCERTIFIABLE = {
    "empty_response": b"",
    "malformed_xml": GOOD[: len(GOOD) // 2],  # truncated transfer
    "not_a_votable": b"<html><body>gateway</body></html>",
    "query_status_error": votable([], statuses=("ERROR",)),
    "query_status_overflow": votable([csv_row(1)], statuses=("OVERFLOW",)),
    "query_status_missing_or_ambiguous": votable([csv_row(1)], statuses=()),
    "unexpected_columns": votable([], columns=metadata.COLUMNS[:-1]),
    "malformed_table_row": votable(["1,2,3"]),
    "unsupported_serialization": GOOD.split(b"<DATA>")[0] + b"<DATA><BINARY><STREAM/></BINARY></DATA></TABLE></RESOURCE></VOTABLE>",
    "unexpected_result_structure": GOOD.replace(b'type="results"', b'type="meta"'),
    "forbidden_xml_declaration": GOOD.replace(b"<VOTABLE", b"<!DOCTYPE VOTABLE><VOTABLE", 1),
}


def test_only_a_positively_certified_complete_votable_yields_rows():
    assert [r["pid"] for r in metadata.certify_votable(GOOD)] == ["1", "2"]
    assert metadata.certify_votable(votable([])) == []  # a certified empty chunk is legitimate
    for reason, body in UNCERTIFIABLE.items():
        with pytest.raises(metadata.UncertifiedResponse) as err:
            metadata.certify_votable(body)
        assert err.value.reason == reason, (reason, str(err.value))
        assert err.value.retryable is (reason != "query_status_overflow")


@pytest.mark.parametrize("statuses", [("OK", "OK"), ("OK", "OVERFLOW"), ("ERROR", "OK"), ("ok",), ("PENDING",)])
def test_repeated_conflicting_or_unknown_completion_states_are_never_certified(statuses):
    with pytest.raises(metadata.UncertifiedResponse):
        metadata.certify_votable(votable([csv_row(1)], statuses=statuses))


def test_a_trailing_overflow_after_the_table_is_rejected():
    body = GOOD.replace(b"</TABLE>", b'</TABLE><INFO name="QUERY_STATUS" value="OVERFLOW"/>')
    with pytest.raises(metadata.UncertifiedResponse, match="query_status_overflow"):
        metadata.certify_votable(body)


def test_reaching_the_row_limit_is_not_complete_even_when_marked_ok():
    with pytest.raises(metadata.UncertifiedResponse, match="row_limit_reached"):
        metadata.certify_votable(GOOD, maxrec=2)


def test_every_non_empty_body_is_persisted_before_parsing_and_overflow_is_not_retried():
    stored, sleeps = {}, []
    over = votable([csv_row(1)], statuses=("OVERFLOW",))
    with pytest.raises(metadata.MetadataUnavailable) as err:
        metadata.fetch_metadata(SelectionRule(), lambda u, p: (200, over), stored.__setitem__, sleep=sleeps.append)
    assert list(stored.values()) == [over] and sleeps == [] and len(err.value.log) == 1 and err.value.log[0]["certified"] is False
    stored.clear()
    with pytest.raises(metadata.MetadataUnavailable):
        metadata.fetch_metadata(SelectionRule(), lambda u, p: (400, b"bad query"), stored.__setitem__, sleep=sleeps.append)
    assert list(stored.values()) == [b"bad query"]


def test_one_uncertified_chunk_means_no_pool_at_all():
    calls = []

    def transport(u, p):
        calls.append(1)
        return 200, (GOOD if len(calls) == 1 else GOOD[:-40])

    with pytest.raises(metadata.MetadataUnavailable) as err:
        metadata.fetch_metadata(SelectionRule(), transport, lambda d, b: None, sleep=lambda s: None)
    assert [c["certified"] for c in err.value.log] == [True, False]


@pytest.mark.parametrize("order", [(9, 10), (10, 9)])
def test_duplicates_keep_the_smallest_numeric_pid_in_either_order_and_across_chunks(order):
    rows = [csv_row(pid, obsjd=2459800.6) for pid in order]
    r = metadata.parse_metadata(votable(rows))
    assert [x["pid"] for x in r.rows] == ["9"] and r.duplicates == [{"dropped": "10", "kept": "9"}]
    bodies = iter([votable([rows[0]]), votable([rows[1]])])
    result, _ = metadata.fetch_metadata(SelectionRule(), lambda u, p: (200, next(bodies, votable([]))), lambda d, b: None)
    assert [x["pid"] for x in result.rows] == ["9"] and result.duplicates == [{"dropped": "10", "kept": "9"}]


def test_duplicate_resolution_is_order_independent_when_a_pid_also_repeats_on_another_product():
    rows = [csv_row(10, obsjd=2459800.6), csv_row(9, obsjd=2459800.6), csv_row(10, obsjd=2459800.7), csv_row(11, obsjd=2459800.7)]
    outcomes = set()
    for order in itertools.permutations(rows):
        r = metadata.parse_metadata(votable(list(order)))
        outcomes.add((tuple((x["pid"], x["obsjd"]) for x in metadata.canonical_pool(r.rows)), tuple((d["dropped"], d["kept"]) for d in r.duplicates)))
    assert outcomes == {((("9", "2459800.6000000"), ("10", "2459800.7000000")), (("10", "9"), ("11", "10")))}


@pytest.mark.parametrize("field, value", [("maglimit", "NaN"), ("maglimit", "inf"), ("seeing", "nan"), ("obsjd", "inf")])
def test_non_finite_numeric_values_are_rejected_rows(field, value):
    r = metadata.parse_metadata(votable([csv_row(1, **{field: value}), csv_row(2, obsjd=2459800.6)]))
    assert [x["pid"] for x in r.rows] == ["2"] and r.rejected[0]["reason"] == "non-finite numeric value"


def test_exposure_exclusion_manifest_digest_is_stable(tmp_path):
    d = tmp_path / "data" / "x"
    d.mkdir(parents=True)
    obs = {"exposures": [{"exposure_id": "5", "row": {"field": "10", "obsdate": "2018-07-12 06:52:55+00"}},
                         {"exposure_id": "3", "row": {"field": "10", "obsjd": "2458311.9"}}]}
    (d / "observation-set.json").write_text(json.dumps(obs))
    m = exclusions.collect_exposed(tmp_path)
    assert m["exposure_ids"] == ["3", "5"] and ["10", "2018-07-11"] in m["field_nights"]  # Palomar local-evening key (v3)
    assert m["sha256"] == exclusions.digest(m) == exclusions.collect_exposed(tmp_path)["sha256"]
