import hashlib
import json

import pytest

from indoria.discovery import exclusions, metadata
from indoria.discovery.selection import SelectionRule

HEADER = ",".join(metadata.COLUMNS)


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
    assert dict(metadata.query_params(q))["FORMAT"] == "csv"


def test_chunks_cover_the_frozen_date_range_exactly_once():
    chunks = metadata.jd_chunks(SelectionRule())
    assert chunks[0][0] == pytest.approx(2459580.5) and chunks[-1][1] == pytest.approx(2460311.5)
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:], strict=False))


def test_malformed_rows_are_rejected_with_reasons_and_duplicates_resolved_deterministically():
    body = "\n".join([HEADER, csv_row(1), csv_row(2, seeing="x"), csv_row(3, ra=400.0), csv_row(4, ffd="123"),
                       csv_row(9, obsjd=2459800.6), csv_row(8, obsjd=2459800.6), csv_row(1), csv_row(5, infobits="")]).encode()
    r = metadata.parse_metadata(body)
    assert {x["pid"] for x in r.rows} == {"1", "8"}  # 9/8 share (field,ccd,qid,obsjd): smallest pid kept; repeated pid 1 dropped
    assert len(r.rejected) == 4 and {d["kept"] for d in r.duplicates} == {"8", "1"}
    with pytest.raises(ValueError):
        metadata.parse_metadata(b"a,b\n1,2")


def test_fetch_retains_every_raw_response_and_hashes_the_canonical_pool():
    stored, calls = {}, []

    def transport(url, params):
        calls.append(dict(params)["QUERY"])
        return 200, (HEADER + "\n" + csv_row(len(calls), obsjd=2459800.5 + len(calls))).encode()

    result, log = metadata.fetch_metadata(SelectionRule(), transport, lambda d, b: stored.__setitem__(d, b))
    assert len(calls) == len(log) == len(metadata.jd_chunks(SelectionRule())) and len(stored) == len(log)
    assert all(hashlib.sha256(stored[x["sha256"]]).hexdigest() == x["sha256"] for x in log)
    pool = metadata.canonical_pool(result.rows)
    assert metadata.sha256_json(pool) == metadata.sha256_json(metadata.canonical_pool(list(reversed(result.rows))))


def test_http_failure_stops_before_selection():
    with pytest.raises(RuntimeError):
        metadata.fetch_metadata(SelectionRule(), lambda u, p: (503, b""), lambda d, b: None)


def test_exposure_exclusion_manifest_digest_is_stable(tmp_path):
    d = tmp_path / "data" / "x"
    d.mkdir(parents=True)
    obs = {"exposures": [{"exposure_id": "5", "row": {"field": "10", "obsdate": "2018-07-12 06:52:55+00"}},
                         {"exposure_id": "3", "row": {"field": "10", "obsjd": "2458311.9"}}]}
    (d / "observation-set.json").write_text(json.dumps(obs))
    m = exclusions.collect_exposed(tmp_path)
    assert m["exposure_ids"] == ["3", "5"] and ["10", "2458311"] in m["field_nights"]
    assert m["sha256"] == exclusions.digest(m) == exclusions.collect_exposed(tmp_path)["sha256"]
