from datetime import UTC, datetime

from indoria.archive.irsa import QuerySpec, ScienceExposure, parse_csv, query_params


def test_example_url():
    row = {
        "pid": "1",
        "filefracday": "20180411467847",
        "field": "535",
        "ccdid": "11",
        "qid": "3",
        "filtercode": "zr",
        "imgtypecode": "o",
        "obsdate": "2018-04-11",
        "obsjd": "2458219",
        "exptime": "30",
        "ra": "255",
        "dec": "12",
    }
    assert ScienceExposure(row).product_url.endswith(
        "/2018/0411/467847/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits"
    )


def test_csv_empty():
    header = (
        b"pid,filefracday,field,ccdid,qid,filtercode,imgtypecode,obsdate,obsjd,exptime,ra,dec\n"
    )
    assert parse_csv(header) == ()


def test_query_encodes_bounded_utc():
    q = QuerySpec(
        255, 12, datetime(2018, 4, 11, tzinfo=UTC), datetime(2018, 4, 12, tzinfo=UTC), 535
    )
    params = query_params(q)
    assert (
        params["POS"] == "255,12"
        and "obsjd>=" in params["WHERE"]
        and "field=535" in params["WHERE"]
    )


def test_duplicate_rows_are_deduplicated_and_conflicts_rejected():
    import pytest

    row = "1,20180411467847,535,11,3,zr,o,2018-04-11,2458219,30,255,12"
    header = "pid,filefracday,field,ccdid,qid,filtercode,imgtypecode,obsdate,obsjd,exptime,ra,dec\n"
    assert len(parse_csv((header + row + "\n" + row + "\n").encode())) == 1
    with pytest.raises(ValueError):
        parse_csv((header + row + "\n" + row.replace("1,201804", "2,201804") + "\n").encode())
