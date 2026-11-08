import csv
import hashlib
import json
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import httpx
import pytest

from indoria.benchmark.config import load_config
from indoria.benchmark.discovery import (
    DATE_BLOCKS,
    DiscoveryContractError,
    _corrected_corpus_inputs,
    _ibe_archive_request_evidence,
    ibe_group_params,
    most_params,
    parse_most_response,
)
from indoria.benchmark.discovery_client import (
    HORIZONS_URL,
    IBE_SEARCH_URL,
    MOST_URL,
    CampaignBudget,
    DiscoveryClient,
    DiscoveryRequestError,
)

PROJECT = Path(__file__).resolve().parents[2]


def _config():
    return load_config(PROJECT / "configs/phase03/object-aware.toml", PROJECT)


def test_horizons_endpoint_matches_frozen_plan_and_old_domain_is_rejected(tmp_path):
    assert HORIZONS_URL == "https://ssd.jpl.nasa.gov/api/horizons.api"
    budget = CampaignBudget(tmp_path, _config())
    client = DiscoveryClient(
        tmp_path,
        _config(),
        transport=httpx.MockTransport(lambda _request: pytest.fail("no network expected")),
        budget=budget,
    )
    try:
        assert client._service(HORIZONS_URL) == "horizons"
        with pytest.raises(DiscoveryRequestError, match="endpoint_not_allowlisted"):
            client._service("https://ssd-api.jpl.nasa.gov/api/horizons.api")
        assert budget.state["logical_requests"]["horizons"] == 0
    finally:
        client.close()
        budget.close()


def test_ibe_request_evidence_is_adapted_to_archive_artifact_contract():
    params = ibe_group_params((571, 11, 4, "zg", "2018-06-21"))
    evidence = {
        "service": "ibe",
        "request_url": "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
        "request_key": "a" * 64,
        "request_params": [list(pair) for pair in params],
        "cache_hit": True,
        "response_status": 200,
        "response_headers": {"content-type": "text/csv"},
        "retrieved_at_utc": "2026-11-08T04:58:40Z",
        "attempts": [
            {
                "attempt": 1,
                "status": 200,
                "url": "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?ct=csv",
            }
        ],
    }
    adapted = _ibe_archive_request_evidence(evidence, params)
    assert adapted["source_service"] == "irsa_ztf"
    assert adapted["canonical_params"] == dict(params)
    assert adapted["request_key"] == "a" * 64
    assert adapted["url"] == evidence["attempts"][-1]["url"]
    assert adapted["status"] == 200
    with pytest.raises(DiscoveryContractError, match="ibe_request_evidence_incomplete"):
        _ibe_archive_request_evidence({**evidence, "response_status": None}, params)


def test_offline_discovery_client_fails_closed_on_uncached_ibe_request(tmp_path):
    called = False

    def reject(_request):
        nonlocal called
        called = True
        raise AssertionError("offline reparse attempted network access")

    budget = CampaignBudget(tmp_path, _config())
    client = DiscoveryClient(
        tmp_path,
        _config(),
        transport=httpx.MockTransport(reject),
        budget=budget,
        allow_network=False,
    )
    try:
        with pytest.raises(DiscoveryRequestError, match="object_aware_offline_cache_miss"):
            client.get(IBE_SEARCH_URL, ibe_group_params((571, 11, 4, "zg", "2018-06-21")))
        assert called is False
        assert budget.state["logical_requests"]["ibe"] == 0
        assert budget.state["attempts_charged"] == 0
    finally:
        client.close()
        budget.close()


def _most_csv(rows):
    output = StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["pid", "filefracday", "field", "ccdid", "qid", "filtercode", "obsjd"],
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _ipac_fixed_table(rows, *, null_value=None, include_units=True):
    """Build a small genuine IPAC fixed-width table with pipe-derived spans."""
    columns = ["pid", "field", "ccdid", "qid", "filtercode", "obsdate", "obsjd"]
    types = ["long", "int", "int", "int", "char", "char", "double"]
    units = ["", "", "", "", "", "UTC", "day"]
    widths = [
        max(len(name), len(kind), len(unit), *(len(str(row.get(name, ""))) for row in rows))
        for name, kind, unit in zip(columns, types, units, strict=True)
    ]

    def pipe_row(values):
        return (
            "|"
            + "|".join(str(value).ljust(width) for value, width in zip(values, widths, strict=True))
            + "|"
        )

    def data_row(values):
        return (
            " "
            + " ".join(str(value).ljust(width) for value, width in zip(values, widths, strict=True))
            + " "
        )

    lines = ["\\fixlen = T"]
    if null_value is not None:
        lines.append(f'\\null = "{null_value}"')
    lines.extend((pipe_row(columns), pipe_row(types)))
    if include_units:
        lines.append(pipe_row(units))
    lines.extend(data_row([row.get(name, "") for name in columns]) for row in rows)
    return ("\n".join(lines) + "\n").encode()


def test_most_contract_date_blocks_and_complete_table_normalization():
    assert DATE_BLOCKS[0][0] == datetime(2018, 6, 1, tzinfo=UTC)
    assert DATE_BLOCKS[-1][1] == datetime(2019, 6, 1, tzinfo=UTC)
    params = dict(most_params(123, DATE_BLOCKS[0]))
    assert params["obj_name"] == "123"
    assert params["output_mode"] == "Brief"
    assert params["ephem_step"] == "0.01"
    parsed = parse_most_response(
        _most_csv(
            [
                {
                    "pid": 987,
                    "filefracday": "20180815043327",
                    "field": 540,
                    "ccdid": 10,
                    "qid": 1,
                    "filtercode": "zr",
                    "obsjd": 2458345.69,
                }
            ]
        )
    )
    assert parsed["status"] == "complete_nonempty"
    hit = parsed["rows"][0]
    assert hit["pid"] == 987
    assert hit["field"] == 540
    assert hit["time_format"] == "jd_utc"


def test_most_rejects_unknown_html_and_unsafe_auxiliary_urls():
    with pytest.raises(DiscoveryContractError, match="no_complete_metadata_table"):
        parse_most_response(b"<html><body>no result table</body></html>")
    unsafe = b'<html><a href="https://example.com/workspace/most/table">Matched Object Position Image Metadata</a></html>'
    with pytest.raises(DiscoveryContractError, match="url_unsafe"):
        parse_most_response(unsafe)


def test_most_ipac_fixed_width_uses_header_boundaries_and_preserves_spaces_nulls_and_metadata():
    body = _ipac_fixed_table(
        [
            {
                "pid": 987,
                "field": 540,
                "ccdid": 10,
                "qid": 1,
                "filtercode": "zr",
                "obsdate": "2018-08-15 04:33:27.123",
                "obsjd": 2458345.69,
            },
            {
                "pid": 988,
                "field": 540,
                "ccdid": 10,
                "qid": 1,
                "filtercode": "zr",
                "obsdate": "null",
                "obsjd": 2458345.70,
            },
        ],
        null_value="null",
    )
    parsed = parse_most_response(body)
    assert parsed["status"] == "complete_nonempty"
    assert len(parsed["rows"]) == 2
    assert parsed["rows"][0]["time_format"] == "jd_utc"
    assert parsed["rows"][0]["hit_time_utc"].startswith("2018-08-15T")
    assert parsed["rows"][0]["raw_row"]["obsdate"] == "2018-08-15 04:33:27.123"
    assert parsed["column_metadata"] == {
        "columns": ["pid", "field", "ccdid", "qid", "filtercode", "obsdate", "obsjd"],
        "types": ["long", "int", "int", "int", "char", "char", "double"],
        "units": ["", "", "", "", "", "UTC", "day"],
        "null_value": "null",
        "fixed_width": True,
    }


def test_most_ipac_fixed_width_rejects_truncated_and_badly_typed_records():
    body = _ipac_fixed_table(
        [
            {
                "pid": 987,
                "field": 540,
                "ccdid": 10,
                "qid": 1,
                "filtercode": "zr",
                "obsdate": "2018-08-15 04:33:27.123",
                "obsjd": 2458345.69,
            }
        ]
    )
    with pytest.raises(DiscoveryContractError, match="data_row_width_mismatch"):
        parse_most_response(body[:-2] + b"\n")
    malformed = body.replace(b"|long|", b"|booo|", 1)
    with pytest.raises(DiscoveryContractError, match="type_invalid"):
        parse_most_response(malformed)
    unmarked = body.replace(b"\\fixlen = T\n", b"\\fixlen = F\n")
    with pytest.raises(DiscoveryContractError, match="unmarked_fixed_width"):
        parse_most_response(unmarked)
    malformed_null = body.replace(b"\\fixlen = T", b"\\fixlen = T\n\\null invalid")
    with pytest.raises(DiscoveryContractError, match="null_metadata_invalid"):
        parse_most_response(malformed_null)


def test_most_ipac_fixed_width_duplicate_and_conflicting_product_rows():
    row = {
        "pid": 987,
        "field": 540,
        "ccdid": 10,
        "qid": 1,
        "filtercode": "zr",
        "obsdate": "2018-08-15 04:33:27.123",
        "obsjd": 2458345.69,
    }
    assert len(parse_most_response(_ipac_fixed_table([row, row]))["rows"]) == 1
    conflict = {**row, "obsjd": 2458345.70}
    with pytest.raises(DiscoveryContractError, match="conflicting_duplicate_product_identity"):
        parse_most_response(_ipac_fixed_table([row, conflict]))


def test_most_retained_response_shape_fixture_uses_sanitized_synthetic_values():
    # This synthetic fixture reproduces the retained response's 32-column,
    # 1008-character fixed-width layout without redistributing any raw response.
    columns = [
        "ra_obj",
        "dec_obj",
        "sun_dist",
        "geo_dist",
        "dist_ctr",
        "phase",
        "vmag",
        "match",
        "ra",
        "dec",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "rcid",
        "fid",
        "filtercode",
        "pid",
        "nid",
        "expid",
        "itid",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "ra1",
        "dec1",
        "ra2",
        "dec2",
        "ra3",
        "dec3",
        "ra4",
        "dec4",
    ]
    kinds = [
        "double",
        "double",
        "double",
        "double",
        "double",
        "double",
        "double",
        "int",
        "double",
        "double",
        "long",
        "int",
        "int",
        "int",
        "int",
        "int",
        "char",
        "long",
        "int",
        "int",
        "int",
        "char",
        "char",
        "double",
        "double",
        "double",
        "double",
        "double",
        "double",
        "double",
        "double",
        "double",
    ]
    widths = [
        10,
        10,
        8,
        8,
        10,
        8,
        6,
        5,
        24,
        24,
        20,
        11,
        8,
        8,
        8,
        8,
        255,
        20,
        11,
        11,
        8,
        255,
        23,
        24,
        24,
        24,
        24,
        24,
        24,
        24,
        24,
        24,
    ]
    row = {name: "" for name in columns}
    row.update(
        {
            "ra_obj": "151.419970",
            "dec_obj": "19.494002",
            "match": "1",
            "ra": "151.5852687",
            "dec": "19.46571088",
            "filefracday": "20180815043327",
            "field": "540",
            "ccdid": "10",
            "qid": "1",
            "rcid": "39",
            "fid": "2",
            "filtercode": "zr",
            "pid": "987654321",
            "imgtypecode": "o",
            "obsdate": "2018-08-15 04:33:27.123",
            "obsjd": "2458345.69",
        }
    )

    def pipe_record(values):
        return (
            "|"
            + "|".join(str(value).ljust(width) for value, width in zip(values, widths, strict=True))
            + "|"
        )

    def data_record(values):
        return (
            " "
            + " ".join(str(value).ljust(width) for value, width in zip(values, widths, strict=True))
            + " "
        )

    body = "\n".join(
        (
            "\\fixlen = T",
            pipe_record(columns),
            pipe_record(kinds),
            data_record([row[name] for name in columns]),
            "",
        )
    ).encode()
    assert len(body.splitlines()[1]) == 1008
    parsed = parse_most_response(body)
    assert parsed["status"] == "complete_nonempty"
    assert parsed["rows"][0]["pid"] == 987654321
    assert parsed["rows"][0]["raw_row"]["obsdate"] == "2018-08-15 04:33:27.123"


def test_most_ipac_fixed_width_complete_empty_and_row_permutation_are_deterministic():
    columns = ["pid", "field", "ccdid", "qid", "filtercode", "obsdate", "obsjd"]
    types = ["long", "int", "int", "int", "char", "char", "double"]
    widths = [max(len(name), len(kind)) for name, kind in zip(columns, types, strict=True)]

    def pipe_row(values):
        return (
            "|"
            + "|".join(str(value).ljust(width) for value, width in zip(values, widths, strict=True))
            + "|"
        )

    empty = ("\\fixlen = T\n" + pipe_row(columns) + "\n" + pipe_row(types) + "\n").encode()
    assert parse_most_response(empty)["status"] == "complete_empty"
    first = {
        "pid": 987,
        "field": 540,
        "ccdid": 10,
        "qid": 1,
        "filtercode": "zr",
        "obsdate": "2018-08-15 04:33:27.123",
        "obsjd": 2458345.69,
    }
    second = {**first, "pid": 988, "obsjd": 2458345.70}
    forward = json.dumps(parse_most_response(_ipac_fixed_table([first, second])), sort_keys=True)
    reverse = json.dumps(parse_most_response(_ipac_fixed_table([second, first])), sort_keys=True)
    assert forward == reverse


def test_corrected_most_corpus_rebuilds_order_and_preserves_ambiguous_block_as_unavailable():
    blocks = [
        [start.isoformat().replace("+00:00", "Z"), end.isoformat().replace("+00:00", "Z")]
        for start, end in DATE_BLOCKS
    ]
    hit = {
        "pid": 987,
        "filefracday": "20181201000000",
        "field": 540,
        "ccdid": 10,
        "qid": 1,
        "filtercode": "zr",
        "hit_time_utc": "2018-12-01T00:00:00Z",
        "utc_night": "2018-12-01",
    }
    corpus = {
        "source_corpus_manifest_sha256": "a" * 64,
        "requests": [
            {
                "ordinal": 1,
                "pool_rank": 0,
                "object_number": 2015,
                "date_block": blocks[0],
                "status": "unavailable_ambiguous_400",
                "http_status": 400,
                "rows": None,
                "request_sha256": "b" * 64,
                "response_sha256": "c" * 64,
                "response_size_bytes": 587,
            },
            {
                "ordinal": 2,
                "pool_rank": 0,
                "object_number": 2015,
                "date_block": blocks[1],
                "status": "complete_nonempty",
                "http_status": 200,
                "rows": [hit],
                "column_metadata": {"fixed_width": True},
                "request_sha256": "d" * 64,
                "response_sha256": "e" * 64,
                "response_size_bytes": 1200,
            },
        ],
    }
    block_rows, statuses = _corrected_corpus_inputs([{"number": 2015}], corpus)
    assert len(block_rows) == 1
    assert block_rows[0]["pool_order"] == 0
    assert block_rows[0]["block_index"] == 1
    assert statuses[0]["status"] == "unavailable_ambiguous_400"
    assert statuses[0]["in_half_open_year_count"] is None
    assert statuses[1]["status"] == "complete_nonempty"
    assert statuses[1]["request"]["source_corpus_manifest_sha256"] == "a" * 64


def test_corrected_most_corpus_rejects_pool_or_order_mismatch():
    blocks = [
        [start.isoformat().replace("+00:00", "Z"), end.isoformat().replace("+00:00", "Z")]
        for start, end in DATE_BLOCKS
    ]
    corpus = {
        "source_corpus_manifest_sha256": "a" * 64,
        "requests": [
            {
                "ordinal": index + 1,
                "pool_rank": 0,
                "object_number": 123,
                "date_block": blocks[index],
                "status": "complete_empty",
                "http_status": 200,
                "rows": [],
                "column_metadata": None,
                "request_sha256": "b" * 64,
                "response_sha256": "c" * 64,
                "response_size_bytes": 1,
            }
            for index in range(2)
        ],
    }
    with pytest.raises(DiscoveryContractError, match="pool_or_order_mismatch"):
        _corrected_corpus_inputs([{"number": 456}], corpus)


def test_ibe_queries_bind_exact_night_and_detector_filter():
    params = dict(ibe_group_params((540, 10, 1, "zr", "2018-08-15")))
    assert "field=540" in params["WHERE"]
    assert "ccdid=10" in params["WHERE"]
    assert "qid=1" in params["WHERE"]
    assert "filtercode='zr'" in params["WHERE"]
    assert "obsjd<" in params["WHERE"]
    assert params["ct"] == "csv"


def test_discovery_client_counts_retries_bytes_and_uses_jpl_contact_user_agent(tmp_path):
    config = _config()
    budget = CampaignBudget(tmp_path, config)
    budget.interval = 0  # The interval contract is tested in CampaignBudget separately.
    budget.wait_request_start_sync = lambda: budget.mark_request_start()
    sent = []

    def handler(request):
        sent.append(request)
        if len(sent) == 1:
            return httpx.Response(503, content=b"busy", request=request)
        return httpx.Response(200, content=b"result", request=request)

    client = DiscoveryClient(
        tmp_path,
        config,
        transport=httpx.MockTransport(handler),
        budget=budget,
        sleep=lambda _seconds: None,
    )
    path, evidence = client.get(HORIZONS_URL, [("COMMAND", "'123;'")])
    assert path.read_bytes() == b"result"
    assert evidence["attempts"][0]["status"] == 503
    assert evidence["attempts"][1]["status"] == 200
    assert (
        evidence["request_headers"]["User-Agent"]
        == "Indoria-Survey/0.1.0 (contact: research@indoria.org)"
    )
    assert budget.state["logical_requests"]["horizons"] == 1
    assert budget.state["attempts_charged"] == 2
    assert budget.state["response_bytes_charged"] == len(b"busyresult")
    assert all(
        request.headers["user-agent"] == evidence["request_headers"]["User-Agent"]
        for request in sent
    )
    client.close()
    budget.close()


def test_discovery_client_preserves_html_for_strict_most_table_parser(tmp_path):
    config = _config()
    budget = CampaignBudget(tmp_path, config)
    budget.interval = 0
    budget.wait_request_start_sync = lambda: budget.mark_request_start()
    body = (
        b"<html><body><table><tr><th>pid</th><th>filefracday</th>"
        b"<th>field</th><th>ccdid</th><th>qid</th><th>filtercode</th>"
        b"<th>obsjd</th></tr></table></body></html>"
    )
    client = DiscoveryClient(
        tmp_path,
        config,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=body, headers={"Content-Type": "text/html"}, request=request
            )
        ),
        budget=budget,
    )
    try:
        path, evidence = client.get(MOST_URL, most_params(123, DATE_BLOCKS[0]))
        assert path.read_bytes() == body
        assert evidence["status"] == "success"
        assert parse_most_response(path.read_bytes())["status"] == "complete_empty"
    finally:
        client.close()
        budget.close()


def test_discovery_client_replays_cached_response_without_network(tmp_path):
    config = _config()
    budget = CampaignBudget(tmp_path, config)
    budget.interval = 0
    budget.wait_request_start_sync = lambda: budget.mark_request_start()
    body = b"cached"
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, content=body, request=request)

    first = DiscoveryClient(tmp_path, config, transport=httpx.MockTransport(handler), budget=budget)
    path, _evidence = first.get(HORIZONS_URL, [("COMMAND", "'456;'")])
    first.close()
    replay = DiscoveryClient(
        tmp_path,
        config,
        transport=httpx.MockTransport(lambda _request: pytest.fail("cache replay called network")),
        budget=budget,
    )
    replay_path, replay_evidence = replay.get(HORIZONS_URL, [("COMMAND", "'456;'")])
    assert replay_path == path
    assert replay_evidence["cache_hit"]
    assert hashlib.sha256(body).hexdigest() == replay_evidence["response_sha256"]
    assert len(sent) == 1
    replay.close()
    budget.close()


def test_discovery_client_rejects_out_of_allowlist_paths(tmp_path):
    client = DiscoveryClient(
        tmp_path,
        _config(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, request=request)),
    )
    with pytest.raises(DiscoveryRequestError, match="endpoint_not_allowlisted"):
        client.get("https://ssd-api.jpl.nasa.gov/other.api", [])
    with pytest.raises(DiscoveryRequestError, match="url_rejected"):
        client.get("http://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci", [])
    client.close()


def test_campaign_budget_uses_exclusive_process_lock(tmp_path):
    config = _config()
    first = CampaignBudget(tmp_path, config)
    with pytest.raises(DiscoveryRequestError, match="campaign_busy"):
        CampaignBudget(tmp_path, config)
    first.close()
