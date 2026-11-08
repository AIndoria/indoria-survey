import csv
import hashlib
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import httpx
import pytest

from indoria.benchmark.config import load_config
from indoria.benchmark.discovery import (
    DATE_BLOCKS,
    DiscoveryContractError,
    ibe_group_params,
    most_params,
    parse_most_response,
)
from indoria.benchmark.discovery_client import (
    HORIZONS_URL,
    MOST_URL,
    CampaignBudget,
    DiscoveryClient,
    DiscoveryRequestError,
)

PROJECT = Path(__file__).resolve().parents[2]


def _config():
    return load_config(PROJECT / "configs/phase03/object-aware.toml", PROJECT)


def _most_csv(rows):
    output = StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["pid", "filefracday", "field", "ccdid", "qid", "filtercode", "obsjd"],
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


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
