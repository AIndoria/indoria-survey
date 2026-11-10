import hashlib
import json

import httpx
import pytest

from indoria.benchmark.truth import SKYBOT_URL, parse_skybot
from indoria.benchmark.truth_client import TruthClient, TruthRequestError

URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


def test_truth_client_reuses_exact_request_by_hash_within_and_across_runs(tmp_path):
    body = b'{"result":"cached fixture"}'
    sent = []

    def handler(request):
        sent.append(str(request.url))
        return httpx.Response(200, content=body, request=request)

    params = [("format", "json"), ("COMMAND", "'12345;'")]
    first = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    first_path, first_evidence = first.get(URL, params)
    assert sent and "Indoria-Survey/0.1.0" in first.client.headers["User-Agent"]
    assert "research@indoria.org" in first.client.headers["User-Agent"]
    second_path, second_evidence = first.get(URL, params)
    assert first.request_count == 1
    assert len(sent) == 1
    assert first_path == second_path
    assert first_evidence["cache_hit"] is False
    assert second_evidence["cache_hit"] is True
    first.close()

    restarted = TruthClient(
        tmp_path,
        initial_request_count=7,
        transport=httpx.MockTransport(handler),
    )
    cached_path, cached_evidence = restarted.get(URL, params)
    assert cached_path == first_path
    assert cached_evidence["cache_hit"] is True
    assert restarted.request_count == 7
    assert len(sent) == 1
    restarted.close()


def test_truth_client_can_isolate_a_new_campaign_cache_namespace(tmp_path):
    body = json.dumps(
        [
            {
                "Num": "123",
                "Class": "MBA",
                "RA (deg)": 12.5,
                "DEC (deg)": -1.25,
            }
        ]
    ).encode()

    def handler(request):
        return httpx.Response(200, content=body, request=request)

    cache = tmp_path / "data/derived/phase04/truth/requests"
    client = TruthClient(
        tmp_path,
        cache_directory=cache.relative_to(tmp_path),
        transport=httpx.MockTransport(handler),
    )
    path, evidence = client.get(SKYBOT_URL, [("TIME", "2018-08-15T04:33:27.065Z")])
    client.close()
    assert path is not None
    assert path.is_relative_to(tmp_path / "data/derived/phase04/truth")
    assert (cache / f"{evidence['request_key']}.json").is_file()
    assert not (tmp_path / "data/derived/phase03/truth").exists()


def test_truth_client_request_cache_key_includes_all_parameters(tmp_path):
    bodies = iter((b'{"result":"first"}', b'{"result":"second"}'))
    sent = []

    def handler(request):
        sent.append(str(request.url))
        return httpx.Response(200, content=next(bodies), request=request)

    client = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    first_path, _ = client.get(URL, [("format", "json"), ("COMMAND", "'12345;'")])
    second_path, _ = client.get(URL, [("format", "json"), ("COMMAND", "'67890;'")])
    assert first_path != second_path
    assert client.request_count == 2
    assert len(sent) == 2
    client.close()


def test_skybot_http_204_is_persisted_authoritative_empty_and_replays_without_artifact(tmp_path):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(204, headers={"x-skybot-state": "empty"}, request=request)

    params = [("TIME", "2018-08-15T04:33:27.065Z"), ("RA", "123.0")]
    first = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    path, evidence = first.get(SKYBOT_URL, params)
    assert path is None
    assert evidence["response_semantics"] == "complete_empty_http_204"
    assert evidence["http_status"] == 204
    assert evidence["response_size_bytes"] == 0
    assert evidence["response_body_present"] is False
    assert evidence["response_headers"]["x-skybot-state"] == "empty"
    assert "sha256" not in evidence and "path" not in evidence
    from indoria.benchmark.retained_diagnostic import _truth_source_record

    response_record = _truth_source_record(path, evidence, tmp_path, "skybot")
    assert response_record["artifact_created"] is False
    assert "sha256" not in response_record and "path" not in response_record
    cache_path = (
        tmp_path / "data/derived/phase03/truth/requests" / f"{evidence['request_key']}.json"
    )
    cache = json.loads(cache_path.read_text("utf-8"))
    assert cache["response_path"] is None
    assert cache["response_sha256"] is None
    assert cache["response_size_bytes"] == 0
    assert not list((tmp_path / "data/derived/phase03/truth").glob("*.response"))
    first.close()

    def forbidden(_request):
        raise AssertionError("persisted 204 replay attempted network access")

    replay = TruthClient(tmp_path, transport=httpx.MockTransport(forbidden))
    replay_path, replay_evidence = replay.get(SKYBOT_URL, params)
    assert replay_path is None
    assert replay_evidence["cache_hit"] is True
    assert replay_evidence["response_semantics"] == "complete_empty_http_204"
    assert replay.evidence[-1]["status"] == "complete_empty_http_204"
    assert len(sent) == 1
    replay.close()


def test_skybot_http_200_json_is_a_parseable_nonempty_response(tmp_path):
    body = json.dumps(
        [
            {
                "Num": "123",
                "Name": "Example",
                "RA (deg)": "12.5",
                "DEC (deg)": "-4.0",
                "Class": "MBA",
                "Err (arcsec)": "0.1",
            }
        ]
    ).encode()
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(
            200, content=body, headers={"x-skybot-state": "populated"}, request=request
        )

    params = [("RESPONSEFORMAT", "json")]
    client = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    path, evidence = client.get(SKYBOT_URL, params)
    assert path is not None
    assert evidence["response_semantics"] == "complete_nonempty"
    assert parse_skybot(path.read_bytes())[0]["number"] == 123
    assert evidence["response_headers"]["x-skybot-state"] == "populated"
    client.close()

    def forbidden(_request):
        raise AssertionError("persisted SkyBoT nonempty replay attempted network access")

    replay = TruthClient(tmp_path, transport=httpx.MockTransport(forbidden))
    replay_path, replay_evidence = replay.get(SKYBOT_URL, params)
    assert replay_path == path
    assert replay_evidence["cache_hit"] is True
    assert replay_evidence["response_semantics"] == "complete_nonempty"
    assert len(sent) == 1
    replay.close()


def test_skybot_http_200_empty_json_keeps_real_artifact_and_replays_offline(tmp_path):
    body = b"[]"
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "application/json", "x-skybot-state": "empty"},
            request=request,
        )

    params = [("TIME", "2018-08-15T04:33:27.065Z"), ("RESPONSEFORMAT", "json")]
    client = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    path, evidence = client.get(SKYBOT_URL, params)
    assert path is not None
    assert path.read_bytes() == body
    assert evidence["response_semantics"] == "complete_empty_http_200"
    assert evidence["http_status"] == 200
    assert evidence["response_size_bytes"] == len(body)
    assert evidence["response_body_present"] is True
    assert evidence["sha256"] == hashlib.sha256(body).hexdigest()
    assert evidence["path"] == path.relative_to(tmp_path).as_posix()
    assert parse_skybot(path.read_bytes()) == []
    client.close()

    def forbidden(_request):
        raise AssertionError("persisted SkyBoT 200-empty replay attempted network access")

    replay = TruthClient(tmp_path, transport=httpx.MockTransport(forbidden))
    replay_path, replay_evidence = replay.get(SKYBOT_URL, params)
    assert replay_path == path
    assert replay_evidence["cache_hit"] is True
    assert replay_evidence["response_semantics"] == "complete_empty_http_200"
    assert replay_evidence["sha256"] == evidence["sha256"]
    assert replay_path.read_bytes() == body
    assert len(sent) == 1
    replay.close()


def test_skybot_http_200_malformed_json_is_failure_not_empty(tmp_path):
    body = b'{"results": []}'

    def handler(request):
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "application/json"},
            request=request,
        )

    client = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(TruthRequestError, match="truth_schema_failure"):
        client.get(SKYBOT_URL, [("RESPONSEFORMAT", "json")])
    assert client.evidence[-1]["status"] == "schema_failure"
    assert not list((tmp_path / "data/derived/phase03/truth").rglob("*.response"))
    assert not list((tmp_path / "data/derived/phase03/truth/requests").glob("*.json"))
    client.close()


def test_retryable_server_status_retries_under_existing_policy(tmp_path):
    sent = []

    def handler(request):
        sent.append(request)
        if len(sent) == 1:
            return httpx.Response(503, content=b"busy", request=request)
        return httpx.Response(200, content=b'{"result":"ok"}', request=request)

    client = TruthClient(
        tmp_path,
        attempts_per_request=3,
        transport=httpx.MockTransport(handler),
    )
    path, evidence = client.get(URL, [("COMMAND", "12345")])
    assert path is not None
    assert len(sent) == 2
    assert [attempt["status"] for attempt in evidence["attempts"]] == [503, 200]
    client.close()


def test_horizons_http_204_remains_non_success(tmp_path):
    def handler(request):
        return httpx.Response(204, request=request)

    client = TruthClient(tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(TruthRequestError, match="truth_http_204"):
        client.get(URL, [("COMMAND", "12345")])
    assert client.evidence[-1]["status"] == "http_204"
    assert client.evidence[-1]["attempts"][0]["bytes"] == 0
    assert not list((tmp_path / "data/derived/phase03/truth").glob("*.response"))
    client.close()
