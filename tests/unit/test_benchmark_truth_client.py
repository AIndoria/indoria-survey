import httpx

from indoria.benchmark.truth_client import TruthClient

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
