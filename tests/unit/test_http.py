import asyncio

import httpx
import pytest

from indoria.archive.http import ArchiveClient, request_key, safe_url
from indoria.errors import ArchiveError, IntegrityError


def client(tmp, handler, **kw):
    return ArchiveClient(
        tmp,
        tmp / "raw",
        tmp / "cache",
        user_agent="indoria-test",
        interval=0,
        transport=httpx.MockTransport(handler),
        **kw,
    )


def test_url_allowlist():
    assert safe_url("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
    assert not safe_url("https://evil.invalid/ibe/search/ztf/products/sci")
    assert not safe_url("http://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
    assert not safe_url("https://irsa.ipac.caltech.edu/account/login")


def test_offline_cache_and_corruption(tmp_path):
    async def go():
        c = client(tmp_path, lambda r: httpx.Response(200, content=b"pid,ok\n"))
        p, _h, n = await c.get(
            "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci", kind="metadata_csv"
        )
        assert n == 7
        p.write_bytes(b"bad")
        with pytest.raises(IntegrityError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci", offline=True)

    asyncio.run(go())


def test_html_payload_rejected(tmp_path):
    async def go():
        c = client(
            tmp_path,
            lambda r: httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"<html>login</html>"
            ),
        )
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


def test_redirect_host_rejected(tmp_path):
    async def go():
        c = client(
            tmp_path,
            lambda r: httpx.Response(302, headers={"location": "https://evil.invalid/steal"}),
        )
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


def test_size_limit(tmp_path):
    async def go():
        c = client(tmp_path, lambda r: httpx.Response(200, content=b"123456"), max_bytes=5)
        with pytest.raises(IntegrityError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


def test_remaining_phase03_budget_is_checked_before_body_transfer(tmp_path):
    from types import SimpleNamespace

    from indoria.archive.observation_sets import observation_identity
    from indoria.benchmark.curate import _prepare_window

    class CountingStream(httpx.AsyncByteStream):
        def __init__(self):
            self.reads = 0

        async def __aiter__(self):
            self.reads += 1
            yield b"SIMPLE  ="

        async def aclose(self):
            return None

    stream = CountingStream()

    def handler(request):
        return httpx.Response(
            200,
            headers={"content-length": "9"},
            stream=stream,
            request=request,
        )

    row = {
        "filefracday": "20180101000000",
        "field": "1",
        "ccdid": "1",
        "qid": "1",
        "filtercode": "zr",
        "imgtypecode": "o",
    }
    identity = observation_identity(row)
    metadata_url = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
    metadata_params = {"ct": "csv"}
    parent = {
        "artifact_id": "sha256:" + "a" * 64,
        "sha256": "a" * 64,
        "size_bytes": 12,
        "relative_path": "metadata.csv",
        "kind": "metadata_csv",
        "media_type": "text/csv",
        "source_service": "irsa_ztf",
        "request_url": metadata_url,
        "request_params": metadata_params,
        "retrieved_at_utc": "2026-11-08T00:00:00Z",
        "request_evidence": {
            "request_url": metadata_url,
            "canonical_params": metadata_params,
            "request_key": request_key(metadata_url, metadata_params),
            "cache_hit": True,
            "source_service": "irsa_ztf",
            "response_url": metadata_url + "?ct=csv",
            "status": 200,
            "response_headers": {"content-type": "text/csv"},
            "retrieved_at_utc": "2026-11-08T00:00:00Z",
            "attempts": [
                {
                    "attempt": 1,
                    "status": 200,
                    "bytes": 12,
                    "elapsed_seconds": 0.1,
                    "url": metadata_url + "?ct=csv",
                }
            ],
        },
        "selected_row_identity": None,
        "parent_artifact_ids": [],
    }
    phase00 = SimpleNamespace(
        raw=tmp_path / "raw",
        cache=tmp_path / "cache",
        network={
            "attempts": 1,
            "interval_seconds": 0,
            "product_timeout_seconds": 5,
            "max_product_bytes": 1024,
        },
    )
    phase02 = SimpleNamespace(values={"preparation": {"roi_pixels": 100}})
    caps = {
        "row_parent": {identity: parent},
        "pair_identities": set(),
        "max_unique_pairs": 72,
        "transferred_bytes": 15,
        "transferred_bytes_this_run": 0,
        "product_transfer_failures": [],
        "product_cache": {},
        "product_cache_reused": [],
        "max_bytes": 20,
        "acquisition_started": 0,
        "active_seconds": 10**9,
        "candidate_index": 1,
        "all_rows": [row],
        "census_path": "census.json",
        "census_sha256": "b" * 64,
    }

    for _ in range(2):
        with pytest.raises(IntegrityError, match="content_length_over_limit"):
            _prepare_window(
                tmp_path,
                [row],
                {},
                phase00,
                phase02,
                offline=False,
                transport=httpx.MockTransport(handler),
                caps=caps,
            )

    assert stream.reads == 0
    assert caps["transferred_bytes"] == 15
    assert caps["transferred_bytes_this_run"] == 0
    assert [failure["bytes_received"] for failure in caps["product_transfer_failures"]] == [0, 0]
    assert len(caps["pair_identities"]) == 1
    assert not list((tmp_path / "raw").glob(".*.part"))


def test_valid_product_cache_hit_is_allowed_with_zero_remaining_budget(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=b"SIMPLE  =", request=request)

    async def go():
        c = client(tmp_path, handler, max_bytes=1024)
        url = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/example.fits"
        first = await c.get(url, kind="science_full", media_type="application/fits")
        same = await c.get(
            url,
            kind="science_full",
            media_type="application/fits",
            max_bytes=0,
        )
        assert first == same
        assert c.last_evidence["cache_hit"] is True
        assert c.last_evidence["bytes_received"] == 0

    asyncio.run(go())
    assert len(calls) == 1


def test_unknown_length_stream_stops_at_byte_allowance_and_cleans_partial(tmp_path):
    class CountingStream(httpx.AsyncByteStream):
        def __init__(self):
            self.reads = 0

        async def __aiter__(self):
            self.reads += 1
            yield b"SIMPLE  ="
            self.reads += 1
            yield b"secret bytes beyond limit"

        async def aclose(self):
            return None

    stream = CountingStream()

    async def go():
        c = client(
            tmp_path,
            lambda request: httpx.Response(200, stream=stream, request=request),
            max_bytes=9,
        )
        with pytest.raises(IntegrityError, match="response_reaches_unknown_byte_limit"):
            await c.get(
                "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/example.fits",
                kind="science_full",
                media_type="application/fits",
                max_bytes=9,
            )
        assert c.last_evidence["bytes_received"] == 9
        assert stream.reads == 1

    asyncio.run(go())
    assert not list((tmp_path / "raw").glob(".*.part"))


def test_transfer_bytes_are_not_double_charged_when_publish_fails(tmp_path, monkeypatch):
    import indoria.archive.http as archive_http

    def fail_publish(*args, **kwargs):
        raise OSError("synthetic publish failure")

    monkeypatch.setattr(archive_http, "publish", fail_publish)

    async def go():
        c = client(
            tmp_path,
            lambda request: httpx.Response(200, content=b"pid,ok\n", request=request),
        )
        with pytest.raises(OSError, match="synthetic publish failure"):
            await c.get(
                "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
                kind="metadata_csv",
            )
        assert c.last_evidence["bytes_received"] == len(b"pid,ok\n")

    asyncio.run(go())


def test_retry_after_and_nonretryable_404(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, headers={"Retry-After": "0"}, request=request)
        return httpx.Response(200, content=b"pid,ok\n", request=request)

    delays = []

    async def go():
        c = client(tmp_path, handler, sleep=lambda x: delays.append(x) or _done())
        await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    async def _done():
        return None

    asyncio.run(go())
    assert len(calls) == 2 and delays == [0.0]


def test_404_is_not_retried(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(404, request=request)

    async def go():
        c = client(tmp_path, handler)
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
        assert c.last_evidence["attempts"] == [
            {
                "attempt": 1,
                "error": "HTTPStatusError",
                "status": 404,
                "bytes": 0,
                "response_headers": {},
            }
        ]

    asyncio.run(go())
    assert len(calls) == 1


def test_content_length_mismatch_is_rejected(tmp_path):
    async def go():
        c = client(
            tmp_path,
            lambda r: httpx.Response(200, headers={"content-length": "10"}, content=b"pid,x\n"),
        )
        with pytest.raises(ArchiveError, match="truncated_response"):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


def test_retry_attempts_are_bounded(tmp_path):
    calls = []
    delays = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503, request=request)

    async def fake_sleep(delay):
        delays.append(delay)

    async def go():
        c = client(tmp_path, handler, attempts=3, sleep=fake_sleep)
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
        assert [attempt["status"] for attempt in c.last_evidence["attempts"]] == [503, 503, 503]

    asyncio.run(go())
    assert len(calls) == 3 and delays == [1, 2]


def test_http_date_retry_after_is_respected(tmp_path):
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    calls = []
    delays = []
    retry_time = format_datetime(datetime.now(UTC) + timedelta(seconds=20), usegmt=True)

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, headers={"Retry-After": retry_time}, request=request)
        return httpx.Response(200, content=b"pid,ok\n", request=request)

    async def fake_sleep(delay):
        delays.append(delay)

    async def go():
        await client(tmp_path, handler, attempts=2, sleep=fake_sleep).get(
            "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
        )

    asyncio.run(go())
    assert len(calls) == 2
    assert 18 <= delays[0] <= 20


def test_failed_response_bodies_are_charged_to_shared_product_budget(tmp_path):
    calls, charged, attempts, finishes = [], [], [], []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, content=b"busy", request=request)
        return httpx.Response(200, content=b"pid,ok\n", request=request)

    async def go():
        c = client(
            tmp_path,
            handler,
            attempts=2,
            product_attempt_observer=lambda: attempts.append("start"),
            product_byte_observer=charged.append,
            product_attempt_finished_observer=lambda: finishes.append("finish"),
        )
        await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
        assert c.last_evidence["bytes_received"] == len(b"busy") + len(b"pid,ok\n")

    asyncio.run(go())
    assert len(calls) == 2
    assert attempts == ["start", "start"]
    assert finishes == ["finish", "finish"]
    assert sum(charged) == len(b"busy") + len(b"pid,ok\n")


def test_malformed_retry_after_uses_bounded_backoff(tmp_path):
    calls, delays = [], []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, headers={"Retry-After": "tomorrow"}, request=request)
        return httpx.Response(200, content=b"pid,ok\n", request=request)

    async def fake_sleep(delay):
        delays.append(delay)

    async def go():
        await client(tmp_path, handler, attempts=2, sleep=fake_sleep).get(
            "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
        )

    asyncio.run(go())
    assert len(calls) == 2 and delays == [1]


def test_excessive_retry_after_does_not_sleep_past_operation_budget(tmp_path):
    calls, delays = [], []

    def handler(request):
        calls.append(request)
        return httpx.Response(503, headers={"Retry-After": "300"}, request=request)

    async def fake_sleep(delay):
        delays.append(delay)

    async def go():
        c = client(tmp_path, handler, attempts=3, timeout=4, sleep=fake_sleep)
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())
    assert len(calls) == 1 and delays == []


def test_tls_certificate_failure_is_not_retried(tmp_path):
    import ssl

    calls = []

    def handler(request):
        calls.append(request)
        try:
            raise ssl.SSLCertVerificationError("certificate rejected")
        except ssl.SSLCertVerificationError as cause:
            error = httpx.ConnectError("TLS validation failed", request=request)
            error.__cause__ = cause
            raise error

    async def go():
        with pytest.raises(ArchiveError):
            await client(tmp_path, handler, attempts=3).get(
                "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
            )

    asyncio.run(go())
    assert len(calls) == 1


def test_metadata_ttl_online_refresh_and_offline_history(tmp_path, monkeypatch):
    import indoria.archive.http as http_module

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=f"pid,{len(calls)}\n".encode(), request=request)

    clock = [1_000_000.0]
    monkeypatch.setattr(http_module.time, "time", lambda: clock[0])

    async def go():
        c = client(tmp_path, handler, metadata_ttl=10)
        first = await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
        clock[0] += 11
        historical = await c.get(
            "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci", offline=True
        )
        assert historical == first
        refreshed = await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")
        assert refreshed[1] != first[1]

    asyncio.run(go())
    assert len(calls) == 2


def test_product_cache_is_immutable_non_ttl_and_offline_refresh_invalid(tmp_path, monkeypatch):
    import indoria.archive.http as http_module
    from indoria.errors import OfflineError

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=b"SIMPLE  = fixture", request=request)

    clock = [1_000_000.0]
    monkeypatch.setattr(http_module.time, "time", lambda: clock[0])

    async def go():
        c = client(tmp_path, handler, metadata_ttl=1)
        url = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/example.fits"
        original = await c.get(url, kind="science_full", media_type="application/fits")
        clock[0] += 100_000
        same = await c.get(url, kind="science_full", media_type="application/fits")
        assert same == original
        with pytest.raises(OfflineError):
            await c.get(url, offline=True, refresh=True, kind="science_full")

    asyncio.run(go())
    assert len(calls) == 1


def test_failed_refresh_preserves_valid_cache_and_index(tmp_path):
    from indoria.errors import ArchiveError
    from indoria.provenance.storage import request_key

    count = []

    def handler(request):
        count.append(request)
        if len(count) == 1:
            return httpx.Response(200, content=b"pid,good\n", request=request)
        return httpx.Response(503, request=request)

    url = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"

    async def go():
        c = client(tmp_path, handler, attempts=1)
        original = await c.get(url)
        index = tmp_path / "cache" / f"{request_key(url, None)}.json"
        index_before = index.read_bytes()
        with pytest.raises(ArchiveError):
            await c.get(url, refresh=True)
        assert index.read_bytes() == index_before
        assert await c.get(url, offline=True) == original

    asyncio.run(go())
    assert len(count) == 2


def test_cancelled_stream_removes_only_operation_temporary_file(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            started.set()
            yield b"pid,"
            await release.wait()
            yield b"ok\n"

        async def aclose(self):
            return None

    def handler(request):
        return httpx.Response(200, stream=BlockingStream(), request=request)

    async def go():
        task = asyncio.create_task(
            client(tmp_path, handler).get(
                "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert not list((tmp_path / "raw").rglob("*.part"))
    assert not list((tmp_path / "raw").rglob("*"))
    assert not list((tmp_path / "cache").glob("*.json"))


def test_truncated_transfer_leaves_no_published_artifact(tmp_path):
    async def go():
        c = client(
            tmp_path,
            lambda request: httpx.Response(
                200, headers={"content-length": "50"}, content=b"pid,ok\n", request=request
            ),
            attempts=1,
        )
        with pytest.raises(ArchiveError, match="truncated_response"):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())
    assert not list((tmp_path / "raw").rglob("*"))
