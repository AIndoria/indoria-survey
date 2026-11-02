import asyncio

import httpx
import pytest

from indoria.archive.http import ArchiveClient, safe_url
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
