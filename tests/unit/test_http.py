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


@pytest.mark.enable_socket  # All requests use MockTransport; asyncio needs local socketpair for its loop.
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


@pytest.mark.enable_socket  # All requests use MockTransport; asyncio needs local socketpair for its loop.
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


@pytest.mark.enable_socket  # All requests use MockTransport; asyncio needs local socketpair for its loop.
def test_redirect_host_rejected(tmp_path):
    async def go():
        c = client(
            tmp_path,
            lambda r: httpx.Response(302, headers={"location": "https://evil.invalid/steal"}),
        )
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


@pytest.mark.enable_socket  # All requests use MockTransport; asyncio needs local socketpair for its loop.
def test_size_limit(tmp_path):
    async def go():
        c = client(tmp_path, lambda r: httpx.Response(200, content=b"123456"), max_bytes=5)
        with pytest.raises(IntegrityError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


@pytest.mark.enable_socket  # All HTTP calls use MockTransport; asyncio needs a local socketpair.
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


@pytest.mark.enable_socket  # HTTP request is intercepted by MockTransport.
def test_404_is_not_retried(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(404, request=request)

    async def go():
        c = client(tmp_path, handler)
        with pytest.raises(ArchiveError):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())
    assert len(calls) == 1


@pytest.mark.enable_socket  # MockTransport; asyncio event loop uses only a local socketpair.
def test_content_length_mismatch_is_rejected(tmp_path):
    async def go():
        c = client(
            tmp_path,
            lambda r: httpx.Response(200, headers={"content-length": "10"}, content=b"pid,x\n"),
        )
        with pytest.raises(ArchiveError, match="truncated_response"):
            await c.get("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci")

    asyncio.run(go())


@pytest.mark.enable_socket  # MockTransport; asyncio event loop uses only a local socketpair.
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

    asyncio.run(go())
    assert len(calls) == 3 and delays == [1, 2]
