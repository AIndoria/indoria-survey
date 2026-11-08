from __future__ import annotations

import asyncio
import email.utils
import hashlib
import json
import os
import ssl
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from indoria.errors import ArchiveError, DeadlineError, IntegrityError, OfflineError
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json, publish, request_key

ALLOWED_HOST = "irsa.ipac.caltech.edu"
_LAST_START = 0.0


async def _raw_response_blocks(response, *, chunk_size: int):
    """Read raw bytes for streamed responses and buffered mock transports alike."""
    if response.is_stream_consumed:
        content = response.content
        for offset in range(0, len(content), chunk_size):
            yield content[offset : offset + chunk_size]
        return
    async for block in response.aiter_raw(chunk_size=chunk_size):
        yield block


def safe_url(url: str) -> bool:
    p = urlparse(url)
    return (
        p.scheme == "https"
        and p.hostname == ALLOWED_HOST
        and p.username is None
        and p.password is None
        and p.port in (None, 443)
        and (
            p.path.startswith("/ibe/search/ztf/products/sci")
            or p.path.startswith("/ibe/data/ztf/products/sci/")
        )
    )


class ArchiveClient:
    def __init__(
        self,
        workspace: Path,
        raw: Path,
        cache: Path,
        *,
        user_agent: str,
        attempts: int = 3,
        interval: float = 1,
        timeout: float = 60,
        max_bytes: int = 2097152,
        metadata_ttl: int = 86400,
        transport=None,
        sleep=asyncio.sleep,
        request_start_gate=None,
        product_attempt_observer=None,
        product_byte_observer=None,
        product_attempt_finished_observer=None,
    ):
        self.workspace, self.raw, self.cache = workspace, raw, cache
        self.user_agent = user_agent
        self.attempts = attempts
        self.interval = interval
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.metadata_ttl = metadata_ttl
        self.transport = transport
        self.sleep = sleep
        self.request_start_gate = request_start_gate
        self.product_attempt_observer = product_attempt_observer
        self.product_byte_observer = product_byte_observer
        self.product_attempt_finished_observer = product_attempt_finished_observer
        self.last_evidence = {}

    async def get(
        self,
        url: str,
        params: dict[str, str] | None = None,
        *,
        offline=False,
        refresh=False,
        media_type="text/csv",
        kind="metadata_csv",
        max_bytes: int | None = None,
    ) -> tuple[Path, str, int]:
        if not safe_url(url):
            raise ArchiveError("url_not_allowed")
        if offline and refresh:
            raise OfflineError("offline_refresh_invalid")
        key = request_key(url, params)
        byte_limit = self.max_bytes if max_bytes is None else max_bytes
        if type(byte_limit) is not int or not 0 <= byte_limit <= self.max_bytes:
            raise IntegrityError("invalid_request_byte_limit")
        self.last_evidence = {
            "request_url": url,
            "canonical_params": params,
            "request_key": key,
            "cache_hit": False,
            "bytes_received": 0,
            "attempts": [],
        }
        index = self.cache / f"{key}.json"
        if index.exists() and not refresh:
            rec = json.loads(index.read_text())
            p = (self.workspace / rec["path"]).resolve()
            p.relative_to(self.workspace.resolve())
            h, n = sha256_file(p)
            if (h, n) != (rec["sha256"], rec["size_bytes"]):
                raise IntegrityError("cache_integrity_error")
            age = time.time() - rec["retrieved_epoch"]
            if kind != "metadata_csv" or offline or age <= self.metadata_ttl:
                self.last_evidence = {
                    **rec,
                    "request_url": url,
                    "canonical_params": params,
                    "request_key": key,
                    "cache_hit": True,
                    "bytes_received": 0,
                    "source_service": rec.get("source_service", "irsa_ztf"),
                    "response_headers": rec.get(
                        "response_headers",
                        {
                            name: value
                            for name, value in {
                                "content-type": rec.get("media_type"),
                                "content-length": rec.get("content_length"),
                                "etag": rec.get("etag"),
                                "last-modified": rec.get("last_modified"),
                            }.items()
                            if value is not None
                        },
                    ),
                    "attempts": [],
                }
                return p, h, n
        elif offline:
            raise OfflineError("offline_cache_miss")
        if byte_limit == 0:
            self.last_evidence = {
                "request_url": url,
                "canonical_params": params,
                "request_key": key,
                "cache_hit": False,
                "bytes_received": 0,
                "error": "request_byte_budget_exhausted",
                "attempts": [],
            }
            raise IntegrityError("request_byte_budget_exhausted")
        deadline = time.monotonic() + self.timeout
        attempts = []
        last = None
        bytes_received_total = 0
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(20, connect=10),
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"},
            transport=self.transport,
        )
        try:
            async with asyncio.timeout(self.timeout):
                for attempt in range(self.attempts):
                    if self.request_start_gate is None:
                        global _LAST_START
                        delay = max(0, self.interval - (time.monotonic() - _LAST_START))
                        if delay:
                            await self.sleep(delay)
                        _LAST_START = time.monotonic()
                    retry_after = None
                    temp = self.raw / f".{uuid.uuid4().hex}.part"
                    temp.parent.mkdir(parents=True, exist_ok=True)
                    attempt_size = 0
                    attempt_accounted = False
                    attempt_observer_started = False
                    target_url = url
                    try:
                        for redirects in range(3):
                            if self.request_start_gate is not None:
                                await self.request_start_gate()
                            if redirects == 0 and self.product_attempt_observer is not None:
                                self.product_attempt_observer()
                                attempt_observer_started = True
                            async with client.stream(
                                "GET", target_url, params=params if redirects == 0 else None
                            ) as resp:
                                if resp.status_code in (301, 302, 303, 307, 308):
                                    allowance_left = (
                                        byte_limit - bytes_received_total - attempt_size
                                    )
                                    if allowance_left <= 0:
                                        raise IntegrityError("redirect_response_over_limit")
                                    declared = resp.headers.get("content-length")
                                    if declared is not None and int(declared) > allowance_left:
                                        raise IntegrityError("redirect_response_over_limit")
                                    async for block in _raw_response_blocks(
                                        resp, chunk_size=min(64 * 1024, allowance_left)
                                    ):
                                        attempt_size += len(block)
                                        if bytes_received_total + attempt_size > byte_limit:
                                            raise IntegrityError("redirect_response_over_limit")
                                        if self.product_byte_observer is not None and block:
                                            self.product_byte_observer(len(block))
                                        if (
                                            declared is None
                                            and bytes_received_total + attempt_size == byte_limit
                                        ):
                                            raise IntegrityError(
                                                "redirect_response_reaches_unknown_byte_limit"
                                            )
                                    loc = resp.headers.get("location")
                                    if (
                                        redirects >= 2
                                        or not loc
                                        or not safe_url(urljoin(str(resp.url), loc))
                                    ):
                                        raise ArchiveError("redirect_rejected")
                                    target_url = urljoin(str(resp.url), loc)
                                    continue
                                if resp.status_code in (408, 429, 500, 502, 503, 504):
                                    allowance_left = (
                                        byte_limit - bytes_received_total - attempt_size
                                    )
                                    if allowance_left <= 0:
                                        raise IntegrityError("error_response_over_limit")
                                    declared = resp.headers.get("content-length")
                                    if declared is not None and int(declared) > allowance_left:
                                        raise IntegrityError("error_response_over_limit")
                                    async for block in _raw_response_blocks(
                                        resp, chunk_size=min(64 * 1024, allowance_left)
                                    ):
                                        attempt_size += len(block)
                                        if bytes_received_total + attempt_size > byte_limit:
                                            raise IntegrityError("error_response_over_limit")
                                        if self.product_byte_observer is not None and block:
                                            self.product_byte_observer(len(block))
                                        if (
                                            declared is None
                                            and bytes_received_total + attempt_size == byte_limit
                                        ):
                                            raise IntegrityError(
                                                "error_response_reaches_unknown_byte_limit"
                                            )
                                    retry_after = resp.headers.get("Retry-After")
                                    raise httpx.HTTPStatusError(
                                        "retryable status", request=resp.request, response=resp
                                    )
                                if resp.status_code >= 400:
                                    allowance_left = (
                                        byte_limit - bytes_received_total - attempt_size
                                    )
                                    if allowance_left <= 0:
                                        raise IntegrityError("error_response_over_limit")
                                    declared = resp.headers.get("content-length")
                                    if declared is not None and int(declared) > allowance_left:
                                        raise IntegrityError("error_response_over_limit")
                                    async for block in _raw_response_blocks(
                                        resp, chunk_size=min(64 * 1024, allowance_left)
                                    ):
                                        attempt_size += len(block)
                                        if bytes_received_total + attempt_size > byte_limit:
                                            raise IntegrityError("error_response_over_limit")
                                        if self.product_byte_observer is not None and block:
                                            self.product_byte_observer(len(block))
                                        if (
                                            declared is None
                                            and bytes_received_total + attempt_size == byte_limit
                                        ):
                                            raise IntegrityError(
                                                "error_response_reaches_unknown_byte_limit"
                                            )
                                resp.raise_for_status()
                                if (
                                    resp.headers.get("content-encoding", "identity").lower()
                                    != "identity"
                                ):
                                    raise ArchiveError("unexpected_content_encoding")
                                attempt_limit = byte_limit - bytes_received_total - attempt_size
                                if attempt_limit <= 0:
                                    raise IntegrityError("response_over_limit")
                                declared = resp.headers.get("content-length")
                                if declared and int(declared) > attempt_limit:
                                    raise IntegrityError("content_length_over_limit")
                                h = hashlib.sha256()
                                size = 0
                                with temp.open("wb") as f:
                                    chunk_size = min(64 * 1024, attempt_limit)
                                    async for block in resp.aiter_bytes(chunk_size=chunk_size):
                                        size += len(block)
                                        attempt_size += len(block)
                                        if bytes_received_total + attempt_size > byte_limit:
                                            raise IntegrityError("response_over_limit")
                                        f.write(block)
                                        h.update(block)
                                        if self.product_byte_observer is not None and block:
                                            self.product_byte_observer(len(block))
                                        # Without Content-Length, stop at the exact
                                        # allowance instead of reading another chunk
                                        # to discover whether an extra byte exists.
                                        if (
                                            declared is None
                                            and bytes_received_total + attempt_size == byte_limit
                                        ):
                                            raise IntegrityError(
                                                "response_reaches_unknown_byte_limit"
                                            )
                                    f.flush()
                                    os.fsync(f.fileno())
                                if declared and size != int(declared):
                                    raise ArchiveError("truncated_response")
                                ctype = resp.headers.get("content-type", "").lower()
                                if "text/html" in ctype:
                                    raise ArchiveError("html_error_payload")
                                body = temp.read_bytes()[:4096]
                                if kind == "metadata_csv" and (
                                    body.lstrip().lower().startswith((b"<!doctype html", b"<html"))
                                    or b"pid," not in body[:1024]
                                ):
                                    raise ArchiveError("invalid_metadata_payload")
                                if kind in {"science_full", "mask_full"} and not body.startswith(
                                    b"SIMPLE  ="
                                ):
                                    raise ArchiveError("invalid_fits_payload")
                                digest = h.hexdigest()
                                bytes_received_total += attempt_size
                                attempt_accounted = True
                                dest = publish(
                                    temp,
                                    self.raw,
                                    digest,
                                    Path(urlparse(url).path).name or "response.bin",
                                )
                                rel = dest.relative_to(self.workspace).as_posix()
                                now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                                record = {
                                    "path": rel,
                                    "sha256": digest,
                                    "size_bytes": size,
                                    "retrieved_at_utc": now,
                                    "retrieved_epoch": time.time(),
                                    "request_url": url,
                                    "canonical_params": params,
                                    "request_key": key,
                                    "cache_hit": False,
                                    "bytes_received": bytes_received_total,
                                    "source_service": "irsa_ztf",
                                    "url": str(resp.url),
                                    "status": resp.status_code,
                                    "content_length": declared,
                                    "etag": resp.headers.get("etag"),
                                    "last_modified": resp.headers.get("last-modified"),
                                    "response_headers": {
                                        name.lower(): value
                                        for name, value in resp.headers.items()
                                        if name.lower()
                                        in {
                                            "content-type",
                                            "content-length",
                                            "content-encoding",
                                            "etag",
                                            "last-modified",
                                        }
                                    },
                                    "media_type": media_type,
                                    "kind": kind,
                                    "attempts": attempts
                                    + [{"attempt": attempt + 1, "status": resp.status_code}],
                                }
                                record["attempts"] = attempts + [
                                    {"attempt": attempt + 1, "status": resp.status_code}
                                ]
                                atomic_json(index, record)
                                self.last_evidence = record
                                return dest, digest, size
                        raise ArchiveError("redirect_loop")
                    except (
                        httpx.ConnectError,
                        httpx.ConnectTimeout,
                        httpx.ReadTimeout,
                        httpx.RemoteProtocolError,
                        httpx.ReadError,
                        httpx.WriteError,
                        httpx.HTTPStatusError,
                        TimeoutError,
                    ) as exc:
                        status_code = None
                        response_headers = {}
                        if isinstance(exc, httpx.HTTPStatusError):
                            status_code = exc.response.status_code
                            response_headers = {
                                name.lower(): value
                                for name, value in exc.response.headers.items()
                                if name.lower()
                                in {"retry-after", "content-type", "content-length", "location"}
                            }
                        if temp.exists():
                            temp.unlink()
                        last = exc
                        if not attempt_accounted:
                            bytes_received_total += attempt_size
                        attempt_evidence = {
                            "attempt": attempt + 1,
                            "error": type(exc).__name__,
                            "status": status_code,
                            "bytes": attempt_size,
                            "response_headers": response_headers,
                        }
                        attempts.append(attempt_evidence)
                        self.last_evidence = {
                            "request_url": url,
                            "url": target_url,
                            "canonical_params": params,
                            "request_key": key,
                            "kind": kind,
                            "source_service": "irsa_ztf",
                            "cache_hit": False,
                            "attempts": attempts.copy(),
                            "bytes_received": bytes_received_total,
                            "error": f"{type(exc).__name__}:{status_code}",
                        }
                        if status_code is not None and status_code not in (
                            408,
                            429,
                            500,
                            502,
                            503,
                            504,
                        ):
                            raise ArchiveError(f"http_status_{status_code}") from exc
                        cause = exc
                        tls_failure = False
                        while cause is not None:
                            tls_failure |= isinstance(cause, ssl.SSLError)
                            cause = cause.__cause__
                        if (
                            tls_failure
                            or attempt + 1 >= self.attempts
                            or time.monotonic() >= deadline
                        ):
                            break
                        delay = min(2**attempt, max(0, deadline - time.monotonic()))
                        if isinstance(exc, httpx.HTTPStatusError) and retry_after:
                            try:
                                delay = float(retry_after)
                            except ValueError:
                                try:
                                    retry_time = email.utils.parsedate_to_datetime(retry_after)
                                    delay = max(
                                        0.0, (retry_time - datetime.now(UTC)).total_seconds()
                                    )
                                except (TypeError, ValueError, OverflowError):
                                    pass
                            if delay > 30 or delay >= deadline - time.monotonic():
                                break
                        await self.sleep(delay)
                    except BaseException as exc:
                        temp.unlink(missing_ok=True)
                        self.last_evidence = {
                            "request_url": url,
                            "url": target_url,
                            "canonical_params": params,
                            "request_key": key,
                            "kind": kind,
                            "source_service": "irsa_ztf",
                            "cache_hit": False,
                            "bytes_received": (
                                bytes_received_total
                                if attempt_accounted
                                else bytes_received_total + attempt_size
                            ),
                            "attempts": attempts
                            + [
                                {
                                    "attempt": attempt + 1,
                                    "error": type(exc).__name__,
                                    "status": None,
                                }
                            ],
                            "error": str(exc),
                        }
                        raise
                    finally:
                        if (
                            attempt_observer_started
                            and self.product_attempt_finished_observer is not None
                        ):
                            self.product_attempt_finished_observer()
        except TimeoutError as exc:
            raise DeadlineError("operation_deadline_exceeded") from exc
        finally:
            await client.aclose()
        raise ArchiveError(f"archive_request_failed:{type(last).__name__}") from last
