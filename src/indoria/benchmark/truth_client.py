"""Anonymous bounded transport for SkyBoT/Horizons truth curation only."""

from __future__ import annotations

import email.utils
import hashlib
import json
import math
import ssl
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json, publish

_ALLOWED = {
    "ssp.imcce.fr": "/webservices/skybot/api/conesearch.php",
    "ssd.jpl.nasa.gov": "/api/horizons.api",
}
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def _tls_failure(error: BaseException) -> bool:
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        message = str(current).lower()
        if any(
            token in message
            for token in (
                "certificate verify failed",
                "certificate has expired",
                "ssl:",
                "tls handshake",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


class TruthRequestError(RuntimeError):
    pass


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        try:
            date = email.utils.parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            return max(0.0, (date.astimezone(UTC) - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


class TruthClient:
    def __init__(
        self,
        root: Path,
        *,
        deadline_seconds: float = 7200,
        timeout: float = 60,
        max_bytes: int = 5 * 1024**2,
        max_requests: int = 300,
        attempts_per_request: int = 3,
        initial_request_count: int = 0,
        initial_elapsed_seconds: float = 0.0,
        transport=None,
    ):
        self.root = root.resolve()
        if (
            type(initial_request_count) is not int
            or initial_request_count < 0
            or not math.isfinite(initial_elapsed_seconds)
            or initial_elapsed_seconds < 0
            or initial_request_count > max_requests
            or initial_elapsed_seconds >= deadline_seconds
        ):
            raise ValueError("truth budget carryover is invalid or exhausted")
        now = time.monotonic()
        self.deadline = now + (deadline_seconds - initial_elapsed_seconds)
        self.started_at = now - initial_elapsed_seconds
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_requests = max_requests
        self.attempts_per_request = attempts_per_request
        self.request_count = initial_request_count
        self.initial_request_count = initial_request_count
        self.initial_elapsed_seconds = initial_elapsed_seconds
        self.started = []
        self.evidence = []
        self.request_cache = {}
        self.client = httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
            headers={
                "User-Agent": "indoria-survey/0.1.0 phase03-public-truth",
                "Accept-Encoding": "identity",
            },
            transport=transport,
        )

    def close(self):
        self.client.close()

    def get(self, url: str, params: list[tuple[str, str]]) -> tuple[Path, dict]:
        parsed = urlparse(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname not in _ALLOWED
            or parsed.path != _ALLOWED[parsed.hostname]
            or parsed.username
            or parsed.password
        ):
            raise TruthRequestError("truth_url_not_allowlisted")
        request_key = hashlib.sha256(
            json.dumps([url, params], separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        cached = self.request_cache.get(request_key)
        if cached is None:
            cache_path = self.root / "data/derived/phase03/truth/requests" / f"{request_key}.json"
            if cache_path.exists():
                try:
                    if cache_path.is_symlink():
                        raise ValueError
                    cache_path.resolve(strict=True).relative_to(self.root)
                    saved = json.loads(cache_path.read_text("utf-8"))
                    request_params_json = [list(pair) for pair in params]
                    if (
                        not isinstance(saved, dict)
                        or set(saved)
                        != {
                            "schema_name",
                            "schema_version",
                            "request_key",
                            "request_url",
                            "request_params",
                            "response_path",
                            "response_sha256",
                            "response_size_bytes",
                            "evidence",
                        }
                        or saved["schema_name"] != "phase03_truth_request_cache"
                        or saved["schema_version"] != 1
                        or saved["request_key"] != request_key
                        or saved["request_url"] != url
                        or saved["request_params"] != request_params_json
                    ):
                        raise ValueError
                    unresolved_response_path = self.root / saved["response_path"]
                    if unresolved_response_path.is_symlink():
                        raise ValueError
                    response_path = unresolved_response_path.resolve(strict=True)
                    response_path.relative_to(self.root)
                    if sha256_file(response_path) != (
                        saved["response_sha256"],
                        saved["response_size_bytes"],
                    ):
                        raise ValueError
                    cached = (response_path, saved["evidence"])
                except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                    raise TruthRequestError("truth_request_cache_integrity_failure") from error
            if cached is not None:
                self.request_cache[request_key] = cached
        if cached is not None:
            path, original = cached
            rec = {**original, "cache_hit": True, "request_key": request_key}
            self.evidence.append(
                {
                    "request_url": url,
                    "request_params": params,
                    "request_key": request_key,
                    "response_sha256": rec["sha256"],
                    "status": "request_cache_hit",
                }
            )
            return path, rec
        if self.request_count >= self.max_requests:
            raise TruthRequestError("truth_request_cap_exceeded")
        self.request_count += 1
        attempts = []
        for n in range(1, self.attempts_per_request + 1):
            if time.monotonic() >= self.deadline:
                raise TruthRequestError("truth_deadline_exceeded")
            if self.started:
                delay = max(0, 1 - (time.monotonic() - self.started[-1]))
                if time.monotonic() + delay >= self.deadline:
                    raise TruthRequestError("truth_deadline_exceeded")
                time.sleep(delay)
            self.started.append(time.monotonic())
            t0 = time.monotonic()
            try:
                with self.client.stream("GET", url, params=params) as response:
                    status = response.status_code
                    if 300 <= status < 400:
                        raise TruthRequestError("truth_redirect_rejected")
                    data = bytearray()
                    if response.headers.get("content-encoding", "identity").lower() not in (
                        "identity",
                        "",
                    ):
                        raise TruthRequestError("truth_encoding_rejected")
                    length = response.headers.get("content-length")
                    if length and int(length) > self.max_bytes:
                        raise TruthRequestError("truth_response_too_large")
                    for chunk in response.iter_bytes():
                        data.extend(chunk)
                        if len(data) > self.max_bytes:
                            raise TruthRequestError("truth_response_too_large")
                    attempts.append(
                        {
                            "attempt": n,
                            "status": status,
                            "bytes": len(data),
                            "elapsed_seconds": time.monotonic() - t0,
                            "url": str(response.url),
                            "headers": {
                                "content-type": response.headers.get("content-type"),
                                "date": response.headers.get("date"),
                                "retry-after": response.headers.get("retry-after"),
                            },
                        }
                    )
                    if length and len(data) != int(length):
                        self.evidence.append(
                            {
                                "request_url": url,
                                "request_params": params,
                                "attempts": attempts,
                                "status": "truncated_response",
                            }
                        )
                        raise TruthRequestError("truth_truncated_response")
                    if status in _RETRY_STATUS:
                        if n == self.attempts_per_request:
                            self.evidence.append(
                                {
                                    "request_url": url,
                                    "request_params": params,
                                    "attempts": attempts,
                                    "status": "retry_budget_exhausted",
                                }
                            )
                            raise TruthRequestError("truth_retry_budget_exhausted")
                        retry_after = _retry_after(response.headers.get("retry-after"))
                        sleep_for = max(1.0, retry_after or 0.0)
                        if time.monotonic() + sleep_for >= self.deadline:
                            self.evidence.append(
                                {
                                    "request_url": url,
                                    "request_params": params,
                                    "attempts": attempts,
                                    "status": "deadline_before_retry",
                                }
                            )
                            raise TruthRequestError("truth_deadline_exceeded")
                        time.sleep(sleep_for)
                        continue
                    if status != 200:
                        self.evidence.append(
                            {
                                "request_url": url,
                                "request_params": params,
                                "attempts": attempts,
                                "status": f"http_{status}",
                            }
                        )
                        raise TruthRequestError(f"truth_http_{status}")
                    body = bytes(data)
                    if not body or body.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                        self.evidence.append(
                            {
                                "request_url": url,
                                "request_params": params,
                                "attempts": attempts,
                                "status": "error_body",
                            }
                        )
                        raise TruthRequestError("truth_error_body")
                    digest = hashlib.sha256(body).hexdigest()
                    tempdir = self.root / "data/derived/phase03/.tmp"
                    tempdir.mkdir(parents=True, exist_ok=True)
                    temp = tempdir / (digest + ".tmp")
                    temp.write_bytes(body)
                    path = publish(
                        temp, self.root / "data/derived/phase03/truth", digest, "response"
                    )
                    rec = {
                        "sha256": digest,
                        "size_bytes": len(body),
                        "path": path.relative_to(self.root).as_posix(),
                        "retrieved_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                        "request_url": url,
                        "request_params": params,
                        "request_key": request_key,
                        "attempts": attempts,
                        "logical_request_index": self.request_count,
                        "client_elapsed_seconds": time.monotonic() - self.started_at,
                        "cache_hit": False,
                    }
                    cache_path = (
                        self.root / "data/derived/phase03/truth/requests" / f"{request_key}.json"
                    )
                    atomic_json(
                        cache_path,
                        {
                            "schema_name": "phase03_truth_request_cache",
                            "schema_version": 1,
                            "request_key": request_key,
                            "request_url": url,
                            "request_params": params,
                            "response_path": rec["path"],
                            "response_sha256": digest,
                            "response_size_bytes": len(body),
                            "evidence": rec,
                        },
                    )
                    self.request_cache[request_key] = (path, rec)
                    self.evidence.append(rec)
                    return path, rec
            except httpx.HTTPStatusError as e:
                raise TruthRequestError("truth_status_failure") from e
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.RemoteProtocolError,
            ) as e:
                attempts.append(
                    {
                        "attempt": n,
                        "error": type(e).__name__,
                        "elapsed_seconds": time.monotonic() - t0,
                    }
                )
                if _tls_failure(e):
                    self.evidence.append(
                        {
                            "request_url": url,
                            "request_params": params,
                            "attempts": attempts,
                            "status": "tls_validation_failure",
                        }
                    )
                    raise TruthRequestError("truth_tls_validation_failure") from e
                if n == self.attempts_per_request:
                    self.evidence.append(
                        {
                            "request_url": url,
                            "request_params": params,
                            "attempts": attempts,
                            "status": "retry_budget_exhausted",
                        }
                    )
                    raise TruthRequestError("truth_retry_budget_exhausted") from e
        raise TruthRequestError("truth_retry_budget_exhausted")
