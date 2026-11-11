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

from indoria.benchmark.truth import SKYBOT_URL, parse_skybot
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
        cache_directory: Path | None = None,
        preserve_invalid_skybot_positions: bool = False,
        transport=None,
    ):
        self.root = root.resolve()
        self.cache_directory = (
            (self.root / "data/derived/phase03/truth/requests")
            if cache_directory is None
            else (self.root / cache_directory).resolve()
        )
        self.cache_directory.relative_to(self.root)
        self.response_directory = self.cache_directory.parent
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
        self.preserve_invalid_skybot_positions = bool(preserve_invalid_skybot_positions)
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
                "User-Agent": "Indoria-Survey/0.1.0 (contact: research@indoria.org)",
                "Accept-Encoding": "identity",
            },
            transport=transport,
        )

    def close(self):
        self.client.close()

    def get(self, url: str, params: list[tuple[str, str]]) -> tuple[Path | None, dict]:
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
            cache_path = self.cache_directory / f"{request_key}.json"
            if cache_path.exists():
                try:
                    if cache_path.is_symlink():
                        raise ValueError
                    cache_path.resolve(strict=True).relative_to(self.root)
                    saved = json.loads(cache_path.read_text("utf-8"))
                    request_params_json = [list(pair) for pair in params]
                    common = {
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
                    empty_204_fields = {"response_semantics", "response_status"}
                    if (
                        not isinstance(saved, dict)
                        or saved.get("schema_name") != "phase03_truth_request_cache"
                        or saved.get("schema_version") not in (1, 2)
                        or set(saved)
                        != (
                            common
                            if saved.get("schema_version") == 1
                            else common | empty_204_fields
                        )
                        or saved["request_key"] != request_key
                        or saved["request_url"] != url
                        or saved["request_params"] != request_params_json
                    ):
                        raise ValueError
                    if (
                        saved["schema_version"] == 2
                        and saved["response_semantics"] == "complete_empty_http_204"
                    ):
                        empty_evidence = saved["evidence"]
                        attempts = (
                            empty_evidence.get("attempts", [])
                            if isinstance(empty_evidence, dict)
                            else []
                        )
                        if (
                            url != "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
                            or saved["response_status"] != 204
                            or saved["response_path"] is not None
                            or saved["response_sha256"] is not None
                            or saved["response_size_bytes"] != 0
                            or not isinstance(empty_evidence, dict)
                            or empty_evidence.get("response_semantics") != "complete_empty_http_204"
                            or empty_evidence.get("status") != "complete_empty_http_204"
                            or empty_evidence.get("http_status") != 204
                            or empty_evidence.get("response_size_bytes") != 0
                            or empty_evidence.get("response_body_present") is not False
                            or empty_evidence.get("response_path") is not None
                            or empty_evidence.get("response_sha256") is not None
                            or empty_evidence.get("request_key") != request_key
                            or empty_evidence.get("request_url") != url
                            or empty_evidence.get("request_params") != request_params_json
                            or not isinstance(empty_evidence.get("response_headers"), dict)
                            or len(attempts) != 1
                            or not isinstance(attempts[0], dict)
                            or attempts[0].get("status") != 204
                            or attempts[0].get("bytes") != 0
                            or attempts[0].get("headers") != empty_evidence.get("response_headers")
                        ):
                            raise ValueError
                        cached = (None, saved["evidence"])
                    else:
                        saved_semantics = (
                            saved["response_semantics"] if saved["schema_version"] == 2 else None
                        )
                        if saved["schema_version"] == 2 and (
                            saved["response_status"] != 200
                            or saved_semantics
                            not in ("complete_empty_http_200", "complete_nonempty")
                        ):
                            raise ValueError
                        cached_evidence = saved["evidence"]
                        if saved["schema_version"] == 2 and (
                            not isinstance(cached_evidence, dict)
                            or cached_evidence.get("response_semantics") != saved_semantics
                            or cached_evidence.get("status") != saved_semantics
                            or cached_evidence.get("http_status") != 200
                            or cached_evidence.get("response_size_bytes")
                            != saved["response_size_bytes"]
                            or cached_evidence.get("response_body_present") is not True
                            or cached_evidence.get("response_path") != saved["response_path"]
                            or cached_evidence.get("response_sha256") != saved["response_sha256"]
                            or cached_evidence.get("request_key") != request_key
                            or cached_evidence.get("request_url") != url
                            or cached_evidence.get("request_params") != request_params_json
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
                        body = response_path.read_bytes()
                        if url == SKYBOT_URL:
                            rows = parse_skybot(
                                body,
                                preserve_invalid_positions=self.preserve_invalid_skybot_positions,
                            )
                            actual_semantics = (
                                "complete_nonempty" if rows else "complete_empty_http_200"
                            )
                            if saved_semantics is not None and actual_semantics != saved_semantics:
                                raise ValueError
                        else:
                            if (
                                saved_semantics is not None
                                and saved_semantics != "complete_nonempty"
                            ):
                                raise ValueError
                            actual_semantics = "complete_nonempty"
                        cached_evidence = {
                            **cached_evidence,
                            "response_semantics": actual_semantics,
                            "http_status": 200,
                            "response_body_present": True,
                            "response_size_bytes": len(body),
                        }
                        cached = (response_path, cached_evidence)
                except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                    raise TruthRequestError("truth_request_cache_integrity_failure") from error
            if cached is not None:
                self.request_cache[request_key] = cached
        if cached is not None:
            path, original = cached
            rec = {**original, "cache_hit": True, "request_key": request_key}
            self.evidence.append(
                {
                    **rec,
                    "request_url": url,
                    "request_params": params,
                    "request_key": request_key,
                    "attempts": [],
                    "status": rec.get("response_semantics", "complete_nonempty"),
                }
            )
            return path, rec
        if self.request_count >= self.max_requests:
            raise TruthRequestError("truth_request_cap_exceeded")
        self.request_count += 1
        attempts = []
        request_evidence_start = len(self.evidence)
        for n in range(1, self.attempts_per_request + 1):
            if time.monotonic() >= self.deadline:
                self.evidence.append(
                    {
                        "request_url": url,
                        "request_params": params,
                        "request_key": request_key,
                        "attempts": attempts.copy(),
                        "status": "deadline_before_attempt",
                    }
                )
                raise TruthRequestError("truth_deadline_exceeded")
            if self.started:
                delay = max(0, 1 - (time.monotonic() - self.started[-1]))
                if time.monotonic() + delay >= self.deadline:
                    self.evidence.append(
                        {
                            "request_url": url,
                            "request_params": params,
                            "request_key": request_key,
                            "attempts": attempts.copy(),
                            "status": "deadline_before_attempt",
                        }
                    )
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
                                str(key).lower(): value for key, value in response.headers.items()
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
                    if status == 204:
                        if url != "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php":
                            self.evidence.append(
                                {
                                    "request_url": url,
                                    "request_params": params,
                                    "attempts": attempts,
                                    "status": "http_204",
                                }
                            )
                            raise TruthRequestError("truth_http_204")
                        if data:
                            self.evidence.append(
                                {
                                    "request_url": url,
                                    "request_params": params,
                                    "attempts": attempts,
                                    "status": "invalid_skybot_204_body",
                                }
                            )
                            raise TruthRequestError("truth_skybot_204_nonempty_body")
                        headers = attempts[-1]["headers"]
                        rec = {
                            "response_semantics": "complete_empty_http_204",
                            "status": "complete_empty_http_204",
                            "http_status": 204,
                            "response_headers": headers,
                            "response_body_present": False,
                            "response_size_bytes": 0,
                            "response_path": None,
                            "response_sha256": None,
                            "retrieved_at_utc": datetime.now(UTC)
                            .isoformat()
                            .replace("+00:00", "Z"),
                            "request_url": url,
                            "request_params": params,
                            "request_key": request_key,
                            "attempts": attempts,
                            "logical_request_index": self.request_count,
                            "client_elapsed_seconds": time.monotonic() - self.started_at,
                            "cache_hit": False,
                            "interpretation": "SkyBoT 204 means zero objects resolved/found in the requested FoV and epoch",
                            "interpretation_source": "https://ssp.imcce.fr/webservices/skybot/release_notes/",
                        }
                        cache_path = self.cache_directory / f"{request_key}.json"
                        atomic_json(
                            cache_path,
                            {
                                "schema_name": "phase03_truth_request_cache",
                                "schema_version": 2,
                                "request_key": request_key,
                                "request_url": url,
                                "request_params": params,
                                "response_path": None,
                                "response_sha256": None,
                                "response_size_bytes": 0,
                                "response_semantics": "complete_empty_http_204",
                                "response_status": 204,
                                "evidence": rec,
                            },
                        )
                        self.request_cache[request_key] = (None, rec)
                        self.evidence.append(rec)
                        return None, rec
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
                    response_semantics = "complete_nonempty"
                    if url == SKYBOT_URL:
                        try:
                            skybot_rows = parse_skybot(
                                body,
                                preserve_invalid_positions=self.preserve_invalid_skybot_positions,
                            )
                        except (TypeError, ValueError) as error:
                            self.evidence.append(
                                {
                                    "request_url": url,
                                    "request_params": params,
                                    "attempts": attempts,
                                    "status": "schema_failure",
                                    "response_size_bytes": len(body),
                                    "error": str(error),
                                }
                            )
                            raise TruthRequestError("truth_schema_failure") from error
                        response_semantics = (
                            "complete_nonempty" if skybot_rows else "complete_empty_http_200"
                        )
                    digest = hashlib.sha256(body).hexdigest()
                    tempdir = self.response_directory / ".tmp"
                    tempdir.mkdir(parents=True, exist_ok=True)
                    temp = tempdir / (digest + ".tmp")
                    temp.write_bytes(body)
                    path = publish(temp, self.response_directory, digest, "response")
                    rec = {
                        "response_semantics": response_semantics,
                        "status": response_semantics,
                        "http_status": 200,
                        "response_headers": attempts[-1]["headers"],
                        "response_body_present": True,
                        "response_size_bytes": len(body),
                        "sha256": digest,
                        "response_sha256": digest,
                        "size_bytes": len(body),
                        "path": path.relative_to(self.root).as_posix(),
                        "response_path": path.relative_to(self.root).as_posix(),
                        "retrieved_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                        "request_url": url,
                        "request_params": params,
                        "request_key": request_key,
                        "attempts": attempts,
                        "logical_request_index": self.request_count,
                        "client_elapsed_seconds": time.monotonic() - self.started_at,
                        "cache_hit": False,
                    }
                    cache_path = self.cache_directory / f"{request_key}.json"
                    atomic_json(
                        cache_path,
                        {
                            "schema_name": "phase03_truth_request_cache",
                            "schema_version": 2,
                            "request_key": request_key,
                            "request_url": url,
                            "request_params": params,
                            "response_path": rec["path"],
                            "response_sha256": digest,
                            "response_size_bytes": len(body),
                            "response_semantics": response_semantics,
                            "response_status": 200,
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
            except TruthRequestError as error:
                if len(self.evidence) == request_evidence_start:
                    attempts.append(
                        {
                            "attempt": n,
                            "error": type(error).__name__,
                            "status": "transport_or_response_contract_failure",
                            "bytes": self.max_bytes,
                            "elapsed_seconds": time.monotonic() - t0,
                        }
                    )
                    self.evidence.append(
                        {
                            "request_url": url,
                            "request_params": params,
                            "request_key": request_key,
                            "attempts": attempts.copy(),
                            "status": str(error),
                        }
                    )
                raise
            except Exception as error:
                if len(self.evidence) == request_evidence_start:
                    attempts.append(
                        {
                            "attempt": n,
                            "error": type(error).__name__,
                            "status": "unclassified_transport_failure",
                            "bytes": self.max_bytes,
                            "elapsed_seconds": time.monotonic() - t0,
                        }
                    )
                    self.evidence.append(
                        {
                            "request_url": url,
                            "request_params": params,
                            "request_key": request_key,
                            "attempts": attempts.copy(),
                            "status": "unclassified_transport_failure",
                            "error": str(error)[:500],
                        }
                    )
                raise TruthRequestError("truth_unclassified_transport_failure") from error
        raise TruthRequestError("truth_retry_budget_exhausted")
