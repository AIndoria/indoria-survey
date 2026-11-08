"""Serial, cached, endpoint-allowlisted HTTP for object-aware curation."""

from __future__ import annotations

import email.utils
import fcntl
import hashlib
import json
import math
import ssl
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse

import httpx

from indoria import __version__
from indoria.benchmark.config import BenchmarkConfig
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json, publish

SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
MOST_URL = "https://irsa.ipac.caltech.edu/cgi-bin/MOST/nph-most"
IBE_SEARCH_URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
RETRYABLE_ERROR_NAMES = {
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "RemoteProtocolError",
    "ReadError",
    "WriteError",
    "TimeoutException",
}
_ENDPOINTS = {
    "sbdb": ("ssd-api.jpl.nasa.gov", "/sbdb_query.api"),
    "horizons": ("ssd.jpl.nasa.gov", "/api/horizons.api"),
    "most": ("irsa.ipac.caltech.edu", "/cgi-bin/MOST/nph-most"),
    "ibe": ("irsa.ipac.caltech.edu", "/ibe/search/ztf/products/sci"),
}


class DiscoveryRequestError(RuntimeError):
    pass


def _tls_failure(error: BaseException) -> bool:
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        message = str(current).lower()
        if any(
            token in message for token in ("certificate verify failed", "tls handshake", "ssl:")
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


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


class CampaignBudget:
    """Crash-conservative, persisted single-campaign resource accounting."""

    def __init__(
        self,
        root: Path,
        config: BenchmarkConfig,
        *,
        ibe_tranche2_authorized: bool = False,
    ):
        self.root = root.resolve()
        self.config = config
        if ibe_tranche2_authorized and (
            config.raw["discovery"]["max_ibe_requests"] != 128
            or config.raw["selection"]["max_group_queries"] != 128
        ):
            raise DiscoveryRequestError("ibe_tranche2_requires_frozen_base_configuration")
        self.ibe_tranche2_authorized = ibe_tranche2_authorized
        self.path = self.root / "data/derived/phase03-object-aware-v1/campaign-budget.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.path.parent / "campaign.lock").open("a+b")
        try:
            fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock_file.close()
            raise DiscoveryRequestError("phase03_object_aware_campaign_busy") from error
        try:
            self._initialize_state(config)
        except BaseException:
            self._release_lock()
            raise

    def _initialize_state(self, config: BenchmarkConfig) -> None:
        self.interval = float(config.raw["truth"]["request_interval_seconds"])
        self.active_cap = float(config.raw["truth"]["active_seconds"])
        self.total_byte_cap = int(config.raw["discovery"]["max_total_response_bytes"])
        self.product_byte_cap = int(config.raw["acquisition"]["max_bytes"])
        if self.path.exists():
            if self.path.is_symlink():
                raise DiscoveryRequestError("campaign_budget_symlink_rejected")
            self.path.resolve(strict=True).relative_to(self.root)
            self.state = json.loads(self.path.read_text("utf-8"))
            self._validate_state()
        else:
            self.state = {
                "schema_name": "phase03_object_aware_campaign_budget",
                "schema_version": 1,
                "campaign_id": "phase03-object-aware-v1",
                "plan_sha256": config.raw["plan"]["sha256"],
                "config_sha256": config.sha256,
                "logical_requests": {
                    "sbdb": 0,
                    "most": 0,
                    "most_table": 0,
                    "ibe": 0,
                    "horizons": 0,
                },
                "attempts_charged": 0,
                "response_bytes_charged": 0,
                "active_seconds_charged": 0.0,
                "last_request_start_utc": None,
                "requests": {},
                "limitations": [],
                "active_run_started_utc": None,
                "archive_product_pairs": [],
                "archive_product_identities": [],
                "archive_product_attempts_charged": 0,
                "archive_product_bytes_charged": 0,
                "archive_product_in_flight_allowance": 0,
                "archive_product_in_flight_bytes": 0,
                "archive_product_in_flight_start_bytes": 0,
            }
            self.save()
        self._resume_orphaned_run()
        self.run_started = time.monotonic()
        self.state["active_run_started_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.save()

    def _release_lock(self) -> None:
        lock_file = getattr(self, "lock_file", None)
        if lock_file is not None and not lock_file.closed:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

    def _validate_state(self) -> None:
        expected = {
            "schema_name",
            "schema_version",
            "campaign_id",
            "plan_sha256",
            "config_sha256",
            "logical_requests",
            "attempts_charged",
            "response_bytes_charged",
            "active_seconds_charged",
            "last_request_start_utc",
            "requests",
            "limitations",
            "active_run_started_utc",
            "archive_product_pairs",
            "archive_product_identities",
            "archive_product_attempts_charged",
            "archive_product_bytes_charged",
            "archive_product_in_flight_allowance",
            "archive_product_in_flight_bytes",
            "archive_product_in_flight_start_bytes",
        }
        state = self.state
        if (
            not isinstance(state, dict)
            or set(state) != expected
            or state["schema_name"] != "phase03_object_aware_campaign_budget"
            or state["schema_version"] != 1
            or state["campaign_id"] != "phase03-object-aware-v1"
            or state["plan_sha256"] != self.config.raw["plan"]["sha256"]
            or state["config_sha256"] != self.config.sha256
            or not isinstance(state["logical_requests"], dict)
            or set(state["logical_requests"]) != {"sbdb", "most", "most_table", "ibe", "horizons"}
            or any(
                type(value) is not int or value < 0 for value in state["logical_requests"].values()
            )
            or type(state["attempts_charged"]) is not int
            or state["attempts_charged"] < 0
            or type(state["response_bytes_charged"]) is not int
            or state["response_bytes_charged"] < 0
            or type(state["active_seconds_charged"]) not in (int, float)
            or not math.isfinite(state["active_seconds_charged"])
            or state["active_seconds_charged"] < 0
            or not isinstance(state["requests"], dict)
            or not isinstance(state["limitations"], list)
            or not isinstance(state["archive_product_pairs"], list)
            or not isinstance(state["archive_product_identities"], list)
            or type(state["archive_product_attempts_charged"]) is not int
            or type(state["archive_product_bytes_charged"]) is not int
            or state["archive_product_attempts_charged"] < 0
            or state["archive_product_bytes_charged"] < 0
            or state["archive_product_bytes_charged"] > self.product_byte_cap
            or any(
                type(state[key]) is not int or state[key] < 0
                for key in (
                    "archive_product_in_flight_allowance",
                    "archive_product_in_flight_bytes",
                    "archive_product_in_flight_start_bytes",
                )
            )
        ):
            raise DiscoveryRequestError("campaign_budget_schema_invalid")

    def _resume_orphaned_run(self) -> None:
        started = self.state["active_run_started_utc"]
        if started is not None:
            try:
                dt = datetime.fromisoformat(started)
                interrupted_elapsed = max(
                    0.0, (datetime.now(UTC) - dt.astimezone(UTC)).total_seconds()
                )
            except (TypeError, ValueError):
                interrupted_elapsed = self.active_cap
            self.state["active_seconds_charged"] += interrupted_elapsed
            self.state["limitations"].append(
                {"code": "interrupted_run_active_time_charged", "seconds": interrupted_elapsed}
            )
        in_flight_product = int(self.state.get("archive_product_in_flight_allowance", 0))
        if in_flight_product:
            unknown_product_bytes = max(
                0,
                in_flight_product - int(self.state.get("archive_product_in_flight_bytes", 0)),
            )
            self.state["archive_product_bytes_charged"] += unknown_product_bytes
            self.state["limitations"].append(
                {
                    "code": "interrupted_archive_product_charged_to_allowance",
                    "bytes": unknown_product_bytes,
                }
            )
            self.state["archive_product_in_flight_allowance"] = 0
            self.state["archive_product_in_flight_bytes"] = 0
            self.state["archive_product_in_flight_start_bytes"] = self.state[
                "archive_product_bytes_charged"
            ]
        had_in_flight = False
        for key, record in self.state["requests"].items():
            if record.get("status") != "in_flight":
                continue
            had_in_flight = True
            attempt_start = int(record.get("attempt_bytes_start", record.get("bytes_observed", 0)))
            attempt_allowance = int(record.get("in_flight_byte_allowance", 0))
            unknown = max(
                0, attempt_allowance - (int(record.get("bytes_observed", 0)) - attempt_start)
            )
            self.state["response_bytes_charged"] += unknown
            record["bytes_observed"] = int(record.get("bytes_observed", 0)) + unknown
            record["status"] = "interrupted_unknown_consumption"
            record["failure_code"] = "interrupted_unknown_consumption"
            # The attempt was charged before dispatch. Unknown response bytes
            # are charged conservatively; no nonexistent retries are invented.
            self.state["limitations"].append(
                {
                    "code": "interrupted_request_charged_to_byte_allowance",
                    "request_key": key,
                    "bytes": unknown,
                }
            )
        self.state["active_run_started_utc"] = None
        if started is not None or had_in_flight:
            self.save()

    def save(self) -> None:
        atomic_json(self.path, self.state)

    def close(self) -> None:
        elapsed = max(0.0, time.monotonic() - self.run_started)
        self.state["active_seconds_charged"] += elapsed
        self.state["active_run_started_utc"] = None
        try:
            self.save()
        finally:
            self._release_lock()

    @property
    def active_remaining(self) -> float:
        return max(
            0.0,
            self.active_cap
            - float(self.state["active_seconds_charged"])
            - (time.monotonic() - self.run_started),
        )

    @property
    def bytes_remaining(self) -> int:
        return max(0, self.total_byte_cap - int(self.state["response_bytes_charged"]))

    def ensure_active(self) -> None:
        if self.active_remaining <= 0:
            raise DiscoveryRequestError("phase03_object_aware_active_time_exhausted")

    @property
    def archive_product_bytes_remaining(self) -> int:
        return max(0, self.product_byte_cap - int(self.state["archive_product_bytes_charged"]))

    def reserve_archive_product_identity(
        self, pair_key: str, product_key: str | None, *, max_pairs: int, max_products: int
    ) -> None:
        if pair_key not in self.state["archive_product_pairs"]:
            if len(self.state["archive_product_pairs"]) >= max_pairs:
                raise DiscoveryRequestError("phase03_unique_product_pair_cap")
            self.state["archive_product_pairs"].append(pair_key)
        if product_key is not None and product_key not in self.state["archive_product_identities"]:
            if len(self.state["archive_product_identities"]) >= max_products:
                raise DiscoveryRequestError("phase03_unique_product_identity_cap")
            self.state["archive_product_identities"].append(product_key)
        self.save()

    def begin_archive_product_attempt(self, response_limit: int) -> None:
        allowance = min(response_limit, self.archive_product_bytes_remaining)
        if allowance <= 0:
            raise DiscoveryRequestError("phase03_archive_product_byte_budget_exhausted")
        self.state["archive_product_attempts_charged"] += 1
        self.state["archive_product_in_flight_allowance"] = allowance
        self.state["archive_product_in_flight_bytes"] = 0
        self.state["archive_product_in_flight_start_bytes"] = self.state[
            "archive_product_bytes_charged"
        ]
        self.save()

    def add_archive_product_bytes(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise DiscoveryRequestError("campaign_archive_product_byte_counter_invalid")
        self.state["archive_product_bytes_charged"] += count
        self.state["archive_product_in_flight_bytes"] += count
        if (
            self.state["archive_product_bytes_charged"] > self.product_byte_cap
            or self.state["archive_product_in_flight_bytes"]
            > self.state["archive_product_in_flight_allowance"]
        ):
            self.save()
            raise DiscoveryRequestError("phase03_archive_product_byte_budget_exhausted")
        self.save()

    def finish_archive_product_attempt(self) -> None:
        self.state["archive_product_in_flight_allowance"] = 0
        self.state["archive_product_in_flight_bytes"] = 0
        self.state["archive_product_in_flight_start_bytes"] = self.state[
            "archive_product_bytes_charged"
        ]
        self.save()

    def request_record(self, key: str) -> dict | None:
        return self.state["requests"].get(key)

    def reserve(
        self, key: str, service: str, url: str, params: list[tuple[str, str]], max_body: int
    ) -> dict:
        existing = self.state["requests"].get(key)
        if existing is not None:
            return existing
        caps = {
            "sbdb": self.config.raw["object_pool"]["max_sbdb_requests"],
            "most": self.config.raw["discovery"]["max_most_requests"],
            "most_table": self.config.raw["discovery"]["max_most_table_retrievals"],
            "ibe": 384
            if self.ibe_tranche2_authorized
            else self.config.raw["discovery"]["max_ibe_requests"],
            "horizons": self.config.raw["truth"]["max_horizons_requests"],
        }
        if service not in caps:
            raise DiscoveryRequestError("campaign_service_not_allowlisted")
        if self.state["logical_requests"][service] >= caps[service]:
            raise DiscoveryRequestError(f"phase03_{service}_logical_request_cap")
        self.ensure_active()
        allowance = min(
            max_body * int(self.config.raw["truth"]["attempts_per_request"]), self.bytes_remaining
        )
        if allowance <= 0:
            raise DiscoveryRequestError("phase03_source_response_byte_budget_exhausted")
        record = {
            "service": service,
            "request_url": url,
            "request_params": [list(pair) for pair in params],
            "status": "in_flight",
            "byte_allowance": allowance,
            "bytes_observed": 0,
            "attempts_charged": 0,
            "attempts": [],
            "response_artifacts": [],
            "attempt_bytes_start": 0,
            "in_flight_byte_allowance": 0,
        }
        self.state["logical_requests"][service] += 1
        self.state["requests"][key] = record
        self.save()
        return record

    def add_bytes(self, record: dict, count: int) -> None:
        if type(count) is not int or count < 0:
            raise DiscoveryRequestError("campaign_byte_counter_invalid")
        record["bytes_observed"] += count
        self.state["response_bytes_charged"] += count
        attempt_bytes = record["bytes_observed"] - int(record.get("attempt_bytes_start", 0))
        if (
            record["bytes_observed"] > record["byte_allowance"]
            or attempt_bytes > int(record.get("in_flight_byte_allowance", record["byte_allowance"]))
            or self.state["response_bytes_charged"] > self.total_byte_cap
        ):
            self.save()
            raise DiscoveryRequestError("phase03_source_response_byte_budget_exhausted")
        self.save()

    async def wait_request_start(self) -> None:
        self.ensure_active()
        last = self.state["last_request_start_utc"]
        if last:
            try:
                previous = datetime.fromisoformat(last).astimezone(UTC)
            except (TypeError, ValueError) as error:
                raise DiscoveryRequestError("campaign_request_clock_state_invalid") from error
            delay = self.interval - max(0.0, (datetime.now(UTC) - previous).total_seconds())
            if delay > 0:
                if delay >= self.active_remaining:
                    raise DiscoveryRequestError("phase03_object_aware_deadline_before_request")
                import asyncio

                await asyncio.sleep(delay)
        self.mark_request_start()

    def wait_request_start_sync(self) -> None:
        self.ensure_active()
        last = self.state["last_request_start_utc"]
        if last:
            try:
                previous = datetime.fromisoformat(last).astimezone(UTC)
            except (TypeError, ValueError) as error:
                raise DiscoveryRequestError("campaign_request_clock_state_invalid") from error
            delay = self.interval - max(0.0, (datetime.now(UTC) - previous).total_seconds())
            if delay > 0:
                if delay >= self.active_remaining:
                    raise DiscoveryRequestError("phase03_object_aware_deadline_before_request")
                time.sleep(delay)
        self.mark_request_start()

    def mark_request_start(self) -> None:
        self.state["last_request_start_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.save()


class DiscoveryClient:
    """Small source client with request, row, byte, retry, and deadline bounds."""

    def __init__(
        self,
        root: Path,
        config: BenchmarkConfig,
        *,
        transport=None,
        budget: CampaignBudget | None = None,
        sleep=time.sleep,
        allow_network: bool = True,
    ):
        self.root = root.resolve()
        self.config = config
        self.budget = budget or CampaignBudget(self.root, config)
        self.sleep = sleep
        self.allow_network = allow_network
        self.responses = self.root / "data/derived/phase03-object-aware-v1/responses"
        self.responses.mkdir(parents=True, exist_ok=True)
        self.cache_root = self.root / "data/derived/phase03-object-aware-v1/cache"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(120, connect=10),
            transport=transport,
            headers={"Accept-Encoding": "identity"},
        )
        self.evidence: list[dict] = []

    def close(self) -> None:
        self.client.close()

    def _service(self, url: str, *, auxiliary: bool = False) -> str:
        parsed = urlparse(url)
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in (None, 443)
            or parsed.fragment
        ):
            raise DiscoveryRequestError("object_aware_url_rejected")
        if auxiliary:
            path = unquote(parsed.path).casefold()
            query_keys = {
                key.casefold() for key, _ in parse_qsl(parsed.query, keep_blank_values=True)
            }
            if (
                parsed.hostname != "irsa.ipac.caltech.edu"
                or not path.startswith("/workspace/")
                or "most" not in {part for part in path.split("/") if part}
                or "%2e" in path
                or ".." in path.split("/")
                or query_keys.intersection(
                    {"token", "auth", "key", "api_key", "password", "secret", "user"}
                )
            ):
                raise DiscoveryRequestError("most_auxiliary_url_rejected")
            return "most_table"
        for service, (host, path) in _ENDPOINTS.items():
            if parsed.hostname == host and parsed.path == path:
                return service
        raise DiscoveryRequestError("object_aware_endpoint_not_allowlisted")

    def _limit(self, service: str) -> tuple[int, float]:
        if service == "sbdb":
            return self.config.raw["object_pool"]["max_response_bytes"], 60.0
        if service in {"most", "most_table", "ibe"}:
            return self.config.raw["discovery"]["max_response_bytes"], 120.0 if service in {
                "most",
                "most_table",
            } else 60.0
        return self.config.raw["truth"]["max_response_bytes"], 60.0

    def get(
        self,
        url: str,
        params: list[tuple[str, str]] | None = None,
        *,
        auxiliary: bool = False,
    ) -> tuple[Path | None, dict]:
        params = list(params or [])
        service = self._service(url, auxiliary=auxiliary)
        max_body, timeout_seconds = self._limit(service)
        request_params = params
        key = hashlib.sha256(
            json.dumps([url, request_params], ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        cached = self.budget.request_record(key)
        cache_path = self.cache_root / f"{key}.json"
        if cached is not None and cached.get("status") == "success":
            return self._load_cache(key, cache_path, cached)
        if cached is not None:
            evidence = self._evidence(key, cached, status=cached.get("status", "consumed_failure"))
            self.evidence.append(evidence)
            failure = cached.get("failure_code") or "object_aware_request_identity_already_consumed"
            raise DiscoveryRequestError(str(failure))
        if not self.allow_network:
            raise DiscoveryRequestError("object_aware_offline_cache_miss")
        request = self.budget.reserve(key, service, url, request_params, max_body)
        if cache_path.exists():
            if not self._valid_cache_index(cache_path, key, url, request_params):
                raise DiscoveryRequestError("object_aware_cache_index_invalid")
            # A cache index without matching persisted campaign accounting is
            # evidence of lost budget state. Reusing it could reset request or
            # byte charges, while fetching again could refresh frozen history.
            raise DiscoveryRequestError("campaign_budget_missing_cached_request_state")
        headers = self._headers(service)
        request["request_headers"] = headers
        self.budget.save()
        attempts = request["attempts"]
        max_attempts = int(self.config.raw["truth"]["attempts_per_request"])
        for attempt_number in range(1, max_attempts + 1):
            started = time.monotonic()
            response_headers: dict[str, str] = {}
            status = None
            body = bytearray()
            temp = self.responses / f".{key}.{attempt_number}.part"
            try:
                self.budget.ensure_active()
                request["attempts_charged"] += 1
                self.budget.state["attempts_charged"] += 1
                request["attempt_bytes_start"] = request["bytes_observed"]
                request["in_flight_byte_allowance"] = min(
                    max_body,
                    request["byte_allowance"] - request["bytes_observed"],
                )
                self.budget.save()
                self.budget.wait_request_start_sync()
                with self.client.stream(
                    "GET",
                    url,
                    params=params or None,
                    headers=headers,
                    timeout=httpx.Timeout(timeout_seconds, connect=10),
                ) as response:
                    status = response.status_code
                    response_headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
                    if 300 <= status < 400:
                        raise DiscoveryRequestError("object_aware_redirect_rejected")
                    encoding = response.headers.get("content-encoding", "identity").lower()
                    if encoding not in ("identity", ""):
                        raise DiscoveryRequestError("object_aware_content_encoding_rejected")
                    declared = response.headers.get("content-length")
                    allowance_left = request["in_flight_byte_allowance"]
                    if declared is not None and int(declared) > allowance_left:
                        raise DiscoveryRequestError("object_aware_response_over_limit")
                    temp.parent.mkdir(parents=True, exist_ok=True)
                    with temp.open("wb") as stream:
                        chunk_size = max(1, min(64 * 1024, allowance_left))
                        for block in response.iter_bytes(chunk_size=chunk_size):
                            self.budget.add_bytes(request, len(block))
                            body.extend(block)
                            stream.write(block)
                        stream.flush()
                    if declared is not None and len(body) != int(declared):
                        raise DiscoveryRequestError("object_aware_truncated_response")
                    if declared is None and len(body) == allowance_left:
                        raise DiscoveryRequestError(
                            "object_aware_response_reaches_unknown_byte_limit"
                        )
                    request["in_flight_byte_allowance"] = 0
                    self.budget.save()
                    stream_digest = hashlib.sha256(body).hexdigest()
                    response_path = publish(temp, self.responses, stream_digest, "body")
                    artifact = {
                        "path": response_path.relative_to(self.root).as_posix(),
                        "sha256": stream_digest,
                        "size_bytes": len(body),
                        "kind": f"{service}_response",
                        "media_type": response.headers.get(
                            "content-type", "application/octet-stream"
                        ).split(";", 1)[0],
                    }
                    attempt = {
                        "attempt": attempt_number,
                        "status": status,
                        "bytes": len(body),
                        "elapsed_seconds": time.monotonic() - started,
                        "headers": response_headers,
                        "artifact": artifact,
                        "url": str(response.url),
                    }
                    attempts.append(attempt)
                    request["response_artifacts"].append(artifact)
                    if status in RETRYABLE_STATUS:
                        if attempt_number >= max_attempts:
                            request["status"] = "failed"
                            request["failure_code"] = "retry_budget_exhausted"
                            self.budget.save()
                            evidence = self._evidence(key, request, status="retry_budget_exhausted")
                            self.evidence.append(evidence)
                            raise DiscoveryRequestError("object_aware_retry_budget_exhausted")
                        retry_after = _retry_after(response.headers.get("retry-after"))
                        delay = max(
                            float(self.config.raw["truth"]["request_interval_seconds"]),
                            retry_after or 0,
                        )
                        if delay >= self.budget.active_remaining:
                            request["status"] = "failed"
                            request["failure_code"] = "deadline_before_retry"
                            self.budget.save()
                            evidence = self._evidence(key, request, status="deadline_before_retry")
                            self.evidence.append(evidence)
                            raise DiscoveryRequestError("phase03_object_aware_deadline_exceeded")
                        self.sleep(delay)
                        continue
                    if status != 200:
                        request["status"] = "failed"
                        request["failure_code"] = f"http_{status}"
                        request["response_status"] = status
                        self.budget.save()
                        evidence = self._evidence(key, request, status=f"http_{status}")
                        self.evidence.append(evidence)
                        raise DiscoveryRequestError(f"object_aware_http_{status}")
                    is_html = body.lstrip().lower().startswith((b"<!doctype html", b"<html"))
                    if not body or (is_html and service not in {"most", "most_table"}):
                        # MOST's strict parser must inspect HTML so it can accept
                        # complete tables or the one advertised metadata table.
                        # All other services fail closed on HTML payloads.
                        request["status"] = "failed"
                        request["failure_code"] = "html_or_empty_response"
                        request["response_status"] = status
                        self.budget.save()
                        evidence = self._evidence(key, request, status="html_or_empty_response")
                        self.evidence.append(evidence)
                        raise DiscoveryRequestError("object_aware_html_or_empty_response")
                    request["status"] = "success"
                    request["response_status"] = status
                    request["response_path"] = artifact["path"]
                    request["response_sha256"] = artifact["sha256"]
                    request["response_size_bytes"] = artifact["size_bytes"]
                    request["response_headers"] = response_headers
                    request["retrieved_at_utc"] = (
                        datetime.now(UTC).isoformat().replace("+00:00", "Z")
                    )
                    self.budget.save()
                    evidence = self._evidence(key, request, status="success")
                    self.evidence.append(evidence)
                    atomic_json(
                        cache_path,
                        {
                            "schema_name": "phase03_object_aware_request_cache",
                            "schema_version": 1,
                            "request_key": key,
                            "request_url": url,
                            "request_params": [list(pair) for pair in request_params],
                            "budget_record": request,
                        },
                    )
                    return response_path, evidence
            except DiscoveryRequestError as error:
                temp.unlink(missing_ok=True)
                if request["status"] == "in_flight":
                    request["attempts"].append(
                        {
                            "attempt": attempt_number,
                            "status": status,
                            "error": str(error),
                            "bytes": len(body),
                            "elapsed_seconds": time.monotonic() - started,
                            "headers": response_headers,
                        }
                    )
                    request["status"] = "failed"
                    request["failure_code"] = str(error)
                    self.budget.save()
                    self.evidence.append(self._evidence(key, request, status="failed"))
                raise
            except httpx.HTTPStatusError as error:
                request["attempts"].append(
                    {
                        "attempt": attempt_number,
                        "status": getattr(error.response, "status_code", None),
                        "bytes": len(body),
                        "error": "HTTPStatusError",
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
                temp.unlink(missing_ok=True)
                request["status"] = "failed"
                request["failure_code"] = "http_status_error"
                self.budget.save()
                raise DiscoveryRequestError("object_aware_http_status_error") from error
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.WriteError,
            ) as error:
                temp.unlink(missing_ok=True)
                request["attempts"].append(
                    {
                        "attempt": attempt_number,
                        "error": type(error).__name__,
                        "bytes": 0,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
                if _tls_failure(error):
                    request["status"] = "failed"
                    request["failure_code"] = "tls_validation_failure"
                    self.budget.save()
                    evidence = self._evidence(key, request, status="tls_validation_failure")
                    self.evidence.append(evidence)
                    raise DiscoveryRequestError("object_aware_tls_validation_failure") from error
                if attempt_number >= max_attempts:
                    request["status"] = "failed"
                    request["failure_code"] = "retry_budget_exhausted"
                    self.budget.save()
                    evidence = self._evidence(key, request, status="retry_budget_exhausted")
                    self.evidence.append(evidence)
                    raise DiscoveryRequestError("object_aware_retry_budget_exhausted") from error
                self.budget.ensure_active()
                delay = float(self.config.raw["truth"]["request_interval_seconds"])
                if delay >= self.budget.active_remaining:
                    request["status"] = "failed"
                    request["failure_code"] = "deadline_before_retry"
                    self.budget.save()
                    raise DiscoveryRequestError("phase03_object_aware_deadline_exceeded") from error
                self.sleep(delay)
        raise DiscoveryRequestError("object_aware_retry_budget_exhausted")

    def get_most_auxiliary(self, url: str) -> tuple[Path | None, dict]:
        return self.get(url, [], auxiliary=True)

    def _headers(self, service: str) -> dict[str, str]:
        if service in {"sbdb", "horizons"}:
            agent = f"Indoria-Survey/{__version__} (contact: {self.config.raw['truth']['jpl_user_agent_contact']})"
        else:
            agent = f"Indoria-Survey/{__version__} (Phase 03 public metadata)"
        return {"User-Agent": agent, "Accept-Encoding": "identity"}

    def _valid_cache_index(
        self, path: Path, key: str, url: str, params: list[tuple[str, str]]
    ) -> bool:
        if not path.exists():
            return False
        if path.is_symlink():
            raise DiscoveryRequestError("object_aware_cache_symlink_rejected")
        path.resolve(strict=True).relative_to(self.root)
        value = json.loads(path.read_text("utf-8"))
        return (
            isinstance(value, dict)
            and set(value)
            == {
                "schema_name",
                "schema_version",
                "request_key",
                "request_url",
                "request_params",
                "budget_record",
            }
            and value["schema_name"] == "phase03_object_aware_request_cache"
            and value["schema_version"] == 1
            and value["request_key"] == key
            and value["request_url"] == url
            and value["request_params"] == [list(pair) for pair in params]
            and isinstance(value["budget_record"], dict)
            and value["budget_record"].get("status") == "success"
        )

    def _load_cache(self, key: str, cache_path: Path, record: dict) -> tuple[Path | None, dict]:
        if not cache_path.is_file() or cache_path.is_symlink():
            raise DiscoveryRequestError("object_aware_cached_response_missing")
        saved = json.loads(cache_path.read_text("utf-8"))
        if saved.get("request_key") != key or saved.get("budget_record") != record:
            raise DiscoveryRequestError("object_aware_cache_record_mismatch")
        rel = record.get("response_path")
        response_path = self.root / rel
        if response_path.is_symlink():
            raise DiscoveryRequestError("object_aware_response_symlink_rejected")
        response_path = response_path.resolve(strict=True)
        response_path.relative_to(self.root)
        if sha256_file(response_path) != (
            record.get("response_sha256"),
            record.get("response_size_bytes"),
        ):
            raise DiscoveryRequestError("object_aware_cached_response_integrity_error")
        evidence = self._evidence(key, record, status="cache_hit")
        evidence["cache_hit"] = True
        self.evidence.append(evidence)
        return response_path, evidence

    def _evidence(self, key: str, request: dict, *, status: str) -> dict:
        return {
            "request_key": key,
            "service": request["service"],
            "request_url": request["request_url"],
            "request_params": request["request_params"],
            "request_headers": dict(request.get("request_headers", {})),
            "status": status,
            "response_status": request.get("response_status"),
            "response_path": request.get("response_path"),
            "response_sha256": request.get("response_sha256"),
            "response_size_bytes": request.get(
                "response_size_bytes", request.get("bytes_observed", 0)
            ),
            "response_headers": request.get("response_headers"),
            "retrieved_at_utc": request.get("retrieved_at_utc"),
            "attempts": list(request.get("attempts", [])),
            "response_artifacts": list(request.get("response_artifacts", [])),
            "logical_request_index": self.budget.state["logical_requests"][request["service"]],
            "total_logical_requests": sum(self.budget.state["logical_requests"].values()),
            "bytes_charged_total": self.budget.state["response_bytes_charged"],
            "cache_hit": False,
        }
