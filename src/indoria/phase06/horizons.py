from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from indoria.benchmark.truth import parse_horizons_ephemeris
from indoria.phase06.contracts import EvidenceStatus, EvidenceValue, ProvenanceError, SchemaError

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
RETRYABLE_HTTP = frozenset({408, 429})
MAX_ATTEMPTS = 2
MAX_RETRY_AFTER_SECONDS = 120.0
MIN_REQUEST_SPACING_SECONDS = 2.0


class ResponseState(StrEnum):
    COMPLETE = "complete"
    COMPLETE_EMPTY = "complete_empty"
    OVERFLOW = "overflow"
    TRUNCATED = "truncated"
    SERVICE_FAILURE = "service_failure"
    SCHEMA_DRIFT = "schema_drift"


@dataclass(frozen=True)
class HorizonsContract:
    object_number: int
    observer: str
    frame: str
    time_scale: str
    requested_times_utc: tuple[datetime, ...]

    def validate(self) -> None:
        if type(self.object_number) is not int or self.object_number <= 0:
            raise SchemaError("Horizons object number must be a positive integer")
        if self.observer != "I41@399" or self.frame != "ICRF" or self.time_scale != "UTC":
            raise ProvenanceError(
                "Horizons observer, frame, or time scale differs from the frozen contract"
            )
        if not self.requested_times_utc:
            raise SchemaError("Horizons contract needs at least one exact UTC instant")
        for value in self.requested_times_utc:
            if (
                not isinstance(value, datetime)
                or value.tzinfo is None
                or value.utcoffset() != UTC.utcoffset(value)
            ):
                raise SchemaError("Horizons requested times must be timezone-aware UTC instants")


def retry_delay_seconds(
    status: int | None, retry_after: str | None, *, attempt: int
) -> float | None:
    """Return a bounded retry delay, or None when policy requires stopping."""

    if type(attempt) is not int or attempt < 1 or attempt >= MAX_ATTEMPTS:
        return None
    if type(status) is not int or not (status in RETRYABLE_HTTP or 500 <= status <= 599):
        return None
    try:
        parsed = float(retry_after) if retry_after is not None else 0.0
    except (TypeError, ValueError):
        parsed = 0.0
    if not math.isfinite(parsed) or parsed < 0:
        parsed = 0.0
    delay = max(MIN_REQUEST_SPACING_SECONDS, parsed)
    return delay if delay <= MAX_RETRY_AFTER_SECONDS else None


def validate_horizons_response(
    body: bytes,
    evidence: dict[str, Any],
    contract: HorizonsContract,
    *,
    expected_request_sha256: str | None = None,
) -> EvidenceValue:
    """Validate retained raw bytes and parse ephemeris rows without a network call."""

    contract.validate()
    required = {
        "http_status",
        "request_sha256",
        "response_sha256",
        "response_size_bytes",
        "content_length",
        "media_type",
        "status",
        "observer",
        "frame",
        "time_scale",
        "attempts",
        "overflow",
        "truncated",
    }
    if not isinstance(evidence, dict) or set(evidence) != required:
        raise SchemaError("Horizons response evidence has unexpected fields")
    digest = hashlib.sha256(body).hexdigest()
    size = len(body)
    if (
        evidence["response_sha256"] != digest
        or type(evidence["response_size_bytes"]) is not int
        or evidence["response_size_bytes"] != size
        or evidence["media_type"] != "application/json"
        or not isinstance(evidence["request_sha256"], str)
        or len(evidence["request_sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in evidence["request_sha256"])
    ):
        raise ProvenanceError("Horizons response bytes do not match the retained manifest")
    if (
        expected_request_sha256 is not None
        and evidence["request_sha256"] != expected_request_sha256
    ):
        raise ProvenanceError("Horizons request digest differs from its sealed request")
    content_length = evidence["content_length"]
    if content_length is not None:
        try:
            if int(content_length) != size:
                return EvidenceValue(
                    EvidenceStatus.UNAVAILABLE,
                    reason="transport_truncated_content_length_mismatch",
                )
        except (TypeError, ValueError):
            return EvidenceValue(EvidenceStatus.UNAVAILABLE, reason="malformed_content_length")
    if evidence["observer"] != contract.observer:
        raise ProvenanceError("Horizons response observer mismatch")
    if evidence["frame"] != contract.frame:
        raise ProvenanceError("Horizons response coordinate-frame mismatch")
    if evidence["time_scale"] != contract.time_scale:
        raise ProvenanceError("Horizons response time-scale mismatch")
    attempts = evidence["attempts"]
    if (
        type(evidence["http_status"]) is not int
        or not isinstance(attempts, list)
        or not 1 <= len(attempts) <= MAX_ATTEMPTS
        or any(type(item) is not dict or type(item.get("status")) is not int for item in attempts)
        or attempts[-1].get("status") != evidence["http_status"]
    ):
        raise SchemaError("Horizons attempt ledger is malformed")
    if len(attempts) == 2 and not (
        attempts[0]["status"] in RETRYABLE_HTTP or 500 <= attempts[0]["status"] <= 599
    ):
        raise SchemaError("Horizons retry followed a non-retryable response")
    state = evidence["status"]
    if evidence["overflow"]:
        if state != ResponseState.OVERFLOW.value:
            raise SchemaError("Horizons overflow must have an explicit overflow status")
        return EvidenceValue(EvidenceStatus.UNAVAILABLE, reason="service_overflow")
    if evidence["truncated"]:
        if state != ResponseState.TRUNCATED.value:
            raise SchemaError("Horizons truncation must have an explicit truncated status")
        return EvidenceValue(EvidenceStatus.UNAVAILABLE, reason="transport_truncated")
    if state == ResponseState.SERVICE_FAILURE.value:
        return EvidenceValue(EvidenceStatus.UNAVAILABLE, reason="service_failure")
    if state == ResponseState.COMPLETE_EMPTY.value:
        raise SchemaError(
            "complete-empty Horizons ephemerides require a separately documented schema"
        )
    if state != ResponseState.COMPLETE.value or evidence["http_status"] != 200:
        raise ProvenanceError("Horizons response is not a complete successful result")
    try:
        rows = parse_horizons_ephemeris(
            body,
            expected_number=contract.object_number,
            requested_utc=list(contract.requested_times_utc),
        )
    except Exception as error:  # parser errors are an unavailable dependency, never an empty match
        raise SchemaError("Horizons response does not satisfy the pinned parser schema") from error
    if not rows:
        return EvidenceValue(EvidenceStatus.COMPLETE_EMPTY, reason="no_rows_for_exact_request")
    return EvidenceValue(EvidenceStatus.PRESENT, value=rows)


def exact_request_digest(url: str, ordered_parameters: list[list[str]]) -> str:
    if url != HORIZONS_URL or not isinstance(ordered_parameters, list):
        raise SchemaError("Horizons request does not use the frozen endpoint/parameter form")
    return hashlib.sha256(
        __import__("json")
        .dumps([url, ordered_parameters], separators=(",", ":"), ensure_ascii=False)
        .encode("utf-8")
    ).hexdigest()
