"""Crash-conservative, append-only Phase 04 campaign budget accounting."""

from __future__ import annotations

import fcntl
import json
import math
import os
from contextlib import contextmanager
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indoria.phase04.corpus import BudgetCaps, CorpusError, canonical_sha256, validate_budget_ledger
from indoria.provenance.storage import atomic_json


class BudgetLedgerError(ValueError):
    """A Phase 04 request would exceed its frozen budget or cannot be reconciled."""


def request_identity_sha256(*, method: str, uri: str, headers: dict[str, str]) -> str:
    """Hash the normalized request contract without retaining credentials."""
    normalized_headers = {str(key).lower(): str(value) for key, value in headers.items()}
    return canonical_sha256(
        {
            "method": method.upper(),
            "uri": uri,
            "headers": dict(sorted(normalized_headers.items())),
        }
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class Phase04BudgetLedger:
    """Persist each request reservation before network I/O and settle afterward.

    Reservations charge the maximum possible response size and timeout before
    the request begins. A process crash leaves the full reservation charged;
    explicit reconciliation records the attempt as interrupted before a retry.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock_path = path.with_suffix(path.suffix + ".lock")

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {
            "schema_name": "phase04_campaign_budget_ledger",
            "schema_version": 1,
            "campaign_id": "phase04-v1",
            "counters": {},
            "requests": [],
            "pending_attempts": [],
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        try:
            value = json.loads(self.path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise BudgetLedgerError("budget_ledger_unreadable") from error
        if not isinstance(value, dict):
            raise BudgetLedgerError("budget_ledger_not_object")
        if value.get("schema_name") != "phase04_campaign_budget_ledger":
            raise BudgetLedgerError("budget_ledger_schema_invalid")
        if not isinstance(value.get("counters"), dict):
            raise BudgetLedgerError("budget_ledger_counters_invalid")
        if not isinstance(value.get("requests"), list):
            raise BudgetLedgerError("budget_ledger_requests_invalid")
        if not isinstance(value.get("pending_attempts", []), list):
            raise BudgetLedgerError("budget_ledger_pending_invalid")
        value.setdefault("pending_attempts", [])
        return value

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            return self._load()

    def reserve_request(
        self,
        *,
        identity_sha256: str,
        request_uri: str,
        service: str,
        logical_counter: str,
        max_response_bytes: int,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
    ) -> str:
        if len(identity_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in identity_sha256
        ):
            raise BudgetLedgerError("request_identity_digest_invalid")
        if not isinstance(request_uri, str) or not request_uri.startswith("https://"):
            raise BudgetLedgerError("request_uri_invalid")
        if type(max_response_bytes) is not int or max_response_bytes < 0:
            raise BudgetLedgerError("request_response_reservation_invalid")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise BudgetLedgerError("request_timeout_reservation_invalid")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise BudgetLedgerError("request_attempt_cap_invalid")
        with self._locked():
            state = self._load()
            if state["pending_attempts"]:
                raise BudgetLedgerError("unreconciled_request_attempt_exists")
            counters = state["counters"]
            row = next(
                (
                    item
                    for item in state["requests"]
                    if item.get("identity_sha256") == identity_sha256
                ),
                None,
            )
            if any(
                item.get("request_uri") == request_uri and item.get("identity_sha256") is None
                for item in state["requests"]
            ):
                raise BudgetLedgerError("historical_request_identity_incomplete")
            is_new_identity = row is None
            if is_new_identity:
                row = {
                    "identity_sha256": identity_sha256,
                    "request_uri": request_uri,
                    "service": service,
                    "logical_counter": logical_counter,
                    "attempt_count": 0,
                    "attempts": [],
                }
                state["requests"].append(row)
            elif (
                row.get("service") != service
                or row.get("logical_counter") != logical_counter
                or row.get("request_uri") != request_uri
            ):
                raise BudgetLedgerError("request_identity_reused_across_contracts")
            elif row.get("retryable") is not True:
                raise BudgetLedgerError("completed_or_nonretryable_request_identity_reuse")
            attempt_count = row.get("attempt_count")
            if type(attempt_count) is not int or attempt_count >= max_attempts:
                raise BudgetLedgerError("request_attempt_cap_exhausted")
            if logical_counter not in {field.name for field in fields(BudgetCaps)}:
                raise BudgetLedgerError("request_logical_counter_unknown")
            if is_new_identity:
                counters[logical_counter] = counters.get(logical_counter, 0) + 1
            counters["source_bytes"] = counters.get("source_bytes", 0) + max_response_bytes
            counters["active_seconds"] = counters.get("active_seconds", 0) + timeout_seconds
            counters["automated_wall_seconds"] = (
                counters.get("automated_wall_seconds", 0) + timeout_seconds
            )
            row["attempt_count"] += 1
            attempt_id = f"{identity_sha256}:{row['attempt_count']}"
            row["retryable"] = False
            reservation = {
                "attempt_id": attempt_id,
                "identity_sha256": identity_sha256,
                "reserved_response_bytes": max_response_bytes,
                "reserved_seconds": timeout_seconds,
                "started_at_utc": _utc_now(),
            }
            state["pending_attempts"].append(reservation)
            row["attempts"].append(
                {
                    **reservation,
                    "status": "reserved",
                }
            )
            try:
                validate_budget_ledger(state)
            except CorpusError as error:
                raise BudgetLedgerError(str(error)) from error
            atomic_json(self.path, state)
            return attempt_id

    def settle_request(
        self,
        attempt_id: str,
        *,
        response_status: int | None,
        response_bytes: int | None,
        response_sha256: str | None,
        elapsed_seconds: float,
        retryable: bool,
    ) -> dict[str, Any]:
        if response_bytes is not None and (type(response_bytes) is not int or response_bytes < 0):
            raise BudgetLedgerError("request_response_bytes_invalid")
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise BudgetLedgerError("request_elapsed_time_invalid")
        if response_sha256 is not None and (
            len(response_sha256) != 64
            or any(char not in "0123456789abcdef" for char in response_sha256)
        ):
            raise BudgetLedgerError("request_response_digest_invalid")
        with self._locked():
            state = self._load()
            reservation = next(
                (
                    item
                    for item in state["pending_attempts"]
                    if item.get("attempt_id") == attempt_id
                ),
                None,
            )
            if reservation is None:
                raise BudgetLedgerError("request_reservation_not_found")
            row = next(
                item
                for item in state["requests"]
                if item.get("identity_sha256") == reservation["identity_sha256"]
            )
            attempt = next(item for item in row["attempts"] if item.get("attempt_id") == attempt_id)
            counters = state["counters"]
            reserved_bytes = reservation["reserved_response_bytes"]
            reserved_seconds = reservation["reserved_seconds"]
            if response_bytes is not None and response_bytes <= reserved_bytes:
                counters["source_bytes"] -= reserved_bytes - response_bytes
            elif response_bytes is not None:
                counters["source_bytes"] += response_bytes - reserved_bytes
            actual_seconds = max(elapsed_seconds, 0.0)
            if actual_seconds <= reserved_seconds:
                counters["active_seconds"] -= reserved_seconds - actual_seconds
                counters["automated_wall_seconds"] -= reserved_seconds - actual_seconds
            else:
                extra = actual_seconds - reserved_seconds
                counters["active_seconds"] += extra
                counters["automated_wall_seconds"] += extra
            attempt.update(
                {
                    "status": "complete" if response_status is not None else "transport_error",
                    "http_status": response_status,
                    "response_bytes": response_bytes,
                    "response_sha256": response_sha256,
                    "elapsed_seconds": actual_seconds,
                    "settled_at_utc": _utc_now(),
                }
            )
            row["last_http_status"] = response_status
            row["retryable"] = bool(retryable)
            state["pending_attempts"].remove(reservation)
            over_response_cap = response_bytes is not None and response_bytes > reserved_bytes
            try:
                validate_budget_ledger(state)
            except CorpusError as error:
                atomic_json(self.path, state)
                raise BudgetLedgerError(str(error)) from error
            atomic_json(self.path, state)
            if over_response_cap:
                raise BudgetLedgerError("request_response_exceeded_reserved_size")
            return state

    def reconcile_interrupted_attempts(self) -> dict[str, Any]:
        """Keep full reservations charged and permit bounded exact retries."""
        with self._locked():
            state = self._load()
            now = _utc_now()
            for reservation in list(state["pending_attempts"]):
                row = next(
                    item
                    for item in state["requests"]
                    if item.get("identity_sha256") == reservation["identity_sha256"]
                )
                attempt = next(
                    item
                    for item in row["attempts"]
                    if item.get("attempt_id") == reservation["attempt_id"]
                )
                attempt.update(
                    {
                        "status": "interrupted_unknown_response",
                        "http_status": None,
                        "response_bytes": None,
                        "response_sha256": None,
                        "settled_at_utc": now,
                    }
                )
                row["retryable"] = True
            state["pending_attempts"] = []
            atomic_json(self.path, state)
            return state

    def charge_counters(self, delta: dict[str, int | float]) -> dict[str, Any]:
        with self._locked():
            state = self._load()
            counters = state["counters"]
            for key, value in delta.items():
                if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
                    raise BudgetLedgerError("budget_delta_invalid")
                counters[key] = counters.get(key, 0) + value
            try:
                validate_budget_ledger(state)
            except CorpusError as error:
                raise BudgetLedgerError(str(error)) from error
            atomic_json(self.path, state)
            return state

    def charge_disk_artifacts(
        self,
        *,
        event_id: str,
        artifacts: list[dict[str, Any]],
        reason: str,
    ) -> dict[str, Any]:
        """Charge newly retained artifact bytes once, with hash-addressed evidence.

        ``artifacts`` must describe only files created by the named event. A
        repeated call with identical evidence is idempotent; reusing an event
        ID for different bytes fails closed.
        """
        if not isinstance(event_id, str) or not event_id.strip():
            raise BudgetLedgerError("disk_accounting_event_id_invalid")
        if not isinstance(reason, str) or not reason.strip():
            raise BudgetLedgerError("disk_accounting_reason_invalid")
        if not isinstance(artifacts, list):
            raise BudgetLedgerError("disk_accounting_artifacts_invalid")
        normalized = []
        for item in artifacts:
            if not isinstance(item, dict):
                raise BudgetLedgerError("disk_accounting_artifact_invalid")
            path, digest, size = item.get("path"), item.get("sha256"), item.get("size_bytes")
            if (
                not isinstance(path, str)
                or not path
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or type(size) is not int
                or size < 0
            ):
                raise BudgetLedgerError("disk_accounting_artifact_invalid")
            normalized.append({"path": path, "sha256": digest, "size_bytes": size})
        if len({item["path"] for item in normalized}) != len(normalized):
            raise BudgetLedgerError("disk_accounting_artifact_path_duplicate")
        normalized.sort(key=lambda item: item["path"])
        evidence_sha256 = canonical_sha256(normalized)
        delta_bytes = sum(item["size_bytes"] for item in normalized)
        with self._locked():
            state = self._load()
            events = state.setdefault("disk_accounting_events", [])
            if not isinstance(events, list):
                raise BudgetLedgerError("disk_accounting_events_invalid")
            existing = next((row for row in events if row.get("event_id") == event_id), None)
            if existing is not None:
                if (
                    existing.get("artifacts_sha256") != evidence_sha256
                    or existing.get("delta_bytes") != delta_bytes
                    or existing.get("reason") != reason
                ):
                    raise BudgetLedgerError("disk_accounting_event_identity_conflict")
                return state
            previous_sha256 = canonical_sha256(state)
            state["counters"]["disk_bytes"] = state["counters"].get("disk_bytes", 0) + delta_bytes
            event = {
                "event_id": event_id,
                "reason": reason,
                "artifacts_sha256": evidence_sha256,
                "artifact_count": len(normalized),
                "delta_bytes": delta_bytes,
                "artifacts": normalized,
                "updated_at_utc": _utc_now(),
            }
            events.append(event)
            state.setdefault("revision_history", []).append(
                {
                    "previous_ledger_sha256": previous_sha256,
                    "reason": reason,
                    "delta": {"disk_bytes": delta_bytes},
                    "disk_accounting_event_id": event_id,
                    "artifacts_sha256": evidence_sha256,
                    "updated_at_utc": event["updated_at_utc"],
                }
            )
            try:
                validate_budget_ledger(state)
            except CorpusError as error:
                raise BudgetLedgerError(str(error)) from error
            atomic_json(self.path, state)
            return state
