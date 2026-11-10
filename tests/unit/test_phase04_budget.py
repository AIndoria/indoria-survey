from __future__ import annotations

import pytest

from indoria.phase04.budget import (
    BudgetLedgerError,
    Phase04BudgetLedger,
    request_identity_sha256,
)
from indoria.provenance.storage import atomic_json


def _identity(label: str = "listing") -> str:
    return request_identity_sha256(
        method="GET",
        uri=f"https://example.invalid/{label}",
        headers={"User-Agent": "Indoria-Survey/0.1.0", "Accept": "text/html"},
    )


def _uri(label: str = "listing") -> str:
    return f"https://example.invalid/{label}"


def test_budget_request_reserves_before_io_then_settles_actual_usage(tmp_path):
    ledger = Phase04BudgetLedger(tmp_path / "budget.json")
    attempt = ledger.reserve_request(
        identity_sha256=_identity(),
        request_uri=_uri(),
        service="alert_archive",
        logical_counter="alert_requests",
        max_response_bytes=100,
        timeout_seconds=60,
    )
    reserved = ledger.snapshot()["counters"]
    assert reserved["alert_requests"] == 1
    assert reserved["source_bytes"] == 100
    assert reserved["active_seconds"] == 60
    settled = ledger.settle_request(
        attempt,
        response_status=200,
        response_bytes=13,
        response_sha256="a" * 64,
        elapsed_seconds=2.5,
        retryable=False,
    )
    assert settled["counters"]["source_bytes"] == 13
    assert settled["counters"]["active_seconds"] == 2.5
    assert settled["requests"][0]["attempts"][0]["response_sha256"] == "a" * 64
    with pytest.raises(BudgetLedgerError, match="nonretryable"):
        ledger.reserve_request(
            identity_sha256=_identity(),
            request_uri=_uri(),
            service="alert_archive",
            logical_counter="alert_requests",
            max_response_bytes=100,
        )


def test_retry_is_same_request_identity_and_does_not_double_count_logical_request(tmp_path):
    ledger = Phase04BudgetLedger(tmp_path / "budget.json")
    identity = _identity()
    first = ledger.reserve_request(
        identity_sha256=identity,
        request_uri=_uri(),
        service="alert_archive",
        logical_counter="alert_requests",
        max_response_bytes=100,
    )
    ledger.settle_request(
        first,
        response_status=503,
        response_bytes=10,
        response_sha256="b" * 64,
        elapsed_seconds=1.0,
        retryable=True,
    )
    second = ledger.reserve_request(
        identity_sha256=identity,
        request_uri=_uri(),
        service="alert_archive",
        logical_counter="alert_requests",
        max_response_bytes=100,
    )
    final = ledger.settle_request(
        second,
        response_status=206,
        response_bytes=5,
        response_sha256="c" * 64,
        elapsed_seconds=2.0,
        retryable=False,
    )
    assert final["counters"]["alert_requests"] == 1
    assert final["counters"]["source_bytes"] == 15
    assert final["requests"][0]["attempt_count"] == 2


def test_interrupted_attempt_keeps_full_reservation_and_retry_history(tmp_path):
    ledger = Phase04BudgetLedger(tmp_path / "budget.json")
    identity = _identity()
    attempt = ledger.reserve_request(
        identity_sha256=identity,
        request_uri=_uri(),
        service="alert_archive",
        logical_counter="alert_requests",
        max_response_bytes=100,
        timeout_seconds=30,
    )
    interrupted = ledger.reconcile_interrupted_attempts()
    assert interrupted["pending_attempts"] == []
    assert interrupted["counters"]["source_bytes"] == 100
    assert interrupted["counters"]["active_seconds"] == 30
    assert interrupted["requests"][0]["attempts"][0]["status"] == "interrupted_unknown_response"
    retry = ledger.reserve_request(
        identity_sha256=identity,
        request_uri=_uri(),
        service="alert_archive",
        logical_counter="alert_requests",
        max_response_bytes=100,
        timeout_seconds=30,
    )
    assert retry != attempt
    assert ledger.snapshot()["counters"]["alert_requests"] == 1


def test_logical_request_cap_blocks_before_request_reservation(tmp_path):
    path = tmp_path / "budget.json"
    atomic_json(
        path,
        {
            "schema_name": "phase04_campaign_budget_ledger",
            "schema_version": 1,
            "campaign_id": "phase04-v1",
            "counters": {"alert_requests": 48},
            "requests": [],
            "pending_attempts": [],
        },
    )
    ledger = Phase04BudgetLedger(path)
    with pytest.raises(BudgetLedgerError, match="budget_exceeded:alert_requests"):
        ledger.reserve_request(
            identity_sha256=_identity(),
            request_uri=_uri(),
            service="alert_archive",
            logical_counter="alert_requests",
            max_response_bytes=1,
        )


def test_native_product_identity_cap_blocks_before_request_reservation(tmp_path):
    path = tmp_path / "budget.json"
    atomic_json(
        path,
        {
            "schema_name": "phase04_campaign_budget_ledger",
            "schema_version": 1,
            "campaign_id": "phase04-v1",
            "counters": {"native_product_identities": 384},
            "requests": [],
            "pending_attempts": [],
        },
    )
    with pytest.raises(BudgetLedgerError, match="budget_exceeded:native_product_identities"):
        Phase04BudgetLedger(path).reserve_request(
            identity_sha256=_identity("native-product"),
            request_uri=_uri("native-product"),
            service="irsa_ztf_native_products",
            logical_counter="native_product_identities",
            max_response_bytes=10,
        )


def test_disk_artifact_accounting_is_hash_addressed_and_idempotent(tmp_path):
    ledger = Phase04BudgetLedger(tmp_path / "budget.json")
    evidence = [
        {"path": "data/a", "sha256": "a" * 64, "size_bytes": 12},
        {"path": "data/b", "sha256": "b" * 64, "size_bytes": 34},
    ]
    first = ledger.charge_disk_artifacts(
        event_id="truth-run-1",
        artifacts=evidence,
        reason="new immutable truth response cache and derived output",
    )
    assert first["counters"]["disk_bytes"] == 46
    assert first["disk_accounting_events"][0]["artifact_count"] == 2
    replay = ledger.charge_disk_artifacts(
        event_id="truth-run-1",
        artifacts=list(reversed(evidence)),
        reason="new immutable truth response cache and derived output",
    )
    assert replay["counters"]["disk_bytes"] == 46
    with pytest.raises(BudgetLedgerError, match="disk_accounting_event_identity_conflict"):
        ledger.charge_disk_artifacts(
            event_id="truth-run-1",
            artifacts=[{"path": "data/a", "sha256": "c" * 64, "size_bytes": 12}],
            reason="new immutable truth response cache and derived output",
        )


def test_disk_artifact_accounting_rejects_duplicate_paths(tmp_path):
    ledger = Phase04BudgetLedger(tmp_path / "budget.json")
    artifacts = [
        {"path": "data/a", "sha256": "a" * 64, "size_bytes": 12},
        {"path": "data/a", "sha256": "a" * 64, "size_bytes": 12},
    ]
    with pytest.raises(BudgetLedgerError, match="disk_accounting_artifact_path_duplicate"):
        ledger.charge_disk_artifacts(
            event_id="dup",
            artifacts=artifacts,
            reason="new artifact",
        )


def test_request_uri_with_legacy_incomplete_identity_cannot_be_repeated(tmp_path):
    path = tmp_path / "budget.json"
    atomic_json(
        path,
        {
            "schema_name": "phase04_campaign_budget_ledger",
            "schema_version": 1,
            "campaign_id": "phase04-v1",
            "counters": {"alert_requests": 1},
            "requests": [{"request_uri": _uri(), "identity_sha256": None}],
            "pending_attempts": [],
        },
    )
    with pytest.raises(BudgetLedgerError, match="historical_request_identity_incomplete"):
        Phase04BudgetLedger(path).reserve_request(
            identity_sha256=_identity(),
            request_uri=_uri(),
            service="alert_archive",
            logical_counter="alert_requests",
            max_response_bytes=1,
        )


def test_uncached_transport_error_reserves_full_response_allowance(tmp_path):
    ledger = Phase04BudgetLedger(tmp_path / "budget.json")
    attempt = ledger.reserve_request(
        identity_sha256=_identity(),
        request_uri=_uri(),
        service="alert_archive",
        logical_counter="alert_requests",
        max_response_bytes=100,
    )
    final = ledger.settle_request(
        attempt,
        response_status=None,
        response_bytes=None,
        response_sha256=None,
        elapsed_seconds=3.0,
        retryable=True,
    )
    assert final["counters"]["source_bytes"] == 100
    assert final["counters"]["active_seconds"] == 3.0
