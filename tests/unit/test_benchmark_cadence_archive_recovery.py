from __future__ import annotations

import pytest

from indoria.benchmark.cadence_archive_recovery import (
    CORRECTED_ID,
    CadenceArchiveRecoveryError,
    _ExactHorizonsReuse,
    _reconcile_proposal_outcomes,
    _recovery_scope,
)
from indoria.benchmark.cadence_execution import _request_key
from indoria.provenance.hashing import sha256_file


def _attempt(preparation_id: str) -> dict:
    if preparation_id == CORRECTED_ID:
        return {"preparation_id": preparation_id, "status": "preparation_failed"}
    return {
        "preparation_id": preparation_id,
        "status": "preparation_failed",
        "reason": "archive_request_failed:HTTPStatusError",
        "transfer_failures": [
            {
                "attempts": [
                    {"status": 503},
                    {"status": 503},
                    {"status": 503},
                ]
            }
        ],
    }


def _scope_fixture() -> tuple[dict, dict]:
    ids = [f"prep-{index}" for index in range(30)]
    ids.insert(5, CORRECTED_ID)
    # The first 32 queue entries contain 31 unique preparation IDs because
    # one candidate repeats an existing preparation. Queue row 33 is a new
    # historically failed preparation; rows 34–35 repeat earlier IDs.
    first32 = ids[:31] + [ids[0]]
    assert len(first32) == 32 and len(set(first32)) == 31
    queue_ids = first32 + ["prep-out-of-scope", ids[1], ids[2]]
    queue = {"queue_rows": [{"preparation_id": value} for value in queue_ids]}
    inventory = {"preparation_attempts": [_attempt(value) for value in dict.fromkeys(queue_ids)]}
    return inventory, queue


def test_recovery_scope_keeps_first_32_queue_rows_and_reports_row33_conflict():
    inventory, queue = _scope_fixture()

    scope = _recovery_scope(None, inventory, queue)

    assert len(scope["selected_queue_rows"]) == 32
    assert len(scope["selected_preparation_ids"]) == 31
    assert len(scope["recoverable_preparation_ids"]) == 30
    assert scope["completed_preparation_id"] == CORRECTED_ID
    assert scope["unresolved_out_of_scope_preparation"] == {
        "queue_position": 33,
        "preparation_id": "prep-out-of-scope",
        "historical_status": "preparation_failed",
        "historical_reason": "archive_request_failed:HTTPStatusError",
        "resolution": "not retried because queue positions 33–35 are explicitly unauthorized",
    }
    assert [row["queue_position"] for row in scope["unauthorized_queue_rows"]] == [33, 34, 35]
    assert scope["unauthorized_queue_rows"][1]["shares_first32_preparation"] is True


def test_recovery_scope_rejects_non_503_historical_row():
    inventory, queue = _scope_fixture()
    failed = next(
        row for row in inventory["preparation_attempts"] if row["preparation_id"] != CORRECTED_ID
    )
    failed["transfer_failures"][0]["attempts"][1]["status"] = 502

    with pytest.raises(CadenceArchiveRecoveryError, match="terminal_archive_failure"):
        _recovery_scope(None, inventory, queue)


def test_recovery_scope_rejects_selected_row_set_drift():
    inventory, queue = _scope_fixture()
    queue["queue_rows"][0]["preparation_id"] = "unmatched-selected-preparation"

    with pytest.raises(CadenceArchiveRecoveryError, match="first32_queue_unique_preparation_count"):
        _recovery_scope(None, inventory, queue)


def test_exact_horizons_reuse_reads_matching_retained_response_without_request(tmp_path):
    response = tmp_path / "response.txt"
    response.write_bytes(b"retained canonical Horizons response")
    url = "https://ssd.jpl.nasa.gov/api/horizons.api"
    params = [("COMMAND", "123"), ("TIME_TYPE", "UT")]
    digest, size = sha256_file(response)

    class Budget:
        def __init__(self):
            self.root = tmp_path
            self.state = {
                "operations": {
                    "horizons/preliminary": {
                        "service": "horizons",
                        "request_key": _request_key(url, params),
                        "status": "complete",
                        "request_evidence": {
                            "response_path": "response.txt",
                            "response_sha256": digest,
                            "response_size_bytes": size,
                        },
                    },
                }
            }

    class Budgeted:
        budget = Budget()

        def __init__(self):
            self.calls = 0

        def request(self, *_args):
            self.calls += 1
            raise AssertionError("exact retained request must be reused")

    budgeted = Budgeted()
    reuse = _ExactHorizonsReuse(budgeted)
    reuse.current_operation_id = "horizons-final/prep/object"

    path, evidence = reuse.get(url, params)

    assert path == response
    assert evidence["response_sha256"] == digest
    assert budgeted.calls == 0


def test_exact_horizons_reuse_rejects_symlinked_response(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"retained")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "linked.txt").symlink_to(outside)
    url = "https://ssd.jpl.nasa.gov/api/horizons.api"
    params = [("COMMAND", "456")]
    digest, size = sha256_file(outside)

    class Budget:
        def __init__(self):
            self.root = root
            self.state = {
                "operations": {
                    "prior": {
                        "service": "horizons",
                        "request_key": _request_key(url, params),
                        "status": "complete",
                        "request_evidence": {
                            "response_path": "linked.txt",
                            "response_sha256": digest,
                            "response_size_bytes": size,
                        },
                    }
                }
            }

    class Budgeted:
        budget = Budget()

        def request(self, *_args):
            raise AssertionError("symlinked response must fail before request")

    with pytest.raises(CadenceArchiveRecoveryError, match="symlink_rejected"):
        _ExactHorizonsReuse(Budgeted()).get(url, params)


def test_proposal_reconciliation_preserves_measured_truth_statuses():
    outcomes = _reconcile_proposal_outcomes(
        [
            {
                "proposal_outcomes": [
                    {
                        "queue_position": 1,
                        "preparation_id": "prep-1",
                        "object_number": 42,
                        "schedule_id": "schedule-1",
                        "status": "final_truth_measured",
                        "failure": None,
                    }
                ]
            }
        ],
        [
            {
                "original_queue_position": 1,
                "preparation_id": "prep-1",
                "object_number": 42,
                "schedule_id": "schedule-1",
            },
            {
                "original_queue_position": 2,
                "preparation_id": "prep-2",
                "object_number": 99,
                "schedule_id": "schedule-2",
            },
        ],
        {"prep-1": {"status": "prepared"}, "prep-2": {"status": "not_attempted_resource_cap"}},
    )

    assert [row["status"] for row in outcomes] == [
        "final_truth_measured",
        "not_attempted_resource_cap",
    ]
