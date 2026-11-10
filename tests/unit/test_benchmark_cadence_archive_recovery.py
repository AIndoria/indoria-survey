from __future__ import annotations

import pytest

from indoria.benchmark.cadence_archive_recovery import (
    CORRECTED_ID,
    POSITION_33_ID,
    CadenceArchiveRecoveryError,
    _ExactHorizonsReuse,
    _reconcile_proposal_outcomes,
    _recovery_scope,
    _RetainedHorizonsOnly,
    _verify_observation_science_equivalence,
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
    # Queue positions 1–32 contain 31 identities. Position 33 is the 32nd
    # distinct preparation and positions 34–35 repeat earlier identities.
    first32 = ids[:31] + [ids[0]]
    assert len(first32) == 32 and len(set(first32)) == 31
    queue_ids = first32 + [POSITION_33_ID, ids[1], ids[2]]
    queue = {"queue_rows": [{"preparation_id": value} for value in queue_ids]}
    inventory = {"preparation_attempts": [_attempt(value) for value in dict.fromkeys(queue_ids)]}
    return inventory, queue


def test_recovery_scope_selects_first_32_distinct_preparations():
    inventory, queue = _scope_fixture()

    scope = _recovery_scope(None, inventory, queue)

    assert (
        len(scope["selected_queue_rows"]) == 35
    )  # candidate rows reuse, but do not add preparations
    assert len(scope["selected_preparation_ids"]) == 32
    assert len(scope["recoverable_preparation_ids"]) == 31
    assert scope["completed_preparation_id"] == CORRECTED_ID
    assert scope["newly_authorized_position_33"] == POSITION_33_ID
    assert [row["queue_position"] for row in scope["unauthorized_queue_rows"]] == [34, 35]
    assert all(row["shares_first32_preparation"] for row in scope["unauthorized_queue_rows"])
    assert scope["first_queue_positions"][-1] == 33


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

    with pytest.raises(
        CadenceArchiveRecoveryError, match="first32_distinct_preparation_count_mismatch"
    ):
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


def test_retained_horizons_only_reuses_exact_response_and_has_no_request_fallback(tmp_path):
    response = tmp_path / "response.txt"
    response.write_bytes(b"exact previously retained Horizons response")
    url = "https://ssd.jpl.nasa.gov/api/horizons.api"
    params = [("COMMAND", "789"), ("TIME_TYPE", "UT")]
    digest, size = sha256_file(response)
    client = _RetainedHorizonsOnly(
        tmp_path,
        {
            "operations": {
                "horizons/final/789": {
                    "service": "horizons",
                    "request_key": _request_key(url, params),
                    "status": "complete",
                    "request_evidence": {
                        "response_path": "response.txt",
                        "response_sha256": digest,
                        "response_size_bytes": size,
                    },
                }
            }
        },
    )

    path, evidence = client.get(url, params)

    assert path == response
    assert evidence["response_sha256"] == digest
    assert not hasattr(client, "request")


def test_offline_observation_equivalence_ignores_transport_only_changes():
    from indoria.benchmark.cadence_archive_recovery import (
        _observation_scientific_payload,
    )

    base = {
        "schema_name": "observation_set",
        "schema_version": 1,
        "plan_sha256": "a" * 64,
        "config_sha256": "b" * 64,
        "selection_config_sha256": "c" * 64,
        "status": "success",
        "temporal_selection": {"selected_identities": [["exposure-1"]]},
        "set_quality": {"registration_scatter_arcsec": 0.2},
        "exposures": [
            {
                "exposure_id": "exposure-1",
                "science": {
                    "sha256": "d" * 64,
                    "size_bytes": 100,
                    "request_evidence": {"cache_hit": False, "attempts": [1]},
                },
                "mask": {
                    "sha256": "e" * 64,
                    "size_bytes": 200,
                    "request_evidence": {"cache_hit": False, "attempts": [1]},
                },
            }
        ],
    }
    offline = {
        **base,
        "code_head": "f" * 40,
        "created_at_utc": "later wrapper time",
        "exposures": [
            {
                **base["exposures"][0],
                "science": {
                    **base["exposures"][0]["science"],
                    "request_evidence": {"cache_hit": True, "attempts": []},
                },
                "mask": {
                    **base["exposures"][0]["mask"],
                    "request_evidence": {"cache_hit": True, "attempts": []},
                },
            }
        ],
    }

    assert _verify_observation_science_equivalence(base, offline)
    assert _observation_scientific_payload(base) == _observation_scientific_payload(offline)
    changed = {**offline, "set_quality": {"registration_scatter_arcsec": 0.3}}
    with pytest.raises(CadenceArchiveRecoveryError, match="science_mismatch"):
        _verify_observation_science_equivalence(base, changed)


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
