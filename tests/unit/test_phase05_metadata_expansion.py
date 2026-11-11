from __future__ import annotations

import csv
import io
import json
import sqlite3

import pytest

from indoria.phase05.metadata_expansion import (
    METADATA_COLUMNS,
    RESPONSE_BODY_CAP,
    MetadataExpansionError,
    _calculated_budget_total,
    _iter_partition_csv,
    _load_or_create_ledger,
    _normalized_group_rows,
    _retry_after,
    build_request_queue,
    parse_partition_csv,
    seal_queue_commitment,
    validate_queue_commitment,
)


def _csv(rows: list[dict[str, str]]) -> bytes:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=METADATA_COLUMNS.split(","), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _row(**updates: str) -> dict[str, str]:
    row = {
        "pid": "531340084315",
        "filefracday": "20190201000001",
        "field": "700",
        "ccdid": "11",
        "qid": "4",
        "rcid": "43",
        "filtercode": "zr",
        "nid": "1234",
        "expid": "53134008",
        "imgtypecode": "o",
        "obsdate": "2019-02-01 00:01:00+00",
        "obsjd": "2458515.500694444",
        "exptime": "30.000",
        "infobits": "0",
    }
    row.update(updates)
    return row


def test_expansion_queue_is_fixed_48_partition_utc_calendar_and_reproducible():
    code = "a" * 40
    queue = build_request_queue(code_commit=code)
    again = build_request_queue(code_commit=code)

    assert queue == again
    assert len(queue["requests"]) == 48
    assert queue["source"]["start_jd_inclusive"] == 2458515.5
    assert queue["source"]["end_jd_exclusive"] == 2458880.5
    assert queue["requests"][0]["start_utc"] == "2019-02-01T00:00:00Z"
    assert queue["requests"][0]["end_utc_exclusive"] == "2019-02-08T00:00:00Z"
    assert queue["requests"][-1]["start_utc"] == "2020-01-23T00:00:00Z"
    assert queue["requests"][-1]["end_utc_exclusive"] == "2020-02-01T00:00:00Z"
    assert queue["requests"][0]["params"]["WHERE"] == (
        "filtercode='zr' AND obsjd>=2458515.500000000000 AND obsjd<2458522.500000000000"
    )
    assert "programid" not in str(queue).lower()
    assert queue["limits"]["logical_requests"] == 48
    assert queue["limits"]["attempts_per_request"] == 3


def test_queue_commitment_binds_exact_request_order_and_parameters():
    queue = build_request_queue(code_commit="b" * 40)
    commitment = seal_queue_commitment(queue)

    validate_queue_commitment(commitment, queue)
    tampered = {**commitment, "queue": list(reversed(commitment["queue"]))}
    with pytest.raises(MetadataExpansionError, match="commitment"):
        validate_queue_commitment(tampered, queue)


def test_partition_parser_accepts_metadata_rows_and_collapses_exact_duplicate():
    request = build_request_queue(code_commit="c" * 40)["requests"][0]

    rows, summary = parse_partition_csv(_csv([_row(), _row()]), request)

    assert len(rows) == 1
    assert summary == {"parsed_rows": 1, "duplicate_rows": 1, "complete_empty": False}
    assert rows[0]["field"] == "700"
    assert rows[0]["rcid"] == "43"
    assert rows[0]["nid"] == "1234"


def test_partition_parser_rejects_wrong_filter_time_and_conflicting_product_alias():
    request = build_request_queue(code_commit="d" * 40)["requests"][0]

    with pytest.raises(MetadataExpansionError, match="filter_or_image_type"):
        parse_partition_csv(_csv([_row(filtercode="zg")]), request)
    with pytest.raises(MetadataExpansionError, match="outside_half_open_range"):
        parse_partition_csv(_csv([_row(obsjd=str(request["end_jd_exclusive"]))]), request)
    with pytest.raises(MetadataExpansionError, match="conflicting_product_identity"):
        parse_partition_csv(_csv([_row(), _row(pid="531340084316")]), request)


def test_partition_parser_fails_closed_on_missing_required_column():
    request = build_request_queue(code_commit="e" * 40)["requests"][0]
    invalid = _csv([_row()]).replace(b",nid,", b",unused,")

    with pytest.raises(MetadataExpansionError, match="schema_contract_mismatch"):
        parse_partition_csv(invalid, request)


def test_streaming_partition_parser_yields_validated_rows_without_partition_list():
    request = build_request_queue(code_commit="9" * 40)["requests"][0]
    naive_utc_row = _row(obsdate="2019-02-01 00:01:00")
    stream = io.TextIOWrapper(io.BytesIO(_csv([naive_utc_row])), encoding="utf-8-sig", newline="")

    rows = list(_iter_partition_csv(stream, request))

    assert rows[0]["obsdate"] == naive_utc_row["obsdate"]
    assert rows[0]["filefracday"] == "20190201000001"


def test_retry_after_supports_seconds_and_http_dates_fail_closed():
    assert _retry_after("2.5") == 2.5
    assert _retry_after("invalid") is None
    assert _retry_after(None) is None


def test_normalized_sqlite_group_reader_uses_existing_columns_and_stable_order():
    database = sqlite3.connect(":memory:")
    database.execute(
        "CREATE TABLE products (product_key TEXT, utc_night TEXT, field_id INTEGER, "
        "expid INTEGER, obsjd REAL, ccdid INTEGER, qid INTEGER, row_json TEXT)"
    )
    database.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ('["late"]', "2019-02-01", 700, 2, 2458515.51, 11, 4, '{"expid":2}'),
            ('["early"]', "2019-02-01", 700, 1, 2458515.50, 11, 4, '{"expid":1}'),
        ],
    )

    rows = _normalized_group_rows(database, ("2019-02-01", 700))

    assert rows == [{"expid": 1}, {"expid": 2}]
    database.close()


def test_interrupted_attempt_carries_a_conservative_byte_charge_forward(tmp_path):
    queue = build_request_queue(code_commit="f" * 40)
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(
        json.dumps(
            {
                "schema_name": "phase05_metadata_expansion_execution_ledger",
                "campaign_id": "phase05-metadata-expansion-2019-zr-v1",
                "queue_sha256": queue["queue_sha256"],
                "code_commit": queue["code_commit"],
                "queue_commitment": {"sha256": "1" * 64},
                "logical_requests_started": 1,
                "request_attempts_started": 1,
                "response_bytes_charged": RESPONSE_BODY_CAP,
                "requests": [
                    {
                        "request_id": queue["requests"][0]["request_id"],
                        "status": "pending",
                        "attempts": [
                            {
                                "status": "in_progress_unknown",
                                "bytes_charged": 0,
                                "bytes_reserved": RESPONSE_BODY_CAP,
                            }
                        ],
                    }
                ],
                "status": "in_progress",
            }
        )
    )

    recovered = _load_or_create_ledger(ledger_path, queue, "queue.json", "1" * 64)

    attempt = recovered["requests"][0]["attempts"][0]
    assert attempt["status"] == "interrupted_unknown"
    assert attempt["bytes_charged"] == RESPONSE_BODY_CAP
    assert attempt["bytes_reserved"] == 0
    assert recovered["response_bytes_charged"] == RESPONSE_BODY_CAP


def test_in_progress_attempt_budget_reservation_can_transition_to_actual_bytes():
    ledger = {
        "response_bytes_charged": RESPONSE_BODY_CAP,
        "requests": [
            {
                "attempts": [
                    {
                        "status": "in_progress_unknown",
                        "bytes_charged": 0,
                        "bytes_reserved": RESPONSE_BODY_CAP,
                    }
                ]
            }
        ],
    }

    ledger["requests"][0]["attempts"][0].update(
        status="complete_response", bytes_charged=17, bytes_reserved=0
    )
    ledger["response_bytes_charged"] = _calculated_budget_total(ledger)

    assert ledger["response_bytes_charged"] == 17
