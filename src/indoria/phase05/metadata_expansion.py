"""Bounded, truth-blind Phase 05 metadata-domain expansion.

This module contains only the metadata census and deterministic roster gate.
It has no catalog, truth, image-product, or candidate-runner imports.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import email.utils
import hashlib
import io
import json
import math
import os
import sqlite3
import time
from collections import Counter
from datetime import UTC, date, datetime
from datetime import time as datetime_time
from pathlib import Path
from typing import Any

import httpx
from astropy.time import Time

from indoria.archive.http import ALLOWED_HOST, safe_url
from indoria.phase05.roster import (
    CAMPAIGN_ID,
    ROSTER_CAP,
    ROSTER_MINIMUM,
    SOURCE_FILTER,
    STRATUM_CAP,
    _build_exclusions,
    _canonical_json,
    _dense_segments,
    _group_rows,
    _metadata_rows,
    _product_identity,
    _select_candidates,
    _slots,
)
from indoria.provenance.hashing import sha256_file

PLAN_SHA256 = "1764fb852b6236a39c011c4ba51ad17f1a1f47d2e02adb429bd1eb2f6ea861fe"
PLAN_COMMIT = "ed37afcd60764e0e21a07fc0d6e3c11ccb7b7fb3"
CAMPAIGN_ID_EXPANSION = "phase05-metadata-expansion-2019-zr-v1"
SOURCE_URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
USER_AGENT = "Indoria-Survey/0.1.0 (contact: research@indoria.org)"
SOURCE_SCHEMA_PATH = Path("data/reference/phase03-cadence-first-ibe-schema.json")
SOURCE_SCHEMA_SHA256 = "f978ea61db36883441858d8403194896733f887b31241e2b307e72d8a8b0da83"
PREVIOUS_ROSTER_SHA256 = "7965200d6b4f12c5d946fea6d0b9e7f41a2c245e58ddef1fd8cddb8430eed119"
PREVIOUS_ROSTER_PATH = "reports/evidence/phase05/retained-metadata-roster-2026-11-10.json"
START_DATE = date(2019, 2, 1)
END_DATE = date(2020, 2, 1)
START_JD = 2458515.5
END_JD = 2458880.5
FILTER = "zr"
MAX_LOGICAL_REQUESTS = 48
MAX_ATTEMPTS = 3
ATTEMPT_TIMEOUT_SECONDS = 60
RESPONSE_BODY_CAP = 96 * 1024 * 1024
TOTAL_RESPONSE_CAP = 3 * 1024**3
REQUEST_INTERVAL_SECONDS = 1.0
METADATA_COLUMNS = (
    "pid,filefracday,field,ccdid,qid,rcid,filtercode,nid,expid,imgtypecode,"
    "obsdate,obsjd,exptime,infobits"
)
REQUIRED_COLUMNS = frozenset(METADATA_COLUMNS.split(","))
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_CAMPAIGN_DIR = Path("data/derived/phase05/metadata-expansion-v1")
DEFAULT_RAW_DIR = Path("data/raw/phase05-metadata-expansion-v1")
PREVIOUS_ROSTER_LOCAL_PATH = (
    DEFAULT_CAMPAIGN_DIR / "previous-retained-metadata-roster-2026-11-10.json"
)


class MetadataExpansionError(ValueError):
    """A source-contract, provenance, or deterministic roster error."""


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = (
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _jd(at: date) -> float:
    value = Time(datetime.combine(at, datetime_time.min, UTC), scale="utc").jd
    if not math.isfinite(value):
        raise MetadataExpansionError("invalid_utc_jd_boundary")
    return float(value)


def build_request_queue(*, code_commit: str) -> dict:
    """Return the immutable exact 48-partition queue; this performs no I/O."""
    if len(code_commit) != 40 or any(char not in "0123456789abcdef" for char in code_commit):
        raise MetadataExpansionError("invalid_code_commit_identity")
    requests = []
    current = START_DATE
    ordinal = 0
    while current < END_DATE:
        month_start = current
        if month_start.day != 1:
            raise MetadataExpansionError("calendar_partition_month_alignment_invalid")
        next_month = date(
            month_start.year + (month_start.month == 12), month_start.month % 12 + 1, 1
        )
        boundaries = (1, 8, 16, 23)
        for index, day_number in enumerate(boundaries):
            lower = date(month_start.year, month_start.month, day_number)
            upper = (
                date(month_start.year, month_start.month, boundaries[index + 1])
                if index + 1 < len(boundaries)
                else next_month
            )
            lower_jd = _jd(lower)
            upper_jd = _jd(upper)
            if index == 0 and lower == START_DATE and lower_jd != START_JD:
                raise MetadataExpansionError("reviewed_start_jd_mismatch")
            if upper == END_DATE and upper_jd != END_JD:
                raise MetadataExpansionError("reviewed_end_jd_mismatch")
            params = {
                "WHERE": f"filtercode='zr' AND obsjd>={lower_jd:.12f} AND obsjd<{upper_jd:.12f}",
                "COLUMNS": METADATA_COLUMNS,
                "ct": "csv",
            }
            request_identity = {
                "method": "GET",
                "url": SOURCE_URL,
                "params": params,
            }
            requests.append(
                {
                    "ordinal": ordinal,
                    "request_id": f"phase05-meta-2019zr-{ordinal:02d}",
                    "start_utc": lower.isoformat() + "T00:00:00Z",
                    "end_utc_exclusive": upper.isoformat() + "T00:00:00Z",
                    "start_jd": lower_jd,
                    "end_jd_exclusive": upper_jd,
                    "url": SOURCE_URL,
                    "params": params,
                    "request_identity_sha256": _canonical_sha(request_identity),
                }
            )
            ordinal += 1
        current = next_month
    if len(requests) != MAX_LOGICAL_REQUESTS:
        raise MetadataExpansionError("fixed_partition_count_mismatch")
    return {
        "schema_name": "phase05_metadata_expansion_request_queue",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID_EXPANSION,
        "phase05_campaign_id": CAMPAIGN_ID,
        "plan": {"path": "plans/PHASE-05-PLAN.md", "sha256": PLAN_SHA256, "commit": PLAN_COMMIT},
        "code_commit": code_commit,
        "source": {
            "url": SOURCE_URL,
            "host": ALLOWED_HOST,
            "table": "ztf.ztf_current_meta_sci",
            "filter": FILTER,
            "start_utc_inclusive": START_DATE.isoformat() + "T00:00:00Z",
            "end_utc_exclusive": END_DATE.isoformat() + "T00:00:00Z",
            "start_jd_inclusive": START_JD,
            "end_jd_exclusive": END_JD,
            "columns": list(METADATA_COLUMNS.split(",")),
            "program_id_constraint": None,
            "user_agent": USER_AGENT,
        },
        "limits": {
            "logical_requests": MAX_LOGICAL_REQUESTS,
            "attempts_per_request": MAX_ATTEMPTS,
            "timeout_seconds_per_attempt": ATTEMPT_TIMEOUT_SECONDS,
            "response_bytes_per_attempt": RESPONSE_BODY_CAP,
            "cumulative_response_bytes": TOTAL_RESPONSE_CAP,
            "serial": True,
            "minimum_seconds_between_attempts": REQUEST_INTERVAL_SECONDS,
            "retryable_http_statuses": sorted(RETRYABLE_STATUS),
            "retry_backoff_seconds": [1, 2],
            "retry_after_max_seconds_before_terminal": 30,
        },
        "requests": requests,
        "queue_sha256": _canonical_sha(requests),
        "status": "frozen_queue_ready_for_private_commitment",
    }


def validate_request_queue(queue: dict, *, code_commit: str | None = None) -> None:
    if (
        queue.get("schema_name") != "phase05_metadata_expansion_request_queue"
        or queue.get("campaign_id") != CAMPAIGN_ID_EXPANSION
        or queue.get("phase05_campaign_id") != CAMPAIGN_ID
        or queue.get("plan")
        != {"path": "plans/PHASE-05-PLAN.md", "sha256": PLAN_SHA256, "commit": PLAN_COMMIT}
        or len(queue.get("requests", [])) != MAX_LOGICAL_REQUESTS
        or queue.get("queue_sha256") != _canonical_sha(queue.get("requests"))
        or (code_commit is not None and queue.get("code_commit") != code_commit)
    ):
        raise MetadataExpansionError("request_queue_identity_invalid")
    expected = build_request_queue(code_commit=str(queue.get("code_commit", "")))
    if queue != expected:
        raise MetadataExpansionError("request_queue_not_exact_frozen_contract")


def make_queue_commitment(queue: dict) -> dict:
    validate_request_queue(queue)
    return {
        "schema_name": "phase05_metadata_expansion_queue_commitment",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID_EXPANSION,
        "plan": queue["plan"],
        "code_commit": queue["code_commit"],
        "queue_sha256": queue["queue_sha256"],
        "queue": queue["requests"],
        "source": queue["source"],
        "limits": queue["limits"],
        "previous_roster": {
            "path": PREVIOUS_ROSTER_PATH,
            "sha256": PREVIOUS_ROSTER_SHA256,
            "historical_only": True,
        },
        "preservation": {
            "previous_nine_window_roster_rewritten": False,
            "science_truth_or_products_requested_before_queue_commitment": False,
        },
        "commitment_payload_sha256": None,
    }


def seal_queue_commitment(queue: dict) -> dict:
    value = make_queue_commitment(queue)
    value["commitment_payload_sha256"] = _canonical_sha(
        {key: item for key, item in value.items() if key != "commitment_payload_sha256"}
    )
    return value


def validate_queue_commitment(commitment: dict, queue: dict) -> None:
    if commitment.get("schema_name") != "phase05_metadata_expansion_queue_commitment":
        raise MetadataExpansionError("queue_commitment_schema_invalid")
    if commitment.get("queue_sha256") != queue.get("queue_sha256"):
        raise MetadataExpansionError("queue_commitment_parent_mismatch")
    actual = _canonical_sha(
        {key: item for key, item in commitment.items() if key != "commitment_payload_sha256"}
    )
    if actual != commitment.get("commitment_payload_sha256"):
        raise MetadataExpansionError("queue_commitment_digest_mismatch")
    if commitment != seal_queue_commitment(queue):
        raise MetadataExpansionError("queue_commitment_content_mismatch")


def _parse_obsdate(value: str) -> datetime:
    raw = value.strip().replace("Z", "+00:00")
    result = datetime.fromisoformat(raw)
    if result.tzinfo is None:
        # IRSA's obsdate is UTC by contract even when CSV serialization omits
        # an explicit offset; preserve the established Phase 03 interpretation.
        result = result.replace(tzinfo=UTC)
    return result.astimezone(UTC)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        try:
            retry_time = email.utils.parsedate_to_datetime(value)
            if retry_time.tzinfo is None:
                retry_time = retry_time.replace(tzinfo=UTC)
            return max(
                0.0,
                (retry_time.astimezone(UTC) - datetime.now(UTC)).total_seconds(),
            )
        except (TypeError, ValueError, OverflowError):
            return None


def parse_partition_csv(body: bytes, request: dict) -> tuple[list[dict], dict]:
    """Strictly parse one complete response and enforce its half-open bounds."""
    if not body:
        return [], {"parsed_rows": 0, "duplicate_rows": 0, "complete_empty": True}
    try:
        text = body.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        headers = [str(item or "").strip().lower() for item in (reader.fieldnames or [])]
        if len(headers) != len(set(headers)) or set(headers) != REQUIRED_COLUMNS:
            raise MetadataExpansionError("metadata_partition_schema_contract_mismatch")
        rows: list[dict] = []
        by_identity: dict[tuple[str, int, int, int, str], dict] = {}
        duplicates = 0
        lower = float(request["start_jd"])
        upper = float(request["end_jd_exclusive"])
        lower_utc = datetime.fromisoformat(request["start_utc"])
        upper_utc = datetime.fromisoformat(request["end_utc_exclusive"])
        for source_row in reader:
            if None in source_row:
                raise MetadataExpansionError("metadata_partition_row_width_mismatch")
            row = {
                str(key).strip().lower(): str(value or "").strip()
                for key, value in source_row.items()
                if key is not None
            }
            if any(not row.get(name) for name in REQUIRED_COLUMNS):
                raise MetadataExpansionError("metadata_partition_null_required_field")
            if row["filtercode"] != FILTER or row["imgtypecode"] != "o":
                raise MetadataExpansionError("metadata_partition_filter_or_image_type_mismatch")
            for name in ("pid", "field", "ccdid", "qid", "rcid", "nid", "expid", "infobits"):
                if not row[name].isdecimal():
                    raise MetadataExpansionError(f"metadata_partition_invalid_integer:{name}")
            if len(row["filefracday"]) != 14 or not row["filefracday"].isdecimal():
                raise MetadataExpansionError("metadata_partition_invalid_filefracday")
            obsjd = float(row["obsjd"])
            exptime = float(row["exptime"])
            if not math.isfinite(obsjd) or not math.isfinite(exptime) or exptime <= 0:
                raise MetadataExpansionError("metadata_partition_invalid_numeric_time")
            if obsjd < lower or obsjd >= upper:
                raise MetadataExpansionError("metadata_partition_obsjd_outside_half_open_range")
            obsdate = _parse_obsdate(row["obsdate"])
            if obsdate < lower_utc or obsdate >= upper_utc:
                raise MetadataExpansionError("metadata_partition_obsdate_outside_half_open_range")
            if row["filefracday"][:8] != obsdate.strftime("%Y%m%d"):
                raise MetadataExpansionError("metadata_partition_filefracday_date_mismatch")
            field_id = int(row["field"])
            ccdid = int(row["ccdid"])
            qid = int(row["qid"])
            if field_id <= 0 or not 1 <= ccdid <= 16 or not 1 <= qid <= 4:
                raise MetadataExpansionError("metadata_partition_detector_identity_invalid")
            identity = (row["filefracday"], field_id, ccdid, qid, row["filtercode"])
            prior = by_identity.get(identity)
            if prior is not None:
                if prior != row:
                    raise MetadataExpansionError("metadata_partition_conflicting_product_identity")
                duplicates += 1
                continue
            by_identity[identity] = row
            rows.append(row)
    except (UnicodeError, csv.Error, ValueError, TypeError) as error:
        if isinstance(error, MetadataExpansionError):
            raise
        raise MetadataExpansionError("metadata_partition_csv_invalid") from error
    rows.sort(
        key=lambda item: (
            float(item["obsjd"]),
            int(item["field"]),
            int(item["expid"]),
            int(item["ccdid"]),
            int(item["qid"]),
        )
    )
    return rows, {"parsed_rows": len(rows), "duplicate_rows": duplicates, "complete_empty": False}


def _iter_partition_csv(stream, request: dict):
    """Yield validated rows without retaining a partition-sized Python list."""
    reader = csv.DictReader(stream)
    headers = [str(item or "").strip().lower() for item in (reader.fieldnames or [])]
    if len(headers) != len(set(headers)) or set(headers) != REQUIRED_COLUMNS:
        raise MetadataExpansionError("metadata_partition_schema_contract_mismatch")
    lower = float(request["start_jd"])
    upper = float(request["end_jd_exclusive"])
    lower_utc = datetime.fromisoformat(request["start_utc"])
    upper_utc = datetime.fromisoformat(request["end_utc_exclusive"])
    try:
        for source_row in reader:
            if None in source_row:
                raise MetadataExpansionError("metadata_partition_row_width_mismatch")
            row = {
                str(key).strip().lower(): str(value or "").strip()
                for key, value in source_row.items()
                if key is not None
            }
            if any(not row.get(name) for name in REQUIRED_COLUMNS):
                raise MetadataExpansionError("metadata_partition_null_required_field")
            if row["filtercode"] != FILTER or row["imgtypecode"] != "o":
                raise MetadataExpansionError("metadata_partition_filter_or_image_type_mismatch")
            for name in ("pid", "field", "ccdid", "qid", "rcid", "nid", "expid", "infobits"):
                if not row[name].isdecimal():
                    raise MetadataExpansionError(f"metadata_partition_invalid_integer:{name}")
            if len(row["filefracday"]) != 14 or not row["filefracday"].isdecimal():
                raise MetadataExpansionError("metadata_partition_invalid_filefracday")
            obsjd = float(row["obsjd"])
            exptime = float(row["exptime"])
            if not math.isfinite(obsjd) or not math.isfinite(exptime) or exptime <= 0:
                raise MetadataExpansionError("metadata_partition_invalid_numeric_time")
            if obsjd < lower or obsjd >= upper:
                raise MetadataExpansionError("metadata_partition_obsjd_outside_half_open_range")
            obsdate = _parse_obsdate(row["obsdate"])
            if obsdate < lower_utc or obsdate >= upper_utc:
                raise MetadataExpansionError("metadata_partition_obsdate_outside_half_open_range")
            if row["filefracday"][:8] != obsdate.strftime("%Y%m%d"):
                raise MetadataExpansionError("metadata_partition_filefracday_date_mismatch")
            field_id = int(row["field"])
            ccdid = int(row["ccdid"])
            qid = int(row["qid"])
            if field_id <= 0 or not 1 <= ccdid <= 16 or not 1 <= qid <= 4:
                raise MetadataExpansionError("metadata_partition_detector_identity_invalid")
            yield row
    except (UnicodeError, csv.Error, ValueError, TypeError) as error:
        if isinstance(error, MetadataExpansionError):
            raise
        raise MetadataExpansionError("metadata_partition_csv_invalid") from error


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MetadataExpansionError(f"record_unreadable:{path}") from error
    if not isinstance(value, dict):
        raise MetadataExpansionError(f"record_not_object:{path}")
    return value


def _relative_workspace_path(root: Path, value: Path) -> Path:
    candidate = value if value.is_absolute() else root / value
    resolved = candidate.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def _atomic_bytes(path: Path, value: bytes) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return hashlib.sha256(value).hexdigest(), len(value)


def _initial_ledger(queue: dict, queue_commitment_path: str, commitment_sha256: str) -> dict:
    return {
        "schema_name": "phase05_metadata_expansion_execution_ledger",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID_EXPANSION,
        "plan": queue["plan"],
        "code_commit": queue["code_commit"],
        "queue_sha256": queue["queue_sha256"],
        "queue_commitment": {
            "path": queue_commitment_path,
            "sha256": commitment_sha256,
        },
        "request_attempts_started": 0,
        "logical_requests_started": 0,
        "response_bytes_charged": 0,
        "requests": [],
        "status": "in_progress",
    }


def _load_or_create_ledger(
    path: Path,
    queue: dict,
    queue_commitment_path: str,
    commitment_sha256: str,
) -> dict:
    if not path.exists():
        return _initial_ledger(queue, queue_commitment_path, commitment_sha256)
    ledger = _read_json(path)
    if (
        ledger.get("schema_name") != "phase05_metadata_expansion_execution_ledger"
        or ledger.get("campaign_id") != CAMPAIGN_ID_EXPANSION
        or ledger.get("queue_sha256") != queue["queue_sha256"]
        or ledger.get("code_commit") != queue["code_commit"]
        or ledger.get("queue_commitment", {}).get("sha256") != commitment_sha256
        or ledger.get("logical_requests_started", 0) > MAX_LOGICAL_REQUESTS
        or ledger.get("request_attempts_started", 0) > MAX_LOGICAL_REQUESTS * MAX_ATTEMPTS
        or ledger.get("response_bytes_charged", 0) > TOTAL_RESPONSE_CAP
    ):
        raise MetadataExpansionError("cumulative_metadata_ledger_identity_or_cap_mismatch")
    for request in ledger.get("requests", []):
        for attempt in request.get("attempts", []):
            if attempt.get("status") == "in_progress_unknown":
                attempt["status"] = "interrupted_unknown"
                attempt["bytes_charged"] = RESPONSE_BODY_CAP
                attempt["bytes_reserved"] = 0
                attempt["error"] = "interrupted_before_attempt_evidence_was_sealed"
        if request.get("status") == "pending":
            request["status"] = "in_progress"
    ledger["response_bytes_charged"] = _budget_total(ledger)
    if ledger["response_bytes_charged"] > TOTAL_RESPONSE_CAP:
        raise MetadataExpansionError("interrupted_request_reservation_exceeds_campaign_cap")
    return ledger


def _budget_total(ledger: dict) -> int:
    total = _calculated_budget_total(ledger)
    if total != int(ledger.get("response_bytes_charged", -1)):
        raise MetadataExpansionError("metadata_ledger_bytes_do_not_reconcile")
    return total


def _calculated_budget_total(ledger: dict) -> int:
    total = sum(
        int(attempt.get("bytes_charged", 0))
        + (
            int(attempt.get("bytes_reserved", 0))
            if attempt.get("status") == "in_progress_unknown"
            else 0
        )
        for request in ledger["requests"]
        for attempt in request.get("attempts", [])
    )
    return total


def _write_response_evidence(
    root: Path,
    response_root: Path,
    request_id: str,
    attempt_number: int,
    body: bytes,
) -> dict:
    rel = response_root / request_id / f"attempt-{attempt_number:02d}.body"
    resolved = _relative_workspace_path(root, rel)
    digest, size = _atomic_bytes(resolved, body)
    return {"path": resolved.relative_to(root).as_posix(), "sha256": digest, "size_bytes": size}


async def _fetch_one_attempt(
    url: str,
    params: dict[str, str],
    *,
    allowance: int,
    transport=None,
) -> tuple[bytes, int | None, dict[str, str], bool, str | None]:
    """Fetch one response body under a strict end-to-end deadline and byte cap."""
    body = bytearray()
    status = None
    headers: dict[str, str] = {}
    truncated = False
    error = None
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(ATTEMPT_TIMEOUT_SECONDS),
        follow_redirects=False,
        trust_env=False,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        transport=transport,
    ) as client:
        try:
            async with asyncio.timeout(ATTEMPT_TIMEOUT_SECONDS):
                async with client.stream("GET", url, params=params) as response:
                    status = response.status_code
                    headers = {
                        name.lower(): value
                        for name, value in response.headers.items()
                        if name.lower()
                        in {
                            "content-type",
                            "content-length",
                            "content-encoding",
                            "etag",
                            "last-modified",
                            "retry-after",
                        }
                    }
                    declared = response.headers.get("content-length")
                    declared_size = None
                    if declared is not None:
                        try:
                            declared_size = int(declared)
                            if declared_size < 0:
                                raise ValueError
                        except ValueError:
                            error = "invalid_content_length_header"
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        error = "unexpected_content_encoding"
                    elif declared_size is not None and declared_size > allowance:
                        truncated = True
                        error = "response_body_limit_exceeded_by_content_length"
                    elif not truncated and error is None:
                        async for block in response.aiter_raw(chunk_size=min(65536, allowance)):
                            if len(body) + len(block) > allowance:
                                truncated = True
                                error = "response_body_limit_exceeded_during_stream"
                                break
                            body.extend(block)
                    if not truncated and declared_size is not None and len(body) != declared_size:
                        error = "response_content_length_mismatch"
                    if not truncated and error is None and status not in (200, 204):
                        error = f"http_status_{status}"
        except (httpx.TimeoutException, httpx.TransportError, OSError, TimeoutError) as exc:
            error = f"{type(exc).__name__}:{exc}"
    return bytes(body), status, headers, truncated, error


def acquire_metadata(
    root: Path,
    *,
    queue_path: Path,
    queue_commitment_path: Path,
    expected_queue_commit: str,
    expected_queue_commitment_sha256: str,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    transport=None,
    sleep=time.sleep,
) -> dict:
    """Acquire only the immutable queue after a committed private queue proof."""
    root = root.resolve()
    queue = _read_json(_relative_workspace_path(root, queue_path))
    validate_request_queue(queue)
    commitment_path = _relative_workspace_path(root, queue_commitment_path)
    commitment_bytes = commitment_path.read_bytes()
    commitment_sha, _ = sha256_file(commitment_path)
    if commitment_sha != expected_queue_commitment_sha256:
        raise MetadataExpansionError("private_queue_commitment_file_hash_mismatch")
    commitment = json.loads(commitment_bytes)
    validate_queue_commitment(commitment, queue)
    if not expected_queue_commit or len(expected_queue_commit) != 40:
        raise MetadataExpansionError("private_queue_commit_identity_required")
    if queue.get("code_commit") != _git_head(root):
        raise MetadataExpansionError("current_code_head_not_queue_authorized")
    ledger_path = _relative_workspace_path(root, campaign_dir / "execution-ledger.json")
    committed_corpus_path = _relative_workspace_path(
        root, campaign_dir / "source-corpus-commitment.json"
    )
    if committed_corpus_path.exists():
        raise MetadataExpansionError("source_corpus_is_sealed_no_more_requests_allowed")
    response_root = raw_dir / "responses"
    response_root_abs = _relative_workspace_path(root, response_root)
    ledger = _load_or_create_ledger(
        ledger_path,
        queue,
        commitment_path.relative_to(root).as_posix(),
        commitment_sha,
    )
    ledger["remote_queue_commit"] = expected_queue_commit
    _atomic_json(ledger_path, ledger)
    if ledger["status"] == "complete":
        return ledger

    prior_attempt_starts = [
        str(attempt["started_at_utc"])
        for request in ledger["requests"]
        for attempt in request.get("attempts", [])
        if attempt.get("started_at_utc")
    ]
    last_started_utc = max(prior_attempt_starts) if prior_attempt_starts else None
    for queued in queue["requests"]:
        existing = next(
            (item for item in ledger["requests"] if item["request_id"] == queued["request_id"]),
            None,
        )
        if existing and existing["status"] in {
            "complete_http_200",
            "complete_http_204_empty",
            "unavailable_after_attempts",
            "unavailable_oversized",
            "unavailable_response_budget",
            "unavailable_http_status",
        }:
            continue
        if existing is None and int(ledger["logical_requests_started"]) >= MAX_LOGICAL_REQUESTS:
            break
        remaining_campaign_bytes = TOTAL_RESPONSE_CAP - _budget_total(ledger)
        if remaining_campaign_bytes <= 0:
            ledger["status"] = "stopped_cumulative_byte_cap"
            if existing is not None and not existing.get("attempts"):
                existing["status"] = "unavailable_response_budget"
            break
        if existing is None:
            existing = {
                "ordinal": queued["ordinal"],
                "request_id": queued["request_id"],
                "request_identity_sha256": queued["request_identity_sha256"],
                "url": queued["url"],
                "params": queued["params"],
                "attempts": [],
                "status": "pending",
            }
            ledger["requests"].append(existing)
            ledger["requests"].sort(key=lambda item: item["ordinal"])
            _atomic_json(ledger_path, ledger)
        while len(existing["attempts"]) < MAX_ATTEMPTS:
            allowance = min(RESPONSE_BODY_CAP, TOTAL_RESPONSE_CAP - _budget_total(ledger))
            if allowance <= 0:
                existing["status"] = "unavailable_response_budget"
                ledger["status"] = "stopped_cumulative_byte_cap"
                _atomic_json(ledger_path, ledger)
                break
            if last_started_utc is not None:
                previous_start = datetime.fromisoformat(last_started_utc)
                wait = (
                    REQUEST_INTERVAL_SECONDS - (datetime.now(UTC) - previous_start).total_seconds()
                )
                if existing["attempts"]:
                    previous_attempt = existing["attempts"][-1]
                    prior_delay = float(
                        previous_attempt.get("retry_delay_seconds") or REQUEST_INTERVAL_SECONDS
                    )
                    finished_at = previous_attempt.get("finished_at_utc")
                    if finished_at:
                        previous_finish = datetime.fromisoformat(finished_at)
                        wait = max(
                            wait,
                            prior_delay - (datetime.now(UTC) - previous_finish).total_seconds(),
                        )
                if wait > 0:
                    sleep(wait)
            attempt_number = len(existing["attempts"]) + 1
            started_at_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            attempt_record = {
                "attempt": attempt_number,
                "started_at_utc": started_at_utc,
                "bytes_charged": 0,
                "bytes_reserved": allowance,
                "status": "in_progress_unknown",
            }
            if not existing["attempts"]:
                ledger["logical_requests_started"] += 1
            existing["attempts"].append(attempt_record)
            ledger["request_attempts_started"] += 1
            ledger["response_bytes_charged"] = _calculated_budget_total(ledger)
            _atomic_json(ledger_path, ledger)
            last_started_utc = started_at_utc
            request_url = queued["url"]
            if not safe_url(request_url):
                raise MetadataExpansionError("source_url_not_allowlisted")
            started = time.monotonic()
            body, http_status, headers, truncated, error = asyncio.run(
                _fetch_one_attempt(
                    request_url,
                    queued["params"],
                    allowance=allowance,
                    transport=transport,
                )
            )
            elapsed = time.monotonic() - started
            if len(body) > RESPONSE_BODY_CAP:
                raise MetadataExpansionError("per_response_cap_implementation_failure")
            response_evidence = _write_response_evidence(
                root, response_root_abs, queued["request_id"], attempt_number, body
            )
            attempt_record.update(
                {
                    "status": (
                        "truncated_or_capped"
                        if truncated
                        else "failed_attempt"
                        if error is not None
                        else "complete_response"
                    ),
                    "finished_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "elapsed_seconds": elapsed,
                    "http_status": http_status,
                    "response_headers": headers,
                    "response_body": response_evidence,
                    "bytes_charged": len(body),
                    "bytes_reserved": 0,
                    "truncated_or_over_cap": truncated,
                    "error": error,
                }
            )
            ledger["response_bytes_charged"] = _calculated_budget_total(ledger)
            retry = (
                error is not None
                and not truncated
                and (http_status in RETRYABLE_STATUS or http_status is None)
                and len(existing["attempts"]) < MAX_ATTEMPTS
            )
            retry_delay = max(1.0, float(2 ** (attempt_number - 1)))
            retry_after = _retry_after(headers.get("retry-after"))
            if retry and retry_after is not None:
                if retry_after > 30:
                    retry = False
                    attempt_record["retry_after_exceeds_existing_policy"] = True
                else:
                    retry_delay = max(retry_delay, retry_after)
            attempt_record["retry_delay_seconds"] = retry_delay if retry else None
            if error is None and http_status in (200, 204):
                existing["status"] = (
                    "complete_http_204_empty" if http_status == 204 else "complete_http_200"
                )
                existing["successful_response"] = response_evidence
                _atomic_json(ledger_path, ledger)
                break
            if truncated:
                existing["status"] = "unavailable_oversized"
                _atomic_json(ledger_path, ledger)
                break
            if not retry:
                existing["status"] = (
                    "unavailable_after_attempts"
                    if len(existing["attempts"]) >= MAX_ATTEMPTS
                    else "unavailable_http_status"
                )
                _atomic_json(ledger_path, ledger)
                break
            _atomic_json(ledger_path, ledger)
        if ledger["status"] == "stopped_cumulative_byte_cap":
            break

    finished = len(ledger["requests"]) == MAX_LOGICAL_REQUESTS and all(
        item.get("status") != "pending" for item in ledger["requests"]
    )
    if ledger["status"] == "in_progress":
        ledger["status"] = "complete" if finished else "bounded_partial_due_to_request_or_byte_cap"
    _atomic_json(ledger_path, ledger)
    return ledger


def create_source_corpus_commitment(
    root: Path,
    *,
    queue_path: Path = DEFAULT_CAMPAIGN_DIR / "request-queue.json",
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
) -> dict:
    """Bind every request and retained attempt/body hash before any parsing."""
    root = root.resolve()
    queue = _read_json(_relative_workspace_path(root, queue_path))
    validate_request_queue(queue)
    campaign_root = _relative_workspace_path(root, campaign_dir)
    ledger_path = campaign_root / "execution-ledger.json"
    ledger = _read_json(ledger_path)
    if (
        ledger.get("queue_sha256") != queue["queue_sha256"]
        or not isinstance(ledger.get("remote_queue_commit"), str)
        or len(ledger.get("remote_queue_commit", "")) != 40
        or not isinstance(ledger.get("queue_commitment"), dict)
        or not isinstance(ledger.get("requests"), list)
        or ledger.get("status")
        not in {
            "complete",
            "bounded_partial_due_to_request_or_byte_cap",
            "stopped_cumulative_byte_cap",
        }
        or any(
            attempt.get("status") == "in_progress_unknown"
            for request in ledger.get("requests", [])
            for attempt in request.get("attempts", [])
        )
    ):
        raise MetadataExpansionError(
            "source_corpus_cannot_be_committed_before_terminal_acquisition"
        )
    ledger_total = _budget_total(ledger)
    if ledger_total > TOTAL_RESPONSE_CAP:
        raise MetadataExpansionError("metadata_source_corpus_over_campaign_byte_cap")
    ledger_by_id = {item["request_id"]: item for item in ledger.get("requests", [])}
    if len(ledger_by_id) != len(ledger.get("requests", [])):
        raise MetadataExpansionError("metadata_ledger_duplicate_request_identity")
    if int(ledger["logical_requests_started"]) != sum(
        bool(item.get("attempts")) for item in ledger_by_id.values()
    ):
        raise MetadataExpansionError("metadata_ledger_logical_request_count_mismatch")
    requests = []
    status_counts = Counter()
    attempt_count = 0
    for queued in queue["requests"]:
        result = ledger_by_id.get(queued["request_id"])
        if result is None:
            requests.append(
                {
                    "ordinal": queued["ordinal"],
                    "request_id": queued["request_id"],
                    "request_identity_sha256": queued["request_identity_sha256"],
                    "url": queued["url"],
                    "params": queued["params"],
                    "status": "not_queried",
                    "attempts": [],
                }
            )
            status_counts["not_queried"] += 1
            continue
        if (
            result.get("ordinal") != queued["ordinal"]
            or result.get("request_identity_sha256") != queued["request_identity_sha256"]
            or result.get("url") != queued["url"]
            or result.get("params") != queued["params"]
        ):
            raise MetadataExpansionError("metadata_ledger_request_not_in_frozen_queue")
        if len(result.get("attempts", [])) > MAX_ATTEMPTS:
            raise MetadataExpansionError("source_corpus_attempt_cap_exceeded")
        attempt_count += len(result.get("attempts", []))
        status_counts[result.get("status", "unknown")] += 1
        attempt_parents = []
        for attempt in result.get("attempts", []):
            if attempt.get("status") == "interrupted_unknown":
                attempt_parents.append(
                    {
                        "attempt": attempt["attempt"],
                        "status": "interrupted_unknown",
                        "bytes_charged": int(attempt["bytes_charged"]),
                        "response_body": None,
                        "error": attempt.get("error"),
                    }
                )
                continue
            response = attempt.get("response_body")
            if not isinstance(response, dict):
                raise MetadataExpansionError("attempt_response_body_evidence_missing")
            response_path = _relative_workspace_path(root, Path(response["path"]))
            digest, size = sha256_file(response_path)
            if (digest, size) != (response["sha256"], response["size_bytes"]):
                raise MetadataExpansionError("attempt_response_body_hash_mismatch")
            if size > RESPONSE_BODY_CAP or size != int(attempt.get("bytes_charged", -1)):
                raise MetadataExpansionError("attempt_response_body_size_or_budget_mismatch")
            attempt_parents.append(
                {
                    "attempt": attempt["attempt"],
                    "status": attempt.get("status"),
                    "http_status": attempt.get("http_status"),
                    "bytes_charged": size,
                    "response_headers": attempt.get("response_headers", {}),
                    "response_body": response,
                    "truncated_or_over_cap": attempt.get("truncated_or_over_cap", False),
                    "error": attempt.get("error"),
                    "started_at_utc": attempt.get("started_at_utc"),
                    "finished_at_utc": attempt.get("finished_at_utc"),
                    "elapsed_seconds": attempt.get("elapsed_seconds"),
                }
            )
        requests.append(
            {
                "ordinal": queued["ordinal"],
                "request_id": queued["request_id"],
                "request_identity_sha256": queued["request_identity_sha256"],
                "url": queued["url"],
                "params": queued["params"],
                "start_utc": queued["start_utc"],
                "end_utc_exclusive": queued["end_utc_exclusive"],
                "start_jd": queued["start_jd"],
                "end_jd_exclusive": queued["end_jd_exclusive"],
                "status": result["status"],
                "attempts": attempt_parents,
                "successful_response": result.get("successful_response"),
            }
        )
    old_rows, old_parents, old_sources = _metadata_rows(root)
    payload = {
        "schema_name": "phase05_metadata_expansion_source_corpus_commitment",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID_EXPANSION,
        "phase05_campaign_id": CAMPAIGN_ID,
        "plan": queue["plan"],
        "code_commit": queue["code_commit"],
        "queue_sha256": queue["queue_sha256"],
        "queue_commitment": ledger.get("queue_commitment"),
        "remote_queue_commit": ledger.get("remote_queue_commit"),
        "execution_ledger_sha256": sha256_file(ledger_path)[0],
        "request_count_authorized": MAX_LOGICAL_REQUESTS,
        "logical_requests_started": int(ledger["logical_requests_started"]),
        "attempt_count": attempt_count,
        "response_bytes_charged": ledger_total,
        "status_counts": dict(sorted(status_counts.items())),
        "previous_roster": {"path": PREVIOUS_ROSTER_PATH, "sha256": PREVIOUS_ROSTER_SHA256},
        "previous_retained_corpus": old_sources["corpus"],
        "previous_published_roster": old_sources["published_roster"],
        "previous_metadata_response_count": len(old_parents),
        "previous_metadata_response_bytes_historical_separate_budget": sum(
            int(item["response"]["size_bytes"]) for item in old_parents
        ),
        "previous_metadata_row_count": len(old_rows),
        "requests": requests,
        "all_complete_expanded_response_bodies_hash_verified_before_parse": True,
        "raw_response_bodies_committed_to_code_repo": False,
        "science_or_mask_products_acquired": False,
        "truth_requests": 0,
        "tier_b_scenarios": 0,
        "blind_execution": False,
        "commitment_payload_sha256": None,
    }
    payload["commitment_payload_sha256"] = _canonical_sha(
        {key: value for key, value in payload.items() if key != "commitment_payload_sha256"}
    )
    destination = campaign_root / "source-corpus-commitment.json"
    _atomic_json(destination, payload)
    return payload


def _validate_schema_evidence(root: Path) -> dict:
    path = root / SOURCE_SCHEMA_PATH
    digest, _ = sha256_file(path)
    if digest != SOURCE_SCHEMA_SHA256:
        raise MetadataExpansionError("metadata_schema_evidence_digest_mismatch")
    value = _read_json(path)
    columns = {str(item).lower() for item in value.get("columns", [])}
    if not REQUIRED_COLUMNS <= columns:
        raise MetadataExpansionError("metadata_schema_evidence_missing_query_columns")
    return {"path": SOURCE_SCHEMA_PATH.as_posix(), "sha256": digest}


def _normalized_group_rows(database: sqlite3.Connection, group_key: tuple[str, int]) -> list[dict]:
    try:
        return [
            json.loads(row_json)
            for (row_json,) in database.execute(
                "SELECT row_json FROM products WHERE utc_night=? AND field_id=? "
                "ORDER BY obsjd, expid, ccdid, qid, product_key",
                group_key,
            )
        ]
    except (sqlite3.DatabaseError, json.JSONDecodeError) as error:
        raise MetadataExpansionError("normalized_metadata_group_read_failed") from error


def create_response_corpus(
    root: Path,
    *,
    source_commitment_path: Path,
    expected_source_commit: str,
    expected_source_commitment_sha256: str,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
) -> dict:
    """Verify the immutable ledger/raw bodies and parse only after raw hashing."""
    root = root.resolve()
    campaign_root = _relative_workspace_path(root, campaign_dir)
    ledger = _read_json(campaign_root / "execution-ledger.json")
    queue = _read_json(campaign_root / "request-queue.json")
    commitment_path = _relative_workspace_path(root, source_commitment_path)
    commitment = _read_json(commitment_path)
    commitment_sha, _ = sha256_file(commitment_path)
    validate_request_queue(queue)
    if (
        commitment_sha != expected_source_commitment_sha256
        or len(expected_source_commit) != 40
        or commitment.get("schema_name") != "phase05_metadata_expansion_source_corpus_commitment"
        or commitment.get("queue_sha256") != queue["queue_sha256"]
        or len(commitment.get("requests", [])) != MAX_LOGICAL_REQUESTS
        or queue.get("code_commit") != _git_head(root)
        or commitment.get("execution_ledger_sha256")
        != sha256_file(campaign_root / "execution-ledger.json")[0]
        or commitment.get("remote_queue_commit") != ledger.get("remote_queue_commit")
    ):
        raise MetadataExpansionError("source_corpus_commitment_not_verified_or_parent_mismatch")
    expected_payload = _canonical_sha(
        {key: value for key, value in commitment.items() if key != "commitment_payload_sha256"}
    )
    if commitment.get("commitment_payload_sha256") != expected_payload:
        raise MetadataExpansionError("source_corpus_commitment_payload_digest_mismatch")
    for queued, committed_request in zip(queue["requests"], commitment["requests"], strict=True):
        if any(
            committed_request.get(name) != queued.get(name)
            for name in ("ordinal", "request_id", "request_identity_sha256", "url", "params")
        ):
            raise MetadataExpansionError("source_corpus_request_queue_mismatch")
    for request_record in commitment.get("requests", []):
        for attempt in request_record.get("attempts", []):
            body_record = attempt.get("response_body")
            if body_record is None:
                continue
            response_path = _relative_workspace_path(root, Path(body_record["path"]))
            digest, size = sha256_file(response_path)
            if (digest, size) != (body_record["sha256"], body_record["size_bytes"]):
                raise MetadataExpansionError("committed_raw_response_hash_mismatch")
    if ledger.get("queue_sha256") != queue["queue_sha256"]:
        raise MetadataExpansionError("response_corpus_queue_parent_mismatch")
    if ledger.get("status") not in {
        "complete",
        "bounded_partial_due_to_request_or_byte_cap",
        "stopped_cumulative_byte_cap",
    }:
        raise MetadataExpansionError("metadata_census_not_terminal")
    request_by_id = {entry["request_id"]: entry for entry in queue["requests"]}
    ledger_by_id = {entry["request_id"]: entry for entry in ledger["requests"]}
    if len(request_by_id) != MAX_LOGICAL_REQUESTS or len(ledger_by_id) != len(ledger["requests"]):
        raise MetadataExpansionError("metadata_census_request_identity_count_invalid")
    database_path = campaign_root / "normalized-products.sqlite3"
    for suffix in ("", "-journal", "-wal", "-shm"):
        stale = Path(str(database_path) + suffix)
        if stale.exists():
            stale.unlink()
    database = sqlite3.connect(database_path)
    database.execute("PRAGMA journal_mode=DELETE")
    database.execute("PRAGMA synchronous=FULL")
    database.execute("PRAGMA temp_store=FILE")
    database.execute("PRAGMA cache_size=-32768")
    database.execute(
        """
        CREATE TABLE products (
            product_key TEXT PRIMARY KEY,
            utc_night TEXT NOT NULL,
            field_id INTEGER NOT NULL,
            expid INTEGER NOT NULL,
            obsjd REAL NOT NULL,
            ccdid INTEGER NOT NULL,
            qid INTEGER NOT NULL,
            row_json TEXT NOT NULL
        ) WITHOUT ROWID
        """
    )
    database.execute(
        "CREATE INDEX products_group_order ON products(utc_night, field_id, obsjd, expid, ccdid, qid)"
    )
    response_records = []
    statuses = Counter()
    complete_empty_responses = 0
    parse_rejections = Counter()
    duplicate_rows = 0
    raw_row_count = 0
    unique_row_count = 0
    for request_id, queued in request_by_id.items():
        result = ledger_by_id.get(request_id)
        if result is None:
            response_records.append(
                {
                    "ordinal": queued["ordinal"],
                    "request_id": request_id,
                    "request_identity_sha256": queued["request_identity_sha256"],
                    "status": "not_queried",
                    "attempts": [],
                    "parsed_rows": 0,
                    "complete_empty": False,
                }
            )
            statuses["not_queried"] += 1
            continue
        statuses[result["status"]] += 1
        response = result.get("successful_response")
        parsed_count = 0
        duplicate_count = 0
        if response is not None and result["status"] == "complete_http_200":
            raw_path = _relative_workspace_path(root, Path(response["path"]))
            digest, size = sha256_file(raw_path)
            if (digest, size) != (response["sha256"], response["size_bytes"]):
                raise MetadataExpansionError("raw_metadata_response_hash_mismatch")
            if size > 0:
                try:
                    with raw_path.open("r", encoding="utf-8-sig", newline="") as stream:
                        for row in _iter_partition_csv(stream, queued):
                            parsed_count += 1
                            raw_row_count += 1
                            product_key = _canonical_json(list(_product_identity(row))).decode(
                                "utf-8"
                            )
                            row_json = _canonical_json(row).decode("utf-8")
                            obsdate = _parse_obsdate(row["obsdate"])
                            values = (
                                product_key,
                                obsdate.date().isoformat(),
                                int(row["field"]),
                                int(row["expid"]),
                                float(row["obsjd"]),
                                int(row["ccdid"]),
                                int(row["qid"]),
                                row_json,
                            )
                            cursor = database.execute(
                                "INSERT OR IGNORE INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                values,
                            )
                            if cursor.rowcount == 0:
                                prior = database.execute(
                                    "SELECT row_json FROM products WHERE product_key=?",
                                    (product_key,),
                                ).fetchone()
                                if prior is None or prior[0] != row_json:
                                    raise MetadataExpansionError(
                                        "cross_partition_conflicting_product_identity"
                                    )
                                duplicate_count += 1
                            else:
                                unique_row_count += 1
                except (OSError, UnicodeError, csv.Error) as error:
                    raise MetadataExpansionError(
                        "metadata_partition_stream_parse_failed"
                    ) from error
            database.commit()
        elif response is not None and result["status"] == "complete_http_204_empty":
            raw_path = _relative_workspace_path(root, Path(response["path"]))
            digest, size = sha256_file(raw_path)
            if (digest, size) != (response["sha256"], response["size_bytes"]):
                raise MetadataExpansionError("raw_metadata_response_hash_mismatch")
            if size != 0:
                raise MetadataExpansionError("http_204_body_not_empty")
        else:
            for attempt in result.get("attempts", []):
                if attempt.get("truncated_or_over_cap"):
                    parse_rejections["oversized_partition_unavailable"] += 1
                    break
        duplicate_rows += duplicate_count
        complete_empty = response is not None and (
            result["status"] == "complete_http_204_empty"
            or (result["status"] == "complete_http_200" and parsed_count == 0)
        )
        complete_empty_responses += int(complete_empty)
        record = {
            "ordinal": queued["ordinal"],
            "request_id": request_id,
            "request_identity_sha256": queued["request_identity_sha256"],
            "status": result["status"],
            "attempts": result.get("attempts", []),
            "successful_response": response,
            "parsed_rows": parsed_count,
            "duplicate_rows": duplicate_count,
            "complete_empty": complete_empty,
        }
        response_records.append(record)
    database.commit()
    integrity = database.execute("PRAGMA integrity_check").fetchone()
    if integrity != ("ok",):
        database.close()
        raise MetadataExpansionError("normalized_metadata_database_integrity_failure")
    content_hasher = hashlib.sha256()
    for (row_json,) in database.execute(
        "SELECT row_json FROM products ORDER BY obsjd, field_id, expid, ccdid, qid, product_key"
    ):
        content_hasher.update(row_json.encode("utf-8"))
        content_hasher.update(b"\n")
    database.close()
    database_sha, database_size = sha256_file(database_path)
    old_rows, old_parents, _old_source = _metadata_rows(root)
    old_row_count = len(old_rows)
    total_old_bytes = sum(int(item["response"]["size_bytes"]) for item in old_parents)
    schema_parent = _validate_schema_evidence(root)
    normalized = {
        "schema_name": "phase05_metadata_expansion_normalized_corpus",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID_EXPANSION,
        "plan": {"sha256": PLAN_SHA256, "commit": PLAN_COMMIT},
        "queue_sha256": queue["queue_sha256"],
        "ledger_sha256": sha256_file(campaign_root / "execution-ledger.json")[0],
        "source_corpus_commitment": {
            "path": commitment_path.relative_to(root).as_posix(),
            "sha256": commitment_sha,
            "planning_commit": expected_source_commit,
        },
        "schema_evidence": schema_parent,
        "expanded_response_status_counts": dict(sorted(statuses.items())),
        "expanded_raw_row_count": raw_row_count,
        "expanded_unique_product_count": unique_row_count,
        "expanded_duplicate_rows_collapsed": duplicate_rows,
        "complete_empty_response_count": complete_empty_responses,
        "expanded_product_identity_unique_count": unique_row_count,
        "normalized_database": {
            "path": database_path.relative_to(root).as_posix(),
            "sha256": database_sha,
            "size_bytes": database_size,
            "row_count": unique_row_count,
            "canonical_row_content_sha256": content_hasher.hexdigest(),
            "ordering": ["obsjd", "field", "expid", "ccdid", "qid", "product_key"],
        },
        "previous_retained_roster_sha256": PREVIOUS_ROSTER_SHA256,
        "previous_source_response_count": len(old_parents),
        "previous_source_response_bytes_in_separate_historical_budget": total_old_bytes,
        "previous_retained_metadata_rows": old_row_count,
        "requests": response_records,
        "parse_rejection_counts": dict(sorted(parse_rejections.items())),
        "new_expansion_response_bytes_charged": int(ledger["response_bytes_charged"]),
        "truth_or_detection_outputs_consulted": False,
    }
    normalized["normalized_content_sha256"] = _canonical_sha(normalized)
    path = campaign_root / "normalized-corpus.json"
    _atomic_json(path, normalized)
    normalized["normalized_file_sha256"] = sha256_file(path)[0]
    return normalized


def build_combined_roster(
    root: Path,
    *,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    output_path: Path | None = None,
) -> dict:
    """Apply the unchanged previous exclusion, scheduler, ranking and selector."""
    from indoria.phase05.roster import (
        _candidate_record as candidate_record,
    )
    from indoria.phase05.roster import (
        _make_candidate as make_candidate,
    )
    from indoria.phase05.roster import (
        _schedule_stratum as schedule_stratum,
    )

    root = root.resolve()
    campaign_root = _relative_workspace_path(root, campaign_dir)
    normalized_path = campaign_root / "normalized-corpus.json"
    normalized = _read_json(normalized_path)
    if normalized.get("truth_or_detection_outputs_consulted") is not False:
        raise MetadataExpansionError("expanded_metadata_not_truth_blind")
    if (
        normalized.get("plan") != {"sha256": PLAN_SHA256, "commit": PLAN_COMMIT}
        or normalized.get("campaign_id") != CAMPAIGN_ID_EXPANSION
    ):
        raise MetadataExpansionError("normalized_metadata_parent_mismatch")
    normalized_parent_hash = _canonical_sha(
        {
            key: value
            for key, value in normalized.items()
            if key not in {"normalized_content_sha256", "normalized_file_sha256"}
        }
    )
    if normalized.get("normalized_content_sha256") != normalized_parent_hash:
        raise MetadataExpansionError("normalized_metadata_content_digest_mismatch")
    source_descriptor = normalized.get("source_corpus_commitment") or {}
    source_commitment_path = _relative_workspace_path(
        root, Path(str(source_descriptor.get("path", "")))
    )
    source_commitment_sha, _ = sha256_file(source_commitment_path)
    source_commitment_value = _read_json(source_commitment_path)
    source_payload_sha = _canonical_sha(
        {
            key: value
            for key, value in source_commitment_value.items()
            if key != "commitment_payload_sha256"
        }
    )
    if (
        source_commitment_sha != source_descriptor.get("sha256")
        or source_commitment_value.get("commitment_payload_sha256") != source_payload_sha
        or source_commitment_value.get("queue_sha256") != normalized.get("queue_sha256")
        or source_commitment_value.get("execution_ledger_sha256") != normalized.get("ledger_sha256")
        or len(str(source_descriptor.get("planning_commit", ""))) != 40
    ):
        raise MetadataExpansionError("normalized_source_corpus_parent_mismatch")
    database_descriptor = normalized.get("normalized_database") or {}
    database_path = _relative_workspace_path(root, Path(str(database_descriptor.get("path", ""))))
    database_sha, database_size = sha256_file(database_path)
    if database_sha != database_descriptor.get(
        "sha256"
    ) or database_size != database_descriptor.get("size_bytes"):
        raise MetadataExpansionError("normalized_metadata_database_hash_mismatch")
    rows_old, old_parents, old_source = _metadata_rows(root)
    historical_roster_path = _relative_workspace_path(root, PREVIOUS_ROSTER_LOCAL_PATH)
    previous_roster = _read_json(historical_roster_path)
    previous_roster_digest, previous_roster_size = sha256_file(historical_roster_path)
    if (
        previous_roster_digest != PREVIOUS_ROSTER_SHA256
        or previous_roster.get("selection", {}).get("selected_count") != 9
        or len(previous_roster.get("selection", {}).get("selected_windows", [])) != 9
        or previous_roster.get("status") != "bounded_fresh_domain_shortfall"
    ):
        raise MetadataExpansionError("previous_nine_window_roster_identity_mismatch")
    from indoria.phase05.roster import build_roster as rebuild_retained_roster

    rebuilt_previous = rebuild_retained_roster(root)
    previous_selected = previous_roster["selection"]["selected_windows"]
    if rebuilt_previous["selection"]["selected_windows"] != previous_selected:
        raise MetadataExpansionError("previous_retained_roster_reconstruction_changed")
    grouped_old = _group_rows(rows_old)
    exclusions, exclusion_sets = _build_exclusions(root, rows_old)
    database = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        database_rows = int(database.execute("SELECT COUNT(*) FROM products").fetchone()[0])
        if database_rows != int(database_descriptor.get("row_count", -1)):
            raise MetadataExpansionError("normalized_metadata_database_row_count_mismatch")
        content_hasher = hashlib.sha256()
        for (row_json,) in database.execute(
            "SELECT row_json FROM products ORDER BY obsjd, field_id, expid, ccdid, qid, product_key"
        ):
            content_hasher.update(row_json.encode("utf-8"))
            content_hasher.update(b"\n")
        if content_hasher.hexdigest() != database_descriptor.get("canonical_row_content_sha256"):
            raise MetadataExpansionError("normalized_metadata_database_content_mismatch")
        new_group_keys = {
            (str(night), int(field_id))
            for night, field_id in database.execute(
                "SELECT DISTINCT utc_night, field_id FROM products"
            )
        }
    except sqlite3.DatabaseError as error:
        raise MetadataExpansionError("normalized_metadata_database_unreadable") from error
    group_keys = sorted(set(grouped_old) | new_group_keys)
    candidates = []
    group_records = []
    schedule_counts = Counter()
    rejection_counts = Counter()
    candidate_source: dict[str, str] = {}
    source_group_counts = Counter()
    source_row_counts = Counter({"retained_2018": len(rows_old), "expanded_2019": database_rows})
    exact_exclusion_counts = Counter()
    image_fields = exclusion_sets["image_fields"]
    image_nights = exclusion_sets["image_nights"]
    image_field_nights = exclusion_sets["image_field_nights"]
    truth_field_nights = exclusion_sets["truth_field_nights"]
    for group_key in group_keys:
        if group_key in grouped_old and group_key in new_group_keys:
            raise MetadataExpansionError("field_night_group_spans_metadata_domains")
        if group_key in grouped_old:
            group_rows = grouped_old[group_key]
            domain = "retained_2018"
        else:
            domain = "expanded_2019"
            group_rows = _normalized_group_rows(database, group_key)
        source_group_counts[domain] += 1
        slots, inconsistent = _slots(group_rows)
        segments = _dense_segments(slots)
        phase02_filefracdays = exclusion_sets.get("phase02_excluded_filefracdays", set())
        excluded_products = exclusion_sets["products"]
        directly_excluded_products = {
            _product_identity(row)
            for row in group_rows
            if _product_identity(row) in excluded_products
        }
        directly_excluded_exposures = {
            (str(row["filefracday"]), int(row["expid"]))
            for row in group_rows
            if str(row["filefracday"]) in phase02_filefracdays
            or _product_identity(row) in excluded_products
            or (str(row["filefracday"]), int(row["expid"])) in exclusion_sets["exposures"]
        }
        exact_exclusion_counts[f"{domain}:exact_product_rows"] += sum(
            _product_identity(row) in directly_excluded_products for row in group_rows
        )
        exact_exclusion_counts[f"{domain}:exact_exposure_slots"] += len(directly_excluded_exposures)
        exact_exclusion_counts[f"{domain}:phase02_filefracday_exposure_slots"] += len(
            {
                (str(row["filefracday"]), int(row["expid"]))
                for row in group_rows
                if str(row["filefracday"]) in phase02_filefracdays
            }
        )
        excluded_reasons = []
        if group_key[1] in image_fields:
            excluded_reasons.append("previously_inspected_field")
        if group_key[0] in image_nights:
            excluded_reasons.append("previously_inspected_utc_night")
        if group_key in image_field_nights:
            excluded_reasons.append("previously_inspected_field_night")
        if group_key in truth_field_nights:
            excluded_reasons.append("successful_object_level_truth")
        group_candidates = []
        if not excluded_reasons:
            group_exposures = set(exclusion_sets["exposures"])
            exposed_slots = {
                (str(row["filefracday"]), int(row["expid"]))
                for row in group_rows
                if str(row["filefracday"]) in phase02_filefracdays
                or _product_identity(row) in excluded_products
            }
            group_exposures.update(exposed_slots)
            for stratum in ("short", "long"):
                scheduled = schedule_stratum(
                    slots,
                    segments,
                    group_rows,
                    stratum,
                    exclusion_sets["products"],
                    group_exposures,
                )
                if scheduled is None:
                    rejection_counts[f"no_legal_{stratum}_schedule"] += 1
                    continue
                item = make_candidate(group_key, scheduled, stratum)
                candidates.append(item)
                group_candidates.append(item)
                candidate_source[item.physical_window_id] = domain
                schedule_counts[(domain, stratum)] += 1
        else:
            for reason in excluded_reasons:
                rejection_counts[reason] += 1
        group_records.append(
            {
                "metadata_domain": domain,
                "field_id": group_key[1],
                "utc_night": group_key[0],
                "filter": SOURCE_FILTER,
                "metadata_row_count": len(group_rows),
                "distinct_exposure_count": len(slots),
                "inconsistent_exposure_ids": inconsistent,
                "exact_excluded_product_row_count": len(directly_excluded_products),
                "exact_excluded_exposure_slot_count": len(directly_excluded_exposures),
                "eligible_dense_segment_sizes": [len(segment) for segment in segments],
                "excluded_reasons": excluded_reasons,
                "legal_schedule_count": len(group_candidates),
            }
        )
    database.close()
    selected, selection_rejections = _select_candidates(candidates)
    selected_records = []
    selected_domains = Counter()
    selected_strata = Counter()
    for rank, item in enumerate(selected, start=1):
        row = candidate_record(item, rank)
        row["metadata_domain"] = candidate_source[item.physical_window_id]
        selected_records.append(row)
        selected_domains[row["metadata_domain"]] += 1
        selected_strata[item.stratum] += 1
    selected_fields = {item.field_id for item in selected}
    selected_nights = {item.utc_night for item in selected}
    reason_totals = Counter(
        reason for group in group_records for reason in group["excluded_reasons"]
    )
    reason_domain_counts = Counter(
        (group["metadata_domain"], reason)
        for group in group_records
        for reason in set(group["excluded_reasons"])
    )
    inventory_passed = (
        len(selected) >= ROSTER_MINIMUM
        and selected_strata["short"] >= 4
        and selected_strata["long"] >= 4
        and len(selected_fields) >= 8
        and len(selected_nights) >= 8
    )
    result = {
        "schema_name": "phase05_blind_roster_expansion_freeze",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID_EXPANSION,
        "phase05_campaign_id": CAMPAIGN_ID,
        "status": "roster_minimum_met_pending_terra_review"
        if inventory_passed
        else "bounded_fresh_domain_shortfall",
        "plan": {"path": "plans/PHASE-05-PLAN.md", "sha256": PLAN_SHA256, "commit": PLAN_COMMIT},
        "code_commit": _git_head(root),
        "parents": {
            "previous_roster": {"path": PREVIOUS_ROSTER_PATH, "sha256": PREVIOUS_ROSTER_SHA256},
            "verified_local_previous_roster": {
                "path": historical_roster_path.relative_to(root).as_posix(),
                "sha256": previous_roster_digest,
                "size_bytes": previous_roster_size,
            },
            "retained_metadata_corpus": old_source["corpus"],
            "retained_metadata_roster": old_source["published_roster"],
            "new_metadata_normalized_corpus": {
                "path": normalized_path.relative_to(root).as_posix(),
                "sha256": sha256_file(normalized_path)[0],
                "size_bytes": normalized_path.stat().st_size,
            },
            "previous_source_response_count": len(old_parents),
            "previous_source_response_bytes_historical_separate_budget": normalized[
                "previous_source_response_bytes_in_separate_historical_budget"
            ],
        },
        "source_domain": {
            "expanded_domain": {
                "start_utc_inclusive": START_DATE.isoformat() + "T00:00:00Z",
                "end_utc_exclusive": END_DATE.isoformat() + "T00:00:00Z",
                "filter": FILTER,
                "request_queue_sha256": normalized["queue_sha256"],
                "request_status_counts": normalized["expanded_response_status_counts"],
                "normalized_rows": normalized["expanded_unique_product_count"],
                "response_bytes_charged": normalized["new_expansion_response_bytes_charged"],
            },
            "combined_metadata_row_counts": dict(sorted(source_row_counts.items())),
            "combined_field_night_group_counts": dict(sorted(source_group_counts.items())),
            "truth_or_outcome_values_used_for_query_or_ranking": False,
            "science_or_mask_products_acquired": False,
            "phase05_tier_b_scenarios_run": False,
            "truth_requests": 0,
        },
        "exclusions": exclusions,
        "exclusion_manifest_sha256": _canonical_sha(exclusions),
        "eligible_inventory": {
            "field_night_groups": len(group_records),
            "groups_by_domain": dict(sorted(source_group_counts.items())),
            "excluded_group_counts_by_class": dict(sorted(reason_totals.items())),
            "groups_excluded_by_reason_and_domain": {
                f"{domain}:{reason}": count
                for (domain, reason), count in sorted(reason_domain_counts.items())
            },
            "exact_product_and_exposure_exclusion_counts_by_domain": dict(
                sorted(exact_exclusion_counts.items())
            ),
            "legal_schedules_before_global_selector": len(candidates),
            "legal_schedules_by_domain_and_stratum": {
                f"{domain}:{stratum}": count
                for (domain, stratum), count in sorted(schedule_counts.items())
            },
            "group_records": group_records,
            "selector_rejections": selection_rejections,
        },
        "selection": {
            "rule": "alternating_short_long_hash_rank_with_global_field_night_exposure_exclusion_v1",
            "selected_count": len(selected),
            "selected_by_domain": dict(sorted(selected_domains.items())),
            "selected_field_count": len(selected_fields),
            "selected_utc_night_count": len(selected_nights),
            "selected_stratum_counts": dict(sorted(selected_strata.items())),
            "minimum": ROSTER_MINIMUM,
            "maximum_total": ROSTER_CAP,
            "maximum_per_stratum": STRATUM_CAP,
            "minimum_gate_passed": inventory_passed,
            "windows": selected_records,
        },
        "preservation": {
            "previous_nine_window_roster_rewritten": False,
            "previous_nine_window_roster_reconstruction_exact": True,
            "previous_roster_reconstruction_selected_window_sha256": _canonical_sha(
                previous_selected
            ),
            "historical_successful_truth_status_used_only_for_freshness_exclusions": True,
            "no_new_truth_or_detection_outcomes_used_as_query_or_selection_signals": True,
            "no_product_acquisition_or_tier_b_or_blind_execution_performed": True,
        },
    }
    if output_path is not None:
        output = _relative_workspace_path(root, output_path)
        _atomic_json(output, result)
        digest, size = sha256_file(output)
        result["written_artifact"] = {
            "path": output.relative_to(root).as_posix(),
            "sha256": digest,
            "size_bytes": size,
        }
    return result


def _git_head(root: Path) -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise MetadataExpansionError("git_head_unavailable") from error


def _emit_summary(value: dict) -> None:
    print(json.dumps(value, sort_keys=True, allow_nan=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="indoria-phase05-metadata")
    parser.add_argument("--workspace", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="command", required=True)
    queue_parser = sub.add_parser("freeze-queue")
    queue_parser.add_argument(
        "--output", type=Path, default=DEFAULT_CAMPAIGN_DIR / "request-queue.json"
    )
    commitment_parser = sub.add_parser("seal-queue-commitment")
    commitment_parser.add_argument(
        "--queue", type=Path, default=DEFAULT_CAMPAIGN_DIR / "request-queue.json"
    )
    commitment_parser.add_argument(
        "--output", type=Path, default=DEFAULT_CAMPAIGN_DIR / "queue-commitment.json"
    )
    acquire_parser = sub.add_parser("acquire")
    acquire_parser.add_argument(
        "--queue", type=Path, default=DEFAULT_CAMPAIGN_DIR / "request-queue.json"
    )
    acquire_parser.add_argument(
        "--queue-commitment",
        type=Path,
        default=DEFAULT_CAMPAIGN_DIR / "queue-commitment.json",
    )
    acquire_parser.add_argument("--queue-commit", required=True)
    acquire_parser.add_argument("--queue-commitment-sha256", required=True)
    commit_parser = sub.add_parser("seal-source-corpus")
    commit_parser.add_argument(
        "--queue", type=Path, default=DEFAULT_CAMPAIGN_DIR / "request-queue.json"
    )
    parse_parser = sub.add_parser("parse-corpus")
    parse_parser.add_argument(
        "--source-commitment",
        type=Path,
        default=DEFAULT_CAMPAIGN_DIR / "source-corpus-commitment.json",
    )
    parse_parser.add_argument("--source-commit", required=True)
    parse_parser.add_argument("--source-commitment-sha256", required=True)
    roster_parser = sub.add_parser("build-roster")
    roster_parser.add_argument(
        "--output", type=Path, default=DEFAULT_CAMPAIGN_DIR / "combined-roster.json"
    )
    args = parser.parse_args(argv)
    root = args.workspace.resolve()
    if args.command == "freeze-queue":
        queue = build_request_queue(code_commit=_git_head(root))
        output = _relative_workspace_path(root, args.output)
        _atomic_json(output, queue)
        _emit_summary(
            {
                "status": queue["status"],
                "queue_path": output.relative_to(root).as_posix(),
                "queue_sha256": queue["queue_sha256"],
                "request_count": len(queue["requests"]),
                "first": queue["requests"][0],
                "last": queue["requests"][-1],
            }
        )
        return
    if args.command == "seal-queue-commitment":
        queue = _read_json(_relative_workspace_path(root, args.queue))
        commitment = seal_queue_commitment(queue)
        output = _relative_workspace_path(root, args.output)
        _atomic_json(output, commitment)
        _emit_summary(
            {
                "path": output.relative_to(root).as_posix(),
                "commitment_payload_sha256": commitment["commitment_payload_sha256"],
                "queue_sha256": commitment["queue_sha256"],
            }
        )
        return
    if args.command == "acquire":
        ledger = acquire_metadata(
            root,
            queue_path=args.queue,
            queue_commitment_path=args.queue_commitment,
            expected_queue_commit=args.queue_commit,
            expected_queue_commitment_sha256=args.queue_commitment_sha256,
        )
        _emit_summary(
            {
                "status": ledger["status"],
                "logical_requests_started": ledger["logical_requests_started"],
                "request_attempts_started": ledger["request_attempts_started"],
                "response_bytes_charged": ledger["response_bytes_charged"],
            }
        )
        return
    if args.command == "seal-source-corpus":
        commitment = create_source_corpus_commitment(root, queue_path=args.queue)
        _emit_summary(
            {
                "path": "data/derived/phase05/metadata-expansion-v1/source-corpus-commitment.json",
                "commitment_payload_sha256": commitment["commitment_payload_sha256"],
                "queue_sha256": commitment["queue_sha256"],
                "logical_requests_started": commitment["logical_requests_started"],
                "attempt_count": commitment["attempt_count"],
                "response_bytes_charged": commitment["response_bytes_charged"],
                "status_counts": commitment["status_counts"],
            }
        )
        return
    if args.command == "parse-corpus":
        normalized = create_response_corpus(
            root,
            source_commitment_path=args.source_commitment,
            expected_source_commit=args.source_commit,
            expected_source_commitment_sha256=args.source_commitment_sha256,
        )
        _emit_summary(
            {
                "status": "parsed_offline",
                "normalized_rows": normalized["expanded_unique_product_count"],
                "response_status_counts": normalized["expanded_response_status_counts"],
                "normalized_file_sha256": normalized["normalized_file_sha256"],
                "new_response_bytes": normalized["new_expansion_response_bytes_charged"],
            }
        )
        return
    if args.command == "build-roster":
        roster = build_combined_roster(root, output_path=args.output)
        _emit_summary(
            {
                "status": roster["status"],
                "output_path": args.output.as_posix(),
                "selected_count": roster["selection"]["selected_count"],
                "selected_by_domain": roster["selection"]["selected_by_domain"],
                "selected_stratum_counts": roster["selection"]["selected_stratum_counts"],
                "field_count": roster["selection"]["selected_field_count"],
                "night_count": roster["selection"]["selected_utc_night_count"],
                "gate_passed": roster["selection"]["minimum_gate_passed"],
            }
        )
        return


if __name__ == "__main__":  # pragma: no cover - exercised through explicit campaign commands.
    main()
