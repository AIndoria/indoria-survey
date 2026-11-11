"""Bounded, truth-blind Phase 05 execution of the frozen classical engine."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import selectors
import shutil
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from astropy.time import Time
from httpx import URL

from indoria.archive.irsa import ScienceExposure, parse_csv
from indoria.benchmark.bundle import export_bundle, verify_blind_payload
from indoria.benchmark.sandbox import bwrap_command
from indoria.benchmark.schemas import validate_record as validate_bundle_record
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import source_identity
from indoria.experiments.schemas import seal_record as seal_phase02_record
from indoria.experiments.schemas import validate_record as validate_phase02_record
from indoria.phase05.products import (
    CAMPAIGN_ID,
    EXPANSION_CORPUS_PATH,
    PHASE02_CONFIG,
    PHASE02_CONFIG_SHA256,
    PHASE03_CORPUS_PATH,
    PRODUCT_STATE_PATH,
    ROSTER_PATH,
    _canonical_sha,
    _metadata_lookup,
    _product_key,
)
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import artifact_record, validate_artifact_record
from indoria.provenance.storage import atomic_json, request_key

FREEZE_A_PATH = Path("data/derived/phase05/product-acquisition-v1/freeze-a.json")
FREEZE_A_FILE_SHA256 = "187f7bd965495592c35135cd7e03ae7d4d96d868c70ed1c159f2e60ed9345eef"
FREEZE_A_SHA256 = "da59333be560a81fca7c429ebdb434b0d04ce6086e5280a1283b3c8def66ea04"
FREEZE_A_PLAN_SHA256 = "1764fb852b6236a39c011c4ba51ad17f1a1f47d2e02adb429bd1eb2f6ea861fe"
FREEZE_A_ROSTER_SHA256 = "b864a1e5a64c3f5e5e763cebd9b273ec305ab7aef68a8aa603abfc6c712d616f"
FREEZE_A_CODE_HEAD = "34f8bc72fb431775f94873f3310200f03d119a5b"
FREEZE_A_PROGRESS_SHA256 = "df329e4a2563dd720fa4dd42b421041334b8f8fb0f217d59493cc2c4b68734d6"
FREEZE_A_PLAN_COMMIT = "ed37afcd60764e0e21a07fc0d6e3c11ccb7b7fb3"
BLIND_OUTPUT_ROOT = Path("data/derived/phase05/blind-v1")
MAX_WINDOWS = 24
MAX_AVAILABLE_WINDOWS = 22
MAX_WINDOW_WALL_SECONDS = 900
MAX_WINDOW_CPU_SECONDS = 900
MAX_WINDOW_OUTPUT_BYTES = 512 * 1024**2
MAX_TOTAL_OUTPUT_BYTES = 8 * 1024**3
MAX_BLIND_ACTIVE_SECONDS = 6 * 60 * 60
MAX_CAMPAIGN_ACTIVE_SECONDS = 36 * 60 * 60
MAX_RSS_BYTES = 4 * 1024**3
MAX_RAW_PER_EXPOSURE = 20_000
MAX_RAW_PER_WINDOW = 120_000
MAX_ELIGIBLE_PER_WINDOW = 120_000
MAX_STATIONARY_GROUPS = 40_000
MAX_SEEDS = 200_000
MAX_VISITED_NODES = 100_000
MAX_FINAL_HYPOTHESES = 10_000
MAX_LINKER_SECONDS = 600
PHASE02_PLAN_SHA256 = "66ecc35fa8cb3cd4d769b815473344b6441bf491594afad14cd34f58e6eee1e2"
SYSTEMD_PROPERTIES = {
    "memory_max_bytes": MAX_RSS_BYTES,
    "cpu_quota_percent": 95,
    "cpu_max_cores": 1,
    "memory_accounting": "cgroup-v2 memory.current, memory.peak, memory.events",
}


class Phase05BlindError(ValueError):
    """Frozen input, execution, sandbox, or resource-policy violation."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _prior_campaign_active_seconds(freeze: dict) -> float:
    value = freeze.get("cumulative_resource_ledger", {}).get("campaign_active_seconds_pre_freeze_a")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Phase05BlindError("cumulative_campaign_active_ledger_invalid")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise Phase05BlindError("cumulative_campaign_active_ledger_invalid")
    return result


def _utcnow() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Phase05BlindError(f"json_unreadable:{path}") from error
    if not isinstance(value, dict):
        raise Phase05BlindError(f"json_not_object:{path}")
    return value


def _artifact(path: Path, root: Path, *, kind: str, media_type: str) -> dict:
    digest, size = sha256_file(path)
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "media_type": media_type,
        "kind": kind,
    }


def _identity_string(row: dict) -> str:
    return "|".join(str(row[key]) for key in ("filefracday", "field", "ccdid", "qid", "filtercode"))


def _parse_frozen_metadata_rows(
    body: bytes, expected_columns: list[str] | None = None
) -> dict[str, dict]:
    """Parse only fields covered by the frozen metadata request contract."""
    try:
        reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    except UnicodeDecodeError as error:
        raise Phase05BlindError("frozen_metadata_response_not_utf8") from error
    required = {
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "filtercode",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
    }
    if (
        not reader.fieldnames
        or len(reader.fieldnames) != len(set(reader.fieldnames))
        or not required.issubset(reader.fieldnames)
        or expected_columns is not None
        and reader.fieldnames != expected_columns
    ):
        raise Phase05BlindError("frozen_metadata_response_columns_invalid")
    parsed: dict[str, dict] = {}
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise Phase05BlindError("frozen_metadata_response_row_width_invalid")
        if any(row.get(name) in (None, "") for name in required):
            raise Phase05BlindError("frozen_metadata_response_required_value_missing")
        normalized = {str(key): str(value) for key, value in row.items()}
        if (
            len(normalized["filefracday"]) != 14
            or not normalized["filefracday"].isdigit()
            or normalized["filtercode"] != "zr"
            or normalized["imgtypecode"] != "o"
        ):
            raise Phase05BlindError("frozen_metadata_response_identity_invalid")
        try:
            int(normalized["pid"])
            int(normalized["field"])
            int(normalized["ccdid"])
            int(normalized["qid"])
            float(normalized["obsjd"])
            float(normalized["exptime"])
        except (TypeError, ValueError) as error:
            raise Phase05BlindError("frozen_metadata_response_typed_value_invalid") from error
        key = _product_key(
            (
                normalized["filefracday"],
                normalized["field"],
                normalized["ccdid"],
                normalized["qid"],
                normalized["filtercode"],
            )
        )
        previous = parsed.get(key)
        if previous is not None and previous != normalized:
            raise Phase05BlindError("frozen_metadata_response_conflicting_duplicate")
        parsed[key] = normalized
    return parsed


def _case_id(window: dict) -> str:
    identity_values = [
        "|".join(str(value) for value in item)
        for item in window["physical_window"]["product_identities"]
    ]
    from indoria.benchmark.selection import neutral_case_id

    return neutral_case_id(identity_values)


def _verify_freeze_a(root: Path) -> tuple[dict, dict, dict, dict]:
    freeze_path = root / FREEZE_A_PATH
    if sha256_file(freeze_path)[0] != FREEZE_A_FILE_SHA256:
        raise Phase05BlindError("freeze_a_file_hash_mismatch")
    freeze = _read_json(freeze_path)
    if (
        freeze.get("freeze_sha256") != FREEZE_A_SHA256
        or _canonical_sha({key: value for key, value in freeze.items() if key != "freeze_sha256"})
        != FREEZE_A_SHA256
    ):
        raise Phase05BlindError("freeze_a_canonical_digest_mismatch")
    if (
        freeze.get("schema_name") != "phase05_blind_observation_freeze_a"
        or freeze.get("campaign_id") != CAMPAIGN_ID
        or freeze.get("status") != "freeze_a_ready_for_private_commitment"
        or freeze.get("plan", {}).get("sha256") != FREEZE_A_PLAN_SHA256
        or freeze.get("plan", {}).get("containing_commit") != FREEZE_A_PLAN_COMMIT
        or freeze.get("roster", {}).get("sha256") != FREEZE_A_ROSTER_SHA256
        or freeze.get("code", {}).get("git_head") != FREEZE_A_CODE_HEAD
        or freeze.get("phase02_config", {}).get("sha256") != PHASE02_CONFIG_SHA256
        or len(freeze.get("ordered_windows", [])) != MAX_WINDOWS
        or freeze.get("candidate_or_truth_data_present") is not False
    ):
        raise Phase05BlindError("freeze_a_contract_invalid")
    progress = _read_json(root / PRODUCT_STATE_PATH)
    if (
        sha256_file(root / PRODUCT_STATE_PATH)[0] != FREEZE_A_PROGRESS_SHA256
        or freeze.get("product_acquisition_progress", {}).get("sha256") != FREEZE_A_PROGRESS_SHA256
    ):
        raise Phase05BlindError("freeze_a_progress_parent_mismatch")
    roster_path = root / ROSTER_PATH
    roster = _read_json(roster_path)
    if sha256_file(roster_path)[0] != FREEZE_A_ROSTER_SHA256:
        raise Phase05BlindError("frozen_roster_hash_mismatch")
    source = _read_json(root / PHASE03_CORPUS_PATH)
    expanded = _read_json(root / EXPANSION_CORPUS_PATH)
    rows, _parents = _metadata_lookup(root, roster)
    if len(rows) != 144:
        raise Phase05BlindError("frozen_metadata_product_population_invalid")
    products = progress.get("products")
    if not isinstance(products, list) or len(products) != 288:
        raise Phase05BlindError("product_progress_population_invalid")
    if freeze.get("product_queue_sha256") != progress.get("queue_sha256"):
        raise Phase05BlindError("freeze_a_product_queue_parent_mismatch")
    return freeze, progress, source, expanded


def _verify_binding(
    root: Path,
    binding_path: Path,
    attestation_path: Path,
    freeze: dict,
    source: dict,
) -> tuple[dict, dict, dict]:
    code = source_identity(root)
    if code["git_dirty"] is not False or not isinstance(code["git_head"], str):
        raise Phase05BlindError("blind_execution_requires_clean_code_head")
    binding = _read_json(binding_path)
    attestation = _read_json(attestation_path)
    binding_body = {key: value for key, value in binding.items() if key != "binding_sha256"}
    if binding.get("binding_sha256") != _sha(binding_body):
        raise Phase05BlindError("execution_binding_digest_mismatch")
    attestation_body = {
        key: value for key, value in attestation.items() if key != "attestation_sha256"
    }
    if attestation.get("attestation_sha256") != _sha(attestation_body):
        raise Phase05BlindError("execution_binding_attestation_digest_mismatch")
    expected = {
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_a_sha256": FREEZE_A_SHA256,
        "freeze_a_progress_sha256": FREEZE_A_PROGRESS_SHA256,
        "freeze_a_roster_selection_sha256": FREEZE_A_ROSTER_SHA256,
        "plan_sha256": FREEZE_A_PLAN_SHA256,
        "roster_sha256": FREEZE_A_ROSTER_SHA256,
        "phase02_config_sha256": PHASE02_CONFIG_SHA256,
        "code_head": code["git_head"],
        "cumulative_resource_ledger_sha256": _sha(freeze["cumulative_resource_ledger"]),
        "product_queue_sha256": freeze["product_queue_sha256"],
    }
    if (
        binding.get("schema_name") != "phase05_freeze_a_blind_execution_binding"
        or binding.get("status") != "authorized_for_blind_execution"
        or any(binding.get(key) != value for key, value in expected.items())
        or binding.get("freeze_a_commitment_commit") != "c363db181718677ebb7b2f803bc10590ecbb2137"
        or binding.get("freeze_a_commitment_unchanged") is not True
        or binding.get("phase02_science_unchanged") is not True
        or binding.get("truth_access_before_freeze_b") is not False
        or binding.get("object_window_selection_changed") is not False
        or binding.get("new_source_requests_authorized") != 0
        or binding.get("resource_ledger_reset") is not False
        or attestation.get("schema_name") != "phase05_freeze_a_blind_execution_binding_attestation"
        or attestation.get("status") != "remote_private_main_verified"
        or attestation.get("binding_sha256") != binding["binding_sha256"]
        or attestation.get("code_head") != code["git_head"]
        or attestation.get("plan_sha256") != FREEZE_A_PLAN_SHA256
        or attestation.get("repository_private") is not True
        or attestation.get("remote_ref") != "refs/heads/main"
        or not isinstance(attestation.get("remote_commit"), str)
        or len(attestation.get("remote_commit", "")) != 40
        or attestation.get("binding_file_sha256") != sha256_file(binding_path)[0]
    ):
        raise Phase05BlindError("execution_binding_contract_invalid")
    config = load_phase02_config(root / PHASE02_CONFIG, root)
    if config.source_sha256 != PHASE02_CONFIG_SHA256:
        raise Phase05BlindError("accepted_phase02_config_changed")
    if source.get("truth_requests") not in (0, None):
        raise Phase05BlindError("metadata_parent_claims_truth_requests")
    return binding, attestation, code


def _request_artifact_for_window(
    root: Path, window: dict, rows_by_key: dict[str, dict], old_corpus: dict, expanded: dict
) -> tuple[dict, dict[str, dict]]:
    """Return the exact retained query response and parsed rows for this window."""
    domain = window["metadata_domain"]
    expected_columns = None
    if domain == "retained_2018":
        request = next(
            (
                item
                for item in old_corpus["requests"]
                if item.get("utc_date") == window["utc_night"]
                and int(item.get("field_id", -1)) == int(window["field_id"])
            ),
            None,
        )
        if request is None or request.get("status") not in {
            "complete_nonempty",
            "complete_empty",
        }:
            raise Phase05BlindError("retained_window_source_metadata_missing")
        response = request.get("response") or {}
        response_path = root / str(response.get("path", ""))
        request_evidence = request.get("request_evidence") or {}
        params = request_evidence.get("canonical_params")
        request_url = request_evidence.get("request_url")
        if not isinstance(params, dict) or not isinstance(request_url, str):
            raise Phase05BlindError("retained_metadata_request_contract_incomplete")
        normalized_attempts = []
        for attempt in request_evidence.get("attempts", []):
            status = attempt.get("status")
            normalized_attempts.append(
                {"attempt": int(attempt["attempt"]), "status": int(status)}
                if status is not None
                else {
                    "attempt": int(attempt["attempt"]),
                    "error": str(attempt.get("error") or "unknown"),
                }
            )
        normalized_request_evidence = {
            "request_url": request_url,
            "canonical_params": params,
            "request_key": request_evidence["request_key"],
            "cache_hit": bool(request_evidence["cache_hit"]),
            "source_service": "irsa_ztf",
            "url": request_evidence["url"],
            "status": int(request_evidence["status"]),
            "response_headers": request_evidence["response_headers"],
            "retrieved_at_utc": request_evidence["retrieved_at_utc"],
            "attempts": normalized_attempts,
        }
        artifact = artifact_record(
            response_path,
            root,
            kind="metadata_csv",
            media_type="text/csv",
            source_service="irsa_ztf",
            request_url=request_url,
            request_params=params,
            retrieved_at_utc=request_evidence["retrieved_at_utc"],
            request_evidence=normalized_request_evidence,
        )
    elif domain == "expanded_2019":
        queue = _read_json(root / "data/derived/phase05/metadata-expansion-v1/request-queue.json")
        source_corpus = _read_json(
            root / "data/derived/phase05/metadata-expansion-v1/normalized-corpus.json"
        )
        selected_rows = [
            rows_by_key[_product_key(identity)]
            for identity in window["physical_window"]["product_identities"]
        ]
        selected_jds = [float(row["obsjd"]) for row in selected_rows]
        candidate_partitions = [
            queued
            for queued in queue.get("requests", [])
            if all(
                float(queued["start_jd"]) <= value < float(queued["end_jd_exclusive"])
                for value in selected_jds
            )
        ]
        request = candidate_partitions[0] if len(candidate_partitions) == 1 else None
        if request is None:
            raise Phase05BlindError("expanded_window_source_partition_missing")
        raw = source_corpus["requests"][int(request["ordinal"])]
        response = raw.get("successful_response") or {}
        response_path = root / str(response.get("path", ""))
        params = request["params"]
        expected_columns = str(params["COLUMNS"]).split(",")
        request_url = request["url"]
        attempts = []
        for item in raw.get("attempts", []):
            if item.get("http_status") is not None:
                attempts.append(
                    {"attempt": int(item["attempt"]), "status": int(item["http_status"])}
                )
            else:
                attempts.append(
                    {
                        "attempt": int(item["attempt"]),
                        "error": str(item.get("error") or item.get("status") or "unknown"),
                    }
                )
        success = next(
            (item for item in raw.get("attempts", []) if item.get("http_status") == 200), None
        )
        if success is None or not attempts or attempts[-1].get("status") != 200:
            raise Phase05BlindError("expanded_metadata_response_not_complete")
        params_key = request_key(request_url, params)
        request_evidence = {
            "request_url": request_url,
            "canonical_params": params,
            "request_key": params_key,
            "cache_hit": False,
            "source_service": "irsa_ztf",
            "url": str(URL(request_url, params=params)),
            "status": 200,
            "response_headers": {str(k): str(v) for k, v in success["response_headers"].items()},
            "retrieved_at_utc": success["finished_at_utc"],
            "attempts": attempts,
        }
        artifact = artifact_record(
            response_path,
            root,
            kind="metadata_csv",
            media_type="text/csv",
            source_service="irsa_ztf",
            request_url=request_url,
            request_params=params,
            retrieved_at_utc=request_evidence["retrieved_at_utc"],
            request_evidence=request_evidence,
        )
    else:
        raise Phase05BlindError("unknown_frozen_metadata_domain")
    validate_artifact_record(artifact)
    expected_response = response if domain == "retained_2018" else raw.get("successful_response")
    response_path = root / artifact["relative_path"]
    if not response_path.is_file() or sha256_file(response_path) != (
        str(expected_response.get("sha256")),
        int(expected_response.get("size_bytes", -1)),
    ):
        raise Phase05BlindError("frozen_metadata_response_hash_mismatch")
    if domain == "retained_2018":
        parsed_rows = (item.row for item in parse_csv(response_path.read_bytes()))
        parsed_by_key = {
            _product_key(
                (
                    row["filefracday"],
                    row["field"],
                    row["ccdid"],
                    row["qid"],
                    row["filtercode"],
                )
            ): row
            for row in parsed_rows
        }
    else:
        parsed_by_key = _parse_frozen_metadata_rows(
            response_path.read_bytes(), expected_columns=expected_columns
        )
    selected = {
        _product_key(identity): rows_by_key[_product_key(identity)]
        for identity in window["physical_window"]["product_identities"]
    }
    for key, expected in selected.items():
        actual = parsed_by_key.get(key)
        if actual is None or actual != expected:
            raise Phase05BlindError("frozen_metadata_row_missing_from_raw_parent")
    return artifact, parsed_by_key


def _product_artifact(
    root: Path,
    product: dict,
    row: dict,
    query_sha256: str,
    progress_product: dict,
) -> dict:
    evidence = progress_product.get("request_evidence") or {}
    request_url = str(product.get("url") or product.get("request_evidence", {}).get("request_url"))
    if evidence.get("status") != 200 or evidence.get("sha256") != product["sha256"]:
        raise Phase05BlindError("successful_product_request_evidence_missing")
    kind = str(product["product_kind"])
    request_record = {
        "request_url": request_url,
        "canonical_params": evidence.get("canonical_params"),
        "request_key": evidence["request_key"],
        "cache_hit": bool(evidence["cache_hit"]),
        "source_service": "irsa_ztf",
        "response_url": str(evidence.get("url") or request_url),
        "status": 200,
        "response_headers": {str(k): str(v) for k, v in evidence["response_headers"].items()},
        "retrieved_at_utc": evidence["retrieved_at_utc"],
        "attempts": [
            {"attempt": int(item["attempt"]), "status": int(item["status"])}
            for item in evidence["attempts"]
        ],
    }
    descriptor = {
        "artifact_id": "sha256:" + str(product["sha256"]),
        "sha256": str(product["sha256"]),
        "size_bytes": int(product["size_bytes"]),
        "path": str(product["path"]),
        "kind": "science_full" if kind == "science" else "mask_full",
        "media_type": "application/fits",
        "source_service": "irsa_ztf",
        "request_url": request_url,
        "request_params": None,
        "retrieved_at_utc": evidence["retrieved_at_utc"],
        "request_evidence": request_record,
        "selected_row_identity": {
            key: str(row[key])
            for key in ("pid", "filefracday", "field", "ccdid", "qid", "filtercode")
        },
        "parent_artifact_ids": ["sha256:" + query_sha256],
    }
    archive_record = {**descriptor, "relative_path": descriptor["path"]}
    archive_record.pop("path")
    validate_artifact_record(archive_record)
    path = root / descriptor["path"]
    if sha256_file(path) != (descriptor["sha256"], descriptor["size_bytes"]):
        raise Phase05BlindError("frozen_science_mask_hash_mismatch")
    if request_url != ScienceExposure(row).product_url_for(kind):
        raise Phase05BlindError("frozen_product_url_row_mismatch")
    return descriptor


def build_observation_set(
    root: Path,
    freeze: dict,
    progress: dict,
    window: dict,
    old_corpus: dict,
    expanded_corpus: dict,
    *,
    code: dict,
) -> dict:
    """Build a Phase 02 input record without inventing a pre-run registration result."""
    window_products = list(window["products"])
    progress_products = [
        item for item in progress["products"] if item["window_id"] == window["window_id"]
    ]
    if len(window_products) != 12 or len(progress_products) != 12:
        raise Phase05BlindError("window_product_parent_count_invalid")
    if any(item.get("status") != "downloaded" for item in window_products):
        raise Phase05BlindError("cannot_build_input_for_unavailable_window")
    roster = _read_json(root / ROSTER_PATH)
    rows_by_identity, _parents = _metadata_lookup(root, roster)
    query_artifact, all_group_rows = _request_artifact_for_window(
        root, window, rows_by_identity, old_corpus, expanded_corpus
    )
    query_sha = query_artifact["sha256"]
    exposures = []
    chosen_keys = set()
    selection_ids = []
    physical = window["physical_window"]
    for exposure_ordinal, identity in enumerate(physical["product_identities"]):
        key = _product_key(identity)
        row = all_group_rows[key]
        if row != rows_by_identity[key]:
            raise Phase05BlindError("raw_metadata_row_disagrees_with_normalized_parent")
        chosen_keys.add(key)
        selection_ids.append(
            [str(row[k]) for k in ("filefracday", "field", "ccdid", "qid", "filtercode")]
        )
        science = next(
            item
            for item in window_products
            if item["exposure_ordinal"] == exposure_ordinal and item["product_kind"] == "science"
        )
        mask = next(
            item
            for item in window_products
            if item["exposure_ordinal"] == exposure_ordinal and item["product_kind"] == "mask"
        )
        progress_science = next(
            item
            for item in progress_products
            if item["exposure_ordinal"] == exposure_ordinal and item["product_kind"] == "science"
        )
        progress_mask = next(
            item
            for item in progress_products
            if item["exposure_ordinal"] == exposure_ordinal and item["product_kind"] == "mask"
        )
        prepared = window["preparation"]["exposures"][exposure_ordinal]
        start_tai_mjd = float(Time(prepared["start_utc"], scale="utc").tai.mjd)
        exposures.append(
            {
                "exposure_id": str(prepared["exposure_id"]),
                "row": row,
                "query_artifact_sha256": query_sha,
                "science": _product_artifact(root, science, row, query_sha, progress_science),
                "mask": _product_artifact(root, mask, row, query_sha, progress_mask),
                "inspection": prepared["inspection"],
                "mask_evidence": prepared["mask_evidence"],
                "quality": prepared["quality"],
                "start_utc": str(prepared["start_utc"]),
                "start_tai_mjd": start_tai_mjd,
                "midpoint_tai_mjd": float(prepared["midpoint_tai_mjd"]),
                "exposure_seconds": float(prepared["exposure_seconds"]),
                "seeing_fwhm_px": float(prepared["seeing_fwhm_px"]),
            }
        )
    first, last = float(exposures[0]["row"]["obsjd"]), float(exposures[-1]["row"]["obsjd"])
    skipped = []
    field_id = str(physical["field_id"])
    detector = physical["detector"]
    for key, row in sorted(
        all_group_rows.items(), key=lambda pair: (float(pair[1]["obsjd"]), pair[0])
    ):
        if (
            key not in chosen_keys
            and str(row["field"]) == field_id
            and int(row["ccdid"]) == int(detector["ccdid"])
            and int(row["qid"]) == int(detector["qid"])
            and row["filtercode"] == "zr"
            and first <= float(row["obsjd"]) <= last
        ):
            skipped.append(
                {
                    "identity": [
                        str(row[k]) for k in ("filefracday", "field", "ccdid", "qid", "filtercode")
                    ],
                    "obsjd": str(row["obsjd"]),
                    "pid": str(row["pid"]),
                }
            )
    config = load_phase02_config(root / PHASE02_CONFIG, root)
    if config.source_sha256 != PHASE02_CONFIG_SHA256:
        raise Phase05BlindError("accepted_phase02_config_hash_mismatch")
    config_artifact = {
        "path": PHASE02_CONFIG.as_posix(),
        "sha256": config.source_sha256,
        "size_bytes": (root / PHASE02_CONFIG).stat().st_size,
        "media_type": "application/toml",
        "kind": "config",
    }
    observation = {
        "schema_name": "observation_set",
        "schema_version": 1,
        "created_at_utc": _utcnow(),
        "status": "success",
        "parents": [{"role": "query_metadata", "sha256": query_sha}],
        "plan_id": "phase-02",
        "plan_sha256": PHASE02_PLAN_SHA256,
        "code_head": code["git_head"],
        "code_dirty": code["git_dirty"],
        "source_inventory": code["source_inventory"],
        "config_sha256": config.normalized_sha256,
        "original_config": config_artifact,
        "selection_config_sha256": _sha(
            {
                "campaign_id": CAMPAIGN_ID,
                "roster_selection_sha256": freeze["roster_selection_sha256"],
                "phase02_config_sha256": PHASE02_CONFIG_SHA256,
            }
        ),
        "temporal_selection": {
            "method": "phase05_frozen_blind_roster_v1",
            "member_count": len(exposures),
            "selected_identities": selection_ids,
            "skipped_intervening": skipped,
        },
        "set_quality": {
            "roi_pixels": 1024,
            "freeze_a_preparation_status": "prepared",
            "freeze_a_fixed_roi_wcs_quality_sha256": _sha(
                window["preparation"]["fixed_roi_wcs_quality"]
            ),
            "registration_status": "computed_by_blind_phase02_execution",
            "registration_scatter_arcsec": None,
            "registration": [],
        },
        "exposures": exposures,
        "query_artifacts": [query_artifact],
    }
    validate_phase02_record(seal_phase02_record(observation), require_success=True)
    verify_blind_payload(observation)
    return seal_phase02_record(observation)


def build_bundles(
    root: Path,
    freeze: dict,
    progress: dict,
    old_corpus: dict,
    expanded_corpus: dict,
    *,
    code: dict,
    bundle_root: Path,
    skip_ordinals: set[int] | None = None,
) -> list[dict]:
    if bundle_root.exists() and any(bundle_root.iterdir()):
        raise Phase05BlindError("bundle_root_already_populated")
    bundle_root.mkdir(parents=True, exist_ok=True)
    records = []
    for ordinal, window in enumerate(freeze["ordered_windows"]):
        case_id = _case_id(window)
        available = window["preparation"].get("status") == "prepared" and all(
            item.get("status") == "downloaded" for item in window["products"]
        )
        if skip_ordinals is not None and ordinal in skip_ordinals:
            records.append(
                {
                    "ordinal": ordinal,
                    "case_id": case_id,
                    "window_id": window["window_id"],
                    "available": available,
                    "bundle_path": None,
                    "bundle_sha256": None,
                    "observation_set_sha256": None,
                    "skipped_for_preserved_attempt": True,
                }
            )
            continue
        if not available:
            records.append(
                {
                    "ordinal": ordinal,
                    "case_id": case_id,
                    "window_id": window["window_id"],
                    "available": False,
                    "bundle_path": None,
                    "bundle_sha256": None,
                    "observation_set_sha256": None,
                }
            )
            continue
        observation = build_observation_set(
            root,
            freeze,
            progress,
            window,
            old_corpus,
            expanded_corpus,
            code=code,
        )
        destination = bundle_root / case_id
        if destination.exists():
            raise Phase05BlindError("window_bundle_already_exists")
        record = export_bundle(
            root,
            destination,
            observation,
            root / PHASE02_CONFIG,
            engine_head=str(code["git_head"]),
            engine_plan_sha256=PHASE02_PLAN_SHA256,
            case_id=case_id,
        )
        manifest_path = destination / "bundle.json"
        _persist_bundle_manifest(manifest_path, record)
        bundle_descriptor = _artifact(
            manifest_path,
            root,
            kind="blind_bundle_manifest",
            media_type="application/json",
        )
        observation_path = destination / record["observation_set"]
        records.append(
            {
                "ordinal": ordinal,
                "case_id": case_id,
                "window_id": window["window_id"],
                "available": True,
                "bundle_path": manifest_path.relative_to(root).as_posix(),
                "bundle_sha256": bundle_descriptor["sha256"],
                "bundle_size_bytes": bundle_descriptor["size_bytes"],
                "bundle_inputs": record["inputs"],
                "observation_set_path": observation_path.relative_to(root).as_posix(),
                "observation_set_sha256": sha256_file(observation_path)[0],
            }
        )
    if (
        len(records) != MAX_WINDOWS
        or sum(bool(item["available"]) for item in records) != MAX_AVAILABLE_WINDOWS
    ):
        raise Phase05BlindError("bundle_roster_count_mismatch")
    if [item["ordinal"] for item in records] != list(range(MAX_WINDOWS)):
        raise Phase05BlindError("bundle_order_changed")
    return records


def _persist_bundle_manifest(manifest_path: Path, record: dict) -> dict:
    """Persist and validate a bundle record without confusing file and record hashes."""
    atomic_json(manifest_path, record)
    persisted = _read_json(manifest_path)
    if persisted != record:
        raise Phase05BlindError("bundle_manifest_roundtrip_mismatch")
    validate_bundle_record(persisted, "blind_bundle")
    return persisted


def _read_cgroup_file(cgroup: Path, name: str) -> str | None:
    try:
        return (cgroup / name).read_text("utf-8").strip()
    except OSError:
        return None


def _systemctl_value(unit: str, property_name: str) -> str | None:
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", f"{unit}.scope", f"-p{property_name}", "--value"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def _cgroup_for_unit(unit: str, *, timeout: float = 3.0) -> tuple[Path, dict[str, str]] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        control_group = _systemctl_value(unit, "ControlGroup")
        if control_group:
            relative = Path(control_group.lstrip("/"))
            cgroup = Path("/sys/fs/cgroup") / relative
            try:
                cgroup.resolve().relative_to(Path("/sys/fs/cgroup").resolve())
            except (OSError, ValueError):
                raise Phase05BlindError("systemd_cgroup_path_escape")
            memory_max = _read_cgroup_file(cgroup, "memory.max")
            cpu_max = _read_cgroup_file(cgroup, "cpu.max")
            if memory_max is not None and cpu_max is not None:
                return cgroup, {"memory_max": memory_max, "cpu_max": cpu_max}
        time.sleep(0.05)
    return None


def _tree_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except FileNotFoundError:
            continue
    return total


def _kill_scope(unit: str) -> None:
    subprocess.run(
        ["systemctl", "--user", "kill", "--kill-who=all", "--signal=SIGKILL", f"{unit}.scope"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )


def _parse_kv_file(value: str | None) -> dict[str, int]:
    if not value:
        return {}
    parsed = {}
    for line in value.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                parsed[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return parsed


def _limited_bwrap(
    bundle: Path,
    output: Path,
    source: Path,
    python: str,
    observation: str,
    run_id: str,
    *,
    active_seconds_before: float,
) -> dict:
    systemd_run = shutil.which("systemd-run")
    if systemd_run is None or shutil.which("systemctl") is None:
        raise Phase05BlindError("fail_closed_resource_controller_unavailable")
    unit = f"phase05-blind-{run_id}"
    prior_state = _systemctl_value(unit, "ActiveState")
    if prior_state == "active":
        raise Phase05BlindError("blind_window_systemd_unit_already_active")
    command = bwrap_command(
        bundle,
        output,
        source,
        python,
        "configs/phase02/detect-link.toml",
        observation,
        run_id,
    )
    clearenv_position = command.index("--unshare-all") + 1
    command[clearenv_position:clearenv_position] = ["--clearenv"]
    separator = command.index("--")
    command[separator:separator] = [
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "LC_ALL",
        "C.UTF-8",
        "--setenv",
        "PYTHONHASHSEED",
        "0",
    ]
    gate_path = output / "logs" / f".{run_id}.resource-control-verified"
    gated_command = [
        "/bin/sh",
        "-c",
        'gate="$1"; shift; while [ ! -e "$gate" ]; do sleep 0.02; done; exec "$@"',
        "phase05-cgroup-gate",
        str(gate_path),
        *command,
    ]
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
    }
    launch_env = {
        **env,
        **{
            key: os.environ[key]
            for key in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR")
            if key in os.environ
        },
    }
    scoped = [
        systemd_run,
        "--user",
        "--scope",
        "--quiet",
        f"--unit={unit}",
        f"--property=MemoryMax={MAX_RSS_BYTES}",
        "--property=MemorySwapMax=0",
        "--property=CPUQuota=95%",
        "--",
        *gated_command,
    ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "runs").mkdir(exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    stdout_path, stderr_path = logs / "stdout.bin", logs / "stderr.bin"
    if (
        stdout_path.exists()
        or stderr_path.exists()
        or gate_path.exists()
        or any((output / "runs").iterdir())
    ):
        raise Phase05BlindError("blind_output_attempt_already_exists")
    start_utc = _utcnow()
    start = time.monotonic()
    process = subprocess.Popen(
        scoped,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=launch_env,
        bufsize=0,
        start_new_session=True,
    )
    assert process.stdout is not None and process.stderr is not None
    os.set_blocking(process.stdout.fileno(), False)
    os.set_blocking(process.stderr.fileno(), False)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    cgroup_info = _cgroup_for_unit(unit)
    if cgroup_info is None:
        _kill_scope(unit)
        process.kill()
        process.wait(timeout=5)
        raise Phase05BlindError("fail_closed_cgroup_limit_not_observable")
    cgroup, effective = cgroup_info
    try:
        memory_max = int(effective["memory_max"])
        quota, period = (int(value) for value in effective["cpu_max"].split())
    except (ValueError, TypeError) as error:
        _kill_scope(unit)
        process.kill()
        process.wait(timeout=5)
        raise Phase05BlindError("fail_closed_cgroup_limit_malformed") from error
    memory_swap_max = _read_cgroup_file(cgroup, "memory.swap.max")
    if (
        memory_max != MAX_RSS_BYTES
        or memory_swap_max != "0"
        or quota <= 0
        or period <= 0
        or quota / period > 1
    ):
        _kill_scope(unit)
        process.kill()
        process.wait(timeout=5)
        raise Phase05BlindError("fail_closed_cgroup_limit_mismatch")
    gate_path.touch(mode=0o600, exist_ok=False)
    baseline_events = _parse_kv_file(_read_cgroup_file(cgroup, "memory.events"))
    last_memory_peak = 0
    last_memory_current = 0
    last_cpu_usec = 0
    cap_failure = None
    stdout_written = stderr_written = 0
    with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
        while selector.get_map() or process.poll() is None:
            elapsed = time.monotonic() - start
            current_events = _parse_kv_file(_read_cgroup_file(cgroup, "memory.events"))
            last_memory_peak = max(
                last_memory_peak,
                int(_read_cgroup_file(cgroup, "memory.peak") or 0),
            )
            last_memory_current = int(_read_cgroup_file(cgroup, "memory.current") or 0)
            cpu_values = _parse_kv_file(_read_cgroup_file(cgroup, "cpu.stat"))
            last_cpu_usec = cpu_values.get("usage_usec", last_cpu_usec)
            if current_events.get("max", 0) > baseline_events.get("max", 0) or current_events.get(
                "oom_kill", 0
            ) > baseline_events.get("oom_kill", 0):
                cap_failure = "rss_cap"
            elif elapsed >= MAX_WINDOW_WALL_SECONDS:
                cap_failure = "wall_deadline"
            elif last_cpu_usec >= MAX_WINDOW_CPU_SECONDS * 1_000_000:
                cap_failure = "cpu_deadline"
            elif active_seconds_before + elapsed >= MAX_CAMPAIGN_ACTIVE_SECONDS:
                cap_failure = "campaign_active_cap"
            elif (
                _tree_size(output / "runs") + stdout_written + stderr_written
                > MAX_WINDOW_OUTPUT_BYTES
            ):
                cap_failure = "per_window_output_cap"
            if cap_failure is not None and process.poll() is None:
                _kill_scope(unit)
            events = selector.select(timeout=0.1)
            for key, _mask in events:
                try:
                    block = os.read(key.fileobj.fileno(), 65_536)
                except BlockingIOError:
                    continue
                if not block:
                    selector.unregister(key.fileobj)
                    continue
                if key.data == "stdout":
                    destination = stdout_file
                    stdout_written += len(block)
                else:
                    destination = stderr_file
                    stderr_written += len(block)
                destination.write(block)
                destination.flush()
            if process.poll() is not None and not events:
                time.sleep(0.01)
        exit_code = process.wait(timeout=5)
    gate_path.unlink(missing_ok=True)
    elapsed = time.monotonic() - start
    final_events = _parse_kv_file(_read_cgroup_file(cgroup, "memory.events"))
    last_memory_peak = max(
        last_memory_peak,
        int(_read_cgroup_file(cgroup, "memory.peak") or 0),
    )
    cpu_values = _parse_kv_file(_read_cgroup_file(cgroup, "cpu.stat"))
    last_cpu_usec = max(last_cpu_usec, cpu_values.get("usage_usec", 0))
    return {
        "status": "success" if exit_code == 0 and cap_failure is None else "failed",
        "failure_code": cap_failure,
        "exit_code": exit_code,
        "started_at_utc": start_utc,
        "finished_at_utc": _utcnow(),
        "elapsed_seconds": elapsed,
        "cpu_seconds": last_cpu_usec / 1_000_000,
        "peak_cgroup_bytes": last_memory_peak,
        "last_cgroup_bytes": last_memory_current,
        "memory_events": final_events,
        "cgroup": str(cgroup),
        "effective_limits": {
            "memory_max_bytes": memory_max,
            "memory_swap_max_bytes": memory_swap_max,
            "cpu_max": effective["cpu_max"],
        },
        "command": scoped,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
    }


def _result_artifacts(output: Path, root: Path) -> list[dict]:
    artifacts = []
    runs = output / "runs"
    if not runs.exists():
        return artifacts
    for path in sorted(runs.rglob("*")):
        if path.is_symlink():
            raise Phase05BlindError("blind_output_symlink_rejected")
        if path.is_file():
            artifacts.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path)[0],
                    "kind": path.name.removesuffix(".json")
                    if path.suffix == ".json"
                    else "background_rms_map",
                    "media_type": "application/json"
                    if path.suffix == ".json"
                    else "application/x-npz",
                    "complete": not path.name.endswith(".tmp"),
                }
            )
    for log in (output / "logs" / "stdout.bin", output / "logs" / "stderr.bin"):
        if log.is_file():
            artifacts.append(
                {
                    "path": log.relative_to(root).as_posix(),
                    "size_bytes": log.stat().st_size,
                    "sha256": sha256_file(log)[0],
                    "kind": "process_stdout" if log.name == "stdout.bin" else "process_stderr",
                    "media_type": "application/octet-stream",
                    "complete": True,
                }
            )
    return artifacts


def _engine_summary(root: Path, output: Path, run_id: str) -> tuple[dict | None, str | None]:
    run_dir = output / "runs/phase02" / run_id
    candidate_path = run_dir / "candidates.json"
    tracklet_path = run_dir / "tracklets.json"
    preparation_path = run_dir / "preparation.json"
    partial = {"stage": "before_preparation", "counts": {}}
    if preparation_path.is_file():
        prep = _read_json(preparation_path)
        partial["stage"] = "prepared"
        partial["usable_exposures"] = len(prep.get("exposures", []))
    if candidate_path.is_file():
        candidates = _read_json(candidate_path)
        counts = candidates.get("extraction_counts", {})
        partial["stage"] = "candidates_written"
        partial["counts"].update(counts)
        by_exposure = Counter(item.get("exposure_id") for item in candidates.get("detections", []))
        partial["raw_detections_by_exposure"] = dict(sorted(by_exposure.items()))
        partial["stationary_group_count"] = len(candidates.get("stationary_groups", []))
        partial["ambiguous_stationary_matches"] = len(
            candidates.get("ambiguous_stationary_matches", [])
        )
        partial["raw_detection_count"] = len(candidates.get("detections", []))
        partial["eligible_detection_count"] = int(counts.get("eligible", 0))
    if tracklet_path.is_file():
        tracklets = _read_json(tracklet_path)
        link_counts = tracklets.get("counts", {})
        partial["stage"] = "tracklets_written"
        partial["linker_counts"] = link_counts
        partial["accepted_tracklets"] = len(tracklets.get("tracklets", []))
        partial["ambiguous_tracklets"] = sum(
            item.get("conflict_group") is not None for item in tracklets.get("tracklets", [])
        )
    failures = []
    if not candidate_path.is_file():
        cap_path = run_dir / "linker-capacity-failure.json"
        if cap_path.is_file():
            failures.append("linker_capacity")
    elif not tracklet_path.is_file():
        failures.append("tracklet_output_missing")
    if partial.get("raw_detection_count", 0) > MAX_RAW_PER_WINDOW:
        failures.append("raw_detections_per_window_cap")
    if any(
        value > MAX_RAW_PER_EXPOSURE
        for value in partial.get("raw_detections_by_exposure", {}).values()
    ):
        failures.append("raw_detections_per_exposure_cap")
    if partial.get("eligible_detection_count", 0) > MAX_ELIGIBLE_PER_WINDOW:
        failures.append("eligible_detections_per_window_cap")
    if partial.get("stationary_group_count", 0) > MAX_STATIONARY_GROUPS:
        failures.append("stationary_group_cap")
    link_counts = partial.get("linker_counts", {})
    if int(link_counts.get("seed_pairs", 0)) > MAX_SEEDS:
        failures.append("seed_pair_cap")
    if (
        int(link_counts.get("visited_hypothesis_nodes", link_counts.get("active_hypotheses", 0)))
        > MAX_VISITED_NODES
    ):
        failures.append("visited_hypothesis_cap")
    if int(link_counts.get("final_hypotheses", 0)) > MAX_FINAL_HYPOTHESES:
        failures.append("final_hypothesis_cap")
    if float(link_counts.get("linker_elapsed_seconds", 0)) > MAX_LINKER_SECONDS:
        failures.append("linker_deadline")
    return partial, ";".join(failures) if failures else None


def _run_one(
    root: Path,
    window: dict,
    bundle_row: dict,
    *,
    code: dict,
    execution_root: Path,
    active_seconds_before: float,
    progress: dict,
) -> dict:
    case_id = bundle_row["case_id"]
    bundle_manifest = root / bundle_row["bundle_path"]
    bundle = validate_bundle_record(_read_json(bundle_manifest), "blind_bundle")
    if bundle["case_id"] != case_id or bundle["engine_head"] != code["git_head"]:
        raise Phase05BlindError("blind_bundle_code_or_case_mismatch")
    bundle_root = bundle_manifest.parent
    for artifact in bundle["inputs"]:
        path = bundle_root / artifact["path"]
        if sha256_file(path) != (artifact["sha256"], artifact["size_bytes"]):
            raise Phase05BlindError("blind_bundle_input_hash_mismatch")
    if any(path.is_symlink() for path in bundle_root.rglob("*")):
        raise Phase05BlindError("blind_bundle_contains_symlink")
    if bundle.get("case_id") != case_id:
        raise Phase05BlindError("blind_neutral_id_mismatch")
    output = execution_root / "outputs" / case_id
    run_id = f"phase05-{case_id}"
    state = next(item for item in progress["windows"] if item["case_id"] == case_id)
    if state.get("attempt_count", 0) != 0 or state.get("status") != "ready":
        raise Phase05BlindError("blind_case_not_freshly_ready")
    state.update(
        {
            "status": "started",
            "attempt_count": 1,
            "started_at_utc": _utcnow(),
            "run_id": run_id,
        }
    )
    atomic_json(execution_root / "progress.json", progress)
    process = _limited_bwrap(
        bundle_root,
        output,
        root,
        str(root / ".venv/bin/python"),
        bundle["observation_set"],
        run_id,
        active_seconds_before=active_seconds_before,
    )
    stdout = (root / process["stdout_path"]).read_bytes()
    response = None
    response_error = None
    if process["status"] == "success":
        try:
            response = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            response_error = f"runner_stdout_invalid:{type(error).__name__}"
    if response is not None and response.get("status") != "success":
        response_error = str(response.get("error", "engine_failed"))
    manifest = None
    if response is not None and response.get("status") == "success":
        try:
            observation_path = bundle_root / bundle["observation_set"]
            observation_set = validate_phase02_record(
                _read_json(observation_path), require_success=True
            )
            observation_sha = sha256_file(observation_path)[0]
            engine_result = response["result"]
            manifest = validate_phase02_record(engine_result["manifest"], require_success=True)
            if (
                manifest.get("schema_name") != "motion_run"
                or manifest.get("status") != "success"
                or manifest.get("command") != "detect-link"
                or manifest.get("config_sha256") != observation_set["config_sha256"]
                or manifest.get("plan_sha256") != PHASE02_PLAN_SHA256
                or manifest.get("code_head") not in (None, code["git_head"])
                or manifest.get("parents")
                != [{"role": "observation_set", "sha256": observation_sha}]
            ):
                raise ValueError("blind_engine_manifest_contract_invalid")
            for artifact in manifest["outputs"]:
                virtual = Path(artifact["path"])
                if (
                    virtual.is_absolute()
                    or ".." in virtual.parts
                    or len(virtual.parts) < 3
                    or virtual.parts[:2] != ("output", "runs")
                ):
                    raise ValueError("blind_output_path_outside_run_mount")
                path = output.joinpath(*virtual.parts[1:]).resolve(strict=True)
                path.relative_to(output.resolve())
                if path.is_symlink() or sha256_file(path) != (
                    artifact["sha256"],
                    artifact["size_bytes"],
                ):
                    raise ValueError("blind_output_artifact_hash_mismatch")
        except (KeyError, OSError, TypeError, ValueError) as error:
            response_error = f"engine_output_invalid:{type(error).__name__}"
    summary, capacity_failure = _engine_summary(root, output, run_id)
    artifacts = _result_artifacts(output, root)
    output_bytes = sum(int(item["size_bytes"]) for item in artifacts)
    if output_bytes > MAX_WINDOW_OUTPUT_BYTES and process["failure_code"] is None:
        process["failure_code"] = "per_window_output_cap"
    if process["status"] == "success" and response_error is None and capacity_failure is None:
        status, failure_code = "success", None
    else:
        status = "failed"
        failure_code = (
            process["failure_code"]
            or capacity_failure
            or response_error
            or f"exit_{process['exit_code']}"
        )
    record = {
        "schema_name": "phase05_blind_window_result",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "case_id": case_id,
        "ordinal": int(window["ordinal"]),
        "window_id": window["window_id"],
        "status": status,
        "failure_code": failure_code,
        "failure_stage": None if status == "success" else (summary or {}).get("stage", "runner"),
        "bundle": {
            "path": bundle_row["bundle_path"],
            "sha256": bundle_row["bundle_sha256"],
            "size_bytes": bundle_row["bundle_size_bytes"],
        },
        "observation_set_sha256": bundle_row["observation_set_sha256"],
        "process": {
            key: value
            for key, value in process.items()
            if key not in {"stdout_path", "stderr_path"}
        }
        | {
            "network_namespace": "bwrap-unshare-all",
            "truth_or_evaluator_vault_mounted": False,
            "catalog_client_imports": False,
            "output_mount_only_writable": True,
            "environment_whitelist": ["PATH", "LANG", "LC_ALL", "PYTHONHASHSEED"],
        },
        "summary": summary,
        "output_bytes": output_bytes,
        "artifacts": artifacts,
        "truth_access": False,
    }
    sealed = {**record, "record_sha256": _sha(record)}
    result_path = execution_root / "results" / f"{case_id}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(result_path, sealed)
    state.update(
        {
            "status": status,
            "failure_code": failure_code,
            "result_path": result_path.relative_to(root).as_posix(),
            "result_sha256": sha256_file(result_path)[0],
            "output_bytes": output_bytes,
            "active_seconds": float(process["elapsed_seconds"]),
        }
    )
    atomic_json(execution_root / "progress.json", progress)
    return sealed


def _validate_blind_result(result: dict) -> dict:
    body = {key: value for key, value in result.items() if key != "record_sha256"}
    if result.get("schema_name") != "phase05_blind_window_result" or result.get(
        "record_sha256"
    ) != _sha(body):
        raise Phase05BlindError("blind_window_result_digest_invalid")
    if result.get("truth_access") is not False:
        raise Phase05BlindError("blind_window_truth_access_flag_invalid")
    return result


def _load_preserved_partial_run(
    root: Path,
    execution_root: Path,
    freeze: dict,
    binding: dict,
    code: dict,
) -> tuple[list[dict], dict, dict[str, dict], float, int, list[dict]]:
    """Resume this exact pre-Freeze-B parser failure without rerunning prior cases."""
    contract = binding.get("resume_from_partial_execution")
    expected_contract = {
        "progress_path": "data/derived/phase05/blind-v1-execution-v3/progress.json",
        "progress_sha256": "a23c012366046b8bf31679044ff778e16966e7d64b20e49a984bc132af1267b7",
        "snapshot_path": "data/derived/phase05/blind-v1-execution-v3/pre-continuation-progress.json",
        "snapshot_sha256": "a23c012366046b8bf31679044ff778e16966e7d64b20e49a984bc132af1267b7",
        "previous_code_head": "5240145951d1f64714bfb90c1cfe998415d02bad",
        "previous_binding_sha256": "ba50ec3c1b3cc7e1ffdd407e463828e82596837098c486185fd706f95161878f",
        "previous_binding_attestation_sha256": "b08bb6f35ebec450fdd38db295164a0053224ae1c9766d8a56bc8e8de58a9617",
        "preexisting_result_ordinals": [0, 1],
        "unattempted_unavailable_ordinals": [2, 3],
        "next_unattempted_available_ordinal": 4,
        "no_prior_case_rerun": True,
    }
    if contract != expected_contract:
        raise Phase05BlindError("partial_run_continuation_contract_mismatch")
    progress_path = execution_root / "progress.json"
    snapshot_path = root / contract["snapshot_path"]
    if (
        not progress_path.is_file()
        or progress_path.is_symlink()
        or sha256_file(progress_path)[0] != contract["progress_sha256"]
        or not snapshot_path.is_file()
        or snapshot_path.is_symlink()
        or sha256_file(snapshot_path)[0] != contract["snapshot_sha256"]
        or snapshot_path.read_bytes() != progress_path.read_bytes()
    ):
        raise Phase05BlindError("partial_run_progress_snapshot_mismatch")
    progress = _read_json(progress_path)
    if (
        progress.get("status") != "ready_for_one_pass"
        or progress.get("campaign_id") != CAMPAIGN_ID
        or progress.get("freeze_a_sha256") != FREEZE_A_SHA256
        or progress.get("execution_binding_sha256") != contract["previous_binding_sha256"]
        or progress.get("code_head") != contract["previous_code_head"]
        or progress.get("network_and_truth_access") is not False
        or len(progress.get("windows", [])) != MAX_WINDOWS
    ):
        raise Phase05BlindError("partial_run_progress_parent_mismatch")
    old_states = progress["windows"]
    if [int(item.get("ordinal", -1)) for item in old_states] != list(range(MAX_WINDOWS)):
        raise Phase05BlindError("partial_run_progress_order_invalid")
    bundle_rows: list[dict] = []
    previous_results: dict[str, dict] = {}
    previous_active = 0.0
    previous_output_bytes = 0
    for ordinal, (window, state) in enumerate(
        zip(freeze["ordered_windows"], old_states, strict=True)
    ):
        case_id = _case_id(window)
        available = window["preparation"].get("status") == "prepared" and all(
            item.get("status") == "downloaded" for item in window["products"]
        )
        if (
            int(window["ordinal"]) != ordinal
            or state.get("case_id") != case_id
            or state.get("window_id") != window["window_id"]
        ):
            raise Phase05BlindError("partial_run_case_order_or_identity_mismatch")
        if available:
            bundle_path_value = state.get("bundle_path")
            bundle_path = root / str(bundle_path_value or "")
            bundle_root = bundle_path.parent
            if (
                not isinstance(bundle_path_value, str)
                or bundle_path.is_symlink()
                or not bundle_path.is_file()
                or sha256_file(bundle_path)[0] != state.get("bundle_sha256")
            ):
                raise Phase05BlindError("partial_run_bundle_parent_mismatch")
            bundle_record = _read_json(bundle_path)
            validate_bundle_record(bundle_record, "blind_bundle")
            if (
                bundle_record.get("case_id") != case_id
                or bundle_record.get("engine_head") != contract["previous_code_head"]
                or bundle_record.get("engine_plan_sha256") != PHASE02_PLAN_SHA256
            ):
                raise Phase05BlindError("partial_run_bundle_identity_mismatch")
            for item in bundle_record["inputs"]:
                rel = Path(item["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise Phase05BlindError("partial_run_bundle_input_path_invalid")
                item_path = bundle_root / rel
                if (
                    item_path.is_symlink()
                    or not item_path.is_file()
                    or sha256_file(item_path) != (str(item["sha256"]), int(item["size_bytes"]))
                ):
                    raise Phase05BlindError("partial_run_bundle_input_hash_mismatch")
            observation_path = bundle_root / bundle_record["observation_set"]
            bundle_rows.append(
                {
                    "ordinal": ordinal,
                    "case_id": case_id,
                    "window_id": window["window_id"],
                    "available": True,
                    "bundle_path": bundle_path.relative_to(root).as_posix(),
                    "bundle_sha256": sha256_file(bundle_path)[0],
                    "bundle_size_bytes": bundle_path.stat().st_size,
                    "bundle_inputs": bundle_record["inputs"],
                    "observation_set_path": observation_path.relative_to(root).as_posix(),
                    "observation_set_sha256": sha256_file(observation_path)[0],
                }
            )
            if ordinal in contract["preexisting_result_ordinals"]:
                result_path_value = state.get("result_path")
                result_path = root / str(result_path_value or "")
                if (
                    state.get("status") != "failed"
                    or state.get("attempt_count") != 1
                    or not isinstance(result_path_value, str)
                    or result_path.is_symlink()
                    or not result_path.is_file()
                    or sha256_file(result_path)[0] != state.get("result_sha256")
                ):
                    raise Phase05BlindError("partial_run_prior_result_missing_or_changed")
                result = _validate_blind_result(_read_json(result_path))
                if (
                    result.get("ordinal") != ordinal
                    or result.get("case_id") != case_id
                    or result.get("window_id") != window["window_id"]
                    or result.get("failure_code") != "exit_5"
                    or result.get("failure_stage") != "before_preparation"
                    or result.get("truth_access") is not False
                    or result.get("process", {}).get("network_namespace") != "bwrap-unshare-all"
                    or result.get("process", {}).get("truth_or_evaluator_vault_mounted")
                    is not False
                    or result.get("process", {}).get("catalog_client_imports") is not False
                    or result.get("process", {}).get("effective_limits", {}).get("memory_max_bytes")
                    != MAX_RSS_BYTES
                ):
                    raise Phase05BlindError("partial_run_prior_result_contract_mismatch")
                if result.get("bundle") != {
                    "path": bundle_rows[-1]["bundle_path"],
                    "sha256": bundle_rows[-1]["bundle_sha256"],
                    "size_bytes": bundle_rows[-1]["bundle_size_bytes"],
                }:
                    raise Phase05BlindError("partial_run_prior_result_bundle_mismatch")
                for artifact in result.get("artifacts", []):
                    artifact_path = Path(str(artifact.get("path", "")))
                    if artifact_path.is_absolute() or ".." in artifact_path.parts:
                        raise Phase05BlindError("partial_run_result_artifact_path_invalid")
                    actual = root / artifact_path
                    if (
                        actual.is_symlink()
                        or not actual.is_file()
                        or sha256_file(actual)
                        != (str(artifact.get("sha256")), int(artifact.get("size_bytes", -1)))
                    ):
                        raise Phase05BlindError("partial_run_result_artifact_hash_mismatch")
                prior_out_dir = execution_root / "outputs" / case_id
                actual_files = {
                    item.resolve().relative_to(root.resolve()).as_posix()
                    for item in prior_out_dir.rglob("*")
                    if item.is_file() and not item.is_symlink()
                }
                recorded_files = {item["path"] for item in result.get("artifacts", [])}
                if actual_files != recorded_files:
                    raise Phase05BlindError("partial_run_result_output_inventory_mismatch")
                previous_results[case_id] = result
                previous_active += float(result["process"]["elapsed_seconds"])
                previous_output_bytes += int(result["output_bytes"])
                state["execution_code_head"] = contract["previous_code_head"]
                state["execution_binding_sha256"] = contract["previous_binding_sha256"]
                state["execution_attempted"] = True
            else:
                if (
                    state.get("status") != "ready"
                    or state.get("attempt_count") != 0
                    or state.get("result_path") is not None
                ):
                    raise Phase05BlindError("partial_run_unexpected_available_attempt")
                state["execution_code_head"] = None
                state["execution_binding_sha256"] = None
                state["execution_attempted"] = False
        else:
            if (
                state.get("status") != "product_unavailable"
                or state.get("attempt_count") != 0
                or state.get("result_path") is not None
                or state.get("bundle_path") is not None
            ):
                raise Phase05BlindError("partial_run_unexpected_unavailable_attempt")
            bundle_rows.append(
                {
                    "ordinal": ordinal,
                    "case_id": case_id,
                    "window_id": window["window_id"],
                    "available": False,
                    "bundle_path": None,
                    "bundle_sha256": None,
                    "observation_set_sha256": None,
                }
            )
            state["execution_code_head"] = None
            state["execution_binding_sha256"] = None
            state["execution_attempted"] = False
    if sorted(int(item["ordinal"]) for item in old_states if item.get("attempt_count") == 1) != [
        0,
        1,
    ]:
        raise Phase05BlindError("partial_run_attempt_population_mismatch")
    segments = [
        {
            "ordinals": [0, 1],
            "code_head": contract["previous_code_head"],
            "binding_sha256": contract["previous_binding_sha256"],
            "attestation_sha256": contract["previous_binding_attestation_sha256"],
            "outcome": "preparation_validation_failures_preserved",
            "rerun": False,
        },
        {
            "ordinals": list(range(2, MAX_WINDOWS)),
            "code_head": code["git_head"],
            "binding_sha256": binding["binding_sha256"],
            "outcome": "continued_frozen_order_once",
            "pre_freeze_unavailable_ordinals": [2, 3],
            "rerun": False,
        },
    ]
    progress.update(
        {
            "status": "resuming_pre_freeze_one_pass",
            "original_progress_sha256": contract["progress_sha256"],
            "preexisting_blind_active_seconds": previous_active,
            "preexisting_blind_output_bytes": previous_output_bytes,
            "execution_binding_sha256": binding["binding_sha256"],
            "code_head": code["git_head"],
            "execution_segments": segments,
            "active_seconds": previous_active,
            "output_bytes": previous_output_bytes,
            "resumed_at_utc": _utcnow(),
        }
    )
    for state in progress["windows"]:
        state.setdefault("execution_attempted", False)
    progress_path.write_bytes(_canonical_json(progress) + b"\n")
    return bundle_rows, progress, previous_results, previous_active, previous_output_bytes, segments


def _load_preserved_runner_failure_run(
    root: Path,
    execution_root: Path,
    freeze: dict,
    binding: dict,
    code: dict,
    fresh_bundle_rows: list[dict],
) -> tuple[list[dict], dict, dict[str, dict], float, int, list[dict]]:
    """Continue only never-started rows after an immutable pre-bwrap runner failure."""
    contract = binding.get("resume_after_pre_bwrap_runner_failure")
    expected_contract = {
        "prior_output_root": "data/derived/phase05/blind-v1-execution-v3",
        "prior_freeze_b_path": "data/derived/phase05/blind-v1-execution-v3/freeze-b.json",
        "prior_freeze_b_file_sha256": "df920efe150cf6f2e24ed07aa2a1d3ed55a0d0ab253f3d1456d254400093401b",
        "prior_freeze_b_sha256": "53a8d7a4c004770be864891410725ceedb1aff566f2e1f17b4f3c3b0ad0cdbc8",
        "prior_progress_path": "data/derived/phase05/blind-v1-execution-v3/progress.json",
        "prior_progress_sha256": "d9f213aff4e92c5f5349d195c986285a062fc2d7af449c055aac0502ce39a3ea",
        "prior_code_head": "0adc6ad368df69ad80a639705db11ae17ef4b588",
        "prior_binding_sha256": "e7e029df5815a205c46d971e130a057858cecddcb532a9a36d7858f858798f6b",
        "prior_binding_attestation_sha256": "a4303b7e1b8775cdeb3c00dd3300285fa083ca9b01e1655704df70f861bbaf37",
        "already_attempted_ordinals": [0, 1, 4],
        "unavailable_ordinals": [2, 3],
        "not_started_ordinals": list(range(5, MAX_WINDOWS)),
        "next_eligible_ordinal": 5,
        "no_prior_case_rerun": True,
        "prior_freeze_b_uncommitted_before_truth": True,
    }
    if contract != expected_contract:
        raise Phase05BlindError("runner_failure_continuation_contract_mismatch")
    if len(fresh_bundle_rows) != MAX_WINDOWS or [
        row["ordinal"] for row in fresh_bundle_rows
    ] != list(range(MAX_WINDOWS)):
        raise Phase05BlindError("runner_failure_fresh_bundle_order_invalid")
    if any(
        (execution_root / name).exists()
        for name in ("progress.json", "results", "outputs", "freeze-b.json")
    ):
        raise Phase05BlindError("runner_failure_continuation_root_already_started")
    prior_freeze_path = root / contract["prior_freeze_b_path"]
    prior_progress_path = root / contract["prior_progress_path"]
    if (
        prior_freeze_path.is_symlink()
        or not prior_freeze_path.is_file()
        or sha256_file(prior_freeze_path)[0] != contract["prior_freeze_b_file_sha256"]
        or prior_progress_path.is_symlink()
        or not prior_progress_path.is_file()
        or sha256_file(prior_progress_path)[0] != contract["prior_progress_sha256"]
    ):
        raise Phase05BlindError("runner_failure_prior_freeze_or_progress_changed")
    prior_freeze_b = _read_json(prior_freeze_path)
    prior_body = {key: value for key, value in prior_freeze_b.items() if key != "freeze_b_sha256"}
    if (
        prior_freeze_b.get("freeze_b_sha256") != contract["prior_freeze_b_sha256"]
        or _sha(prior_body) != contract["prior_freeze_b_sha256"]
        or prior_freeze_b.get("parent_freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or prior_freeze_b.get("parent_freeze_a_sha256") != FREEZE_A_SHA256
        or prior_freeze_b.get("code_head") != contract["prior_code_head"]
        or prior_freeze_b.get("execution_binding_sha256") != contract["prior_binding_sha256"]
        or prior_freeze_b.get("truth_access") is not False
        or prior_freeze_b.get("resource_totals", {}).get("truth_requests") != 0
        or len(prior_freeze_b.get("ordered_cases", [])) != MAX_WINDOWS
    ):
        raise Phase05BlindError("runner_failure_prior_freeze_contract_invalid")
    prior_progress = _read_json(prior_progress_path)
    if (
        prior_progress.get("status") != "complete_one_pass"
        or prior_progress.get("campaign_id") != CAMPAIGN_ID
        or prior_progress.get("freeze_a_sha256") != FREEZE_A_SHA256
        or prior_progress.get("code_head") != contract["prior_code_head"]
        or prior_progress.get("execution_binding_sha256") != contract["prior_binding_sha256"]
        or prior_progress.get("network_and_truth_access") is not False
        or len(prior_progress.get("windows", [])) != MAX_WINDOWS
    ):
        raise Phase05BlindError("runner_failure_prior_progress_contract_invalid")

    execution_root.mkdir(parents=True, exist_ok=True)
    prior_results: dict[str, dict] = {}
    bundle_rows = list(fresh_bundle_rows)
    states: list[dict] = []
    copied_active = 0.0
    copied_output_bytes = 0
    prior_cases = prior_freeze_b["ordered_cases"]
    prior_states = prior_progress["windows"]
    for ordinal, (window, old_case, old_state, fresh_row) in enumerate(
        zip(freeze["ordered_windows"], prior_cases, prior_states, fresh_bundle_rows, strict=True)
    ):
        case_id = _case_id(window)
        if (
            ordinal != int(window["ordinal"])
            or int(old_case.get("ordinal", -1)) != ordinal
            or int(old_state.get("ordinal", -1)) != ordinal
            or old_case.get("case_id") != case_id
            or old_state.get("case_id") != case_id
            or old_case.get("window_id") != window["window_id"]
            or old_state.get("window_id") != window["window_id"]
        ):
            raise Phase05BlindError("runner_failure_prior_case_order_invalid")
        if ordinal in (0, 1, 2, 3, 4):
            result_path_value = old_state.get("result_path")
            result_path = root / str(result_path_value or "")
            if (
                not isinstance(result_path_value, str)
                or result_path.is_symlink()
                or not result_path.is_file()
                or sha256_file(result_path)[0] != old_state.get("result_sha256")
                or old_case.get("result_path") != result_path_value
                or old_case.get("result_sha256") != old_state.get("result_sha256")
            ):
                raise Phase05BlindError("runner_failure_preserved_result_missing_or_changed")
            result_bytes = result_path.read_bytes()
            result = _validate_blind_result(_read_json(result_path))
            if (
                result.get("ordinal") != ordinal
                or result.get("case_id") != case_id
                or result.get("window_id") != window["window_id"]
                or result.get("truth_access") is not False
            ):
                raise Phase05BlindError("runner_failure_preserved_result_identity_invalid")
            if ordinal in (0, 1):
                process = result.get("process", {})
                if (
                    result.get("failure_code") != "exit_5"
                    or result.get("failure_stage") != "before_preparation"
                    or process.get("network_namespace") != "bwrap-unshare-all"
                    or process.get("truth_or_evaluator_vault_mounted") is not False
                    or process.get("catalog_client_imports") is not False
                    or process.get("effective_limits", {}).get("memory_max_bytes") != MAX_RSS_BYTES
                    or process.get("effective_limits", {}).get("memory_swap_max_bytes") != "0"
                    or old_state.get("attempt_count") != 1
                ):
                    raise Phase05BlindError("runner_failure_prior_sandbox_result_invalid")
            elif ordinal in (2, 3):
                if (
                    result.get("failure_code") != "freeze_a_product_unavailable"
                    or old_state.get("attempt_count") != 0
                ):
                    raise Phase05BlindError("runner_failure_prior_unavailable_result_invalid")
            else:
                if (
                    result.get("failure_code") != "runner_boundary:Phase05BlindError"
                    or result.get("failure_stage") != "runner_boundary"
                    or result.get("failure_detail") != "blind_bundle_code_or_case_mismatch"
                    or result.get("process", {}).get("network_namespace")
                    != "not_verified_runner_failure"
                    or result.get("process", {}).get("attempt_count") != 1
                    or result.get("artifacts") != []
                    or old_state.get("attempt_count") != 1
                ):
                    raise Phase05BlindError("runner_failure_prior_pre_bwrap_result_invalid")
            copied_path = execution_root / "results" / f"{case_id}.json"
            copied_path.parent.mkdir(parents=True, exist_ok=True)
            copied_path.write_bytes(result_bytes)
            prior_results[case_id] = result
            if result.get("process", {}).get("elapsed_seconds") is not None:
                copied_active += float(result["process"]["elapsed_seconds"])
            copied_output_bytes += int(result.get("output_bytes", 0))
            state = {
                "ordinal": ordinal,
                "case_id": case_id,
                "window_id": window["window_id"],
                "status": result["status"],
                "failure_code": result.get("failure_code"),
                "attempt_count": int(old_state.get("attempt_count", 0)),
                "result_path": copied_path.relative_to(root).as_posix(),
                "result_sha256": sha256_file(copied_path)[0],
                "output_bytes": int(result.get("output_bytes", 0)),
                "active_seconds": float(result.get("process", {}).get("elapsed_seconds", 0.0)),
                "execution_code_head": old_case.get("execution_provenance", {}).get("code_head"),
                "execution_binding_sha256": old_case.get("execution_provenance", {}).get(
                    "binding_sha256"
                ),
                "execution_attempted": int(old_state.get("attempt_count", 0)) > 0,
            }
            if ordinal in (0, 1, 4):
                old_bundle = old_case.get("bundle")
                if not isinstance(old_bundle, dict):
                    raise Phase05BlindError("runner_failure_prior_bundle_missing")
                old_bundle_path = root / str(old_bundle.get("path", ""))
                if (
                    old_bundle_path.is_symlink()
                    or not old_bundle_path.is_file()
                    or sha256_file(old_bundle_path)[0] != old_bundle.get("sha256")
                    or old_bundle_path.stat().st_size != int(old_bundle.get("size_bytes", -1))
                ):
                    raise Phase05BlindError("runner_failure_prior_bundle_changed")
                old_bundle_record = validate_bundle_record(
                    _read_json(old_bundle_path), "blind_bundle"
                )
                if old_bundle_record.get("case_id") != case_id:
                    raise Phase05BlindError("runner_failure_prior_bundle_case_invalid")
                observation_path = old_bundle_path.parent / old_bundle_record["observation_set"]
                bundle_rows[ordinal] = {
                    "ordinal": ordinal,
                    "case_id": case_id,
                    "window_id": window["window_id"],
                    "available": True,
                    "bundle_path": old_bundle_path.relative_to(root).as_posix(),
                    "bundle_sha256": old_bundle["sha256"],
                    "bundle_size_bytes": int(old_bundle["size_bytes"]),
                    "bundle_inputs": old_bundle_record["inputs"],
                    "observation_set_path": observation_path.relative_to(root).as_posix(),
                    "observation_set_sha256": old_case["observation_set_sha256"],
                }
            else:
                if old_case.get("bundle") is not None:
                    raise Phase05BlindError("runner_failure_unavailable_bundle_invalid")
                bundle_rows[ordinal] = fresh_row
            states.append(state)
        elif ordinal in range(5, MAX_WINDOWS):
            if (
                old_state.get("attempt_count") != 0
                or old_state.get("status") != "failed"
                or old_case.get("failure_stage") != "not_started_campaign_cap"
                or old_case.get("network_namespace") != "not_started"
                or old_case.get("truth_access") is not False
                or fresh_row.get("available") is not True
                or fresh_row.get("skipped_for_preserved_attempt") is True
            ):
                raise Phase05BlindError("runner_failure_not_started_window_contract_invalid")
            state = {
                "ordinal": ordinal,
                "case_id": case_id,
                "window_id": window["window_id"],
                "status": "ready",
                "failure_code": None,
                "attempt_count": 0,
                "bundle_path": fresh_row["bundle_path"],
                "bundle_sha256": fresh_row["bundle_sha256"],
                "execution_code_head": None,
                "execution_binding_sha256": None,
                "execution_attempted": False,
            }
            if fresh_row.get("bundle_path") is None:
                raise Phase05BlindError("runner_failure_unattempted_bundle_missing")
            states.append(state)
        else:
            raise Phase05BlindError("runner_failure_unexpected_queue_ordinal")

    segments = [
        {
            "ordinals": [0, 1],
            "code_head": "5240145951d1f64714bfb90c1cfe998415d02bad",
            "binding_sha256": "ba50ec3c1b3cc7e1ffdd407e463828e82596837098c486185fd706f95161878f",
            "attestation_sha256": "b08bb6f35ebec450fdd38db295164a0053224ae1c9766d8a56bc8e8de58a9617",
            "outcome": "one_time_preparation_validation_failures_preserved",
            "sandbox_started": True,
            "rerun": False,
        },
        {
            "ordinals": [2, 3],
            "code_head": None,
            "binding_sha256": None,
            "outcome": "freeze_a_products_unavailable",
            "sandbox_started": False,
            "rerun": False,
        },
        {
            "ordinals": [4],
            "code_head": contract["prior_code_head"],
            "binding_sha256": contract["prior_binding_sha256"],
            "attestation_sha256": contract["prior_binding_attestation_sha256"],
            "outcome": "one_time_pre_bwrap_bundle_identity_failure_preserved",
            "sandbox_started": False,
            "rerun": False,
        },
        {
            "ordinals": list(range(5, MAX_WINDOWS)),
            "code_head": code["git_head"],
            "binding_sha256": binding["binding_sha256"],
            "outcome": "continue_each_unattempted_available_row_in_frozen_order",
            "run_order": list(range(5, MAX_WINDOWS)),
            "rerun": False,
        },
    ]
    progress = {
        "schema_name": "phase05_blind_execution_progress",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "resuming_after_preserved_pre_bwrap_runner_failure",
        "freeze_a_sha256": FREEZE_A_SHA256,
        "execution_binding_sha256": binding["binding_sha256"],
        "code_head": code["git_head"],
        "network_and_truth_access": False,
        "preexisting_campaign_active_seconds": _prior_campaign_active_seconds(freeze),
        "preexisting_blind_active_seconds": copied_active,
        "preexisting_blind_output_bytes": copied_output_bytes,
        "original_failed_freeze_b_file_sha256": contract["prior_freeze_b_file_sha256"],
        "original_failed_freeze_b_sha256": contract["prior_freeze_b_sha256"],
        "original_progress_sha256": contract["prior_progress_sha256"],
        "active_seconds": copied_active,
        "campaign_active_seconds_total": _prior_campaign_active_seconds(freeze) + copied_active,
        "output_bytes": copied_output_bytes,
        "execution_segments": segments,
        "windows": states,
    }
    atomic_json(execution_root / "progress.json", progress)
    return bundle_rows, progress, prior_results, copied_active, copied_output_bytes, segments


def build_freeze_b(
    root: Path,
    freeze: dict,
    bundle_rows: list[dict],
    window_results: list[dict],
    *,
    binding: dict,
    attestation: dict,
    code: dict,
    resource_totals: dict,
) -> dict:
    if len(bundle_rows) != MAX_WINDOWS or len(window_results) != MAX_WINDOWS:
        raise Phase05BlindError("freeze_b_denominator_not_24")
    ledger_rows = resource_totals["windows"]
    ledger_by_case = {item.get("case_id"): item for item in ledger_rows}
    expected_case_ids = {item["case_id"] for item in bundle_rows}
    if len(ledger_rows) != MAX_WINDOWS or set(ledger_by_case) != expected_case_ids:
        raise Phase05BlindError("freeze_b_result_ledger_population_invalid")
    execution_provenance = resource_totals.get("window_execution_provenance", {})
    if execution_provenance and set(execution_provenance) != expected_case_ids:
        raise Phase05BlindError("freeze_b_execution_provenance_population_invalid")
    for row in ledger_rows:
        relative = Path(str(row.get("result_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise Phase05BlindError("freeze_b_result_path_unsafe")
        result_path = root / relative
        if result_path.is_symlink() or sha256_file(result_path)[0] != row.get("result_sha256"):
            raise Phase05BlindError("freeze_b_result_file_hash_mismatch")
        if _read_json(result_path) != next(
            item for item in window_results if item["case_id"] == row["case_id"]
        ):
            raise Phase05BlindError("freeze_b_result_file_content_mismatch")
    cases = []
    for expected_ordinal, (window, bundle_row, result) in enumerate(
        zip(freeze["ordered_windows"], bundle_rows, window_results, strict=True)
    ):
        if int(window["ordinal"]) != expected_ordinal or int(result["ordinal"]) != expected_ordinal:
            raise Phase05BlindError("freeze_b_case_order_mismatch")
        _validate_blind_result(result)
        if (
            result.get("window_id") != window["window_id"]
            or result.get("case_id") != bundle_row["case_id"]
        ):
            raise Phase05BlindError("freeze_b_case_identity_mismatch")
        if (
            not bundle_row["available"]
            and result.get("failure_code") != "freeze_a_product_unavailable"
        ):
            raise Phase05BlindError("freeze_b_unavailable_window_misclassified")
        if bundle_row["available"] and result.get("truth_access") is not False:
            raise Phase05BlindError("freeze_b_blind_result_truth_flag_invalid")
        cases.append(
            {
                "ordinal": expected_ordinal,
                "case_id": result["case_id"],
                "window_id": result["window_id"],
                "status": result["status"],
                "failure_code": result["failure_code"],
                "failure_stage": result["failure_stage"],
                "bundle": result.get("bundle"),
                "observation_set_sha256": result.get("observation_set_sha256"),
                "result_path": ledger_by_case[result["case_id"]]["result_path"],
                "result_sha256": ledger_by_case[result["case_id"]]["result_sha256"],
                "output_bytes": result["output_bytes"],
                "artifacts": result["artifacts"],
                "summary": result["summary"],
                "execution_provenance": execution_provenance.get(result["case_id"]),
                "network_namespace": result["process"].get("network_namespace"),
                "truth_access": False,
            }
        )
    body = {
        "schema_name": "phase05_candidate_output_freeze_b",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "candidate_outputs_frozen_before_truth",
        "created_at_utc": _utcnow(),
        "parent_freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "parent_freeze_a_sha256": FREEZE_A_SHA256,
        "parent_freeze_a_planning_commit": "c363db181718677ebb7b2f803bc10590ecbb2137",
        "execution_binding_sha256": binding["binding_sha256"],
        "execution_binding_attestation_sha256": attestation["attestation_sha256"],
        "code_head": code["git_head"],
        "code_dirty": code["git_dirty"],
        "phase02_config_sha256": PHASE02_CONFIG_SHA256,
        "cumulative_resource_ledger_parent_sha256": _sha(freeze["cumulative_resource_ledger"]),
        "prior_campaign_charges_preserved": True,
        "ordered_case_count": MAX_WINDOWS,
        "ordered_cases": cases,
        "execution_segments": resource_totals.get("execution_segments", []),
        "success_count": sum(item["status"] == "success" for item in cases),
        "failure_count": sum(item["status"] != "success" for item in cases),
        "truth_access": False,
        "blind_network_denied": True,
        "catalog_client_imports": False,
        "resource_totals": {
            key: value for key, value in resource_totals.items() if key != "windows"
        },
        "coordinator_verification_required_before_truth": True,
    }
    return {**body, "freeze_b_sha256": _sha(body)}


def run_phase05_blind(
    workspace: Path,
    binding_path: Path,
    attestation_path: Path,
    *,
    freeze_path: Path = FREEZE_A_PATH,
    output_root: Path = BLIND_OUTPUT_ROOT,
    resume_existing: bool = False,
) -> dict:
    """Build sanitized inputs, run each available frozen row once, and seal Freeze B."""
    root = workspace.resolve()
    if freeze_path != FREEZE_A_PATH:
        raise Phase05BlindError("noncanonical_freeze_a_path_rejected")
    freeze, product_progress, old_corpus, expanded_corpus = _verify_freeze_a(root)
    prior_campaign_active = _prior_campaign_active_seconds(freeze)
    binding, attestation, code = _verify_binding(
        root,
        binding_path.resolve(strict=True),
        attestation_path.resolve(strict=True),
        freeze,
        old_corpus,
    )
    execution_root = root / output_root
    if binding.get("execution_output_root") not in (None, output_root.as_posix()):
        raise Phase05BlindError("blind_output_root_binding_mismatch")
    if resume_existing:
        if binding.get("resume_after_pre_bwrap_runner_failure") is not None:
            if output_root.as_posix() != "data/derived/phase05/blind-v1-execution-v4":
                raise Phase05BlindError("runner_failure_resume_root_not_authorized")
            if (
                execution_root.is_symlink()
                or execution_root.exists()
                and any(execution_root.iterdir())
            ):
                raise Phase05BlindError("runner_failure_continuation_root_not_empty")
            fresh_bundle_rows = build_bundles(
                root,
                freeze,
                product_progress,
                old_corpus,
                expanded_corpus,
                code=code,
                bundle_root=execution_root / "bundles",
                skip_ordinals=set(range(5)),
            )
            (
                bundle_rows,
                progress,
                results_by_case,
                active,
                output_bytes,
                execution_segments,
            ) = _load_preserved_runner_failure_run(
                root, execution_root, freeze, binding, code, fresh_bundle_rows
            )
        else:
            if output_root.as_posix() != "data/derived/phase05/blind-v1-execution-v3":
                raise Phase05BlindError("partial_run_resume_root_not_authorized")
            (
                bundle_rows,
                progress,
                results_by_case,
                active,
                output_bytes,
                execution_segments,
            ) = _load_preserved_partial_run(root, execution_root, freeze, binding, code)
        progress_path = execution_root / "progress.json"
        atomic_json(progress_path, progress)
    else:
        if execution_root.is_symlink() or execution_root.exists() and any(execution_root.iterdir()):
            raise Phase05BlindError("phase05_blind_output_root_not_empty")
        bundle_root = execution_root / "bundles"
        bundle_rows = build_bundles(
            root,
            freeze,
            product_progress,
            old_corpus,
            expanded_corpus,
            code=code,
            bundle_root=bundle_root,
        )
        result_states = []
        for bundle_row in bundle_rows:
            result_states.append(
                {
                    "ordinal": bundle_row["ordinal"],
                    "case_id": bundle_row["case_id"],
                    "window_id": bundle_row["window_id"],
                    "status": "ready" if bundle_row["available"] else "product_unavailable",
                    "failure_code": None
                    if bundle_row["available"]
                    else "freeze_a_product_unavailable",
                    "attempt_count": 0,
                    "bundle_path": bundle_row["bundle_path"],
                    "bundle_sha256": bundle_row["bundle_sha256"],
                    "execution_code_head": None,
                    "execution_binding_sha256": None,
                    "execution_attempted": False,
                }
            )
        progress = {
            "schema_name": "phase05_blind_execution_progress",
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "status": "ready_for_one_pass",
            "freeze_a_sha256": FREEZE_A_SHA256,
            "execution_binding_sha256": binding["binding_sha256"],
            "code_head": code["git_head"],
            "network_and_truth_access": False,
            "preexisting_campaign_active_seconds": prior_campaign_active,
            "active_seconds": 0.0,
            "output_bytes": 0,
            "windows": result_states,
        }
        progress_path = execution_root / "progress.json"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        if progress_path.exists():
            raise Phase05BlindError("blind_progress_already_exists_no_rerun")
        atomic_json(progress_path, progress)
        results_by_case = {}
        active = 0.0
        output_bytes = 0
        execution_segments = [
            {
                "ordinals": list(range(MAX_WINDOWS)),
                "code_head": code["git_head"],
                "binding_sha256": binding["binding_sha256"],
                "outcome": "single_ordered_execution_pass",
                "rerun": False,
            }
        ]
    campaign_cap_reached = (
        active >= MAX_BLIND_ACTIVE_SECONDS
        or prior_campaign_active + active >= MAX_CAMPAIGN_ACTIVE_SECONDS
        or output_bytes >= MAX_TOTAL_OUTPUT_BYTES
    )
    campaign_stop_code = "campaign_resource_cap"
    for window, bundle_row in zip(freeze["ordered_windows"], bundle_rows, strict=True):
        case_id = bundle_row["case_id"]
        if case_id in results_by_case:
            continue
        if not bundle_row["available"]:
            result_body = {
                "schema_name": "phase05_blind_window_result",
                "schema_version": 1,
                "campaign_id": CAMPAIGN_ID,
                "case_id": case_id,
                "ordinal": int(window["ordinal"]),
                "window_id": window["window_id"],
                "status": "failed",
                "failure_code": "freeze_a_product_unavailable",
                "failure_stage": "pre_freeze_a",
                "bundle": None,
                "observation_set_sha256": None,
                "process": {
                    "network_namespace": "not_started",
                    "truth_or_evaluator_vault_mounted": False,
                    "catalog_client_imports": False,
                    "attempt_count": 0,
                },
                "summary": None,
                "output_bytes": 0,
                "artifacts": [],
                "truth_access": False,
                "freeze_a_unavailable_products": [
                    {
                        key: item[key]
                        for key in ("ordinal", "sha256", "status", "product_identity")
                        if key in item
                    }
                    for item in window["products"]
                    if item["status"] != "downloaded"
                ],
            }
            result = {**result_body, "record_sha256": _sha(result_body)}
            result_path = execution_root / "results" / f"{case_id}.json"
            result_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(result_path, result)
            state = next(item for item in progress["windows"] if item["case_id"] == case_id)
            state.update(
                {
                    "status": "failed",
                    "result_path": result_path.relative_to(root).as_posix(),
                    "result_sha256": sha256_file(result_path)[0],
                    "output_bytes": 0,
                    "execution_code_head": None,
                    "execution_binding_sha256": None,
                    "execution_attempted": False,
                }
            )
            atomic_json(progress_path, progress)
            results_by_case[case_id] = result
            progress.update(
                {
                    "active_seconds": active,
                    "output_bytes": output_bytes,
                    "campaign_active_seconds_total": prior_campaign_active + active,
                }
            )
            atomic_json(progress_path, progress)
            continue
        if campaign_cap_reached:
            fail_code = (
                "campaign_output_cap"
                if output_bytes >= MAX_TOTAL_OUTPUT_BYTES
                else campaign_stop_code
                if campaign_stop_code != "campaign_resource_cap"
                else "campaign_active_cap"
            )
            result_body = {
                "schema_name": "phase05_blind_window_result",
                "schema_version": 1,
                "campaign_id": CAMPAIGN_ID,
                "case_id": case_id,
                "ordinal": int(window["ordinal"]),
                "window_id": window["window_id"],
                "status": "failed",
                "failure_code": fail_code,
                "failure_stage": "not_started_campaign_cap",
                "bundle": {
                    "path": bundle_row["bundle_path"],
                    "sha256": bundle_row["bundle_sha256"],
                    "size_bytes": bundle_row["bundle_size_bytes"],
                },
                "observation_set_sha256": bundle_row["observation_set_sha256"],
                "process": {
                    "network_namespace": "not_started",
                    "truth_access_before_freeze_b": False,
                },
                "summary": None,
                "output_bytes": 0,
                "artifacts": [],
                "truth_access": False,
            }
            result = {**result_body, "record_sha256": _sha(result_body)}
            result_path = execution_root / "results" / f"{case_id}.json"
            result_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(result_path, result)
            state = next(item for item in progress["windows"] if item["case_id"] == case_id)
            state.update({"status": "failed", "failure_code": fail_code, "attempt_count": 0})
            state.update(
                {
                    "execution_code_head": code["git_head"],
                    "execution_binding_sha256": binding["binding_sha256"],
                    "execution_attempted": False,
                }
            )
            state["result_path"] = result_path.relative_to(root).as_posix()
            state["result_sha256"] = sha256_file(result_path)[0]
            atomic_json(progress_path, progress)
            results_by_case[case_id] = result
            continue
        run_started = time.monotonic()
        try:
            run_result = _run_one(
                root,
                window,
                bundle_row,
                code=code,
                execution_root=execution_root,
                active_seconds_before=prior_campaign_active + active,
                progress=progress,
            )
        except Exception as error:  # noqa: BLE001 - every started row must remain in Freeze B
            elapsed = time.monotonic() - run_started
            result_artifacts = _result_artifacts(execution_root / "outputs" / case_id, root)
            result_body = {
                "schema_name": "phase05_blind_window_result",
                "schema_version": 1,
                "campaign_id": CAMPAIGN_ID,
                "case_id": case_id,
                "ordinal": int(window["ordinal"]),
                "window_id": window["window_id"],
                "status": "failed",
                "failure_code": f"runner_boundary:{type(error).__name__}",
                "failure_stage": "runner_boundary",
                "failure_detail": str(error)[:1000],
                "bundle": {
                    "path": bundle_row["bundle_path"],
                    "sha256": bundle_row["bundle_sha256"],
                    "size_bytes": bundle_row["bundle_size_bytes"],
                },
                "observation_set_sha256": bundle_row["observation_set_sha256"],
                "process": {
                    "network_namespace": "not_verified_runner_failure",
                    "truth_or_evaluator_vault_mounted": False,
                    "catalog_client_imports": False,
                    "output_mount_only_writable": True,
                    "attempt_count": 1,
                    "elapsed_seconds": elapsed,
                },
                "summary": None,
                "output_bytes": sum(int(item["size_bytes"]) for item in result_artifacts),
                "artifacts": result_artifacts,
                "truth_access": False,
            }
            run_result = {**result_body, "record_sha256": _sha(result_body)}
            result_path = execution_root / "results" / f"{case_id}.json"
            result_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(result_path, run_result)
            state = next(item for item in progress["windows"] if item["case_id"] == case_id)
            state.update(
                {
                    "status": "failed",
                    "failure_code": result_body["failure_code"],
                    "attempt_count": 1,
                    "result_path": result_path.relative_to(root).as_posix(),
                    "result_sha256": sha256_file(result_path)[0],
                    "output_bytes": result_body["output_bytes"],
                    "active_seconds": elapsed,
                    "execution_code_head": code["git_head"],
                    "execution_binding_sha256": binding["binding_sha256"],
                    "execution_attempted": True,
                }
            )
            atomic_json(progress_path, progress)
            campaign_cap_reached = True
            campaign_stop_code = "runner_boundary_failure"
        else:
            state = next(item for item in progress["windows"] if item["case_id"] == case_id)
            state["execution_code_head"] = code["git_head"]
            state["execution_binding_sha256"] = binding["binding_sha256"]
            state["execution_attempted"] = True
            atomic_json(progress_path, progress)
        active += float(run_result["process"]["elapsed_seconds"])
        output_bytes += int(run_result["output_bytes"])
        results_by_case[case_id] = run_result
        if (
            active >= MAX_BLIND_ACTIVE_SECONDS
            or prior_campaign_active + active >= MAX_CAMPAIGN_ACTIVE_SECONDS
            or output_bytes >= MAX_TOTAL_OUTPUT_BYTES
        ):
            campaign_cap_reached = True
        if run_result["process"].get("failure_code") in {
            "resource_control_unverified",
            "fail_closed_cgroup_limit_not_observable",
            "fail_closed_cgroup_limit_mismatch",
        }:
            campaign_cap_reached = True
        progress.update(
            {
                "active_seconds": active,
                "campaign_active_seconds_total": prior_campaign_active + active,
                "output_bytes": output_bytes,
            }
        )
        atomic_json(progress_path, progress)
    results = [results_by_case[item["case_id"]] for item in bundle_rows]
    windows = progress["windows"]
    progress.update(
        {
            "status": "complete_one_pass",
            "active_seconds": active,
            "campaign_active_seconds_total": prior_campaign_active + active,
            "output_bytes": output_bytes,
            "finished_at_utc": _utcnow(),
        }
    )
    atomic_json(progress_path, progress)
    resource_totals = {
        "active_seconds": active,
        "new_active_seconds": active - float(progress.get("preexisting_blind_active_seconds", 0.0)),
        "campaign_active_seconds_pre_freeze_a": prior_campaign_active,
        "campaign_active_seconds_total": prior_campaign_active + active,
        "preexisting_blind_active_seconds": float(
            progress.get("preexisting_blind_active_seconds", 0.0)
        ),
        "output_bytes": output_bytes,
        "max_window_rss_bytes": max(
            (int(result.get("process", {}).get("peak_cgroup_bytes", 0)) for result in results),
            default=0,
        ),
        "blind_windows_success": sum(item["status"] == "success" for item in results),
        "blind_windows_failed_or_unavailable": sum(item["status"] != "success" for item in results),
        "network_requests": 0,
        "truth_requests": 0,
        "windows": windows,
        "execution_segments": execution_segments,
        "window_execution_provenance": {
            item["case_id"]: {
                "code_head": item.get("execution_code_head"),
                "binding_sha256": item.get("execution_binding_sha256"),
                "execution_attempted": bool(item.get("execution_attempted", False)),
                "attempt_count": int(item.get("attempt_count", 0)),
            }
            for item in windows
        },
    }
    freeze_b = build_freeze_b(
        root,
        freeze,
        bundle_rows,
        results,
        binding=binding,
        attestation=attestation,
        code=code,
        resource_totals=resource_totals,
    )
    freeze_b_path = execution_root / "freeze-b.json"
    atomic_json(freeze_b_path, freeze_b)
    if (
        _sha({key: value for key, value in freeze_b.items() if key != "freeze_b_sha256"})
        != freeze_b["freeze_b_sha256"]
    ):
        raise Phase05BlindError("freeze_b_digest_self_check_failed")
    return {
        "freeze_b_path": freeze_b_path.relative_to(root).as_posix(),
        "freeze_b_file_sha256": sha256_file(freeze_b_path)[0],
        "freeze_b_sha256": freeze_b["freeze_b_sha256"],
        "progress_path": progress_path.relative_to(root).as_posix(),
        "progress_sha256": sha256_file(progress_path)[0],
        "window_results": results,
        "resource_totals": resource_totals,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execute frozen Phase 05 blind windows")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--attestation", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_phase05_blind(args.workspace, args.binding, args.attestation)
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
