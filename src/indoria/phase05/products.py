"""Bounded Phase 05 exact-product acquisition and Freeze A preparation.

This package consumes the already frozen truth-blind Phase 05 roster.  It does
not discover observations, consult truth, or produce detections/candidates.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import itertools
import json
import math
import os
import signal
import sqlite3
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.benchmark.cadence_first import CadenceGroupKey, parse_metadata_csv
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError, DeadlineError, IntegrityError, OfflineError
from indoria.experiments.config import load_phase02_config
from indoria.images.preparation import prepare_exposure
from indoria.phase05.metadata_expansion import _atomic_json
from indoria.provenance.hashing import sha256_file

CAMPAIGN_ID = "phase05-blind-v1"
PLAN_SHA256 = "1764fb852b6236a39c011c4ba51ad17f1a1f47d2e02adb429bd1eb2f6ea861fe"
PLAN_COMMIT = "ed37afcd60764e0e21a07fc0d6e3c11ccb7b7fb3"
ROSTER_PATH = Path("data/derived/phase05/metadata-expansion-v1/combined-roster.json")
ROSTER_SHA256 = "b864a1e5a64c3f5e5e763cebd9b273ec305ab7aef68a8aa603abfc6c712d616f"
PHASE03_CORPUS_PATH = Path("data/derived/phase03-cadence-first-v1/ibe-corpus.json")
PHASE03_CORPUS_SHA256 = "423b8a9bde29efbbef449aab1c9f418ba6833f1ce3224818a95a3bac6291f38b"
EXPANSION_CORPUS_PATH = Path("data/derived/phase05/metadata-expansion-v1/normalized-corpus.json")
EXPANSION_CORPUS_SHA256 = "e5da13a2349d13899e77a892891eed27a50a90642fb434358bb96c1363fa508b"
TIER_B_REPORT_PATH = Path(
    "data/derived/phase05/tier-b-v1/phase05-tier-b-balanced-v1-20261111/campaign-report.json"
)
TIER_B_REPORT_SHA256 = "9fa38ae03e4f941f56eaef20f00e5b47b8b337482952af5289f793e2ccf11b31"
PHASE00_CONFIG = Path("configs/phase00.toml")
PHASE02_CONFIG = Path("configs/phase02/detect-link.toml")
PHASE02_CONFIG_SHA256 = "0642a5e8911c2c1f9b9fe027f332056a9b764badc1eb8f1a2bfea9d96050c521"
PRODUCT_USER_AGENT = "Indoria-Survey/0.1.0 (contact: research@indoria.org)"
EXPANDED_DATABASE_PATH = Path(
    "data/derived/phase05/metadata-expansion-v1/normalized-products.sqlite3"
)
EXPANDED_DATABASE_SHA256 = "4ce7522939a0676d72563855ee62ac750cc65f5b0a27c5c545fd7f9aecfcf3a6"
PRODUCT_STATE_PATH = Path("data/derived/phase05/product-acquisition-v1/progress.json")
FREEZE_A_PATH = Path("data/derived/phase05/product-acquisition-v1/freeze-a.json")
RSS_EVENT_PATH = Path("data/derived/phase05/product-acquisition-v1/resource-cap-event.json")

WINDOWS_CAP = 24
EXPOSURES_PER_WINDOW = 6
PRODUCT_PAIRS_CAP = 144
PRODUCT_IDENTITIES_CAP = 288
ARCHIVE_BYTE_CAP = 24 * 1024**3
ACQUISITION_SECONDS_CAP = 4 * 60 * 60
CAMPAIGN_SECONDS_CAP = 36 * 60 * 60
PREVIOUS_ACTIVE_SECONDS = 1721.1392828900134 + 18136.790566479
PREVIOUS_METADATA_BYTES = 812839051 + 497954062
RSS_CAP_BYTES = 4 * 1024**3
DISK_CAP_BYTES = 60 * 1024**3
PER_PRODUCT_BYTES = 128 * 1024**2
PER_PRODUCT_ATTEMPTS = 3
PER_REQUEST_TIMEOUT_SECONDS = 60
PER_WINDOW_SECONDS = 900
ROSTER_COMMIT = "f68366279efba946bb4344f944116594f3450218"
ROSTER_COMMITMENT_SHA256 = "b864a1e5a64c3f5e5e763cebd9b273ec305ab7aef68a8aa603abfc6c712d616f"
PLANNING_ROSTER_PATH = "reports/evidence/phase05/metadata-expansion-v1/combined-roster.json"
PLANNING_QUEUE_PATH = "reports/evidence/phase05/product-acquisition-v1/product-queue-v2.json"
PLANNING_BINDING_PATH = "reports/evidence/phase05/product-acquisition-v1/execution-binding-v2.json"


class Phase05ProductError(ValueError):
    """A frozen roster, product, resource, or provenance violation."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Phase05ProductError(f"artifact_unreadable:{path}") from error
    if not isinstance(value, dict):
        raise Phase05ProductError(f"artifact_not_object:{path}")
    return value


def _resolve_project_path(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise Phase05ProductError("project_path_not_relative")
    unresolved = root / relative
    if unresolved.is_symlink():
        raise Phase05ProductError("project_path_symlink_rejected")
    resolved = unresolved.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def _artifact(root: Path, relative: Path, expected_sha256: str) -> dict[str, Any]:
    unresolved = root / relative
    if unresolved.is_symlink():
        raise Phase05ProductError(f"source_symlink_rejected:{relative.as_posix()}")
    path = unresolved.resolve(strict=True)
    path.relative_to(root.resolve())
    digest, size = sha256_file(path)
    if digest != expected_sha256:
        raise Phase05ProductError(f"source_digest_mismatch:{relative.as_posix()}")
    return {"path": relative.as_posix(), "sha256": digest, "size_bytes": size}


def _product_key(identity: list[Any] | tuple[Any, ...]) -> str:
    if len(identity) != 5:
        raise Phase05ProductError("frozen_product_identity_width_invalid")
    return json.dumps(
        [str(identity[0]), int(identity[1]), int(identity[2]), int(identity[3]), str(identity[4])],
        separators=(",", ":"),
    )


def _load_accepted_phase02_config(root: Path):
    config = load_phase02_config(root / PHASE02_CONFIG, root)
    digest = config.source_sha256
    if digest != PHASE02_CONFIG_SHA256:
        raise Phase05ProductError("accepted_phase02_config_hash_mismatch")
    return config, digest


def _validate_roster(root: Path, roster_path: Path = ROSTER_PATH) -> tuple[dict, dict]:
    roster_artifact = _artifact(root, roster_path, ROSTER_SHA256)
    roster = _read_json(root / roster_path)
    selection = roster.get("selection") or {}
    windows = selection.get("windows")
    if (
        roster.get("schema_name") != "phase05_blind_roster_expansion_freeze"
        or roster.get("phase05_campaign_id") != CAMPAIGN_ID
        or roster.get("status") != "roster_minimum_met_pending_terra_review"
        or selection.get("minimum_gate_passed") is not True
        or selection.get("selected_count") != WINDOWS_CAP
        or not isinstance(windows, list)
        or len(windows) != WINDOWS_CAP
    ):
        raise Phase05ProductError("combined_roster_gate_or_schema_invalid")
    fields: set[int] = set()
    nights: set[str] = set()
    exposure_ids: set[int] = set()
    products: set[str] = set()
    strata = Counter()
    for ordinal, window in enumerate(windows):
        field_id = int(window["field_id"])
        night = str(window["utc_night"])
        stratum = str(window["stratum"])
        detector = window["detector"]
        ids = [int(value) for value in window["exposure_ids"]]
        identities = window["product_identities"]
        if (
            stratum not in {"short", "long"}
            or int(detector["ccdid"]) not in range(1, 17)
            or int(detector["qid"]) not in range(1, 5)
            or len(ids) != EXPOSURES_PER_WINDOW
            or len(identities) != EXPOSURES_PER_WINDOW
            or len(set(ids)) != EXPOSURES_PER_WINDOW
            or len({_product_key(item) for item in identities}) != EXPOSURES_PER_WINDOW
            or [int(item[1]) for item in identities] != [field_id] * EXPOSURES_PER_WINDOW
            or [int(item[2]) for item in identities]
            != [int(detector["ccdid"])] * EXPOSURES_PER_WINDOW
            or [int(item[3]) for item in identities]
            != [int(detector["qid"])] * EXPOSURES_PER_WINDOW
            or [str(item[4]) for item in identities] != ["zr"] * EXPOSURES_PER_WINDOW
        ):
            raise Phase05ProductError(f"frozen_window_identity_invalid:{ordinal}")
        if field_id in fields or night in nights:
            raise Phase05ProductError("frozen_roster_repeats_field_or_night")
        if any(value in exposure_ids for value in ids):
            raise Phase05ProductError("frozen_roster_repeats_exposure")
        fields.add(field_id)
        nights.add(night)
        exposure_ids.update(ids)
        products.update(_product_key(item) for item in identities)
        strata[stratum] += 1
    if (
        len(fields) != 24
        or len(nights) != 24
        or len(exposure_ids) != PRODUCT_PAIRS_CAP
        or len(products) != PRODUCT_PAIRS_CAP
        or strata != Counter({"short": 12, "long": 12})
    ):
        raise Phase05ProductError("frozen_roster_diversity_or_product_count_invalid")
    return roster, roster_artifact


def _metadata_lookup(root: Path, roster: dict) -> tuple[dict[str, dict], dict[str, Any]]:
    """Resolve only the roster's exact 144 products from immutable metadata."""
    phase03 = _artifact(root, PHASE03_CORPUS_PATH, PHASE03_CORPUS_SHA256)
    expansion = _artifact(root, EXPANSION_CORPUS_PATH, EXPANSION_CORPUS_SHA256)
    phase03_corpus = _read_json(root / PHASE03_CORPUS_PATH)
    if (
        phase03_corpus.get("inventory_complete") is not True
        or phase03_corpus.get("truth_or_detector_outputs_consulted") is not False
        or len(phase03_corpus.get("requests", [])) != 123
    ):
        raise Phase05ProductError("retained_metadata_corpus_invalid")
    expansion_corpus = _read_json(root / EXPANSION_CORPUS_PATH)
    if (
        expansion_corpus.get("truth_or_detection_outputs_consulted") is not False
        or expansion_corpus.get("expanded_response_status_counts", {}).get("complete_http_200")
        != 48
        or expansion_corpus.get("normalized_database", {}).get("sha256") != EXPANDED_DATABASE_SHA256
    ):
        raise Phase05ProductError("expanded_metadata_corpus_invalid")
    database_record = expansion_corpus["normalized_database"]
    database_path = Path(str(database_record["path"]))
    database_artifact = _artifact(root, database_path, EXPANDED_DATABASE_SHA256)
    if database_artifact["size_bytes"] != int(database_record["size_bytes"]):
        raise Phase05ProductError("expanded_database_size_mismatch")

    needed_old = {
        (str(window["utc_night"]), int(window["field_id"]))
        for window in roster["selection"]["windows"]
        if window["metadata_domain"] == "retained_2018"
    }
    old_rows: dict[str, dict] = {}
    old_response_parents = []
    request_by_key = {
        (str(item["utc_date"]), int(item["field_id"])): item for item in phase03_corpus["requests"]
    }
    if len(request_by_key) != 123:
        raise Phase05ProductError("retained_metadata_request_keys_invalid")
    for key in sorted(needed_old):
        request = request_by_key.get(key)
        if request is None or request.get("status") not in {"complete_nonempty", "complete_empty"}:
            raise Phase05ProductError("retained_window_missing_exact_metadata_parent")
        response = request.get("response") or {}
        rel = Path(str(response.get("path", "")))
        body_artifact = _artifact(root, rel, str(response.get("sha256")))
        if body_artifact["size_bytes"] != int(response.get("size_bytes", -1)):
            raise Phase05ProductError("retained_metadata_response_size_mismatch")
        parsed = parse_metadata_csv((root / rel).read_bytes(), CadenceGroupKey(key[0], key[1]))
        old_response_parents.append(
            {
                "utc_night": key[0],
                "field_id": key[1],
                "request_key": request.get("request_key"),
                "response": body_artifact,
            }
        )
        for row in parsed:
            identity = _product_key(
                (row["filefracday"], row["field"], row["ccdid"], row["qid"], row["filtercode"])
            )
            if identity in old_rows and old_rows[identity] != row:
                raise Phase05ProductError("retained_metadata_product_conflict")
            old_rows[identity] = row

    connection = sqlite3.connect(f"file:{(root / database_path).resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        selected_old = {
            _product_key(identity)
            for window in roster["selection"]["windows"]
            if window["metadata_domain"] == "retained_2018"
            for identity in window["product_identities"]
        }
        selected_new = {
            _product_key(identity)
            for window in roster["selection"]["windows"]
            if window["metadata_domain"] == "expanded_2019"
            for identity in window["product_identities"]
        }
        for product_key in sorted(selected_new):
            found = connection.execute(
                "SELECT row_json FROM products WHERE product_key = ?", (product_key,)
            ).fetchall()
            if len(found) != 1:
                raise Phase05ProductError("expanded_product_exact_metadata_join_failed")
            row = json.loads(found[0]["row_json"])
            new_identity = _product_key(
                (row["filefracday"], row["field"], row["ccdid"], row["qid"], row["filtercode"])
            )
            if new_identity != product_key:
                raise Phase05ProductError("expanded_metadata_row_identity_mismatch")
            old_rows[product_key] = row
    finally:
        connection.close()
    expected = selected_old | selected_new
    if set(old_rows) & expected != expected:
        raise Phase05ProductError("frozen_roster_metadata_join_incomplete")

    parent_manifest = {
        "phase03_metadata_corpus": phase03,
        "phase03_selected_response_parents": old_response_parents,
        "phase05_expansion_normalized_corpus": expansion,
        "phase05_expanded_database": database_artifact,
    }
    return {key: old_rows[key] for key in sorted(expected)}, parent_manifest


def build_product_queue(root: Path, roster_path: Path = ROSTER_PATH) -> dict[str, Any]:
    """Join frozen roster to exact metadata rows and build immutable product order."""
    root = root.resolve()
    roster, roster_artifact = _validate_roster(root, roster_path)
    rows_by_identity, metadata_parents = _metadata_lookup(root, roster)
    windows = []
    products = []
    for window_ordinal, window in enumerate(roster["selection"]["windows"]):
        window_id = str(window["physical_window_id"])
        selected_rows = []
        for exposure_ordinal, identity_list in enumerate(window["product_identities"]):
            identity_key = _product_key(identity_list)
            row = rows_by_identity.get(identity_key)
            expected_exposure = int(window["exposure_ids"][exposure_ordinal])
            if (
                row is None
                or int(row["expid"]) != expected_exposure
                or row["filefracday"][:8] != str(window["utc_night"]).replace("-", "")
                or int(row["field"]) != int(window["field_id"])
                or int(row["ccdid"]) != int(window["detector"]["ccdid"])
                or int(row["qid"]) != int(window["detector"]["qid"])
                or row["filtercode"] != "zr"
            ):
                raise Phase05ProductError(
                    f"roster_to_metadata_mismatch:{window_ordinal}:{exposure_ordinal}"
                )
            exposure = ScienceExposure({str(k): str(v) for k, v in row.items()})
            selected_rows.append(
                {
                    "exposure_ordinal": exposure_ordinal,
                    "exposure_id": str(expected_exposure),
                    "product_identity": list(identity_list),
                    "metadata_row": {str(k): str(v) for k, v in row.items()},
                    "metadata_domain": window["metadata_domain"],
                }
            )
            for kind in ("science", "mask"):
                products.append(
                    {
                        "ordinal": len(products),
                        "window_ordinal": window_ordinal,
                        "window_id": window_id,
                        "exposure_ordinal": exposure_ordinal,
                        "exposure_id": str(expected_exposure),
                        "product_identity": list(identity_list),
                        "product_kind": kind,
                        "url": exposure.product_url_for(kind),
                    }
                )
        windows.append(
            {
                "ordinal": window_ordinal,
                "window_id": window_id,
                "field_id": int(window["field_id"]),
                "utc_night": str(window["utc_night"]),
                "stratum": str(window["stratum"]),
                "metadata_domain": str(window["metadata_domain"]),
                "physical_window": window,
                "exposures": selected_rows,
            }
        )
    if (
        len(products) != PRODUCT_IDENTITIES_CAP
        or len({item["url"] for item in products}) != PRODUCT_IDENTITIES_CAP
    ):
        raise Phase05ProductError("exact_product_queue_count_or_uniqueness_invalid")
    queue = {
        "schema_name": "phase05_blind_exact_product_queue",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan": {
            "path": "plans/PHASE-05-PLAN.md",
            "sha256": PLAN_SHA256,
            "containing_commit": PLAN_COMMIT,
        },
        "code_head": None,
        "roster": {
            **roster_artifact,
            "planning_path": PLANNING_ROSTER_PATH,
            "planning_commit": ROSTER_COMMIT,
            "exclusion_manifest_sha256": roster["exclusion_manifest_sha256"],
        },
        "roster_selection_sha256": _canonical_sha(roster["selection"]),
        "metadata_parents": metadata_parents,
        "limits": {
            "windows": WINDOWS_CAP,
            "exposures_per_window": EXPOSURES_PER_WINDOW,
            "unique_pairs": PRODUCT_PAIRS_CAP,
            "product_identities": PRODUCT_IDENTITIES_CAP,
            "archive_bytes": ARCHIVE_BYTE_CAP,
            "archive_active_seconds": ACQUISITION_SECONDS_CAP,
            "campaign_active_seconds": CAMPAIGN_SECONDS_CAP,
            "aggregate_worker_rss_bytes": RSS_CAP_BYTES,
            "disk_bytes": DISK_CAP_BYTES,
            "per_product_bytes": PER_PRODUCT_BYTES,
            "attempts_per_product": PER_PRODUCT_ATTEMPTS,
            "timeout_seconds_per_request": PER_REQUEST_TIMEOUT_SECONDS,
            "per_window_seconds": PER_WINDOW_SECONDS,
        },
        "windows": windows,
        "products": products,
        "queue_sha256": None,
        "status": "frozen_exact_queue_ready",
        "source_contract": {
            "service": "IRSA ZTF public calibrated science-image archive",
            "documentation_url": "https://irsa.ipac.caltech.edu/docs/program_interface/ztf_api.html",
            "data_endpoint": "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/",
            "access": "anonymous HTTPS; no credentials",
            "redistribution": "no redistribution claim; raw products remain in ignored local storage",
            "user_agent": PRODUCT_USER_AGENT,
            "product_kinds": ["science", "mask"],
            "selected_filter": "zr",
            "truth_access": False,
        },
    }
    queue["queue_sha256"] = _canonical_sha(
        {key: value for key, value in queue.items() if key != "queue_sha256"}
    )
    validate_product_queue(queue)
    return queue


def validate_product_queue(queue: dict[str, Any], expected_code_head: str | None = None) -> None:
    expected = _canonical_sha({key: value for key, value in queue.items() if key != "queue_sha256"})
    limits = {
        "windows": WINDOWS_CAP,
        "exposures_per_window": EXPOSURES_PER_WINDOW,
        "unique_pairs": PRODUCT_PAIRS_CAP,
        "product_identities": PRODUCT_IDENTITIES_CAP,
        "archive_bytes": ARCHIVE_BYTE_CAP,
        "archive_active_seconds": ACQUISITION_SECONDS_CAP,
        "campaign_active_seconds": CAMPAIGN_SECONDS_CAP,
        "aggregate_worker_rss_bytes": RSS_CAP_BYTES,
        "disk_bytes": DISK_CAP_BYTES,
        "per_product_bytes": PER_PRODUCT_BYTES,
        "attempts_per_product": PER_PRODUCT_ATTEMPTS,
        "timeout_seconds_per_request": PER_REQUEST_TIMEOUT_SECONDS,
        "per_window_seconds": PER_WINDOW_SECONDS,
    }
    expected_source_contract = {
        "service": "IRSA ZTF public calibrated science-image archive",
        "documentation_url": "https://irsa.ipac.caltech.edu/docs/program_interface/ztf_api.html",
        "data_endpoint": "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/",
        "access": "anonymous HTTPS; no credentials",
        "redistribution": "no redistribution claim; raw products remain in ignored local storage",
        "user_agent": PRODUCT_USER_AGENT,
        "product_kinds": ["science", "mask"],
        "selected_filter": "zr",
        "truth_access": False,
    }
    if (
        queue.get("schema_name") != "phase05_blind_exact_product_queue"
        or queue.get("campaign_id") != CAMPAIGN_ID
        or queue.get("queue_sha256") != expected
        or queue.get("plan")
        != {
            "path": "plans/PHASE-05-PLAN.md",
            "sha256": PLAN_SHA256,
            "containing_commit": PLAN_COMMIT,
        }
        or len(queue.get("windows", [])) != WINDOWS_CAP
        or len(queue.get("products", [])) != PRODUCT_IDENTITIES_CAP
        or queue.get("limits") != limits
        or queue.get("source_contract") != expected_source_contract
        or queue.get("roster", {}).get("sha256") != ROSTER_SHA256
        or queue.get("roster", {}).get("planning_path") != PLANNING_ROSTER_PATH
        or queue.get("roster", {}).get("planning_commit") != ROSTER_COMMIT
        or queue.get("roster", {}).get("exclusion_manifest_sha256") is None
        or (expected_code_head is not None and queue.get("code_head") != expected_code_head)
    ):
        raise Phase05ProductError("exact_product_queue_integrity_invalid")
    if (
        queue["metadata_parents"].get("phase03_metadata_corpus", {}).get("sha256")
        != (PHASE03_CORPUS_SHA256)
        or queue["metadata_parents"].get("phase05_expansion_normalized_corpus", {}).get("sha256")
        != EXPANSION_CORPUS_SHA256
        or queue["metadata_parents"].get("phase05_expanded_database", {}).get("sha256")
        != EXPANDED_DATABASE_SHA256
    ):
        raise Phase05ProductError("exact_product_queue_metadata_parent_invalid")
    expected_ordinals = list(range(PRODUCT_IDENTITIES_CAP))
    if [item.get("ordinal") for item in queue["products"]] != expected_ordinals:
        raise Phase05ProductError("product_queue_order_invalid")
    if len({item.get("url") for item in queue["products"]}) != PRODUCT_IDENTITIES_CAP:
        raise Phase05ProductError("product_queue_duplicate_url")
    for ordinal, item in enumerate(queue["products"]):
        expected_kind = "science" if ordinal % 2 == 0 else "mask"
        expected_window = ordinal // (EXPOSURES_PER_WINDOW * 2)
        expected_exposure = (ordinal % (EXPOSURES_PER_WINDOW * 2)) // 2
        if (
            item.get("product_kind") != expected_kind
            or item.get("window_ordinal") != expected_window
            or item.get("exposure_ordinal") != expected_exposure
            or item.get("ordinal") != ordinal
            or item.get("window_id") != queue["windows"][expected_window].get("window_id")
            or item.get("exposure_id")
            != queue["windows"][expected_window]["exposures"][expected_exposure].get("exposure_id")
            or not item.get("url", "").startswith(
                "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
            )
        ):
            raise Phase05ProductError("product_queue_identity_or_order_invalid")
    if any(
        len(window.get("exposures", [])) != EXPOSURES_PER_WINDOW
        or window.get("physical_window", {}).get("physical_window_id") != window.get("window_id")
        for window in queue["windows"]
    ):
        raise Phase05ProductError("product_queue_url_outside_irsa_data_endpoint")


def make_execution_binding(
    queue: dict[str, Any], code_head: str, queue_artifact_sha256: str
) -> dict[str, Any]:
    validate_product_queue(queue)
    if len(code_head) != 40 or any(ch not in "0123456789abcdef" for ch in code_head):
        raise Phase05ProductError("clean_code_head_invalid")
    if queue.get("code_head") != code_head:
        raise Phase05ProductError("queue_code_head_binding_mismatch")
    if len(queue_artifact_sha256) != 64 or any(
        ch not in "0123456789abcdef" for ch in queue_artifact_sha256
    ):
        raise Phase05ProductError("queue_artifact_digest_invalid")
    binding = {
        "schema_name": "phase05_product_execution_binding",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan": json.loads(_canonical_json(queue["plan"])),
        "code_head": code_head,
        "phase02_config": {
            "path": PHASE02_CONFIG.as_posix(),
            "sha256": PHASE02_CONFIG_SHA256,
        },
        "roster": json.loads(_canonical_json(queue["roster"])),
        "product_queue_sha256": queue["queue_sha256"],
        "product_queue_artifact": {
            "path": PLANNING_QUEUE_PATH,
            "sha256": queue_artifact_sha256,
        },
        "metadata_parent_sha256": _canonical_sha(queue["metadata_parents"]),
        "tier_b_historical_parent": {
            "path": TIER_B_REPORT_PATH.as_posix(),
            "sha256": TIER_B_REPORT_SHA256,
            "status": "failed_rss_cap_preserved_no_retry",
            "recovery_authorized": False,
        },
        "limits": json.loads(_canonical_json(queue["limits"])),
        "authorization": {
            "new_metadata_requests": 0,
            "truth_requests": 0,
            "candidate_generation": False,
            "blind_execution": False,
            "window_or_product_substitution": False,
            "resume_budget_reset": False,
        },
        "binding_sha256": None,
    }
    binding["binding_sha256"] = _canonical_sha(
        {key: value for key, value in binding.items() if key != "binding_sha256"}
    )
    return binding


def validate_execution_binding(
    binding: dict[str, Any], queue: dict[str, Any], queue_artifact_sha256: str
) -> None:
    code_head = str(binding.get("code_head", ""))
    validate_product_queue(queue, expected_code_head=code_head)
    if binding != make_execution_binding(queue, code_head, queue_artifact_sha256):
        raise Phase05ProductError("product_execution_binding_integrity_invalid")


def _proc_tree_rss_bytes(root_pid: int) -> int:
    page_size = os.sysconf("SC_PAGE_SIZE")
    pending = [root_pid]
    seen: set[int] = set()
    total = 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        proc = Path(f"/proc/{pid}")
        try:
            fields = (proc / "statm").read_text("ascii").split()
            total += int(fields[1]) * page_size
        except (OSError, IndexError, ValueError):
            continue
        try:
            children = (proc / "task" / str(pid) / "children").read_text("ascii").split()
            pending.extend(int(value) for value in children)
        except (OSError, ValueError):
            pass
    return total


class _RSSGuard:
    """Terminate the current scientific worker if aggregate process-tree RSS reaches the cap."""

    def __init__(
        self,
        event_path: Path,
        *,
        stage: str,
        cap_bytes: int = RSS_CAP_BYTES,
        interval_seconds: float = 0.05,
    ):
        self.event_path = event_path
        self.stage = stage
        self.cap_bytes = cap_bytes
        self.interval_seconds = interval_seconds
        self.root_pid = os.getpid()
        self.peak_bytes = 0
        self.current_ordinal: int | None = None
        self.exceeded = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="phase05-rss-guard", daemon=True)

    def _run(self) -> None:
        while not self.stop.wait(self.interval_seconds):
            current = _proc_tree_rss_bytes(self.root_pid)
            self.peak_bytes = max(self.peak_bytes, current)
            if current >= self.cap_bytes:
                self.exceeded.set()
                # Persist the cap event separately because the scientific worker
                # is terminated immediately and may not reach its next checkpoint.
                _atomic_json(
                    self.event_path,
                    {
                        "schema_name": "phase05_resource_cap_event",
                        "stage": self.stage,
                        "status": "aggregate_process_tree_rss_cap_exceeded",
                        "root_pid": self.root_pid,
                        "observed_process_tree_rss_bytes": current,
                        "cap_bytes": self.cap_bytes,
                        "current_ordinal": self.current_ordinal,
                        "recorded_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    },
                )
                # The caller has already checkpointed the in-progress stage.
                # Terminate fail-closed rather than risk the prior Tier B OOM.
                os.kill(self.root_pid, signal.SIGTERM)
                return

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop.set()
        self.thread.join(timeout=1)

    def verify(self) -> int:
        current = _proc_tree_rss_bytes(self.root_pid)
        self.peak_bytes = max(self.peak_bytes, current)
        if self.exceeded.is_set() or current >= self.cap_bytes:
            raise Phase05ProductError("aggregate_process_tree_rss_cap_exceeded")
        return self.peak_bytes


def _tree_size(paths: list[Path], root: Path) -> int:
    seen: set[Path] = set()
    total = 0
    for base in paths:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            resolved = path.resolve()
            resolved.relative_to(root)
            if resolved not in seen:
                seen.add(resolved)
                total += resolved.stat().st_size
    return total


def _phase05_disk_usage(root: Path, products: list[dict[str, Any]]) -> int:
    # Count retained Phase 05 metadata/Tier-B/provenance trees plus the exact
    # frozen selected product identities. Avoid counting unrelated historical
    # Phase 02-04 archive caches as Phase 05 campaign storage.
    campaign_bytes = _tree_size(
        [root / "data/derived/phase05", root / "data/raw/phase05-metadata-expansion-v1"], root
    )
    selected_product_bytes = sum(
        int(item.get("size_bytes", 0))
        for item in products
        if item.get("status") in {"downloaded", "cache_reused"}
    )
    # Reserve 2 KiB per identity for cache indices, progress entries, and
    # compact Freeze A descriptors.
    return campaign_bytes + selected_product_bytes + PRODUCT_IDENTITIES_CAP * 2048


def _phase05_disk_usage_from_checkpoint(state: dict[str, Any]) -> int:
    product_bytes = sum(
        int(item.get("size_bytes", 0)) + int(item.get("reserved_bytes_charged", 0))
        for item in state["products"]
    )
    return int(state["phase05_disk_bytes_start"]) + product_bytes + PRODUCT_IDENTITIES_CAP * 2048


def _product_record(queue_item: dict, status: str, **kwargs: Any) -> dict:
    return {
        **{
            key: queue_item[key]
            for key in (
                "ordinal",
                "window_ordinal",
                "window_id",
                "exposure_ordinal",
                "exposure_id",
                "product_identity",
                "product_kind",
                "url",
            )
        },
        "status": status,
        **kwargs,
    }


def _settle_pending_product(
    state: dict[str, Any], target: Path, item: dict[str, Any], *, failed: str
) -> None:
    cap = int(state.get("pending_product_reservation_bytes", 0))
    state["reserved_archive_bytes"] = max(0, int(state.get("reserved_archive_bytes", 0)) - cap)
    # After an interrupted request, the remaining reservation is charged
    # conservatively because its transport outcome cannot be reconstructed.
    if failed == "interrupted_request_unknown":
        state["archive_bytes_charged"] = int(state.get("archive_bytes_charged", 0)) + cap
        state["attempts_charged"] = int(state.get("attempts_charged", 0)) + PER_PRODUCT_ATTEMPTS
        state["acquisition_active_seconds"] = (
            float(state.get("acquisition_active_seconds", 0))
            + PER_REQUEST_TIMEOUT_SECONDS * PER_PRODUCT_ATTEMPTS
        )
    state["pending_product_reservation_bytes"] = 0
    state["pending_active_reservation_seconds"] = 0
    state["pending_product_ordinal"] = None
    state["products"].append(
        _product_record(
            item,
            failed,
            reserved_bytes_charged=cap,
            attempts_charged=(
                PER_PRODUCT_ATTEMPTS if failed == "interrupted_request_unknown" else 0
            ),
        )
    )
    _atomic_json(target, state)


def _close_product_queue_after_rss_event(
    state: dict[str, Any], target: Path, queue: dict[str, Any], event: dict[str, Any]
) -> None:
    """Preserve the breached row and close the exact remaining queue without retry."""
    current = event.get("current_ordinal")
    completed = len(state["products"])
    for ordinal in range(completed, PRODUCT_IDENTITIES_CAP):
        item = queue["products"][ordinal]
        if ordinal == current:
            state["products"].append(
                _product_record(
                    item,
                    "resource_cap_exceeded",
                    failure="aggregate_process_tree_rss_cap_exceeded",
                    response_bytes_charged=0,
                    attempts_charged=0,
                )
            )
        else:
            state["products"].append(
                _product_record(
                    item,
                    "not_attempted_resource_cap",
                    failure="aggregate_process_tree_rss_cap_exceeded",
                    response_bytes_charged=0,
                    attempts_charged=0,
                )
            )
    state["status"] = "resource_cap_exceeded"
    state["peak_process_tree_rss_bytes"] = max(
        int(state.get("peak_process_tree_rss_bytes", 0)),
        int(event["observed_process_tree_rss_bytes"]),
    )
    state["resource_cap_event"] = {
        "path": RSS_EVENT_PATH.as_posix(),
        "sha256": _canonical_sha(event),
        "event": event,
    }
    _atomic_json(target, state)


def run_product_acquisition(
    root: Path,
    *,
    queue_path: Path,
    binding_path: Path,
    planning_binding_commit: str,
    planning_push_attestation_sha256: str,
    state_path: Path = PRODUCT_STATE_PATH,
    transport=None,
) -> dict[str, Any]:
    """Acquire exact queue products; stop before candidate/blind execution."""
    root = root.resolve()
    queue_file = _resolve_project_path(root, queue_path).resolve(strict=True)
    queue = _read_json(queue_file)
    binding_file = _resolve_project_path(root, binding_path).resolve(strict=True)
    binding = _read_json(binding_file)
    code_head = str(binding.get("code_head", ""))
    queue_file_sha256 = sha256_file(queue_file)[0]
    validate_execution_binding(binding, queue, queue_file_sha256)
    if (
        len(planning_binding_commit) != 40
        or any(ch not in "0123456789abcdef" for ch in planning_binding_commit)
        or len(planning_push_attestation_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in planning_push_attestation_sha256)
    ):
        raise Phase05ProductError("planning_binding_push_proof_invalid")
    actual_code = __import__(
        "indoria.experiments.provenance", fromlist=["source_identity"]
    ).source_identity(root)
    if actual_code.get("git_dirty") is not False or actual_code.get("git_head") != code_head:
        raise Phase05ProductError("product_acquisition_requires_exact_clean_bound_code")
    phase00 = load_phase00_config(root / PHASE00_CONFIG, root)
    _phase02, _phase02_sha = _load_accepted_phase02_config(root)
    target = _resolve_project_path(root, state_path)
    if target.exists():
        state = _read_json(target)
        if (
            state.get("queue_sha256") != queue["queue_sha256"]
            or state.get("binding_sha256") != binding.get("binding_sha256")
            or state.get("code_head") != code_head
            or state.get("schema_name") != "phase05_product_acquisition_progress"
            or state.get("queue_artifact_sha256") != queue_file_sha256
            or state.get("binding_artifact_sha256") != sha256_file(binding_file)[0]
            or state.get("planning_binding_commit") != planning_binding_commit
            or state.get("planning_push_attestation_sha256") != planning_push_attestation_sha256
        ):
            raise Phase05ProductError("product_progress_parent_mismatch")
    else:
        state = {
            "schema_name": "phase05_product_acquisition_progress",
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "status": "in_progress",
            "queue_sha256": queue["queue_sha256"],
            "binding_sha256": binding["binding_sha256"],
            "binding_artifact_path": binding_path.as_posix(),
            "binding_artifact_sha256": sha256_file(binding_file)[0],
            "planning_binding_commit": planning_binding_commit,
            "planning_push_attestation_sha256": planning_push_attestation_sha256,
            "queue_artifact_path": queue_path.as_posix(),
            "queue_artifact_sha256": queue_file_sha256,
            "code_head": code_head,
            "products": [],
            "windows": [],
            "reserved_archive_bytes": 0,
            "pending_product_reservation_bytes": 0,
            "pending_active_reservation_seconds": 0,
            "pending_product_ordinal": None,
            "archive_bytes_charged": 0,
            "network_product_requests_charged": 0,
            "attempts_charged": 0,
            "acquisition_active_seconds": 0.0,
            "preparation_elapsed_seconds": 0.0,
            "peak_process_tree_rss_bytes": _proc_tree_rss_bytes(os.getpid()),
            "phase05_disk_bytes_start": _phase05_disk_usage(root, []),
            "limits": queue["limits"],
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
    if state.get("pending_product_ordinal") is not None:
        index = int(state["pending_product_ordinal"])
        if index < 0 or index >= len(queue["products"]):
            raise Phase05ProductError("pending_product_ordinal_invalid")
        if len(state["products"]) != index:
            raise Phase05ProductError("interrupted_product_progress_order_invalid")
        _settle_pending_product(
            state,
            target,
            queue["products"][index],
            failed="interrupted_request_unknown",
        )
    if len(state["products"]) > PRODUCT_IDENTITIES_CAP:
        raise Phase05ProductError("product_progress_exceeds_frozen_queue")
    client = ArchiveClient(
        root,
        phase00.raw,
        phase00.cache,
        user_agent=PRODUCT_USER_AGENT,
        attempts=PER_PRODUCT_ATTEMPTS,
        interval=max(1.0, float(phase00.network["interval_seconds"])),
        timeout=PER_REQUEST_TIMEOUT_SECONDS,
        max_bytes=int(phase00.network["max_product_bytes"]),
        transport=transport,
    )
    guard = _RSSGuard(root / RSS_EVENT_PATH, stage="product_acquisition", cap_bytes=RSS_CAP_BYTES)
    completed = {int(item["ordinal"]): item for item in state["products"]}
    if list(completed) != list(range(len(completed))):
        raise Phase05ProductError("product_progress_not_canonical_prefix")
    for ordinal, recorded in completed.items():
        queued = queue["products"][ordinal]
        if any(
            recorded.get(key) != queued.get(key)
            for key in (
                "ordinal",
                "window_ordinal",
                "window_id",
                "exposure_ordinal",
                "exposure_id",
                "product_identity",
                "product_kind",
                "url",
            )
        ):
            raise Phase05ProductError("product_progress_queue_parent_mismatch")
    if (root / RSS_EVENT_PATH).exists():
        event = _read_json(root / RSS_EVENT_PATH)
        if (
            event.get("status") != "aggregate_process_tree_rss_cap_exceeded"
            or event.get("stage") != "product_acquisition"
        ):
            raise Phase05ProductError("resource_cap_event_schema_invalid")
        if state.get("pending_product_ordinal") is not None:
            index = int(state["pending_product_ordinal"])
            _settle_pending_product(
                state,
                target,
                queue["products"][index],
                failed="interrupted_request_unknown",
            )
        _close_product_queue_after_rss_event(state, target, queue, event)
        return {
            "artifact": target.relative_to(root).as_posix(),
            "sha256": sha256_file(target)[0],
            "status": state["status"],
            "products_accounted": len(state["products"]),
            "successful_products": sum(
                item["status"] in {"downloaded", "cache_reused"} for item in state["products"]
            ),
            "failed_products": sum(
                item["status"] not in {"downloaded", "cache_reused"} for item in state["products"]
            ),
            "archive_bytes_charged": state["archive_bytes_charged"],
            "requests": state["network_product_requests_charged"],
            "attempts": state["attempts_charged"],
            "acquisition_active_seconds": state["acquisition_active_seconds"],
            "peak_process_tree_rss_bytes": max(
                int(state["peak_process_tree_rss_bytes"]),
                int(event["observed_process_tree_rss_bytes"]),
            ),
        }
    with guard:
        for queue_item in queue["products"][len(completed) :]:
            guard.current_ordinal = int(queue_item["ordinal"])
            guard.verify()
            if float(state["acquisition_active_seconds"]) >= ACQUISITION_SECONDS_CAP:
                state["status"] = "acquisition_budget_exhausted"
                break
            if (
                PREVIOUS_ACTIVE_SECONDS
                + float(state["acquisition_active_seconds"])
                + float(state.get("preparation_elapsed_seconds", 0))
                >= CAMPAIGN_SECONDS_CAP
            ):
                state["status"] = "campaign_active_budget_exhausted"
                break
            disk_before = _phase05_disk_usage_from_checkpoint(state)
            if disk_before >= DISK_CAP_BYTES:
                state["status"] = "disk_budget_exhausted"
                break
            # First validate a same-identity cache without making a request.
            product_started = time.monotonic()
            kind = "science_full" if queue_item["product_kind"] == "science" else "mask_full"
            path = None
            digest = None
            size = None
            evidence: dict[str, Any] = {}
            try:
                path, digest, size = asyncio.run(
                    client.get(
                        queue_item["url"],
                        offline=True,
                        media_type="application/fits",
                        kind=kind,
                        max_bytes=int(phase00.network["max_product_bytes"]),
                    )
                )
                evidence = dict(client.last_evidence)
                product_status = "cache_reused"
                response_bytes = 0
                attempt_count = 0
            except (
                ArchiveError,
                DeadlineError,
                IntegrityError,
                OfflineError,
                OSError,
                ValueError,
            ) as cache_error:
                evidence = dict(client.last_evidence)
                if not (
                    isinstance(cache_error, OfflineError)
                    and str(cache_error) == "offline_cache_miss"
                ):
                    state["products"].append(
                        _product_record(
                            queue_item,
                            "cache_integrity_failure",
                            failure=f"{type(cache_error).__name__}:{str(cache_error)[:250]}",
                            request_evidence=evidence,
                        )
                    )
                    state["acquisition_active_seconds"] = float(
                        state["acquisition_active_seconds"]
                    ) + (time.monotonic() - product_started)
                    _atomic_json(target, state)
                    continue
                remaining = (
                    ARCHIVE_BYTE_CAP
                    - int(state["archive_bytes_charged"])
                    - int(state["reserved_archive_bytes"])
                )
                if remaining <= 0:
                    state["status"] = "archive_byte_budget_exhausted"
                    break
                if (
                    int(state["acquisition_active_seconds"])
                    + PER_REQUEST_TIMEOUT_SECONDS * PER_PRODUCT_ATTEMPTS
                    > ACQUISITION_SECONDS_CAP
                    or PREVIOUS_ACTIVE_SECONDS
                    + float(state["acquisition_active_seconds"])
                    + float(state.get("preparation_elapsed_seconds", 0))
                    + PER_REQUEST_TIMEOUT_SECONDS * PER_PRODUCT_ATTEMPTS
                    > CAMPAIGN_SECONDS_CAP
                ):
                    state["status"] = "campaign_active_time_reservation_exhausted"
                    break
                disk_remaining = DISK_CAP_BYTES - disk_before
                reservation = min(PER_PRODUCT_BYTES, remaining, disk_remaining)
                if reservation <= 0:
                    state["status"] = "disk_budget_exhausted"
                    break
                if (
                    int(state["attempts_charged"]) + PER_PRODUCT_ATTEMPTS
                    > PRODUCT_IDENTITIES_CAP * PER_PRODUCT_ATTEMPTS
                ):
                    state["status"] = "attempt_budget_exhausted"
                    break
                state["pending_product_ordinal"] = int(queue_item["ordinal"])
                state["pending_product_reservation_bytes"] = reservation
                state["pending_active_reservation_seconds"] = (
                    PER_REQUEST_TIMEOUT_SECONDS * PER_PRODUCT_ATTEMPTS
                )
                state["reserved_archive_bytes"] = int(state["reserved_archive_bytes"]) + reservation
                state["network_product_requests_charged"] = (
                    int(state["network_product_requests_charged"]) + 1
                )
                _atomic_json(target, state)
                try:
                    path, digest, size = asyncio.run(
                        client.get(
                            queue_item["url"],
                            media_type="application/fits",
                            kind=kind,
                            max_bytes=reservation,
                        )
                    )
                    evidence = dict(client.last_evidence)
                    response_bytes = int(evidence.get("bytes_received", size))
                    attempt_count = len(evidence.get("attempts", []))
                    product_status = "downloaded"
                except (
                    ArchiveError,
                    DeadlineError,
                    IntegrityError,
                    OfflineError,
                    OSError,
                    ValueError,
                ) as request_error:
                    evidence = dict(client.last_evidence)
                    response_bytes = int(evidence.get("bytes_received", 0))
                    attempt_count = len(evidence.get("attempts", []))
                    product_status = "unavailable"
                    failure = f"{type(request_error).__name__}:{str(request_error)[:250]}"
                elapsed = time.monotonic() - product_started
                state["reserved_archive_bytes"] = max(
                    0, int(state["reserved_archive_bytes"]) - reservation
                )
                state["pending_product_reservation_bytes"] = 0
                state["pending_active_reservation_seconds"] = 0
                state["pending_product_ordinal"] = None
                state["archive_bytes_charged"] = (
                    int(state["archive_bytes_charged"]) + response_bytes
                )
                state["attempts_charged"] = int(state["attempts_charged"]) + attempt_count
                state["acquisition_active_seconds"] = (
                    float(state["acquisition_active_seconds"]) + elapsed
                )
                if (
                    response_bytes > reservation
                    or state["archive_bytes_charged"] > ARCHIVE_BYTE_CAP
                ):
                    raise Phase05ProductError("archive_byte_cap_exceeded")
                if product_status == "unavailable":
                    state["products"].append(
                        _product_record(
                            queue_item,
                            product_status,
                            failure=failure,
                            response_bytes_charged=response_bytes,
                            attempts_charged=attempt_count,
                            request_evidence=evidence,
                        )
                    )
                    _atomic_json(target, state)
                    continue
                if attempt_count > PER_PRODUCT_ATTEMPTS:
                    raise Phase05ProductError("transport_attempt_cap_exceeded")
            state["products"].append(
                _product_record(
                    queue_item,
                    product_status,
                    path=path.resolve().relative_to(root).as_posix(),
                    sha256=digest,
                    size_bytes=int(size),
                    response_bytes_charged=response_bytes,
                    attempts_charged=attempt_count,
                    cache_hit=(product_status == "cache_reused"),
                    request_evidence=evidence,
                )
            )
            if product_status == "cache_reused":
                state["acquisition_active_seconds"] = float(state["acquisition_active_seconds"]) + (
                    time.monotonic() - product_started
                )
            _atomic_json(target, state)
            if _phase05_disk_usage_from_checkpoint(state) > DISK_CAP_BYTES:
                state["status"] = "disk_budget_exhausted"
                _atomic_json(target, state)
                break
        for queue_item in queue["products"][len(state["products"]) :]:
            state["products"].append(
                _product_record(
                    queue_item,
                    "not_attempted_due_resource_cap",
                    failure=state.get("status", "campaign_resource_cap"),
                    response_bytes_charged=0,
                    attempts_charged=0,
                )
            )
        _atomic_json(target, state)
    state["peak_process_tree_rss_bytes"] = max(
        int(state.get("peak_process_tree_rss_bytes", 0)),
        guard.peak_bytes,
        _proc_tree_rss_bytes(os.getpid()),
    )
    if state.get("status") == "in_progress":
        state["status"] = (
            "complete" if len(state["products"]) == PRODUCT_IDENTITIES_CAP else "partial"
        )
    state["updated_at_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    _atomic_json(target, state)
    return {
        "artifact": target.relative_to(root).as_posix(),
        "sha256": sha256_file(target)[0],
        "status": state["status"],
        "products_accounted": len(state["products"]),
        "successful_products": sum(
            item["status"] in {"downloaded", "cache_reused"} for item in state["products"]
        ),
        "failed_products": sum(
            item["status"] not in {"downloaded", "cache_reused"} for item in state["products"]
        ),
        "archive_bytes_charged": state["archive_bytes_charged"],
        "requests": state["network_product_requests_charged"],
        "attempts": state["attempts_charged"],
        "acquisition_active_seconds": state["acquisition_active_seconds"],
        "peak_process_tree_rss_bytes": state["peak_process_tree_rss_bytes"],
    }


def _window_deadline(_signum: int, _frame: Any) -> None:
    raise TimeoutError("phase05_per_window_preparation_deadline")


def prepare_frozen_windows(
    root: Path, queue_path: Path, state_path: Path = PRODUCT_STATE_PATH
) -> dict[str, Any]:
    """Run accepted image/mask preparation and fixed-ROI WCS checks only."""
    from indoria.benchmark.curate import _wcs_window_quality
    from indoria.experiments.provenance import source_identity

    root = root.resolve()
    queue_file = _resolve_project_path(root, queue_path).resolve(strict=True)
    queue = _read_json(queue_file)
    state_file = _resolve_project_path(root, state_path).resolve(strict=True)
    state = _read_json(state_file)
    code = source_identity(root)
    if code.get("git_dirty") is not False or code.get("git_head") != state.get("code_head"):
        raise Phase05ProductError("preparation_requires_bound_clean_code")
    if (
        queue.get("queue_sha256") != state.get("queue_sha256")
        or sha256_file(queue_file)[0] != state.get("queue_artifact_sha256")
        or len(state.get("products", [])) != PRODUCT_IDENTITIES_CAP
        or state.get("status")
        not in {
            "complete",
            "partial",
            "disk_budget_exhausted",
            "archive_byte_budget_exhausted",
            "acquisition_budget_exhausted",
            "campaign_active_budget_exhausted",
            "campaign_active_time_reservation_exhausted",
            "attempt_budget_exhausted",
            "resource_cap_exceeded",
        }
    ):
        raise Phase05ProductError("preparation_product_state_parent_invalid")
    binding_file = _resolve_project_path(root, Path(state["binding_artifact_path"])).resolve(
        strict=True
    )
    binding = _read_json(binding_file)
    if sha256_file(binding_file)[0] != state.get("binding_artifact_sha256") or binding.get(
        "binding_sha256"
    ) != state.get("binding_sha256"):
        raise Phase05ProductError("preparation_execution_binding_parent_mismatch")
    validate_execution_binding(binding, queue, state["queue_artifact_sha256"])
    if (
        len(str(state.get("planning_binding_commit", ""))) != 40
        or len(str(state.get("planning_push_attestation_sha256", ""))) != 64
    ):
        raise Phase05ProductError("preparation_planning_push_proof_missing")
    phase02, _phase02_sha = _load_accepted_phase02_config(root)
    if int(phase02.values["preparation"]["roi_pixels"]) != 1024:
        raise Phase05ProductError("accepted_phase02_roi_contract_invalid")
    product_by_ordinal = {int(item["ordinal"]): item for item in state["products"]}
    windows = list(state.get("windows", []))
    if [int(item["ordinal"]) for item in windows] != list(range(len(windows))):
        raise Phase05ProductError("preparation_progress_order_invalid")
    if windows and windows[-1].get("status") == "preparation_in_progress":
        interrupted = windows[-1]
        interrupted.update(
            {
                "status": "preparation_interrupted_unknown",
                "failure": "process_terminated_during_preparation; window not rerun",
                "preparation_elapsed_seconds": PER_WINDOW_SECONDS,
                "resource_reservation_seconds_charged": PER_WINDOW_SECONDS,
            }
        )
        state["preparation_elapsed_seconds"] = (
            float(state.get("preparation_elapsed_seconds", 0)) + PER_WINDOW_SECONDS
        )
        state["preparation_reserved_seconds"] = 0
        _atomic_json(state_file, state)
    guard = _RSSGuard(root / RSS_EVENT_PATH, stage="preparation", cap_bytes=RSS_CAP_BYTES)
    resource_event_path = root / RSS_EVENT_PATH
    if resource_event_path.exists():
        event = _read_json(resource_event_path)
        if event.get("status") != "aggregate_process_tree_rss_cap_exceeded":
            raise Phase05ProductError("resource_cap_event_schema_invalid")
        prep_event = event.get("stage") == "preparation"
        if prep_event and windows and windows[-1].get("status") == "preparation_in_progress":
            windows[-1].update(
                {
                    "status": "preparation_resource_cap_exceeded",
                    "failure": "aggregate_process_tree_rss_cap_exceeded",
                    "preparation_elapsed_seconds": PER_WINDOW_SECONDS,
                    "resource_reservation_seconds_charged": PER_WINDOW_SECONDS,
                }
            )
            state["preparation_elapsed_seconds"] = (
                float(state.get("preparation_elapsed_seconds", 0)) + PER_WINDOW_SECONDS
            )
        ordinal_start = len(windows)
        for ordinal in range(ordinal_start, WINDOWS_CAP):
            window = queue["windows"][ordinal]
            status = (
                "preparation_resource_cap_exceeded"
                if prep_event
                and ordinal == event.get("current_ordinal")
                and ordinal >= ordinal_start
                else "not_attempted_resource_cap"
            )
            windows.append(
                {
                    "ordinal": ordinal,
                    "window_id": window["window_id"],
                    "status": status,
                    "failure": "aggregate_process_tree_rss_cap_exceeded",
                    "product_artifacts": [],
                    "exposures": [],
                    "fixed_roi_wcs_quality": None,
                    "fits_midpoint_tai_mjd": [],
                    "fits_gap_minutes": [],
                    "fits_span_minutes": None,
                    "cadence_stratum_preserved": False,
                    "preparation_elapsed_seconds": (
                        PER_WINDOW_SECONDS if status == "preparation_resource_cap_exceeded" else 0.0
                    ),
                }
            )
        state["windows"] = windows
        state["status"] = "resource_cap_exceeded"
        state["preparation_peak_process_tree_rss_bytes"] = max(
            int(state.get("preparation_peak_process_tree_rss_bytes", 0)),
            int(event["observed_process_tree_rss_bytes"]),
        )
        state["resource_cap_event"] = {
            "path": RSS_EVENT_PATH.as_posix(),
            "sha256": _canonical_sha(event),
            "event": event,
        }
        state["preparation_status_counts"] = dict(
            sorted(Counter(item["status"] for item in windows).items())
        )
        _atomic_json(state_file, state)
        return {
            "path": state_file.relative_to(root).as_posix(),
            "sha256": sha256_file(state_file)[0],
            "windows": len(windows),
            "status_counts": state["preparation_status_counts"],
            "peak_process_tree_rss_bytes": int(event["observed_process_tree_rss_bytes"]),
            "preparation_elapsed_seconds": state["preparation_elapsed_seconds"],
        }
    with guard:
        for window in queue["windows"][len(windows) :]:
            ordinal = int(window["ordinal"])
            guard.current_ordinal = ordinal
            if (
                PREVIOUS_ACTIVE_SECONDS
                + float(state.get("acquisition_active_seconds", 0))
                + float(state.get("preparation_elapsed_seconds", 0))
                + PER_WINDOW_SECONDS
                > CAMPAIGN_SECONDS_CAP
            ):
                record = {
                    "ordinal": ordinal,
                    "window_id": window["window_id"],
                    "status": "not_attempted_campaign_time_cap",
                    "failure": "cumulative_automated_active_time_cap",
                    "product_artifacts": [],
                    "exposures": [],
                    "fixed_roi_wcs_quality": None,
                    "fits_midpoint_tai_mjd": [],
                    "fits_gap_minutes": [],
                    "fits_span_minutes": None,
                    "cadence_stratum_preserved": False,
                    "preparation_elapsed_seconds": 0.0,
                }
                windows.append(record)
                state["windows"] = windows
                _atomic_json(state_file, state)
                continue
            started = time.monotonic()
            state["preparation_reserved_seconds"] = PER_WINDOW_SECONDS
            windows.append(
                {
                    "ordinal": ordinal,
                    "window_id": window["window_id"],
                    "status": "preparation_in_progress",
                    "started_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "resource_reservation_seconds": PER_WINDOW_SECONDS,
                }
            )
            state["windows"] = windows
            _atomic_json(state_file, state)
            previous_handler = signal.signal(signal.SIGALRM, _window_deadline)
            signal.setitimer(signal.ITIMER_REAL, PER_WINDOW_SECONDS)
            rows = []
            prepared = []
            product_artifacts = []
            failure = None
            wcs_quality = None
            midpoints: list[float] = []
            gaps_minutes: list[float] = []
            span_minutes: float | None = None
            cadence_ok = False
            expected_ordinals = [
                ordinal * EXPOSURES_PER_WINDOW * 2 + exposure_index * 2 + kind_index
                for exposure_index in range(EXPOSURES_PER_WINDOW)
                for kind_index in (0, 1)
            ]
            try:
                for product_ordinal in expected_ordinals:
                    product = product_by_ordinal.get(product_ordinal)
                    if product is None or product["status"] not in {"downloaded", "cache_reused"}:
                        failure = "exact_product_unavailable"
                        break
                    product_path = (root / str(product["path"])).resolve(strict=True)
                    product_path.relative_to(root)
                    digest, size = sha256_file(product_path)
                    if (digest, size) != (product.get("sha256"), product.get("size_bytes")):
                        failure = "downloaded_product_hash_mismatch"
                        break
                    product_artifacts.append(
                        {"ordinal": product_ordinal, "sha256": digest, "size_bytes": size}
                    )
                if failure is None:
                    for exposure in window["exposures"]:
                        identity_key = _product_key(exposure["product_identity"])
                        row = {str(k): str(v) for k, v in exposure["metadata_row"].items()}
                        sci_idx = ordinal * 12 + int(exposure["exposure_ordinal"]) * 2
                        mask_idx = sci_idx + 1
                        sci = product_by_ordinal[sci_idx]
                        mask = product_by_ordinal[mask_idx]
                        item = prepare_exposure(
                            root / sci["path"],
                            root / mask["path"],
                            row,
                            exposure_id=":".join(map(str, exposure["product_identity"])),
                        )
                        prepared.append(item)
                        rows.append(
                            {
                                "exposure_ordinal": exposure["exposure_ordinal"],
                                "exposure_id": exposure["exposure_id"],
                                "metadata_identity": identity_key,
                                "start_utc": item.start_utc,
                                "midpoint_tai_mjd": item.midpoint_tai_mjd,
                                "exposure_seconds": item.exposure_seconds,
                                "seeing_fwhm_px": item.seeing_fwhm_px,
                                "science_sha256": item.science_sha256,
                                "mask_sha256": item.mask_sha256,
                                "inspection": item.inspection,
                                "mask_evidence": item.mask_evidence,
                                "quality": item.quality,
                            }
                        )
                if failure is None and len(prepared) == EXPOSURES_PER_WINDOW:
                    wcs_quality = _wcs_window_quality(prepared, 1024)
                    midpoints = [float(item.midpoint_tai_mjd) for item in prepared]
                    gaps_minutes = [
                        (right - left) * 1440 for left, right in itertools.pairwise(midpoints)
                    ]
                    span_minutes = (midpoints[-1] - midpoints[0]) * 1440
                    stratum = str(window["stratum"])
                    stratum_ok = (
                        (20 <= span_minutes < 50)
                        if stratum == "short"
                        else (50 <= span_minutes <= 120)
                    )
                    cadence_ok = stratum_ok and all(2 <= gap <= 40 for gap in gaps_minutes)
                    window_status = "prepared" if cadence_ok else "prepared_cadence_deviation"
                elif failure == "exact_product_unavailable":
                    window_status = "product_unavailable"
                else:
                    window_status = "preparation_failed"
            except TimeoutError:
                failure = "phase05_per_window_preparation_deadline"
                window_status = "preparation_window_deadline_exceeded"
            except Exception as error:  # noqa: BLE001 - preserve any FITS/WCS preparation failure
                failure = f"prepare_or_wcs:{type(error).__name__}:{str(error)[:200]}"
                window_status = "preparation_failed"
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous_handler)
            elapsed = min(PER_WINDOW_SECONDS, time.monotonic() - started)
            guard.verify()
            windows[ordinal] = {
                "ordinal": ordinal,
                "window_id": window["window_id"],
                "status": window_status,
                "failure": failure,
                "product_artifacts": product_artifacts,
                "exposures": rows,
                "fixed_roi_wcs_quality": wcs_quality,
                "fits_midpoint_tai_mjd": midpoints,
                "fits_gap_minutes": gaps_minutes,
                "fits_span_minutes": span_minutes,
                "cadence_stratum_preserved": cadence_ok,
                "preparation_elapsed_seconds": elapsed,
            }
            state["preparation_reserved_seconds"] = 0
            state["preparation_elapsed_seconds"] = (
                float(state.get("preparation_elapsed_seconds", 0)) + elapsed
            )
            state["preparation_peak_process_tree_rss_bytes"] = max(
                int(state.get("preparation_peak_process_tree_rss_bytes", 0)), guard.peak_bytes
            )
            del prepared
            gc.collect()
            _atomic_json(state_file, state)
        if len(windows) < WINDOWS_CAP:
            for ordinal in range(len(windows), WINDOWS_CAP):
                window = queue["windows"][ordinal]
                windows.append(
                    {
                        "ordinal": ordinal,
                        "window_id": window["window_id"],
                        "status": "not_attempted_campaign_time_cap",
                        "failure": "cumulative_automated_active_time_cap",
                        "product_artifacts": [],
                        "exposures": [],
                        "fixed_roi_wcs_quality": None,
                        "fits_midpoint_tai_mjd": [],
                        "fits_gap_minutes": [],
                        "fits_span_minutes": None,
                        "cadence_stratum_preserved": False,
                        "preparation_elapsed_seconds": 0.0,
                    }
                )
            state["windows"] = windows
        state["preparation_peak_process_tree_rss_bytes"] = max(
            int(state.get("preparation_peak_process_tree_rss_bytes", 0)), guard.peak_bytes
        )
        state["preparation_status_counts"] = dict(
            sorted(Counter(item["status"] for item in windows).items())
        )
        state["prepared_at_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        _atomic_json(state_file, state)
    return {
        "path": state_file.relative_to(root).as_posix(),
        "sha256": sha256_file(state_file)[0],
        "windows": len(windows),
        "status_counts": state["preparation_status_counts"],
        "peak_process_tree_rss_bytes": state["preparation_peak_process_tree_rss_bytes"],
        "preparation_elapsed_seconds": state["preparation_elapsed_seconds"],
    }


def build_freeze_a(
    root: Path, queue_path: Path, state_path: Path = PRODUCT_STATE_PATH
) -> dict[str, Any]:
    """Seal all frozen roster rows, product results and pre-blind preparation evidence."""
    from indoria.experiments.provenance import environment_identity, source_identity

    root = root.resolve()
    queue_path_abs = _resolve_project_path(root, queue_path).resolve(strict=True)
    state_path_abs = _resolve_project_path(root, state_path).resolve(strict=True)
    queue = _read_json(queue_path_abs)
    state = _read_json(state_path_abs)
    validate_product_queue(queue, expected_code_head=state.get("code_head"))
    binding_path_abs = _resolve_project_path(root, Path(state["binding_artifact_path"])).resolve(
        strict=True
    )
    binding = _read_json(binding_path_abs)
    if (
        sha256_file(queue_path_abs)[0] != state.get("queue_artifact_sha256")
        or sha256_file(binding_path_abs)[0] != state.get("binding_artifact_sha256")
        or binding.get("binding_sha256") != state.get("binding_sha256")
    ):
        raise Phase05ProductError("freeze_a_execution_binding_artifact_mismatch")
    validate_execution_binding(binding, queue, state["queue_artifact_sha256"])
    if (
        state.get("queue_sha256") != queue.get("queue_sha256")
        or len(state.get("products", [])) != PRODUCT_IDENTITIES_CAP
        or len(state.get("windows", [])) != WINDOWS_CAP
        or [item.get("ordinal") for item in state["windows"]] != list(range(WINDOWS_CAP))
        or state.get("pending_product_ordinal") is not None
        or int(state.get("reserved_archive_bytes", 0)) != 0
    ):
        raise Phase05ProductError("freeze_a_requires_complete_ordered_denominators")
    product_map = {item["ordinal"]: item for item in state["products"]}
    if set(product_map) != set(range(PRODUCT_IDENTITIES_CAP)):
        raise Phase05ProductError("freeze_a_product_ordinal_set_invalid")
    allowed_product_statuses = {
        "downloaded",
        "cache_reused",
        "unavailable",
        "cache_integrity_failure",
        "interrupted_request_unknown",
        "resource_cap_exceeded",
        "not_attempted_due_resource_cap",
        "not_attempted_resource_cap",
    }
    if any(item.get("status") not in allowed_product_statuses for item in state["products"]):
        raise Phase05ProductError("freeze_a_product_status_invalid")
    charged_bytes = sum(
        int(item.get("response_bytes_charged", 0)) + int(item.get("reserved_bytes_charged", 0))
        for item in state["products"]
    )
    charged_attempts = sum(int(item.get("attempts_charged", 0)) for item in state["products"])
    logical_network_requests = sum(
        item.get("status")
        in {
            "downloaded",
            "unavailable",
            "interrupted_request_unknown",
        }
        for item in state["products"]
    )
    if (
        charged_bytes != int(state.get("archive_bytes_charged", -1))
        or charged_bytes > ARCHIVE_BYTE_CAP
        or charged_attempts != int(state.get("attempts_charged", -1))
        or charged_attempts > PRODUCT_IDENTITIES_CAP * PER_PRODUCT_ATTEMPTS
        or logical_network_requests != int(state.get("network_product_requests_charged", -1))
        or logical_network_requests > PRODUCT_IDENTITIES_CAP
        or float(state.get("acquisition_active_seconds", 0)) > ACQUISITION_SECONDS_CAP
        or PREVIOUS_ACTIVE_SECONDS
        + float(state.get("acquisition_active_seconds", 0))
        + float(state.get("preparation_elapsed_seconds", 0))
        > CAMPAIGN_SECONDS_CAP
    ):
        raise Phase05ProductError("freeze_a_cumulative_product_resource_reconciliation_failed")
    for item in state["products"]:
        if int(item.get("attempts_charged", 0)) > PER_PRODUCT_ATTEMPTS:
            raise Phase05ProductError("freeze_a_product_attempt_cap_exceeded")
    for descriptor in state["products"]:
        if descriptor.get("status") in {"downloaded", "cache_reused"}:
            file_path = _resolve_project_path(root, Path(descriptor["path"])).resolve(strict=True)
            digest, size = sha256_file(file_path)
            if (digest, size) != (descriptor.get("sha256"), descriptor.get("size_bytes")):
                raise Phase05ProductError("freeze_a_product_file_hash_mismatch")
        if descriptor.get("status") in {"downloaded", "unavailable", "interrupted_request_unknown"}:
            evidence = descriptor.get("request_evidence") or {}
            if evidence.get("request_url") != descriptor.get("url"):
                raise Phase05ProductError("freeze_a_request_evidence_identity_mismatch")
            if len(evidence.get("attempts", [])) > PER_PRODUCT_ATTEMPTS:
                raise Phase05ProductError("freeze_a_request_attempt_evidence_exceeds_cap")
    for item in queue["products"]:
        recorded = product_map.get(item["ordinal"])
        if recorded is None or any(
            recorded.get(key) != item.get(key)
            for key in (
                "ordinal",
                "window_ordinal",
                "window_id",
                "exposure_ordinal",
                "exposure_id",
                "product_identity",
                "product_kind",
                "url",
            )
        ):
            raise Phase05ProductError("freeze_a_product_descriptor_parent_mismatch")
    code = source_identity(root)
    if code.get("git_dirty") is not False or code.get("git_head") != state.get("code_head"):
        raise Phase05ProductError("freeze_a_requires_exact_clean_bound_code")
    environment = environment_identity(root)
    config_sha = sha256_file(root / PHASE02_CONFIG)[0]
    if config_sha != PHASE02_CONFIG_SHA256:
        raise Phase05ProductError("freeze_a_phase02_config_identity_mismatch")
    if _phase05_disk_usage_from_checkpoint(state) > DISK_CAP_BYTES:
        raise Phase05ProductError("freeze_a_phase05_disk_cap_exceeded")
    resource_event = None
    resource_event_file = root / RSS_EVENT_PATH
    if resource_event_file.exists():
        resource_event = {
            "path": RSS_EVENT_PATH.as_posix(),
            "sha256": sha256_file(resource_event_file)[0],
            "event": _read_json(resource_event_file),
        }
        if state.get("status") != "resource_cap_exceeded":
            raise Phase05ProductError("freeze_a_rss_event_not_reconciled")
    elif (
        max(
            int(state.get("peak_process_tree_rss_bytes", 0)),
            int(state.get("preparation_peak_process_tree_rss_bytes", 0)),
        )
        >= RSS_CAP_BYTES
    ):
        raise Phase05ProductError("freeze_a_unexplained_process_tree_rss_limit")
    allowed_window_statuses = {
        "prepared",
        "prepared_cadence_deviation",
        "product_unavailable",
        "preparation_failed",
        "preparation_window_deadline_exceeded",
        "preparation_interrupted_unknown",
        "not_attempted_campaign_time_cap",
        "preparation_resource_cap_exceeded",
        "not_attempted_resource_cap",
    }
    for ordinal, prepared_window in enumerate(state["windows"]):
        queue_window = queue["windows"][ordinal]
        if (
            prepared_window.get("window_id") != queue_window.get("window_id")
            or prepared_window.get("ordinal") != ordinal
            or prepared_window.get("status") not in allowed_window_statuses
        ):
            raise Phase05ProductError("freeze_a_preparation_window_parent_invalid")
        if len(prepared_window.get("exposures", [])) > EXPOSURES_PER_WINDOW:
            raise Phase05ProductError("freeze_a_preparation_exposure_count_invalid")
        if prepared_window.get("status") in {"prepared", "prepared_cadence_deviation"}:
            if len(prepared_window.get("exposures", [])) != EXPOSURES_PER_WINDOW:
                raise Phase05ProductError("freeze_a_prepared_window_lacks_six_exposures")
            if len(prepared_window.get("product_artifacts", [])) != 12:
                raise Phase05ProductError("freeze_a_prepared_window_lacks_product_hashes")
            if not isinstance(prepared_window.get("fixed_roi_wcs_quality"), dict):
                raise Phase05ProductError("freeze_a_prepared_window_lacks_wcs_screen")
            exposure_rows = prepared_window["exposures"]
            product_artifacts = prepared_window["product_artifacts"]
            expected_product_ordinals = list(range(ordinal * 12, ordinal * 12 + 12))
            if [item.get("ordinal") for item in product_artifacts] != expected_product_ordinals:
                raise Phase05ProductError("freeze_a_prepared_product_order_invalid")
            if len(prepared_window.get("fits_midpoint_tai_mjd", [])) != EXPOSURES_PER_WINDOW:
                raise Phase05ProductError("freeze_a_prepared_midpoint_count_invalid")
            midpoints = [float(value) for value in prepared_window["fits_midpoint_tai_mjd"]]
            if any(not math.isfinite(value) for value in midpoints) or any(
                right <= left for left, right in itertools.pairwise(midpoints)
            ):
                raise Phase05ProductError("freeze_a_prepared_midpoint_order_invalid")
            derived_gaps = [(right - left) * 1440 for left, right in itertools.pairwise(midpoints)]
            if any(not math.isfinite(value) for value in derived_gaps) or any(
                abs(float(actual) - expected) > 1e-9
                for actual, expected in zip(
                    prepared_window.get("fits_gap_minutes", []), derived_gaps
                )
            ):
                raise Phase05ProductError("freeze_a_prepared_gap_ledger_mismatch")
            derived_span = (midpoints[-1] - midpoints[0]) * 1440
            if abs(float(prepared_window.get("fits_span_minutes")) - derived_span) > 1e-9:
                raise Phase05ProductError("freeze_a_prepared_span_ledger_mismatch")
            for exposure_ordinal, exposure_record in enumerate(exposure_rows):
                science_product = product_map[ordinal * 12 + exposure_ordinal * 2]
                mask_product = product_map[ordinal * 12 + exposure_ordinal * 2 + 1]
                if (
                    exposure_record.get("exposure_ordinal") != exposure_ordinal
                    or exposure_record.get("science_sha256") != science_product.get("sha256")
                    or exposure_record.get("mask_sha256") != mask_product.get("sha256")
                ):
                    raise Phase05ProductError("freeze_a_prepared_exposure_product_parent_invalid")
            expected_cadence = (
                (20 <= derived_span < 50)
                if queue_window["stratum"] == "short"
                else (50 <= derived_span <= 120)
            ) and all(2 <= value <= 40 for value in derived_gaps)
            if bool(prepared_window.get("cadence_stratum_preserved")) != expected_cadence:
                raise Phase05ProductError("freeze_a_prepared_cadence_ledger_mismatch")
        if prepared_window.get("status") == "preparation_in_progress":
            raise Phase05ProductError("freeze_a_includes_in_progress_preparation")
    freeze = {
        "schema_name": "phase05_blind_observation_freeze_a",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "freeze_a_ready_for_private_commitment",
        "plan": queue["plan"],
        "code": code,
        "environment": environment,
        "phase02_config": {"path": PHASE02_CONFIG.as_posix(), "sha256": config_sha},
        "source_provenance": queue["source_contract"],
        "roster_exclusions": {
            "manifest_sha256": queue["roster"]["exclusion_manifest_sha256"],
            "roster_artifact_sha256": queue["roster"]["sha256"],
            "planning_path": queue["roster"]["planning_path"],
            "planning_commit": queue["roster"]["planning_commit"],
        },
        "roster": queue["roster"],
        "roster_selection_sha256": queue["roster_selection_sha256"],
        "product_queue_sha256": queue["queue_sha256"],
        "product_queue_artifact": {
            "planning_path": PLANNING_QUEUE_PATH,
            "sha256": state["queue_artifact_sha256"],
            "planning_commit": state["planning_binding_commit"],
        },
        "execution_binding": {
            "planning_path": PLANNING_BINDING_PATH,
            "file_sha256": state["binding_artifact_sha256"],
            "binding_sha256": state["binding_sha256"],
            "planning_commit": state["planning_binding_commit"],
            "push_attestation_sha256": state["planning_push_attestation_sha256"],
        },
        "product_acquisition_progress": {
            "path": state_path_abs.relative_to(root).as_posix(),
            "sha256": sha256_file(state_path_abs)[0],
        },
        "resource_cap_event": resource_event,
        "metadata_parents": queue["metadata_parents"],
        "limits": queue["limits"],
        "cumulative_resource_ledger": {
            "roster_metadata": {
                "logical_requests": 48,
                "new_response_bytes": 812839051,
                "prior_retained_response_bytes_separately_charged": 497954062,
            },
            "tier_b": {
                "archive_requests": 0,
                "archive_bytes": 0,
                "active_seconds": 18136.790566479,
                "peak_rss_bytes": 4397207552,
                "status": "historical_failed_over_4_gib_rss; no_retry_authorized",
            },
            "phase05_products": {
                "distinct_product_identities": len(state["products"]),
                "network_logical_requests": state["network_product_requests_charged"],
                "network_attempts": state["attempts_charged"],
                "archive_response_bytes": state["archive_bytes_charged"],
                "acquisition_active_seconds": state["acquisition_active_seconds"],
                "preparation_active_seconds": state.get("preparation_elapsed_seconds", 0),
                "peak_process_tree_rss_bytes": max(
                    state["peak_process_tree_rss_bytes"],
                    state.get("preparation_peak_process_tree_rss_bytes", 0),
                ),
            },
            "historical_project_peak_rss_bytes": 4397207552,
            "current_package2_rss_limit_bytes": RSS_CAP_BYTES,
            "campaign_active_seconds_pre_freeze_a": PREVIOUS_ACTIVE_SECONDS
            + state["acquisition_active_seconds"]
            + state.get("preparation_elapsed_seconds", 0),
            "campaign_metadata_response_bytes_project_aggregate": PREVIOUS_METADATA_BYTES,
        },
        "ordered_windows": [
            {
                "ordinal": queue_window["ordinal"],
                "window_id": queue_window["window_id"],
                "field_id": queue_window["field_id"],
                "utc_night": queue_window["utc_night"],
                "stratum": queue_window["stratum"],
                "metadata_domain": queue_window["metadata_domain"],
                "physical_window": queue_window["physical_window"],
                "products": [
                    product_map[product["ordinal"]]
                    for product in queue["products"]
                    if product["window_ordinal"] == queue_window["ordinal"]
                ],
                "preparation": state["windows"][queue_window["ordinal"]],
                "blind_candidate_generation": False,
                "truth_access": False,
            }
            for queue_window in queue["windows"]
        ],
        "candidate_or_truth_data_present": False,
        "freeze_sha256": None,
    }
    freeze["freeze_sha256"] = _canonical_sha(
        {key: value for key, value in freeze.items() if key != "freeze_sha256"}
    )
    return freeze


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="indoria-phase05-products")
    sub = parser.add_subparsers(dest="command", required=True)
    queue_parser = sub.add_parser("queue")
    queue_parser.add_argument("--root", type=Path, default=Path.cwd())
    queue_parser.add_argument("--out", type=Path, required=True)
    bind_parser = sub.add_parser("bind")
    bind_parser.add_argument("--root", type=Path, default=Path.cwd())
    bind_parser.add_argument("--queue", type=Path, required=True)
    bind_parser.add_argument("--code-head", required=True)
    bind_parser.add_argument("--out", type=Path, required=True)
    run_parser = sub.add_parser("acquire")
    run_parser.add_argument("--root", type=Path, default=Path.cwd())
    run_parser.add_argument("--queue", type=Path, required=True)
    run_parser.add_argument("--binding", type=Path, required=True)
    run_parser.add_argument("--planning-binding-commit", required=True)
    run_parser.add_argument("--planning-push-attestation-sha256", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--root", type=Path, default=Path.cwd())
    prepare_parser.add_argument("--queue", type=Path, required=True)
    freeze_parser = sub.add_parser("freeze-a")
    freeze_parser.add_argument("--root", type=Path, default=Path.cwd())
    freeze_parser.add_argument("--queue", type=Path, required=True)
    freeze_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "queue":
        from indoria.experiments.provenance import source_identity

        source = source_identity(root)
        if source.get("git_dirty") is not False or not source.get("git_head"):
            raise Phase05ProductError("product_queue_requires_exact_clean_code")
        out = _resolve_project_path(root, args.out)
        if out.exists():
            raise Phase05ProductError("refuse_to_overwrite_product_queue")
        queue = build_product_queue(root)
        queue["code_head"] = source["git_head"]
        queue["queue_sha256"] = _canonical_sha(
            {key: value for key, value in queue.items() if key != "queue_sha256"}
        )
        validate_product_queue(queue, expected_code_head=source["git_head"])
        _atomic_json(out, queue)
        print(
            json.dumps(
                {
                    "path": args.out.as_posix(),
                    "sha256": sha256_file(out)[0],
                    "products": len(queue["products"]),
                    "queue_sha256": queue["queue_sha256"],
                },
                sort_keys=True,
            )
        )
    elif args.command == "bind":
        from indoria.experiments.provenance import source_identity

        source = source_identity(root)
        if source.get("git_dirty") is not False or source.get("git_head") != args.code_head:
            raise Phase05ProductError("execution_binding_requires_exact_clean_code")
        queue_file = _resolve_project_path(root, args.queue).resolve(strict=True)
        queue = _read_json(queue_file)
        validate_product_queue(queue, expected_code_head=args.code_head)
        binding = make_execution_binding(queue, args.code_head, sha256_file(queue_file)[0])
        out = _resolve_project_path(root, args.out)
        if out.exists():
            raise Phase05ProductError("refuse_to_overwrite_execution_binding")
        _atomic_json(out, binding)
        print(
            json.dumps(
                {
                    "path": args.out.as_posix(),
                    "sha256": sha256_file(out)[0],
                    "binding_sha256": binding["binding_sha256"],
                },
                sort_keys=True,
            )
        )
    elif args.command == "acquire":
        print(
            json.dumps(
                run_product_acquisition(
                    root,
                    queue_path=args.queue,
                    binding_path=args.binding,
                    planning_binding_commit=args.planning_binding_commit,
                    planning_push_attestation_sha256=args.planning_push_attestation_sha256,
                ),
                sort_keys=True,
            )
        )
    elif args.command == "prepare":
        print(json.dumps(prepare_frozen_windows(root, args.queue), sort_keys=True))
    elif args.command == "freeze-a":
        freeze = build_freeze_a(root, args.queue)
        out = _resolve_project_path(root, args.out)
        if out.exists():
            raise Phase05ProductError("refuse_to_overwrite_freeze_a")
        _atomic_json(out, freeze)
        print(
            json.dumps(
                {
                    "path": args.out.as_posix(),
                    "sha256": sha256_file(out)[0],
                    "freeze_sha256": freeze["freeze_sha256"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
