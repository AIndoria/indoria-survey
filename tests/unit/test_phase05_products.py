from __future__ import annotations

import json
from pathlib import Path

import pytest

from indoria.phase05.products import (
    ACQUISITION_SECONDS_CAP,
    ARCHIVE_BYTE_CAP,
    CAMPAIGN_ID,
    CAMPAIGN_SECONDS_CAP,
    DISK_CAP_BYTES,
    EXPANDED_DATABASE_SHA256,
    EXPANSION_CORPUS_SHA256,
    EXPOSURES_PER_WINDOW,
    PER_PRODUCT_ATTEMPTS,
    PER_PRODUCT_BYTES,
    PER_REQUEST_TIMEOUT_SECONDS,
    PER_WINDOW_SECONDS,
    PHASE03_CORPUS_SHA256,
    PLAN_COMMIT,
    PLAN_SHA256,
    PLANNING_ROSTER_PATH,
    PRODUCT_IDENTITIES_CAP,
    PRODUCT_PAIRS_CAP,
    PRODUCT_USER_AGENT,
    ROSTER_COMMIT,
    ROSTER_SHA256,
    RSS_CAP_BYTES,
    WINDOWS_CAP,
    _canonical_sha,
    _close_product_queue_after_rss_event,
    _load_accepted_phase02_config,
    _phase05_disk_usage_from_checkpoint,
    _proc_tree_rss_bytes,
    _product_key,
    _settle_pending_product,
    make_execution_binding,
    validate_execution_binding,
    validate_product_queue,
)


def _queue(code_head: str = "a" * 40) -> dict:
    windows = []
    products = []
    for window_ordinal in range(WINDOWS_CAP):
        window_id = f"window-{window_ordinal:02d}"
        exposures = []
        for exposure_ordinal in range(EXPOSURES_PER_WINDOW):
            exposure_id = f"exposure-{window_ordinal:02d}-{exposure_ordinal:02d}"
            exposures.append({"exposure_id": exposure_id})
            for kind in ("science", "mask"):
                products.append(
                    {
                        "ordinal": len(products),
                        "window_ordinal": window_ordinal,
                        "window_id": window_id,
                        "exposure_ordinal": exposure_ordinal,
                        "exposure_id": exposure_id,
                        "product_identity": [
                            f"filefracday-{window_ordinal}-{exposure_ordinal}",
                            window_ordinal,
                            1,
                            1,
                            "zr",
                        ],
                        "product_kind": kind,
                        "url": (
                            "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
                            f"{window_ordinal:02d}-{exposure_ordinal:02d}-{kind}.fits"
                        ),
                    }
                )
        windows.append(
            {
                "ordinal": window_ordinal,
                "window_id": window_id,
                "physical_window": {"physical_window_id": window_id},
                "exposures": exposures,
            }
        )
    value = {
        "schema_name": "phase05_blind_exact_product_queue",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan": {
            "path": "plans/PHASE-05-PLAN.md",
            "sha256": PLAN_SHA256,
            "containing_commit": PLAN_COMMIT,
        },
        "code_head": code_head,
        "roster": {
            "sha256": ROSTER_SHA256,
            "planning_path": PLANNING_ROSTER_PATH,
            "planning_commit": ROSTER_COMMIT,
            "exclusion_manifest_sha256": "e" * 64,
        },
        "metadata_parents": {
            "phase03_metadata_corpus": {"sha256": PHASE03_CORPUS_SHA256},
            "phase05_expansion_normalized_corpus": {"sha256": EXPANSION_CORPUS_SHA256},
            "phase05_expanded_database": {"sha256": EXPANDED_DATABASE_SHA256},
        },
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
        "windows": windows,
        "products": products,
        "queue_sha256": None,
    }
    value["queue_sha256"] = _canonical_sha(
        {key: item for key, item in value.items() if key != "queue_sha256"}
    )
    return value


def test_exact_product_queue_digest_and_order_fail_closed() -> None:
    queue = _queue()
    validate_product_queue(queue, expected_code_head="a" * 40)
    queue["products"][12]["url"] += "?substitute=1"
    with pytest.raises(ValueError, match="integrity"):
        validate_product_queue(queue)


def test_rehashed_queue_cannot_change_approved_resource_limits() -> None:
    queue = _queue()
    queue["limits"]["aggregate_worker_rss_bytes"] += 1
    queue["queue_sha256"] = _canonical_sha(
        {key: item for key, item in queue.items() if key != "queue_sha256"}
    )
    with pytest.raises(ValueError, match="integrity"):
        validate_product_queue(queue)


def test_binding_records_code_queue_and_frozen_limits() -> None:
    queue = _queue()
    queue_artifact_sha = "f" * 64
    binding = make_execution_binding(queue, "a" * 40, queue_artifact_sha)
    assert binding["code_head"] == "a" * 40
    assert binding["product_queue_sha256"] == queue["queue_sha256"]
    assert binding["authorization"]["truth_requests"] == 0
    assert binding["authorization"]["blind_execution"] is False
    assert binding["binding_sha256"] == _canonical_sha(
        {key: item for key, item in binding.items() if key != "binding_sha256"}
    )
    validate_execution_binding(binding, queue, queue_artifact_sha)
    binding["limits"]["archive_bytes"] -= 1
    with pytest.raises(ValueError, match="binding"):
        validate_execution_binding(binding, queue, queue_artifact_sha)


def test_product_identity_is_canonical_and_typed() -> None:
    assert _product_key(("20190110370961", "262", 1, 1, "zr")) == (
        '["20190110370961",262,1,1,"zr"]'
    )


def test_accepted_phase02_config_loads_with_explicit_workspace() -> None:
    project_root = Path(__file__).resolve().parents[2]
    config, digest = _load_accepted_phase02_config(project_root)
    assert digest == "0642a5e8911c2c1f9b9fe027f332056a9b764badc1eb8f1a2bfea9d96050c521"
    assert int(config.values["preparation"]["roi_pixels"]) == 1024


def test_interrupted_product_reservation_is_charged_conservatively(tmp_path: Path) -> None:
    state_path = tmp_path / "progress.json"
    item = {
        "ordinal": 0,
        "window_ordinal": 0,
        "window_id": "window",
        "exposure_ordinal": 0,
        "exposure_id": "exposure",
        "product_identity": ["filefracday", 1, 1, 1, "zr"],
        "product_kind": "science",
        "url": "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/file.fits",
    }
    state = {
        "pending_product_reservation_bytes": 4096,
        "reserved_archive_bytes": 4096,
        "pending_product_ordinal": 0,
        "archive_bytes_charged": 0,
        "attempts_charged": 0,
        "acquisition_active_seconds": 0,
        "products": [],
    }
    _settle_pending_product(state, state_path, item, failed="interrupted_request_unknown")
    persisted = json.loads(state_path.read_text())
    assert persisted["archive_bytes_charged"] == 4096
    assert persisted["attempts_charged"] == 3
    assert persisted["acquisition_active_seconds"] == 180
    assert persisted["products"][0]["status"] == "interrupted_request_unknown"
    assert persisted["reserved_archive_bytes"] == 0


def test_rss_cap_event_closes_queue_without_retry_or_substitution(tmp_path: Path) -> None:
    queue = _queue()
    target = tmp_path / "progress.json"
    state = {
        "products": [],
        "status": "in_progress",
        "peak_process_tree_rss_bytes": 100,
        "network_product_requests_charged": 0,
        "attempts_charged": 0,
        "archive_bytes_charged": 0,
        "acquisition_active_seconds": 0,
    }
    event = {
        "stage": "product_acquisition",
        "status": "aggregate_process_tree_rss_cap_exceeded",
        "observed_process_tree_rss_bytes": RSS_CAP_BYTES + 123,
        "current_ordinal": 0,
    }
    _close_product_queue_after_rss_event(state, target, queue, event)
    assert len(state["products"]) == PRODUCT_IDENTITIES_CAP
    assert state["products"][0]["status"] == "resource_cap_exceeded"
    assert state["products"][1]["status"] == "not_attempted_resource_cap"
    assert state["network_product_requests_charged"] == 0
    assert state["attempts_charged"] == 0
    assert state["peak_process_tree_rss_bytes"] == RSS_CAP_BYTES + 123


def test_disk_budget_counts_products_and_reserves_descriptors() -> None:
    state = {
        "phase05_disk_bytes_start": 100,
        "products": [
            {"status": "downloaded", "size_bytes": 123},
            {"status": "unavailable", "response_bytes_charged": 55},
        ],
    }
    assert _phase05_disk_usage_from_checkpoint(state) == 100 + 123 + PRODUCT_IDENTITIES_CAP * 2048


def test_process_tree_rss_probe_includes_current_process() -> None:
    assert _proc_tree_rss_bytes(__import__("os").getpid()) > 0
