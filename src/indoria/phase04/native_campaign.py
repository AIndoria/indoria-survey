"""Bounded archive acquisition for the frozen Phase 04 native-window roster.

This module consumes the truth-free native roster and already-retained Phase 03
metadata. It never issues a metadata search and never consults detections,
tracklets, model outputs, or known-object truth while acquiring products.
"""

from __future__ import annotations

import json
import signal
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.archive.observation_sets import observation_identity
from indoria.benchmark.cadence_execution import _load_source_population
from indoria.benchmark.curate import _prepare_window
from indoria.benchmark.retained_diagnostic import _roi_geometry
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError, IndoriaError, IntegrityError, OfflineError
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import source_identity
from indoria.phase04.budget import Phase04BudgetLedger, request_identity_sha256
from indoria.phase04.corpus import canonical_sha256, sha256_file
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json
from indoria.provenance.storage import request_key as phase00_request_key

ROSTER_PATH = Path("data/derived/phase04/native-roster.json")
DEFAULT_PROGRESS = Path("data/derived/phase04/native-campaign/product-acquisition.json")
EXPECTED_ROSTER_SHA256 = "1851bdb5a1aa0fa37f8e2bf7f6505272355d6dca3621236b85bf1b832cbbb6f6"
CAMPAIGN_ID = "phase04-v1"
MAX_PRODUCT_IDENTITIES = 384
MAX_PRODUCT_PAIRS = 192
MAX_NATIVE_WINDOWS = 32
MAX_SOURCE_BYTES = 30 * 1024**3
MAX_ACTIVE_SECONDS = 12 * 60 * 60
PRODUCT_USER_AGENT = "Indoria-Survey/0.1.0 (contact: research@indoria.org)"
PHASE02_CONFIG = Path("configs/phase02/detect-link.toml")
MAX_DISK_BYTES = 60 * 1024**3
PREPARATION_MODE = "phase04_frozen_roster_pretruth_v1"


class NativeCampaignError(ValueError):
    """The frozen Phase 04 native acquisition contract is invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise NativeCampaignError(f"native_campaign_artifact_unreadable:{path}") from error
    if not isinstance(value, dict):
        raise NativeCampaignError(f"native_campaign_artifact_not_object:{path}")
    return value


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _product_key(row: dict[str, Any]) -> tuple[str, int, int, int, str]:
    return observation_identity(row)


def _canonical_product_identity(identity: tuple[str, int, int, int, str]) -> str:
    return ":".join(map(str, identity))


def validate_native_roster(
    root: Path,
    *,
    roster_path: Path = ROSTER_PATH,
    expected_roster_sha256: str = EXPECTED_ROSTER_SHA256,
    commitment_sha256: str,
    planning_commit: str,
    execution_binding_sha256: str,
    execution_binding_commit: str,
    expected_code_head: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Require the exact selected roster and a clean code identity before I/O."""
    root = root.resolve()
    resolved = (root / roster_path).resolve()
    resolved.relative_to(root)
    roster = _read_json(resolved)
    roster_artifact_sha = sha256_file(resolved)[0]
    identity = source_identity(root)
    if (
        roster_artifact_sha != expected_roster_sha256
        or roster_artifact_sha != EXPECTED_ROSTER_SHA256
    ):
        raise NativeCampaignError("native_roster_frozen_file_hash_mismatch")
    if (
        roster.get("record_sha256")
        != "c184726742ff193a99ccf26cb8b14b145300efbab36c1b1515cd29e6fecc9db8"
    ):
        raise NativeCampaignError("native_roster_record_identity_mismatch")
    if (
        roster.get("selected_count") != MAX_NATIVE_WINDOWS
        or len(roster.get("windows", [])) != MAX_NATIVE_WINDOWS
    ):
        raise NativeCampaignError("native_roster_window_count_mismatch")
    if identity.get("git_dirty") is not False or identity.get("git_head") != expected_code_head:
        raise NativeCampaignError("native_campaign_requires_exact_clean_bound_code")
    for value in (commitment_sha256,):
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise NativeCampaignError("native_roster_commitment_digest_invalid")
    if len(planning_commit) != 40 or any(
        char not in "0123456789abcdef" for char in planning_commit
    ):
        raise NativeCampaignError("native_roster_planning_commit_invalid")
    if len(execution_binding_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in execution_binding_sha256
    ):
        raise NativeCampaignError("native_execution_binding_digest_invalid")
    if len(execution_binding_commit) != 40 or any(
        char not in "0123456789abcdef" for char in execution_binding_commit
    ):
        raise NativeCampaignError("native_execution_binding_commit_invalid")
    return roster, {
        "roster_path": resolved.relative_to(root).as_posix(),
        "roster_sha256": roster_artifact_sha,
        "roster_record_sha256": roster["record_sha256"],
        "planning_roster_commitment_sha256": commitment_sha256,
        "planning_roster_commit": planning_commit,
        "execution_binding_sha256": execution_binding_sha256,
        "execution_binding_commit": execution_binding_commit,
        "code_head": identity["git_head"],
    }


def native_product_queue(
    root: Path, roster: dict[str, Any]
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, int, int, int, str], dict[str, str]],
    dict[str, dict[str, Any]],
]:
    """Join the immutable roster to exact retained IBE rows; issue no query."""
    source_info, _metadata_records, rows_by_product = _load_source_population(root)
    corpus = source_info["corpus"]
    if (
        corpus.get("campaign_id") != "phase03-cadence-first-v1"
        or corpus.get("inventory_complete") is not True
        or corpus.get("budget", {}).get("ibe_logical_requests_charged") != 123
    ):
        raise NativeCampaignError("retained_phase03_ibe_corpus_not_complete")
    rows: dict[tuple[str, int, int, int, str], dict[str, str]] = {}
    queue = []
    for ordinal, window in enumerate(roster["windows"]):
        if window.get("retained_phase03_metadata_exposure") is not True:
            raise NativeCampaignError("native_roster_metadata_parent_missing")
        exposure_ids = [str(value) for value in window["window_exposure_ids"]]
        identities = [
            (str(row[0]), *(int(value) for value in row[1:4]), str(row[4]))
            for row in window["product_identities"]
        ]
        if len(identities) != 6 or len(set(identities)) != 6 or len(exposure_ids) != 6:
            raise NativeCampaignError("native_roster_product_window_invalid")
        window_rows = []
        for identity, exposure_id in zip(identities, exposure_ids, strict=True):
            row = rows_by_product.get(tuple(map(str, identity)))
            if row is None:
                raise NativeCampaignError("native_roster_product_missing_from_retained_metadata")
            if (
                int(row["expid"]) != int(exposure_id)
                or row["filtercode"] != "zr"
                or int(row["field"]) != int(window["field_id"])
                or row["filefracday"][:8] != window["utc_night"].replace("-", "")
            ):
                raise NativeCampaignError("native_roster_exact_metadata_join_mismatch")
            typed_identity = _product_key(row)
            rows[typed_identity] = row
            window_rows.append(row)
            for kind in ("science", "mask"):
                queue.append(
                    {
                        "ordinal": ordinal,
                        "window_id": window["window_id"],
                        "utc_night": window["utc_night"],
                        "field_id": int(window["field_id"]),
                        "exposure_id": str(exposure_id),
                        "product_identity": list(typed_identity),
                        "product_kind": kind,
                        "row": row,
                    }
                )
        if len(window_rows) != 6:
            raise NativeCampaignError("native_roster_exact_window_row_count_invalid")
    if len(queue) != MAX_PRODUCT_IDENTITIES or len(rows) != MAX_PRODUCT_PAIRS:
        raise NativeCampaignError("native_product_queue_bound_mismatch")
    return queue, rows, {item["window_id"]: item for item in roster["windows"]}


def _load_or_create_progress(
    root: Path,
    path: Path,
    binding: dict[str, Any],
    queue: list[dict[str, Any]],
) -> dict[str, Any]:
    if path.exists():
        if path.is_symlink():
            raise NativeCampaignError("native_product_progress_symlink_rejected")
        value = _read_json(path)
        if (
            value.get("schema_name") != "phase04_native_product_acquisition"
            or value.get("campaign_id") != CAMPAIGN_ID
            or value.get("frozen_roster_sha256") != binding["roster_sha256"]
            or value.get("roster_commitment_sha256") != binding["planning_roster_commitment_sha256"]
            or value.get("planning_commit") != binding["planning_roster_commit"]
            or value.get("execution_binding_sha256") != binding["execution_binding_sha256"]
            or value.get("execution_binding_commit") != binding["execution_binding_commit"]
            or value.get("code_head") != binding["code_head"]
            or value.get("queue_identity_sha256")
            != canonical_sha256(
                [
                    {
                        key: item[key]
                        for key in (
                            "ordinal",
                            "window_id",
                            "exposure_id",
                            "product_identity",
                            "product_kind",
                        )
                    }
                    for item in queue
                ]
            )
        ):
            raise NativeCampaignError("native_product_progress_parent_mismatch")
        return value
    value = {
        "schema_name": "phase04_native_product_acquisition",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "created_at_utc": _now(),
        "frozen_roster_sha256": binding["roster_sha256"],
        "frozen_roster_record_sha256": binding["roster_record_sha256"],
        "roster_commitment_sha256": binding["planning_roster_commitment_sha256"],
        "planning_commit": binding["planning_roster_commit"],
        "execution_binding_sha256": binding["execution_binding_sha256"],
        "execution_binding_commit": binding["execution_binding_commit"],
        "code_head": binding["code_head"],
        "retained_ibe_corpus_sha256": sha256_file(
            root / "data/derived/phase03-cadence-first-v1/ibe-corpus.json"
        )[0],
        "queue_identity_sha256": canonical_sha256(
            [
                {
                    key: item[key]
                    for key in (
                        "ordinal",
                        "window_id",
                        "exposure_id",
                        "product_identity",
                        "product_kind",
                    )
                }
                for item in queue
            ]
        ),
        "queue_product_identity_count": len(queue),
        "queue_pair_count": len({tuple(item["product_identity"]) for item in queue}),
        "products": [],
        "windows": [],
        "limits": {
            "native_windows": MAX_NATIVE_WINDOWS,
            "native_pairs": MAX_PRODUCT_PAIRS,
            "product_identities": MAX_PRODUCT_IDENTITIES,
            "source_bytes": MAX_SOURCE_BYTES,
            "active_seconds": MAX_ACTIVE_SECONDS,
            "new_ibe_requests": 0,
        },
        "status": "in_progress",
    }
    atomic_json(path, value)
    return value


def _cache_identity(root: Path, url: str) -> str:
    from indoria.provenance.storage import request_key

    return request_key(url, None)


def run_native_product_acquisition(
    root: Path,
    *,
    commitment_sha256: str,
    planning_commit: str,
    execution_binding_sha256: str,
    execution_binding_commit: str,
    expected_code_head: str,
    roster_path: Path = ROSTER_PATH,
    progress_path: Path = DEFAULT_PROGRESS,
    transport=None,
) -> dict[str, Any]:
    """Acquire exact science/mask identities in frozen order under campaign caps."""
    root = root.resolve()
    roster, binding = validate_native_roster(
        root,
        roster_path=roster_path,
        commitment_sha256=commitment_sha256,
        planning_commit=planning_commit,
        execution_binding_sha256=execution_binding_sha256,
        execution_binding_commit=execution_binding_commit,
        expected_code_head=expected_code_head,
    )
    queue, _rows, windows = native_product_queue(root, roster)
    target = (root / progress_path).resolve()
    target.relative_to(root)
    state = _load_or_create_progress(root, target, binding, queue)
    existing = {item["request_key"]: item for item in state["products"]}
    budget = Phase04BudgetLedger(root / "data/derived/phase04/budget-ledger.json")
    budget_state = budget.snapshot()
    if budget_state.get("pending_attempts"):
        budget_state = budget.reconcile_interrupted_attempts()
    counters = budget_state["counters"]
    if (
        counters.get("native_windows", 0) != MAX_NATIVE_WINDOWS
        or counters.get("native_pairs", 0) > MAX_PRODUCT_PAIRS
        or counters.get("native_product_identities", 0) > MAX_PRODUCT_IDENTITIES
        or counters.get("source_bytes", 0) > MAX_SOURCE_BYTES
        or counters.get("active_seconds", 0) >= MAX_ACTIVE_SECONDS
    ):
        raise NativeCampaignError("phase04_native_campaign_budget_preflight_failed")
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    client = ArchiveClient(
        root,
        phase00.raw,
        phase00.cache,
        user_agent=PRODUCT_USER_AGENT,
        attempts=phase00.network["attempts"],
        interval=phase00.network["interval_seconds"],
        timeout=phase00.network["product_timeout_seconds"],
        max_bytes=phase00.network["max_product_bytes"],
        transport=transport,
    )
    pair_keys_charged = set(state.get("charged_pair_keys", []))
    state.setdefault("charged_pair_keys", sorted(pair_keys_charged))
    pair_queue = []
    for item in queue:
        pair_key = _canonical_product_identity(tuple(item["product_identity"]))
        if pair_key not in pair_queue:
            pair_queue.append(pair_key)
    if len(pair_queue) != MAX_PRODUCT_PAIRS:
        raise NativeCampaignError("native_pair_queue_count_invalid")
    for product in queue:
        identity = tuple(product["product_identity"])
        exposure_identity = tuple(identity)
        row = product["row"]
        exposure = ScienceExposure(row)
        url = exposure.product_url_for(product["product_kind"])
        request_key = _cache_identity(root, url)
        request_identity = request_identity_sha256(
            method="GET",
            uri=url,
            headers={"User-Agent": PRODUCT_USER_AGENT, "Accept-Encoding": "identity"},
        )
        if request_key in existing:
            continue
        pair_key = _canonical_product_identity(exposure_identity)
        if pair_key not in pair_keys_charged:
            current = budget.snapshot()["counters"].get("native_pairs", 0)
            if current >= MAX_PRODUCT_PAIRS:
                state["status"] = "budget_exhausted"
                state["not_attempted_reason"] = "native_pair_cap"
                break
            # Persist intent before charging. A crash after the ledger update
            # but before the checkpoint is conservatively charged again on
            # resume rather than silently losing a selected pair.
            state.setdefault("pair_charge_intents", []).append(pair_key)
            atomic_json(target, state)
            budget.charge_counters({"native_pairs": 1})
            state["charged_pair_keys"].append(pair_key)
            pair_keys_charged.add(pair_key)
            atomic_json(target, state)
        # Try the exact existing response cache offline before reserving new I/O.
        try:
            path, digest, size = __import__("asyncio").run(
                client.get(
                    url,
                    offline=True,
                    media_type="application/fits",
                    kind="science_full" if product["product_kind"] == "science" else "mask_full",
                    max_bytes=phase00.network["max_product_bytes"],
                )
            )
            evidence = client.last_evidence.copy()
            status = "cache_reused"
            product_sha = digest
            response_bytes = 0
            cache_hit = True
        except (ArchiveError, IntegrityError, OfflineError, OSError, ValueError) as error:
            evidence = client.last_evidence.copy()
            if not (isinstance(error, OfflineError) and str(error) == "offline_cache_miss"):
                # Corrupt or mismatched cache evidence is fail-closed. Do not
                # replace it with a fresh response under the same identity.
                state["products"].append(
                    {
                        "ordinal": len(state["products"]),
                        **{
                            key: product[key]
                            for key in (
                                "window_id",
                                "exposure_id",
                                "product_identity",
                                "product_kind",
                            )
                        },
                        "request_url": url,
                        "request_key": request_key,
                        "status": "cache_integrity_failure",
                        "failure": f"{type(error).__name__}:{str(error)[:250]}",
                        "request_evidence": evidence,
                    }
                )
                atomic_json(target, state)
                existing[request_key] = state["products"][-1]
                continue
            budget_snapshot = budget.snapshot()
            current = budget_snapshot["counters"]
            source_remaining = MAX_SOURCE_BYTES - int(current.get("source_bytes", 0))
            active_remaining = MAX_ACTIVE_SECONDS - float(current.get("active_seconds", 0))
            if source_remaining <= 0 or active_remaining <= 0:
                state["status"] = "budget_exhausted"
                state["not_attempted_reason"] = "source_or_active_cap"
                break
            byte_allowance = min(int(phase00.network["max_product_bytes"]), source_remaining)
            timeout_allowance = min(
                float(phase00.network["product_timeout_seconds"]), active_remaining
            )
            prior_request = next(
                (
                    item
                    for item in budget_snapshot["requests"]
                    if item.get("identity_sha256") == request_identity
                ),
                None,
            )
            if prior_request is not None:
                # A process may have died after request settlement but before
                # its product result was checkpointed. Its internal retry
                # count is uncertain, so preserve it as unavailable.
                state["products"].append(
                    {
                        "ordinal": len(state["products"]),
                        **{
                            key: product[key]
                            for key in (
                                "window_id",
                                "exposure_id",
                                "product_identity",
                                "product_kind",
                            )
                        },
                        "request_url": url,
                        "request_key": request_key,
                        "status": "interrupted_unknown_request_outcome",
                        "failure": "budget_identity_exists_without_product_checkpoint",
                        "request_evidence": {"budget_request": prior_request},
                    }
                )
                atomic_json(target, state)
                existing[request_key] = state["products"][-1]
                continue
            attempt_id = budget.reserve_request(
                identity_sha256=request_identity,
                request_uri=url,
                service="irsa_ztf_native_products",
                logical_counter="native_product_identities",
                max_response_bytes=byte_allowance,
                timeout_seconds=timeout_allowance,
                max_attempts=3,
            )
            started = time.monotonic()
            client.timeout = timeout_allowance
            try:
                path, digest, size = __import__("asyncio").run(
                    client.get(
                        url,
                        media_type="application/fits",
                        kind="science_full"
                        if product["product_kind"] == "science"
                        else "mask_full",
                        max_bytes=byte_allowance,
                    )
                )
                evidence = client.last_evidence.copy()
                response_bytes = int(evidence.get("bytes_received", size))
                response_status = int(evidence.get("status", 200))
                cache_hit = bool(evidence.get("cache_hit"))
                elapsed = time.monotonic() - started
                budget.settle_request(
                    attempt_id,
                    response_status=response_status,
                    response_bytes=response_bytes,
                    response_sha256=None,
                    elapsed_seconds=elapsed,
                    retryable=False,
                )
                if not cache_hit:
                    budget.charge_counters({"disk_bytes": int(size)})
                status = "downloaded" if not cache_hit else "cache_reused"
                product_sha = digest
            except (ArchiveError, IntegrityError, OSError, ValueError) as error:
                evidence = client.last_evidence.copy()
                attempts = evidence.get("attempts", [])
                response_status = None
                if attempts and isinstance(attempts[-1], dict):
                    value = attempts[-1].get("status")
                    response_status = value if isinstance(value, int) else None
                response_bytes = int(evidence.get("bytes_received", 0))
                elapsed = time.monotonic() - started
                budget.settle_request(
                    attempt_id,
                    response_status=response_status,
                    response_bytes=response_bytes,
                    response_sha256=None,
                    elapsed_seconds=elapsed,
                    retryable=False,
                )
                state["products"].append(
                    {
                        "ordinal": len(state["products"]),
                        **{
                            key: product[key]
                            for key in (
                                "window_id",
                                "exposure_id",
                                "product_identity",
                                "product_kind",
                            )
                        },
                        "request_url": url,
                        "request_key": request_key,
                        "status": "unavailable",
                        "response_bytes_charged": response_bytes,
                        "failure": f"{type(error).__name__}:{str(error)[:250]}",
                        "request_evidence": evidence,
                        "cache_hit": False,
                    }
                )
                atomic_json(target, state)
                existing[request_key] = state["products"][-1]
                continue
        if cache_hit:
            prior_request = next(
                (
                    item
                    for item in budget.snapshot()["requests"]
                    if item.get("identity_sha256") == request_identity
                ),
                None,
            )
            if prior_request is None:
                budget.charge_counters({"native_product_identities": 1})
        state["products"].append(
            {
                "ordinal": len(state["products"]),
                **{
                    key: product[key]
                    for key in ("window_id", "exposure_id", "product_identity", "product_kind")
                },
                "request_url": url,
                "request_key": request_key,
                "status": status,
                "path": path.resolve().relative_to(root).as_posix(),
                "sha256": product_sha,
                "size_bytes": int(size),
                "response_bytes_charged": response_bytes,
                "cache_hit": cache_hit,
                "request_evidence": evidence,
            }
        )
        atomic_json(target, state)
        existing[request_key] = state["products"][-1]
        current = budget.snapshot()["counters"]
        if (
            current.get("source_bytes", 0) >= MAX_SOURCE_BYTES
            or current.get("active_seconds", 0) >= MAX_ACTIVE_SECONDS
        ):
            state["status"] = "budget_exhausted"
            state["not_attempted_reason"] = "source_or_active_cap"
            atomic_json(target, state)
            break
    state["updated_at_utc"] = _now()
    state["product_attempted_count"] = len(state["products"])
    state["product_success_count"] = sum(
        item.get("status") in {"downloaded", "cache_reused"} for item in state["products"]
    )
    state["product_failure_count"] = sum(
        item.get("status") not in {"downloaded", "cache_reused"} for item in state["products"]
    )
    state["window_completion"] = []
    by_window: dict[str, list[dict[str, Any]]] = {}
    for item in state["products"]:
        by_window.setdefault(item["window_id"], []).append(item)
    for window_id in windows:
        products = by_window.get(window_id, [])
        state["window_completion"].append(
            {
                "window_id": window_id,
                "ordinal": next(
                    i for i, item in enumerate(roster["windows"]) if item["window_id"] == window_id
                ),
                "expected_products": 12,
                "recorded_products": len(products),
                "complete": len(products) == 12
                and all(item.get("status") in {"downloaded", "cache_reused"} for item in products),
            }
        )
    state["window_success_count"] = sum(item["complete"] for item in state["window_completion"])
    if state.get("status") == "in_progress":
        state["status"] = "complete" if len(state["products"]) == len(queue) else "partial"
    state["budget_counters_final"] = budget.snapshot()["counters"]
    atomic_json(target, state)
    digest, size = sha256_file(target)
    return {
        "artifact": target.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "status": state["status"],
        "products": state["product_attempted_count"],
        "successes": state["product_success_count"],
        "failures": state["product_failure_count"],
        "complete_windows": state["window_success_count"],
        "budget_counters": state["budget_counters_final"],
    }


def _load_phase04_product_state(root: Path, path: Path, expected_sha256: str) -> dict[str, Any]:
    target = (root / path).resolve()
    target.relative_to(root)
    if not target.is_file() or target.is_symlink() or sha256_file(target)[0] != expected_sha256:
        raise NativeCampaignError("native_product_acquisition_parent_mismatch")
    value = _read_json(target)
    if (
        value.get("schema_name") != "phase04_native_product_acquisition"
        or value.get("campaign_id") != CAMPAIGN_ID
        or value.get("frozen_roster_sha256") != EXPECTED_ROSTER_SHA256
        or value.get("queue_product_identity_count") != MAX_PRODUCT_IDENTITIES
        or value.get("queue_pair_count") != MAX_PRODUCT_PAIRS
        or value.get("status") != "complete"
    ):
        raise NativeCampaignError("native_product_acquisition_record_invalid")
    return value


def _native_prep_caps(root: Path, source_info: dict[str, Any]) -> dict[str, Any]:
    _source, metadata_records, rows_by_product = _load_source_population(root)
    rows = list(rows_by_product.values())
    return {
        "pair_identities": set(),
        "max_unique_pairs": MAX_PRODUCT_PAIRS,
        "product_identities": set(),
        "max_products": MAX_PRODUCT_IDENTITIES,
        "product_cache": {},
        "product_cache_reused": [],
        "unavailable_products": {},
        "transferred_bytes": 0,
        "transferred_bytes_this_run": 0,
        "max_bytes": MAX_SOURCE_BYTES,
        "acquisition_started": time.monotonic(),
        "active_seconds": MAX_ACTIVE_SECONDS,
        "all_rows": rows,
        "census_path": "data/derived/phase03-cadence-first-v1/cadence-population.json",
        "census_sha256": sha256_file(source_info["population_path"])[0],
        "selection_method": PREPARATION_MODE,
        "candidate_index": 0,
        "window_selection_evidence": {},
        "row_parent": None,
        "metadata_records": metadata_records,
        "rows_by_product": rows_by_product,
    }


def _product_window_state(product_record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_window: dict[str, list[dict[str, Any]]] = {}
    for item in product_record.get("products", []):
        by_window.setdefault(item["window_id"], []).append(item)
    return {
        window_id: {
            "complete": len(items) == 12
            and all(item.get("status") in {"downloaded", "cache_reused"} for item in items),
            "products": items,
        }
        for window_id, items in by_window.items()
    }


def _native_inventory_identity(record: dict[str, Any]) -> str:
    return canonical_sha256(
        {
            "window_id": record["window_id"],
            "status": record["status"],
            "observation_set": record.get("observation_set"),
            "product_failures": record.get("product_failures", []),
        }
    )


def _charge_processing_time(budget: Phase04BudgetLedger, seconds: float) -> dict[str, Any]:
    bounded = max(0.0, float(seconds))
    return budget.charge_counters({"active_seconds": bounded, "automated_wall_seconds": bounded})


class _ActiveBudgetDeadline(TimeoutError):
    """One fixed native window stopped at the budget or operator boundary."""


def _active_deadline_handler(_signum, _frame):
    raise _ActiveBudgetDeadline("phase04_active_time_cap_reached")


def _active_interrupt_handler(_signum, _frame):
    raise _ActiveBudgetDeadline("phase04_window_interrupted_by_operator")


def _workspace_file_record(root: Path, path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve())
    digest, size = sha256_file(resolved)
    return {
        "path": resolved.relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
    }


def run_native_window_campaign(
    root: Path,
    *,
    products_path: Path,
    output_path: Path,
    expected_products_sha256: str,
    execution_binding_sha256: str,
    execution_binding_commit: str,
    expected_code_head: str,
) -> dict[str, Any]:
    """Prepare and run the unchanged Phase 02 engine once per fixed roster window."""
    from types import SimpleNamespace

    from indoria.cli.motion import run_motion

    root = root.resolve()
    identity = source_identity(root)
    if identity.get("git_dirty") is not False or identity.get("git_head") != expected_code_head:
        raise NativeCampaignError("native_window_campaign_requires_exact_clean_code")
    if len(execution_binding_sha256) != 64 or len(execution_binding_commit) != 40:
        raise NativeCampaignError("native_window_execution_binding_identity_invalid")
    progress = _load_json_with_path(root, products_path)
    products_digest, _ = sha256_file(root / products_path)
    if products_digest != expected_products_sha256:
        raise NativeCampaignError("native_product_acquisition_parent_mismatch")
    products = _load_phase04_product_state(root, products_path, expected_products_sha256)
    roster = _read_json(root / ROSTER_PATH)
    source_info, metadata_records, rows_by_product = _load_source_population(root)
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    phase02 = load_phase02_config(root / PHASE02_CONFIG, root)
    if (
        phase02.source_sha256 != "0642a5e8911c2c1f9b9fe027f332056a9b764badc1eb8f1a2bfea9d96050c521"
        or phase02.values["preparation"]["roi_pixels"] != 1024
    ):
        raise NativeCampaignError("accepted_phase02_config_identity_mismatch")
    target = (root / output_path).resolve()
    target.relative_to(root)
    budget = Phase04BudgetLedger(root / "data/derived/phase04/budget-ledger.json")
    window_products = _product_window_state(products)
    if target.exists():
        state = _read_json(target)
        if (
            state.get("schema_name") != "phase04_native_window_campaign"
            or state.get("code_head") != expected_code_head
            or state.get("product_acquisition_sha256") != expected_products_sha256
            or state.get("execution_binding_sha256") != execution_binding_sha256
            or state.get("status") not in {"in_progress", "budget_exhausted"}
            or len(state.get("windows", [])) > MAX_NATIVE_WINDOWS
        ):
            raise NativeCampaignError("native_window_campaign_resume_parent_mismatch")
        state["status"] = "in_progress"
        state.pop("not_attempted_ordinals", None)
    else:
        state = {
            "schema_name": "phase04_native_window_campaign",
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "status": "in_progress",
            "created_at_utc": _now(),
            "code_head": expected_code_head,
            "execution_binding_sha256": execution_binding_sha256,
            "execution_binding_commit": execution_binding_commit,
            "roster_sha256": EXPECTED_ROSTER_SHA256,
            "product_acquisition_path": products_path.as_posix(),
            "product_acquisition_sha256": expected_products_sha256,
            "phase02_config_path": PHASE02_CONFIG.as_posix(),
            "phase02_config_sha256": phase02.source_sha256,
            "retained_ibe_corpus_sha256": products["retained_ibe_corpus_sha256"],
            "truth_or_detector_outputs_used_for_window_membership": False,
            "candidate_outputs_generated_before_truth": True,
            "selection_method": PREPARATION_MODE,
            "windows": [],
            "limits": {
                "native_windows": MAX_NATIVE_WINDOWS,
                "native_pairs": MAX_PRODUCT_PAIRS,
                "native_product_identities": MAX_PRODUCT_IDENTITIES,
                "new_ibe_requests": 0,
                "network_access": False,
                "truth_access": False,
                "candidate_engine_runs": MAX_NATIVE_WINDOWS,
            },
            "budget_counters_before": budget.snapshot()["counters"],
            "disk_accounted_artifact_paths": [],
        }
    caps = _native_prep_caps(root, source_info)
    row_parent = {}
    from indoria.archive.irsa import parse_csv

    for record in metadata_records.values():
        for exposure in parse_csv((root / record["relative_path"]).read_bytes()):
            params = dict(record["request_params"])
            evidence = record["request_evidence"]
            projected_evidence = {
                "request_url": record["request_url"],
                "canonical_params": params,
                "request_key": phase00_request_key(record["request_url"], params),
                "cache_hit": True,
                "source_service": "irsa_ztf",
                "url": evidence.get("url"),
                "status": evidence.get("status"),
                "response_headers": evidence.get("response_headers", {}),
                "retrieved_at_utc": evidence.get("retrieved_at_utc"),
                "attempts": [],
            }
            parent = artifact_record(
                root / record["relative_path"],
                root,
                kind="metadata_csv",
                media_type="text/csv",
                source_service="irsa_ztf",
                request_url=record["request_url"],
                request_params=params,
                retrieved_at_utc=evidence.get("retrieved_at_utc"),
                request_evidence=projected_evidence,
            )
            row_parent[observation_identity(exposure.row)] = parent
    caps["row_parent"] = row_parent
    caps["metadata_records"] = metadata_records
    caps["product_cache"] = {}
    caps["pair_identities"] = set()
    caps["product_identities"] = set()
    caps["max_unique_pairs"] = MAX_PRODUCT_PAIRS
    caps["max_products"] = MAX_PRODUCT_IDENTITIES
    caps["max_bytes"] = MAX_SOURCE_BYTES
    all_rows = list(rows_by_product.values())
    caps["all_rows"] = all_rows
    if progress.get("schema_name") != "phase04_native_product_acquisition":
        raise NativeCampaignError("native_product_acquisition_record_invalid")
    if len(state["windows"]) > len(roster["windows"]):
        raise NativeCampaignError("native_window_campaign_progress_exceeds_roster")
    accounted = set(state.get("disk_accounted_artifact_paths", []))
    prior_inventory_size = target.stat().st_size if target.exists() else 0
    for ordinal in range(len(state["windows"]), len(roster["windows"])):
        window = roster["windows"][ordinal]
        wid = window["window_id"]
        started = time.monotonic()
        current_counters = budget.snapshot()["counters"]
        remaining_active = MAX_ACTIVE_SECONDS - float(current_counters.get("active_seconds", 0))
        if remaining_active <= 1:
            state["status"] = "budget_exhausted"
            state["not_attempted_ordinals"] = list(range(ordinal, len(roster["windows"])))
            break
        previous_handler = signal.signal(signal.SIGALRM, _active_deadline_handler)
        previous_interrupt = signal.signal(signal.SIGINT, _active_interrupt_handler)
        signal.setitimer(signal.ITIMER_REAL, max(1.0, remaining_active - 1.0))
        deadline_hit = False
        run_path = phase02.path_values["runs"] / "phase02" / f"p04-native-{wid}"
        try:
            product_result = window_products.get(wid)
            if product_result is None or not product_result["complete"]:
                failures = (
                    []
                    if product_result is None
                    else [
                        {
                            "product_identity": item.get("product_identity"),
                            "product_kind": item.get("product_kind"),
                            "status": item.get("status"),
                            "failure": item.get("failure"),
                            "request_evidence": item.get("request_evidence"),
                        }
                        for item in product_result["products"]
                        if item.get("status") not in {"downloaded", "cache_reused"}
                    ]
                )
                record = {
                    "ordinal": ordinal,
                    "window_id": wid,
                    "status": "product_unavailable",
                    "preparation_status": "unavailable_incomplete_product_set",
                    "candidate_status": "not_run_product_unavailable",
                    "product_failures": failures,
                    "selection_influenced_by_truth_or_detector": False,
                }
            else:
                typed_ids = [
                    (
                        str(value[0]),
                        int(value[1]),
                        int(value[2]),
                        int(value[3]),
                        str(value[4]),
                    )
                    for value in window["product_identities"]
                ]
                rows = [rows_by_product.get(tuple(map(str, item))) for item in typed_ids]
                if len(rows) != 6 or any(row is None for row in rows):
                    record = {
                        "ordinal": ordinal,
                        "window_id": wid,
                        "status": "metadata_join_failed",
                        "preparation_status": "failed_exact_metadata_join",
                        "candidate_status": "not_run_metadata_join_failed",
                        "failure": "native_roster_exact_metadata_join_mismatch",
                        "selection_influenced_by_truth_or_detector": False,
                    }
                else:
                    try:
                        caps["candidate_index"] = ordinal + 1
                        caps["window_selection_evidence"] = {
                            tuple(observation_identity(row) for row in rows): {
                                "native_roster_ordinal": ordinal,
                                "native_window_id": wid,
                                "roster_sha256": EXPECTED_ROSTER_SHA256,
                                "pretruth_selection": True,
                            }
                        }
                        observation, prepared, quality = _prepare_window(
                            root,
                            rows,
                            metadata_records,
                            phase00,
                            phase02,
                            offline=True,
                            transport=None,
                            caps=caps,
                        )
                        obs_path = (
                            root
                            / "data/derived/phase04/native-campaign/observations"
                            / f"{wid}.json"
                        )
                        obs_path.parent.mkdir(parents=True, exist_ok=True)
                        if obs_path.exists():
                            prior_observation = _read_json(obs_path)
                            if (
                                prior_observation.get("schema_name") != "observation_set"
                                or prior_observation.get("temporal_selection", {}).get("method")
                                != PREPARATION_MODE
                                or prior_observation.get("temporal_selection", {}).get(
                                    "selected_identities"
                                )
                                != observation["temporal_selection"]["selected_identities"]
                                or [
                                    item.get("sha256")
                                    for item in prior_observation.get("query_artifacts", [])
                                ]
                                != [
                                    item.get("sha256")
                                    for item in observation.get("query_artifacts", [])
                                ]
                            ):
                                raise NativeCampaignError(
                                    "native_observation_resume_parent_mismatch"
                                )
                            observation = prior_observation
                        else:
                            atomic_json(obs_path, observation)
                        prep_exposures = []
                        for item in prepared:
                            geometry = _roi_geometry(item.wcs, item.image.shape)
                            prep_exposures.append(
                                {
                                    "exposure_id": item.exposure_id,
                                    "start_utc": item.start_utc,
                                    "start_tai_mjd": item.start_tai_mjd,
                                    "midpoint_tai_mjd": item.midpoint_tai_mjd,
                                    "exposure_seconds": item.exposure_seconds,
                                    "science_sha256": item.science_sha256,
                                    "mask_sha256": item.mask_sha256,
                                    "quality": item.quality,
                                    "roi_geometry": geometry,
                                }
                            )
                        record = {
                            "ordinal": ordinal,
                            "window_id": wid,
                            "status": "prepared",
                            "preparation_status": "prepared",
                            "candidate_status": "pending",
                            "utc_night": window["utc_night"],
                            "field_id": window["field_id"],
                            "exposure_ids": [str(value) for value in window["window_exposure_ids"]],
                            "product_identities": window["product_identities"],
                            "observation_set": {
                                "path": obs_path.relative_to(root).as_posix(),
                                "sha256": sha256_file(obs_path)[0],
                                "size_bytes": obs_path.stat().st_size,
                            },
                            "quality": quality,
                            "exposures": prep_exposures,
                            "selection_influenced_by_truth_or_detector": False,
                        }
                        observation_sha = sha256_file(obs_path)[0]
                        if run_path.exists():
                            try:
                                verified = _verify_motion_run(
                                    root,
                                    run_path,
                                    observation_sha,
                                    phase02.normalized_sha256,
                                )
                                record["candidate_status"] = "reused_existing_verified_run"
                                record["candidate_run"] = verified
                            except NativeCampaignError as error:
                                failed_manifest = (
                                    _read_json(run_path / "manifest.json")
                                    if (run_path / "manifest.json").is_file()
                                    else {}
                                )
                                record["candidate_status"] = "existing_failed_or_invalid_run"
                                record["candidate_failure"] = failed_manifest.get("error") or str(
                                    error
                                )
                                record["candidate_run_manifest"] = (
                                    _workspace_file_record(root, run_path / "manifest.json")
                                    if (run_path / "manifest.json").is_file()
                                    else None
                                )
                        else:
                            try:
                                run_motion(
                                    root,
                                    SimpleNamespace(
                                        motion_command="detect-link",
                                        config=PHASE02_CONFIG,
                                        run_id=f"p04-native-{wid}",
                                        observations=Path(obs_path.relative_to(root).as_posix()),
                                        prepared_exposures=prepared,
                                    ),
                                )
                                record["candidate_run"] = _verify_motion_run(
                                    root,
                                    run_path,
                                    observation_sha,
                                    phase02.normalized_sha256,
                                )
                                record["candidate_status"] = "complete"
                            except (
                                IndoriaError,
                                OSError,
                                ValueError,
                                KeyError,
                                TypeError,
                            ) as error:
                                record["candidate_status"] = "failed"
                                record["candidate_failure"] = (
                                    f"{type(error).__name__}:{str(error)[:300]}"
                                )
                                record["candidate_run_manifest"] = (
                                    _workspace_file_record(root, run_path / "manifest.json")
                                    if (run_path / "manifest.json").is_file()
                                    else None
                                )
                        del prepared
                    except _ActiveBudgetDeadline as error:
                        deadline_hit = True
                        record = {
                            "ordinal": ordinal,
                            "window_id": wid,
                            "status": "active_budget_interrupted",
                            "preparation_status": "interrupted_or_incomplete",
                            "candidate_status": "interrupted_or_incomplete",
                            "failure": str(error),
                            "product_identities": window["product_identities"],
                            "phase02_run_manifest": (
                                _workspace_file_record(root, run_path / "manifest.json")
                                if (run_path / "manifest.json").is_file()
                                else None
                            ),
                            "selection_influenced_by_truth_or_detector": False,
                        }
                    except (IndoriaError, OSError, ValueError, KeyError, TypeError) as error:
                        record = {
                            "ordinal": ordinal,
                            "window_id": wid,
                            "status": "preparation_failed",
                            "preparation_status": "preparation_failed",
                            "candidate_status": "not_run_preparation_failed",
                            "product_identities": window["product_identities"],
                            "failure": f"{type(error).__name__}:{str(error)[:300]}",
                            "phase02_run_manifest": (
                                _workspace_file_record(root, run_path / "manifest.json")
                                if (run_path / "manifest.json").is_file()
                                else None
                            ),
                            "selection_influenced_by_truth_or_detector": False,
                        }
        except _ActiveBudgetDeadline as error:
            deadline_hit = True
            record = {
                "ordinal": ordinal,
                "window_id": wid,
                "status": "active_budget_interrupted",
                "preparation_status": "interrupted_or_incomplete",
                "candidate_status": "interrupted_or_incomplete",
                "failure": str(error),
                "product_identities": window["product_identities"],
                "phase02_run_manifest": (
                    _workspace_file_record(root, run_path / "manifest.json")
                    if (run_path / "manifest.json").is_file()
                    else None
                ),
                "selection_influenced_by_truth_or_detector": False,
            }
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            signal.signal(signal.SIGINT, previous_interrupt)
        elapsed = time.monotonic() - started
        record["elapsed_seconds"] = elapsed
        state["windows"].append(record)
        new_artifacts = []
        if record.get("observation_set"):
            new_artifacts.append(record["observation_set"]["path"])
        candidate_run = record.get("candidate_run")
        if candidate_run:
            new_artifacts.append(candidate_run["manifest"]["path"])
            new_artifacts.extend(item["path"] for item in candidate_run["outputs"].values())
        if record.get("candidate_run_manifest"):
            new_artifacts.append(record["candidate_run_manifest"]["path"])
        if record.get("phase02_run_manifest"):
            new_artifacts.append(record["phase02_run_manifest"]["path"])
        for relative in sorted(set(new_artifacts) - accounted):
            artifact_path = root / relative
            if artifact_path.is_file() and not artifact_path.is_symlink():
                record.setdefault("disk_artifacts", []).append(
                    _workspace_file_record(root, artifact_path)
                )
                accounted.add(relative)
        state["disk_accounted_artifact_paths"] = sorted(accounted)
        atomic_json(target, state)
        inventory_growth = max(0, target.stat().st_size - prior_inventory_size)
        prior_inventory_size = target.stat().st_size
        new_disk_bytes = sum(item["size_bytes"] for item in record.get("disk_artifacts", []))
        budget_state = budget.charge_counters(
            {
                "active_seconds": elapsed,
                "automated_wall_seconds": elapsed,
                "disk_bytes": new_disk_bytes + inventory_growth,
            }
        )
        state["budget_counters_after_last_window"] = budget_state["counters"]
        atomic_json(target, state)
        if deadline_hit or budget_state["counters"].get("active_seconds", 0) >= MAX_ACTIVE_SECONDS:
            state["not_attempted_ordinals"] = list(range(ordinal + 1, len(roster["windows"])))
            state["status"] = "budget_exhausted"
            break
    if state.get("status") != "budget_exhausted":
        state["status"] = "complete"
    state["completed_at_utc"] = _now()
    state["prepared_window_count"] = sum(
        item.get("preparation_status") == "prepared" for item in state["windows"]
    )
    state["completed_candidate_run_count"] = sum(
        item.get("candidate_status") in {"complete", "reused_existing_verified_run"}
        for item in state["windows"]
    )
    state["candidate_count"] = sum(
        int(item.get("candidate_run", {}).get("candidate_count", 0)) for item in state["windows"]
    )
    state["tracklet_count"] = sum(
        int(item.get("candidate_run", {}).get("tracklet_count", 0)) for item in state["windows"]
    )
    state["unavailable_or_failed_window_count"] = (
        len(state["windows"]) - state["prepared_window_count"]
    )
    state["budget_counters_final"] = budget.snapshot()["counters"]
    atomic_json(target, state)
    digest, size = sha256_file(target)
    return {
        "artifact": target.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "status": state["status"],
        "prepared_windows": state["prepared_window_count"],
        "completed_candidate_runs": state["completed_candidate_run_count"],
        "candidate_count": state["candidate_count"],
        "unavailable_or_failed_windows": state["unavailable_or_failed_window_count"],
        "budget_counters": state["budget_counters_final"],
    }


def _load_json_with_path(root: Path, path: Path) -> dict[str, Any]:
    target = (root / path).resolve()
    target.relative_to(root)
    if target.is_symlink() or not target.is_file():
        raise NativeCampaignError("native_campaign_parent_missing")
    value = _read_json(target)
    if not isinstance(value, dict):
        raise NativeCampaignError("native_campaign_parent_invalid")
    return value


def _verify_motion_run(
    root: Path, run_path: Path, observation_sha256: str, config_sha256: str
) -> dict[str, Any]:
    manifest_path = run_path / "manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema_name") != "motion_run"
        or manifest.get("command") != "detect-link"
        or manifest.get("status") != "success"
        or manifest.get("config_sha256") != config_sha256
        or len(manifest.get("inputs", [])) != 1
        or manifest["inputs"][0].get("sha256") != observation_sha256
    ):
        raise NativeCampaignError("native_candidate_run_parent_mismatch")
    outputs = {}
    for artifact in manifest.get("outputs", []):
        path = (root / artifact["path"]).resolve()
        path.relative_to(root)
        if sha256_file(path) != (artifact["sha256"], artifact["size_bytes"]):
            raise NativeCampaignError("native_candidate_run_output_hash_mismatch")
        outputs[artifact["kind"]] = artifact
    required = {"candidates", "tracklets", "preparation"}
    if not required <= outputs.keys():
        raise NativeCampaignError("native_candidate_run_outputs_incomplete")
    return {
        "manifest": {
            "path": manifest_path.relative_to(root).as_posix(),
            "sha256": sha256_file(manifest_path)[0],
            "size_bytes": manifest_path.stat().st_size,
        },
        "outputs": outputs,
        "candidate_count": len(
            _read_json(root / outputs["candidates"]["path"]).get("detections", [])
        ),
        "tracklet_count": len(_read_json(root / outputs["tracklets"]["path"]).get("tracklets", [])),
    }


def run_native_candidate_stream(
    root: Path,
    *,
    preparation_path: Path,
    output_path: Path,
    expected_preparation_sha256: str,
    expected_code_head: str,
) -> dict[str, Any]:
    """Run the unchanged Phase 02 engine once per prepared frozen native window."""
    from types import SimpleNamespace

    from indoria.cli.motion import run_motion

    root = root.resolve()
    identity = source_identity(root)
    if identity.get("git_dirty") is not False or identity.get("git_head") != expected_code_head:
        raise NativeCampaignError("native_candidate_stream_requires_exact_clean_code")
    preparation = _load_json_with_path(root, preparation_path)
    if sha256_file(root / preparation_path)[0] != expected_preparation_sha256:
        raise NativeCampaignError("native_preparation_parent_mismatch")
    if (
        preparation.get("schema_name") != "phase04_native_preparation_inventory"
        or preparation.get("roster_sha256") != EXPECTED_ROSTER_SHA256
        or preparation.get("truth_or_detector_outputs_used_for_window_membership") is not False
        or len(preparation.get("windows", [])) != MAX_NATIVE_WINDOWS
    ):
        raise NativeCampaignError("native_preparation_record_invalid")
    phase02 = load_phase02_config(root / PHASE02_CONFIG, root)
    if phase02.source_sha256 != "0642a5e8911c2c1f9b9fe027f332056a9b764badc1eb8f1a2bfea9d96050c521":
        raise NativeCampaignError("accepted_phase02_config_identity_mismatch")
    target = (root / output_path).resolve()
    target.relative_to(root)
    if target.exists():
        raise NativeCampaignError("native_candidate_stream_freeze_is_immutable")
    budget = Phase04BudgetLedger(root / "data/derived/phase04/budget-ledger.json")
    state = {
        "schema_name": "phase04_native_candidate_stream",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "in_progress",
        "created_at_utc": _now(),
        "code_head": expected_code_head,
        "roster_sha256": EXPECTED_ROSTER_SHA256,
        "preparation_path": preparation_path.as_posix(),
        "preparation_sha256": expected_preparation_sha256,
        "phase02_config_path": PHASE02_CONFIG.as_posix(),
        "phase02_config_sha256": phase02.source_sha256,
        "truth_or_model_accessed": False,
        "engine": "accepted_phase02_classical_detect_link",
        "windows": [],
        "limits": {"native_windows": 32, "engine_runs": 32, "new_ibe_requests": 0},
        "budget_counters_before": budget.snapshot()["counters"],
    }
    for record in sorted(preparation["windows"], key=lambda item: item["ordinal"]):
        started = time.monotonic()
        wid = record["window_id"]
        if record.get("status") != "prepared":
            result = {
                "ordinal": record["ordinal"],
                "window_id": wid,
                "status": "not_run_preparation_unavailable",
                "preparation_status": record.get("status"),
                "selection_influenced_by_candidate_output": False,
            }
        else:
            observation = record["observation_set"]
            obs_path = root / observation["path"]
            if sha256_file(obs_path) != (observation["sha256"], observation["size_bytes"]):
                raise NativeCampaignError("native_observation_parent_hash_mismatch")
            run_id = f"p04-native-{wid}"
            run_path = phase02.path_values["runs"] / "phase02" / run_id
            try:
                if run_path.exists():
                    verified = _verify_motion_run(
                        root,
                        run_path,
                        observation["sha256"],
                        phase02.normalized_sha256,
                    )
                    status = "reused_existing_verified_run"
                else:
                    run_motion(
                        root,
                        SimpleNamespace(
                            motion_command="detect-link",
                            config=PHASE02_CONFIG,
                            run_id=run_id,
                            observations=Path(observation["path"]),
                        ),
                    )
                    verified = _verify_motion_run(
                        root,
                        run_path,
                        observation["sha256"],
                        phase02.normalized_sha256,
                    )
                    status = "complete"
                result = {
                    "ordinal": record["ordinal"],
                    "window_id": wid,
                    "status": status,
                    "run_id": run_id,
                    **verified,
                    "selection_influenced_by_candidate_output": False,
                }
            except (IndoriaError, OSError, ValueError, KeyError, TypeError) as error:
                result = {
                    "ordinal": record["ordinal"],
                    "window_id": wid,
                    "status": "failed",
                    "run_id": run_id,
                    "failure": f"{type(error).__name__}:{str(error)[:300]}",
                    "selection_influenced_by_candidate_output": False,
                }
        result["elapsed_seconds"] = time.monotonic() - started
        state["windows"].append(result)
        atomic_json(target, state)
        budget_state = _charge_processing_time(budget, result["elapsed_seconds"])
        state["budget_counters_after_last_window"] = budget_state["counters"]
        atomic_json(target, state)
        if budget_state["counters"].get("active_seconds", 0) >= MAX_ACTIVE_SECONDS:
            state["not_attempted_ordinals"] = [
                item["ordinal"]
                for item in preparation["windows"]
                if item["ordinal"] > record["ordinal"]
            ]
            state["status"] = "budget_exhausted"
            break
    if state.get("status") != "budget_exhausted":
        state["status"] = "complete"
    state["completed_at_utc"] = _now()
    state["completed_run_count"] = sum(
        item.get("status") in {"complete", "reused_existing_verified_run"}
        for item in state["windows"]
    )
    state["failed_or_unavailable_count"] = len(state["windows"]) - state["completed_run_count"]
    state["budget_counters_final"] = budget.snapshot()["counters"]
    atomic_json(target, state)
    digest, size = sha256_file(target)
    return {
        "artifact": target.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "status": state["status"],
        "completed_runs": state["completed_run_count"],
        "failed_or_unavailable": state["failed_or_unavailable_count"],
        "budget_counters": state["budget_counters_final"],
    }
