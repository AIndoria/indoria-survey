"""Bounded archive acquisition for the frozen Phase 04 native-window roster.

This module consumes the truth-free native roster and already-retained Phase 03
metadata. It never issues a metadata search and never consults detections,
tracklets, model outputs, or known-object truth while acquiring products.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.archive.observation_sets import observation_identity
from indoria.benchmark.cadence_execution import _load_source_population
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError, IntegrityError, OfflineError
from indoria.experiments.provenance import source_identity
from indoria.phase04.budget import Phase04BudgetLedger, request_identity_sha256
from indoria.phase04.corpus import canonical_sha256, sha256_file
from indoria.provenance.storage import atomic_json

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
