"""Truth-only discovery for the already frozen Phase 04 native roster.

This module is intentionally downstream of the remotely committed candidate
output freeze. It reads the frozen roster and product/WCS evidence, never uses
candidate values to choose a truth query, and persists all source evidence in
the Phase 04 cache namespace.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from astropy.time import Time

from indoria.benchmark.cadence_execution import _request_key, _selected_times
from indoria.benchmark.retained_diagnostic import (
    _load_science_geometry,
    _roi_geometry,
    assess_horizons_geometry,
    screen_skybot_rows,
    skybot_cone,
)
from indoria.benchmark.truth import (
    HORIZONS_URL,
    SKYBOT_URL,
    horizons_params,
    load_i41_observatory_source,
    parse_horizons_ephemeris,
    parse_skybot_response,
    require_horizons_observer,
    skybot_params,
)
from indoria.benchmark.truth_client import TruthClient, TruthRequestError
from indoria.experiments.provenance import source_identity
from indoria.phase04.budget import Phase04BudgetLedger, request_identity_sha256
from indoria.phase04.corpus import sha256_file
from indoria.phase04.native_campaign import (
    CAMPAIGN_ID,
    EXPECTED_ROSTER_SHA256,
    MAX_ACTIVE_SECONDS,
    MAX_NATIVE_WINDOWS,
    MAX_SOURCE_BYTES,
    _load_phase04_product_state,
    _read_json,
)
from indoria.provenance.storage import atomic_json

ROSTER_PATH = Path("data/derived/phase04/native-roster.json")
PRODUCT_PATH = Path("data/derived/phase04/native-campaign/product-acquisition.json")
CANDIDATE_PATH = Path("data/derived/phase04/native-campaign/native-window-campaign.json")
TRUTH_PATH = Path("data/derived/phase04/native-campaign/truth-discovery.json")
MAX_TRUTH_RESPONSE_BYTES = 5 * 1024**2
MAX_TRUTH_ATTEMPTS = 3
TRUTH_USER_AGENT = "Indoria-Survey/0.1.0 (contact: research@indoria.org)"


class NativeTruthError(ValueError):
    """The frozen Phase 04 truth-discovery evidence is invalid."""


def numbered_shortlist(rows: list[dict], *, limit: int = 2) -> list[dict]:
    """Choose the first numeric identities after truth-only geometry screening."""
    if type(limit) is not int or limit < 0:
        raise NativeTruthError("native_truth_shortlist_limit_invalid")
    unique: dict[int, dict] = {}
    for item in rows:
        number = int(item["number"])
        previous = unique.get(number)
        if previous is not None and (
            previous.get("ra_deg") != item.get("ra_deg")
            or previous.get("dec_deg") != item.get("dec_deg")
        ):
            raise NativeTruthError("skybot_duplicate_number_conflicting_positions")
        unique[number] = item
    return [unique[number] for number in sorted(unique)[:limit]]


def _request_identity(url: str, params: list[tuple[str, str]]) -> tuple[str, str]:
    uri = str(httpx.URL(url, params=params))
    digest = request_identity_sha256(
        method="GET",
        uri=uri,
        headers={
            "Accept-Encoding": "identity",
            "User-Agent": TRUTH_USER_AGENT,
        },
    )
    return digest, uri


def _response_bytes(evidence: dict | None) -> int:
    if not isinstance(evidence, dict):
        return 0
    if evidence.get("cache_hit") is True:
        return 0
    attempts = evidence.get("attempts")
    if not isinstance(attempts, list):
        return 0
    return sum(
        int(item["bytes"])
        for item in attempts
        if isinstance(item, dict) and type(item.get("bytes")) is int and item["bytes"] >= 0
    )


def _response_status(evidence: dict | None) -> int | None:
    if not isinstance(evidence, dict):
        return None
    attempts = evidence.get("attempts")
    if not isinstance(attempts, list):
        return None
    for item in reversed(attempts):
        if isinstance(item, dict) and type(item.get("status")) is int:
            return item["status"]
    return None


def _request_truth(
    *,
    client: TruthClient,
    budget: Phase04BudgetLedger,
    url: str,
    params: list[tuple[str, str]],
    operation_id: str,
) -> tuple[Path | None, dict | None, str | None, bool]:
    """Make one bounded logical query and settle its persistent budget charge."""
    service = "skybot" if url == SKYBOT_URL else "horizons"
    counter = "skybot_requests" if service == "skybot" else "horizons_requests"
    identity, uri = _request_identity(url, params)
    ledger_state = budget.snapshot()
    prior = next(
        (item for item in ledger_state["requests"] if item.get("identity_sha256") == identity),
        None,
    )
    if prior is not None:
        if (
            prior.get("service") != f"phase04_{service}"
            or prior.get("logical_counter") != counter
            or prior.get("request_uri") != uri
        ):
            raise NativeTruthError("phase04_truth_budget_request_identity_conflict")
        statuses = [item.get("status") for item in prior.get("attempts", [])]
        if "interrupted_unknown_response" in statuses:
            return None, None, "prior_truth_request_interrupted_unknown_consumption", True
        if prior.get("last_http_status") is not None and prior.get("retryable") is not True:
            # Only a completed successful response has an immutable response
            # cache. Failed calls are retained as failures and are never retried.
            if prior.get("last_http_status") not in {200, 204}:
                return None, None, "prior_truth_request_failed_and_not_retryable", True
            try:
                path, evidence = client.get(url, params)
            except TruthRequestError as error:
                return None, client.evidence[-1] if client.evidence else None, str(error), True
            if not evidence.get("cache_hit"):
                raise NativeTruthError("completed_truth_request_replay_attempted_network")
            return path, evidence, None, True
        raise NativeTruthError("phase04_truth_request_prior_attempt_not_reconciled")

    if ledger_state.get("pending_attempts"):
        raise NativeTruthError("phase04_truth_budget_has_unreconciled_attempt")
    remaining_bytes = MAX_SOURCE_BYTES - float(ledger_state["counters"].get("source_bytes", 0))
    remaining_active = MAX_ACTIVE_SECONDS - float(ledger_state["counters"].get("active_seconds", 0))
    byte_reservation = MAX_TRUTH_RESPONSE_BYTES * MAX_TRUTH_ATTEMPTS
    seconds_reservation = 60.0 * MAX_TRUTH_ATTEMPTS
    if remaining_bytes < byte_reservation or remaining_active < seconds_reservation:
        return None, None, "phase04_truth_resource_cap_exhausted", False

    attempt_id = budget.reserve_request(
        identity_sha256=identity,
        request_uri=uri,
        service=f"phase04_{service}",
        logical_counter=counter,
        max_response_bytes=byte_reservation,
        timeout_seconds=seconds_reservation,
        max_attempts=1,
    )
    started = time.monotonic()
    try:
        path, evidence = client.get(url, params)
        elapsed = time.monotonic() - started
        budget.settle_request(
            attempt_id,
            response_status=_response_status(evidence),
            response_bytes=_response_bytes(evidence),
            response_sha256=evidence.get("response_sha256"),
            elapsed_seconds=elapsed,
            retryable=False,
        )
        return path, evidence, None, False
    except TruthRequestError as error:
        elapsed = time.monotonic() - started
        evidence = client.evidence[-1] if client.evidence else None
        budget.settle_request(
            attempt_id,
            response_status=_response_status(evidence),
            response_bytes=min(_response_bytes(evidence), byte_reservation),
            response_sha256=None,
            elapsed_seconds=elapsed,
            retryable=False,
        )
        return None, evidence, f"{type(error).__name__}:{error}", False


def _metadata_rows_for_window(window: dict, rows_by_product: dict) -> list[dict]:
    identities = [tuple(map(str, row)) for row in window["product_identities"]]
    rows = [rows_by_product.get(identity) for identity in identities]
    if len(rows) != 6 or any(row is None for row in rows):
        raise NativeTruthError("native_window_retained_metadata_join_failed")
    return rows


def _product_maps(products: dict) -> dict:
    by_window_exposure_and_kind = {}
    for item in products.get("products", []):
        by_window_exposure_and_kind[
            (item["window_id"], str(item["exposure_id"]), item.get("product_kind"))
        ] = item
    return by_window_exposure_and_kind


def _load_window_geometries(
    root: Path, window: dict, products_by_window_exposure: dict, rows: list[dict]
):
    output = []
    for product_identity, exposure_id, row in zip(
        window["product_identities"], window["window_exposure_ids"], rows, strict=True
    ):
        record = products_by_window_exposure.get((window["window_id"], str(exposure_id), "science"))
        if record is not None and list(record.get("product_identity", [])) != list(
            product_identity
        ):
            record = None
        if record is None or record.get("status") not in {"downloaded", "cache_reused"}:
            output.append(None)
            continue
        path = root / record["path"]
        try:
            if sha256_file(path) != (record.get("sha256"), record.get("size_bytes")):
                raise NativeTruthError("native_science_product_hash_mismatch")
            output.append(_load_science_geometry(path, row, root))
        except (OSError, ValueError, TypeError, KeyError) as error:
            output.append(
                {
                    "failure": f"{type(error).__name__}:{str(error)[:300]}",
                    "product_identity": list(product_identity),
                }
            )
    return output


def _geometry_failure_rows(items: list[Any]) -> list[dict]:
    failures = []
    for index, item in enumerate(items):
        if item is None or isinstance(item, dict):
            failures.append(
                {
                    "index": index,
                    "failure": (
                        item.get("failure", "science_product_unavailable")
                        if isinstance(item, dict)
                        else "science_product_unavailable"
                    ),
                }
            )
    return failures


def _retained_file_snapshot(root: Path, directories: list[Path]) -> dict[str, tuple[str, int]]:
    """Hash existing immutable truth-cache files before a bounded run."""
    snapshot: dict[str, tuple[str, int]] = {}
    for directory in directories:
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise NativeTruthError("native_truth_cache_symlink_rejected")
            if path.is_file():
                resolved = path.resolve()
                resolved.relative_to(root.resolve())
                snapshot[path.relative_to(root).as_posix()] = sha256_file(path)
    return snapshot


def _charge_new_truth_files(
    root: Path,
    *,
    budget: Phase04BudgetLedger,
    before: dict[str, tuple[str, int]],
    directories: list[Path],
    output_path: Path,
    event_id: str,
) -> dict[str, Any]:
    """Charge exact new cache/output files without resetting prior accounting."""
    after = _retained_file_snapshot(root, directories)
    artifacts = []
    for relative, identity in sorted(after.items()):
        prior = before.get(relative)
        if prior is not None:
            if prior != identity:
                raise NativeTruthError("native_truth_cache_existing_artifact_changed")
            continue
        artifacts.append({"path": relative, "sha256": identity[0], "size_bytes": identity[1]})
    output_relative = output_path.resolve().relative_to(root.resolve()).as_posix()
    output_identity = sha256_file(output_path)
    if output_relative in before:
        raise NativeTruthError("native_truth_output_preexisted_at_disk_accounting")
    if output_relative not in {item["path"] for item in artifacts}:
        artifacts.append(
            {
                "path": output_relative,
                "sha256": output_identity[0],
                "size_bytes": output_identity[1],
            }
        )
    return budget.charge_disk_artifacts(
        event_id=event_id,
        artifacts=artifacts,
        reason="new immutable native truth request-cache and result artifacts",
    )


def _truth_source_descriptor(path: Path | None, evidence: dict | None) -> dict | None:
    if evidence is None:
        return None
    if evidence.get("response_semantics") == "complete_empty_http_204":
        return {
            "path": None,
            "sha256": None,
            "size_bytes": 0,
            "http_status": 204,
            "response_body_present": False,
            "response_semantics": "complete_empty_http_204",
            "request_key": evidence.get("request_key"),
        }
    if path is None:
        return None
    return {
        "path": evidence.get("response_path"),
        "sha256": evidence.get("response_sha256"),
        "size_bytes": evidence.get("response_size_bytes"),
        "http_status": evidence.get("http_status"),
        "response_body_present": True,
        "response_semantics": evidence.get("response_semantics"),
        "request_key": evidence.get("request_key"),
    }


def run_native_truth_discovery(
    root: Path,
    *,
    candidate_campaign_path: Path = CANDIDATE_PATH,
    products_path: Path = PRODUCT_PATH,
    output_path: Path = TRUTH_PATH,
    candidate_campaign_sha256: str,
    candidate_freeze_sha256: str,
    candidate_freeze_commit: str,
    expected_candidate_code_head: str,
    expected_code_head: str,
    transport=None,
) -> dict[str, Any]:
    """Query each exact frozen window and its first two numeric truth prospects."""
    root = root.resolve()
    identity = source_identity(root)
    if identity.get("git_dirty") is not False or identity.get("git_head") != expected_code_head:
        raise NativeTruthError("native_truth_requires_exact_clean_candidate_code")
    if len(candidate_campaign_sha256) != 64 or len(candidate_freeze_sha256) != 64:
        raise NativeTruthError("native_truth_freeze_digest_invalid")
    if any(
        len(value) != 40 or any(char not in "0123456789abcdef" for char in value)
        for value in (candidate_freeze_commit, expected_candidate_code_head, expected_code_head)
    ):
        raise NativeTruthError("native_truth_code_or_freeze_commit_invalid")
    candidate_file = root / candidate_campaign_path
    if sha256_file(candidate_file)[0] != candidate_campaign_sha256:
        raise NativeTruthError("native_candidate_campaign_parent_hash_mismatch")
    candidate_campaign = _read_json(candidate_file)
    if (
        candidate_campaign.get("schema_name") != "phase04_native_window_campaign"
        or candidate_campaign.get("code_head") != expected_candidate_code_head
        or candidate_campaign.get("roster_sha256") != EXPECTED_ROSTER_SHA256
        or len(candidate_campaign.get("windows", [])) != MAX_NATIVE_WINDOWS
        or candidate_campaign.get("truth_or_detector_outputs_used_for_window_membership")
        is not False
    ):
        raise NativeTruthError("native_candidate_campaign_parent_invalid")
    target = (root / output_path).resolve()
    target.relative_to(root)
    if target.exists():
        raise NativeTruthError("native_truth_discovery_is_immutable")
    cache_directories = [
        root / "data/derived/phase04/truth/requests",
        root / "data/derived/phase04/truth/sha256",
    ]
    disk_before = _retained_file_snapshot(root, cache_directories)
    disk_event_id = f"native-truth:{output_path.as_posix()}"

    roster = _read_json(root / ROSTER_PATH)
    if sha256_file(root / ROSTER_PATH)[0] != EXPECTED_ROSTER_SHA256:
        raise NativeTruthError("native_roster_hash_mismatch")
    if [item.get("window_id") for item in candidate_campaign["windows"]] != [
        item.get("window_id") for item in roster.get("windows", [])
    ]:
        raise NativeTruthError("candidate_campaign_roster_order_mismatch")
    product_hash = sha256_file(root / products_path)[0]
    if candidate_campaign.get("product_acquisition_sha256") != product_hash:
        raise NativeTruthError("native_candidate_campaign_product_parent_mismatch")
    products = _load_phase04_product_state(root, products_path, product_hash)
    if products.get("status") != "complete":
        raise NativeTruthError("native_product_acquisition_not_complete")
    _source_info, _metadata_records, rows_by_product = __import__(
        "indoria.benchmark.cadence_execution", fromlist=["_load_source_population"]
    )._load_source_population(root)
    products_by_window_exposure = _product_maps(products)
    budget = Phase04BudgetLedger(root / "data/derived/phase04/budget-ledger.json")
    budget_state = budget.snapshot()
    counters = budget_state["counters"]
    if (
        counters.get("skybot_requests", 0) > 32
        or counters.get("horizons_requests", 0) > 64
        or counters.get("source_bytes", 0) > MAX_SOURCE_BYTES
        or counters.get("active_seconds", 0) >= MAX_ACTIVE_SECONDS
    ):
        raise NativeTruthError("native_truth_campaign_budget_invalid_or_exhausted")
    client = TruthClient(
        root,
        deadline_seconds=MAX_ACTIVE_SECONDS,
        timeout=60,
        max_bytes=MAX_TRUTH_RESPONSE_BYTES,
        max_requests=32 * MAX_TRUTH_ATTEMPTS + 64 * MAX_TRUTH_ATTEMPTS,
        initial_request_count=int(counters.get("skybot_requests", 0))
        + int(counters.get("horizons_requests", 0)),
        initial_elapsed_seconds=float(counters.get("active_seconds", 0)),
        cache_directory=Path("data/derived/phase04/truth/requests"),
        transport=transport,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "schema_name": "phase04_native_truth_discovery",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "in_progress",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_head": expected_code_head,
        "candidate_campaign_path": candidate_campaign_path.as_posix(),
        "candidate_campaign_sha256": candidate_campaign_sha256,
        "candidate_code_head": expected_candidate_code_head,
        "candidate_freeze_sha256": candidate_freeze_sha256,
        "candidate_freeze_commit": candidate_freeze_commit,
        "roster_sha256": EXPECTED_ROSTER_SHA256,
        "product_acquisition_sha256": sha256_file(root / products_path)[0],
        "retained_ibe_corpus_sha256": products["retained_ibe_corpus_sha256"],
        "observer": {"skybot": "I41", "horizons": "I41@399"},
        "selection_independent_of_detector_outputs": True,
        "phase03_exposed_case_ids_excluded_from_native_roster": True,
        "skybot_windows": [],
        "horizons_prospects": [],
        "budgets": {
            "skybot_logical_requests_max": 32,
            "horizons_logical_requests_max": 64,
            "attempts_per_request_max": MAX_TRUTH_ATTEMPTS,
            "response_bytes_per_attempt_max": MAX_TRUTH_RESPONSE_BYTES,
        },
        "budget_counters_before": counters,
    }
    processing_seconds = 0.0
    processing_started = time.monotonic()

    def charge_nonrequest_processing() -> None:
        nonlocal processing_seconds, processing_started
        elapsed = max(0.0, time.monotonic() - processing_started)
        if elapsed:
            budget.charge_counters({"active_seconds": elapsed, "automated_wall_seconds": elapsed})
            processing_seconds += elapsed
        processing_started = time.monotonic()

    source_bytes, source_evidence = load_i41_observatory_source(root)
    try:
        for ordinal, window in enumerate(roster["windows"]):
            rows = _metadata_rows_for_window(window, rows_by_product)
            geometries = _load_window_geometries(root, window, products_by_window_exposure, rows)
            anchor = geometries[0] if geometries else None
            stage = {
                "ordinal": ordinal,
                "window_id": window["window_id"],
                "utc_night": window["utc_night"],
                "field_id": window["field_id"],
                "exposure_ids": window["window_exposure_ids"],
                "product_identities": window["product_identities"],
                "status": "unavailable",
                "query": None,
                "numbered_rows": [],
                "screened_prospects": [],
                "shortlist": [],
                "request_evidence": None,
                "response": None,
                "failure": None,
            }
            if anchor is None or isinstance(anchor, dict):
                stage["failure"] = {
                    "reason": "frozen_first_exposure_science_wcs_unavailable",
                    "first_exposure_wcs_failure": _geometry_failure_rows(geometries)[:1],
                }
                state["skybot_windows"].append(stage)
                atomic_json(target, state)
                continue
            cone = skybot_cone(anchor.wcs, (anchor.height, anchor.width), rows)
            params = skybot_params(
                Time(cone["epoch_utc"].removesuffix("Z"), format="isot", scale="utc"),
                *cone["center_icrs_deg"],
                cone["radius_deg"],
                maximum_radius_deg=2.0,
            )
            stage["query"] = {"params": params, "cone": cone}
            source_row = next(
                (
                    item
                    for item in budget.snapshot()["requests"]
                    if item.get("identity_sha256") == _request_identity(SKYBOT_URL, params)[0]
                ),
                None,
            )
            if (
                source_row is None
                and int(budget.snapshot()["counters"].get("skybot_requests", 0)) >= 32
            ):
                stage["failure"] = {"reason": "skybot_logical_request_cap_exhausted"}
                state["skybot_windows"].append(stage)
                atomic_json(target, state)
                continue
            charge_nonrequest_processing()
            path, evidence, failure, replay = _request_truth(
                client=client,
                budget=budget,
                url=SKYBOT_URL,
                params=params,
                operation_id=f"native/skybot/{ordinal:02d}/{window['window_id']}",
            )
            processing_started = time.monotonic()
            stage["request_evidence"] = evidence
            stage["request_replayed_from_exact_cache"] = replay
            stage["response"] = _truth_source_descriptor(path, evidence)
            if failure is not None:
                stage["failure"] = {"reason": failure}
            else:
                body = path.read_bytes() if path is not None else None
                try:
                    hits = parse_skybot_response(body, evidence.get("response_semantics"))
                    numbered = sorted(hits, key=lambda item: int(item["number"]))
                    prospects = screen_skybot_rows(numbered, cone)
                    shortlist = numbered_shortlist(prospects)
                except (TypeError, ValueError, KeyError, NativeTruthError) as error:
                    stage["failure"] = {"reason": f"{type(error).__name__}:{str(error)[:300]}"}
                else:
                    stage["numbered_rows"] = [
                        {
                            "number": int(item["number"]),
                            "ra_deg": float(item["ra_deg"]),
                            "dec_deg": float(item["dec_deg"]),
                            "raw": item.get("raw", {}),
                        }
                        for item in numbered
                    ]
                    stage["screened_prospects"] = prospects
                    stage["shortlist"] = [item["number"] for item in shortlist]
                    stage["status"] = "complete"
            state["skybot_windows"].append(stage)
            atomic_json(target, state)

        # Horizion truth calls are queued only from the fixed first-two numeric
        # shortlist per frozen window. No candidate output is opened here.
        total_horizons = int(budget.snapshot()["counters"].get("horizons_requests", 0))
        for ordinal, stage in enumerate(state["skybot_windows"]):
            window = roster["windows"][ordinal]
            rows = _metadata_rows_for_window(window, rows_by_product)
            midpoints = _selected_times(rows)
            geometries = _load_window_geometries(root, window, products_by_window_exposure, rows)
            successful_geometries = [
                item for item in geometries if item is not None and not isinstance(item, dict)
            ]
            anchor = geometries[0] if geometries else None
            for object_number in stage.get("shortlist", []):
                if total_horizons >= 64:
                    state["horizons_prospects"].append(
                        {
                            "ordinal": ordinal,
                            "window_id": window["window_id"],
                            "object_number": int(object_number),
                            "status": "not_attempted_budget_cap",
                            "failure": "horizons_logical_request_cap_exhausted",
                        }
                    )
                    continue
                params = horizons_params(int(object_number), midpoints)
                request_key = _request_key(HORIZONS_URL, params)
                charge_nonrequest_processing()
                path, evidence, failure, replay = _request_truth(
                    client=client,
                    budget=budget,
                    url=HORIZONS_URL,
                    params=params,
                    operation_id=(
                        f"native/horizons/{ordinal:02d}/{window['window_id']}/{int(object_number)}"
                    ),
                )
                processing_started = time.monotonic()
                total_horizons = int(budget.snapshot()["counters"].get("horizons_requests", 0))
                result = {
                    "ordinal": ordinal,
                    "window_id": window["window_id"],
                    "object_number": int(object_number),
                    "status": "failed" if failure else "complete",
                    "request_params": params,
                    "request_key": request_key,
                    "request_evidence": evidence,
                    "response": _truth_source_descriptor(path, evidence),
                    "request_replayed_from_exact_cache": replay,
                    "failure": failure,
                    "eligibility": None,
                }
                if failure is None:
                    assert path is not None
                    try:
                        body = path.read_bytes()
                        observer = require_horizons_observer(
                            body,
                            source_bytes=source_bytes,
                            source_evidence=source_evidence,
                        )
                        ephemeris = parse_horizons_ephemeris(
                            body,
                            expected_number=int(object_number),
                            requested_utc=midpoints,
                        )
                        for row in ephemeris:
                            for key in (
                                "ra_deg",
                                "dec_deg",
                                "predicted_v",
                                "ra_3sigma_arcsec",
                                "dec_3sigma_arcsec",
                                "ellipse_major_3sigma_arcsec",
                                "ellipse_minor_3sigma_arcsec",
                                "ellipse_theta_deg",
                                "ellipse_area_3sigma_arcsec2",
                            ):
                                value = row.get(key)
                                if value is not None and not math.isfinite(float(value)):
                                    raise ValueError(f"nonfinite_horizons_quantity:{key}")
                    except (OSError, ValueError, TypeError, KeyError) as error:
                        result["status"] = "invalid_response"
                        result["failure"] = f"{type(error).__name__}:{str(error)[:300]}"
                        state["horizons_prospects"].append(result)
                        atomic_json(target, state)
                        continue
                    result["observer_metadata"] = observer
                    result["ephemeris"] = ephemeris
                    magnitude_values = [
                        float(row["predicted_v"])
                        for row in ephemeris
                        if row["predicted_v"] is not None
                        and math.isfinite(float(row["predicted_v"]))
                    ]
                    result["exact_magnitude_median"] = (
                        float(np.median(magnitude_values)) if magnitude_values else None
                    )
                    if (
                        len(successful_geometries) == 6
                        and anchor is not None
                        and not isinstance(anchor, dict)
                    ):
                        anchor_geo = _roi_geometry(anchor.wcs, (anchor.height, anchor.width))
                        geometry = assess_horizons_geometry(
                            ephemeris,
                            successful_geometries,
                            tuple(anchor_geo["roi_center_icrs_deg"]),
                        )
                        reasons = list(geometry["eligibility_reasons"])
                        magnitude = result["exact_magnitude_median"]
                        if magnitude is None or magnitude > 21.5:
                            reasons.append("visual_magnitude_missing_or_above_21_5")
                        prep_record = candidate_campaign["windows"][ordinal]
                        if prep_record.get("preparation_status") != "prepared":
                            reasons.append("phase02_preparation_quality_not_passed")
                        result["eligibility"] = {
                            **geometry,
                            "magnitude_median_v": magnitude,
                            "preparation_quality_passed": prep_record.get("preparation_status")
                            == "prepared",
                            "eligible_truth_window": not reasons,
                            "eligibility_reasons": sorted(set(reasons)),
                            "science_quality_evidence": prep_record.get("quality"),
                        }
                    else:
                        result["eligibility"] = {
                            "eligible_truth_window": False,
                            "eligibility_reasons": [
                                "per_exposure_wcs_or_product_unavailable_for_all_six_frames"
                            ],
                            "available_science_wcs_count": len(successful_geometries),
                            "missing_science_wcs": _geometry_failure_rows(geometries),
                        }
                state["horizons_prospects"].append(result)
                atomic_json(target, state)
        state["status"] = "complete"
        state["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        charge_nonrequest_processing()
        state["nonrequest_processing_seconds"] = processing_seconds
        state["budget_counters_final"] = budget.snapshot()["counters"]
        final_requests = [
            item
            for item in budget.snapshot()["requests"]
            if item.get("service") in {"phase04_skybot", "phase04_horizons"}
        ]
        state["actual_request_counts"] = {
            "skybot": sum(item.get("service") == "phase04_skybot" for item in final_requests),
            "horizons": sum(item.get("service") == "phase04_horizons" for item in final_requests),
            "transport_attempts": sum(len(item.get("attempts", [])) for item in final_requests),
        }
        state["logical_request_counters_cumulative"] = {
            "skybot": int(state["budget_counters_final"].get("skybot_requests", 0)),
            "horizons": int(state["budget_counters_final"].get("horizons_requests", 0)),
        }
        state["stage_a_complete_count"] = sum(
            item.get("status") == "complete" for item in state["skybot_windows"]
        )
        state["stage_a_unavailable_or_failed_count"] = (
            MAX_NATIVE_WINDOWS - state["stage_a_complete_count"]
        )
        state["horizons_request_count"] = len(state["horizons_prospects"])
        state["eligible_truth_window_count"] = sum(
            bool(item.get("eligibility", {}).get("eligible_truth_window"))
            for item in state["horizons_prospects"]
        )
        state["disk_accounting_event_id"] = disk_event_id
        atomic_json(target, state)
        charged = _charge_new_truth_files(
            root,
            budget=budget,
            before=disk_before,
            directories=cache_directories,
            output_path=target,
            event_id=disk_event_id,
        )
    finally:
        charge_nonrequest_processing()
        client.close()
    return {
        "artifact": target.relative_to(root).as_posix(),
        "sha256": sha256_file(target)[0],
        "status": state["status"],
        "stage_a_complete": state["stage_a_complete_count"],
        "horizons_requests": state["actual_request_counts"]["horizons"],
        "eligible_truth_windows": state["eligible_truth_window_count"],
        "budget_counters": charged["counters"],
    }
