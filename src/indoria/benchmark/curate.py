"""Bounded metadata/truth curation for the sealed Phase 03 benchmark."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from astropy.time import Time

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure, parse_csv
from indoria.archive.observation_sets import observation_identity
from indoria.benchmark.bundle import export_bundle
from indoria.benchmark.config import BenchmarkConfig
from indoria.benchmark.schemas import canonical_sha256, seal_record, validate_record
from indoria.benchmark.selection import (
    assign_strata,
    neutral_case_id,
    ordered_phase03_windows,
    select_stratified,
)
from indoria.benchmark.truth import (
    HORIZONS_URL,
    SKYBOT_URL,
    _time_key,
    horizons_params,
    load_i41_observatory_source,
    parse_horizons_ephemeris,
    parse_skybot_response,
    require_horizons_observer,
    skybot_params,
    utc_time_stamp,
)
from indoria.benchmark.truth_client import TruthClient
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import seal_record as seal_phase02_record
from indoria.experiments.schemas import validate_record as validate_phase02_record
from indoria.images.preparation import prepare_exposure
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json, request_key


def _utc(value: datetime | None = None) -> str:
    if isinstance(value, Time):
        return utc_time_stamp(value, milliseconds=True) + "Z"
    return (value or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z")


def _descriptor(record: dict, *, kind: str, media_type: str) -> dict:
    path = record.get("relative_path", record.get("path"))
    if not isinstance(path, str) or not path:
        raise ValueError("artifact path is missing")
    return {
        "path": path,
        "sha256": record["sha256"],
        "size_bytes": record["size_bytes"],
        "kind": kind,
        "media_type": media_type,
    }


def _row_identity(row: dict) -> list[str]:
    return [str(row[k]) for k in ("filefracday", "field", "ccdid", "qid", "filtercode")]


def _window_id(window: list[dict]) -> str:
    return hashlib.sha256(
        json.dumps([_row_identity(r) for r in window], separators=(",", ":")).encode()
    ).hexdigest()[:24]


def _resolve_workspace_file(root: Path, path: Path | str) -> Path:
    """Resolve an in-workspace file without allowing symlinked path components."""
    root = root.resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    try:
        relative = candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("phase03_artifact_path_outside_workspace") from error
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("phase03_artifact_path_invalid")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("phase03_artifact_symlink_rejected")
    resolved = current.resolve(strict=True)
    resolved.relative_to(root)
    if not resolved.is_file():
        raise ValueError("phase03_artifact_not_a_file")
    return resolved


def _load_budget_carryover(root: Path, path: Path, config: BenchmarkConfig) -> tuple[dict, dict]:
    root = root.resolve()
    source = _resolve_workspace_file(root, path)
    value = json.loads(source.read_text("utf-8"))
    expected_v1 = {
        "schema_name",
        "schema_version",
        "status",
        "source_attempt_path",
        "source_attempt_sha256",
        "truth_requests_consumed",
        "truth_elapsed_seconds_consumed",
        "acquisition_elapsed_seconds_consumed",
        "unique_product_pairs_consumed",
        "product_bytes_consumed",
        "product_pairs",
        "previous_cache_reused_products",
        "truth_response_blobs",
        "limitations",
    }
    if not isinstance(value, dict):
        raise TypeError("phase03_budget_carryover_schema_invalid")
    version = value.get("schema_version")
    expected = expected_v1
    if version == 2:
        expected = expected_v1 | {
            "truth_requests_lower_bound",
            "truth_requests_exact",
            "truth_request_accounting",
            "elapsed_charge_is_upper_bound",
        }
    if set(value) != expected:
        raise ValueError("phase03_budget_carryover_schema_invalid")
    if value["schema_name"] != "phase03_budget_carryover" or version not in (1, 2):
        raise ValueError("phase03_budget_carryover_version_invalid")
    if value["status"] != "conservative":
        raise ValueError("phase03_budget_carryover_status_invalid")
    prior_attempt = _resolve_workspace_file(root, value["source_attempt_path"])
    if sha256_file(prior_attempt)[0] != value["source_attempt_sha256"]:
        raise ValueError("phase03_budget_carryover_source_attempt_digest_mismatch")
    for key, cap in (
        ("truth_requests_consumed", config.raw["network"]["max_requests"]),
        ("unique_product_pairs_consumed", config.raw["acquisition"]["max_unique_pairs"]),
        ("product_bytes_consumed", config.raw["acquisition"]["max_bytes"]),
    ):
        if type(value[key]) is not int or not 0 <= value[key] <= cap:
            raise ValueError(f"phase03_budget_carryover_{key}_invalid")
    for key, cap in (
        ("truth_elapsed_seconds_consumed", config.raw["network"]["active_seconds"]),
        ("acquisition_elapsed_seconds_consumed", config.raw["acquisition"]["active_seconds"]),
    ):
        if (
            type(value[key]) not in (int, float)
            or not math.isfinite(value[key])
            or not 0 <= value[key] < cap
        ):
            raise ValueError(f"phase03_budget_carryover_{key}_invalid")
    pairs = value["product_pairs"]
    responses = value["truth_response_blobs"]
    cache_reuse = value["previous_cache_reused_products"]
    if (
        not isinstance(pairs, list)
        or len(pairs) != value["unique_product_pairs_consumed"]
        or not isinstance(responses, list)
        or len(responses) > value["truth_requests_consumed"]
        or not isinstance(cache_reuse, list)
        or not isinstance(value["limitations"], list)
    ):
        raise ValueError("phase03_budget_carryover_counts_mismatch")
    if version == 1 and len(responses) != value["truth_requests_consumed"]:
        raise ValueError("phase03_budget_carryover_counts_mismatch")
    if version == 2:
        accounting = value["truth_request_accounting"]
        if (
            type(value["truth_requests_lower_bound"]) is not int
            or not 0 <= value["truth_requests_lower_bound"] <= value["truth_requests_consumed"]
            or type(value["truth_requests_exact"]) is not bool
            or value["truth_requests_exact"]
            or type(value["elapsed_charge_is_upper_bound"]) is not bool
            or not value["elapsed_charge_is_upper_bound"]
            or not isinstance(accounting, dict)
            or set(accounting)
            != {
                "prepared_windows",
                "skybot_calls_lower_bound",
                "horizons_error_responses_lower_bound",
                "interrupted_horizons_call_possible",
                "additional_logical_requests_upper_bound",
                "method",
            }
            or type(accounting["prepared_windows"]) is not int
            or type(accounting["skybot_calls_lower_bound"]) is not int
            or type(accounting["horizons_error_responses_lower_bound"]) is not int
            or type(accounting["interrupted_horizons_call_possible"]) is not bool
            or type(accounting["additional_logical_requests_upper_bound"]) is not int
            or not isinstance(accounting["method"], str)
            or not accounting["method"]
        ):
            raise ValueError("phase03_budget_carryover_uncertainty_invalid")
    pair_identities = set()
    for pair in pairs:
        if set(pair) != {"row_identity", "science", "mask", "attribution"}:
            raise ValueError("phase03_budget_carryover_product_pair_invalid")
        row = pair["row_identity"]
        if not isinstance(row, list) or len(row) != 5 or not all(isinstance(x, str) for x in row):
            raise ValueError("phase03_budget_carryover_row_identity_invalid")
        if not isinstance(pair["attribution"], str) or not pair["attribution"]:
            raise ValueError("phase03_budget_carryover_attribution_missing")
        normalized = (row[0], int(row[1]), int(row[2]), int(row[3]), row[4])
        if normalized in pair_identities:
            raise ValueError("phase03_budget_carryover_duplicate_product_pair")
        pair_identities.add(normalized)
        for kind in ("science", "mask"):
            product = pair[kind]
            if set(product) != {"filename", "sha256", "size_bytes"}:
                raise ValueError("phase03_budget_carryover_product_invalid")
            if (
                not isinstance(product["filename"], str)
                or not product["filename"].endswith(".fits")
                or not isinstance(product["sha256"], str)
                or len(product["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in product["sha256"])
                or type(product["size_bytes"]) is not int
                or product["size_bytes"] <= 0
            ):
                raise ValueError("phase03_budget_carryover_product_identity_invalid")
    for cached in cache_reuse:
        if (
            set(cached) != {"product_kind", "row_identity", "sha256", "size_bytes"}
            or cached["product_kind"] not in {"science", "mask"}
            or not isinstance(cached["row_identity"], list)
            or len(cached["row_identity"]) != 5
            or not isinstance(cached["sha256"], str)
            or len(cached["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in cached["sha256"])
            or type(cached["size_bytes"]) is not int
            or cached["size_bytes"] <= 0
        ):
            raise ValueError("phase03_budget_carryover_cached_product_invalid")
    for response in responses:
        if (
            set(response) != {"sha256", "size_bytes", "attribution"}
            or not isinstance(response["sha256"], str)
            or len(response["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in response["sha256"])
            or type(response["size_bytes"]) is not int
            or response["size_bytes"] < 0
            or not isinstance(response["attribution"], str)
            or not response["attribution"]
        ):
            raise ValueError("phase03_budget_carryover_truth_response_invalid")
    artifact = {
        "path": source.relative_to(root).as_posix(),
        "sha256": sha256_file(source)[0],
        "size_bytes": source.stat().st_size,
        "kind": "phase03_budget_carryover",
        "media_type": "application/json",
    }
    return value, artifact


def load_retained_census(
    census_path: Path, workspace: Path
) -> tuple[dict, list[dict], dict[str, dict]]:
    """Import a retained census explicitly and map rows to their immutable query CSV."""
    source = census_path.resolve(strict=True)
    value = json.loads(source.read_text("utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_name") != "phase02_expanded_metadata_census"
        or value.get("plan_id") != "phase-02"
        or value.get("failures")
    ):
        raise ValueError("retained census schema or completeness is invalid")
    expected = "24e528655e6742eb72c5c3a0bdc56c2c43eb8f38198c6d0e5a4d225f47744978"
    source_digest, source_size = sha256_file(source)
    if source_digest != expected:
        raise ValueError("retained census digest differs from approved import")
    root = workspace.resolve()
    imported = root / "data/derived/phase03/imports" / f"amended-census-{source_digest}.json"
    imported.parent.mkdir(parents=True, exist_ok=True)
    if imported.exists() and sha256_file(imported) != (source_digest, source_size):
        raise ValueError("retained census import path collision")
    if not imported.exists():
        imported.write_bytes(source.read_bytes())

    rows: dict[tuple, dict] = {}
    metadata_records: dict[str, dict] = {}
    for query in value.get("queries", []):
        art = query.get("artifact") or {}
        evidence = query.get("evidence") or {}
        csv_path = _resolve_workspace_file(root, art.get("path", ""))
        if sha256_file(csv_path) != (art.get("sha256"), art.get("size_bytes")):
            raise ValueError("retained metadata CSV integrity failure")
        request_evidence = {
            "request_url": evidence.get("request_url"),
            "canonical_params": evidence.get("canonical_params"),
            "request_key": evidence.get("request_key"),
            "cache_hit": evidence.get("cache_hit"),
            "source_service": evidence.get("source_service"),
            "url": evidence.get("url"),
            "status": evidence.get("status"),
            "response_headers": evidence.get("response_headers"),
            "retrieved_at_utc": evidence.get("retrieved_at_utc"),
            "attempts": evidence.get("attempts"),
        }
        record = artifact_record(
            csv_path,
            root,
            kind="metadata_csv",
            media_type="text/csv",
            source_service="irsa_ztf",
            request_url=evidence.get("request_url"),
            request_params=evidence.get("canonical_params"),
            retrieved_at_utc=evidence.get("retrieved_at_utc"),
            request_evidence=request_evidence,
        )
        metadata_records[record["sha256"]] = record
        for exposure in parse_csv(csv_path.read_bytes()):
            rows[observation_identity(exposure.row)] = exposure.row
    if not rows:
        raise ValueError("retained census contains no metadata rows")
    # Source census rows can carry helper columns; use only documented IRSA columns.
    canonical = [rows[key] for key in sorted(rows, key=lambda k: (float(rows[k]["obsjd"]), k))]
    return (
        {
            "path": imported.relative_to(root).as_posix(),
            "sha256": source_digest,
            "size_bytes": source_size,
            "kind": "retained_metadata_census",
            "media_type": "application/json",
        },
        canonical,
        metadata_records,
    )


PHASE02_ENGINEERING_WINDOW = (
    ("20180811252708", 540, 10, 1, "zr"),
    ("20180811257407", 540, 10, 1, "zr"),
    ("20180811259248", 540, 10, 1, "zr"),
    ("20180811261100", 540, 10, 1, "zr"),
    ("20180811262940", 540, 10, 1, "zr"),
    ("20180811267558", 540, 10, 1, "zr"),
)


def _skipped_intervening(window: list[dict], all_rows: list[dict]) -> list[dict]:
    from indoria.archive.observation_sets import _night

    group_key = (
        window[0]["field"],
        window[0]["ccdid"],
        window[0]["qid"],
        window[0]["filtercode"],
        _night(window[0]),
    )
    same = [
        row
        for row in all_rows
        if (row["field"], row["ccdid"], row["qid"], row["filtercode"], _night(row)) == group_key
    ]
    same.sort(key=lambda row: (float(row["obsjd"]), row["pid"], row["filefracday"]))
    index = {observation_identity(row): i for i, row in enumerate(same)}
    selected = [index[observation_identity(row)] for row in window]
    result = []
    for left, right in itertools.pairwise(selected):
        for row in same[left + 1 : right]:
            result.append(
                {"identity": _row_identity(row), "obsjd": row["obsjd"], "pid": row["pid"]}
            )
    return result


def _wcs_window_quality(prepared: list, roi_pixels: int = 1024) -> dict:
    """WCS-only overlap evidence; does not run extraction or stationary suppression."""
    from indoria.experiments.workflow import _crop_set

    cropped, transforms = _crop_set(prepared, roi_pixels)
    anchor = cropped[0]
    h, w = anchor.image.shape
    xs = np.linspace(20, w - 21, 17)
    ys = np.linspace(20, h - 21, 17)
    xx, yy = np.meshgrid(xs, ys)
    sky = anchor.wcs.pixel_to_world_values(xx, yy)
    diagnostics = []
    maximum = 0.0
    for item in cropped[1:]:
        px, py = item.wcs.world_to_pixel_values(*sky)
        valid = np.isfinite(px) & np.isfinite(py)
        dx = px[valid] - xx[valid]
        dy = py[valid] - yy[valid]
        if not len(dx):
            raise ValueError("phase03_wcs_common_grid_empty")
        scale = (
            float(np.median(item.quality["local_scale_arcsec_per_px"]))
            if isinstance(item.quality.get("local_scale_arcsec_per_px"), list)
            else float(item.quality["local_scale_arcsec_per_px"])
        )
        offset = float(np.median(np.hypot(dx, dy)) * scale)
        maximum = max(maximum, offset)
        diagnostics.append(
            {
                "exposure_id": item.exposure_id,
                "method": "WCS_common_grid",
                "median_offset_arcsec": offset,
                "valid_grid_fraction": float(valid.mean()),
            }
        )
    return {
        "roi_transforms": transforms,
        "registration_scatter_arcsec": maximum,
        "registration": diagnostics,
        "registration_method": "WCS_common_grid_not_source_registration",
    }


def _artifact_for_product(
    root: Path, path: Path, row: dict, query_record: dict, kind: str, client: ArchiveClient
) -> dict:
    return artifact_record(
        path,
        root,
        kind="science_full" if kind == "science" else "mask_full",
        media_type="application/fits",
        source_service="irsa_ztf",
        request_url=ScienceExposure(row).product_url_for(kind),
        request_params=None,
        retrieved_at_utc=client.last_evidence["retrieved_at_utc"],
        request_evidence=_phase02_archive_request_evidence(client.last_evidence),
        selected_row=row,
        parent_ids=[query_record["artifact_id"]],
    )


def _phase02_product_record(artifact: dict) -> dict:
    """Adapt a Phase 00 artifact descriptor to the accepted Phase 02 field set."""
    if "relative_path" not in artifact:
        raise ValueError("product artifact lacks a workspace-relative source path")
    record = {key: value for key, value in artifact.items() if key != "relative_path"}
    record["path"] = artifact["relative_path"]
    return record


def _phase02_query_artifact(record: dict) -> dict:
    """Project local cache-use evidence while retaining its discovery parent.

    Object-aware discovery records preserve the original IBE request attempts.
    The Phase 02 artifact contract describes this curation access; a cache hit
    therefore has no current-attempt entries.  Full original response lineage
    remains reachable through the discovery record.
    """
    projected = dict(record)
    evidence = record.get("request_evidence")
    if not isinstance(evidence, dict):
        raise TypeError("query artifact lacks request evidence")
    projected_evidence = dict(evidence)
    # The Phase 02 artifact is a local projection of the metadata response
    # already retained by object-aware discovery. Its request key must use the
    # Phase 00 URL+canonical-dict contract, not DiscoveryClient's distinct
    # ordered-parameter key. The original full IBE attempts remain in the
    # discovery response corpus.
    projected_evidence["request_key"] = request_key(record["request_url"], record["request_params"])
    projected_evidence["cache_hit"] = True
    projected_evidence["attempts"] = []
    projected["request_evidence"] = projected_evidence
    return projected


def _phase02_archive_request_evidence(evidence: dict) -> dict:
    """Project rich ArchiveClient attempts into the accepted Phase 00 schema.

    Full transport attempts are separately retained in the Phase 03 inventory;
    Phase 00 artifact records keep their stable status/error attempt shape.
    """
    if not isinstance(evidence, dict):
        raise TypeError("product request evidence is missing")
    attempts = []
    for item in evidence.get("attempts", []):
        if not isinstance(item, dict) or type(item.get("attempt")) is not int:
            raise ValueError("product request attempt evidence is malformed")
        status = item.get("status")
        error = item.get("error")
        if status == evidence.get("status") and error is None:
            attempts.append({"attempt": item["attempt"], "status": status})
            continue
        detail = str(error or "request_failed")
        if type(status) is int:
            detail = f"{detail}:{status}"
        attempts.append({"attempt": item["attempt"], "error": detail})
    return {
        "request_url": evidence["request_url"],
        "canonical_params": evidence.get("canonical_params"),
        "request_key": evidence["request_key"],
        "cache_hit": evidence["cache_hit"],
        "source_service": evidence["source_service"],
        # ``artifact_record`` consumes the transport-level key ``url`` and
        # projects it to the persisted Phase 00 ``response_url`` field.
        "url": evidence.get("url", evidence["request_url"]),
        "status": evidence["status"],
        "response_headers": evidence["response_headers"],
        "retrieved_at_utc": evidence["retrieved_at_utc"],
        "attempts": [] if evidence["cache_hit"] else attempts,
    }


def _phase03_product_request_record(
    root: Path,
    identity: tuple,
    product_kind: str,
    path: Path | None,
    digest: str | None,
    size: int | None,
    evidence: dict,
) -> dict:
    """Preserve complete transport evidence outside the fixed Phase 02 schema."""
    return {
        "identity": list(identity),
        "product_kind": product_kind,
        "artifact": (
            {
                "path": path.resolve().relative_to(root.resolve()).as_posix(),
                "sha256": digest,
                "size_bytes": size,
            }
            if path is not None
            else None
        ),
        "request_evidence": evidence,
    }


def _prepare_window(
    root: Path,
    window: list[dict],
    metadata_records: dict,
    phase00,
    phase02,
    *,
    offline: bool,
    transport,
    caps: dict,
) -> tuple[dict, list, dict]:
    client = ArchiveClient(
        root,
        phase00.raw,
        phase00.cache,
        user_agent="indoria-survey/0.1.0 phase03 public ZTF acquisition",
        attempts=phase00.network["attempts"],
        interval=phase00.network["interval_seconds"],
        timeout=phase00.network["product_timeout_seconds"],
        max_bytes=phase00.network["max_product_bytes"],
        transport=transport,
        request_start_gate=caps.get("request_start_gate"),
        product_attempt_observer=caps.get("product_attempt_observer"),
        product_byte_observer=caps.get("product_byte_observer"),
        product_attempt_finished_observer=caps.get("product_attempt_finished_observer"),
    )
    prepared, exposure_records = [], []
    query_artifacts: dict[str, dict] = {}
    row_parent = caps.get("row_parent")
    if row_parent is None:
        row_parent = {}
        for record in metadata_records.values():
            for exposure in parse_csv((root / record["relative_path"]).read_bytes()):
                row_parent[observation_identity(exposure.row)] = record
        caps["row_parent"] = row_parent
    for row in window:
        identity = observation_identity(row)
        query_record = row_parent.get(identity)
        if query_record is None:
            raise ValueError("selected row lacks retained metadata parent")
        query_artifacts[query_record["sha256"]] = _phase02_query_artifact(query_record)
        artifacts, paths = [], []
        if identity not in caps["pair_identities"]:
            if len(caps["pair_identities"]) >= caps["max_unique_pairs"]:
                raise ValueError("phase03_unique_product_pair_cap")
            reserve_product = caps.get("reserve_product_identity")
            if reserve_product is not None:
                reserve_product(identity, None)
            caps["pair_identities"].add(identity)
        for product_kind in ("science", "mask"):
            product_identity = (identity, product_kind)
            if "product_identities" in caps and product_identity not in caps["product_identities"]:
                if len(caps["product_identities"]) >= caps["max_products"]:
                    raise ValueError("phase03_unique_product_identity_cap")
                reserve_product = caps.get("reserve_product_identity")
                if reserve_product is not None:
                    reserve_product(identity, product_kind)
                caps["product_identities"].add(product_identity)
            url = ScienceExposure(row).product_url_for(product_kind)
            cache_key = (identity, product_kind)
            if cache_key not in caps["product_cache"]:
                if time.monotonic() - caps["acquisition_started"] >= caps["active_seconds"]:
                    raise ValueError("phase03_acquisition_deadline")
                remaining_bytes = caps["max_bytes"] - caps["transferred_bytes"]
                per_product_limit = min(client.max_bytes, max(0, remaining_bytes))
                caps["current_response_limit"] = per_product_limit
                if url in caps.get("unavailable_products", {}):
                    failure = caps["unavailable_products"][url]
                    caps.setdefault("product_transfer_failures", []).append(
                        {
                            "row_identity": _row_identity(row),
                            "product_kind": product_kind,
                            "bytes_received": 0,
                            "error": "inherited_remote_unavailable",
                            "inherited_request_evidence": failure,
                        }
                    )
                    raise ArchiveError("inherited_remote_unavailable")
                try:
                    path, digest, size = asyncio.run(
                        client.get(
                            url,
                            offline=offline,
                            media_type="application/fits",
                            kind="science_full" if product_kind == "science" else "mask_full",
                            max_bytes=per_product_limit,
                        )
                    )
                except Exception:
                    transferred = client.last_evidence.get("bytes_received", 0)
                    if type(transferred) is int and transferred > 0:
                        caps["transferred_bytes"] += transferred
                        caps["transferred_bytes_this_run"] += transferred
                    caps.setdefault("product_transfer_failures", []).append(
                        {
                            "row_identity": _row_identity(row),
                            "product_kind": product_kind,
                            "bytes_received": transferred,
                            "error": client.last_evidence.get("error"),
                            "attempts": client.last_evidence.get("attempts", []),
                        }
                    )
                    caps.setdefault("product_request_evidence", []).append(
                        _phase03_product_request_record(
                            root,
                            identity,
                            product_kind,
                            None,
                            None,
                            None,
                            client.last_evidence.copy(),
                        )
                    )
                    from indoria.archive.observation_sets import retryable_terminal_request

                    if retryable_terminal_request(client.last_evidence):
                        caps.setdefault("unavailable_products", {})[url] = (
                            client.last_evidence.copy()
                        )
                    raise
                transferred = client.last_evidence.get("bytes_received", 0)
                if type(transferred) is not int or transferred < 0:
                    raise ValueError("archive transfer accounting evidence is invalid")
                caps["product_cache"][cache_key] = (path, digest, size, client.last_evidence.copy())
                caps["transferred_bytes"] += transferred
                caps["transferred_bytes_this_run"] += transferred
                if caps["transferred_bytes"] > caps["max_bytes"]:
                    raise ValueError("phase03_product_byte_cap")
                if client.last_evidence.get("cache_hit"):
                    caps["product_cache_reused"].append(
                        {
                            "row_identity": _row_identity(row),
                            "product_kind": product_kind,
                            "sha256": digest,
                            "size_bytes": size,
                        }
                    )
            path, digest, size, evidence = caps["product_cache"][cache_key]
            # artifact_record uses last_evidence; restore the identity-specific cache evidence.
            client.last_evidence = evidence
            caps.setdefault("product_request_evidence", []).append(
                _phase03_product_request_record(
                    root, identity, product_kind, path, digest, size, evidence.copy()
                )
            )
            artifact = _artifact_for_product(root, path, row, query_record, product_kind, client)
            artifacts.append(artifact)
            paths.append(path)
        item = prepare_exposure(paths[0], paths[1], row, exposure_id=":".join(map(str, identity)))
        prepared.append(item)
        science_record = _phase02_product_record(artifacts[0])
        mask_record = _phase02_product_record(artifacts[1])
        exposure_records.append(
            {
                "exposure_id": item.exposure_id,
                "row": row,
                "query_artifact_sha256": query_record["sha256"],
                "science": science_record,
                "mask": mask_record,
                "inspection": item.inspection,
                "mask_evidence": item.mask_evidence,
                "quality": item.quality,
                "start_utc": item.start_utc,
                "start_tai_mjd": item.start_tai_mjd,
                "midpoint_tai_mjd": item.midpoint_tai_mjd,
                "exposure_seconds": item.exposure_seconds,
                "seeing_fwhm_px": item.seeing_fwhm_px,
            }
        )
    quality = _wcs_window_quality(prepared, int(phase02.values["preparation"]["roi_pixels"]))
    selection_mode = caps.get("selection_method", "retained_metadata_temporal_subsequence_v1")
    selection = {
        "method": selection_mode,
        "member_count": len(window),
        "selected_identities": [_row_identity(row) for row in window],
        "skipped_intervening": _skipped_intervening(window, caps["all_rows"]),
    }
    if selection_mode == "retained_metadata_temporal_subsequence_v1":
        selection.update(
            {
                "candidate_index": caps["candidate_index"],
                "source_census_path": caps["census_path"],
                "source_census_sha256": caps["census_sha256"],
            }
        )
    if (
        "window_selection_evidence" in caps
        and selection_mode == "object_aware_first_most_proximity_v1"
    ):
        selection["object_aware_ordering"] = caps["window_selection_evidence"].get(
            tuple(observation_identity(row) for row in window), {}
        )
    selection_config = (
        {
            "phase03_selection": "frozen_ordered_retained_census_v1",
            "no_truth_or_outcome_inputs": True,
        }
        if selection_mode == "retained_metadata_temporal_subsequence_v1"
        else {
            "phase03_selection": selection_mode,
            "no_indoria_outcome_inputs": True,
        }
    )
    source = source_identity(root)
    record = seal_phase02_record(
        {
            "schema_name": "observation_set",
            "schema_version": 1,
            "created_at_utc": _utc(),
            "status": "success",
            "parents": [
                {"role": "query_metadata", "sha256": digest} for digest in sorted(query_artifacts)
            ],
            "plan_id": "phase-02",
            "plan_sha256": phase02.values["plan"]["sha256"],
            "code_head": source["git_head"],
            "code_dirty": source["git_dirty"],
            "source_inventory": source["source_inventory"],
            "config_sha256": phase02.normalized_sha256,
            "original_config": {
                "path": phase02.source_path.relative_to(root).as_posix(),
                "sha256": phase02.source_sha256,
                "size_bytes": phase02.source_path.stat().st_size,
                "media_type": "application/toml",
                "kind": "config",
            },
            "selection_config_sha256": canonical_sha256(selection_config),
            "temporal_selection": selection,
            "set_quality": quality,
            "exposures": exposure_records,
            "query_artifacts": [query_artifacts[d] for d in sorted(query_artifacts)],
        }
    )
    validate_phase02_record(record, require_success=True)
    return record, prepared, quality


def _truth_times(prepared: list) -> tuple[list[Time], list[Time], list[Time]]:
    starts, mids, ends = [], [], []
    for item in prepared:
        start_tai = Time(item.start_tai_mjd, format="mjd", scale="tai")
        mid_tai = Time(item.midpoint_tai_mjd, format="mjd", scale="tai")
        end_tai = start_tai + float(item.exposure_seconds) * u.s
        starts.append(start_tai.utc)
        mids.append(mid_tai.utc)
        ends.append(end_tai.utc)
    return starts, mids, ends


def _speed_and_geometry(
    prepared: list,
    rows: list[dict],
    times: list[datetime | Time],
    config: BenchmarkConfig,
    roi_pixels: int = 1024,
) -> dict:
    coords = SkyCoord(
        ra=[r["ra_deg"] for r in rows] * u.deg,
        dec=[r["dec_deg"] for r in rows] * u.deg,
        frame="icrs",
    )
    origin = SkyCoord(ra=coords.ra[0], dec=coords.dec[0], frame="icrs")
    offsets = coords.transform_to(SkyOffsetFrame(origin=origin))
    xy = np.column_stack((offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)))
    tai_times = [Time(value).tai for value in times]
    seconds = np.array([(value - tai_times[0]).to_value(u.s) for value in tai_times])
    minutes = seconds / 60
    design = np.column_stack((minutes, np.ones(len(minutes))))
    fit, *_ = np.linalg.lstsq(design, xy, rcond=None)
    speed = float(np.hypot(fit[0, 0], fit[0, 1]))
    # Apply the accepted Phase 02 crop transform first. This reproduces its
    # anchor-sky-center, per-exposure WCS mapping, Python rounding and bounds;
    # world coordinates must never be compared to detector pixel coordinates.
    from indoria.experiments.workflow import _crop_set

    roi_prepared, _ = _crop_set(prepared, roi_pixels)
    roi = int(config.raw["selection"]["central_roi_margin_px"])
    usable = []
    for item, record in zip(roi_prepared, rows, strict=True):
        x, y = item.wcs.world_to_pixel_values(record["ra_deg"], record["dec_deg"])
        height, width = item.image.shape
        within = (
            math.isfinite(float(x))
            and math.isfinite(float(y))
            and roi <= float(x) <= width - 1 - roi
            and roi <= float(y) <= height - 1 - roi
        )
        if within:
            ix, iy = round(float(x)), round(float(y))
            if (
                0 <= iy < item.mask.shape[0]
                and 0 <= ix < item.mask.shape[1]
                and not bool(item.mask[iy, ix])
            ):
                usable.append(True)
                continue
        usable.append(False)
    usable_indices = [index for index, ok in enumerate(usable) if ok]
    span = (
        (tai_times[max(usable_indices)] - tai_times[min(usable_indices)]).to_value(u.s) / 60
        if usable_indices
        else 0.0
    )
    selection = config.raw["selection"]
    reasons = []
    if not selection["minimum_speed_arcsec_min"] <= speed <= selection["maximum_speed_arcsec_min"]:
        reasons.append("speed_outside_frozen_range")
    if sum(usable) < 4:
        reasons.append("fewer_than_four_geometrically_usable_midpoints")
    if span < 20:
        reasons.append("usable_truth_span_under_20_minutes")
    return {
        "speed_arcsec_min": speed,
        "fit_velocity_east_north_arcsec_min": fit[0].tolist(),
        "fit_origin_icrs_deg": [float(origin.ra.deg), float(origin.dec.deg)],
        "usable_frames": sum(usable),
        "missed_frames": len(usable) - sum(usable),
        "usable_span_minutes": span,
        "geometrically_usable": usable,
        "eligibility_reasons": reasons,
    }


def _crowding(
    prepared: list, trajectories_by_exposure: list[list[dict]], config: BenchmarkConfig
) -> dict:
    """Measure fixed-mesh crowding, excluding all supplied truth trajectories."""
    import sep

    exposure_details = []
    total_denominator = 0
    total_above_threshold = 0
    if len(trajectories_by_exposure) != len(prepared):
        raise ValueError("crowding trajectory list does not match prepared exposure count")
    for item, trajectories in zip(prepared, trajectories_by_exposure, strict=True):
        image = np.ascontiguousarray(item.image, dtype=np.float64)
        mask = np.ascontiguousarray(item.mask, dtype=np.bool_)
        bg = sep.Background(image, mask=mask, bw=64, bh=64)
        residual = image - bg.back()
        rms = bg.rms()
        yy, xx = np.indices(image.shape)
        excluded = np.zeros(image.shape, dtype=bool)
        valid_trajectories = 0
        for truth in trajectories:
            try:
                x0, y0 = item.wcs.world_to_pixel_values(truth["ra_deg"], truth["dec_deg"])
                if not (math.isfinite(float(x0)) and math.isfinite(float(y0))):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            excluded |= np.hypot(xx - x0, yy - y0) <= 10
            valid_trajectories += 1
        available = ~mask & ~excluded
        denominator = int(available.sum())
        above_threshold = int(((residual > 5 * rms) & available).sum())
        fraction = float(above_threshold / denominator) if denominator else 0.0
        total_denominator += denominator
        total_above_threshold += above_threshold
        exposure_details.append(
            {
                "background_mesh_pixels": [64, 64],
                "unmasked_pixels": int((~mask).sum()),
                "trajectory_count": valid_trajectories,
                "excluded_trajectory_pixels": int((excluded & ~mask).sum()),
                "denominator_unmasked_nontrajectory_pixels": denominator,
                "pixels_above_local_background_plus_5_rms": above_threshold,
                "fraction": fraction,
            }
        )
    return {
        "fraction": (
            float(total_above_threshold / total_denominator) if total_denominator else 0.0
        ),
        "denominator_unmasked_nontrajectory_pixels": total_denominator,
        "pixels_above_local_background_plus_5_rms": total_above_threshold,
        "exposures": exposure_details,
        "background_mesh_pixels": [64, 64],
        "threshold": "residual > 5 * local_background_rms",
        "trajectory_exclusion_radius_pixels": 10,
        "no_truth_trajectory_behavior": (
            "exclude no pixels beyond the mask; use every unmasked pixel in each exposure"
        ),
    }


def _inventory_crowding_cut(
    windows: list[dict],
) -> tuple[dict[str, float], float | None, bool, int]:
    prepared = [record for record in windows if "quality" in record]
    values: dict[str, float] = {}
    complete = True
    for record in prepared:
        stat = record.get("crowding")
        value = stat.get("fraction") if isinstance(stat, dict) else None
        if type(value) not in (int, float) or not math.isfinite(value):
            complete = False
            continue
        values[record["window_id"]] = float(value)
    ordered = [values[record["window_id"]] for record in prepared if record["window_id"] in values]
    cut = float(np.quantile(ordered, 0.75)) if complete and ordered else None
    return values, cut, complete, len(prepared)


def _curate_truth_object(
    root: Path,
    window: list[dict],
    window_id: str,
    prepared: list,
    starts: list[Time],
    mids: list[Time],
    ends: list[Time],
    asteroid: dict,
    truth_client: TruthClient,
    config: BenchmarkConfig,
    phase02,
    truth_dir: Path,
    observation_set: dict,
    sky_evidence: dict,
    observer_source_bytes: bytes,
    observer_source_evidence: dict,
) -> tuple[dict, dict, dict, dict]:
    truth_times = [value for triple in zip(starts, mids, ends, strict=True) for value in triple]
    unique_times_by_key = {_time_key(value): value for value in truth_times}
    unique_times = sorted(
        unique_times_by_key.values(), key=lambda value: float(value.tai.jd1 + value.tai.jd2)
    )
    hp = horizons_params(asteroid["number"], unique_times)
    hpath, hevidence = truth_client.get(HORIZONS_URL, hp)
    hbody = hpath.read_bytes()
    observer = require_horizons_observer(
        hbody, source_bytes=observer_source_bytes, source_evidence=observer_source_evidence
    )
    hrows = parse_horizons_ephemeris(
        hbody,
        expected_number=asteroid["number"],
        requested_utc=unique_times,
    )
    by_time = dict(zip((_time_key(value) for value in unique_times), hrows, strict=True))
    mids_truth = [by_time[_time_key(value)] for value in mids]
    eligibility = _speed_and_geometry(
        prepared,
        mids_truth,
        mids,
        config,
        int(phase02.values["preparation"]["roi_pixels"]),
    )
    reasons = list(eligibility["eligibility_reasons"])
    max_ellipse = [
        row["ellipse_major_3sigma_arcsec"]
        for row in mids_truth
        if row["ellipse_major_3sigma_arcsec"] is not None
    ]
    if len(max_ellipse) < 4 or max(max_ellipse, default=float("inf")) > 1.0:
        reasons.append("truth_uncertainty_missing_or_above_one_arcsec")
    magnitudes = [row["predicted_v"] for row in mids_truth if row["predicted_v"] is not None]
    predicted_v = float(np.median(magnitudes)) if magnitudes else None
    case_crowding = _crowding(prepared, [[truth] for truth in mids_truth], config)
    detail = {
        **eligibility,
        "reasons": sorted(set(reasons)),
        "predicted_v": predicted_v,
        "stratification_eligible": bool(
            predicted_v is not None and math.isfinite(predicted_v) and predicted_v <= 21.5
        ),
        "uncertainty_3sigma_arcsec_major_max": max(max_ellipse) if max_ellipse else None,
        "crowding_case_diagnostic": case_crowding,
    }
    candidate = {
        "case_id": neutral_case_id(["|".join(_row_identity(row)) for row in window]),
        "window_id": window_id,
        "window_start_utc": _utc(starts[0]),
        "object_number": asteroid["number"],
        "predicted_v": predicted_v,
        "speed_arcsec_min": eligibility["speed_arcsec_min"],
        "usable_frames": eligibility["usable_frames"],
        "missed_frames": eligibility["missed_frames"],
        "crowded": False,
        "crowding_fraction": case_crowding["fraction"],
        "crowding_fraction_case_diagnostic": case_crowding["fraction"],
        "strata": [],
        "eligibility": detail,
        "observation_set": observation_set,
        "truth_artifact": None,
        "truth_object": asteroid,
        "truth_exposures": mids_truth,
        "truth_sources": (sky_evidence, hevidence),
        "observer_metadata": observer,
    }
    if not detail["reasons"]:
        candidate["strata"] = list(assign_strata(candidate))
    truth = seal_record(
        {
            "schema_name": "benchmark_truth",
            "schema_version": 1,
            "case_id": candidate["case_id"],
            "window_id": window_id,
            "object_number": asteroid["number"],
            "observer": "I41",
            "observer_metadata": observer,
            "coordinate_frame": "ICRF",
            "time_scale": "UTC",
            "exposures": [
                {
                    "exposure_id": item.exposure_id,
                    "start_utc": utc_time_stamp(starts[index], milliseconds=True) + "Z",
                    "midpoint_utc": utc_time_stamp(mids[index], milliseconds=True) + "Z",
                    "end_utc": utc_time_stamp(ends[index], milliseconds=True) + "Z",
                    "start_prediction": by_time[_time_key(starts[index])],
                    "midpoint_prediction": mids_truth[index],
                    "end_prediction": by_time[_time_key(ends[index])],
                }
                for index, item in enumerate(prepared)
            ],
            "sources": [
                {
                    "artifact": _descriptor(
                        sky_evidence,
                        kind="skybot_response",
                        media_type="application/json",
                    ),
                    "request_url": SKYBOT_URL,
                    "request_params": sky_evidence["request_params"],
                    "attempts": sky_evidence["attempts"],
                },
                {
                    "artifact": _descriptor(
                        hevidence,
                        kind="horizons_response",
                        media_type="application/json",
                    ),
                    "request_url": HORIZONS_URL,
                    "request_params": hevidence["request_params"],
                    "attempts": hevidence["attempts"],
                },
            ],
            "eligibility": detail,
            "strata": candidate["strata"],
        }
    )
    candidate["truth_record"] = truth
    truth_path = truth_dir / f"{candidate['case_id']}-{asteroid['number']}.json"
    if truth_path.exists():
        serialized = (
            json.dumps(truth, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        )
        if truth_path.is_symlink() or truth_path.read_text("utf-8") != serialized:
            raise ValueError("benchmark_truth_artifact_immutable_mismatch")
    else:
        atomic_json(truth_path, truth)
    truth_artifact = {
        "path": truth_path.relative_to(root).as_posix(),
        "sha256": sha256_file(truth_path)[0],
        "size_bytes": truth_path.stat().st_size,
        "kind": "benchmark_truth",
        "media_type": "application/json",
    }
    candidate["truth_artifact"] = truth_artifact
    window_case = {
        "case_id": candidate["case_id"],
        "object_number": asteroid["number"],
        "eligibility": detail,
        "strata": candidate["strata"],
        "truth_artifact": truth_artifact,
    }
    return candidate, truth, truth_artifact, window_case


def _truth_budget_stop_reason(error: Exception) -> str | None:
    reason = str(error)
    stopping_tokens = (
        "truth_request_cap_exceeded",
        "truth_deadline_exceeded",
        "truth_retry_budget_exhausted",
        "phase03_unique_product_pair_cap",
        "phase03_product_byte_cap",
        "phase03_acquisition_deadline",
        "request_byte_budget_exhausted",
        "content_length_over_limit",
        "response_over_limit",
        "response_reaches_unknown_byte_limit",
    )
    return next((token for token in stopping_tokens if token in reason), None)


def _process_preordered_objects(
    objects: list[dict], process
) -> tuple[list[dict], list[dict], str | None]:
    """Preserve every preordered identity while isolating ordinary object failures."""
    completed = []
    evidence = []
    stop_reason = None
    for index, obj in enumerate(objects):
        number = obj["number"]
        try:
            result = process(obj)
            completed.append(result)
            evidence.append(
                {
                    "object_number": number,
                    "status": "curated",
                    "request_evidence": result.get("request_evidence", []),
                    "case_id": result["candidate"]["case_id"],
                    "truth_artifact": result["truth_artifact"],
                }
            )
        except Exception as error:  # noqa: BLE001 - per-object failures are retained below.
            evidence.append(
                {
                    "object_number": number,
                    "status": "failed",
                    "failure": {"type": type(error).__name__, "reason": str(error)[:500]},
                    "request_evidence": getattr(error, "phase03_request_evidence", []),
                }
            )
            stop_reason = _truth_budget_stop_reason(error)
            if stop_reason is not None:
                evidence.extend(
                    {
                        "object_number": pending["number"],
                        "status": "not_processed",
                        "failure": {"reason": stop_reason},
                    }
                    for pending in objects[index + 1 :]
                )
                break
    return completed, evidence, stop_reason


def curate_benchmark(
    root: Path,
    config: BenchmarkConfig,
    census_path: Path,
    *,
    budget_carryover_path: Path,
    offline: bool = False,
    archive_transport=None,
    truth_transport=None,
) -> dict:
    """Build the frozen truth vault and sanitized case bundles without running detections."""
    root = root.resolve()
    started = time.monotonic()
    carryover, carryover_artifact = _load_budget_carryover(root, budget_carryover_path, config)
    census_artifact, all_rows, metadata_records = load_retained_census(census_path, root)
    excluded_windows = {PHASE02_ENGINEERING_WINDOW}
    windows = ordered_phase03_windows(
        all_rows,
        excluded_windows=excluded_windows,
        max_groups=config.raw["selection"]["max_groups"],
        windows_per_group=config.raw["selection"]["windows_per_group"],
    )
    vault = root / "runs/phase03/vault"
    truth_dir = vault / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    phase02 = load_phase02_config(root / config.raw["engine"]["config_path"], root)
    if phase02.source_sha256 != config.raw["engine"]["config_sha256"]:
        raise ValueError("frozen Phase 02 engine config digest mismatch")
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise ValueError("curation freeze requires a clean committed code revision")
    env = environment_identity(root)
    # This check is offline and precedes every archive/truth request. A URI and
    # embedded constants alone do not establish authoritative I41 identity.
    observer_source_bytes, observer_source_evidence = load_i41_observatory_source(root)
    truth_client = TruthClient(
        root,
        deadline_seconds=config.raw["network"]["active_seconds"],
        timeout=config.raw["network"]["request_timeout_seconds"],
        max_bytes=config.raw["network"]["max_response_bytes"],
        max_requests=config.raw["network"]["max_requests"],
        attempts_per_request=config.raw["network"]["attempts_per_request"],
        initial_request_count=carryover["truth_requests_consumed"],
        initial_elapsed_seconds=carryover["truth_elapsed_seconds_consumed"],
        transport=truth_transport,
    )
    caps = {
        "pair_identities": {
            (
                pair["row_identity"][0],
                int(pair["row_identity"][1]),
                int(pair["row_identity"][2]),
                int(pair["row_identity"][3]),
                pair["row_identity"][4],
            )
            for pair in carryover["product_pairs"]
        },
        "max_unique_pairs": config.raw["acquisition"]["max_unique_pairs"],
        "transferred_bytes": carryover["product_bytes_consumed"],
        "transferred_bytes_this_run": 0,
        "product_cache_reused": [],
        "product_transfer_failures": [],
        "max_bytes": config.raw["acquisition"]["max_bytes"],
        "acquisition_started": started - carryover["acquisition_elapsed_seconds_consumed"],
        "active_seconds": config.raw["acquisition"]["active_seconds"],
        "product_cache": {},
        "all_rows": all_rows,
        "census_path": census_artifact["path"],
        "census_sha256": census_artifact["sha256"],
        "candidate_index": 0,
    }
    windows_evidence = []
    case_inventory = []
    truth_records = []
    prepared_count = 0
    stop_reason = None
    query_lookup = {digest: record for digest, record in metadata_records.items()}
    window_limit = min(len(windows), config.raw["selection"]["max_windows_prepared"])
    try:
        for candidate_index, window in enumerate(windows[:window_limit], start=1):
            caps["candidate_index"] = candidate_index
            window_started = time.monotonic()
            prepared = None
            wid = _window_id(window)
            record = {
                "window_id": wid,
                "candidate_index": candidate_index,
                "selected_identities": [_row_identity(r) for r in window],
                "product_identities": [[str(x) for x in observation_identity(r)] for r in window],
                "status": "pending",
                "cases": [],
                "object_results": [],
            }
            try:
                observation, prepared, quality = _prepare_window(
                    root,
                    window,
                    query_lookup,
                    phase00,
                    phase02,
                    offline=offline,
                    transport=archive_transport,
                    caps=caps,
                )
                prepared_count += 1
                record["status"] = "prepared"
                record["quality"] = {"wcs": quality, "exposure_count": len(prepared)}
                # Persist the accepted engine observation schema in an ignored root.
                obs_path = root / f"data/derived/phase03/observations/{wid}.json"
                atomic_json(obs_path, observation)
                starts, mids, ends = _truth_times(prepared)
                # Use the actual detector image footprint, plus the frozen 0.5 degree margin.
                coords = [
                    prepared[0].wcs.pixel_to_world_values(x, y)
                    for x, y in (
                        (0, 0),
                        (0, prepared[0].image.shape[0] - 1),
                        (prepared[0].image.shape[1] - 1, 0),
                        (prepared[0].image.shape[1] - 1, prepared[0].image.shape[0] - 1),
                    )
                ]
                center_ra, center_dec = prepared[0].wcs.pixel_to_world_values(
                    (prepared[0].image.shape[1] - 1) / 2, (prepared[0].image.shape[0] - 1) / 2
                )
                corner_sep = [
                    SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
                    .separation(SkyCoord(ra=center_ra * u.deg, dec=center_dec * u.deg))
                    .deg
                    for ra, dec in coords
                ]
                cone_radius = max(corner_sep) + 0.5
                if cone_radius > config.raw["selection"]["skybot_radius_deg"]:
                    raise ValueError("detector_footprint_exceeds_frozen_skybot_radius")
                median_epoch = mids[len(mids) // 2]
                path, sky_evidence = truth_client.get(
                    SKYBOT_URL,
                    skybot_params(median_epoch, float(center_ra), float(center_dec), cone_radius),
                )
                # The shared parser validates actual body bytes against the
                # endpoint-specific 200-empty, 200-nonempty, or 204-empty state.
                sky_body = None if path is None else path.read_bytes()
                sky_rows = parse_skybot_response(sky_body, sky_evidence.get("response_semantics"))
                sky_objects = sky_rows[
                    : config.raw["selection"]["max_numbered_asteroids_per_window"]
                ]
                record["observation_set"] = {
                    "path": obs_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(obs_path)[0],
                    "size_bytes": obs_path.stat().st_size,
                    "kind": "observation_set",
                    "media_type": "application/json",
                }
                record["skybot"] = {
                    "request": sky_evidence,
                    "response_semantics": sky_evidence.get("response_semantics"),
                    "numbered_asteroid_count": len(sky_rows),
                    "considered_numbers": [x["number"] for x in sky_objects],
                }

                def process_object(
                    asteroid: dict,
                    *,
                    _window=window,
                    _wid=wid,
                    _prepared=prepared,
                    _starts=starts,
                    _mids=mids,
                    _ends=ends,
                    _observation_set=record["observation_set"],
                    _sky_evidence=sky_evidence,
                ) -> dict:
                    request_evidence_start = len(truth_client.evidence)
                    try:
                        candidate, truth, truth_artifact, window_case = _curate_truth_object(
                            root,
                            _window,
                            _wid,
                            _prepared,
                            _starts,
                            _mids,
                            _ends,
                            asteroid,
                            truth_client,
                            config,
                            phase02,
                            truth_dir,
                            _observation_set,
                            _sky_evidence,
                            observer_source_bytes,
                            observer_source_evidence,
                        )
                    except Exception as error:
                        error.phase03_request_evidence = truth_client.evidence[
                            request_evidence_start:
                        ]
                        raise
                    return {
                        "candidate": candidate,
                        "truth": truth,
                        "truth_artifact": truth_artifact,
                        "window_case": window_case,
                        "request_evidence": truth_client.evidence[request_evidence_start:],
                    }

                curated_objects, object_results, object_stop_reason = _process_preordered_objects(
                    sky_objects, process_object
                )
                record["object_results"].extend(object_results)
                for item in curated_objects:
                    truth_records.append(
                        {"record": item["truth"], "artifact": item["truth_artifact"]}
                    )
                    record["cases"].append(item["window_case"])
                    case_inventory.append(item["candidate"])
                if object_stop_reason is not None:
                    stop_reason = object_stop_reason
                    record["status"] = "stopped_on_budget"
                    record["stop_reason"] = stop_reason
                if record["status"] == "prepared" and any(
                    item["status"] == "failed" for item in record["object_results"]
                ):
                    record["status"] = "prepared_with_truth_object_failures"
            except Exception as error:  # noqa: BLE001 - curation failures are preserved per window.
                record["status"] = (
                    "truth_failed_after_preparation" if record["status"] == "prepared" else "failed"
                )
                record["failure"] = {"type": type(error).__name__, "reason": str(error)[:500]}
                stop_reason = _truth_budget_stop_reason(error)
            if prepared is not None:
                window_trajectories = [
                    [
                        candidate["truth_exposures"][index]
                        for candidate in case_inventory
                        if candidate["window_id"] == wid
                    ]
                    for index in range(len(prepared))
                ]
                try:
                    record["crowding"] = _crowding(prepared, window_trajectories, config)
                except Exception as error:  # noqa: BLE001 - preserve the prepared window and block its stratum.
                    record["crowding_failure"] = {
                        "type": type(error).__name__,
                        "reason": str(error)[:500],
                    }
            record["elapsed_seconds"] = time.monotonic() - window_started
            windows_evidence.append(record)
            if (
                time.monotonic() - caps["acquisition_started"]
                >= config.raw["acquisition"]["active_seconds"]
            ):
                stop_reason = "phase03_acquisition_deadline"
            if time.monotonic() >= truth_client.deadline:
                stop_reason = "phase03_truth_deadline"
            if stop_reason is not None:
                for skipped_index, skipped_window in enumerate(
                    windows[candidate_index:window_limit], start=candidate_index + 1
                ):
                    skipped_id = _window_id(skipped_window)
                    windows_evidence.append(
                        {
                            "window_id": skipped_id,
                            "candidate_index": skipped_index,
                            "selected_identities": [_row_identity(row) for row in skipped_window],
                            "product_identities": [
                                [str(value) for value in observation_identity(row)]
                                for row in skipped_window
                            ],
                            "status": "not_processed_budget_exhausted",
                            "failure": {"reason": stop_reason},
                        }
                    )
                break
    finally:
        truth_client.close()

    # Every prepared window contributes once, including zero-object and
    # truth-failed windows. A missing statistic leaves the cut unavailable.
    window_crowding, crowd_cut, crowding_complete, prepared_window_count = _inventory_crowding_cut(
        windows_evidence
    )
    prepared_windows = [record for record in windows_evidence if "quality" in record]
    for case in case_inventory:
        window_fraction = window_crowding.get(case["window_id"])
        case["crowded"] = bool(
            crowd_cut is not None and window_fraction is not None and window_fraction >= crowd_cut
        )
        case["crowding_fraction_window"] = window_fraction
        case["eligibility"]["crowding_window_fraction"] = window_fraction
        case["strata"] = list(assign_strata(case)) if not case["eligibility"]["reasons"] else []
        case["eligibility"]["crowding_upper_quartile_cut"] = crowd_cut
        case["eligibility"]["crowding_inventory_window_count"] = prepared_window_count
        if not crowding_complete:
            case["eligibility"]["stratification_eligible"] = False
            case["strata"] = []
            case["eligibility"]["stratification_unavailable_reason"] = (
                "prepared_window_crowding_statistic_missing"
            )

        truth_record = case["truth_record"]
        truth_record["eligibility"] = case["eligibility"]
        truth_record["strata"] = case["strata"]
        sealed_truth = seal_record(
            {key: value for key, value in truth_record.items() if key != "record_id"}
        )
        case["truth_record"] = sealed_truth
        truth_path = root / case["truth_artifact"]["path"]
        atomic_json(truth_path, sealed_truth)
        case["truth_artifact"]["sha256"] = sha256_file(truth_path)[0]
        case["truth_artifact"]["size_bytes"] = truth_path.stat().st_size
        for truth_entry in truth_records:
            if (
                truth_entry["record"]["case_id"] == case["case_id"]
                and truth_entry["record"]["window_id"] == case["window_id"]
                and truth_entry["record"]["object_number"] == case["object_number"]
            ):
                truth_entry["record"] = sealed_truth
                truth_entry["artifact"] = case["truth_artifact"]
        for window_record in windows_evidence:
            if window_record.get("window_id") == case["window_id"]:
                for window_case in window_record.get("cases", []):
                    if (
                        window_case.get("case_id") == case["case_id"]
                        and window_case.get("object_number") == case["object_number"]
                    ):
                        window_case.update(
                            {
                                "eligibility": case["eligibility"],
                                "strata": case["strata"],
                                "truth_artifact": case["truth_artifact"],
                            }
                        )

    eligible_cases = [c for c in case_inventory if c["strata"]]
    inventory_complete = (
        stop_reason is None
        and len(windows_evidence) == window_limit
        and not any(
            record.get("status") == "not_processed_budget_exhausted" for record in windows_evidence
        )
    )
    selected = select_stratified(
        eligible_cases if inventory_complete else [],
        target_cases=config.raw["selection"]["max_cases"],
    )
    unique_objects = {c["object_number"] for c in selected["cases"]}
    unique_windows = {c["window_id"] for c in selected["cases"]}
    populated = {s for c in selected["cases"] for s in c["strata"]}
    mins = config.raw["selection"]
    minimums_met = (
        inventory_complete
        and len(selected["cases"]) >= mins["minimum_cases"]
        and len(unique_objects) >= mins["minimum_objects"]
        and len(unique_windows) >= mins["minimum_windows"]
        and len(populated) >= mins["minimum_strata"]
        and any("bright_clean" in c["strata"] for c in selected["cases"])
    )
    bundle_root = root / "runs/phase03/blind-bundles"
    bundle_root.mkdir(parents=True, exist_ok=True)
    for case in selected["cases"] if minimums_met else []:
        directory = bundle_root / case["case_id"]
        config_path = root / config.raw["engine"]["config_path"]
        bundle = export_bundle(
            root,
            directory,
            json.loads((root / case["observation_set"]["path"]).read_text()),
            config_path,
            engine_head=source["git_head"],
            engine_plan_sha256=phase02.values["plan"]["sha256"],
            case_id=case["case_id"],
        )
        bundle_path = directory / "bundle.json"
        atomic_json(bundle_path, bundle)
        case["bundle"] = {
            "path": bundle_path.relative_to(root).as_posix(),
            "sha256": sha256_file(bundle_path)[0],
            "size_bytes": bundle_path.stat().st_size,
            "kind": "blind_bundle",
            "media_type": "application/json",
        }
    truth_hash = canonical_sha256(sorted(item["artifact"]["sha256"] for item in truth_records))
    input_hash = canonical_sha256(
        sorted(c["bundle"]["sha256"] for c in selected["cases"] if c.get("bundle"))
    )
    plan_digest = config.raw["plan"]["sha256"]
    freeze = (
        seal_record(
            {
                "schema_name": "benchmark_freeze",
                "schema_version": 1,
                "status": "success" if minimums_met else "incomplete",
                "created_at_utc": _utc(),
                "plan_id": "phase-03",
                "plan_sha256": plan_digest,
                "code_head": source["git_head"],
                "code_dirty": source["git_dirty"],
                "source_inventory": source["source_inventory"],
                "environment": env,
                "config_sha256": config.sha256,
                "engine_config_sha256": phase02.source_sha256,
                "cases": [
                    {
                        "case_id": c["case_id"],
                        "window_id": c["window_id"],
                        "bundle": c.get("bundle"),
                        "truth": c["truth_artifact"],
                        "object_number": c["object_number"],
                        "strata": c["strata"],
                    }
                    for c in selected["cases"]
                ],
                "truth_sha256": truth_hash,
                "input_sha256": input_hash,
                "minimums_met": minimums_met,
                "selection_counts": {
                    "cases": len(selected["cases"]),
                    "objects": len(unique_objects),
                    "windows": len(unique_windows),
                    "strata": sorted(populated),
                    "stratum_counts": selected["stratum_counts"],
                    "eligible_candidates": len(eligible_cases),
                },
            }
        )
        if minimums_met
        else None
    )
    inventory = seal_record(
        {
            "schema_name": "benchmark_inventory",
            "schema_version": 1,
            "plan_id": "phase-03",
            "plan_sha256": plan_digest,
            "created_at_utc": _utc(),
            "status": "success" if minimums_met else "incomplete",
            "census": census_artifact,
            "selection_policy": {
                "max_groups": 24,
                "windows_per_group": 3,
                "max_prepared_windows": 12,
                "numbered_asteroids_per_window": 20,
                "selected_cases": [c["case_id"] for c in selected["cases"]],
                "crowding_upper_quartile_cut": crowd_cut,
                "crowding_statistic_window_ids": [
                    record["window_id"] for record in prepared_windows
                ],
                "crowding_statistic_window_count": prepared_window_count,
                "crowding_statistic_complete": crowding_complete,
                "candidate_inventory_complete": inventory_complete,
                "candidate_inventory_stop_reason": stop_reason,
                "detection_results_consulted": False,
                "known_object_predictions_used_for_candidate_formation": False,
            },
            "groups_examined": min(
                24, len({(r["field"], r["ccdid"], r["qid"], r["filtercode"]) for r in all_rows})
            ),
            "windows": windows_evidence,
            "truth_requests": truth_client.evidence,
            "budget_carryover": {
                "artifact": carryover_artifact,
                "truth_requests_consumed": carryover["truth_requests_consumed"],
                "truth_requests_lower_bound": carryover.get("truth_requests_lower_bound"),
                "truth_requests_exact": carryover.get("truth_requests_exact", True),
                "truth_request_accounting": carryover.get("truth_request_accounting"),
                "truth_elapsed_seconds_consumed": carryover["truth_elapsed_seconds_consumed"],
                "elapsed_charge_is_upper_bound": carryover.get(
                    "elapsed_charge_is_upper_bound", False
                ),
                "acquisition_elapsed_seconds_consumed": carryover[
                    "acquisition_elapsed_seconds_consumed"
                ],
                "unique_product_pairs_consumed": carryover["unique_product_pairs_consumed"],
                "product_bytes_consumed": carryover["product_bytes_consumed"],
                "product_pairs": carryover["product_pairs"],
                "previous_cache_reused_products": carryover["previous_cache_reused_products"],
                "truth_response_blobs": carryover["truth_response_blobs"],
                "limitations": carryover["limitations"],
            },
            "exclusions": [
                {
                    "ordered_exposure_identities": [list(x) for x in PHASE02_ENGINEERING_WINDOW],
                    "reason": "exact_accepted_phase02_engineering_window_excluded; overlapping_nonidentical_windows_remain_eligible",
                }
            ],
            "resource_summary": {
                "candidate_windows_seen": len(windows_evidence),
                "prepared_windows": prepared_count,
                "truth_requests_cap_charged_upper_bound": truth_client.request_count,
                "truth_network_requests_this_execution": (
                    truth_client.request_count - carryover["truth_requests_consumed"]
                ),
                "truth_elapsed_seconds_cap_charged_upper_bound": time.monotonic()
                - truth_client.started_at,
                "product_pairs": len(caps["pair_identities"]),
                "product_cache_reused": caps["product_cache_reused"],
                "product_transfer_failures": caps["product_transfer_failures"],
                "candidate_inventory_complete": inventory_complete,
                "candidate_inventory_stop_reason": stop_reason,
                "product_bytes": caps["transferred_bytes"],
                "product_bytes_transferred_this_execution": caps["transferred_bytes_this_run"],
                "acquisition_elapsed_seconds_cap_charged_upper_bound": time.monotonic()
                - caps["acquisition_started"],
            },
        }
    )
    validate_record(inventory, "benchmark_inventory")
    inventory_path = vault / "inventory.json"
    atomic_json(inventory_path, inventory)
    if freeze is not None:
        atomic_json(vault / "freeze.json", freeze)
    else:
        atomic_json(
            vault / "freeze-incomplete.json",
            {
                "status": "incomplete",
                "minimums_met": False,
                "selection_counts": {
                    "cases": len(selected["cases"]),
                    "objects": len(unique_objects),
                    "windows": len(unique_windows),
                    "strata": sorted(populated),
                },
            },
        )
    return {
        "inventory": {
            "path": inventory_path.relative_to(root).as_posix(),
            "sha256": sha256_file(inventory_path)[0],
            "size_bytes": inventory_path.stat().st_size,
        },
        "freeze": None
        if freeze is None
        else {
            "path": (vault / "freeze.json").relative_to(root).as_posix(),
            "sha256": sha256_file(vault / "freeze.json")[0],
            "size_bytes": (vault / "freeze.json").stat().st_size,
        },
        "minimums_met": minimums_met,
        "selected_cases": len(selected["cases"]),
        "selected_objects": len(unique_objects),
        "selected_windows": len(unique_windows),
        "strata": sorted(populated),
        "truth_requests_cap_charged_upper_bound": truth_client.request_count,
        "truth_network_requests_this_execution": (
            truth_client.request_count - carryover["truth_requests_consumed"]
        ),
        "prepared_windows": prepared_count,
    }
