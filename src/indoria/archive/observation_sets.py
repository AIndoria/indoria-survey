"""Bounded, metadata-only deterministic ZTF observation-set census."""

from __future__ import annotations

import heapq
import itertools
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from time import monotonic

from astropy.time import Time

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure
from indoria.config import digest_json
from indoria.experiments.provenance import source_identity
from indoria.experiments.schemas import seal_record
from indoria.images.preparation import PreparedExposure, prepare_exposure
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json

WINDOW_CAP = 3
PAIR_CAP = 24
BYTE_CAP = 6 * 1024**3
ACTIVE_SECONDS_CAP = 3 * 3600
_RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}
_RETRYABLE_ERRORS = {
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "RemoteProtocolError",
    "ReadError",
    "WriteError",
    "HTTPStatusError",
    "TimeoutError",
}
RETAINED_CENSUS_PLAN_SHA256 = "1ac5a2dbeed7f6b2fdd169b186c943fa1bb7d4679cad216c187e806e2aa0028a"
NETWORK = {
    "user_agent": "indoria-survey/0.1.0 (Phase02; public-archive-client)",
    "attempts": 3,
    "interval_seconds": 1.0,
    "query_timeout_seconds": 60,
    "product_timeout_seconds": 180,
    "max_query_bytes": 2 * 1024**2,
    "max_product_bytes": 128 * 1024**2,
    "metadata_ttl_seconds": 86_400,
}
IRSA_ROW_FIELDS = (
    "in_row_id",
    "in_ra",
    "in_dec",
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
    "ra",
    "dec",
)


def retryable_terminal_request(evidence: dict) -> bool:
    """Whether ArchiveClient exhausted retries solely on retryable failures."""
    attempts = evidence.get("attempts", [])
    return (
        bool(attempts)
        and str(evidence.get("error", "")).startswith("archive_request_failed:")
        and all(
            item.get("status") in _RETRYABLE_STATUSES
            or (item.get("status") is None and item.get("error") in _RETRYABLE_ERRORS)
            for item in attempts
        )
    )


def inherited_remote_failures(window: list[dict], unavailable: dict) -> list[dict]:
    """Return product failures this ordered window inherits from the current run."""
    inherited = []
    for row in window:
        exposure = ScienceExposure(row)
        for product_kind in ("science", "mask"):
            product_url = exposure.product_url_for(product_kind)
            prior = unavailable.get(product_url)
            if prior is not None:
                inherited.append(
                    {
                        "identity": list(observation_identity(row)),
                        "product_kind": product_kind,
                        "product_url": product_url,
                        "failure": prior,
                    }
                )
    return inherited


def observation_identity(row: dict[str, str]) -> tuple[str, int, int, int, str]:
    return (
        row["filefracday"],
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        row["filtercode"],
    )


def _night(row: dict[str, str]) -> str:
    t = Time(float(row["obsjd"]), format="jd", scale="utc").to_datetime(timezone=UTC)
    return t.date().isoformat()


def ordered_windows(
    rows: list[dict[str, str]], *, limit: int | None = None
) -> list[list[dict[str, str]]]:
    iterator = iter_ordered_windows(rows)
    return list(itertools.islice(iterator, limit)) if limit is not None else list(iterator)


def iter_ordered_windows(rows: list[dict[str, str]]):
    """Yield qualifying subsequences in the frozen total order without materializing all."""
    groups: dict[tuple, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(
            (int(row["field"]), int(row["ccdid"]), int(row["qid"]), row["filtercode"], _night(row)),
            [],
        ).append(row)
    for group in groups.values():
        group.sort(key=lambda r: (float(r["obsjd"]), _product_identity(r)))

    def minutes_between(left: dict, right: dict) -> float:
        first = Time(float(left["obsjd"]), format="jd", scale="utc")
        second = Time(float(right["obsjd"]), format="jd", scale="utc")
        return float((second - first).to_value("min"))

    def group_candidates(group: list[dict[str, str]], count: int):
        def extend(chosen: tuple[int, ...], start: int):
            remaining = count - len(chosen)
            if remaining == 0:
                window = [group[index] for index in chosen]
                span = minutes_between(window[0], window[-1])
                if 20.0 <= span <= 120.0:
                    yield window
                return
            if len(group) - start < remaining:
                return
            last_start = len(group) - remaining
            for index in range(start, last_start + 1):
                if chosen:
                    gap = minutes_between(group[chosen[-1]], group[index])
                    span = minutes_between(group[chosen[0]], group[index])
                    if gap < 2.0:
                        continue
                    if gap > 40.0 or span > 120.0:
                        break
                yield from extend((*chosen, index), index + 1)

        yield from extend((), 0)

    def candidate_key(window: list[dict[str, str]]) -> tuple:
        group_key = (
            int(window[0]["field"]),
            int(window[0]["ccdid"]),
            int(window[0]["qid"]),
            window[0]["filtercode"],
            _night(window[0]),
        )
        sequence_key = tuple((float(row["obsjd"]), _product_identity(row)) for row in window)
        return float(window[0]["obsjd"]), sequence_key, group_key

    for member_count in (6, 5, 7, 8, 4):
        heap = []
        for group_key in sorted(groups):
            group = groups[group_key]
            if len(group) < member_count:
                continue
            candidates = iter(group_candidates(group, member_count))
            first = next(candidates, None)
            if first is not None:
                heapq.heappush(heap, (candidate_key(first), group_key, first, candidates))
        while heap:
            _, group_key, window, candidates = heapq.heappop(heap)
            yield window
            next_window = next(candidates, None)
            if next_window is not None:
                heapq.heappush(
                    heap, (candidate_key(next_window), group_key, next_window, candidates)
                )


def _product_identity(row: dict[str, str]) -> tuple:
    return (
        row["filefracday"],
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        row["filtercode"],
        row["pid"],
    )


def _observation_product_record(artifact: dict) -> dict:
    record = dict(artifact)
    record["path"] = record.pop("relative_path")
    return record


async def _acquire(
    config, root: Path, run_dir: Path, transport=None, *, offline: bool = False
) -> dict:
    return await _acquire_retained(config, root, run_dir, transport=transport, offline=offline)


async def _acquire_retained(
    config, root: Path, run_dir: Path, transport=None, *, offline=False
) -> dict:
    """Acquire from the already-retained amended census; never issue metadata requests."""
    import json

    from indoria.provenance.hashing import sha256_file

    census_path = root / "runs/phase02/acquisition/amended-census.json"
    if (
        not census_path.is_file()
        or sha256_file(census_path)[0]
        != "24e528655e6742eb72c5c3a0bdc56c2c43eb8f38198c6d0e5a4d225f47744978"
    ):
        raise ValueError("retained amended census missing or digest mismatch")
    census = json.loads(census_path.read_text("utf-8"))
    if (
        census.get("plan_id") != "phase-02"
        or census.get("plan_sha256") != RETAINED_CENSUS_PLAN_SHA256
        or census.get("failures")
    ):
        raise ValueError("retained census plan identity or completeness mismatch")
    if any(q.get("evidence", {}).get("status") != 200 for q in census.get("queries", [])):
        raise ValueError("retained census contains unsuccessful metadata request")

    run_dir.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    client = ArchiveClient(
        root,
        config.path_values["raw"],
        config.path_values["cache"],
        user_agent=NETWORK["user_agent"],
        attempts=NETWORK["attempts"],
        interval=NETWORK["interval_seconds"],
        timeout=NETWORK["product_timeout_seconds"],
        max_bytes=NETWORK["max_product_bytes"],
        transport=transport,
    )
    query_by_key = {}
    for query in census["queries"]:
        artifact = query["artifact"]
        path = (root / artifact["path"]).resolve()
        path.relative_to(root)
        digest, size = sha256_file(path)
        if digest != artifact["sha256"] or size != artifact["size_bytes"]:
            raise ValueError("retained metadata artifact integrity mismatch")
        record = artifact_record(
            path,
            root,
            kind="metadata_csv",
            media_type="text/csv",
            source_service="irsa_ztf",
            request_url=query["evidence"]["request_url"],
            request_params=query["params"],
            retrieved_at_utc=query["evidence"]["retrieved_at_utc"],
            request_evidence=query["evidence"],
        )
        query_by_key[digest] = record

    def metadata_query(row):
        row_time = Time(float(row["obsjd"]), format="jd", scale="utc").to_datetime(timezone=UTC)
        center = int(row["center_index"])
        for query in census["queries"]:
            start = datetime.fromisoformat(query["start_utc"])
            end = datetime.fromisoformat(query["end_utc"])
            if int(query["center_index"]) == center and start <= row_time < end:
                digest = query["artifact"]["sha256"]
                return digest, query_by_key[digest]
        raise ValueError("retained metadata row has no originating query")

    rows = {}
    row_query = {}
    for row in census["rows"]:
        identity = observation_identity(row)
        selected_row = {key: row[key] for key in IRSA_ROW_FIELDS}
        prior = rows.get(identity)
        if prior is not None and prior != selected_row:
            raise ValueError("conflicting retained duplicate identity")
        rows[identity] = selected_row
        row_query[identity] = metadata_query(row)[0]
    candidates = iter_ordered_windows(list(rows.values()))
    candidate_attempts_path = run_dir / "candidate-attempts.jsonl"
    evidence = {
        "status": "preparing_retained_candidates",
        "source_census_sha256": sha256_file(census_path)[0],
        "metadata_query_count": 0,
        "retained_row_count": len(rows),
        "candidate_attempts_path": candidate_attempts_path.relative_to(root).as_posix(),
        "candidate_windows_seen": 0,
        "full_preparation_attempts": 0,
        "inherited_failure_rejections": 0,
        "inherited_remote_failure_rejections": 0,
        "remote_unavailable_products": [],
        "product_pairs": 0,
        "product_bytes": 0,
        "selected": None,
        "elapsed_seconds": 0.0,
    }
    query_digests = sorted({row_query[observation_identity(row)] for row in census["rows"]})
    query_artifacts = [query_by_key[d] for d in query_digests]
    preparation_config_sha = digest_json(
        {"preparation": config.values["preparation"], "timestamp_policy": "v2"}
    )
    exposure_cache = {}
    remote_unavailable = {}
    unique_pairs = set()
    full_attempts = 0
    candidates_exhausted = True

    def cache_key(row):
        return (
            observation_identity(row),
            digest_json(row),
            preparation_config_sha,
        )

    def verify_cached_products(entry):
        for artifact in entry.get("products", []):
            path = (root / artifact["path"]).resolve()
            path.relative_to(root)
            digest, size = sha256_file(path)
            if digest != artifact["sha256"] or size != artifact["size_bytes"]:
                raise ValueError("cached exposure preparation artifact integrity mismatch")

    def skipped_rows(window):
        chosen_ids = {observation_identity(row) for row in window}
        group_key = (
            int(window[0]["field"]),
            int(window[0]["ccdid"]),
            int(window[0]["qid"]),
            window[0]["filtercode"],
            _night(window[0]),
        )
        lo, hi = float(window[0]["obsjd"]), float(window[-1]["obsjd"])
        return [
            {"identity": list(observation_identity(row)), "obsjd": row["obsjd"], "pid": row["pid"]}
            for row in rows.values()
            if (
                int(row["field"]),
                int(row["ccdid"]),
                int(row["qid"]),
                row["filtercode"],
                _night(row),
            )
            == group_key
            and lo <= float(row["obsjd"]) <= hi
            and observation_identity(row) not in chosen_ids
        ]

    def append_attempt(handle, record):
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False))
        handle.write("\n")
        handle.flush()

    with candidate_attempts_path.open("w", encoding="utf-8", newline="\n") as attempts_file:
        for candidate_index, window in enumerate(candidates, start=1):
            if monotonic() - started >= ACTIVE_SECONDS_CAP:
                evidence["status"] = "active_resource_cap"
                candidates_exhausted = False
                break
            evidence["candidate_windows_seen"] = candidate_index
            attempt = {
                "candidate_index": candidate_index,
                "member_count": len(window),
                "selected_identities": [list(observation_identity(row)) for row in window],
                "skipped_intervening": skipped_rows(window),
                "preparation_config_sha256": preparation_config_sha,
            }
            unavailable = inherited_remote_failures(window, remote_unavailable)
            if unavailable:
                attempt.update(
                    {
                        "rejection": "inherited_remote_unavailable",
                        "inherited_remote_failures": unavailable,
                        "counted_full_preparation_attempt": False,
                    }
                )
                evidence["inherited_remote_failure_rejections"] += 1
                append_attempt(attempts_file, attempt)
                continue
            inherited = []
            for row in window:
                cached = exposure_cache.get(cache_key(row))
                if cached is not None and cached["status"] == "failed":
                    try:
                        verify_cached_products(cached)
                    except (OSError, ValueError) as exc:
                        attempt.update(
                            {
                                "rejection": "cached_artifact_integrity_failure",
                                "rejection_detail": str(exc)[:500],
                                "inherited_failures": [
                                    {
                                        "identity": list(observation_identity(row)),
                                        "failure": cached["failure"],
                                    }
                                ],
                                "counted_full_preparation_attempt": False,
                            }
                        )
                        append_attempt(attempts_file, attempt)
                        evidence["status"] = "integrity_failure"
                        candidates_exhausted = False
                        break
                    inherited.append(
                        {
                            "identity": list(observation_identity(row)),
                            "failure": cached["failure"],
                            "product_sha256": [x["sha256"] for x in cached["products"]],
                        }
                    )
            if inherited:
                attempt.update(
                    {
                        "rejection": "inherited_exposure_local_failure",
                        "inherited_failures": inherited,
                        "counted_full_preparation_attempt": False,
                    }
                )
                evidence["inherited_failure_rejections"] += 1
                append_attempt(attempts_file, attempt)
                continue
            if evidence["status"] == "integrity_failure":
                break
            if full_attempts >= WINDOW_CAP:
                evidence["status"] = "candidate_window_cap_exhausted"
                candidates_exhausted = False
                attempt.update(
                    {
                        "rejection": "candidate_window_attempt_cap",
                        "counted_full_preparation_attempt": False,
                        "full_preparation_attempts_used": full_attempts,
                    }
                )
                append_attempt(attempts_file, attempt)
                break
            prepared, exposure_records = [], []
            try:
                acquired = []
                for row in window:
                    if monotonic() - started >= ACTIVE_SECONDS_CAP:
                        raise RuntimeError("active_resource_cap")
                    key = cache_key(row)
                    cached = exposure_cache.get(key)
                    if cached is not None:
                        verify_cached_products(cached)
                        if cached["status"] == "success":
                            acquired.append({"row": row, "key": key, "cached": cached})
                            attempt.setdefault("exposure_cache_hits", []).append(
                                list(observation_identity(row))
                            )
                            continue
                    exposure = ScienceExposure(row)
                    pair_key = (
                        observation_identity(row),
                        exposure.product_url_for("science"),
                        exposure.product_url_for("mask"),
                    )
                    if pair_key not in unique_pairs and len(unique_pairs) >= PAIR_CAP:
                        raise RuntimeError("product_pair_cap")
                    products = []
                    for product_kind in ("science", "mask"):
                        remaining = BYTE_CAP - evidence["product_bytes"]
                        if remaining <= 0:
                            raise RuntimeError("product_byte_cap")
                        product_url = exposure.product_url_for(product_kind)
                        try:
                            path, digest, size = await client.get(
                                product_url,
                                media_type="application/fits",
                                kind="science_full" if product_kind == "science" else "mask_full",
                                max_bytes=min(NETWORK["max_product_bytes"], remaining),
                                offline=offline,
                            )
                        except Exception as exc:
                            request_evidence = client.last_evidence.copy()
                            attempt["product_acquisition_failure"] = {
                                "product_identity": list(observation_identity(row)),
                                "product_kind": product_kind,
                                "product_url": product_url,
                                "request_evidence": request_evidence,
                            }
                            if retryable_terminal_request(request_evidence):
                                failure = {
                                    "code": "remote_unavailable",
                                    "product_identity": list(observation_identity(row)),
                                    "product_kind": product_kind,
                                    "product_url": product_url,
                                    "request_evidence": request_evidence,
                                }
                                remote_unavailable[product_url] = failure
                                evidence["remote_unavailable_products"].append(failure)
                                attempt["remote_unavailable_product"] = failure
                                raise RuntimeError("remote_product_unavailable") from exc
                            raise
                        if not client.last_evidence.get("cache_hit"):
                            evidence["product_bytes"] += size
                        products.append(
                            {
                                "path_obj": path,
                                "sha256": digest,
                                "size_bytes": size,
                                "evidence": client.last_evidence.copy(),
                                "kind": product_kind,
                            }
                        )
                    if pair_key not in unique_pairs:
                        unique_pairs.add(pair_key)
                        evidence["product_pairs"] = len(unique_pairs)
                    qsha = row_query[observation_identity(row)]
                    product_records = [
                        artifact_record(
                            product["path_obj"],
                            root,
                            kind="science_full" if product["kind"] == "science" else "mask_full",
                            media_type="application/fits",
                            source_service="irsa_ztf",
                            request_url=exposure.product_url_for(product["kind"]),
                            request_params=None,
                            retrieved_at_utc=product["evidence"]["retrieved_at_utc"],
                            request_evidence=product["evidence"],
                            selected_row=row,
                            parent_ids=["sha256:" + qsha],
                        )
                        for product in products
                    ]
                    acquired.append(
                        {
                            "row": row,
                            "key": key,
                            "exposure": exposure,
                            "products": products,
                            "product_records": product_records,
                            "query_sha256": qsha,
                        }
                    )

                # A candidate consumes a preparation-window attempt only after
                # every science/mask pair is available and preparation begins.
                full_attempts += 1
                evidence["full_preparation_attempts"] = full_attempts
                attempt["full_preparation_attempt_number"] = full_attempts
                attempt["counted_full_preparation_attempt"] = True
                for entry in acquired:
                    row, key = entry["row"], entry["key"]
                    cached = entry.get("cached")
                    if cached is not None:
                        prepared.append(cached["prepared"])
                        exposure_records.append(cached["record"])
                        continue
                    products = entry["products"]
                    product_records = entry["product_records"]
                    qsha = entry["query_sha256"]
                    try:
                        item = prepare_exposure(
                            products[0]["path_obj"],
                            products[1]["path_obj"],
                            row,
                            exposure_id=":".join(map(str, observation_identity(row))),
                        )
                    except (OSError, ValueError) as exc:
                        exposure_cache[key] = {
                            "status": "failed",
                            "failure": {
                                "code": getattr(exc, "code", type(exc).__name__),
                                "detail": str(exc)[:500],
                                "timestamp_evidence": getattr(exc, "evidence", None),
                            },
                            "products": [
                                {
                                    "path": product_record["relative_path"],
                                    "sha256": product_record["sha256"],
                                    "size_bytes": product_record["size_bytes"],
                                }
                                for product_record in product_records
                            ],
                        }
                        raise RuntimeError("exposure_local_failure") from exc
                    exposure_record = {
                        "exposure_id": item.exposure_id,
                        "row": row,
                        "query_artifact_sha256": qsha,
                        "science": _observation_product_record(product_records[0]),
                        "mask": _observation_product_record(product_records[1]),
                        "inspection": item.inspection,
                        "mask_evidence": item.mask_evidence,
                        "quality": item.quality,
                        "start_utc": item.start_utc,
                        "start_tai_mjd": item.start_tai_mjd,
                        "midpoint_tai_mjd": item.midpoint_tai_mjd,
                        "exposure_seconds": item.exposure_seconds,
                        "seeing_fwhm_px": item.seeing_fwhm_px,
                    }
                    exposure_cache[key] = {
                        "status": "success",
                        "prepared": item,
                        "record": exposure_record,
                        "products": [
                            {
                                "path": product["path_obj"].resolve().relative_to(root).as_posix(),
                                "sha256": product["sha256"],
                                "size_bytes": product["size_bytes"],
                            }
                            for product in products
                        ],
                    }
                    prepared.append(item)
                    exposure_records.append(exposure_record)
                quality = _validate_window(prepared)
            except Exception as exc:  # noqa: BLE001 - candidate failures remain evidence.
                cause = getattr(exc, "__cause__", None)
                if isinstance(exc, RuntimeError) and str(exc) == "exposure_local_failure" and cause:
                    reason = getattr(cause, "code", type(cause).__name__)
                    detail = str(cause)[:500]
                else:
                    reason = getattr(
                        exc,
                        "code",
                        str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
                    )
                    detail = str(exc)[:500]
                attempt["rejection"] = reason
                attempt["rejection_detail"] = detail
                attempt["timestamp_evidence"] = getattr(cause, "evidence", None)
                attempt["request_evidence"] = client.last_evidence.copy()
                append_attempt(attempts_file, attempt)
                if "cached exposure preparation artifact integrity mismatch" in detail:
                    evidence["status"] = "integrity_failure"
                    candidates_exhausted = False
                    break
                if "cap" in reason or reason == "active_resource_cap":
                    evidence["status"] = "cap_limited"
                    candidates_exhausted = False
                    break
                continue
            observation_set = seal_record(
                {
                    "schema_name": "observation_set",
                    "schema_version": 1,
                    "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "status": "success",
                    "parents": [{"role": "query_metadata", "sha256": q} for q in query_digests],
                    "plan_id": "phase-02",
                    "plan_sha256": config.values["plan"]["sha256"],
                    "code_head": source_identity(root)["git_head"],
                    "code_dirty": source_identity(root)["git_dirty"],
                    "source_inventory": source_identity(root)["source_inventory"],
                    "config_sha256": config.normalized_sha256,
                    "original_config": {
                        "path": config.source_path.relative_to(root).as_posix(),
                        "sha256": config.source_sha256,
                        "size_bytes": config.source_path.stat().st_size,
                        "media_type": "application/toml",
                        "kind": "config",
                    },
                    "selection_config_sha256": digest_json(
                        {
                            "algorithm": "retained_temporal_subsequence_v1",
                            "priority": [6, 5, 7, 8, 4],
                            "candidate_window_attempt_cap": WINDOW_CAP,
                            "exposure_local_cache": "immutable_product_hashes_and_config_v1",
                        }
                    ),
                    "temporal_selection": {
                        "method": "retained_metadata_temporal_subsequence_v1",
                        "candidate_index": candidate_index,
                        "member_count": len(window),
                        "selected_identities": [
                            [str(value) for value in observation_identity(row)] for row in window
                        ],
                        "skipped_intervening": skipped_rows(window),
                        "source_census_path": census_path.relative_to(root).as_posix(),
                        "source_census_sha256": evidence["source_census_sha256"],
                    },
                    "set_quality": quality,
                    "exposures": exposure_records,
                    "query_artifacts": query_artifacts,
                }
            )
            atomic_json(run_dir / "observation-set.json", observation_set)
            attempt["accepted"] = True
            append_attempt(attempts_file, attempt)
            evidence["selected"] = {
                "path": (run_dir / "observation-set.json").relative_to(root).as_posix(),
                "record_id": observation_set["record_id"],
                "exposure_ids": [item["exposure_id"] for item in observation_set["exposures"]],
            }
            evidence["status"] = "success"
            candidates_exhausted = False
            break
    if evidence["selected"] is None and evidence["status"] == "preparing_retained_candidates":
        evidence["status"] = (
            "retained_candidates_exhausted" if candidates_exhausted else "cap_limited"
        )
    if candidate_attempts_path.is_file():
        digest, size = sha256_file(candidate_attempts_path)
        evidence["candidate_attempts_artifact"] = {
            "sha256": digest,
            "size_bytes": size,
            "path": candidate_attempts_path.relative_to(root).as_posix(),
            "kind": "candidate_window_evidence",
        }
    evidence["elapsed_seconds"] = monotonic() - started
    atomic_json(run_dir / "census.json", evidence)
    return evidence


def _validate_window(exposures: list[PreparedExposure]) -> dict:
    if not 4 <= len(exposures) <= 8:
        raise ValueError("window_member_count")
    times = [e.midpoint_tai_mjd for e in exposures]
    gaps = [(b - a) * 1440 for a, b in pairwise(times)]
    if not 20 <= (times[-1] - times[0]) * 1440 <= 120 or not all(2 <= x <= 40 for x in gaps):
        raise ValueError("window_cadence")
    from indoria.experiments.workflow import _crop_set, _registration
    from indoria.motion.extract import extract_candidates

    cropped, transforms = _crop_set(exposures, 1024)
    frames = []
    for exposure in cropped:
        frames.append(
            extract_candidates(
                exposure.image,
                exposure.mask,
                exposure.wcs,
                exposure_id=exposure.exposure_id,
                time_tai_mjd=exposure.midpoint_tai_mjd,
                seeing_fwhm_px=exposure.seeing_fwhm_px,
                registration_scatter_arcsec=0.2,
                exposure_seconds=exposure.exposure_seconds,
                time_source=exposure.quality["source_time_keyword"],
            )
        )
    scatter, registration = _registration(frames[0], frames[1:], cropped[0].image.shape)
    return {
        "roi_transforms": transforms,
        "registration_scatter_arcsec": scatter,
        "registration": registration,
    }
