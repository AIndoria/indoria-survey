"""Bounded, metadata-only deterministic ZTF observation-set census."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from time import monotonic

from astropy.time import Time

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import SEARCH, QuerySpec, ScienceExposure, parse_csv, query_params
from indoria.config import digest_json
from indoria.experiments.provenance import source_identity
from indoria.experiments.schemas import seal_record
from indoria.images.preparation import PreparedExposure, prepare_exposure
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json

STAGES = (
    {
        "centers": ((292.9311, 12.7500), (297.1269, 19.9500), (291.4160, 34.3500)),
        "start": "2018-08-03T00:00:00+00:00",
    },
    {
        "centers": ((296.6518, 41.5500), (305.2686, 41.5500), (292.0910, 55.9500)),
        "start": "2018-11-15T00:00:00+00:00",
    },
)
CHUNK_DAYS = 7
QUERY_CAP = 18
WINDOW_CAP = 3
PAIR_CAP = 24
BYTE_CAP = 6 * 1024**3
ACTIVE_SECONDS_CAP = 3 * 3600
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


def ordered_windows(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    groups: dict[tuple, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(
            (int(row["field"]), int(row["ccdid"]), int(row["qid"]), row["filtercode"], _night(row)),
            [],
        ).append(row)
    result = []
    for group in groups.values():
        group.sort(key=lambda r: (float(r["obsjd"]), observation_identity(r)))
        for n in range(4, min(8, len(group)) + 1):
            for start in range(len(group) - n + 1):
                window = group[start : start + n]
                times_min = [float(r["obsjd"]) * 1440 for r in window]
                gaps = [b - a for a, b in pairwise(times_min)]
                span = times_min[-1] - times_min[0]
                if 20 <= span <= 120 and all(2 <= gap <= 40 for gap in gaps):
                    result.append(window)
    result.sort(
        key=lambda w: (
            float(w[0]["obsjd"]),
            tuple(observation_identity(row) for row in w),
            -len(w),
        )
    )
    return result


def _query_spec(ra: float, dec: float, start: datetime, end: datetime) -> QuerySpec:
    return QuerySpec(ra, dec, start, end, filtercode="zr")


async def _acquire(
    config, root: Path, run_dir: Path, transport=None, *, offline: bool = False
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    client = ArchiveClient(
        root,
        config.raw,
        config.cache,
        user_agent=NETWORK["user_agent"],
        attempts=NETWORK["attempts"],
        interval=NETWORK["interval_seconds"],
        timeout=NETWORK["query_timeout_seconds"],
        max_bytes=NETWORK["max_query_bytes"],
        metadata_ttl=NETWORK["metadata_ttl_seconds"],
        transport=transport,
    )
    evidence: dict = {"stage_results": [], "queries": [], "rejections": [], "selected": None}
    logical_queries = 0
    product_pairs = 0
    downloaded_bytes = 0
    rows_seen: dict[tuple, dict[str, str]] = {}
    row_sources: dict[tuple, list[str]] = {}
    stage_index = 0
    chunk_index = 0
    for stage_index, stage in enumerate(STAGES, start=1):
        base = datetime.fromisoformat(stage["start"])
        for chunk_index in range(3):
            if logical_queries + 3 > QUERY_CAP or monotonic() - started >= ACTIVE_SECONDS_CAP:
                evidence["status"] = "bounded_census_exhausted"
                break
            start = base + timedelta(days=CHUNK_DAYS * chunk_index)
            end = start + timedelta(days=CHUNK_DAYS)
            chunk_rows: dict[tuple, dict[str, str]] = {}
            for center_index, (ra, dec) in enumerate(stage["centers"]):
                logical_queries += 1
                spec = _query_spec(ra, dec, start, end)
                params = query_params(spec)
                try:
                    path, digest, size = await client.get(
                        SEARCH, params, kind="metadata_csv", offline=offline
                    )
                    parsed = parse_csv(path.read_bytes())
                    query_artifact = artifact_record(
                        path,
                        root,
                        kind="metadata_csv",
                        media_type="text/csv",
                        source_service="irsa_ztf",
                        request_url=SEARCH,
                        request_params=params,
                        retrieved_at_utc=client.last_evidence["retrieved_at_utc"],
                        request_evidence=client.last_evidence,
                    )
                    query_record = {
                        "stage": stage_index,
                        "chunk": chunk_index,
                        "center": center_index,
                        "ra_deg": ra,
                        "dec_deg": dec,
                        "start_utc": start.isoformat(),
                        "end_utc": end.isoformat(),
                        "params": params,
                        "artifact": query_artifact,
                        "sha256": digest,
                        "size_bytes": size,
                        "cache_hit": client.last_evidence["cache_hit"],
                        "row_count": len(parsed),
                    }
                    evidence["queries"].append(query_record)
                    for exposure in parsed:
                        row = exposure.row
                        key = observation_identity(row)
                        previous = rows_seen.get(key)
                        if previous is not None and previous != row:
                            raise ValueError("conflicting duplicate exposure identity")
                        rows_seen[key] = row
                        source_list = row_sources.setdefault(key, [])
                        if query_artifact["sha256"] not in source_list:
                            source_list.append(query_artifact["sha256"])
                        chunk_rows[key] = row
                except Exception as exc:  # noqa: BLE001 - persist bounded per-query failure evidence and continue the census.
                    evidence["error"] = {
                        "stage": stage_index,
                        "chunk": chunk_index,
                        "center": center_index,
                        "code": getattr(exc, "code", type(exc).__name__),
                    }
                    evidence["status"] = "incomplete_query"
                    evidence["logical_queries"] = logical_queries
                    evidence["product_pairs"] = product_pairs
                    evidence["product_bytes"] = downloaded_bytes
                    evidence["elapsed_seconds"] = monotonic() - started
                    atomic_json(run_dir / "census.json", evidence)
                    return evidence
            windows = ordered_windows(list(chunk_rows.values()))
            evidence["stage_results"].append(
                {
                    "stage": stage_index,
                    "chunk": chunk_index,
                    "unique_rows": len(chunk_rows),
                    "candidate_windows": len(windows),
                }
            )
            for window in windows:
                if (
                    len(evidence["rejections"]) >= WINDOW_CAP
                    or product_pairs + len(window) > PAIR_CAP
                ):
                    evidence["status"] = "bounded_census_exhausted"
                    break
                product_pairs += len(window)
                prepared: list[PreparedExposure] = []
                exposure_records = []
                window_error = None
                for row in window:
                    if monotonic() - started >= ACTIVE_SECONDS_CAP or downloaded_bytes >= BYTE_CAP:
                        window_error = "active_resource_cap"
                        break
                    exposure = ScienceExposure(row)
                    products = []
                    try:
                        for product_kind in ("science", "mask"):
                            byte_remaining = BYTE_CAP - downloaded_bytes
                            if byte_remaining <= 0:
                                raise RuntimeError("product_byte_cap_preflight")
                            url = exposure.product_url_for(product_kind)
                            p, digest, size = await client.get(
                                url,
                                media_type="application/fits",
                                kind="science_full" if product_kind == "science" else "mask_full",
                                max_bytes=min(NETWORK["max_product_bytes"], byte_remaining),
                            )
                            if not client.last_evidence.get("cache_hit"):
                                downloaded_bytes += size
                            if downloaded_bytes > BYTE_CAP:
                                raise RuntimeError("product byte cap exceeded")
                            products.append((p, digest, size, client.last_evidence.copy()))
                        science, mask = products
                        exp_id = ":".join(map(str, observation_identity(row)))
                        item = prepare_exposure(science[0], mask[0], row, exposure_id=exp_id)
                        prepared.append(item)
                        query_digest = row_sources[observation_identity(row)][0]
                        product_artifacts = []
                        for product_kind, product in zip(
                            ("science", "mask"), products, strict=True
                        ):
                            product_artifacts.append(
                                artifact_record(
                                    product[0],
                                    root,
                                    kind="science_full"
                                    if product_kind == "science"
                                    else "mask_full",
                                    media_type="application/fits",
                                    source_service="irsa_ztf",
                                    request_url=exposure.product_url_for(product_kind),
                                    request_params=None,
                                    retrieved_at_utc=product[3]["retrieved_at_utc"],
                                    request_evidence=product[3],
                                    selected_row=row,
                                    parent_ids=["sha256:" + query_digest],
                                )
                            )
                        science_artifact, mask_artifact = product_artifacts
                        exposure_records.append(
                            {
                                "exposure_id": exp_id,
                                "row": row,
                                "query_artifact_sha256": query_digest,
                                "science": {
                                    **science_artifact,
                                    "path": science_artifact.pop("relative_path"),
                                },
                                "mask": {
                                    **mask_artifact,
                                    "path": mask_artifact.pop("relative_path"),
                                },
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
                    except Exception as exc:  # noqa: BLE001 - reject this candidate window while preserving census progress.
                        window_error = getattr(exc, "code", type(exc).__name__)
                        break
                set_quality = None
                if window_error is None and len(prepared) == len(window):
                    try:
                        set_quality = _validate_window(prepared)
                    except ValueError as exc:
                        window_error = str(exc)
                if window_error:
                    evidence["rejections"].append(
                        {
                            "identities": [observation_identity(r) for r in window],
                            "reason": window_error,
                        }
                    )
                    continue
                observation_set = {
                    "schema_name": "observation_set",
                    "schema_version": 1,
                    "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "status": "success",
                    "parents": [
                        {"role": "query_metadata", "sha256": q["artifact"]["sha256"]}
                        for q in evidence["queries"]
                    ],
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
                        {"stages": STAGES, "query_cap": QUERY_CAP}
                    ),
                    "set_quality": set_quality,
                    "exposures": [
                        {
                            **{k: v for k, v in record.items() if k not in {"science", "mask"}},
                            "science": record["science"],
                            "mask": record["mask"],
                        }
                        for record in exposure_records
                    ],
                    "query_artifacts": [q["artifact"] for q in evidence["queries"]],
                }
                observation_set = seal_record(observation_set)
                atomic_json(run_dir / "observation-set.json", observation_set)
                evidence["selected"] = observation_set
                evidence["status"] = "success"
                break
            if evidence.get("selected"):
                break
            if (
                len(evidence["rejections"]) >= WINDOW_CAP
                or evidence.get("status") == "bounded_census_exhausted"
            ):
                break
        if evidence.get("selected") or evidence.get("status") == "bounded_census_exhausted":
            break
    evidence["logical_queries"] = logical_queries
    evidence["product_pairs"] = product_pairs
    evidence["product_bytes"] = downloaded_bytes
    evidence["elapsed_seconds"] = monotonic() - started
    if not evidence.get("selected"):
        evidence.setdefault("status", "no_qualifying_observation_set")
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
