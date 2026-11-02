"""Bounded, metadata-only deterministic ZTF observation-set census."""

from __future__ import annotations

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
    groups: dict[tuple, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(
            (int(row["field"]), int(row["ccdid"]), int(row["qid"]), row["filtercode"], _night(row)),
            [],
        ).append(row)
    for group in groups.values():
        group.sort(key=lambda r: (float(r["obsjd"]), _product_identity(r)))

    def group_candidates(
        group: list[dict[str, str]], member_count: int
    ) -> list[list[dict[str, str]]]:
        found: list[list[dict[str, str]]] = []

        def extend(chosen: list[int], start: int) -> None:
            if limit is not None and len(found) >= limit:
                return
            if len(chosen) == member_count:
                window = [group[index] for index in chosen]
                span = (float(window[-1]["obsjd"]) - float(window[0]["obsjd"])) * 1440
                if 20 <= span <= 120:
                    found.append(window)
                return
            for index in range(start, len(group)):
                if limit is not None and len(found) >= limit:
                    return
                if chosen:
                    gap = (float(group[index]["obsjd"]) - float(group[chosen[-1]]["obsjd"])) * 1440
                    span = (float(group[index]["obsjd"]) - float(group[chosen[0]]["obsjd"])) * 1440
                    if gap < 2:
                        continue
                    if gap > 40 or span > 120:
                        break
                extend([*chosen, index], index + 1)

        extend([], 0)
        return found

    result = []
    for member_count in (6, 5, 7, 8, 4):
        candidates = []
        for group in groups.values():
            if len(group) >= member_count:
                candidates.extend(group_candidates(group, member_count))
        candidates.sort(
            key=lambda window: (
                float(window[0]["obsjd"]),
                tuple((float(row["obsjd"]), _product_identity(row)) for row in window),
                (
                    int(window[0]["field"]),
                    int(window[0]["ccdid"]),
                    int(window[0]["qid"]),
                    window[0]["filtercode"],
                    _night(window[0]),
                ),
            )
        )
        result.extend(candidates)
        if limit is not None and len(result) >= limit:
            return result[:limit]
    return result


def _product_identity(row: dict[str, str]) -> tuple:
    return (
        row["filefracday"],
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        row["filtercode"],
        row["pid"],
    )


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
    # Keep one ordered sentinel beyond the attempt cap so a capped failure is
    # distinguishable from exhaustion of all retained metadata candidates.
    candidates = ordered_windows(list(rows.values()), limit=WINDOW_CAP + 1)
    evidence = {
        "status": "preparing_retained_candidates",
        "source_census_sha256": sha256_file(census_path)[0],
        "metadata_query_count": 0,
        "retained_row_count": len(rows),
        "candidate_count_with_cap_sentinel": len(candidates),
        "candidate_attempts": [],
        "product_pairs": 0,
        "product_bytes": 0,
        "selected": None,
        "elapsed_seconds": 0.0,
    }
    query_digests = sorted({row_query[observation_identity(row)] for row in census["rows"]})
    query_artifacts = [query_by_key[d] for d in query_digests]
    for candidate_index, window in enumerate(candidates[:WINDOW_CAP], start=1):
        if monotonic() - started >= ACTIVE_SECONDS_CAP:
            break
        skipped = []
        chosen_ids = {observation_identity(row) for row in window}
        all_group_rows = [
            r
            for r in rows.values()
            if (int(r["field"]), int(r["ccdid"]), int(r["qid"]), r["filtercode"], _night(r))
            == (
                int(window[0]["field"]),
                int(window[0]["ccdid"]),
                int(window[0]["qid"]),
                window[0]["filtercode"],
                _night(window[0]),
            )
        ]
        lo, hi = float(window[0]["obsjd"]), float(window[-1]["obsjd"])
        skipped = [
            {"identity": list(observation_identity(r)), "obsjd": r["obsjd"], "pid": r["pid"]}
            for r in all_group_rows
            if lo <= float(r["obsjd"]) <= hi and observation_identity(r) not in chosen_ids
        ]
        attempt = {
            "candidate_index": candidate_index,
            "member_count": len(window),
            "selected_identities": [list(observation_identity(r)) for r in window],
            "skipped_intervening": skipped,
        }
        evidence["candidate_attempts"].append(attempt)
        if evidence["product_pairs"] + len(window) > PAIR_CAP:
            attempt["rejection"] = "product_pair_cap"
            evidence["status"] = "cap_limited"
            break
        evidence["product_pairs"] += len(window)
        prepared, exposure_records = [], []
        try:
            for row in window:
                if (
                    monotonic() - started >= ACTIVE_SECONDS_CAP
                    or evidence["product_bytes"] >= BYTE_CAP
                ):
                    raise RuntimeError("active_resource_cap")
                exposure = ScienceExposure(row)
                products = []
                for product_kind in ("science", "mask"):
                    remaining = BYTE_CAP - evidence["product_bytes"]
                    if remaining <= 0:
                        raise RuntimeError("product_byte_cap")
                    path, digest, size = await client.get(
                        exposure.product_url_for(product_kind),
                        media_type="application/fits",
                        kind="science_full" if product_kind == "science" else "mask_full",
                        max_bytes=min(NETWORK["max_product_bytes"], remaining),
                        offline=offline,
                    )
                    if not client.last_evidence.get("cache_hit"):
                        evidence["product_bytes"] += size
                    products.append((path, digest, size, client.last_evidence.copy()))
                science_artifact, mask_artifact = [
                    artifact_record(
                        product[0],
                        root,
                        kind="science_full" if kind == "science" else "mask_full",
                        media_type="application/fits",
                        source_service="irsa_ztf",
                        request_url=exposure.product_url_for(kind),
                        request_params=None,
                        retrieved_at_utc=product[3]["retrieved_at_utc"],
                        request_evidence=product[3],
                        selected_row=row,
                        parent_ids=["sha256:" + row_query[observation_identity(row)]],
                    )
                    for kind, product in zip(("science", "mask"), products, strict=True)
                ]
                item = prepare_exposure(
                    products[0][0],
                    products[1][0],
                    row,
                    exposure_id=":".join(map(str, observation_identity(row))),
                )
                prepared.append(item)
                qsha = row_query[observation_identity(row)]
                exposure_records.append(
                    {
                        "exposure_id": item.exposure_id,
                        "row": row,
                        "query_artifact_sha256": qsha,
                        "science": {
                            **science_artifact,
                            "path": science_artifact.pop("relative_path"),
                        },
                        "mask": {**mask_artifact, "path": mask_artifact.pop("relative_path")},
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
            quality = _validate_window(prepared)
        except Exception as exc:  # noqa: BLE001 - a failed candidate is evidence; continue within the authorized cap.
            attempt["rejection"] = getattr(exc, "code", type(exc).__name__)
            attempt["rejection_detail"] = str(exc)[:500]
            attempt["request_evidence"] = client.last_evidence.copy()
            if "cap" in attempt["rejection"] or attempt["rejection"] == "active_resource_cap":
                evidence["status"] = "cap_limited"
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
                        "one_extra_candidate_sentinel": True,
                    }
                ),
                "temporal_selection": {
                    "method": "retained_metadata_temporal_subsequence_v1",
                    "candidate_index": candidate_index,
                    "member_count": len(window),
                    "selected_identities": [
                        [str(value) for value in observation_identity(row)] for row in window
                    ],
                    "skipped_intervening": skipped,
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
        evidence["selected"] = observation_set
        evidence["status"] = "success"
        break
    if evidence["selected"] is None and evidence["status"] == "preparing_retained_candidates":
        evidence["status"] = (
            "candidate_window_cap_exhausted"
            if len(candidates) > WINDOW_CAP
            else "retained_candidates_exhausted"
        )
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
