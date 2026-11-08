"""Freeze-bound object-aware Phase 03 truth and blind input curation."""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import UTC
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import ScienceExposure, parse_csv
from indoria.archive.observation_sets import observation_identity
from indoria.benchmark.bundle import export_bundle
from indoria.benchmark.config import BenchmarkConfig
from indoria.benchmark.curate import (
    _artifact_for_product,
    _crowding,
    _prepare_window,
    _row_identity,
    _truth_times,
    _utc,
)
from indoria.benchmark.discovery_binding import verify_discovery_execution_binding
from indoria.benchmark.discovery_client import (
    HORIZONS_URL,
    CampaignBudget,
    DiscoveryClient,
    DiscoveryRequestError,
)
from indoria.benchmark.exclusions import load_exposure_exclusions
from indoria.benchmark.schemas import (
    canonical_sha256,
    seal_record,
    validate_record,
    verify_artifact,
)
from indoria.benchmark.selection import assign_strata, neutral_case_id, select_object_aware_cases
from indoria.benchmark.truth import (
    _time_key,
    horizons_params,
    load_i41_observatory_source,
    parse_horizons_ephemeris,
    utc_time_stamp,
    verify_horizons_observer,
)
from indoria.config import load_config as load_phase00_config
from indoria.errors import ArchiveError, FitsError, IntegrityError
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import validate_record as validate_phase02_record
from indoria.images.fits import inspect
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


class ObjectAwareCurationError(ValueError):
    """A provenance, source or bounded-campaign discrepancy."""


def _contained_path(root: Path, path: str) -> Path:
    candidate = root / path
    if candidate.is_symlink():
        raise ObjectAwareCurationError("object_aware_artifact_symlink_rejected")
    resolved = candidate.resolve(strict=True)
    resolved.relative_to(root)
    if not resolved.is_file():
        raise ObjectAwareCurationError("object_aware_artifact_not_file")
    return resolved


def _row_map(records: dict[str, dict], root: Path) -> tuple[dict[tuple, dict], list[dict]]:
    rows_by_identity: dict[tuple, dict] = {}
    all_rows = []
    for record in records.values():
        path = _contained_path(root, record["relative_path"])
        if sha256_file(path) != (record["sha256"], record["size_bytes"]):
            raise ObjectAwareCurationError("discovery_metadata_artifact_integrity_mismatch")
        rows = [item.row for item in parse_csv(path.read_bytes())]
        for row in rows:
            identity = observation_identity(row)
            previous = rows_by_identity.get(identity)
            if previous is not None and previous != row:
                raise ObjectAwareCurationError("discovery_metadata_identity_conflict")
            rows_by_identity[identity] = row
            all_rows.append(row)
    all_rows.sort(
        key=lambda row: (
            float(row["obsjd"]),
            int(row["field"]),
            int(row["ccdid"]),
            int(row["qid"]),
            row["filtercode"],
            int(row["pid"]),
            row["filefracday"],
        )
    )
    return rows_by_identity, all_rows


def _proposal_rows(proposal: dict, rows_by_identity: dict[tuple, dict]) -> list[dict]:
    if not isinstance(proposal.get("product_tuple"), list) or not isinstance(
        proposal.get("ordered_rows"), list
    ):
        raise ObjectAwareCurationError("discovery_proposal_window_missing")
    result = []
    if len(proposal["product_tuple"]) != len(proposal["ordered_rows"]):
        raise ObjectAwareCurationError("discovery_proposal_row_identity_count_mismatch")
    for expected, raw in zip(proposal["product_tuple"], proposal["ordered_rows"], strict=True):
        row = {str(k): str(v) for k, v in raw.items()}
        identity = observation_identity(row)
        if list(identity) != expected or rows_by_identity.get(identity) != row:
            raise ObjectAwareCurationError("discovery_proposal_row_not_in_ibe_parent")
        result.append(row)
    return result


def _tranche1_candidates(
    root: Path,
    previous_inventory: dict,
    rows_by_identity: dict[tuple, dict],
    pool_ranks: dict[int, str],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Load the two immutable r6 eligible cases without rewriting their evidence."""
    windows = {
        item["window"]["window_id"]: item["window"]
        for item in previous_inventory["inventory"]
        if isinstance(item, dict) and isinstance(item.get("window"), dict)
    }
    truth_artifacts = list(previous_inventory["truth_records"])
    candidates = []
    selected_windows = []
    seen_case_ids = set()
    for artifact in truth_artifacts:
        truth_path = verify_artifact(root, artifact)
        truth = validate_record(json.loads(truth_path.read_text("utf-8")), "benchmark_truth")
        if truth["case_id"] in seen_case_ids:
            raise ObjectAwareCurationError("tranche1_truth_case_duplicate")
        seen_case_ids.add(truth["case_id"])
        window = windows.get(truth["window_id"])
        if window is None or window.get("status") != "prepared":
            raise ObjectAwareCurationError("tranche1_eligible_window_missing_or_unprepared")
        if not any(
            item.get("object_number") == truth["object_number"]
            and item.get("status") == "eligible_pending_crowding"
            for item in window.get("cases", [])
        ):
            raise ObjectAwareCurationError("tranche1_eligible_case_not_in_original_window")
        product_tuple = [list(row) for row in window["ordered_product_identities"]]
        identities = [tuple(row) for row in product_tuple]
        try:
            first_row = rows_by_identity[identities[0]]
        except KeyError as error:
            raise ObjectAwareCurationError("tranche1_metadata_identity_missing") from error
        group = [
            int(first_row["field"]),
            int(first_row["ccdid"]),
            int(first_row["qid"]),
            first_row["filtercode"],
            Time(float(first_row["obsjd"]), format="jd", scale="utc")
            .to_datetime(timezone=UTC)
            .date()
            .isoformat(),
        ]
        candidate = {
            "case_id": truth["case_id"],
            "window_id": truth["window_id"],
            "physical_window_id": truth["window_id"],
            "product_tuple": product_tuple,
            "exposure_identities": product_tuple,
            "detector_filter_night_group": group,
            "utc_night": group[4],
            "window_start_utc": truth["exposures"][0]["start_utc"],
            "pool_hash_rank": pool_ranks[truth["object_number"]],
            "object_number": truth["object_number"],
            "predicted_v": truth["eligibility"].get("predicted_v"),
            "speed_arcsec_min": truth["eligibility"].get("speed_arcsec_min"),
            "usable_frames": truth["eligibility"].get("unmasked_frames"),
            "missed_frames": truth["eligibility"].get("missed_frames", 0),
            "geometric_frames": truth["eligibility"].get("geometric_frames"),
            "crowded": "crowded" in truth["strata"],
            "crowding_fraction": truth["eligibility"].get("crowding_fraction_window"),
            "strata": list(truth["strata"]),
            "eligibility": truth["eligibility"],
            "observation_set": window["observation_set"],
            "truth_artifact": artifact,
            "tranche_origin": "tranche1",
        }
        if not candidate["strata"] or candidate["eligibility"].get("eligibility_reasons"):
            raise ObjectAwareCurationError("tranche1_parent_case_is_not_eligible")
        candidates.append(candidate)
        selected_windows.append(window)
    if len(candidates) != 2 or len({item["object_number"] for item in candidates}) != 2:
        raise ObjectAwareCurationError("tranche1_eligible_parent_count_mismatch")
    return candidates, selected_windows, truth_artifacts


def _case_id(window: list[dict]) -> str:
    return neutral_case_id(["|".join(_row_identity(row)) for row in window])


def _metadata_times(window: list[dict]) -> tuple[list[Time], list[Time], list[Time]]:
    starts, mids, ends = [], [], []
    for row in window:
        start = Time(float(row["obsjd"]), format="jd", scale="utc")
        duration = float(row["exptime"])
        if not math.isfinite(duration) or not 1 <= duration <= 120:
            raise ObjectAwareCurationError("discovery_metadata_exposure_time_out_of_range")
        starts.append(start)
        mids.append(start + TimeDelta(duration / 2, format="sec"))
        ends.append(start + TimeDelta(duration, format="sec"))
    return starts, mids, ends


def _unique_times(times: list[Time]) -> list[Time]:
    by_key = {_time_key(value): value.utc for value in times}
    return sorted(by_key.values(), key=lambda value: float(value.tai.jd1 + value.tai.jd2))


def _request_horizons(
    client: DiscoveryClient,
    root: Path,
    object_number: int,
    times: list[Time],
    observer_bytes: bytes,
    observer_evidence: dict,
) -> tuple[list[dict], dict, dict]:
    unique = _unique_times(times)
    params = horizons_params(object_number, unique)
    path, evidence = client.get(HORIZONS_URL, params)
    body = path.read_bytes()
    observer = verify_horizons_observer(
        body, source_bytes=observer_bytes, source_evidence=observer_evidence
    )
    rows = parse_horizons_ephemeris(
        body,
        expected_number=object_number,
        requested_utc=unique,
    )
    by_key = dict(zip((_time_key(value) for value in unique), rows, strict=True))
    artifact = {
        "path": evidence["response_path"],
        "sha256": evidence["response_sha256"],
        "size_bytes": evidence["response_size_bytes"],
        "kind": "horizons_response",
        "media_type": evidence["response_headers"]
        .get("content-type", "application/json")
        .split(";", 1)[0],
    }
    verify_artifact(root, artifact)
    source = {
        "artifact": artifact,
        "request_url": HORIZONS_URL,
        "request_params": evidence["request_params"],
        "request_headers": evidence["request_headers"],
        "attempts": evidence["attempts"],
        "request_key": evidence["request_key"],
        "response_status": evidence["response_status"],
        "retrieved_at_utc": evidence["retrieved_at_utc"],
        "cache_hit": evidence["cache_hit"],
    }
    return [by_key[_time_key(value)] for value in times], observer, source


def _speed(rows: list[dict], times: list[Time]) -> tuple[float, list[float]]:
    if len(rows) != len(times) or len(rows) < 2:
        raise ObjectAwareCurationError("truth_speed_inputs_invalid")
    coordinates = SkyCoord(
        ra=[row["ra_deg"] for row in rows] * u.deg,
        dec=[row["dec_deg"] for row in rows] * u.deg,
        frame="icrs",
    )
    origin = SkyCoord(ra=coordinates.ra[0], dec=coordinates.dec[0], frame="icrs")
    offsets = coordinates.transform_to(SkyOffsetFrame(origin=origin))
    xy = np.column_stack((offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)))
    tai = [value.tai for value in times]
    minutes = np.array([(value - tai[0]).to_value(u.s) / 60 for value in tai])
    design = np.column_stack((minutes, np.ones(len(minutes))))
    fit, *_ = np.linalg.lstsq(design, xy, rcond=None)
    return float(np.hypot(fit[0, 0], fit[0, 1])), [float(fit[0, 0]), float(fit[0, 1])]


def _preliminary_screen(rows: list[dict], mids: list[Time], config: BenchmarkConfig) -> dict:
    magnitudes = [row["predicted_v"] for row in rows if row["predicted_v"] is not None]
    predicted_v = float(np.median(magnitudes)) if magnitudes else None
    major = [
        row["ellipse_major_3sigma_arcsec"]
        for row in rows
        if row["ellipse_major_3sigma_arcsec"] is not None
    ]
    speed, velocity = _speed(rows, mids)
    reasons = []
    if (
        predicted_v is None
        or not math.isfinite(predicted_v)
        or predicted_v > config.raw["selection"]["maximum_predicted_v"]
    ):
        reasons.append("preliminary_predicted_v_missing_or_above_21_5")
    if (
        len(major) < 4
        or max(major, default=math.inf)
        > config.raw["selection"]["maximum_truth_uncertainty_arcsec_3sigma"]
    ):
        reasons.append("preliminary_truth_uncertainty_missing_or_above_one_arcsec")
    if (
        not config.raw["selection"]["minimum_speed_arcsec_min"]
        <= speed
        <= config.raw["selection"]["maximum_speed_arcsec_min"]
    ):
        reasons.append("preliminary_speed_outside_frozen_range")
    return {
        "predicted_v": predicted_v,
        "speed_arcsec_min": speed,
        "fit_velocity_east_north_arcsec_min": velocity,
        "uncertainty_3sigma_arcsec_major_max": max(major) if major else None,
        "uncertainty_values_available": len(major),
        "reasons": reasons,
        "screen_passed": not reasons,
    }


def _anchor_wcs(path: Path) -> tuple[dict, WCS, tuple[int, int]]:
    evidence = inspect(path)
    with fits.open(path, mode="readonly", memmap=False, checksum=True) as hdus:
        hdus.verify("exception")
        selected = next(
            (hdu for hdu in hdus if hdu.data is not None and np.ndim(hdu.data) == 2), None
        )
        if selected is None:
            raise ObjectAwareCurationError("anchor_science_has_no_2d_image")
        shape = tuple(int(value) for value in selected.data.shape)
        wcs = WCS(selected.header).celestial
        if not wcs.has_celestial:
            raise ObjectAwareCurationError("anchor_science_wcs_unavailable")
        if shape[0] < 1024 or shape[1] < 1024:
            raise ObjectAwareCurationError("anchor_science_fails_fixed_roi_dimensions")
    return evidence, wcs, shape


def _anchor_screen(path: Path, preliminary: list[dict], times: list[Time]) -> dict:
    inspection, wcs, shape = _anchor_wcs(path)
    height, width = shape
    center_x, center_y = (width - 1) / 2, (height - 1) / 2
    anchor_world = wcs.pixel_to_world_values(center_x, center_y)
    anchor_x, anchor_y = wcs.world_to_pixel_values(*anchor_world)
    side = 1024
    x0 = round(float(anchor_x) - (side - 1) / 2)
    y0 = round(float(anchor_y) - (side - 1) / 2)
    projected = []
    for row, timestamp in zip(preliminary, times, strict=True):
        x, y = wcs.world_to_pixel_values(row["ra_deg"], row["dec_deg"])
        roi_x, roi_y = float(x) - x0, float(y) - y0
        finite = math.isfinite(roi_x) and math.isfinite(roi_y)
        inside = finite and -128 <= roi_x <= 1151 and -128 <= roi_y <= 1151
        projected.append(
            {
                "time_utc": utc_time_stamp(timestamp, milliseconds=True) + "Z",
                "pixel_xy_central_roi_zero_based": [roi_x, roi_y] if finite else None,
                "inside_padded_screening_square": bool(inside),
            }
        )
    included = [
        (index, value)
        for index, value in enumerate(projected)
        if value["inside_padded_screening_square"]
    ]
    span_minutes = (
        (times[included[-1][0]].tai - times[included[0][0]].tai).to_value(u.min)
        if included
        else 0.0
    )
    # Astropy's TimeDelta conversion can return a NumPy scalar bool here.
    # Inventory records must contain plain JSON-compatible Python booleans.
    passed = bool(len(included) >= 4 and span_minutes >= 20.0)
    return {
        "status": "passed" if passed else "outside_padded_screening_square_or_insufficient_span",
        "inspection": inspection,
        "anchor_wcs": {
            "center_icrs_deg": [float(anchor_world[0]), float(anchor_world[1])],
            "center_pixel_zero_based": [center_x, center_y],
            "roi_origin_xy": [x0, y0],
            "roi_side_pixels": side,
            "screening_bounds_inclusive": [-128, 1151],
        },
        "projected_positions": projected,
        "inside_position_count": len(included),
        "inside_span_minutes": float(span_minutes),
        "screen_passed": passed,
    }


def _final_geometry(
    prepared: list,
    mids_truth: list[dict],
    mids: list[Time],
    phase02,
    config: BenchmarkConfig,
) -> dict:
    from indoria.experiments.workflow import _crop_set

    cropped, transforms = _crop_set(prepared, int(phase02.values["preparation"]["roi_pixels"]))
    margin = int(config.raw["selection"]["central_roi_margin_px"])
    geometric, unmasked = [], []
    pixel_records = []
    for item, truth in zip(cropped, mids_truth, strict=True):
        x, y = item.wcs.world_to_pixel_values(truth["ra_deg"], truth["dec_deg"])
        height, width = item.image.shape
        inside = (
            math.isfinite(float(x))
            and math.isfinite(float(y))
            and margin <= float(x) <= width - 1 - margin
            and margin <= float(y) <= height - 1 - margin
        )
        geometric.append(bool(inside))
        if inside:
            ix, iy = round(float(x)), round(float(y))
            mask_good = (
                0 <= iy < item.mask.shape[0]
                and 0 <= ix < item.mask.shape[1]
                and not bool(item.mask[iy, ix])
            )
        else:
            ix = iy = None
            mask_good = False
        unmasked.append(bool(mask_good))
        pixel_records.append(
            {
                "pixel_xy_zero_based": [float(x), float(y)]
                if math.isfinite(float(x)) and math.isfinite(float(y))
                else None,
                "rounded_pixel_xy": [ix, iy] if ix is not None else None,
                "inside_20_pixel_roi_margin": bool(inside),
                "unmasked_at_rounded_truth_position": bool(mask_good),
            }
        )
    usable_indices = [index for index, value in enumerate(unmasked) if value]
    span_minutes = (
        (mids[max(usable_indices)].tai - mids[min(usable_indices)].tai).to_value(u.min)
        if usable_indices
        else 0.0
    )
    speed, velocity = _speed(mids_truth, mids)
    reasons = []
    if (
        not config.raw["selection"]["minimum_speed_arcsec_min"]
        <= speed
        <= config.raw["selection"]["maximum_speed_arcsec_min"]
    ):
        reasons.append("speed_outside_frozen_range")
    if sum(unmasked) < int(config.raw["selection"]["minimum_usable_frames"]):
        reasons.append("fewer_than_four_unmasked_roi_midpoints")
    if span_minutes < float(config.raw["selection"]["minimum_span_minutes"]):
        reasons.append("usable_truth_span_under_20_minutes")
    return {
        "speed_arcsec_min": speed,
        "fit_velocity_east_north_arcsec_min": velocity,
        "geometric_frames": sum(geometric),
        "unmasked_frames": sum(unmasked),
        "geometric_frame_flags": geometric,
        "unmasked_frame_flags": unmasked,
        "geometric_mask_pixel_evidence": pixel_records,
        "usable_span_minutes": float(span_minutes),
        "roi_transforms": transforms,
        "eligibility_reasons": reasons,
    }


def _descriptor_from_evidence(evidence: dict, *, kind: str, media_type: str) -> dict:
    return {
        "path": evidence["response_path"],
        "sha256": evidence["response_sha256"],
        "size_bytes": evidence["response_size_bytes"],
        "kind": kind,
        "media_type": media_type,
    }


def curate_object_aware(
    root: Path,
    config: BenchmarkConfig,
    discovery_path: Path,
    *,
    discovery_binding_path: Path,
    discovery_attestation_path: Path,
    output_path: Path | None = None,
    archive_transport=None,
    truth_transport=None,
) -> dict:
    """Execute the fixed Horizons/anchor/full-window inventory and freeze B."""
    root = root.resolve()
    if config.curation_mode != "object_aware_v1":
        raise ObjectAwareCurationError("object_aware_curation_requires_object_aware_config")
    discovery_path = discovery_path.resolve(strict=True)
    discovery_path.relative_to(root)
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    tranche2_mode = discovery.get("schema_version") == 4
    discovery_hash = sha256_file(discovery_path)[0]
    if (
        discovery["status"] != "success"
        or discovery["inventory_complete"] is not True
        or discovery["plan_sha256"] != config.raw["plan"]["sha256"]
        or discovery["config_sha256"] != config.sha256
    ):
        raise ObjectAwareCurationError("object_aware_discovery_is_not_complete")
    if discovery.get("schema_version") not in {3, 4}:
        raise ObjectAwareCurationError("object_aware_discovery_lacks_supported_source_binding")
    discovery_binding_path = discovery_binding_path.resolve(strict=True)
    discovery_attestation_path = discovery_attestation_path.resolve(strict=True)
    discovery_binding_path.relative_to(root)
    discovery_attestation_path.relative_to(root)
    source_head = source_identity(root)["git_head"]
    if not isinstance(source_head, str):
        raise ObjectAwareCurationError("object_aware_code_head_missing")
    if discovery["schema_version"] == 4:
        from indoria.benchmark.ibe_tranche2 import (
            validate_ibe_tranche2_attestation,
            validate_ibe_tranche2_binding,
        )

        discovery_execution_binding = validate_ibe_tranche2_binding(
            json.loads(discovery_binding_path.read_text("utf-8"))
        )
        _discovery_execution_attestation = validate_ibe_tranche2_attestation(
            discovery_execution_binding,
            json.loads(discovery_attestation_path.read_text("utf-8")),
        )
        if (
            discovery_execution_binding["authorized_code_head"] != source_head
            or discovery_binding_path != root / discovery["discovery_execution_binding"]["path"]
            or discovery_attestation_path
            != root / discovery["discovery_execution_attestation"]["path"]
            or sha256_file(discovery_binding_path)[0]
            != discovery["discovery_execution_binding"]["sha256"]
            or sha256_file(discovery_attestation_path)[0]
            != discovery["discovery_execution_attestation"]["sha256"]
            or _discovery_execution_attestation["binding_sha256"]
            != discovery["discovery_execution_binding"]["sha256"]
        ):
            raise ObjectAwareCurationError("ibe_tranche2_discovery_binding_parent_mismatch")
    else:
        discovery_execution_binding, _discovery_execution_attestation = (
            verify_discovery_execution_binding(
                root,
                discovery_path,
                discovery_binding_path,
                discovery_attestation_path,
                config_sha256=config.sha256,
                code_head=source_head,
            )
        )
    discovery_binding_artifact = {
        "path": discovery_binding_path.relative_to(root).as_posix(),
        "sha256": sha256_file(discovery_binding_path)[0],
        "size_bytes": discovery_binding_path.stat().st_size,
        "kind": (
            "phase03_ibe_tranche2_execution_binding"
            if discovery["schema_version"] == 4
            else "discovery_execution_binding"
        ),
        "media_type": "application/json",
    }
    discovery_attestation_artifact = {
        "path": discovery_attestation_path.relative_to(root).as_posix(),
        "sha256": sha256_file(discovery_attestation_path)[0],
        "size_bytes": discovery_attestation_path.stat().st_size,
        "kind": (
            "phase03_ibe_tranche2_execution_attestation"
            if discovery["schema_version"] == 4
            else "discovery_execution_attestation"
        ),
        "media_type": "application/json",
    }
    verify_artifact(root, discovery_binding_artifact)
    verify_artifact(root, discovery_attestation_artifact)
    for descriptor in (discovery["pool_freeze"], discovery["pool_commitment"]):
        verify_artifact(root, descriptor)
    if discovery.get("schema_version") in {2, 3, 4}:
        from indoria.benchmark.corpus_binding import verify_most_corpus_binding

        for descriptor in (
            discovery["most_source_corpus"],
            discovery["execution_binding"],
            discovery["execution_attestation"],
        ):
            verify_artifact(root, descriptor)
        binding, attestation, corrected_source = verify_most_corpus_binding(
            root,
            root / discovery["execution_binding"]["path"],
            root / discovery["execution_attestation"]["path"],
            config_sha256=config.sha256,
            code_head=source_head,
            allow_descendant_code=True,
        )
        if (
            discovery["most_source_corpus"]["sha256"]
            != binding["corrected_discovery_artifact"]["sha256"]
            or discovery["most_source_corpus"]["sha256"]
            != sha256_file(root / discovery["most_source_corpus"]["path"])[0]
            or corrected_source["source_corpus_file_sha256"]
            != binding["source_corpus_commitment_sha256"]
            or attestation["binding_sha256"] != discovery["execution_binding"]["sha256"]
        ):
            raise ObjectAwareCurationError("most_corpus_discovery_binding_parent_mismatch")
    pool_freeze_path = root / discovery["pool_freeze"]["path"]
    pool_freeze = validate_record(
        json.loads(pool_freeze_path.read_text("utf-8")), "object_pool_freeze"
    )
    pool_commitment_path = root / discovery["pool_commitment"]["path"]
    pool_commitment = validate_record(
        json.loads(pool_commitment_path.read_text("utf-8")), "phase03_commitment"
    )
    excluded_exposures, exclusion_artifact = load_exposure_exclusions(root, config)
    if (
        not pool_freeze["minimums_met"]
        or (
            discovery.get("schema_version") == 1
            and discovery["code_head"] != pool_freeze["code_head"]
        )
        or discovery["pool_freeze"]["sha256"] != sha256_file(pool_freeze_path)[0]
        or pool_commitment["freeze_kind"] != "object_pool_freeze"
        or pool_commitment["freeze_sha256"] != sha256_file(pool_freeze_path)[0]
        or pool_commitment["plan_sha256"] != config.raw["plan"]["sha256"]
        or pool_commitment["code_head"] != pool_freeze["code_head"]
        or pool_commitment["planning_remote_head"] != pool_commitment["planning_commit_sha"]
        or pool_freeze["exposure_exclusion_list"] != exclusion_artifact
        or discovery["exposure_exclusion_list"] != exclusion_artifact
        or pool_freeze["exposure_exclusion_identity_count"] != len(excluded_exposures)
        or pool_freeze["exposure_exclusion_identity_set_sha256"]
        != config.raw["exposure_exclusions"]["identity_set_sha256"]
        or discovery["exposure_exclusion_identity_count"] != len(excluded_exposures)
        or discovery["exposure_exclusion_identity_set_sha256"]
        != config.raw["exposure_exclusions"]["identity_set_sha256"]
    ):
        raise ObjectAwareCurationError("object_aware_pool_freeze_parent_mismatch")
    previous_inventory = None
    previous_inventory_artifact = None
    tranche1_candidates = []
    tranche1_windows = []
    tranche1_truth_artifacts = []
    if tranche2_mode:
        previous_inventory_artifact = discovery["previous_inventory"]
        previous_inventory_path = _contained_path(root, previous_inventory_artifact["path"])
        if sha256_file(previous_inventory_path) != (
            previous_inventory_artifact["sha256"],
            previous_inventory_artifact["size_bytes"],
        ):
            raise ObjectAwareCurationError("tranche1_inventory_artifact_mismatch")
        previous_inventory = validate_record(
            json.loads(previous_inventory_path.read_text("utf-8")), "benchmark_inventory"
        )
        from indoria.benchmark.ibe_tranche2 import R6_INVENTORY_SHA256

        if (
            previous_inventory_artifact["sha256"] != R6_INVENTORY_SHA256
            or previous_inventory["status"] != "incomplete"
            or previous_inventory["resource_counters"]["ibe_requests"] != 128
            or len(previous_inventory["truth_records"]) != 2
        ):
            raise ObjectAwareCurationError("tranche1_inventory_gate_parent_mismatch")
    source = source_identity(root)
    if (
        source["git_dirty"] is not False
        or source["git_head"] != discovery_execution_binding["authorized_code_head"]
    ):
        raise ObjectAwareCurationError("object_aware_curation_requires_frozen_discovery_code")
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    phase02 = load_phase02_config(root / config.raw["engine"]["config_path"], root)
    if phase02.source_sha256 != config.raw["engine"]["config_sha256"]:
        raise ObjectAwareCurationError("object_aware_engine_config_digest_mismatch")
    observer_bytes, observer_evidence = load_i41_observatory_source(root)
    budget = CampaignBudget(root, config)
    discovery_client = DiscoveryClient(root, config, transport=truth_transport, budget=budget)
    discovery_artifact = {
        "path": discovery_path.relative_to(root).as_posix(),
        "sha256": discovery_hash,
        "size_bytes": discovery_path.stat().st_size,
        "kind": "benchmark_discovery",
        "media_type": "application/json",
    }
    pool_artifact = discovery["pool_freeze"]
    metadata_records = {}
    for group in discovery["groups"]:
        record = group.get("metadata_record")
        if group.get("status") != "complete" or not isinstance(record, dict):
            continue
        digest = record.get("sha256")
        if not isinstance(digest, str):
            raise ObjectAwareCurationError("discovery_metadata_record_missing_digest")
        prior = metadata_records.get(digest)
        if prior is not None and prior != record:
            raise ObjectAwareCurationError("discovery_metadata_record_conflict")
        metadata_records[digest] = record
    rows_by_identity, all_rows = _row_map(metadata_records, root)
    proposals = discovery["proposals"]
    for item in proposals:
        if item.get("status") == "proposal":
            item["ordered_rows"] = _proposal_rows(item, rows_by_identity)
    pool_path = root / pool_freeze["pool_record"]["path"]
    pool_record = validate_record(json.loads(pool_path.read_text("utf-8")), "benchmark_object_pool")
    pool_ranks = {row["number"]: row["hash_rank"] for row in pool_record["objects"]}
    for proposal in proposals:
        if proposal.get("status") == "proposal" and (
            proposal.get("object_number") not in pool_ranks
            or proposal.get("pool_hash_rank") != pool_ranks[proposal["object_number"]]
        ):
            raise ObjectAwareCurationError("discovery_proposal_pool_identity_mismatch")
    if tranche2_mode:
        tranche1_candidates, tranche1_windows, tranche1_truth_artifacts = _tranche1_candidates(
            root, previous_inventory, rows_by_identity, pool_ranks
        )
        if len(tranche1_candidates) != 2:
            raise ObjectAwareCurationError("tranche1_eligible_case_count_invalid")
    screen_queue = [
        item
        for item in proposals
        if item.get("proposal_status") == "selected_for_horizons_screen"
        and item.get("status") == "proposal"
    ][: int(config.raw["discovery"]["max_object_window_proposals"])]
    # Keep one reference so the inventory records each Stage C result in the
    # same proposal row that entered the frozen queue.
    proposal_inventory = proposals
    anchor_cache: dict[tuple, dict] = {}
    product_cache: dict[tuple, tuple] = {}
    pair_keys: set[tuple] = {
        tuple(json.loads(value)) for value in budget.state["archive_product_pairs"]
    }
    product_keys: set[tuple] = {
        (tuple(json.loads(value)[:-1]), json.loads(value)[-1])
        for value in budget.state["archive_product_identities"]
    }
    unavailable_products: dict[str, dict] = {}
    transfer_failures = []
    transfer_cache_reused = []

    def reserve_identity(identity, kind):
        pair_key = json.dumps(list(identity), separators=(",", ":"))
        product_key = (
            json.dumps([*identity, kind], separators=(",", ":")) if kind is not None else None
        )
        budget.reserve_archive_product_identity(
            pair_key,
            product_key,
            max_pairs=int(config.raw["acquisition"]["max_pairs"]),
            max_products=int(config.raw["acquisition"]["max_products"]),
        )
        pair_keys.add(identity)
        if kind is not None:
            product_keys.add((identity, kind))

    def current_response_limit():
        return int(caps.get("current_response_limit", 0))

    def product_attempt_start():
        budget.begin_archive_product_attempt(current_response_limit())

    caps = {
        "pair_identities": pair_keys,
        "max_unique_pairs": int(config.raw["acquisition"]["max_pairs"]),
        "product_identities": product_keys,
        "max_products": int(config.raw["acquisition"]["max_products"]),
        "transferred_bytes": int(budget.state["archive_product_bytes_charged"]),
        "transferred_bytes_this_run": 0,
        "product_cache_reused": transfer_cache_reused,
        "product_transfer_failures": transfer_failures,
        "product_request_evidence": [],
        "max_bytes": int(config.raw["acquisition"]["max_bytes"]),
        "acquisition_started": time.monotonic(),
        "active_seconds": int(config.raw["acquisition"]["active_seconds"]),
        "product_cache": product_cache,
        "all_rows": all_rows,
        "census_path": discovery_artifact["path"],
        "census_sha256": discovery_hash,
        "candidate_index": 1,
        "selection_method": "object_aware_first_most_proximity_v1",
        "request_start_gate": budget.wait_request_start,
        "reserve_product_identity": reserve_identity,
        "product_attempt_observer": product_attempt_start,
        "product_byte_observer": budget.add_archive_product_bytes,
        "product_attempt_finished_observer": budget.finish_archive_product_attempt,
        "unavailable_products": unavailable_products,
    }

    def archive_client():
        return ArchiveClient(
            root,
            phase00.raw,
            phase00.cache,
            user_agent="indoria-survey/0.1.0 phase03 public ZTF acquisition",
            attempts=phase00.network["attempts"],
            interval=phase00.network["interval_seconds"],
            timeout=phase00.network["product_timeout_seconds"],
            max_bytes=phase00.network["max_product_bytes"],
            transport=archive_transport,
            request_start_gate=budget.wait_request_start,
            product_attempt_observer=product_attempt_start,
            product_byte_observer=budget.add_archive_product_bytes,
            product_attempt_finished_observer=budget.finish_archive_product_attempt,
        )

    def save_anchor(row, record, query_record):
        identity = observation_identity(row)
        if identity in anchor_cache:
            cached = anchor_cache[identity]
            record["anchor_science_artifact"] = cached["artifact"]
            return cached["path"]
        product_identity = (identity, "science")
        if identity not in pair_keys:
            reserve_identity(identity, None)
        if product_identity not in product_keys:
            reserve_identity(identity, "science")
        url = ScienceExposure(row).product_url_for("science")
        if url in unavailable_products:
            raise ObjectAwareCurationError("anchor_product_inherits_remote_unavailable_failure")
        client = archive_client()
        response_limit = min(
            client.max_bytes,
            max(
                0,
                int(config.raw["acquisition"]["max_bytes"])
                - budget.state["archive_product_bytes_charged"],
            ),
        )
        caps["current_response_limit"] = response_limit
        try:
            path, digest, size = asyncio.run(
                client.get(
                    url,
                    media_type="application/fits",
                    kind="science_full",
                    max_bytes=response_limit,
                )
            )
        except Exception as error:
            transferred = int(client.last_evidence.get("bytes_received", 0) or 0)
            caps["transferred_bytes"] = int(budget.state["archive_product_bytes_charged"])
            caps["transferred_bytes_this_run"] += transferred
            transfer_failures.append(
                {
                    "identity": list(identity),
                    "product_kind": "science",
                    "bytes_received": transferred,
                    "error": client.last_evidence.get("error", str(error))[:400],
                    "attempts": client.last_evidence.get("attempts", []),
                    "request_evidence": client.last_evidence.copy(),
                }
            )
            from indoria.archive.observation_sets import retryable_terminal_request

            if retryable_terminal_request(client.last_evidence):
                unavailable_products[url] = client.last_evidence.copy()
            raise
        caps["transferred_bytes"] = budget.state["archive_product_bytes_charged"]
        caps["transferred_bytes_this_run"] += int(
            client.last_evidence.get("bytes_received", 0) or 0
        )
        if client.last_evidence.get("cache_hit"):
            transfer_cache_reused.append(
                {
                    "identity": list(identity),
                    "product_kind": "science",
                    "sha256": digest,
                    "size_bytes": size,
                }
            )
        artifact = _artifact_for_product(root, path, row, query_record, "science", client)
        record["anchor_science_artifact"] = artifact
        record["anchor_science_request_evidence"] = client.last_evidence.copy()
        anchor_cache[identity] = {
            "path": path,
            "artifact": artifact,
            "evidence": client.last_evidence.copy(),
        }
        product_cache[(identity, "science")] = (
            path,
            digest,
            size,
            client.last_evidence.copy(),
        )
        return path

    hard_truth_blocker = None
    try:
        # Stage C1: screen all fixed first-96 proposals with exact preliminary
        # Horizons requests before any target-centred image handling.
        for index, proposal in enumerate(screen_queue):
            rows = proposal["ordered_rows"]
            starts, mids, ends = _metadata_times(rows)
            proposal["metadata_start_times_utc"] = [
                utc_time_stamp(v, milliseconds=True) + "Z" for v in starts
            ]
            proposal["metadata_midpoint_times_utc"] = [
                utc_time_stamp(v, milliseconds=True) + "Z" for v in mids
            ]
            proposal["metadata_end_times_utc"] = [
                utc_time_stamp(v, milliseconds=True) + "Z" for v in ends
            ]
            try:
                flat_times = [v for triple in zip(starts, mids, ends, strict=True) for v in triple]
                truth_rows, observer, source_record = _request_horizons(
                    discovery_client,
                    root,
                    proposal["object_number"],
                    flat_times,
                    observer_bytes,
                    observer_evidence,
                )
                by_mid = {
                    _time_key(timestamp): row
                    for timestamp, row in zip(flat_times, truth_rows, strict=True)
                }
                preliminary_midpoints = [by_mid[_time_key(value)] for value in mids]
                screen = _preliminary_screen(preliminary_midpoints, mids, config)
                proposal.update(
                    {
                        "preliminary_status": "passed"
                        if screen["screen_passed"]
                        else "screened_ineligible",
                        "preliminary_truth": {
                            "all_start_mid_end_rows": truth_rows,
                            "midpoint_rows": preliminary_midpoints,
                            "observer_metadata": observer,
                            "source": source_record,
                            "screen": screen,
                        },
                    }
                )
                if screen["screen_passed"]:
                    query_record = next(
                        record
                        for record in metadata_records.values()
                        if record["sha256"] == proposal["metadata_artifact"]["sha256"]
                    )
                    anchor_row = rows[0]
                    try:
                        anchor_path = save_anchor(anchor_row, proposal, query_record)
                        anchor = _anchor_screen(anchor_path, truth_rows, flat_times)
                        proposal["anchor_screen"] = anchor
                        proposal["anchor_screen_passed"] = bool(anchor["screen_passed"])
                    except (
                        ArchiveError,
                        FitsError,
                        IntegrityError,
                        OSError,
                        ValueError,
                        TypeError,
                    ) as error:
                        proposal["anchor_screen_passed"] = False
                        proposal["anchor_failure"] = {
                            "type": type(error).__name__,
                            "reason": str(error)[:400],
                            "availability": "anchor_product_or_wcs_unavailable",
                        }
                        if any(
                            token in str(error).lower()
                            for token in ("tls", "byte_budget", "cap", "deadline")
                        ):
                            hard_truth_blocker = str(error)[:400]
                        if (
                            budget.archive_product_bytes_remaining <= 0
                            or budget.active_remaining <= 0
                        ):
                            hard_truth_blocker = (
                                hard_truth_blocker
                                or "object_aware_archive_product_or_active_budget_exhausted"
                            )
                else:
                    proposal["anchor_screen_passed"] = False
                if hard_truth_blocker is not None:
                    for remaining in screen_queue[index + 1 :]:
                        remaining.update(
                            {
                                "preliminary_status": "not_processed_after_resource_blocker",
                                "anchor_screen_passed": False,
                            }
                        )
                    break
            except DiscoveryRequestError as error:
                proposal.update(
                    {
                        "preliminary_status": "unavailable",
                        "preliminary_failure": {
                            "type": type(error).__name__,
                            "reason": str(error)[:400],
                        },
                        "anchor_screen_passed": False,
                    }
                )
                if any(
                    token in str(error)
                    for token in (
                        "cap",
                        "deadline",
                        "byte_budget",
                        "tls_validation",
                        "redirect",
                        "html_or_empty",
                    )
                ):
                    hard_truth_blocker = str(error)[:400]
                    for remaining in screen_queue[index + 1 :]:
                        remaining.update(
                            {
                                "preliminary_status": "not_processed_after_truth_budget_or_contract_blocker",
                                "anchor_screen_passed": False,
                            }
                        )
                    break
            except Exception as error:  # noqa: BLE001 - mismatched truth/observer is a hard blocker.
                proposal.update(
                    {
                        "preliminary_status": "source_or_observer_blocker",
                        "preliminary_failure": {
                            "type": type(error).__name__,
                            "reason": str(error)[:400],
                        },
                        "anchor_screen_passed": False,
                    }
                )
                hard_truth_blocker = str(error)[:400]
                for remaining in screen_queue[index + 1 :]:
                    remaining.update(
                        {
                            "preliminary_status": "not_processed_after_truth_source_blocker",
                            "anchor_screen_passed": False,
                        }
                    )
                break

        # The full-window cap applies to the first distinct physical windows
        # surviving the anchor-WCS test. A failed one never promotes a later row.
        anchor_passes = [item for item in screen_queue if item.get("anchor_screen_passed")]
        full_window_order = []
        for proposal in anchor_passes:
            window_id = proposal["window_id"]
            if window_id not in full_window_order:
                full_window_order.append(window_id)
        full_window_cap = int(config.raw["selection"]["max_full_windows"])
        remaining_full_window_cap = max(0, full_window_cap - len(tranche1_windows))
        selected_full_windows = full_window_order[:remaining_full_window_cap]
        for proposal in anchor_passes:
            proposal["full_window_status"] = (
                "selected_for_full_preparation"
                if proposal["window_id"] in selected_full_windows
                else "not_examined_full_window_cap"
            )
        full_window_inventory = []
        candidates = []
        truth_records = []
        for candidate_index, window_id in enumerate(
            selected_full_windows, start=len(tranche1_windows) + 1
        ):
            window_proposals = [
                item for item in anchor_passes if item.get("window_id") == window_id
            ]
            all_window_proposals = [
                item for item in proposals if item.get("window_id") == window_id
            ]
            representative = window_proposals[0]
            window = representative["ordered_rows"]
            metadata_hash = representative["metadata_artifact"]["sha256"]
            query_lookup = {record["sha256"]: record for record in metadata_records.values()}
            caps["candidate_index"] = candidate_index
            record = {
                "window_id": window_id,
                "candidate_index": candidate_index,
                "tranche_origin": "tranche2" if tranche2_mode else "tranche1",
                "ordered_product_identities": [list(observation_identity(row)) for row in window],
                "proposal_indices": [item["proposal_index"] for item in window_proposals],
                "status": "pending",
                "cases": [],
            }
            product_evidence_start = len(caps["product_request_evidence"])
            try:
                observation, prepared, quality = _prepare_window(
                    root,
                    window,
                    query_lookup,
                    phase00,
                    phase02,
                    offline=False,
                    transport=archive_transport,
                    caps=caps,
                )
                obs_path = (
                    root / "data/derived/phase03-object-aware-v1/observations" / f"{window_id}.json"
                )
                if obs_path.exists():
                    existing = validate_phase02_record(
                        json.loads(obs_path.read_text("utf-8")), require_success=True
                    )
                    if existing["temporal_selection"] != observation["temporal_selection"]:
                        raise ObjectAwareCurationError(
                            "existing_object_aware_observation_conflicts"
                        )
                else:
                    atomic_json(obs_path, observation)
                observation_artifact = {
                    "path": obs_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(obs_path)[0],
                    "size_bytes": obs_path.stat().st_size,
                    "kind": "observation_set",
                    "media_type": "application/json",
                }
                starts, mids, ends = _truth_times(prepared)
                record["product_request_evidence"] = caps["product_request_evidence"][
                    product_evidence_start:
                ]
                record.update(
                    {
                        "status": "prepared",
                        "observation_set": observation_artifact,
                        "quality": quality,
                        "exposure_count": len(prepared),
                        "science_product_identities": [
                            list(observation_identity(row)) for row in window
                        ],
                        "mask_product_identities": [
                            list(observation_identity(row)) for row in window
                        ],
                        "metadata_artifact_sha256": metadata_hash,
                        "exposure_quality": [
                            {
                                "exposure_id": item.exposure_id,
                                "usable_fraction": item.quality["usable_fraction"],
                                "source_time_keyword": item.quality["source_time_keyword"],
                            }
                            for item in prepared
                        ],
                    }
                )
                for proposal in window_proposals:
                    if hard_truth_blocker is not None:
                        proposal.update(
                            {
                                "final_status": "not_processed_after_truth_source_or_budget_blocker",
                                "final_failure": {"reason": hard_truth_blocker},
                            }
                        )
                        continue
                    meta_starts, meta_mids, meta_ends = _metadata_times(window)
                    canonical_times = [
                        v for triple in zip(starts, mids, ends, strict=True) for v in triple
                    ]
                    metadata_times = [
                        v
                        for triple in zip(meta_starts, meta_mids, meta_ends, strict=True)
                        for v in triple
                    ]
                    preliminary = proposal["preliminary_truth"]
                    if len(canonical_times) == len(metadata_times) and all(
                        _time_key(a) == _time_key(b)
                        for a, b in zip(canonical_times, metadata_times, strict=True)
                    ):
                        final_rows = preliminary["all_start_mid_end_rows"]
                        observer = preliminary["observer_metadata"]
                        final_source = preliminary["source"]
                        reused_preliminary = True
                    else:
                        try:
                            final_rows, observer, final_source = _request_horizons(
                                discovery_client,
                                root,
                                proposal["object_number"],
                                canonical_times,
                                observer_bytes,
                                observer_evidence,
                            )
                            reused_preliminary = False
                        except DiscoveryRequestError as error:
                            proposal.update(
                                {
                                    "final_status": "unavailable",
                                    "final_failure": {
                                        "type": type(error).__name__,
                                        "reason": str(error)[:400],
                                    },
                                    "metadata_canonical_deltas": [
                                        float((a.tai - b.tai).to_value(u.s))
                                        for a, b in zip(
                                            metadata_times, canonical_times, strict=False
                                        )
                                    ],
                                }
                            )
                            if any(
                                token in str(error)
                                for token in (
                                    "cap",
                                    "deadline",
                                    "byte_budget",
                                    "tls_validation",
                                    "redirect",
                                    "html_or_empty",
                                )
                            ):
                                hard_truth_blocker = str(error)[:400]
                            continue
                        except Exception as error:  # noqa: BLE001 - target/site/time mismatch is a hard truth blocker.
                            proposal.update(
                                {
                                    "final_status": "source_or_observer_blocker",
                                    "final_failure": {
                                        "type": type(error).__name__,
                                        "reason": str(error)[:400],
                                    },
                                }
                            )
                            hard_truth_blocker = str(error)[:400]
                            continue
                    final_by_key = dict(
                        zip(
                            (_time_key(value) for value in canonical_times), final_rows, strict=True
                        )
                    )
                    exposures = []
                    midpoint_rows = []
                    for exposure_index, item in enumerate(prepared):
                        start_row = final_by_key[_time_key(starts[exposure_index])]
                        mid_row = final_by_key[_time_key(mids[exposure_index])]
                        end_row = final_by_key[_time_key(ends[exposure_index])]
                        midpoint_rows.append(mid_row)
                        exposures.append(
                            {
                                "exposure_id": item.exposure_id,
                                "start_utc": utc_time_stamp(
                                    starts[exposure_index], milliseconds=True
                                )
                                + "Z",
                                "midpoint_utc": utc_time_stamp(
                                    mids[exposure_index], milliseconds=True
                                )
                                + "Z",
                                "end_utc": utc_time_stamp(ends[exposure_index], milliseconds=True)
                                + "Z",
                                "start_prediction": start_row,
                                "midpoint_prediction": mid_row,
                                "end_prediction": end_row,
                            }
                        )
                    geometry = _final_geometry(prepared, midpoint_rows, mids, phase02, config)
                    preliminary_screen = proposal["preliminary_truth"]["screen"]
                    magnitudes = [
                        row["predicted_v"]
                        for row in midpoint_rows
                        if row["predicted_v"] is not None
                    ]
                    predicted_v = float(np.median(magnitudes)) if magnitudes else None
                    major = [
                        row["ellipse_major_3sigma_arcsec"]
                        for row in midpoint_rows
                        if row["ellipse_major_3sigma_arcsec"] is not None
                    ]
                    reasons = list(geometry["eligibility_reasons"])
                    if (
                        predicted_v is None
                        or not math.isfinite(predicted_v)
                        or predicted_v > config.raw["selection"]["maximum_predicted_v"]
                    ):
                        reasons.append("predicted_v_missing_or_above_21_5")
                    if (
                        len(major) < 4
                        or max(major, default=math.inf)
                        > config.raw["selection"]["maximum_truth_uncertainty_arcsec_3sigma"]
                    ):
                        reasons.append("truth_uncertainty_missing_or_above_one_arcsec")
                    candidate = {
                        "case_id": _case_id(window),
                        "window_id": window_id,
                        "physical_window_id": window_id,
                        "product_tuple": [list(observation_identity(row)) for row in window],
                        "exposure_identities": [list(observation_identity(row)) for row in window],
                        "detector_filter_night_group": list(representative["physical_group"]),
                        "utc_night": representative["physical_group"][4],
                        "window_start_utc": utc_time_stamp(starts[0], milliseconds=True) + "Z",
                        "pool_hash_rank": proposal["pool_hash_rank"],
                        "object_number": proposal["object_number"],
                        "tranche_origin": proposal.get(
                            "tranche_origin", "tranche2" if tranche2_mode else "tranche1"
                        ),
                        "predicted_v": predicted_v,
                        "speed_arcsec_min": geometry["speed_arcsec_min"],
                        "usable_frames": geometry["unmasked_frames"],
                        "missed_frames": len(prepared) - geometry["unmasked_frames"],
                        "geometric_frames": geometry["geometric_frames"],
                        "mask_lost_frames": geometry["geometric_frames"]
                        - geometry["unmasked_frames"],
                        "product_available_frames": len(prepared),
                        "quality_usable_frames": sum(
                            item.quality["usable_fraction"] >= 0.70 for item in prepared
                        ),
                        "crowded": False,
                        "crowding_fraction": None,
                        "strata": [],
                        "eligibility": {
                            **geometry,
                            "reasons": sorted(set(reasons)),
                            "predicted_v": predicted_v,
                            "preliminary_screen": preliminary_screen,
                            "preliminary_truth_source": preliminary["source"],
                            "final_truth_source": final_source,
                            "preliminary_truth_reused_for_canonical_times": reused_preliminary,
                            "metadata_canonical_time_delta_seconds": [
                                float((a.tai - b.tai).to_value(u.s))
                                for a, b in zip(metadata_times, canonical_times, strict=True)
                            ],
                            "uncertainty_3sigma_arcsec_major_max": max(major) if major else None,
                            "uncertainty_values_available": len(major),
                            "crowding_fraction_window": None,
                        },
                        "observation_set": observation_artifact,
                        "truth_exposures": exposures,
                        "truth_sources": [final_source],
                        "observer_metadata": observer,
                    }
                    proposal.update(
                        {
                            "final_status": "eligible_for_inventory"
                            if not reasons
                            else "final_ineligible",
                            "final_eligibility": candidate["eligibility"],
                            "final_truth_exposures": exposures,
                            "preliminary_truth_reused_for_canonical_times": reused_preliminary,
                        }
                    )
                    record["cases"].append(
                        {
                            "proposal_index": proposal["proposal_index"],
                            "object_number": proposal["object_number"],
                            "status": candidate["eligibility"]["reasons"]
                            and "ineligible"
                            or "eligible_pending_crowding",
                        }
                    )
                    candidates.append(candidate)
                # Use every bounded pool prospect on the shared physical window
                # that had a preliminary trajectory; target pixels are masked
                # out before calculating the invariant background crowding stat.
                trajectories = []
                for exposure_index in range(len(prepared)):
                    trajectories.append(
                        [
                            proposal["preliminary_truth"]["midpoint_rows"][exposure_index]
                            for proposal in all_window_proposals
                            if "preliminary_truth" in proposal
                            and len(proposal["preliminary_truth"]["midpoint_rows"]) == len(prepared)
                        ]
                    )
                crowding = _crowding(prepared, trajectories, config)
                record["crowding"] = crowding
                record["crowding_trajectory_object_count"] = len(
                    [item for item in all_window_proposals if "preliminary_truth" in item]
                )
                record["crowding_missing_proposal_indices"] = [
                    item.get("proposal_index")
                    for item in all_window_proposals
                    if "preliminary_truth" not in item
                ]
                record["crowding_complete"] = not record["crowding_missing_proposal_indices"]
                record["status"] = "prepared"
                full_window_inventory.append(record)
                for candidate in candidates:
                    if candidate["window_id"] == window_id:
                        candidate["crowding_fraction"] = crowding["fraction"]
                        candidate["eligibility"]["crowding_fraction_window"] = crowding["fraction"]
            except Exception as error:  # noqa: BLE001 - preserve each bounded window failure as inventory.
                record.update(
                    {
                        "status": "preparation_failed",
                        "failure": {"type": type(error).__name__, "reason": str(error)[:500]},
                        "product_request_evidence": caps["product_request_evidence"][
                            product_evidence_start:
                        ],
                        "product_transfer_failures": [
                            item
                            for item in transfer_failures
                            if tuple(item.get("identity", []))
                            in {observation_identity(row) for row in window}
                        ],
                    }
                )
                full_window_inventory.append(record)
                for proposal in window_proposals:
                    proposal["full_window_status"] = "preparation_failed"
                    proposal["final_status"] = "unavailable_full_preparation_failed"
            if budget.active_remaining <= 0 or budget.bytes_remaining <= 0:
                hard_truth_blocker = (
                    hard_truth_blocker or "object_aware_campaign_resource_budget_exhausted"
                )
                break

        # Every prepared window participates once in the fixed top-quartile cut,
        # including windows whose objects later fail truth or eligibility.
        prepared_records = [
            item for item in full_window_inventory if item.get("status") == "prepared"
        ]
        all_crowding_complete = bool(prepared_records) and all(
            item.get("crowding_complete") is True for item in prepared_records
        )
        crowd_values = [item["crowding"]["fraction"] for item in prepared_records]
        crowd_cut = float(np.quantile(crowd_values, 0.75)) if crowd_values else None
        for candidate in candidates:
            window_record = next(
                (item for item in prepared_records if item["window_id"] == candidate["window_id"]),
                None,
            )
            fraction = window_record["crowding"]["fraction"] if window_record else None
            candidate["crowded"] = bool(
                crowd_cut is not None and fraction is not None and fraction >= crowd_cut
            )
            candidate["crowding_fraction"] = fraction
            candidate["eligibility"]["crowding_fraction_window"] = fraction
            candidate["eligibility"]["crowding_upper_quartile_cut"] = crowd_cut
            candidate["eligibility"]["crowding_window_count"] = len(prepared_records)
            if not all_crowding_complete:
                candidate["eligibility"]["reasons"] = sorted(
                    {
                        *candidate["eligibility"]["reasons"],
                        "shared_window_crowding_inventory_incomplete",
                    }
                )
                candidate["eligibility"]["crowding_inventory_complete"] = False
            else:
                candidate["eligibility"]["crowding_inventory_complete"] = True
            candidate["strata"] = (
                list(assign_strata(candidate)) if not candidate["eligibility"]["reasons"] else []
            )
            candidate["eligibility"]["stratification_eligible"] = bool(candidate["strata"])
        # Write exact truth records after all window-level crowding evidence is fixed.
        truth_root = root / "data/derived/phase03-object-aware-v1/truth"
        truth_root.mkdir(parents=True, exist_ok=True)
        for candidate in candidates:
            truth = seal_record(
                {
                    "schema_name": "benchmark_truth",
                    "schema_version": 1,
                    "case_id": candidate["case_id"],
                    "window_id": candidate["window_id"],
                    "object_number": candidate["object_number"],
                    "observer": "I41",
                    "observer_metadata": candidate["observer_metadata"],
                    "coordinate_frame": "ICRF",
                    "time_scale": "UTC",
                    "exposures": candidate["truth_exposures"],
                    "sources": [
                        {
                            "artifact": candidate["truth_sources"][0]["artifact"],
                            "request_url": HORIZONS_URL,
                            "request_params": candidate["truth_sources"][0]["request_params"],
                            "request_headers": candidate["truth_sources"][0]["request_headers"],
                            "attempts": candidate["truth_sources"][0]["attempts"],
                        }
                    ],
                    "eligibility": candidate["eligibility"],
                    "strata": candidate["strata"],
                }
            )
            truth_path = truth_root / f"{candidate['case_id']}-{candidate['object_number']}.json"
            if truth_path.exists():
                previous = validate_record(
                    json.loads(truth_path.read_text("utf-8")), "benchmark_truth"
                )
                if previous["record_id"] != truth["record_id"]:
                    raise ObjectAwareCurationError("immutable_truth_record_conflict")
            else:
                atomic_json(truth_path, truth)
            candidate["truth_record"] = truth
            candidate["truth_artifact"] = {
                "path": truth_path.relative_to(root).as_posix(),
                "sha256": sha256_file(truth_path)[0],
                "size_bytes": truth_path.stat().st_size,
                "kind": "benchmark_truth",
                "media_type": "application/json",
            }
            truth_records.append(candidate["truth_artifact"])

        if tranche2_mode:
            truth_records = [*tranche1_truth_artifacts, *truth_records]
        all_candidates = [*tranche1_candidates, *candidates]
        eligible = [item for item in all_candidates if item["strata"]]
        selected = select_object_aware_cases(
            eligible,
            target_cases=config.raw["selection"]["target_cases"],
            minimum_cases=config.raw["selection"]["minimum_cases"],
            minimum_objects=config.raw["selection"]["minimum_objects"],
            minimum_windows=config.raw["selection"]["minimum_windows"],
            minimum_nights=config.raw["selection"]["minimum_utc_nights"],
            minimum_strata=config.raw["selection"]["minimum_strata"],
            minimum_bright_clean=config.raw["selection"]["minimum_bright_clean"],
            max_cases_per_object=config.raw["selection"]["max_cases_per_object"],
            max_cases_per_window=config.raw["selection"]["max_cases_per_window"],
            max_cases_per_night=config.raw["selection"]["max_cases_per_utc_night"],
        )
        bounded_screen_complete = len(
            [
                item
                for item in screen_queue
                if item.get("preliminary_status")
                in {"passed", "screened_ineligible", "unavailable", "source_or_observer_blocker"}
            ]
        ) == len(screen_queue)
        full_windows_complete = len(full_window_inventory) == len(selected_full_windows)
        inventory_complete = (
            bounded_screen_complete and full_windows_complete and hard_truth_blocker is None
        )
        minimums_met = inventory_complete and bool(selected["minimums_met"])
        selected_cases = selected["cases"] if minimums_met else []
        cumulative_full_window_inventory = [*tranche1_windows, *full_window_inventory]
        bundle_root = root / "runs/phase03/object-aware-v1/blind-bundles"
        bundle_root.mkdir(parents=True, exist_ok=True)
        for candidate in selected_cases:
            directory = bundle_root / candidate["case_id"]
            if directory.exists() and any(directory.iterdir()):
                bundle_path = directory / "bundle.json"
                if not bundle_path.is_file():
                    raise ObjectAwareCurationError("existing_blind_bundle_is_incomplete")
                bundle = validate_record(json.loads(bundle_path.read_text("utf-8")), "blind_bundle")
                if bundle["case_id"] != candidate["case_id"]:
                    raise ObjectAwareCurationError("existing_blind_bundle_case_mismatch")
            else:
                bundle = export_bundle(
                    root,
                    directory,
                    json.loads((root / candidate["observation_set"]["path"]).read_text("utf-8")),
                    root / config.raw["engine"]["config_path"],
                    engine_head=source["git_head"],
                    engine_plan_sha256=phase02.values["plan"]["sha256"],
                    case_id=candidate["case_id"],
                )
                atomic_json(directory / "bundle.json", bundle)
            candidate["bundle"] = {
                "path": (directory / "bundle.json").relative_to(root).as_posix(),
                "sha256": sha256_file(directory / "bundle.json")[0],
                "size_bytes": (directory / "bundle.json").stat().st_size,
                "kind": "blind_bundle",
                "media_type": "application/json",
            }
        selection_summary = {
            "target_cases": config.raw["selection"]["target_cases"],
            "eligible_cases": len(eligible),
            "selected_case_ids": [item["case_id"] for item in selected_cases],
            "primary_stratum_counts": selected["primary_stratum_counts"],
            "populated_primary_strata": selected["populated_primary_strata"],
            "unique_objects": selected["unique_objects"],
            "unique_physical_windows": selected["unique_windows"],
            "unique_utc_nights": selected["unique_utc_nights"],
            "bright_clean_cases": selected["bright_clean_cases"],
            "minimums_met": minimums_met,
            "quota_reasons": selected["quota_reasons"],
        }
        if tranche2_mode:
            selection_summary["tranche1_eligible_parent_cases"] = len(tranche1_candidates)
            selection_summary["tranche2_eligible_cases"] = sum(
                bool(item["strata"]) for item in candidates
            )
            selection_summary["selection_applied_to_cumulative_inventory"] = True
        for proposal in proposal_inventory:
            proposal.pop("ordered_rows", None)
        resources = {
            "sbdb_requests": budget.state["logical_requests"]["sbdb"],
            "most_requests": budget.state["logical_requests"]["most"],
            "most_metadata_requests": budget.state["logical_requests"]["most_table"],
            "ibe_requests": budget.state["logical_requests"]["ibe"],
            "horizons_requests": budget.state["logical_requests"]["horizons"],
            "skybot_requests": 0,
            "source_attempts": budget.state["attempts_charged"],
            "source_response_bytes": budget.state["response_bytes_charged"],
            "archive_product_attempts": budget.state["archive_product_attempts_charged"],
            "archive_product_bytes": budget.state["archive_product_bytes_charged"],
            "unique_exposure_pairs": len(budget.state["archive_product_pairs"]),
            "science_product_identities": sum(
                json.loads(item)[-1] == "science"
                for item in budget.state["archive_product_identities"]
            ),
            "mask_product_identities": sum(
                json.loads(item)[-1] == "mask"
                for item in budget.state["archive_product_identities"]
            ),
            "object_window_proposals": len(proposals),
            "anchor_wcs_windows": len(anchor_cache) + (5 if tranche2_mode else 0),
            "full_windows": len(cumulative_full_window_inventory),
            "combined_active_seconds": budget.state["active_seconds_charged"]
            + (time.monotonic() - budget.run_started),
            "blind_wall_seconds": 0.0,
        }
        inventory_status = "success" if minimums_met else "incomplete"
        inventory_body = {
            "schema_name": "benchmark_inventory",
            "schema_version": 4 if tranche2_mode else 3,
            "plan_id": "phase-03",
            "plan_sha256": config.raw["plan"]["sha256"],
            "created_at_utc": _utc(),
            "status": inventory_status,
            "curation_mode": "object_aware_v1",
            "pool_freeze": pool_artifact,
            "discovery": discovery_artifact,
            "discovery_execution_binding": discovery_binding_artifact,
            "discovery_execution_attestation": discovery_attestation_artifact,
            "exposure_exclusion_list": exclusion_artifact,
            "selection_policy": {
                "fixed_pool_and_discovery_parent": True,
                "horizons_proposals_considered": len(screen_queue) + (5 if tranche2_mode else 0),
                "anchor_screened_proposals": sum(
                    bool(item.get("anchor_screen")) for item in screen_queue
                )
                + (5 if tranche2_mode else 0),
                "full_window_cap": config.raw["selection"]["max_full_windows"],
                "crowding_upper_quartile_cut": crowd_cut,
                "crowding_statistic_window_ids": [item["window_id"] for item in prepared_records],
                "crowding_statistic_window_count": len(prepared_records),
                "tranche1_crowding_upper_quartile_cut": (
                    previous_inventory["selection_policy"]["crowding_upper_quartile_cut"]
                    if tranche2_mode
                    else None
                ),
                "tranche1_crowding_statistic_window_ids": (
                    previous_inventory["selection_policy"]["crowding_statistic_window_ids"]
                    if tranche2_mode
                    else []
                ),
                "tranche2_crowding_upper_quartile_cut": crowd_cut,
                "detection_results_consulted": False,
                "target_source_flux_inspected": False,
                "candidate_inventory_complete": inventory_complete,
                "candidate_inventory_stop_reason": hard_truth_blocker,
                "selection": selection_summary,
                "known_object_predictions_used_to_define_discovery": False,
                "scoring_constants_unchanged": True,
            },
            "inventory": [
                {
                    "window": item,
                    "tranche_origin": "tranche1",
                }
                for item in tranche1_windows
            ]
            + [
                {
                    "window": item,
                    "tranche_origin": item.get(
                        "tranche_origin", "tranche2" if tranche2_mode else "tranche1"
                    ),
                }
                for item in full_window_inventory
            ]
            + [
                {
                    "proposal": item,
                    "tranche_origin": item.get(
                        "tranche_origin", "tranche2" if tranche2_mode else "tranche1"
                    ),
                    "selection_reason": next(
                        (
                            reason["reason"]
                            for reason in selected["quota_reasons"]
                            if (
                                reason["case_id"] == item.get("case_id")
                                and reason["object_number"] == item.get("object_number")
                                and reason["window_id"] == item.get("window_id")
                            )
                        ),
                        "not_eligible_or_not_selected",
                    ),
                }
                for item in proposal_inventory
            ],
            "truth_records": truth_records,
            "resource_counters": resources,
            "source_inventory": source["source_inventory"],
        }
        if tranche2_mode:
            inventory_body["previous_inventory"] = previous_inventory_artifact
            inventory_body["tranche_provenance"] = {
                "tranche1_queue": [0, 127],
                "tranche2_queue": [128, 383],
                "historical_r6_immutable": True,
                "tranche1_eligible_cases_carried_forward": len(tranche1_candidates),
                "tranche2_full_windows_prepared": len(full_window_inventory),
                "cumulative_full_window_cap": int(config.raw["selection"]["max_full_windows"]),
            }
        inventory = seal_record(inventory_body)
        inventory_path = output_path or (root / "runs/phase03/object-aware-v1/inventory.json")
        inventory_path = inventory_path.resolve()
        inventory_path.relative_to(root)
        if inventory_path.exists():
            prior = validate_record(
                json.loads(inventory_path.read_text("utf-8")), "benchmark_inventory"
            )
            if prior["record_id"] != inventory["record_id"]:
                raise ObjectAwareCurationError("immutable_object_aware_inventory_conflict")
        else:
            atomic_json(inventory_path, inventory)

        freeze = None
        if minimums_met:
            truth_hash = canonical_sha256(sorted(item["sha256"] for item in truth_records))
            input_hash = canonical_sha256(
                sorted(item["bundle"]["sha256"] for item in selected_cases)
            )
            freeze_body = {
                "schema_name": "benchmark_freeze",
                "schema_version": 4 if tranche2_mode else 3,
                "status": "success",
                "created_at_utc": _utc(),
                "plan_id": "phase-03",
                "plan_sha256": config.raw["plan"]["sha256"],
                "curation_mode": "object_aware_v1",
                "pool_freeze": pool_artifact,
                "discovery": discovery_artifact,
                "discovery_execution_binding": discovery_binding_artifact,
                "discovery_execution_attestation": discovery_attestation_artifact,
                "exposure_exclusion_list": exclusion_artifact,
                "code_head": source["git_head"],
                "code_dirty": source["git_dirty"],
                "source_inventory": source["source_inventory"],
                "environment": environment_identity(root),
                "config_sha256": config.sha256,
                "engine_config_sha256": phase02.source_sha256,
                "cases": [
                    {
                        "case_id": item["case_id"],
                        "window_id": item["window_id"],
                        "bundle": item["bundle"],
                        "truth": item["truth_artifact"],
                        "object_number": item["object_number"],
                        "strata": item["strata"],
                    }
                    for item in selected_cases
                ],
                "truth_sha256": truth_hash,
                "input_sha256": input_hash,
                "minimums_met": True,
                "selection_counts": selection_summary,
                "resource_counters": resources,
            }
            if tranche2_mode:
                freeze_body["previous_inventory"] = previous_inventory_artifact
                freeze_body["tranche_provenance"] = {
                    "tranche1_queue": [0, 127],
                    "tranche2_queue": [128, 383],
                    "historical_r6_immutable": True,
                    "tranche1_eligible_cases_carried_forward": len(tranche1_candidates),
                    "tranche2_full_windows_prepared": len(full_window_inventory),
                    "cumulative_full_window_cap": int(config.raw["selection"]["max_full_windows"]),
                }
            freeze = seal_record(freeze_body)
            freeze_path = root / "runs/phase03/object-aware-v1/freeze.json"
            if freeze_path.exists():
                prior = validate_record(
                    json.loads(freeze_path.read_text("utf-8")), "benchmark_freeze"
                )
                if prior["record_id"] != freeze["record_id"]:
                    raise ObjectAwareCurationError("immutable_object_aware_freeze_conflict")
            else:
                atomic_json(freeze_path, freeze)
        result = {
            "inventory": {
                "path": inventory_path.relative_to(root).as_posix(),
                "sha256": sha256_file(inventory_path)[0],
                "size_bytes": inventory_path.stat().st_size,
            },
            "freeze": None,
            "minimums_met": minimums_met,
            "inventory_complete": inventory_complete,
            "selected_cases": len(selected_cases),
            "eligible_cases": len(eligible),
            "selection_counts": selection_summary,
            "resource_counters": resources,
            "blocker": hard_truth_blocker
            or (None if minimums_met else "object_aware_case_minimum_gate_not_met"),
        }
        if freeze is not None:
            freeze_path = root / "runs/phase03/object-aware-v1/freeze.json"
            result["freeze"] = {
                "path": freeze_path.relative_to(root).as_posix(),
                "sha256": sha256_file(freeze_path)[0],
                "size_bytes": freeze_path.stat().st_size,
            }
        return result
    finally:
        discovery_client.close()
        budget.close()
