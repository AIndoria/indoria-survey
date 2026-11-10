"""Cadence-first known-object discovery and frozen inventory construction.

The cadence population is read-only input.  This controller is intentionally
curator-only and never imports or calls the Phase 02 candidate engine.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from astropy.time import Time, TimeDelta

from indoria.archive.observation_sets import observation_identity
from indoria.benchmark.bundle import export_bundle
from indoria.benchmark.cadence_binding import (
    CAMPAIGN_ROOT,
    FREEZE_PATH,
    POPULATION_COMMITMENT_PATH,
    _read_json,
    validate_private_population_commitment,
)
from indoria.benchmark.cadence_first import (
    ACTIVE_SECONDS_CAP,
    ARCHIVE_PRODUCT_CAP,
    MAX_EXPOSURE_PAIRS,
    MAX_PREPARATIONS,
    MAX_PRODUCT_IDENTITIES,
    RESPONSE_BYTE_CAP,
    load_campaign_config,
    load_roster,
    parse_metadata_csv,
)
from indoria.benchmark.config import BenchmarkConfig
from indoria.benchmark.curate import (
    _crowding,
    _curate_truth_object,
    _prepare_window,
    _truth_times,
    _utc,
)
from indoria.benchmark.schemas import canonical_sha256, seal_record, validate_record
from indoria.benchmark.selection import assign_strata
from indoria.benchmark.truth import (
    HORIZONS_URL,
    SKYBOT_URL,
    HorizonsObserverVerificationError,
    _time_key,
    horizons_params,
    load_i41_observatory_source,
    parse_horizons_ephemeris,
    parse_skybot_response,
    require_horizons_observer,
    skybot_params,
    utc_time_stamp,
)
from indoria.benchmark.truth_client import TruthClient, TruthRequestError
from indoria.config import load_config as load_phase00_config
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json
from indoria.provenance.storage import request_key as phase00_request_key

TRUTH_BUDGET_PATH = CAMPAIGN_ROOT / "execution-budget.json"
INVENTORY_PATH = CAMPAIGN_ROOT / "cadence-first-inventory.json"
FREEZE_B_PATH = CAMPAIGN_ROOT / "freeze-b.json"
_MAG_BINS = ("bright", "mid_bright", "faint", "other")


class CadenceExecutionError(RuntimeError):
    """A cadence-first source, budget, or curation integrity failure."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _request_key(url: str, params: list[tuple[str, str]]) -> str:
    value = json.dumps([url, params], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _schedule_id(window: dict) -> str:
    value = [window["group"], window["ordered_exposure_ids"]]
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[:24]


def _number(value, default=None):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _sky_value(row: dict, *names: str, default=None):
    raw = row.get("raw", {})
    for name in names:
        if name in raw:
            value = _number(raw[name], default)
            if value is not None:
                return value
    return default


def _magnitude_bin(row: dict) -> str:
    value = _sky_value(row, "V (mag)", "VMag (mag)", "Vmag", "V")
    if value is None:
        return "other"
    if value <= 18.5:
        return "bright"
    if value < 19.0:
        return "mid_bright"
    if value <= 21.5:
        return "faint"
    return "other"


def _skybot_motion(raw: dict) -> tuple[float | None, float | None, float | None, float | None]:
    east = _sky_value(raw, "dRA (arcsec/h)", "dRA", "dRA*cosD (arcsec/h)")
    north = _sky_value(raw, "dDEC (arcsec/h)", "dDEC")
    error = _sky_value(raw, "Err (arcsec)", "Err", "Positional error (arcsec)")
    magnitude = _sky_value(raw, "V (mag)", "VMag (mag)", "Vmag", "V")
    return east, north, error, magnitude


def _fit_speed(rows: list[dict], times: list[Time]) -> tuple[float, list[float]]:
    if len(rows) != len(times) or len(rows) < 2:
        raise ValueError("cadence_truth_motion_inputs_invalid")
    coords = SkyCoord(
        ra=[float(row["ra_deg"]) for row in rows] * u.deg,
        dec=[float(row["dec_deg"]) for row in rows] * u.deg,
        frame="icrs",
    )
    origin = SkyCoord(ra=coords.ra[0], dec=coords.dec[0], frame="icrs")
    offset = coords.transform_to(SkyOffsetFrame(origin=origin))
    xy = np.column_stack((offset.lon.to_value(u.arcsec), offset.lat.to_value(u.arcsec)))
    elapsed = np.array([(value.tai - times[0].tai).to_value(u.min) for value in times])
    design = np.column_stack((elapsed, np.ones(len(elapsed))))
    coefficients, *_ = np.linalg.lstsq(design, xy, rcond=None)
    return float(np.hypot(coefficients[0, 0], coefficients[0, 1])), [
        float(coefficients[0, 0]),
        float(coefficients[0, 1]),
    ]


def _selected_times(rows: list[dict]) -> list[Time]:
    result = []
    for row in rows:
        start = Time(float(row["obsjd"]), format="jd", scale="utc")
        result.append(start + TimeDelta(float(row["exptime"]) / 2, format="sec"))
    return result


def _load_source_population(root: Path) -> tuple[dict, dict[str, dict], dict[tuple, dict]]:
    freeze, freeze_artifact = _read_json(root / FREEZE_PATH, root)
    population_path = root / CAMPAIGN_ROOT / "cadence-population.json"
    population, population_artifact = _read_json(population_path, root)
    corpus, corpus_artifact = _read_json(root / CAMPAIGN_ROOT / "ibe-corpus.json", root)
    if (
        freeze.get("status") != "truth_free_frozen_waiting_for_private_remote_commitment"
        or freeze.get("truth_or_detector_outcomes_used") is not False
        or freeze.get("cadence_population", {}).get("sha256") != population_artifact["sha256"]
        or freeze.get("source_corpus", {}).get("sha256") != corpus_artifact["sha256"]
        or population.get("truth_free") is not True
        or population.get("detector_outputs_consulted") is not False
        or len(population.get("frozen_windows", [])) != population.get("frozen_window_count")
    ):
        raise CadenceExecutionError("cadence_population_freeze_invalid")
    rows_by_product: dict[tuple, dict] = {}
    records: dict[str, dict] = {}
    targets: set[tuple] = set()
    for window in population["frozen_windows"]:
        if window.get("status") != "scheduled":
            continue
        for alternative in window["alternatives"]:
            for identity in alternative["product_identities"]:
                targets.add(tuple(str(value) for value in identity))
    for request in corpus["requests"]:
        if request.get("status") != "complete_nonempty":
            raise CadenceExecutionError("cadence_ibe_corpus_not_complete")
        response = request.get("response")
        if not isinstance(response, dict):
            raise CadenceExecutionError("cadence_ibe_response_artifact_missing")
        path = root / response["path"]
        if path.is_symlink():
            raise CadenceExecutionError("cadence_ibe_response_artifact_symlink_rejected")
        try:
            path = path.resolve(strict=True)
            path.relative_to(root.resolve())
        except (OSError, ValueError) as error:
            raise CadenceExecutionError("cadence_ibe_response_artifact_path_invalid") from error
        if sha256_file(path) != (response["sha256"], response["size_bytes"]):
            raise CadenceExecutionError("cadence_ibe_response_artifact_mismatch")
        key = _cadence_group_key(request["utc_date"], int(request["field_id"]))
        parsed = parse_metadata_csv(path.read_bytes(), key)
        for row in parsed:
            identity = tuple(str(value) for value in observation_identity(row))
            if identity in targets:
                previous = rows_by_product.get(identity)
                if previous is not None and previous != row:
                    raise CadenceExecutionError("cadence_metadata_product_identity_conflict")
                rows_by_product[identity] = row
        evidence = request["request_evidence"]
        record = {
            "relative_path": response["path"],
            "sha256": response["sha256"],
            "size_bytes": response["size_bytes"],
            "request_url": evidence["request_url"],
            "request_params": [tuple(pair) for pair in request["request_params"]],
            "request_evidence": evidence,
        }
        records[response["sha256"]] = record
    missing = targets - set(rows_by_product)
    if missing:
        raise CadenceExecutionError("cadence_population_product_row_missing")
    return (
        {
            "freeze": freeze,
            "freeze_artifact": freeze_artifact,
            "population": population,
            "population_path": population_path,
            "corpus": corpus,
            "corpus_artifact": corpus_artifact,
        },
        records,
        rows_by_product,
    )


def _cadence_group_key(utc_date: str, field_id: int):
    from indoria.benchmark.cadence_first import CadenceGroupKey

    return CadenceGroupKey(utc_date, field_id)


def _window_rows(window: dict, alternative: dict, rows_by_product: dict[tuple, dict]) -> list[dict]:
    identities = [
        tuple(str(value) for value in identity) for identity in alternative["product_identities"]
    ]
    if len(identities) != 6 or len(set(identities)) != 6:
        raise CadenceExecutionError("cadence_alternative_exposure_identity_invalid")
    rows = [rows_by_product.get(identity) for identity in identities]
    if any(row is None for row in rows):
        raise CadenceExecutionError("cadence_alternative_row_unavailable")
    if (
        [int(row["expid"]) for row in rows] != window["ordered_exposure_ids"]
        or any(row["filtercode"] != "zr" for row in rows)
        or any(int(row["ccdid"]) != alternative["ccdid"] for row in rows)
        or any(int(row["qid"]) != alternative["qid"] for row in rows)
    ):
        raise CadenceExecutionError("cadence_alternative_identity_or_filter_mismatch")
    return rows


def _metadata_records_by_rows(root: Path, population: dict) -> tuple[dict, dict[tuple, dict]]:
    corpus = json.loads((root / CAMPAIGN_ROOT / "ibe-corpus.json").read_text("utf-8"))
    records = {}
    request_by_date_field = {
        (row["utc_date"], int(row["field_id"])): row for row in corpus["requests"]
    }
    row_parent = {}
    # Source rows were hash checked by _load_source_population; restrict the retained
    # parent lookup to frozen schedule products only.
    for window in population["frozen_windows"]:
        for alternative in window.get("alternatives", []):
            request = request_by_date_field[(window["group"][0], int(window["group"][1]))]
            response = request["response"]
            digest = response["sha256"]
            if digest not in records:
                evidence = request["request_evidence"]
                params = {str(key): str(value) for key, value in request["request_params"]}
                projected_evidence = {
                    "request_url": evidence["request_url"],
                    "canonical_params": params,
                    "request_key": phase00_request_key(evidence["request_url"], params),
                    "cache_hit": True,
                    "source_service": "irsa_ztf",
                    "url": evidence["url"],
                    "status": int(evidence["status"]),
                    "response_headers": evidence["response_headers"],
                    "retrieved_at_utc": evidence["retrieved_at_utc"],
                    "attempts": [],
                }
                records[digest] = artifact_record(
                    root / response["path"],
                    root,
                    kind="metadata_csv",
                    media_type="text/csv",
                    source_service="irsa_ztf",
                    request_url=evidence["request_url"],
                    request_params=params,
                    retrieved_at_utc=evidence["retrieved_at_utc"],
                    request_evidence=projected_evidence,
                )
            for identity in alternative["product_identities"]:
                normalized = tuple(str(value) for value in identity)
                typed = (
                    str(identity[0]),
                    int(identity[1]),
                    int(identity[2]),
                    int(identity[3]),
                    str(identity[4]),
                )
                row_parent[normalized] = records[digest]
                row_parent[typed] = records[digest]
    return records, row_parent


def _skybot_params_for_window(
    window: dict, roster_by_key: dict, rows_by_product: dict
) -> tuple[list[tuple[str, str]], float, Time]:
    date, field_id, _filter = window["group"]
    roster = roster_by_key[(date, int(field_id))]
    field_center = SkyCoord(
        ra=float(roster["ra_deg"]) * u.deg, dec=float(roster["dec_deg"]) * u.deg
    )
    all_rows = []
    for alternative in window["alternatives"]:
        all_rows.extend(_window_rows(window, alternative, rows_by_product))
    midpoints = _selected_times(_window_rows(window, window["alternatives"][0], rows_by_product))
    epoch = midpoints[0] + (midpoints[-1] - midpoints[0]) / 2
    maximum_center = max(
        float(
            field_center.separation(
                SkyCoord(ra=float(row["ra"]) * u.deg, dec=float(row["dec"]) * u.deg)
            ).deg
        )
        for row in all_rows
    )
    farthest_minutes = max(abs((value.tai - epoch.tai).to_value(u.min)) for value in midpoints)
    radius = maximum_center + 1.0 + (30.0 / 3600.0) * farthest_minutes + 0.25
    if not math.isfinite(radius) or radius > 10.0:
        raise CadenceExecutionError("cadence_skybot_cone_exceeds_frozen_ten_degree_cap")
    params = skybot_params(
        epoch, float(roster["ra_deg"]), float(roster["dec_deg"]), radius, maximum_radius_deg=10.0
    )
    return params, radius, epoch


def _broad_compatibility(
    hit: dict, alternatives: list[dict], rows_for_alt: list[list[dict]], mids: list[Time]
) -> dict:
    east, north, position_error, _magnitude = _skybot_motion(hit)
    # The fixed prefilter adds the documented 0.35-degree geometric envelope
    # to a reported error (with a 60-arcsecond floor). If the error is missing,
    # the PlanDoc's explicit substitute is 0.25 degrees.
    base_radius = (
        max(position_error, 60.0) * u.arcsec if position_error is not None else 0.25 * u.deg
    )
    compatible = []
    for alternative, rows in zip(alternatives, rows_for_alt, strict=True):
        center = SkyCoord(
            ra=[float(row["ra"]) for row in rows] * u.deg,
            dec=[float(row["dec"]) for row in rows] * u.deg,
        )
        origin = SkyCoord(ra=float(hit["ra_deg"]) * u.deg, dec=float(hit["dec_deg"]) * u.deg)
        projected = []
        for timestamp in mids:
            hours = (timestamp.tai - hit["epoch"].tai).to_value(u.hour)
            if east is None or north is None:
                propagated = origin
                expansion = 30.0 * 60.0 * abs(hours) * u.arcsec
            else:
                frame = SkyOffsetFrame(origin=origin)
                propagated = SkyCoord(
                    lon=east * hours * u.arcsec, lat=north * hours * u.arcsec, frame=frame
                ).transform_to("icrs")
                expansion = 0 * u.arcsec
            distance = float(propagated.separation(center[len(projected)]).to_value(u.arcsec))
            threshold = 0.35 * u.deg + base_radius + expansion
            projected.append(
                {
                    "separation_arcsec": distance,
                    "threshold_arcsec": float(threshold.to_value(u.arcsec)),
                    "compatible": bool(distance <= threshold.to_value(u.arcsec)),
                }
            )
        indices = [index for index, value in enumerate(projected) if value["compatible"]]
        span = (
            (mids[indices[-1]].tai - mids[indices[0]].tai).to_value(u.min)
            if len(indices) >= 2
            else 0.0
        )
        if len(indices) >= 4 and span >= 20.0:
            distances = [projected[index]["separation_arcsec"] for index in indices]
            compatible.append(
                {
                    "alternative": alternative,
                    "frames": len(indices),
                    "span_minutes": float(span),
                    "median_distance_arcsec": float(np.median(distances)),
                    "projected": projected,
                }
            )
    compatible.sort(
        key=lambda value: (
            -value["frames"],
            value["median_distance_arcsec"],
            int(value["alternative"]["ccdid"]),
            int(value["alternative"]["qid"]),
        )
    )
    return {
        "alternatives": compatible,
        "missing_motion": east is None or north is None,
        "position_error_arcsec": position_error,
    }


def _rank_skybot_hits(
    hits: list[dict],
    alternatives: list[dict],
    rows_for_alt: list[list[dict]],
    mids: list[Time],
    epoch: Time,
) -> list[dict]:
    candidates = []
    for raw_hit in hits:
        hit = {**raw_hit, "epoch": epoch}
        compatibility = _broad_compatibility(hit, alternatives, rows_for_alt, mids)
        if not compatibility["alternatives"]:
            continue
        hit["broad_compatibility"] = compatibility
        hit["magnitude_bin"] = _magnitude_bin(hit)
        hit["skybot_v_magnitude"] = _sky_value(hit, "V (mag)", "VMag (mag)", "Vmag", "V")
        candidates.append(hit)
    candidates.sort(
        key=lambda hit: (
            -max(item["frames"] for item in hit["broad_compatibility"]["alternatives"]),
            hit["broad_compatibility"]["alternatives"][0]["median_distance_arcsec"],
            int(hit["number"]),
        )
    )
    return candidates


def _shortlist_ranked_skybot_hits(candidates: list[dict]) -> list[dict]:
    chosen = []
    chosen_numbers = set()
    for bin_name in _MAG_BINS:
        in_bin = [hit for hit in candidates if hit["magnitude_bin"] == bin_name]
        for hit in in_bin[:2]:
            chosen.append(hit)
            chosen_numbers.add(hit["number"])
    for hit in candidates:
        if len(chosen) >= 8:
            break
        if hit["number"] not in chosen_numbers:
            chosen.append(hit)
            chosen_numbers.add(hit["number"])
    chosen.sort(
        key=lambda hit: (
            _MAG_BINS.index(hit["magnitude_bin"]),
            -max(item["frames"] for item in hit["broad_compatibility"]["alternatives"]),
            hit["broad_compatibility"]["alternatives"][0]["median_distance_arcsec"],
            int(hit["number"]),
        )
    )
    return chosen


def _shortlist_skybot_hits(
    hits: list[dict],
    alternatives: list[dict],
    rows_for_alt: list[list[dict]],
    mids: list[Time],
    epoch: Time,
) -> list[dict]:
    return _shortlist_ranked_skybot_hits(
        _rank_skybot_hits(hits, alternatives, rows_for_alt, mids, epoch)
    )


def _serialize_skybot_hit(hit: dict) -> dict:
    """Project a parsed hit without the internal Astropy epoch object."""
    return {
        "number": int(hit["number"]),
        "name": str(hit.get("name", "")),
        "ra_deg": float(hit["ra_deg"]),
        "dec_deg": float(hit["dec_deg"]),
        "raw": hit.get("raw", {}),
        "magnitude_bin": hit.get("magnitude_bin", _magnitude_bin(hit)),
        "skybot_v_magnitude": hit.get(
            "skybot_v_magnitude", _sky_value(hit, "V (mag)", "VMag (mag)", "Vmag", "V")
        ),
        "broad_compatibility": hit.get("broad_compatibility"),
    }


def _serialize_stage_b(row: dict) -> dict:
    result = {key: value for key, value in row.items() if key != "skybot_row"}
    if row.get("skybot_row") is not None:
        result["skybot_row"] = _serialize_skybot_hit(row["skybot_row"])
    return result


def _serialize_inventory_candidate(candidate: dict) -> dict:
    retained = (
        "case_id",
        "window_id",
        "physical_window_id",
        "product_tuple",
        "exposure_identities",
        "detector_filter_night_group",
        "utc_night",
        "window_start_utc",
        "object_number",
        "predicted_v",
        "speed_arcsec_min",
        "usable_frames",
        "missed_frames",
        "crowded",
        "crowding_fraction",
        "crowding_fraction_case_diagnostic",
        "crowding_fraction_window",
        "strata",
        "eligibility",
        "observation_set",
        "truth_artifact",
        "bundle",
        "preparation_id",
        "alternative_rank",
        "magnitude_bin",
        "inventory_window_case",
    )
    return {key: candidate[key] for key in retained if key in candidate}


def _preliminary_geometry(rows: list[dict], mids_truth: list[dict], mids: list[Time]) -> list[dict]:
    eligible = []
    centers = SkyCoord(
        ra=[float(row["ra"]) for row in rows] * u.deg,
        dec=[float(row["dec"]) for row in rows] * u.deg,
    )
    coords = SkyCoord(
        ra=[float(row["ra_deg"]) for row in mids_truth] * u.deg,
        dec=[float(row["dec_deg"]) for row in mids_truth] * u.deg,
    )
    for index in range(len(rows)):
        distance = float(coords[index].separation(centers[index]).to_value(u.deg))
        eligible.append(
            {"index": index, "distance_deg": distance, "inside_0_35deg_proxy": distance <= 0.35}
        )
    indices = [row["index"] for row in eligible if row["inside_0_35deg_proxy"]]
    span = (
        (mids[indices[-1]].tai - mids[indices[0]].tai).to_value(u.min) if len(indices) >= 2 else 0.0
    )
    if len(indices) < 4 or span < 20.0:
        return []
    distances = [eligible[index]["distance_deg"] for index in indices]
    return [
        {
            "compatible_frames": len(indices),
            "span_minutes": float(span),
            "median_distance_deg": float(np.median(distances)),
            "per_exposure": eligible,
        }
    ]


def _select_cadence_cases(cases: list[dict], selection: dict) -> dict:
    """Apply the frozen cadence-first quota order and independence constraints."""
    priority = ("slow", "fast", "faint", "crowded", "incomplete", "bright_clean")
    ordered = sorted(
        cases,
        key=lambda item: (
            item["window_start_utc"],
            int(item["object_number"]),
            tuple(tuple(str(v) for v in row) for row in item["product_tuple"]),
        ),
    )
    primary = {
        id(item): next((tag for tag in priority if tag in item.get("strata", [])), None)
        for item in ordered
    }
    selected = []
    reasons = {}
    object_counts, object_nights, nights = {}, {}, {}
    physical_windows, exact_groups, exposures = set(), set(), set()
    counts = {tag: 0 for tag in priority}

    def rejection(item):
        number, night = int(item["object_number"]), str(item["utc_night"])
        if object_counts.get(number, 0) >= int(selection["max_cases_per_object"]):
            return "object_case_cap"
        if night in object_nights.get(number, set()):
            return "repeated_object_must_use_different_utc_night"
        if item["physical_window_id"] in physical_windows:
            return "physical_window_case_cap"
        if nights.get(night, 0) >= int(selection["max_cases_per_night"]):
            return "utc_night_case_cap"
        if tuple(item["detector_filter_night_group"]) in exact_groups:
            return "detector_filter_night_case_cap"
        ids = {tuple(value) for value in item["exposure_identities"]}
        if ids & exposures:
            return "overlapping_exposure_identity"
        return None

    def add(item, tag):
        selected.append(item)
        counts[tag] += 1
        number, night = int(item["object_number"]), str(item["utc_night"])
        object_counts[number] = object_counts.get(number, 0) + 1
        object_nights.setdefault(number, set()).add(night)
        nights[night] = nights.get(night, 0) + 1
        physical_windows.add(item["physical_window_id"])
        exact_groups.add(tuple(item["detector_filter_night_group"]))
        exposures.update(tuple(value) for value in item["exposure_identities"])
        reasons[id(item)] = "selected"

    for tag in priority:
        for item in ordered:
            if (
                primary[id(item)] != tag
                or counts[tag] >= 2
                or len(selected) >= int(selection["target_cases"])
            ):
                continue
            issue = rejection(item)
            if issue:
                reasons[id(item)] = issue
            else:
                add(item, tag)
    while len(selected) < int(selection["target_cases"]):
        progressed = False
        for tag in priority:
            if len(selected) >= int(selection["target_cases"]):
                break
            if counts[tag] >= 3:
                continue
            while counts[tag] < 3:
                item = next(
                    (
                        candidate
                        for candidate in ordered
                        if primary[id(candidate)] == tag and id(candidate) not in reasons
                    ),
                    None,
                )
                if item is None:
                    break
                issue = rejection(item)
                if issue:
                    reasons[id(item)] = issue
                    continue
                add(item, tag)
                progressed = True
                break
        if not progressed:
            break
    for item in ordered:
        reasons.setdefault(id(item), "quota_not_filled")
    unique_objects = {int(item["object_number"]) for item in selected}
    unique_windows = {item["physical_window_id"] for item in selected}
    unique_nights = {item["utc_night"] for item in selected}
    populated = {primary[id(item)] for item in selected}
    bright_count = sum("bright_clean" in item["strata"] for item in selected)
    minimums_met = (
        len(selected) >= int(selection["minimum_cases"])
        and len(unique_objects) >= int(selection["minimum_objects"])
        and len(unique_windows) >= int(selection["minimum_windows"])
        and len(unique_nights) >= int(selection["minimum_nights"])
        and len(populated) >= int(selection["minimum_strata"])
        and bright_count >= int(selection["minimum_bright_clean"])
    )
    return {
        "cases": selected,
        "selection_counts": {
            "cases": len(selected),
            "objects": len(unique_objects),
            "windows": len(unique_windows),
            "nights": len(unique_nights),
            "primary_strata": sorted(populated),
            "primary_stratum_counts": counts,
            "bright_clean_cases": bright_count,
        },
        "minimums_met": minimums_met,
        "quota_reasons": [
            {
                "case_id": item["case_id"],
                "object_number": int(item["object_number"]),
                "window_id": item["window_id"],
                "reason": reasons[id(item)],
            }
            for item in ordered
        ],
    }


class CadenceExecutionBudget:
    """One persistent ledger shared by truth requests and archive preparation."""

    def __init__(self, root: Path, source_info: dict):
        self.root = root.resolve()
        self.path = self.root / TRUTH_BUDGET_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.path.parent / "execution.lock").open("a+b")
        try:
            fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock_file.close()
            raise CadenceExecutionError("cadence_execution_already_active") from error
        self.run_started = time.monotonic()
        if self.path.exists():
            self.state = json.loads(self.path.read_text("utf-8"))
            self._recover()
            self._validate(source_info)
            self.state["active_run_started_utc"] = _utc_now()
            self.save()
        else:
            source_freeze = source_info["freeze"]
            self.state = {
                "schema_name": "phase03_cadence_first_execution_budget",
                "schema_version": 1,
                "campaign_id": "phase03-cadence-first-v1",
                "plan_sha256": source_freeze["plan_sha256"],
                "config_sha256": source_freeze["config_sha256"],
                "cadence_freeze_sha256": source_info["freeze_artifact"]["sha256"],
                "code_head": source_freeze["code_head"],
                "logical_requests": {"ibe": 123, "skybot": 0, "horizons": 0},
                "source_response_bytes_charged": int(
                    source_freeze["counters"]["source_response_bytes"]
                ),
                "archive_product_pairs": [],
                "archive_product_identities": [],
                "archive_product_attempts_charged": 0,
                "archive_product_bytes_charged": 0,
                "archive_product_in_flight_allowance": 0,
                "archive_product_in_flight_bytes": 0,
                "active_seconds_charged": float(source_freeze["counters"]["active_seconds"]),
                "last_request_start_utc": self._prior_request_start(),
                "active_run_started_utc": _utc_now(),
                "operations": {},
                "limitations": [],
            }
            self.save()
        self.run_started = time.monotonic()

    def _prior_request_start(self):
        path = self.root / CAMPAIGN_ROOT / "campaign-budget.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text("utf-8")).get("last_request_start_utc")
        except (OSError, json.JSONDecodeError):
            return None

    def _recover(self):
        started = self.state.get("active_run_started_utc")
        if started is not None:
            try:
                stamp = datetime.fromisoformat(started)
                elapsed = max(0.0, (datetime.now(UTC) - stamp.astimezone(UTC)).total_seconds())
            except (TypeError, ValueError):
                elapsed = ACTIVE_SECONDS_CAP
            self.state["active_seconds_charged"] += elapsed
            for operation in self.state.get("operations", {}).values():
                if operation.get("status") == "in_flight":
                    operation["status"] = "interrupted_unknown_consumption"
                    operation["failure"] = "interrupted; logical slot remains charged"
                    self.state["source_response_bytes_charged"] += operation.get(
                        "unknown_byte_allowance", 0
                    )
                    operation["bytes_charged"] = operation.get("unknown_byte_allowance", 0)
            allowance = int(self.state.get("archive_product_in_flight_allowance", 0))
            received = int(self.state.get("archive_product_in_flight_bytes", 0))
            if allowance:
                self.state["archive_product_bytes_charged"] += max(0, allowance - received)
                self.state["limitations"].append(
                    {
                        "code": "interrupted_archive_product_charged_to_remaining_allowance",
                        "bytes": max(0, allowance - received),
                    }
                )
                self.state["archive_product_in_flight_allowance"] = 0
                self.state["archive_product_in_flight_bytes"] = 0
            self.state["active_run_started_utc"] = None
            self.save()

    def _validate(self, source_info):
        freeze = source_info["freeze"]
        if (
            self.state.get("schema_name") != "phase03_cadence_first_execution_budget"
            or self.state.get("campaign_id") != "phase03-cadence-first-v1"
            or self.state.get("plan_sha256") != freeze["plan_sha256"]
            or self.state.get("config_sha256") != freeze["config_sha256"]
            or self.state.get("cadence_freeze_sha256") != source_info["freeze_artifact"]["sha256"]
            or self.state.get("code_head") != freeze["code_head"]
            or self.state.get("logical_requests", {}).get("ibe") != 123
        ):
            raise CadenceExecutionError("cadence_execution_budget_parent_mismatch")
        if self.state["source_response_bytes_charged"] > RESPONSE_BYTE_CAP:
            raise CadenceExecutionError("cadence_source_response_byte_cap_exhausted")
        if self.state["archive_product_bytes_charged"] > ARCHIVE_PRODUCT_CAP:
            raise CadenceExecutionError("cadence_archive_product_byte_cap_exhausted")
        if self.state["active_seconds_charged"] >= ACTIVE_SECONDS_CAP:
            raise CadenceExecutionError("cadence_active_time_cap_exhausted")
        logical = self.state.get("logical_requests", {})
        if (
            type(logical.get("ibe")) is not int
            or logical["ibe"] != 123
            or type(logical.get("skybot")) is not int
            or not 0 <= logical["skybot"] <= 123
            or type(logical.get("horizons")) is not int
            or not 0 <= logical["horizons"] <= 1048
            or len(self.state.get("archive_product_pairs", [])) > MAX_EXPOSURE_PAIRS
            or len(self.state.get("archive_product_identities", [])) > MAX_PRODUCT_IDENTITIES
            or self.state.get("archive_product_attempts_charged", 0) > MAX_PRODUCT_IDENTITIES * 3
            or self.state.get("archive_product_in_flight_allowance", 0) > ARCHIVE_PRODUCT_CAP
            or len(set(self.state.get("archive_product_pairs", [])))
            != len(self.state.get("archive_product_pairs", []))
            or len(set(self.state.get("archive_product_identities", [])))
            != len(self.state.get("archive_product_identities", []))
        ):
            raise CadenceExecutionError("cadence_execution_budget_counter_invalid")
        operations = self.state.get("operations", {})
        if not isinstance(operations, dict):
            raise CadenceExecutionError("cadence_execution_budget_operation_invalid")
        operation_counts = {"skybot": 0, "horizons": 0}
        for operation in operations.values():
            key = operation.get("request_key") if isinstance(operation, dict) else None
            if (
                not isinstance(operation, dict)
                or operation.get("service") not in operation_counts
                or not isinstance(key, str)
                or len(key) != 64
                or any(char not in "0123456789abcdef" for char in key)
                or type(operation.get("bytes_charged")) is not int
                or operation["bytes_charged"] < 0
            ):
                raise CadenceExecutionError("cadence_execution_budget_operation_invalid")
            operation_counts[operation["service"]] += 1
        if any(operation_counts[key] != logical[key] for key in operation_counts):
            raise CadenceExecutionError("cadence_execution_budget_logical_count_mismatch")

    def save(self):
        atomic_json(self.path, self.state)

    @property
    def active_remaining(self):
        return max(
            0.0,
            ACTIVE_SECONDS_CAP
            - self.state["active_seconds_charged"]
            - (time.monotonic() - self.run_started),
        )

    @property
    def source_bytes_remaining(self):
        return max(0, RESPONSE_BYTE_CAP - self.state["source_response_bytes_charged"])

    @property
    def archive_bytes_remaining(self):
        return max(0, ARCHIVE_PRODUCT_CAP - self.state["archive_product_bytes_charged"])

    async def wait_request_start(self):
        if self.active_remaining <= 0:
            raise CadenceExecutionError("cadence_active_time_cap_exhausted")
        previous = self.state.get("last_request_start_utc")
        if previous:
            dt = datetime.fromisoformat(previous)
            delay = 1.0 - (datetime.now(UTC) - dt.astimezone(UTC)).total_seconds()
            if delay > 0:
                if delay >= self.active_remaining:
                    raise CadenceExecutionError("cadence_active_time_cap_exhausted")
                await asyncio.sleep(delay)
        self.state["last_request_start_utc"] = _utc_now()
        self.save()

    def reserve_truth(
        self,
        operation_id: str,
        service: str,
        request_key: str,
        url: str,
        params: list[tuple[str, str]],
    ):
        existing = self.state["operations"].get(operation_id)
        if existing:
            if existing.get("request_key") != request_key or existing.get("service") != service:
                raise CadenceExecutionError("cadence_truth_operation_identity_conflict")
            return existing
        limit = {"skybot": 123, "horizons": 1048}[service]
        if self.state["logical_requests"][service] >= limit:
            raise CadenceExecutionError(f"cadence_{service}_logical_request_cap_exhausted")
        if self.active_remaining <= 0 or self.source_bytes_remaining <= 0:
            raise CadenceExecutionError("cadence_source_budget_exhausted")
        self.state["logical_requests"][service] += 1
        self.state["operations"][operation_id] = {
            "service": service,
            "request_key": request_key,
            "request_url": url,
            "request_params": [list(pair) for pair in params],
            "status": "in_flight",
            "transport_started": False,
            "unknown_byte_allowance": min(15 * 1024**2, self.source_bytes_remaining),
            "bytes_charged": 0,
            "request_evidence": None,
        }
        self.save()
        return self.state["operations"][operation_id]

    def finish_truth(self, operation_id: str, evidence: dict | None, failure: str | None = None):
        operation = self.state["operations"][operation_id]
        attempts = evidence.get("attempts", []) if isinstance(evidence, dict) else []
        byte_count = sum(
            int(attempt.get("bytes", 0))
            for attempt in attempts
            if type(attempt.get("bytes", 0)) is int
        )
        if evidence and evidence.get("cache_hit"):
            byte_count = 0
        if failure is not None and evidence is None and operation.get("transport_started") is True:
            # A transport abort before the client writes attempt evidence leaves
            # response bytes unknowable. Charge the full pre-reserved allowance.
            byte_count = int(operation.get("unknown_byte_allowance", 0))
        operation["bytes_charged"] = byte_count
        operation["request_evidence"] = evidence
        operation["status"] = "complete" if failure is None else "failed"
        if failure is not None:
            operation["failure"] = failure[:500]
        self.state["source_response_bytes_charged"] += byte_count
        if self.state["source_response_bytes_charged"] > RESPONSE_BYTE_CAP:
            self.save()
            raise CadenceExecutionError("cadence_source_response_byte_cap_exhausted")
        self.save()

    def reserve_archive_product_identity(self, identity: tuple, product_kind: str | None):
        pair_key = json.dumps(list(identity), separators=(",", ":"))
        if pair_key not in self.state["archive_product_pairs"]:
            if len(self.state["archive_product_pairs"]) >= MAX_EXPOSURE_PAIRS:
                raise CadenceExecutionError("cadence_unique_exposure_pair_cap_exhausted")
            self.state["archive_product_pairs"].append(pair_key)
        product_key = (
            json.dumps([*identity, product_kind], separators=(",", ":")) if product_kind else None
        )
        if product_key and product_key not in self.state["archive_product_identities"]:
            if len(self.state["archive_product_identities"]) >= MAX_PRODUCT_IDENTITIES:
                raise CadenceExecutionError("cadence_unique_product_identity_cap_exhausted")
            self.state["archive_product_identities"].append(product_key)
        self.save()

    def begin_archive_product_attempt(self, response_limit: int):
        allowance = min(response_limit, self.archive_bytes_remaining)
        if allowance <= 0:
            raise CadenceExecutionError("cadence_archive_product_byte_cap_exhausted")
        self.state["archive_product_attempts_charged"] += 1
        self.state["archive_product_in_flight_allowance"] = allowance
        self.state["archive_product_in_flight_bytes"] = 0
        self.save()

    def add_archive_product_bytes(self, count: int):
        if type(count) is not int or count < 0:
            raise CadenceExecutionError("cadence_archive_product_byte_accounting_invalid")
        self.state["archive_product_bytes_charged"] += count
        self.state["archive_product_in_flight_bytes"] += count
        if (
            self.state["archive_product_bytes_charged"] > ARCHIVE_PRODUCT_CAP
            or self.state["archive_product_in_flight_bytes"]
            > self.state["archive_product_in_flight_allowance"]
        ):
            self.save()
            raise CadenceExecutionError("cadence_archive_product_byte_cap_exhausted")
        self.save()

    def finish_archive_product_attempt(self):
        self.state["archive_product_in_flight_allowance"] = 0
        self.state["archive_product_in_flight_bytes"] = 0
        self.save()

    def close(self):
        self.state["active_seconds_charged"] += max(0.0, time.monotonic() - self.run_started)
        self.state["active_run_started_utc"] = None
        self.save()
        fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_UN)
        self.lock_file.close()


class BudgetedTruthClient:
    def __init__(self, client: TruthClient, budget: CadenceExecutionBudget):
        self.client = client
        self.budget = budget
        self.evidence = []
        self.current_operation_id = None

    def request(self, operation_id: str, url: str, params: list[tuple[str, str]]):
        self.current_operation_id = operation_id
        return self.get(url, params)

    def get(self, url: str, params: list[tuple[str, str]]):
        operation_id = self.current_operation_id or f"request/{_request_key(url, params)}"
        request_key = _request_key(url, params)
        service = "skybot" if url == SKYBOT_URL else "horizons"
        existing = self.budget.reserve_truth(operation_id, service, request_key, url, params)
        if existing["status"] in ("complete", "failed", "interrupted_unknown_consumption"):
            evidence = existing.get("request_evidence")
            if existing["status"] != "complete":
                raise TruthRequestError(existing.get("failure", "truth_request_was_not_completed"))
            if evidence is None:
                raise CadenceExecutionError("completed_truth_operation_missing_evidence")
            self.evidence.append(evidence)
            path = Path(evidence["response_path"]) if evidence.get("response_path") else None
            return (self.budget.root / path if path and not path.is_absolute() else path), evidence
        evidence_count = len(self.client.evidence)
        request_count_before = self.client.request_count
        try:
            asyncio.run(self.budget.wait_request_start())
            # The shared gate above also covers ArchiveClient starts and the
            # preceding IBE run. Reset the transport-local gate to avoid a
            # second one-second delay after the campaign gate has slept.
            self.client.started = []
            path, evidence = self.client.get(url, params)
            self.budget.finish_truth(operation_id, evidence)
            self.evidence.append(evidence)
            return path, evidence
        except Exception as error:
            existing["transport_started"] = self.client.request_count > request_count_before
            evidence = (
                self.client.evidence[-1] if len(self.client.evidence) > evidence_count else None
            )
            if evidence is not None:
                evidence = {
                    **evidence,
                    "request_key": request_key,
                    "request_url": url,
                    "request_params": params,
                }
            self.budget.finish_truth(operation_id, evidence, str(error))
            if evidence is not None:
                self.evidence.append(evidence)
            raise

    def close(self):
        self.client.close()


def _horizons_preliminary(
    truth_client: BudgetedTruthClient,
    root: Path,
    object_number: int,
    times: list[Time],
    observer_bytes: bytes,
    observer_evidence: dict,
    operation_id: str,
) -> tuple[list[dict], dict, dict]:
    unique = {_time_key(value): value.utc for value in times}
    requested = sorted(unique.values(), key=lambda value: float(value.tai.jd1 + value.tai.jd2))
    params = horizons_params(object_number, requested)
    path, evidence = truth_client.request(operation_id, HORIZONS_URL, params)
    if path is None:
        raise CadenceExecutionError("horizons_response_body_missing")
    body = path.read_bytes()
    observer = require_horizons_observer(
        body, source_bytes=observer_bytes, source_evidence=observer_evidence
    )
    rows = parse_horizons_ephemeris(body, expected_number=object_number, requested_utc=requested)
    by_key = dict(zip((_time_key(value) for value in requested), rows, strict=True))
    artifact = {
        "path": evidence["response_path"],
        "sha256": evidence["response_sha256"],
        "size_bytes": evidence["response_size_bytes"],
        "kind": "horizons_response",
        "media_type": evidence.get("response_headers", {})
        .get("content-type", "application/json")
        .split(";", 1)[0],
    }
    return (
        [by_key[_time_key(value)] for value in times],
        observer,
        {
            "artifact": artifact,
            "request_url": HORIZONS_URL,
            "request_params": evidence["request_params"],
            "attempts": evidence.get("attempts", []),
            "request_key": evidence["request_key"],
            "response_semantics": evidence.get("response_semantics", "complete_nonempty"),
            "cache_hit": evidence.get("cache_hit", False),
        },
    )


def _time_triplets(rows: list[dict]) -> tuple[list[Time], list[Time], list[Time]]:
    starts, mids, ends = [], [], []
    for row in rows:
        start = Time(float(row["obsjd"]), format="jd", scale="utc")
        seconds = float(row["exptime"])
        if not math.isfinite(seconds) or not 1 <= seconds <= 120:
            raise CadenceExecutionError("cadence_metadata_exptime_invalid")
        starts.append(start)
        mids.append(start + TimeDelta(seconds / 2, format="sec"))
        ends.append(start + TimeDelta(seconds, format="sec"))
    return starts, mids, ends


def _preliminary_screen(horizons_rows: list[dict], mids: list[Time], selection: dict) -> dict:
    mid_rows = [horizons_rows[index * 3 + 1] for index in range(len(mids))]
    speed, velocity = _fit_speed(mid_rows, mids)
    values = [row["predicted_v"] for row in mid_rows if row.get("predicted_v") is not None]
    predicted_v = float(np.median(values)) if values else None
    major = [
        row["ellipse_major_3sigma_arcsec"]
        for row in mid_rows
        if row.get("ellipse_major_3sigma_arcsec") is not None
    ]
    reasons = []
    if predicted_v is None or predicted_v > float(selection["maximum_v_magnitude"]):
        reasons.append("preliminary_v_missing_or_above_21_5")
    if len(major) < 4 or max(major, default=float("inf")) > float(
        selection["maximum_truth_3sigma_arcsec"]
    ):
        reasons.append("preliminary_truth_uncertainty_missing_or_above_one_arcsec")
    if (
        not float(selection["minimum_speed_arcsec_min"])
        <= speed
        <= float(selection["maximum_speed_arcsec_min"])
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
        "midpoint_truth": mid_rows,
    }


def _exact_alt_geometry(rows: list[dict], mid_truth: list[dict], mids: list[Time]) -> dict | None:
    centers = SkyCoord(
        ra=[float(row["ra"]) for row in rows] * u.deg,
        dec=[float(row["dec"]) for row in rows] * u.deg,
    )
    positions = SkyCoord(
        ra=[float(row["ra_deg"]) for row in mid_truth] * u.deg,
        dec=[float(row["dec_deg"]) for row in mid_truth] * u.deg,
    )
    distances = [
        float(positions[index].separation(centers[index]).to_value(u.deg))
        for index in range(len(rows))
    ]
    indices = [index for index, value in enumerate(distances) if value <= 0.35]
    span = (
        (mids[indices[-1]].tai - mids[indices[0]].tai).to_value(u.min) if len(indices) >= 2 else 0.0
    )
    if len(indices) < 4 or span < 20.0:
        return None
    return {
        "compatible_frames": len(indices),
        "span_minutes": float(span),
        "median_distance_deg": float(np.median([distances[index] for index in indices])),
        "per_exposure_distance_deg": distances,
    }


def _round_robin_bins(candidates: list[dict]) -> list[dict]:
    by_bin = {name: [] for name in _MAG_BINS}
    for candidate in candidates:
        by_bin[candidate["magnitude_bin"]].append(candidate)
    for name in _MAG_BINS:
        by_bin[name].sort(
            key=lambda item: (
                item["schedule_index"],
                int(item["object_number"]),
                int(item["alternative_rank"]),
            )
        )
    result = []
    rank = 0
    while any(rank < len(by_bin[name]) for name in _MAG_BINS):
        for name in _MAG_BINS:
            if rank < len(by_bin[name]):
                result.append(by_bin[name][rank])
        rank += 1
    return result


def _load_operation_evidence(operation: dict) -> dict | None:
    return operation.get("request_evidence") if isinstance(operation, dict) else None


def _path_artifact(root: Path, path: Path, kind: str, media_type: str) -> dict:
    digest, size = sha256_file(path)
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": kind,
        "media_type": media_type,
    }


def _write_immutable_json(path: Path, value: object, error_code: str) -> None:
    """Write a deterministic artifact once; identical retries reuse its bytes."""
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.is_symlink() or path.read_text("utf-8") != serialized:
            raise CadenceExecutionError(error_code)
        return
    atomic_json(path, value)


def run_cadence_first_curation(
    root: Path,
    config_path: Path,
    *,
    archive_transport=None,
    truth_transport=None,
    output_path: Path | None = None,
) -> dict:
    """Run truth enumeration and bounded image preparation after the pushed cadence freeze."""
    root = root.resolve()
    config, config_sha = load_campaign_config(root, config_path)
    source = source_identity(root)
    if source.get("git_dirty") is not False or not isinstance(source.get("git_head"), str):
        raise CadenceExecutionError("cadence_curation_requires_clean_code")
    source_info, metadata_records, rows_by_product = _load_source_population(root)
    freeze = source_info["freeze"]
    if freeze.get("code_head") != source["git_head"] or freeze.get("config_sha256") != config_sha:
        raise CadenceExecutionError("cadence_freeze_code_or_config_mismatch")
    inventory_target = (root / output_path) if output_path else (root / INVENTORY_PATH)
    if (
        inventory_target.exists()
        or (root / CAMPAIGN_ROOT / "curation-result.json").exists()
        or (root / FREEZE_B_PATH).exists()
    ):
        raise CadenceExecutionError("cadence_curation_outputs_are_immutable")
    remote_commitment = validate_private_population_commitment(
        root,
        current_code_head=source["git_head"],
        freeze_sha256=source_info["freeze_artifact"]["sha256"],
    )
    if (
        remote_commitment.get("cadence_population_sha256")
        != sha256_file(source_info["population_path"])[0]
    ):
        raise CadenceExecutionError("remote_cadence_commitment_population_parent_mismatch")

    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    phase02 = load_phase02_config(root / config["engine"]["config_path"], root)
    if phase02.source_sha256 != config["engine"]["config_sha256"]:
        raise CadenceExecutionError("accepted_phase02_engine_config_digest_mismatch")
    observer_bytes, observer_evidence = load_i41_observatory_source(root)
    budget = CadenceExecutionBudget(root, source_info)
    completed_network = (
        budget.state["logical_requests"]["skybot"] + budget.state["logical_requests"]["horizons"]
    )
    truth_raw = TruthClient(
        root,
        deadline_seconds=ACTIVE_SECONDS_CAP,
        timeout=float(config["network"]["timeout_seconds"]),
        max_bytes=int(config["network"]["truth_response_bytes"]),
        max_requests=1048,
        initial_request_count=completed_network,
        initial_elapsed_seconds=float(budget.state["active_seconds_charged"]),
        transport=truth_transport,
    )
    truth = BudgetedTruthClient(truth_raw, budget)

    try:
        roster, _roster_artifact = load_roster(root)
        roster_by_key = {
            (str(item["utc_date"]), int(item["field_id"])): item for item in roster["roster"]
        }
        population = source_info["population"]
        schedules = [
            item for item in population["frozen_windows"] if item.get("status") == "scheduled"
        ]
        corpus = source_info["corpus"]
        request_by_date_field = {
            (str(row["utc_date"]), int(row["field_id"])): row for row in corpus["requests"]
        }

        def schedule_rows(schedule: dict, alternative: dict) -> list[dict]:
            return _window_rows(schedule, alternative, rows_by_product)

        def all_rows_for_schedule(schedule: dict) -> list[dict]:
            key = (str(schedule["group"][0]), int(schedule["group"][1]))
            request = request_by_date_field[key]
            response = request["response"]
            parent = root / response["path"]
            return [
                dict(row)
                for row in parse_metadata_csv(parent.read_bytes(), _cadence_group_key(*key))
            ]

        stage_a = []
        for schedule_index, schedule in enumerate(schedules):
            schedule_id = _schedule_id(schedule)
            try:
                params, cone_radius, epoch = _skybot_params_for_window(
                    schedule, roster_by_key, rows_by_product
                )
                operation_id = f"skybot/{schedule_index:03d}/{schedule_id}"
                response_path, evidence = truth.request(operation_id, SKYBOT_URL, params)
                response_semantics = evidence.get("response_semantics")
                body = response_path.read_bytes() if response_path is not None else None
                hits = parse_skybot_response(body, response_semantics)
                unique = {}
                conflicts = []
                for hit in hits:
                    prior = unique.get(hit["number"])
                    if prior is not None and (
                        prior["ra_deg"] != hit["ra_deg"] or prior["dec_deg"] != hit["dec_deg"]
                    ):
                        conflicts.append(hit["number"])
                    else:
                        unique[hit["number"]] = hit
                if conflicts:
                    raise CadenceExecutionError("skybot_duplicate_number_conflicting_positions")
                sorted_hits = [unique[number] for number in sorted(unique)]
                alternatives = schedule["alternatives"]
                rows_for_alt = [
                    schedule_rows(schedule, alternative) for alternative in alternatives
                ]
                mids = _selected_times(rows_for_alt[0])
                ranked_hits = _rank_skybot_hits(
                    sorted_hits, alternatives, rows_for_alt, mids, epoch
                )
                shortlist = _shortlist_ranked_skybot_hits(ranked_hits)
                missing_motion_count = sum(
                    east is None or north is None
                    for east, north, _error, _magnitude in (
                        _skybot_motion(hit) for hit in sorted_hits
                    )
                )
                source_descriptor = None
                if response_path is not None:
                    source_descriptor = {
                        "path": evidence["response_path"],
                        "sha256": evidence["response_sha256"],
                        "size_bytes": evidence["response_size_bytes"],
                        "kind": "skybot_response",
                        "media_type": evidence.get("response_headers", {})
                        .get("content-type", "application/json")
                        .split(";", 1)[0],
                    }
                stage_a.append(
                    {
                        "schedule_index": schedule_index,
                        "schedule_id": schedule_id,
                        "group": schedule["group"],
                        "window": schedule,
                        "status": "complete",
                        "query": {
                            "params": params,
                            "cone_radius_deg": cone_radius,
                            "epoch_utc": utc_time_stamp(epoch, milliseconds=True) + "Z",
                        },
                        "source": source_descriptor,
                        "response_semantics": response_semantics,
                        "numbered_hit_count": len(sorted_hits),
                        "numbered_hits": sorted_hits,
                        "missing_motion_hit_count": missing_motion_count,
                        "broad_compatible_hit_count": len(ranked_hits),
                        "broad_compatible_missing_motion_count": sum(
                            bool(hit["broad_compatibility"]["missing_motion"])
                            for hit in ranked_hits
                        ),
                        "broad_compatible_ranked_numbers": [
                            int(hit["number"]) for hit in ranked_hits
                        ],
                        "shortlist": shortlist,
                        "failure": None,
                    }
                )
            except Exception as error:  # noqa: BLE001 - retain per-schedule service and parser failures.
                stage_a.append(
                    {
                        "schedule_index": schedule_index,
                        "schedule_id": schedule_id,
                        "group": schedule["group"],
                        "window": schedule,
                        "status": "failed",
                        "query": None,
                        "source": None,
                        "response_semantics": None,
                        "numbered_hit_count": 0,
                        "numbered_hits": [],
                        "missing_motion_hit_count": 0,
                        "broad_compatible_hit_count": 0,
                        "broad_compatible_missing_motion_count": 0,
                        "broad_compatible_ranked_numbers": [],
                        "shortlist": [],
                        "failure": {"type": type(error).__name__, "reason": str(error)[:500]},
                    }
                )
                if (
                    budget.active_remaining <= 0
                    or budget.source_bytes_remaining <= 0
                    or budget.state["logical_requests"]["skybot"] >= 123
                ):
                    stage_a.extend(
                        {
                            "schedule_index": idx,
                            "schedule_id": _schedule_id(pending),
                            "group": pending["group"],
                            "window": pending,
                            "status": "not_attempted_budget_cap",
                            "query": None,
                            "source": None,
                            "response_semantics": None,
                            "numbered_hit_count": 0,
                            "numbered_hits": [],
                            "missing_motion_hit_count": 0,
                            "broad_compatible_hit_count": 0,
                            "broad_compatible_missing_motion_count": 0,
                            "broad_compatible_ranked_numbers": [],
                            "shortlist": [],
                            "failure": {"reason": "cadence_campaign_resource_cap"},
                        }
                        for idx, pending in enumerate(
                            schedules[schedule_index + 1 :], start=schedule_index + 1
                        )
                    )
                    break

        stage_b = []
        halted_horizons = False
        horizons_halt_reason = None
        for window_record in stage_a:
            if window_record["status"] != "complete":
                continue
            schedule = window_record["window"]
            alternatives = schedule["alternatives"]
            alt_rows = [schedule_rows(schedule, alternative) for alternative in alternatives]
            mids = _selected_times(alt_rows[0])
            for shortlist_index, hit in enumerate(window_record["shortlist"]):
                if halted_horizons:
                    stage_b.append(
                        {
                            "schedule_id": window_record["schedule_id"],
                            "object_number": hit["number"],
                            "status": "not_attempted_budget_cap",
                            "reason": horizons_halt_reason or "horizons_campaign_resource_cap",
                        }
                    )
                    continue
                rows = alt_rows[0]
                starts, midpoints, ends = _time_triplets(rows)
                requested = [
                    value
                    for triple in zip(starts, midpoints, ends, strict=True)
                    for value in triple
                ]
                op_id = (
                    f"horizons-preliminary/{window_record['schedule_index']:03d}/{hit['number']}"
                )
                try:
                    result_rows, observer, source_record = _horizons_preliminary(
                        truth,
                        root,
                        int(hit["number"]),
                        requested,
                        observer_bytes,
                        observer_evidence,
                        op_id,
                    )
                    screen = _preliminary_screen(result_rows, midpoints, config["selection"])
                    geometries = []
                    for alternative, alternative_rows in zip(alternatives, alt_rows, strict=True):
                        geometry = _exact_alt_geometry(
                            alternative_rows, screen["midpoint_truth"], midpoints
                        )
                        if geometry:
                            geometries.append({"alternative": alternative, **geometry})
                    geometries.sort(
                        key=lambda item: (
                            -item["compatible_frames"],
                            item["median_distance_deg"],
                            int(item["alternative"]["ccdid"]),
                            int(item["alternative"]["qid"]),
                        )
                    )
                    geometries = geometries[:2]
                    eligible = bool(screen["screen_passed"] and geometries)
                    stage_b.append(
                        {
                            "schedule_id": window_record["schedule_id"],
                            "schedule_index": window_record["schedule_index"],
                            "object_number": int(hit["number"]),
                            "magnitude_bin": hit["magnitude_bin"],
                            "skybot_v_magnitude": hit.get("skybot_v_magnitude"),
                            "skybot_row": hit,
                            "status": "preliminary_passed" if eligible else "preliminary_rejected",
                            "screen": screen,
                            "geometry_alternatives": geometries,
                            "preliminary_truth_source": source_record,
                            "observer": observer,
                            "preliminary_times_utc": [
                                utc_time_stamp(value, milliseconds=True) + "Z" for value in mids
                            ],
                            "failure": None,
                        }
                    )
                except Exception as error:  # noqa: BLE001 - retain each bounded truth proposal failure.
                    stage_b.append(
                        {
                            "schedule_id": window_record["schedule_id"],
                            "schedule_index": window_record["schedule_index"],
                            "object_number": int(hit["number"]),
                            "magnitude_bin": hit["magnitude_bin"],
                            "skybot_v_magnitude": hit.get("skybot_v_magnitude"),
                            "skybot_row": hit,
                            "status": "horizons_failed",
                            "screen": None,
                            "geometry_alternatives": [],
                            "preliminary_truth_source": None,
                            "observer": None,
                            "preliminary_times_utc": [],
                            "failure": {"type": type(error).__name__, "reason": str(error)[:500]},
                        }
                    )
                    if (
                        budget.active_remaining <= 0
                        or budget.source_bytes_remaining <= 0
                        or budget.state["logical_requests"]["horizons"] >= 1048
                    ):
                        halted_horizons = True
                        horizons_halt_reason = "horizons_campaign_resource_cap"
                    elif isinstance(error, HorizonsObserverVerificationError):
                        halted_horizons = True
                        horizons_halt_reason = "horizons_i41_observer_verification_failed"

        # Materialize the complete, ordered, <=64 row queue before image access.
        candidates = []
        stage_a_by_id = {row["schedule_id"]: row for row in stage_a}
        for preliminary in stage_b:
            if preliminary["status"] != "preliminary_passed":
                continue
            schedule_record = stage_a_by_id[preliminary["schedule_id"]]
            schedule = schedule_record["window"]
            for alternative_rank, geometry in enumerate(
                preliminary["geometry_alternatives"], start=1
            ):
                alternative = geometry["alternative"]
                rows = schedule_rows(schedule, alternative)
                identities = [list(observation_identity(row)) for row in rows]
                preparation_id = canonical_sha256(identities)
                candidate = {
                    "schedule_index": preliminary["schedule_index"],
                    "schedule_id": preliminary["schedule_id"],
                    "window_id": preliminary["schedule_id"],
                    "physical_window_id": preliminary["schedule_id"],
                    "object_number": preliminary["object_number"],
                    "magnitude_bin": preliminary["magnitude_bin"],
                    "alternative_rank": alternative_rank,
                    "alternative": alternative,
                    "preparation_id": preparation_id,
                    "product_tuple": identities,
                    "exposure_identities": identities,
                    "ordered_rows": rows,
                    "sky_evidence": None,
                    "preliminary": preliminary,
                    "schedule": schedule,
                }
                # Resolve exact SkyBoT evidence from the budget operation by the
                # request lineage embedded in the schedule record.
                candidate["sky_evidence"] = _sky_evidence_for_schedule(
                    truth, budget, preliminary["schedule_index"], preliminary["schedule_id"]
                )
                candidates.append(candidate)
        ordered_queue = _round_robin_bins(candidates)
        queue = []
        preparation_ids = []
        seen_prep = set()
        for position, candidate in enumerate(ordered_queue):
            if len(queue) >= 64:
                candidate["queue_status"] = "not_queued_final_truth_row_cap"
                continue
            pid = candidate["preparation_id"]
            if pid not in seen_prep:
                if len(preparation_ids) >= MAX_PREPARATIONS:
                    candidate["queue_status"] = "not_queued_full_preparation_cap"
                    continue
                seen_prep.add(pid)
                preparation_ids.append(pid)
            candidate["queue_rank"] = position
            candidate["queue_status"] = "selected"
            queue.append(candidate)
        queue_path = root / CAMPAIGN_ROOT / "truth-preparation-queue.json"
        _write_immutable_json(
            queue_path,
            {
                "schema_name": "phase03_cadence_first_truth_preparation_queue",
                "schema_version": 1,
                "campaign_id": "phase03-cadence-first-v1",
                "plan_sha256": freeze["plan_sha256"],
                "code_head": source["git_head"],
                "cadence_freeze_sha256": source_info["freeze_artifact"]["sha256"],
                "complete_stage_a": len(stage_a) == len(schedules),
                "stage_a_count": len(stage_a),
                "stage_b_count": len(stage_b),
                "candidate_rows_before_caps": len(ordered_queue),
                "queue_rows": [
                    {
                        key: value
                        for key, value in item.items()
                        if key not in ("sky_evidence", "preliminary", "schedule", "ordered_rows")
                    }
                    for item in queue
                ],
                "rejected_rows": [
                    {
                        "schedule_id": item["schedule_id"],
                        "object_number": item["object_number"],
                        "queue_status": item.get("queue_status"),
                    }
                    for item in ordered_queue
                    if item.get("queue_status") != "selected"
                ],
                "truth_or_detector_outcomes_used": False,
            },
            "cadence_preparation_queue_immutable_mismatch",
        )

        phase02_config = phase02
        curator_config = BenchmarkConfig(
            raw={
                "selection": {
                    "minimum_speed_arcsec_min": config["selection"]["minimum_speed_arcsec_min"],
                    "maximum_speed_arcsec_min": config["selection"]["maximum_speed_arcsec_min"],
                    "minimum_usable_frames": config["selection"]["minimum_usable_frames"],
                    "minimum_span_minutes": config["selection"]["minimum_span_minutes"],
                    "central_roi_margin_px": config["selection"]["central_roi_margin_pixels"],
                }
            },
            path=root / config_path,
            sha256=config_sha,
        )
        metadata_records, row_parent = _metadata_records_by_rows(root, population)
        pair_ids = {tuple(json.loads(value)) for value in budget.state["archive_product_pairs"]}
        product_ids = set()
        for value in budget.state["archive_product_identities"]:
            parsed = json.loads(value)
            product_ids.add((tuple(parsed[:-1]), parsed[-1]))
        product_cache = {}
        transfer_failures, request_evidence, cache_reused = [], [], []
        caps = {
            "pair_identities": pair_ids,
            "max_unique_pairs": MAX_EXPOSURE_PAIRS,
            "product_identities": product_ids,
            "max_products": MAX_PRODUCT_IDENTITIES,
            "transferred_bytes": budget.state["archive_product_bytes_charged"],
            "transferred_bytes_this_run": 0,
            "product_cache_reused": cache_reused,
            "product_transfer_failures": transfer_failures,
            "product_request_evidence": request_evidence,
            "max_bytes": ARCHIVE_PRODUCT_CAP,
            "acquisition_started": time.monotonic(),
            "active_seconds": ACTIVE_SECONDS_CAP,
            "product_cache": product_cache,
            "all_rows": [],
            "row_parent": row_parent,
            "selection_method": "cadence_first_predeclared_six_exposure_v1",
            "request_start_gate": budget.wait_request_start,
            "reserve_product_identity": budget.reserve_archive_product_identity,
            "product_attempt_observer": lambda: budget.begin_archive_product_attempt(
                min(int(phase00.network["max_product_bytes"]), budget.archive_bytes_remaining)
            ),
            "product_byte_observer": budget.add_archive_product_bytes,
            "product_attempt_finished_observer": budget.finish_archive_product_attempt,
            "unavailable_products": {},
        }
        prepared_records = {}
        preparation_attempted_count = 0
        full_preparation_order = []
        seen_preparations = set()
        for item in queue:
            if item["preparation_id"] not in seen_preparations:
                seen_preparations.add(item["preparation_id"])
                full_preparation_order.append(item)

        truth_dir = root / CAMPAIGN_ROOT / "truth-vault"
        truth_dir.mkdir(parents=True, exist_ok=True)
        inventory_cases = []
        candidate_by_preparation: dict[str, list[dict]] = {}
        for item in queue:
            candidate_by_preparation.setdefault(item["preparation_id"], []).append(item)
        window_records = []
        crowd_by_preparation = {}

        for item in full_preparation_order:
            if horizons_halt_reason == "horizons_i41_observer_verification_failed":
                prepared_records[item["preparation_id"]] = {
                    "status": "not_attempted_observer_verification_failure"
                }
                continue
            preparation_id = item["preparation_id"]
            if budget.active_remaining <= 0 or budget.archive_bytes_remaining <= 0:
                prepared_records[preparation_id] = {"status": "not_attempted_resource_cap"}
                continue
            schedule = item["schedule"]
            caps["all_rows"] = all_rows_for_schedule(schedule)
            try:
                preparation_attempted_count += 1
                observation_set, prepared, quality = _prepare_window(
                    root,
                    item["ordered_rows"],
                    metadata_records,
                    phase00,
                    phase02_config,
                    offline=False,
                    transport=archive_transport,
                    caps=caps,
                )
                prep_path = root / CAMPAIGN_ROOT / "prepared" / f"{preparation_id}.json"
                prep_path.parent.mkdir(parents=True, exist_ok=True)
                _write_immutable_json(
                    prep_path,
                    observation_set,
                    "cadence_observation_set_immutable_mismatch",
                )
                observation_artifact = _path_artifact(
                    root, prep_path, "phase02_observation_set", "application/json"
                )
                prepared_records[preparation_id] = {
                    "status": "prepared",
                    "observation_set": observation_artifact,
                    "quality": quality,
                }
                for candidate_item in candidate_by_preparation[preparation_id]:
                    starts, mids, ends = _truth_times(prepared)
                    truth.current_operation_id = (
                        f"horizons-final/{preparation_id}/{candidate_item['object_number']}"
                    )
                    try:
                        candidate, truth_record, truth_artifact, window_case = _curate_truth_object(
                            root,
                            candidate_item["ordered_rows"],
                            candidate_item["window_id"],
                            prepared,
                            starts,
                            mids,
                            ends,
                            {"number": int(candidate_item["object_number"])},
                            truth,
                            curator_config,
                            phase02_config,
                            truth_dir,
                            observation_set,
                            candidate_item["sky_evidence"],
                            observer_bytes,
                            observer_evidence,
                        )
                        night = str(candidate_item["schedule"]["group"][0])
                        ccdid = int(candidate_item["alternative"]["ccdid"])
                        qid = int(candidate_item["alternative"]["qid"])
                        candidate.update(
                            {
                                "window_id": candidate_item["window_id"],
                                "physical_window_id": candidate_item["schedule_id"],
                                "product_tuple": candidate_item["product_tuple"],
                                "exposure_identities": candidate_item["exposure_identities"],
                                "detector_filter_night_group": [
                                    int(candidate_item["schedule"]["group"][1]),
                                    ccdid,
                                    qid,
                                    "zr",
                                    night,
                                ],
                                "utc_night": night,
                                "pool_hash_rank": f"{int(candidate_item['object_number']):010d}",
                                "alternative_rank": candidate_item["alternative_rank"],
                                "magnitude_bin": candidate_item["magnitude_bin"],
                                "truth_artifact": truth_artifact,
                                "observation_set": observation_artifact,
                                "crowded": False,
                                "strata": [],
                                "window_start_utc": _utc(starts[0]),
                                "preparation_id": preparation_id,
                            }
                        )
                        candidate["truth_record"] = truth_record
                        candidate["inventory_window_case"] = window_case
                        inventory_cases.append(candidate)
                        candidate_item["final_status"] = "truth_prepared"
                    except Exception as error:  # noqa: BLE001 - preserve proposal-specific truth failures.
                        candidate_item["final_status"] = "final_truth_failed"
                        candidate_item["final_rejection_reason"] = str(error)[:500]
                        if isinstance(error, HorizonsObserverVerificationError):
                            horizons_halt_reason = "horizons_i41_observer_verification_failed"
                            for pending in candidate_by_preparation[preparation_id]:
                                if pending is not candidate_item:
                                    pending["final_status"] = (
                                        "not_attempted_observer_verification_failure"
                                    )
                            break
                if horizons_halt_reason == "horizons_i41_observer_verification_failed":
                    prepared_records[preparation_id]["observer_failure"] = horizons_halt_reason
                    del prepared
                    break

                # Crowding uses all truth trajectories from the bounded Horizons
                # inventory that overlap this fixed detector alternative, not
                # only the rows which may later qualify as benchmark cases.
                all_mid_truth = []
                for stage in stage_b:
                    if (
                        stage.get("screen") is None
                        or stage.get("schedule_id") != item["schedule_id"]
                    ):
                        continue
                    has_alternative = any(
                        int(geometry["alternative"]["ccdid"]) == int(item["alternative"]["ccdid"])
                        and int(geometry["alternative"]["qid"]) == int(item["alternative"]["qid"])
                        for geometry in stage.get("geometry_alternatives", [])
                    )
                    if has_alternative:
                        all_mid_truth.append(stage["screen"]["midpoint_truth"])
                by_exposure = [[] for _ in prepared]
                for trajectory in all_mid_truth:
                    for exposure_index, value in enumerate(trajectory):
                        by_exposure[exposure_index].append(value)
                crowding = _crowding(prepared, by_exposure, curator_config)
                crowd_by_preparation[preparation_id] = crowding
                window_records.append(
                    {
                        "window_id": item["window_id"],
                        "physical_window_id": item["schedule_id"],
                        "preparation_id": preparation_id,
                        "status": "prepared",
                        "observation_set": observation_artifact,
                        "quality": quality,
                        "crowding": crowding,
                        "ordered_product_identities": [
                            list(observation_identity(row)) for row in item["ordered_rows"]
                        ],
                        "cases": [],
                    }
                )
                del prepared
            except Exception as error:  # noqa: BLE001 - preserve window-level archive/preparation failure.
                prepared_records[preparation_id] = {
                    "status": "preparation_failed",
                    "reason": str(error)[:500],
                    "transfer_failures": list(transfer_failures),
                }
                if (
                    "cap" in str(error)
                    or budget.active_remaining <= 0
                    or budget.archive_bytes_remaining <= 0
                ):
                    break
        if horizons_halt_reason == "horizons_i41_observer_verification_failed":
            for pending in full_preparation_order:
                prepared_records.setdefault(
                    pending["preparation_id"],
                    {"status": "not_attempted_observer_verification_failure"},
                )
        crowd_values = [row["crowding"]["fraction"] for row in window_records]
        crowd_cut = float(np.quantile(crowd_values, 0.75)) if crowd_values else None
        for candidate in inventory_cases:
            crowding = crowd_by_preparation.get(candidate["preparation_id"])
            fraction = crowding["fraction"] if crowding else None
            candidate["crowding_fraction"] = fraction
            candidate["crowding_fraction_window"] = fraction
            candidate["crowded"] = bool(
                crowd_cut is not None and fraction is not None and fraction >= crowd_cut
            )
            candidate["eligibility"]["crowding_window_fraction"] = fraction
            candidate["eligibility"]["crowding_upper_quartile_cut"] = crowd_cut
            candidate["eligibility"]["crowding_inventory_window_count"] = len(window_records)
            if not candidate["eligibility"].get("reasons"):
                candidate["strata"] = list(assign_strata(candidate))
            candidate["truth_record"]["eligibility"] = candidate["eligibility"]
            candidate["truth_record"]["strata"] = candidate["strata"]
            sealed = seal_record(
                {
                    key: value
                    for key, value in candidate["truth_record"].items()
                    if key != "record_id"
                }
            )
            truth_path = root / candidate["truth_artifact"]["path"]
            atomic_json(truth_path, sealed)
            candidate["truth_artifact"]["sha256"], candidate["truth_artifact"]["size_bytes"] = (
                sha256_file(truth_path)
            )
            candidate["truth_record"] = sealed
            for window_record in window_records:
                if window_record["window_id"] == candidate["window_id"]:
                    window_record["cases"].append(
                        {
                            "case_id": candidate["case_id"],
                            "object_number": candidate["object_number"],
                            "eligibility": candidate["eligibility"],
                            "strata": candidate["strata"],
                            "truth_artifact": candidate["truth_artifact"],
                        }
                    )

        eligible_cases = [
            candidate
            for candidate in inventory_cases
            if candidate.get("strata") and not candidate["eligibility"].get("reasons")
        ]
        selection_result = _select_cadence_cases(eligible_cases, config["selection"])
        inventory_path = inventory_target
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        operation_rows = [
            {"operation_id": key, **value}
            for key, value in sorted(budget.state["operations"].items())
        ]
        selected_cases = selection_result["cases"] if selection_result["minimums_met"] else []
        bundle_root = root / CAMPAIGN_ROOT / "blind-bundles"
        for candidate in selected_cases:
            case_dir = bundle_root / candidate["case_id"]
            bundle_path = case_dir / "bundle.json"
            if case_dir.exists():
                raise CadenceExecutionError("cadence_blind_bundle_output_is_immutable")
            observation_artifact = candidate["observation_set"]
            observation_path = root / observation_artifact["path"]
            if sha256_file(observation_path) != (
                observation_artifact["sha256"],
                observation_artifact["size_bytes"],
            ):
                raise CadenceExecutionError("cadence_observation_set_parent_mismatch")
            observation_record = json.loads(observation_path.read_text("utf-8"))
            bundle = export_bundle(
                root,
                case_dir,
                observation_record,
                phase02.source_path,
                engine_head=source["git_head"],
                engine_plan_sha256=phase02.values["plan"]["sha256"],
                case_id=candidate["case_id"],
            )
            atomic_json(bundle_path, bundle)
            candidate["bundle"] = _path_artifact(
                root, bundle_path, "blind_bundle", "application/json"
            )

        document = {
            "schema_name": "phase03_cadence_first_inventory",
            "schema_version": 1,
            "campaign_id": "phase03-cadence-first-v1",
            "plan_sha256": freeze["plan_sha256"],
            "plan_containing_commit": freeze["plan_containing_commit"],
            "created_at_utc": _utc_now(),
            "status": "success" if selection_result["minimums_met"] else "availability_blocked",
            "minimums_met": selection_result["minimums_met"],
            "cadence_population_freeze": {
                "path": FREEZE_PATH.as_posix(),
                "sha256": source_info["freeze_artifact"]["sha256"],
                "size_bytes": source_info["freeze_artifact"]["size_bytes"],
                "kind": "phase03_cadence_first_population_freeze",
                "media_type": "application/json",
            },
            "cadence_population_commitment": {
                "path": POPULATION_COMMITMENT_PATH.as_posix(),
                "sha256": remote_commitment["artifact"]["sha256"],
                "size_bytes": remote_commitment["artifact"]["size_bytes"],
                "kind": "phase03_cadence_first_population_commitment",
                "media_type": "application/json",
            },
            "truth_requests": operation_rows,
            "stage_a": [
                {
                    key: value
                    for key, value in record.items()
                    if key not in ("window", "numbered_hits", "shortlist")
                }
                | {
                    "numbered_object_numbers": [
                        int(hit["number"]) for hit in record["numbered_hits"]
                    ],
                    "shortlist": [_serialize_skybot_hit(hit) for hit in record["shortlist"]],
                }
                for record in stage_a
            ],
            "stage_b": [_serialize_stage_b(row) for row in stage_b],
            "preparation_queue": _path_artifact(
                root, queue_path, "phase03_cadence_first_preparation_queue", "application/json"
            ),
            "windows": window_records,
            "preparation_attempts": [
                {"preparation_id": key, **value} for key, value in sorted(prepared_records.items())
            ],
            "inventory_cases": [
                _serialize_inventory_candidate(candidate) for candidate in inventory_cases
            ],
            "selection": {
                "minimums_met": selection_result["minimums_met"],
                "selection_counts": selection_result["selection_counts"],
                "selected_case_ids": [case["case_id"] for case in selection_result["cases"]],
                "quota_reasons": selection_result["quota_reasons"],
            },
            "resource_summary": {
                "ibe_logical_requests": budget.state["logical_requests"]["ibe"],
                "skybot_logical_requests": budget.state["logical_requests"]["skybot"],
                "horizons_logical_requests": budget.state["logical_requests"]["horizons"],
                "total_source_response_bytes": budget.state["source_response_bytes_charged"],
                "archive_product_pairs": len(budget.state["archive_product_pairs"]),
                "archive_product_identities": len(budget.state["archive_product_identities"]),
                "archive_product_attempts": budget.state["archive_product_attempts_charged"],
                "archive_product_bytes": budget.state["archive_product_bytes_charged"],
                "active_seconds": budget.state["active_seconds_charged"]
                + (time.monotonic() - budget.run_started),
                "stage_a_schedules": len(stage_a),
                "stage_a_positive": sum(
                    record["status"] == "complete" and record["numbered_hit_count"] > 0
                    for record in stage_a
                ),
                "stage_a_empty": sum(
                    record["status"] == "complete" and record["numbered_hit_count"] == 0
                    for record in stage_a
                ),
                "preliminary_horizons_rows": len(stage_b),
                "preliminary_passes": sum(
                    record.get("status") == "preliminary_passed" for record in stage_b
                ),
                "queue_rows": len(queue),
                "full_preparations_attempted": preparation_attempted_count,
                "successful_preparations": sum(
                    value.get("status") == "prepared" for value in prepared_records.values()
                ),
                "eligible_candidates": len(eligible_cases),
            },
            "truth_or_detector_outcomes_used_for_curation": False,
            "historical_object_aware_cases_included": False,
            "detector_extraction_stationary_suppression_linker_scoring_invoked": False,
            "candidate_output_freeze": None,
            "blind_execution": None,
            "scoring": None,
        }
        atomic_json(inventory_path, document)
        inventory_artifact = _path_artifact(
            root, inventory_path, "phase03_cadence_first_inventory", "application/json"
        )
        freeze_b = None
        if selection_result["minimums_met"]:
            if (root / FREEZE_B_PATH).exists():
                raise CadenceExecutionError("cadence_freeze_b_is_immutable")
            freeze_b = seal_record(
                {
                    "schema_name": "benchmark_freeze",
                    "schema_version": 5,
                    "status": "success",
                    "created_at_utc": _utc_now(),
                    "plan_id": "phase-03",
                    "plan_sha256": freeze["plan_sha256"],
                    "curation_mode": "cadence_first_v1",
                    "cadence_population_freeze": document["cadence_population_freeze"],
                    "cadence_population_commitment": document["cadence_population_commitment"],
                    "inventory": inventory_artifact,
                    "code_head": source["git_head"],
                    "code_dirty": source["git_dirty"],
                    "source_inventory": source["source_inventory"],
                    "environment": environment_identity(root),
                    "config_sha256": config_sha,
                    "engine_config_sha256": phase02.source_sha256,
                    "cases": [
                        {
                            "case_id": candidate["case_id"],
                            "window_id": candidate["window_id"],
                            "bundle": candidate["bundle"],
                            "truth": candidate["truth_artifact"],
                            "object_number": int(candidate["object_number"]),
                            "strata": candidate["strata"],
                        }
                        for candidate in selected_cases
                    ],
                    "truth_sha256": canonical_sha256(
                        sorted(
                            candidate["truth_artifact"]["sha256"] for candidate in selected_cases
                        )
                    ),
                    "input_sha256": canonical_sha256(
                        sorted(candidate["bundle"]["sha256"] for candidate in selected_cases)
                    ),
                    "minimums_met": True,
                    "selection_counts": selection_result["selection_counts"],
                    "resource_counters": document["resource_summary"],
                }
            )
            validate_record(freeze_b, "benchmark_freeze")
            atomic_json(root / FREEZE_B_PATH, freeze_b)
        result = {
            "inventory": inventory_artifact,
            "freeze_b": (
                _path_artifact(root, root / FREEZE_B_PATH, "benchmark_freeze", "application/json")
                if freeze_b is not None
                else None
            ),
            "minimums_met": selection_result["minimums_met"],
            "selection": selection_result["selection_counts"],
            "resource_summary": document["resource_summary"],
            "stage_a_schedules": len(stage_a),
            "stage_a_positive_schedules": document["resource_summary"]["stage_a_positive"],
            "stage_b_horizons": len(stage_b),
            "eligible_candidates": len(eligible_cases),
        }
        atomic_json(root / CAMPAIGN_ROOT / "curation-result.json", result)
        return result
    finally:
        truth.close()
        budget.close()


def _sky_evidence_for_schedule(
    truth: BudgetedTruthClient,
    budget: CadenceExecutionBudget,
    schedule_index: int,
    schedule_id: str,
) -> dict:
    operation_id = f"skybot/{schedule_index:03d}/{schedule_id}"
    operation = budget.state["operations"].get(operation_id)
    if (
        not operation
        or operation.get("status") != "complete"
        or not isinstance(operation.get("request_evidence"), dict)
    ):
        raise CadenceExecutionError("cadence_candidate_missing_successful_skybot_parent")
    return operation["request_evidence"]


def window_record_key(record: dict) -> str:
    return str(record.get("request_key", ""))
