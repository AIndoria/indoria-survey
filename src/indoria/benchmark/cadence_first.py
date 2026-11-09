"""Truth-free cadence-first Phase 03 domain construction.

This module deliberately has no imports from the truth client, detection,
stationary-suppression, linker, scorer, or benchmark-result paths.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as datetime_time
from functools import cache
from itertools import pairwise
from pathlib import Path
from statistics import median

from astropy.time import Time

from indoria.provenance.hashing import sha256_file

CAMPAIGN_ID = "phase03-cadence-first-v1"
PLAN_SHA256 = "df91db7ec85fd465d7f32df3d99380fe1072d68e771c09b050f3671854c75fae"
PLAN_COMMIT = "7b59f58ecc4261945bf396952a18f73105ea8266"
IMPLEMENTATION_BASE = "0acb608734e02439fb0990540d3deceee8327cda"
ROSTER_PATH = Path("data/reference/phase03-cadence-first-roster.json")
EXCLUSIONS_PATH = Path("data/reference/phase03-object-aware-exposure-exclusions.json")
EXCLUSIONS_SHA256 = "eb0ed6acc1ced9e0bb939f160e64a5709bd84dc695ac2a0bee5aefcfa4c60097"
ROSTER_SHA256 = "1b7eb4871bc03fc17d5465f2b755df8697f376016a0c07e752e2d628f6f425d3"
SCHEMA_EVIDENCE_PATH = Path("data/reference/phase03-cadence-first-ibe-schema.json")
SCHEMA_EVIDENCE_SHA256 = "f978ea61db36883441858d8403194896733f887b31241e2b307e72d8a8b0da83"
ROSTER_QUERY_CAP = 123
RESPONSE_BYTE_CAP = 1024**3
ACTIVE_SECONDS_CAP = 12 * 3600
METADATA_RESPONSE_CAP = 16 * 1024**2
ARCHIVE_PRODUCT_CAP = 24 * 1024**3
MAX_PREPARATIONS = 32
MAX_EXPOSURE_PAIRS = 192
MAX_PRODUCT_IDENTITIES = 384
MAX_EXPOSURE_SLOTS_PER_GROUP = 512
MAX_QUADRANTS_PER_GROUP = 64
SELECTED_MEMBERS = 6
GAP_MINUTES = (2.0, 40.0)
SPAN_MINUTES = (20.0, 120.0)
DENSE_GAP_MINUTES = 5.0
MAX_DENSE_MEDIAN_GAP_SECONDS = 120.0
SLAB_MINUTES = 60.0
TARGET_OFFSETS_MINUTES = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)

METADATA_COLUMNS = (
    "pid,filefracday,field,ccdid,qid,filtercode,imgtypecode,obsdate,obsjd,exptime,ra,dec,"
    "expid,infobits,seeing,maglimit,crpix1,crpix2,crval1,crval2,cd11,cd12,cd21,"
    "cd22,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4"
)
REQUIRED_COLUMNS = frozenset(METADATA_COLUMNS.split(","))


class CadenceFirstError(ValueError):
    """A deterministic cadence-source, schedule, or provenance error."""


@dataclass(frozen=True)
class CadenceGroupKey:
    utc_date: str
    field_id: int


def load_campaign_config(root: Path, path: Path) -> tuple[dict, str]:
    root = root.resolve()
    resolved = (
        (root / path).resolve(strict=True) if not path.is_absolute() else path.resolve(strict=True)
    )
    resolved.relative_to(root)
    raw_bytes = resolved.read_bytes()
    value = tomllib.loads(raw_bytes.decode("utf-8"))
    source_contract_fields = {
        "ibe_url",
        "require_filter",
        "metadata_docs",
        "dr4_release_docs",
        "schema_evidence_path",
        "schema_evidence_sha256",
        "object_domain",
        "truth_source_after_cadence_freeze",
    }
    if (
        set(value)
        != {
            "campaign",
            "plan",
            "engine",
            "sources",
            "roster",
            "network",
            "preparation",
            "cadence",
            "selection",
        }
        or value["campaign"] != {"id": CAMPAIGN_ID}
        or set(value["sources"]) != source_contract_fields
        or value["plan"] != {"sha256": PLAN_SHA256, "containing_commit": PLAN_COMMIT}
        or value["engine"].get("accepted_code_base") != "906cd066d4828eb50e0363e11c56095d121510f6"
        or value["engine"].get("implementation_base") != IMPLEMENTATION_BASE
        or value["roster"].get("path") != ROSTER_PATH.as_posix()
        or value["roster"].get("sha256") != ROSTER_SHA256
        or value["roster"].get("key_count") != ROSTER_QUERY_CAP
        or value["sources"].get("ibe_url")
        != "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
        or value["sources"].get("require_filter") != "zr"
        or "require_programid" in value["sources"]
        or any(
            forbidden in value["sources"]
            for forbidden in ("programid_proxy", "require_ipac_gid", "require_program_id")
        )
        or value["sources"].get("schema_evidence_path") != SCHEMA_EVIDENCE_PATH.as_posix()
        or value["sources"].get("schema_evidence_sha256") != SCHEMA_EVIDENCE_SHA256
        or value["network"].get("max_ibe_logical_requests") != ROSTER_QUERY_CAP
        or value["network"].get("max_source_bytes") != RESPONSE_BYTE_CAP
        or value["network"].get("active_seconds") != ACTIVE_SECONDS_CAP
        or value["network"].get("max_truth_requests") != 1048
        or value["network"].get("max_skybot_requests") != ROSTER_QUERY_CAP
        or value["network"].get("max_attempts") != 3
        or value["network"].get("timeout_seconds") != 60
        or value["network"].get("request_interval_seconds") != 1.0
        or value["network"].get("max_metadata_response_bytes") != METADATA_RESPONSE_CAP
        or value["network"].get("truth_response_bytes") != 5 * 1024**2
        or value["preparation"].get("max_windows") != MAX_PREPARATIONS
        or value["preparation"].get("max_exposure_pairs") != MAX_EXPOSURE_PAIRS
        or value["preparation"].get("max_product_identities") != MAX_PRODUCT_IDENTITIES
        or value["preparation"].get("max_archive_bytes") != ARCHIVE_PRODUCT_CAP
        or value["cadence"].get("selected_exposures") != SELECTED_MEMBERS
        or value["cadence"].get("minimum_segment_exposures") != 30
        or value["cadence"].get("dense_segment_gap_minutes") != DENSE_GAP_MINUTES
        or value["cadence"].get("maximum_median_gap_seconds") != MAX_DENSE_MEDIAN_GAP_SECONDS
        or value["cadence"].get("slab_minutes") != SLAB_MINUTES
        or value["cadence"].get("target_offsets_minutes") != list(TARGET_OFFSETS_MINUTES)
        or value["cadence"].get("minimum_selected_gap_minutes") != GAP_MINUTES[0]
        or value["cadence"].get("maximum_selected_gap_minutes") != GAP_MINUTES[1]
        or value["cadence"].get("minimum_selected_span_minutes") != SPAN_MINUTES[0]
        or value["cadence"].get("maximum_selected_span_minutes") != SPAN_MINUTES[1]
        or value["cadence"].get("max_slots_per_group") != MAX_EXPOSURE_SLOTS_PER_GROUP
        or value["cadence"].get("max_quadrants_per_group") != MAX_QUADRANTS_PER_GROUP
        or value["selection"].get("target_cases") != 12
        or value["selection"].get("minimum_cases") != 8
        or value["selection"].get("minimum_objects") != 6
        or value["selection"].get("minimum_windows") != 6
        or value["selection"].get("minimum_nights") != 4
        or value["selection"].get("minimum_strata") != 3
        or value["selection"].get("minimum_bright_clean") != 2
        or value["selection"].get("max_cases_per_object") != 2
        or value["selection"].get("max_cases_per_window") != 1
        or value["selection"].get("max_cases_per_night") != 3
        or value["selection"].get("central_roi_pixels") != 1024
        or value["selection"].get("central_roi_margin_pixels") != 20
        or value["selection"].get("minimum_usable_frames") != 4
        or value["selection"].get("minimum_span_minutes") != 20.0
        or value["selection"].get("minimum_speed_arcsec_min") != 0.3
        or value["selection"].get("maximum_speed_arcsec_min") != 30.0
        or value["selection"].get("maximum_v_magnitude") != 21.5
        or value["selection"].get("maximum_truth_3sigma_arcsec") != 1.0
    ):
        raise CadenceFirstError("cadence_first_config_or_resource_bounds_mismatch")
    return value, hashlib.sha256(raw_bytes).hexdigest()


def load_schema_evidence(root: Path) -> tuple[dict, dict]:
    root = root.resolve()
    path = root / SCHEMA_EVIDENCE_PATH
    if path.is_symlink():
        raise CadenceFirstError("cadence_ibe_schema_evidence_symlink_rejected")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root)
    digest, size = sha256_file(resolved)
    if digest != SCHEMA_EVIDENCE_SHA256:
        raise CadenceFirstError("cadence_ibe_schema_evidence_digest_mismatch")
    value = json.loads(resolved.read_text("utf-8"))
    columns = value.get("columns")
    if (
        value.get("schema_name") != "phase03_cadence_first_ibe_schema_observation"
        or value.get("schema_version") != 1
        or value.get("campaign_id") != CAMPAIGN_ID
        or value.get("source", {}).get("table_name") != "ztf.ztf_current_meta_sci"
        or not isinstance(columns, list)
        or len(columns) != len(set(columns))
        or value.get("programid_exposed") is not False
        or "programid" in columns
        or not REQUIRED_COLUMNS.issubset(set(columns))
    ):
        raise CadenceFirstError("cadence_ibe_schema_evidence_invalid")
    artifact = {
        "path": resolved.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": "phase03_ibe_schema_observation",
        "media_type": "application/json",
    }
    return value, artifact


def assert_live_metadata_source_ready(schema: dict) -> None:
    """Require all scheduler fields while permitting no exposure program field."""
    validate_metadata_schema(schema.get("columns", []))


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_roster(root: Path) -> tuple[dict, dict]:
    root = root.resolve()
    path = root / ROSTER_PATH
    if path.is_symlink():
        raise CadenceFirstError("cadence_roster_symlink_rejected")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root)
    actual_hash, size = sha256_file(resolved)
    if actual_hash != ROSTER_SHA256:
        raise CadenceFirstError("cadence_roster_digest_mismatch")
    value = json.loads(resolved.read_text("utf-8"))
    if (
        value.get("schema_name") != "phase03_cadence_first_published_roster"
        or value.get("schema_version") != 1
        or value.get("campaign_id") != CAMPAIGN_ID
        or value.get("counts", {}).get("table_rows") != {"A1": 42, "A2": 26, "A3": 55}
        or value.get("counts", {}).get("total_rows") != 123
        or value.get("counts", {}).get("distinct_field_ids") != 65
        or value.get("counts", {}).get("transcriptions_identical") is not True
        or len(value.get("roster", [])) != 123
    ):
        raise CadenceFirstError("cadence_roster_schema_or_counts_invalid")
    return value, {
        "path": resolved.relative_to(root).as_posix(),
        "sha256": actual_hash,
        "size_bytes": size,
        "kind": "phase03_cadence_first_roster",
        "media_type": "application/json",
    }


def roster_keys(roster: dict) -> tuple[CadenceGroupKey, ...]:
    keys = [CadenceGroupKey(str(row["utc_date"]), int(row["field_id"])) for row in roster["roster"]]
    if len(keys) != ROSTER_QUERY_CAP or len(set(keys)) != ROSTER_QUERY_CAP:
        raise CadenceFirstError("cadence_roster_query_key_count_invalid")
    return tuple(sorted(keys, key=lambda key: (key.utc_date, key.field_id)))


def validate_metadata_schema(columns: Iterable[str]) -> None:
    """Require only documented science fields consumed by cadence construction."""
    actual = {str(column).strip().lower() for column in columns}
    missing = REQUIRED_COLUMNS - actual
    if missing:
        raise CadenceFirstError(
            "ibe_science_metadata_required_columns_missing:" + ",".join(sorted(missing))
        )


def metadata_query_params(key: CadenceGroupKey, center: tuple[float, float]) -> dict[str, str]:
    """Construct the exact UTC-day, field, zr query; no target or program input."""
    try:
        day = date.fromisoformat(key.utc_date)
    except ValueError as error:
        raise CadenceFirstError("cadence_roster_date_invalid") from error
    if not 0 <= center[0] < 360 or not -90 <= center[1] <= 90:
        raise CadenceFirstError("cadence_roster_center_invalid")
    start = Time(datetime.combine(day, datetime_time.min, UTC), scale="utc").jd
    end = Time(datetime.combine(day + timedelta(days=1), datetime_time.min, UTC), scale="utc").jd
    return {
        "WHERE": (
            f"obsjd>={start:.12f} AND obsjd<{end:.12f} AND field={key.field_id} AND filtercode='zr'"
        ),
        "COLUMNS": METADATA_COLUMNS,
        "ct": "csv",
    }


def parse_metadata_csv(body: bytes, key: CadenceGroupKey) -> tuple[dict, ...]:
    """Parse exact field/day/zr science rows without an unsupported program gate."""
    try:
        text = body.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise ValueError("missing_header")
        columns = {value.strip().lower() for value in reader.fieldnames}
        validate_metadata_schema(columns)
        rows = []
        seen: dict[tuple, dict] = {}
        day = date.fromisoformat(key.utc_date)
        start_jd = float(Time(datetime.combine(day, datetime_time.min, UTC), scale="utc").jd)
        end_jd = float(
            Time(datetime.combine(day + timedelta(days=1), datetime_time.min, UTC), scale="utc").jd
        )
        for source in reader:
            row = {str(name).strip().lower(): str(value).strip() for name, value in source.items()}
            # The campaign query never requests exposure-level program
            # attribution. Ignore an unexpected optional column so it cannot
            # enter row identity, validation, schedule ordering, or selection.
            row.pop("programid", None)
            if any(not row.get(name) for name in REQUIRED_COLUMNS):
                raise ValueError("null_required_value")
            int_fields = ("pid", "field", "ccdid", "qid", "expid", "infobits")
            for name in int_fields:
                if not row[name].isdecimal():
                    raise ValueError("invalid_integer_" + name)
            for name in (
                "obsjd",
                "exptime",
                "ra",
                "dec",
                "seeing",
                "maglimit",
                "crpix1",
                "crpix2",
                "crval1",
                "crval2",
                "cd11",
                "cd12",
                "cd21",
                "cd22",
                "ra1",
                "dec1",
                "ra2",
                "dec2",
                "ra3",
                "dec3",
                "ra4",
                "dec4",
            ):
                value = float(row[name])
                if not math.isfinite(value):
                    raise ValueError("nonfinite_" + name)
            row["field"] = str(int(row["field"]))
            row["ccdid"] = str(int(row["ccdid"]))
            row["qid"] = str(int(row["qid"]))
            row["expid"] = str(int(row["expid"]))
            if (
                int(row["field"]) != key.field_id
                or row["filtercode"] != "zr"
                or row["imgtypecode"] != "o"
                or not 1 <= int(row["ccdid"]) <= 16
                or not 1 <= int(row["qid"]) <= 4
                or len(row["filefracday"]) != 14
                or not row["filefracday"].isdecimal()
                or row["filefracday"][:8] != day.strftime("%Y%m%d")
                or not start_jd <= float(row["obsjd"]) < end_jd
            ):
                raise ValueError("ibe_row_not_in_exact_appendix_field_day_filter_scope")
            obsdate_text = row["obsdate"].replace("Z", "+00:00")
            try:
                obsdate = datetime.fromisoformat(obsdate_text)
            except ValueError as error:
                raise ValueError("ibe_obsdate_invalid") from error
            if obsdate.tzinfo is None:
                obsdate = obsdate.replace(tzinfo=UTC)
            if obsdate.astimezone(UTC).date() != day:
                raise ValueError("ibe_obsdate_not_in_exact_utc_day")
            identity = (
                row["filefracday"],
                int(row["field"]),
                int(row["ccdid"]),
                int(row["qid"]),
                row["filtercode"],
            )
            previous = seen.get(identity)
            if previous is not None and previous != row:
                raise ValueError("ibe_conflicting_duplicate_product_identity")
            seen[identity] = row
            rows.append(row)
        if len(rows) != len(seen):
            rows = list(seen.values())
        return tuple(
            sorted(
                rows,
                key=lambda row: (
                    int(row["expid"]),
                    float(row["obsjd"]),
                    int(row["ccdid"]),
                    int(row["qid"]),
                    row["filefracday"],
                    int(row["pid"]),
                ),
            )
        )
    except (UnicodeDecodeError, csv.Error, TypeError, KeyError, ValueError) as error:
        raise CadenceFirstError(f"ibe_metadata_response_invalid:{str(error)[:160]}") from error


def _utc_night(row: dict) -> str:
    return (
        Time(float(row["obsjd"]), format="jd", scale="utc")
        .to_datetime(timezone=UTC)
        .date()
        .isoformat()
    )


def _product_id(row: dict) -> tuple:
    return (
        row["filefracday"],
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        row["filtercode"],
    )


def _slot_key(row: dict) -> tuple[int, str, int]:
    return int(row["field"]), row["filtercode"], int(row["expid"])


def _row_time(row: dict) -> float:
    return float(row["obsjd"])


def _same_slot_signature(rows: list[dict]) -> bool:
    signatures = {
        (
            int(row["field"]),
            row["filtercode"],
            int(row["expid"]),
            row["filefracday"],
            float(row["obsjd"]),
            float(row["exptime"]),
        )
        for row in rows
    }
    return len(signatures) == 1


def _time_offset_minutes(left_jd: float, right_jd: float) -> float:
    return (right_jd - left_jd) * 1440.0


def _dense_segments(slots: list[dict]) -> list[list[dict]]:
    if not slots:
        return []
    segments = []
    current = [slots[0]]
    for slot in slots[1:]:
        gap = _time_offset_minutes(_row_time(current[-1]["rows"][0]), _row_time(slot["rows"][0]))
        if gap > DENSE_GAP_MINUTES:
            segments.append(current)
            current = [slot]
        else:
            current.append(slot)
    segments.append(current)
    result = []
    for segment in segments:
        if len(segment) < 30:
            continue
        gaps = [
            _time_offset_minutes(_row_time(left["rows"][0]), _row_time(right["rows"][0])) * 60.0
            for left, right in pairwise(segment)
        ]
        if gaps and float(median(gaps)) <= MAX_DENSE_MEDIAN_GAP_SECONDS:
            result.append(segment)
    return result


def _detector_schedule(
    slab: list[dict], ccdid: int, qid: int
) -> tuple[float, tuple[int, ...]] | None:
    available = [
        index
        for index, slot in enumerate(slab)
        if any(int(row["ccdid"]) == ccdid and int(row["qid"]) == qid for row in slot["rows"])
    ]
    if not available or available[0] != 0:
        return None

    @cache
    def choose(member_index: int, previous_available_pos: int):
        if member_index == SELECTED_MEMBERS:
            return 0.0, ()
        previous_slot_idx = available[previous_available_pos]
        previous_time = _row_time(slab[previous_slot_idx]["rows"][0])
        best = None
        need_after = SELECTED_MEMBERS - member_index - 1
        for pos in range(previous_available_pos + 1, len(available) - need_after):
            slot_idx = available[pos]
            current_time = _row_time(slab[slot_idx]["rows"][0])
            gap = _time_offset_minutes(previous_time, current_time)
            span = _time_offset_minutes(_row_time(slab[0]["rows"][0]), current_time)
            if gap < GAP_MINUTES[0]:
                continue
            if gap > GAP_MINUTES[1] or span > SPAN_MINUTES[1]:
                break
            tail = choose(member_index + 1, pos)
            if tail is None:
                continue
            exposure_id = int(slab[slot_idx]["expid"])
            cost = ((span - TARGET_OFFSETS_MINUTES[member_index]) ** 2) + tail[0]
            candidate = (cost, (exposure_id, *tail[1]))
            if best is None or candidate < best:
                best = candidate
        return best

    # The initial exposure is fixed at the first member, so solve for the
    # remaining five target slots, preserving the DP's deterministic tie key.
    result = choose(1, 0)
    if result is None:
        return None
    selected = (int(slab[0]["expid"]), *result[1])
    selected_slots = [
        next(slot for slot in slab if int(slot["expid"]) == expid) for expid in selected
    ]
    times = [_row_time(slot["rows"][0]) for slot in selected_slots]
    gaps = [_time_offset_minutes(a, b) for a, b in pairwise(times)]
    span = _time_offset_minutes(times[0], times[-1])
    if (
        len(set(selected)) != SELECTED_MEMBERS
        or any(not GAP_MINUTES[0] <= gap <= GAP_MINUTES[1] for gap in gaps)
        or not SPAN_MINUTES[0] <= span <= SPAN_MINUTES[1]
    ):
        return None
    return result[0], selected


def _schedule_group(
    group_key: tuple[str, int, str],
    rows: list[dict],
    exclusions: set[tuple],
    request_evidence: dict,
) -> dict:
    slots_by_id: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        slots_by_id[int(row["expid"])].append(row)
    slots = []
    inconsistent_slots = []
    for expid, product_rows in slots_by_id.items():
        product_rows.sort(key=lambda row: (int(row["ccdid"]), int(row["qid"]), _product_id(row)))
        if not _same_slot_signature(product_rows):
            inconsistent_slots.append(expid)
            continue
        slots.append({"expid": expid, "rows": product_rows, "obsjd": _row_time(product_rows[0])})
    slots.sort(key=lambda slot: (slot["obsjd"], slot["expid"]))
    if len(slots_by_id) > MAX_EXPOSURE_SLOTS_PER_GROUP:
        return {
            "group": list(group_key),
            "status": "unavailable_exposure_slot_cap",
            "request_evidence": request_evidence,
            "distinct_exposure_slots": len(slots_by_id),
            "usable_exposure_slots": len(slots),
            "inconsistent_exposure_slots": sorted(inconsistent_slots),
        }
    quadrants = sorted({(int(row["ccdid"]), int(row["qid"])) for row in rows})
    if len(quadrants) > MAX_QUADRANTS_PER_GROUP:
        return {
            "group": list(group_key),
            "status": "unavailable_quadrant_cap",
            "request_evidence": request_evidence,
            "distinct_exposure_slots": len(slots),
            "quadrant_count": len(quadrants),
            "inconsistent_exposure_slots": sorted(inconsistent_slots),
        }

    legal_segments = _dense_segments(slots)
    slabs = []
    rejected_short_slabs = 0
    for segment_index, segment in enumerate(legal_segments):
        for first_index, first in enumerate(segment):
            limit = _row_time(first["rows"][0]) + SLAB_MINUTES / 1440.0
            slab = [slot for slot in segment[first_index:] if slot["obsjd"] <= limit]
            if len(slab) < SELECTED_MEMBERS:
                rejected_short_slabs += 1
                continue
            slabs.append(
                {
                    "segment_index": segment_index,
                    "slots": slab,
                    "first_time": slab[0]["obsjd"],
                    "ordered_exposure_ids": [int(slot["expid"]) for slot in slab],
                }
            )
    slabs.sort(
        key=lambda item: (
            -len(item["slots"]),
            item["first_time"],
            tuple(item["ordered_exposure_ids"]),
        )
    )
    selected = None
    for rank, slab_info in enumerate(slabs):
        slab = slab_info["slots"]
        candidates = []
        for ccdid, qid in quadrants:
            result = _detector_schedule(slab, ccdid, qid)
            if result is None:
                continue
            cost, exposure_ids = result
            candidate_products = []
            excluded = []
            by_slot = {int(slot["expid"]): slot for slot in slab}
            for expid in exposure_ids:
                row = next(
                    row
                    for row in by_slot[expid]["rows"]
                    if int(row["ccdid"]) == ccdid and int(row["qid"]) == qid
                )
                product_id = _product_id(row)
                candidate_products.append(row)
                if product_id in exclusions:
                    excluded.append(list(product_id))
            candidates.append(
                {
                    "cost_squared_minutes": float(cost),
                    "exposure_ids": list(exposure_ids),
                    "ccdid": ccdid,
                    "qid": qid,
                    "rows": candidate_products,
                    "excluded_product_identities": excluded,
                }
            )
        if candidates:
            candidates.sort(
                key=lambda item: (
                    item["cost_squared_minutes"],
                    tuple(item["exposure_ids"]),
                    item["ccdid"],
                    item["qid"],
                )
            )
            chosen = candidates[0]
            if chosen["excluded_product_identities"]:
                # Schedule is truth-free and fixed; if its best detector is
                # excluded, keep the schedule and only retain non-excluded
                # detector alternatives from the same six exposure IDs.
                pass
            alternatives = []
            for ccdid, qid in quadrants:
                by_slot = {int(slot["expid"]): slot for slot in slab}
                selected_rows = []
                for expid in chosen["exposure_ids"]:
                    slot_rows = by_slot[expid]["rows"]
                    match = next(
                        (
                            row
                            for row in slot_rows
                            if int(row["ccdid"]) == ccdid and int(row["qid"]) == qid
                        ),
                        None,
                    )
                    if match is None:
                        selected_rows = []
                        break
                    selected_rows.append(match)
                if len(selected_rows) != SELECTED_MEMBERS:
                    continue
                excluded = [
                    list(_product_id(row))
                    for row in selected_rows
                    if _product_id(row) in exclusions
                ]
                alternatives.append(
                    {
                        "ccdid": ccdid,
                        "qid": qid,
                        "product_identities": [list(_product_id(row)) for row in selected_rows],
                        "exposure_ids": list(chosen["exposure_ids"]),
                        "excluded_product_identities": excluded,
                        "status": "excluded_historical_product" if excluded else "eligible",
                    }
                )
            if alternatives:
                selected = {
                    "slab_rank": rank,
                    "slab_start_obsjd": float(slab[0]["obsjd"]),
                    "slab_exposure_count": len(slab),
                    "objective_squared_minutes": chosen["cost_squared_minutes"],
                    "ordered_exposure_ids": chosen["exposure_ids"],
                    "alternatives": alternatives,
                    "dense_segment_count": len(legal_segments),
                    "eligible_dense_segment_sizes": [len(segment) for segment in legal_segments],
                    "rejected_short_slabs": rejected_short_slabs,
                    "ranked_slab_count": len(slabs),
                }
                break
    if selected is None:
        return {
            "group": list(group_key),
            "status": "no_legal_six_exposure_schedule",
            "request_evidence": request_evidence,
            "distinct_exposure_slots": len(slots),
            "inconsistent_exposure_slots": sorted(inconsistent_slots),
            "eligible_dense_segment_sizes": [len(segment) for segment in legal_segments],
            "ranked_slab_count": len(slabs),
            "rejected_short_slabs": rejected_short_slabs,
        }
    if not any(item["status"] == "eligible" for item in selected["alternatives"]):
        return {
            "group": list(group_key),
            "status": "all_detector_alternatives_excluded",
            "request_evidence": request_evidence,
            **selected,
        }
    return {
        "group": list(group_key),
        "status": "scheduled",
        "request_evidence": request_evidence,
        **selected,
    }


def load_exclusions(root: Path) -> tuple[set[tuple], dict]:
    root = root.resolve()
    path = root / EXCLUSIONS_PATH
    if path.is_symlink():
        raise CadenceFirstError("cadence_exclusion_list_symlink_rejected")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root)
    digest, size = sha256_file(resolved)
    if digest != EXCLUSIONS_SHA256:
        raise CadenceFirstError("cadence_exclusion_list_digest_mismatch")
    value = json.loads(resolved.read_text("utf-8"))
    identities = value.get("identities")
    if (
        value.get("identity_count") != len(identities or [])
        or value.get("identity_set_sha256")
        != hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()
    ):
        raise CadenceFirstError("cadence_exclusion_list_identity_digest_mismatch")
    parsed = {
        (str(row[0]), int(row[1]), int(row[2]), int(row[3]), str(row[4])) for row in identities
    }
    return parsed, {
        "path": resolved.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": "phase03_exposure_exclusion_list",
        "media_type": "application/json",
    }


def build_cadence_population(
    rows: Iterable[dict], roster: dict, exclusions: set[tuple], request_statuses: Iterable[dict]
) -> dict:
    """Build the deterministic truth-free field/night schedule inventory."""
    expected_keys = {(key.utc_date, key.field_id) for key in roster_keys(roster)}
    rows_by_group: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    status_by_key = {}
    for status in request_statuses:
        key = (str(status.get("utc_date")), int(status.get("field_id")))
        if key not in expected_keys or key in status_by_key:
            raise CadenceFirstError("cadence_request_status_key_invalid_or_duplicate")
        if status.get("status") not in {
            "complete_nonempty",
            "complete_empty",
            "failed",
            "not_attempted",
        }:
            raise CadenceFirstError("cadence_request_status_value_invalid")
        status_by_key[key] = status
    if set(status_by_key) != expected_keys:
        raise CadenceFirstError("cadence_request_status_domain_incomplete")
    for utc_date, field_id in expected_keys:
        rows_by_group[(utc_date, field_id, "zr")]
    unique_rows: dict[tuple, dict] = {}
    for raw in rows:
        row = {str(key).lower(): str(value) for key, value in raw.items()}
        key = (_utc_night(row), int(row["field"]))
        if key not in expected_keys:
            raise CadenceFirstError("cadence_metadata_row_not_in_appendix_roster")
        if row.get("filtercode") != "zr":
            raise CadenceFirstError("cadence_metadata_row_filter_mismatch")
        group = (key[0], key[1], row["filtercode"])
        identity = _product_id(row)
        previous = unique_rows.get(identity)
        if previous is not None and previous != row:
            raise CadenceFirstError("cadence_metadata_conflicting_duplicate_product")
        unique_rows[identity] = row
        rows_by_group[group].append(row)
    for group, group_rows in rows_by_group.items():
        request_status = status_by_key[(group[0], group[1])]["status"]
        if (request_status == "complete_nonempty") != bool(group_rows):
            raise CadenceFirstError("cadence_metadata_request_row_count_disagrees_with_status")
    scheduled = []
    for group, group_rows in sorted(
        rows_by_group.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        request_evidence = status_by_key[(group[0], group[1])]
        scheduled.append(_schedule_group(group, group_rows, exclusions, request_evidence))
    scheduled.sort(
        key=lambda item: (
            item["group"][0],
            item["group"][1],
            tuple(item.get("ordered_exposure_ids", [])),
        )
    )
    used_exposures = set()
    overlap_rejections = []
    windows = []
    for item in scheduled:
        if item["status"] != "scheduled":
            continue
        identity_set = set(item["ordered_exposure_ids"])
        if used_exposures.intersection(identity_set):
            overlap_rejections.append(
                {
                    "group": item["group"],
                    "exposure_ids": item["ordered_exposure_ids"],
                    "reason": "overlapping_focal_plane_exposure_ids",
                }
            )
            item["status"] = "rejected_exposure_overlap"
            continue
        used_exposures.update(identity_set)
        windows.append(item)
    return {
        "schema_name": "phase03_cadence_first_population",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan_sha256": PLAN_SHA256,
        "status": "success",
        "truth_free": True,
        "detector_outputs_consulted": False,
        "roster_key_count": len(expected_keys),
        "metadata_request_status_counts": {
            status: sum(1 for record in status_by_key.values() if record["status"] == status)
            for status in ("complete_nonempty", "complete_empty", "failed", "not_attempted")
        },
        "metadata_product_row_count": len(unique_rows),
        "field_night_group_count": len(scheduled),
        "frozen_window_count": len(windows),
        "groups": scheduled,
        "frozen_windows": windows,
        "overlap_rejections": overlap_rejections,
    }


def require_truth_commitment(
    value: dict, *, plan_sha256: str, code_head: str, cadence_sha256: str
) -> None:
    """Truth stage guard: require exact remotely verified cadence binding."""
    if (
        value.get("campaign_id") != CAMPAIGN_ID
        or value.get("plan_sha256") != plan_sha256
        or value.get("code_head") != code_head
        or value.get("cadence_population_sha256") != cadence_sha256
        or value.get("private_remote_verified") is not True
        or value.get("commitment_commit") != value.get("remote_head")
    ):
        raise CadenceFirstError("cadence_population_lacks_verified_private_truth_gate")
