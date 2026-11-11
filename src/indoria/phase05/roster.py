"""Provenance-gated, truth-free Phase 05 retained-metadata roster.

The module consumes only the retained Phase 03 IBE metadata corpus and
identity-only projections from prior-phase provenance.  It deliberately does
not import any truth client, score, detection, or candidate-result module.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from itertools import pairwise
from pathlib import Path
from statistics import median

from indoria.benchmark.cadence_first import CadenceGroupKey, parse_metadata_csv
from indoria.provenance.hashing import sha256_file

PLAN_SHA256 = "eee09eaf07409e06e5bd5ae486f5bcaa19797cd56d09abab142e3ba7cd6eb53b"
PLAN_COMMIT = "736b9872d47730da80b4e486b7866969f0dba325"
AMENDMENT_SHA256 = "72946eebe0e7f69c5ff9d3e4df1c2d4bc96fa08271034803f67f18f0f39cc5b9"
CAMPAIGN_ID = "phase05-blind-v1"
PHASE03_ROOT = Path("data/derived/phase03-cadence-first-v1")
SOURCE_CORPUS_PATH = PHASE03_ROOT / "ibe-corpus.json"
SOURCE_ROSTER_PATH = Path("data/reference/phase03-cadence-first-roster.json")
SOURCE_ROSTER_SHA256 = "1b7eb4871bc03fc17d5465f2b755df8697f376016a0c07e752e2d628f6f425d3"
SOURCE_CORPUS_REQUESTS = 123
SOURCE_FILTER = "zr"
SOURCE_START = "2018-06-15"
SOURCE_END = "2019-01-15"

PHASE02_EXCLUSIONS_PATH = Path("data/reference/phase03-object-aware-exposure-exclusions.json")
PHASE02_EXCLUSIONS_SHA256 = "eb0ed6acc1ced9e0bb939f160e64a5709bd84dc695ac2a0bee5aefcfa4c60097"
PHASE02_TIER_B_OBSERVATION = Path(
    "runs/phase02/phase02-closure-retained-optimized2-20261105/observation-set.json"
)
PHASE02_TIER_B_SHA256 = "68265aac3abf08c9f344d9858329c8eac4ff085acf84a05355cb2420491f6977"
PHASE03_POPULATION_PATH = PHASE03_ROOT / "cadence-population.json"
PHASE03_POPULATION_SHA256 = "4cf8c28e0fc0837b6c5d2cce7f48eb6f297b134920dc8b3803c3610ecf59c6ca"
PHASE03_FREEZE_B_SHA256 = "d46fa6a5f4ee26cc62fde10f55309131daaa255177066a525f7ce1050d8ee76b"
PHASE03_FREEZE_C_SHA256 = "a510faa9c11bb42532b1eb6648dc84eb78e09a29ea77886921367ce6ef4d2621"
PHASE03_INVENTORY_PATH = PHASE03_ROOT / "cadence-first-inventory.json"
PHASE03_OBJECT_AWARE_DISCOVERY = Path(
    "data/derived/phase03-object-aware-v1/discovery/benchmark-discovery-corrected-offline-reparse-cli.json"
)
PHASE04_NATIVE_ROSTER_PATH = Path("data/derived/phase04/native-roster.json")
PHASE04_NATIVE_ROSTER_SHA256 = "1851bdb5a1aa0fa37f8e2bf7f6505272355d6dca3621236b85bf1b832cbbb6f6"

MAX_EXPOSURES_PER_GROUP = 512
MAX_DETECTOR_ALTERNATIVES = 64
SELECTED_EXPOSURES = 6
DENSE_BREAK_MINUTES = 5.0
DENSE_MAX_MEDIAN_GAP_SECONDS = 120.0
MIN_SEGMENT_EXPOSURES = 30
MIN_SELECTED_GAP_MINUTES = 2.0
MAX_SELECTED_GAP_MINUTES = 40.0
SHORT_MIN_SPAN_MINUTES = 20.0
SHORT_MAX_SPAN_MINUTES = 50.0  # exclusive
LONG_MIN_SPAN_MINUTES = 50.0
LONG_MAX_SPAN_MINUTES = 120.0  # inclusive
SHORT_TARGET_OFFSETS = (0.0, 8.0, 16.0, 24.0, 32.0, 40.0)
LONG_TARGET_OFFSETS = (0.0, 14.0, 28.0, 42.0, 56.0, 70.0)
ROSTER_CAP = 24
STRATUM_CAP = 12
ROSTER_MINIMUM = 16


class Phase05RosterError(ValueError):
    """A retained-source, provenance, or deterministic-scheduler violation."""


@dataclass(frozen=True)
class ExposureSlot:
    expid: int
    obsjd: float
    filefracday: str
    exptime: float
    alternatives: tuple[tuple[int, int, tuple[str, int, int, int, str]], ...]

    @property
    def identity(self) -> tuple[str, int]:
        # ZTF expid is a focal-plane exposure identity. filefracday remains in
        # the key as an independent guard against malformed/recycled IDs.
        return self.filefracday, self.expid


@dataclass(frozen=True)
class WindowCandidate:
    field_id: int
    utc_night: str
    ccdid: int
    qid: int
    stratum: str
    exposure_ids: tuple[int, ...]
    product_identities: tuple[tuple[str, int, int, int, str], ...]
    start_obsjd: float
    end_obsjd: float
    objective_squared_minutes: float
    queue_sha256: str

    @property
    def physical_window_id(self) -> str:
        payload = [
            CAMPAIGN_ID,
            self.field_id,
            self.utc_night,
            self.ccdid,
            self.qid,
            list(self.exposure_ids),
        ]
        return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _artifact(root: Path, relative: Path, expected_sha: str | None = None) -> dict:
    path = root / relative
    if path.is_symlink():
        raise Phase05RosterError(f"provenance_symlink_rejected:{relative.as_posix()}")
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve())
    digest, size = sha256_file(resolved)
    if expected_sha is not None and digest != expected_sha:
        raise Phase05RosterError(f"provenance_digest_mismatch:{relative.as_posix()}")
    return {
        "path": relative.as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "media_type": "application/json",
    }


def _load_json(root: Path, relative: Path, expected_sha: str | None = None) -> tuple[dict, dict]:
    artifact = _artifact(root, relative, expected_sha)
    return json.loads((root / relative).read_text("utf-8")), artifact


def _metadata_rows(root: Path) -> tuple[list[dict], list[dict], dict]:
    corpus, corpus_artifact = _load_json(root, SOURCE_CORPUS_PATH)
    if (
        corpus.get("campaign_id") != "phase03-cadence-first-v1"
        or corpus.get("inventory_complete") is not True
        or corpus.get("truth_or_detector_outputs_consulted") is not False
        or len(corpus.get("requests", [])) != SOURCE_CORPUS_REQUESTS
        or corpus.get("parsed_row_count") <= 0
    ):
        raise Phase05RosterError("retained_metadata_corpus_not_complete_truth_free")

    roster, roster_artifact = _load_json(root, SOURCE_ROSTER_PATH, SOURCE_ROSTER_SHA256)
    roster_by_key = {
        (str(row["utc_date"]), int(row["field_id"])) for row in roster.get("roster", [])
    }
    expected_order = sorted(roster_by_key, key=lambda item: (item[0], item[1]))
    if len(roster_by_key) != SOURCE_CORPUS_REQUESTS:
        raise Phase05RosterError("retained_metadata_roster_key_count_invalid")

    rows: list[dict] = []
    response_parents = []
    seen_order = []
    for request in corpus["requests"]:
        key = (str(request.get("utc_date")), int(request.get("field_id")))
        seen_order.append(key)
        if not SOURCE_START <= key[0] <= SOURCE_END:
            raise Phase05RosterError("retained_metadata_request_outside_frozen_date_domain")
        if key not in roster_by_key:
            raise Phase05RosterError("retained_metadata_request_outside_published_roster")
        if request.get("status") not in {"complete_nonempty", "complete_empty"}:
            raise Phase05RosterError("retained_metadata_request_not_successful")
        response = request.get("response") or {}
        body_path = Path(str(response.get("path", "")))
        body = _artifact(root, body_path, str(response.get("sha256")))
        if body["size_bytes"] != int(response.get("size_bytes", -1)):
            raise Phase05RosterError("retained_metadata_body_size_mismatch")
        key_obj = CadenceGroupKey(key[0], key[1])
        parsed = parse_metadata_csv((root / body_path).read_bytes(), key_obj)
        rows.extend(parsed)
        response_parents.append(
            {
                "utc_date": key[0],
                "field_id": key[1],
                "status": request["status"],
                "http_status": request.get("http_status"),
                "request_key": request.get("request_key"),
                "response": body,
            }
        )
    if seen_order != expected_order:
        raise Phase05RosterError("retained_metadata_request_order_not_canonical")
    if len(rows) != int(corpus["parsed_row_count"]):
        raise Phase05RosterError("retained_metadata_row_count_mismatch")
    return (
        rows,
        response_parents,
        {
            "corpus": corpus_artifact,
            "published_roster": roster_artifact,
        },
    )


def _product_identity(row: dict) -> tuple[str, int, int, int, str]:
    return (
        str(row["filefracday"]),
        int(row["field"]),
        int(row["ccdid"]),
        int(row["qid"]),
        str(row["filtercode"]),
    )


def _utc_night(row: dict) -> str:
    value = str(row["obsdate"]).replace("Z", "+00:00")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).date().isoformat()


def _group_rows(rows: Iterable[dict]) -> dict[tuple[str, int], list[dict]]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    seen_products: dict[tuple, dict] = {}
    for row in rows:
        if row.get("filtercode") != SOURCE_FILTER:
            raise Phase05RosterError("retained_metadata_filter_mismatch")
        key = (_utc_night(row), int(row["field"]))
        identity = _product_identity(row)
        previous = seen_products.get(identity)
        if previous is not None and previous != row:
            raise Phase05RosterError("retained_metadata_conflicting_product_alias")
        if previous is None:
            seen_products[identity] = row
            grouped[key].append(row)
    return grouped


def _fieldnight(row: dict) -> tuple[str, int]:
    return _utc_night(row), int(row["field"])


def _parse_product_set(rows: Iterable) -> set[tuple[str, int, int, int, str]]:
    result = set()
    for value in rows:
        if not isinstance(value, (list, tuple)) or len(value) != 5:
            raise Phase05RosterError("historical_product_identity_invalid")
        result.add((str(value[0]), int(value[1]), int(value[2]), int(value[3]), str(value[4])))
    return result


def _successful_truth_groups(stage_a: Iterable[dict]) -> tuple[set[tuple[str, int]], Counter]:
    """Project successful nonempty Phase 03 truth rows to date/field only."""
    groups: set[tuple[str, int]] = set()
    statuses: Counter = Counter()
    for row in stage_a:
        semantics = str(row.get("response_semantics") or row.get("status") or "unknown")
        statuses[semantics] += 1
        if semantics == "complete_nonempty":
            group = row.get("group")
            if not isinstance(group, list) or len(group) != 3:
                raise Phase05RosterError("phase03_truth_group_identity_missing")
            groups.add((str(group[0]), int(group[1])))
    return groups, statuses


def _positive_object_aware_groups(records: Iterable[dict]) -> set[tuple[str, int]]:
    """Project positive object-aware source rows to field/night only."""
    groups = set()
    for row in records:
        if row.get("status") != "complete" or int(row.get("hit_count", 0)) <= 0:
            continue
        group = row.get("group")
        if not isinstance(group, list) or len(group) != 5:
            raise Phase05RosterError("object_aware_positive_group_identity_missing")
        groups.add((str(group[4]), int(group[0])))
    return groups


def _build_exclusions(root: Path, planning_root: Path, rows: list[dict]) -> tuple[dict, dict]:
    by_product = {_product_identity(row): row for row in rows}
    for relative, expected in (
        (Path("plans/PHASE-05-PLAN.md"), PLAN_SHA256),
        (Path("records/PHASE-05-REVIEWER-AMENDMENT.md"), AMENDMENT_SHA256),
    ):
        path = planning_root / relative
        if path.is_symlink() or not path.is_file():
            raise Phase05RosterError(f"planning_authority_missing:{relative.as_posix()}")
        digest, _ = sha256_file(path)
        if digest != expected:
            raise Phase05RosterError(f"planning_authority_digest_mismatch:{relative.as_posix()}")
    planning_head = subprocess.run(
        ["git", "-C", str(planning_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if planning_head != PLAN_COMMIT:
        raise Phase05RosterError("planning_authority_head_mismatch")
    sources: list[dict] = []
    excluded_by_reason: dict[str, set[tuple[str, int]]] = defaultdict(set)
    exposed_image_fields: set[int] = set()
    exposed_image_nights: set[str] = set()
    excluded_exposures: set[tuple[str, int]] = set()
    excluded_products: set[tuple[str, int, int, int, str]] = set()
    excluded_filefracdays: set[str] = set()

    phase02, phase02_artifact = _load_json(root, PHASE02_EXCLUSIONS_PATH, PHASE02_EXCLUSIONS_SHA256)
    identities = _parse_product_set(phase02.get("identities", []))
    if phase02.get("identity_count") != len(identities):
        raise Phase05RosterError("phase02_historical_exclusion_count_mismatch")
    identity_set_sha = hashlib.sha256(
        json.dumps(phase02["identities"], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if identity_set_sha != phase02.get("identity_set_sha256"):
        raise Phase05RosterError("phase02_historical_exclusion_digest_mismatch")
    sources.append(
        {
            "role": "phase02_phase03_inspected_product_identity_union",
            "artifact": phase02_artifact,
            "identity_count": len(identities),
            "identity_set_sha256": identity_set_sha,
        }
    )
    for identity in identities:
        excluded_products.add(identity)
        filefracday, field_id, *_ = identity
        night = f"{filefracday[:4]}-{filefracday[4:6]}-{filefracday[6:8]}"
        exposed_image_fields.add(field_id)
        exposed_image_nights.add(night)
        excluded_by_reason["phase02_phase03_inspected_field_or_night"].add((night, field_id))
        excluded_filefracdays.add(filefracday)
    for row in rows:
        filefracday = str(row["filefracday"])
        if filefracday in excluded_filefracdays:
            excluded_exposures.add((filefracday, int(row["expid"])))

    tier_b, tier_b_artifact = _load_json(root, PHASE02_TIER_B_OBSERVATION, PHASE02_TIER_B_SHA256)
    if tier_b.get("schema_name") != "observation_set" or len(tier_b.get("exposures", [])) != 6:
        raise Phase05RosterError("accepted_phase02_tier_b_parent_invalid")
    tier_b_products = set()
    for exposure in tier_b["exposures"]:
        row = exposure.get("row", {})
        identity = (
            str(row.get("filefracday")),
            int(row.get("field")),
            int(row.get("ccdid")),
            int(row.get("qid")),
            str(row.get("filtercode")),
        )
        tier_b_products.add(identity)
        night = str(exposure.get("start_utc", ""))[:10]
        field_id = int(row["field"])
        exposed_image_fields.add(field_id)
        exposed_image_nights.add(night)
        excluded_by_reason["phase02_tier_b_background"].add((night, field_id))
        excluded_products.add(identity)
        # The frozen observation-set row intentionally stores product-level
        # identity only. Join it to the retained metadata row when available;
        # the product identity itself remains an exclusion if it is not.
        retained = by_product.get(identity)
        if retained is not None:
            excluded_exposures.add((identity[0], int(retained["expid"])))
    sources.append(
        {
            "role": "phase02_tier_b_background",
            "artifact": tier_b_artifact,
            "product_count": len(tier_b_products),
            "observation_set_record_id": tier_b.get("record_id"),
        }
    )

    phase04, phase04_artifact = _load_json(
        root, PHASE04_NATIVE_ROSTER_PATH, PHASE04_NATIVE_ROSTER_SHA256
    )
    if phase04.get("campaign_id") != "phase04-v1" or len(phase04.get("windows", [])) != 32:
        raise Phase05RosterError("phase04_native_roster_invalid")
    phase04_products = set()
    phase04_windows = []
    for window in phase04["windows"]:
        field_id = int(window["field_id"])
        night = str(window["utc_night"])
        products = _parse_product_set(window.get("product_identities", []))
        phase04_products.update(products)
        exposed_image_fields.add(field_id)
        exposed_image_nights.add(night)
        excluded_by_reason["phase04_acquired_native_window"].add((night, field_id))
        for product in products:
            excluded_products.add(product)
        exposure_ids = [int(value) for value in window.get("window_exposure_ids", [])]
        ordered_products = sorted(products)
        if len(ordered_products) != len(exposure_ids):
            raise Phase05RosterError("phase04_window_exposure_identity_count_mismatch")
        excluded_exposures.update(
            (product[0], expid)
            for product, expid in zip(ordered_products, exposure_ids, strict=True)
        )
        phase04_windows.append(
            {
                "window_id": str(window["window_id"]),
                "field_id": field_id,
                "utc_night": night,
                "product_identities": [list(item) for item in sorted(products)],
            }
        )
    sources.append(
        {
            "role": "phase04_acquired_native_windows",
            "artifact": phase04_artifact,
            "window_count": len(phase04_windows),
            "windows": phase04_windows,
        }
    )

    # The accepted eight Phase 03 windows are identity-only here. Candidate
    # content and truth associations are never opened by the roster builder.
    p03_freeze_path = PHASE03_ROOT / "freeze-b.json"
    p03_freeze, p03_freeze_artifact = _load_json(root, p03_freeze_path, PHASE03_FREEZE_B_SHA256)
    freeze_c_path = PHASE03_ROOT / "freeze-c-distinct-preparation.json"
    freeze_c, freeze_c_artifact = _load_json(root, freeze_c_path, PHASE03_FREEZE_C_SHA256)
    p03_case_entries = freeze_b_case_entries(p03_freeze)
    accepted_case_ids = {str(entry.get("case_id")) for entry in p03_case_entries}
    if len(accepted_case_ids) != 8:
        raise Phase05RosterError("phase03_freeze_b_case_count_invalid")
    accepted_case_order = [str(entry.get("case_id")) for entry in p03_case_entries]
    freeze_c_case_order = freeze_c.get("case_order")
    freeze_c_case_ids = [str(entry.get("case_id")) for entry in freeze_c.get("cases", [])]
    if (
        freeze_c_case_order != accepted_case_order
        or freeze_c_case_ids != accepted_case_order
        or freeze_c.get("status") != "success"
    ):
        raise Phase05RosterError("phase03_freeze_c_case_order_mismatch")
    inventory_ref = p03_freeze.get("inventory") or {}
    inventory_path = Path(str(inventory_ref.get("path", "")))
    inventory, inventory_artifact = _load_json(
        root, inventory_path, str(inventory_ref.get("sha256"))
    )
    if len(inventory.get("inventory_cases", [])) != 35:
        raise Phase05RosterError("phase03_accepted_identity_inventory_invalid")
    accepted_case_pairs = {
        (str(entry.get("case_id")), str(entry.get("window_id"))) for entry in p03_case_entries
    }
    joined_inventory_cases: dict[tuple[str, str], dict] = {}
    for entry in inventory["inventory_cases"]:
        key = (str(entry.get("case_id")), str(entry.get("window_id")))
        if key not in accepted_case_pairs:
            continue
        previous = joined_inventory_cases.get(key)
        if previous is not None and previous.get("product_tuple") != entry.get("product_tuple"):
            raise Phase05RosterError("phase03_accepted_case_inventory_join_conflict")
        joined_inventory_cases.setdefault(key, entry)
    selected_inventory_cases = list(joined_inventory_cases.values())
    if len(selected_inventory_cases) != 8:
        raise Phase05RosterError("phase03_freeze_b_case_inventory_join_invalid")
    p03_case_products: set[tuple[str, int, int, int, str]] = set()
    for entry in selected_inventory_cases:
        product_tuple = _parse_product_set(entry.get("product_tuple", []))
        if len(product_tuple) != 6:
            raise Phase05RosterError("phase03_accepted_case_product_count_invalid")
        p03_case_products.update(product_tuple)
    bundle_parents = []
    for entry in p03_case_entries:
        bundle = entry.get("bundle") or {}
        bundle_path = Path(str(bundle.get("path", "")))
        bundle_artifact = _artifact(root, bundle_path, str(bundle.get("sha256")))
        bundle_value = json.loads((root / bundle_path).read_text("utf-8"))
        if bundle_value.get("schema_name") != "blind_bundle":
            raise Phase05RosterError("phase03_blind_bundle_identity_invalid")
        bundle_parents.append(bundle_artifact)
    for product in p03_case_products:
        excluded_products.add(product)
        old = by_product.get(product)
        night = (
            _utc_night(old)
            if old is not None
            else (f"{product[0][:4]}-{product[0][4:6]}-{product[0][6:8]}")
        )
        field_id = int(old["field"]) if old is not None else int(product[1])
        exposed_image_fields.add(field_id)
        exposed_image_nights.add(night)
        excluded_by_reason["phase03_accepted_exposed_case"].add((night, field_id))
        if old is not None:
            excluded_exposures.add((product[0], int(old["expid"])))
    sources.append(
        {
            "role": "phase03_accepted_case_identity_inventory",
            "artifact": inventory_artifact,
            "case_count": len(selected_inventory_cases),
            "selected_case_count": len(accepted_case_ids),
            "bundle_artifacts": bundle_parents,
        }
    )
    sources.extend(
        [
            {
                "role": "phase03_freeze_b_identity_parent",
                "artifact": p03_freeze_artifact,
                "record_id": p03_freeze.get("record_id"),
            },
            {
                "role": "phase03_freeze_c_identity_parent",
                "artifact": freeze_c_artifact,
                "record_id": freeze_c.get("record_id"),
            },
        ]
    )

    # Phase 03 truth-only object exposure is projected to field/night. The
    # builder reads the accepted inventory's stage-A *status and group only*;
    # object numbers, response rows, detections, and scores are not copied.
    p03_inventory, p03_inventory_artifact = _load_json(root, PHASE03_INVENTORY_PATH)
    truth_positive_groups: set[tuple[str, int]] = set()
    stage_a = p03_inventory.get("stage_a", [])
    if len(stage_a) != 122:
        raise Phase05RosterError("phase03_truth_status_inventory_count_invalid")
    truth_request_status_counts = Counter(
        (str(request.get("service")), str(request.get("status")))
        for request in p03_inventory.get("truth_requests", [])
    )
    truth_request_status_by_service: dict[str, Counter] = defaultdict(Counter)
    for (service, status), count in truth_request_status_counts.items():
        truth_request_status_by_service[service][status] = count
    stage_a_statuses = Counter()
    for row in stage_a:
        status = str(row.get("response_semantics") or row.get("status") or "unknown")
        stage_a_statuses[status] += 1
        if status == "complete_nonempty":
            group = row.get("group")
            if not isinstance(group, list) or len(group) != 3:
                raise Phase05RosterError("phase03_truth_group_identity_missing")
            truth_positive_groups.add((str(group[0]), int(group[1])))
    for group in truth_positive_groups:
        excluded_by_reason["phase03_successful_nonempty_truth"].add(group)

    # The object-aware-v1 stage is included only through positive physical
    # group projections. Object identities are intentionally omitted.
    oa, oa_artifact = _load_json(root, PHASE03_OBJECT_AWARE_DISCOVERY)
    object_aware_positive_groups = set()
    for row in oa.get("groups", []):
        if row.get("status") != "complete" or int(row.get("hit_count", 0)) <= 0:
            continue
        group = row.get("group")
        if not isinstance(group, list) or len(group) < 5:
            raise Phase05RosterError("object_aware_positive_group_identity_missing")
        object_aware_positive_groups.add((str(group[4]), int(group[0])))
    for group in object_aware_positive_groups:
        excluded_by_reason["phase03_object_aware_positive_truth_group"].add(group)

    sources.extend(
        [
            {
                "role": "phase03_successful_truth_status_projection",
                "artifact": p03_inventory_artifact,
                "status_counts": dict(sorted(stage_a_statuses.items())),
                "truth_request_status_counts": {
                    service: dict(sorted(statuses.items()))
                    for service, statuses in sorted(truth_request_status_by_service.items())
                },
                "stage_a_failed_without_skybot_request": max(
                    0,
                    stage_a_statuses.get("failed", 0)
                    - truth_request_status_counts.get(("skybot", "failed"), 0),
                ),
                "positive_group_count": len(truth_positive_groups),
                "empty_and_failed_requests_excluded_from_freshness_blacklist": True,
            },
            {
                "role": "phase03_object_aware_positive_group_projection",
                "artifact": oa_artifact,
                "positive_group_count": len(object_aware_positive_groups),
                "object_identity_values_retained": False,
            },
        ]
    )

    image_field_nights = set().union(
        excluded_by_reason["phase02_phase03_inspected_field_or_night"],
        excluded_by_reason["phase02_tier_b_background"],
        excluded_by_reason["phase04_acquired_native_window"],
        excluded_by_reason["phase03_accepted_exposed_case"],
    )
    # A candidate is excluded if either its field ID or its UTC night is
    # connected to an image/candidate inspection, or if its exact group had
    # successful object-level truth. This is outcome-independent and fails
    # conservatively when history says only field/night and not an exposure.
    exclusions = {
        "schema_name": "phase05_freshness_exclusion_manifest",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "rule": "provenance_field_or_night_for_image_outcomes_else_exact_field_night_for_truth_only",
        "image_exposed_field_ids": sorted(exposed_image_fields),
        "image_exposed_utc_nights": sorted(exposed_image_nights),
        "image_exposed_field_nights": [list(x) for x in sorted(image_field_nights)],
        "truth_exposed_field_nights": [
            list(x) for x in sorted(truth_positive_groups | object_aware_positive_groups)
        ],
        "phase02_phase03_product_identity_count": len(identities),
        "phase02_tier_b_product_count": len(tier_b_products),
        "phase04_native_window_count": len(phase04_windows),
        "phase03_accepted_case_product_count": len(p03_case_products),
        "phase03_successful_truth_group_count": len(truth_positive_groups),
        "phase03_object_aware_positive_group_count": len(object_aware_positive_groups),
        "source_artifacts": sources,
        "object_identity_values_retained": False,
        "metrics_or_candidate_outcomes_used": False,
    }
    exclusion_sets = {
        "image_fields": exposed_image_fields,
        "image_nights": exposed_image_nights,
        "image_field_nights": image_field_nights,
        "truth_field_nights": truth_positive_groups | object_aware_positive_groups,
        "phase03_truth_positive_groups": truth_positive_groups,
        "phase03_object_aware_positive_groups": object_aware_positive_groups,
        "products": excluded_products,
        "exposures": excluded_exposures,
        "metadata_only_requests": 123,
        "truth_stage_a_status_counts": dict(stage_a_statuses),
    }
    return exclusions, exclusion_sets


def _slots(group_rows: list[dict]) -> tuple[list[ExposureSlot], list[int]]:
    by_expid: dict[int, list[dict]] = defaultdict(list)
    for row in group_rows:
        by_expid[int(row["expid"])].append(row)
    if len(by_expid) > MAX_EXPOSURES_PER_GROUP:
        raise Phase05RosterError("phase05_exposure_slot_cap_exceeded")
    slots = []
    inconsistent = []
    for expid, products in by_expid.items():
        signatures = {
            (
                str(row["filefracday"]),
                float(row["obsjd"]),
                float(row["exptime"]),
            )
            for row in products
        }
        if len(signatures) != 1:
            inconsistent.append(expid)
            continue
        filefracday, obsjd, exptime = next(iter(signatures))
        alternatives = tuple(
            sorted(
                (
                    int(row["ccdid"]),
                    int(row["qid"]),
                    _product_identity(row),
                )
                for row in products
            )
        )
        slots.append(ExposureSlot(expid, obsjd, filefracday, exptime, alternatives))
    slots.sort(key=lambda item: (item.obsjd, item.expid, item.filefracday))
    detector_count = len(
        {(ccdid, qid) for slot in slots for ccdid, qid, _product in slot.alternatives}
    )
    if detector_count > MAX_DETECTOR_ALTERNATIVES:
        raise Phase05RosterError("phase05_detector_alternative_cap_exceeded")
    return slots, sorted(inconsistent)


def _dense_segments(slots: list[ExposureSlot]) -> list[list[int]]:
    if not slots:
        return []
    segments: list[list[int]] = []
    current = [0]
    for index in range(1, len(slots)):
        gap = (slots[index].obsjd - slots[index - 1].obsjd) * 1440.0
        if gap > DENSE_BREAK_MINUTES:
            segments.append(current)
            current = [index]
        else:
            current.append(index)
    segments.append(current)
    kept = []
    for segment in segments:
        if len(segment) < MIN_SEGMENT_EXPOSURES:
            continue
        seconds = [
            (slots[right].obsjd - slots[left].obsjd) * 86400.0 for left, right in pairwise(segment)
        ]
        if seconds and median(seconds) <= DENSE_MAX_MEDIAN_GAP_SECONDS:
            kept.append(segment)
    return kept


def _best_fixed_start(
    slots: list[ExposureSlot],
    available: tuple[int, ...],
    start_pos: int,
    *,
    targets: tuple[float, ...],
    minimum_span: float,
    maximum_span: float,
    maximum_is_exclusive: bool,
) -> tuple[float, tuple[int, ...]] | None:
    start_idx = available[start_pos]
    start_time = slots[start_idx].obsjd

    @cache
    def choose(member_index: int, previous_available_pos: int):
        if member_index == SELECTED_EXPOSURES:
            previous_time = slots[available[previous_available_pos]].obsjd
            span = (previous_time - start_time) * 1440.0
            maximum_ok = span < maximum_span if maximum_is_exclusive else span <= maximum_span
            if span < minimum_span or not maximum_ok:
                return None
            return 0.0, ()

        previous_idx = available[previous_available_pos]
        previous_time = slots[previous_idx].obsjd
        best = None
        need_after = SELECTED_EXPOSURES - member_index - 1
        for pos in range(previous_available_pos + 1, len(available) - need_after):
            slot_idx = available[pos]
            current_time = slots[slot_idx].obsjd
            gap = (current_time - previous_time) * 1440.0
            span = (current_time - start_time) * 1440.0
            if gap < MIN_SELECTED_GAP_MINUTES:
                continue
            if gap > MAX_SELECTED_GAP_MINUTES:
                break
            if span > maximum_span or (maximum_is_exclusive and span >= maximum_span):
                break
            if member_index == SELECTED_EXPOSURES - 1:
                if span < minimum_span:
                    continue
            else:
                remaining = SELECTED_EXPOSURES - member_index - 1
                if span + MAX_SELECTED_GAP_MINUTES * remaining < minimum_span:
                    continue
            tail = choose(member_index + 1, pos)
            if tail is None:
                continue
            exposure_id = slots[slot_idx].expid
            candidate = (
                (span - targets[member_index]) ** 2 + tail[0],
                (exposure_id, *tail[1]),
            )
            if best is None or candidate < best:
                best = candidate
        return best

    result = choose(1, start_pos)
    if result is None:
        return None
    return result[0], (slots[start_idx].expid, *result[1])


def _schedule_stratum(
    slots: list[ExposureSlot],
    segments: list[list[int]],
    group_rows: list[dict],
    stratum: str,
    excluded_products: set[tuple[str, int, int, int, str]],
    excluded_exposures: set[tuple[str, int]],
) -> tuple[float, tuple[int, ...], int, int, tuple, float, float] | None:
    if stratum == "short":
        targets, minimum_span, maximum_span, exclusive = (
            SHORT_TARGET_OFFSETS,
            SHORT_MIN_SPAN_MINUTES,
            SHORT_MAX_SPAN_MINUTES,
            True,
        )
    else:
        targets, minimum_span, maximum_span, exclusive = (
            LONG_TARGET_OFFSETS,
            LONG_MIN_SPAN_MINUTES,
            LONG_MAX_SPAN_MINUTES,
            False,
        )
    detector_set = sorted({(int(r["ccdid"]), int(r["qid"])) for r in group_rows})
    if len(detector_set) > MAX_DETECTOR_ALTERNATIVES:
        raise Phase05RosterError("phase05_detector_alternative_cap_exceeded")
    rows_by_detector: dict[tuple[int, int], dict[int, dict]] = defaultdict(dict)
    for row in group_rows:
        rows_by_detector[(int(row["ccdid"]), int(row["qid"]))][int(row["expid"])] = row

    # Detectors with the same exposure availability have identical DP states;
    # evaluate that signature once, retaining its smallest numeric detector
    # for the final deterministic tie-break.
    signature_to_detector: dict[tuple[int, ...], tuple[int, int]] = {}
    for detector in detector_set:
        available_expids = tuple(
            sorted(
                (
                    expid
                    for expid, row in rows_by_detector[detector].items()
                    if _product_identity(row) not in excluded_products
                    and (str(row["filefracday"]), expid) not in excluded_exposures
                ),
                key=lambda expid: (float(rows_by_detector[detector][expid]["obsjd"]), expid),
            )
        )
        if len(available_expids) < SELECTED_EXPOSURES:
            continue
        signature_to_detector.setdefault(available_expids, detector)

    candidates = []
    time_index = {slot.expid: i for i, slot in enumerate(slots)}
    for available_expids, detector in signature_to_detector.items():
        all_available = tuple(time_index[expid] for expid in available_expids)
        allowed_by_segment = []
        for segment in segments:
            segment_set = set(segment)
            allowed = tuple(index for index in all_available if index in segment_set)
            if len(allowed) >= SELECTED_EXPOSURES:
                allowed_by_segment.append(allowed)
        for available in allowed_by_segment:
            for start_pos in range(len(available) - SELECTED_EXPOSURES + 1):
                result = _best_fixed_start(
                    slots,
                    available,
                    start_pos,
                    targets=targets,
                    minimum_span=minimum_span,
                    maximum_span=maximum_span,
                    maximum_is_exclusive=exclusive,
                )
                if result is None:
                    continue
                cost, exposure_ids = result
                rows = [rows_by_detector[detector][expid] for expid in exposure_ids]
                product_identities = tuple(_product_identity(row) for row in rows)
                selected_indices = tuple(time_index[expid] for expid in exposure_ids)
                candidates.append(
                    (
                        cost,
                        exposure_ids,
                        detector[0],
                        detector[1],
                        product_identities,
                        slots[selected_indices[0]].obsjd,
                        slots[selected_indices[-1]].obsjd,
                    )
                )
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    winner = candidates[0]
    return winner[0], winner[1], winner[2], winner[3], winner[4], winner[5], winner[6]


def _rank_hash(candidate: WindowCandidate) -> str:
    identity = [
        CAMPAIGN_ID,
        candidate.field_id,
        candidate.utc_night,
        candidate.ccdid,
        candidate.qid,
        list(candidate.exposure_ids),
    ]
    return hashlib.sha256(_canonical_json(identity)).hexdigest()


def _make_candidate(group_key, scheduled, stratum) -> WindowCandidate:
    cost, exposure_ids, ccdid, qid, products, start, end = scheduled
    candidate = WindowCandidate(
        field_id=int(group_key[1]),
        utc_night=str(group_key[0]),
        ccdid=int(ccdid),
        qid=int(qid),
        stratum=stratum,
        exposure_ids=tuple(int(x) for x in exposure_ids),
        product_identities=tuple(products),
        start_obsjd=float(start),
        end_obsjd=float(end),
        objective_squared_minutes=float(cost),
        queue_sha256="",
    )
    return WindowCandidate(**{**candidate.__dict__, "queue_sha256": _rank_hash(candidate)})


def _select_candidates(
    candidates: list[WindowCandidate],
) -> tuple[list[WindowCandidate], list[dict]]:
    queues = {
        stratum: sorted(
            (item for item in candidates if item.stratum == stratum),
            key=lambda item: (item.queue_sha256, item.exposure_ids, item.ccdid, item.qid),
        )
        for stratum in ("short", "long")
    }
    positions = {"short": 0, "long": 0}
    counts = Counter()
    selected: list[WindowCandidate] = []
    used_fields, used_nights, used_exposures = set(), set(), set()
    rejected = []
    turn = "short"
    while len(selected) < ROSTER_CAP and any(
        positions[stratum] < len(queues[stratum]) and counts[stratum] < STRATUM_CAP
        for stratum in queues
    ):
        stratum = turn
        turn = "long" if turn == "short" else "short"
        if counts[stratum] >= STRATUM_CAP or positions[stratum] >= len(queues[stratum]):
            continue
        candidate = queues[stratum][positions[stratum]]
        positions[stratum] += 1
        reasons = []
        if candidate.field_id in used_fields:
            reasons.append("repeated_field")
        if candidate.utc_night in used_nights:
            reasons.append("repeated_utc_night")
        identity_set = {item[0] for item in candidate.product_identities}
        if used_exposures.intersection(identity_set):
            reasons.append("repeated_exposure")
        if reasons:
            rejected.append(
                {
                    "physical_window_id": candidate.physical_window_id,
                    "stratum": stratum,
                    "queue_sha256": candidate.queue_sha256,
                    "reasons": reasons,
                }
            )
            continue
        selected.append(candidate)
        counts[stratum] += 1
        used_fields.add(candidate.field_id)
        used_nights.add(candidate.utc_night)
        used_exposures.update(identity_set)
    return selected, rejected


def _candidate_record(candidate: WindowCandidate, rank: int) -> dict:
    return {
        "rank": rank,
        "physical_window_id": candidate.physical_window_id,
        "field_id": candidate.field_id,
        "utc_night": candidate.utc_night,
        "filter": SOURCE_FILTER,
        "detector": {"ccdid": candidate.ccdid, "qid": candidate.qid},
        "stratum": candidate.stratum,
        "exposure_ids": list(candidate.exposure_ids),
        "product_identities": [list(x) for x in candidate.product_identities],
        "start_obsjd": candidate.start_obsjd,
        "end_obsjd": candidate.end_obsjd,
        "span_minutes": (candidate.end_obsjd - candidate.start_obsjd) * 1440.0,
        "objective_squared_minutes": candidate.objective_squared_minutes,
        "queue_sha256": candidate.queue_sha256,
    }


def build_roster(root: Path, planning_root: Path) -> dict:
    """Build the frozen metadata-only roster; no truth/outcome values enter rank."""
    root = root.resolve()
    planning_root = planning_root.resolve()
    rows, response_parents, metadata_sources = _metadata_rows(root)
    exclusions, exclusion_sets = _build_exclusions(root, planning_root, rows)
    grouped = _group_rows(rows)
    candidates: list[WindowCandidate] = []
    group_records = []
    strata_counts = Counter()
    reason_counts = Counter()

    image_fields = exclusion_sets["image_fields"]
    image_nights = exclusion_sets["image_nights"]
    image_field_nights = exclusion_sets["image_field_nights"]
    truth_field_nights = exclusion_sets["truth_field_nights"]
    for group_key, group_rows in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        slots, inconsistent = _slots(group_rows)
        segments = _dense_segments(slots)
        reasons = []
        if group_key[1] in image_fields:
            reasons.append("previously_inspected_field")
        if group_key[0] in image_nights:
            reasons.append("previously_inspected_utc_night")
        if group_key in image_field_nights:
            reasons.append("previously_inspected_field_night")
        if group_key in truth_field_nights:
            reasons.append("successful_object_level_truth")
        group_candidates = []
        if not reasons:
            short = _schedule_stratum(
                slots,
                segments,
                group_rows,
                "short",
                exclusion_sets["products"],
                exclusion_sets["exposures"],
            )
            long = _schedule_stratum(
                slots,
                segments,
                group_rows,
                "long",
                exclusion_sets["products"],
                exclusion_sets["exposures"],
            )
            for stratum, scheduled in (("short", short), ("long", long)):
                if scheduled is not None:
                    item = _make_candidate(group_key, scheduled, stratum)
                    candidates.append(item)
                    group_candidates.append(item)
                    strata_counts[stratum] += 1
                else:
                    reason_counts[f"no_legal_{stratum}_schedule"] += 1
        else:
            for reason in reasons:
                reason_counts[reason] += 1
        group_records.append(
            {
                "field_id": group_key[1],
                "utc_night": group_key[0],
                "filter": SOURCE_FILTER,
                "metadata_row_count": len(group_rows),
                "distinct_exposure_count": len(slots),
                "inconsistent_exposure_ids": inconsistent,
                "eligible_dense_segment_sizes": [len(x) for x in segments],
                "excluded_reasons": reasons,
                "candidate_count": len(group_candidates),
            }
        )

    selected, selection_rejections = _select_candidates(candidates)
    ordered_candidate_rows = [
        _candidate_record(candidate, index) for index, candidate in enumerate(selected, start=1)
    ]
    selected_fields = {x.field_id for x in selected}
    selected_nights = {x.utc_night for x in selected}
    selected_strata = Counter(x.stratum for x in selected)
    exclusion_reason_counts = Counter(
        reason for record in group_records for reason in record["excluded_reasons"]
    )
    stage_a_status_counts = exclusion_sets["truth_stage_a_status_counts"]
    phase03_truth_positive_groups = exclusion_sets["phase03_truth_positive_groups"]
    phase03_object_aware_positive_groups = exclusion_sets["phase03_object_aware_positive_groups"]
    source_parent_digest = hashlib.sha256(_canonical_json(response_parents)).hexdigest()
    exclusion_sha = hashlib.sha256(_canonical_json(exclusions)).hexdigest()
    roster_gate = (
        len(selected) >= ROSTER_MINIMUM
        and selected_strata["short"] >= 4
        and selected_strata["long"] >= 4
        and len(selected_fields) >= 8
        and len(selected_nights) >= 8
    )
    result = {
        "schema_name": "phase05_blind_roster_freeze",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "status": "minimum_met" if roster_gate else "bounded_fresh_domain_shortfall",
        "plan": {
            "path": "plans/PHASE-05-PLAN.md",
            "sha256": PLAN_SHA256,
            "containing_commit": PLAN_COMMIT,
        },
        "amendment": {"path": "records/PHASE-05-REVIEWER-AMENDMENT.md", "sha256": AMENDMENT_SHA256},
        "source_domain": {
            "source": "retained_phase03_ibe_metadata_only",
            "filter": SOURCE_FILTER,
            "utc_start": SOURCE_START,
            "utc_end_inclusive": SOURCE_END,
            "new_metadata_requests": 0,
            "truth_or_outcome_values_used_for_ranking": False,
            "detector_or_linker_outputs_consulted": False,
            "source_corpus": metadata_sources["corpus"],
            "published_roster": metadata_sources["published_roster"],
            "response_parents_sha256": source_parent_digest,
            "response_parents": response_parents,
        },
        "exclusion_manifest_sha256": exclusion_sha,
        "exclusions": exclusions,
        "eligible_inventory": {
            "metadata_field_night_groups": len(group_records),
            "field_nights_after_image_exclusions": sum(
                not any(
                    reason.startswith("previously_inspected") for reason in x["excluded_reasons"]
                )
                for x in group_records
            ),
            "field_nights_after_all_freshness_exclusions": sum(
                not x["excluded_reasons"] for x in group_records
            ),
            "groups_excluded_by_reason": dict(sorted(exclusion_reason_counts.items())),
            "successful_nonempty_truth_group_count": len(phase03_truth_positive_groups),
            "object_aware_positive_truth_group_count": len(phase03_object_aware_positive_groups),
            "stage_a_truth_request_status_counts": dict(sorted(stage_a_status_counts.items())),
            "metadata_only_and_failed_truth_requests_automatically_excluded": False,
            "raw_legal_schedules_before_global_rank": len(candidates),
            "short_candidates_before_global_rank": strata_counts["short"],
            "long_candidates_before_global_rank": strata_counts["long"],
            "schedule_rejection_counts": dict(sorted(reason_counts.items())),
            "group_records": group_records,
            "selection_rejections": selection_rejections,
        },
        "selection": {
            "rule": "alternating_short_long_hash_rank_with_global_field_night_exposure_exclusion_v1",
            "rank_canonicalization": "compact UTF-8 JSON [campaign,field_id,utc_night,ccdid,qid,exposure_ids]",
            "selected_count": len(selected),
            "selected_field_count": len(selected_fields),
            "selected_utc_night_count": len(selected_nights),
            "selected_stratum_counts": dict(sorted(selected_strata.items())),
            "minimum_required": ROSTER_MINIMUM,
            "maximum_total": ROSTER_CAP,
            "maximum_per_stratum": STRATUM_CAP,
            "selected_windows": ordered_candidate_rows,
        },
        "freshness_gate": {
            "passed": roster_gate,
            "minimum_windows": ROSTER_MINIMUM,
            "selected_windows": len(selected),
            "short_windows": selected_strata["short"],
            "long_windows": selected_strata["long"],
            "minimum_per_stratum": 4,
            "minimum_per_stratum_met": min(selected_strata["short"], selected_strata["long"]) >= 4,
            "minimum_unique_fields": 8,
            "minimum_unique_nights": 8,
            "unique_field_night_counts_met": len(selected_fields) >= 8
            and len(selected_nights) >= 8,
        },
        "resource_accounting": {
            "ibe_metadata_requests": 0,
            "skybot_requests": 0,
            "horizons_requests": 0,
            "archive_product_pairs": 0,
            "archive_product_bytes": 0,
            "tier_b_scenarios": 0,
            "blind_windows_acquired": 0,
            "blind_windows_executed": 0,
        },
    }
    return result


def freeze_b_case_entries(freeze_b: dict) -> list[dict]:
    """Return only any explicit case-identity list; never inspect output tables."""
    for key in ("cases", "windows", "case_order"):
        value = freeze_b.get(key)
        if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
            return value
    return []
