"""Truth-free Phase 04 native-window roster derived from retained metadata."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from indoria.phase04.corpus import canonical_sha256

CADENCE_POPULATION_SHA256 = "4cf8c28e0fc0837b6c5d2cce7f48eb6f297b134920dc8b3803c3610ecf59c6ca"


class NativeRosterError(ValueError):
    """The retained cadence domain cannot produce a validated native roster."""


def _root_path(root: Path, value: str | Path) -> Path:
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise NativeRosterError("retained_artifact_path_escape") from error
    return candidate


def connected_to_exposed_case(
    night: str,
    field_id: int,
    *,
    exposed_nights: set[str],
    exposed_fields: set[int],
) -> bool:
    """Sharing either union-edge night or field links an exposed component."""
    return night in exposed_nights or field_id in exposed_fields


def _read(root: Path, relative: str) -> dict[str, Any]:
    try:
        value = json.loads(_root_path(root, relative).read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise NativeRosterError(f"required_retained_artifact_unreadable:{relative}") from error
    if not isinstance(value, dict):
        raise NativeRosterError(f"required_retained_artifact_not_object:{relative}")
    return value


def _product_id(row: Iterable[object]) -> tuple[str, int, int, int, str]:
    parts = list(row)
    if len(parts) != 5:
        raise NativeRosterError("product_identity_shape_invalid")
    return str(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), str(parts[4])


def _exposure_identity(text: str) -> tuple[str, int, int, int, str]:
    parts = text.split(":")
    if len(parts) != 5:
        raise NativeRosterError("exposure_identity_shape_invalid")
    return parts[0], int(parts[1]), int(parts[2]), int(parts[3]), parts[4]


def _ids_from_observation(root: Path, path: str) -> list[str]:
    record = _read(root, path)
    exposures = record.get("exposures")
    if not isinstance(exposures, list):
        raise NativeRosterError("observation_set_exposures_invalid")
    result = []
    for exposure in exposures:
        value = exposure.get("exposure_id") if isinstance(exposure, dict) else None
        if not isinstance(value, str):
            raise NativeRosterError("observation_exposure_id_missing")
        _exposure_identity(value)
        result.append(value)
    return result


def phase03_exposed_context(root: Path) -> dict[str, Any]:
    """Return the exact accepted eight-case identities and verified exclusions."""
    freeze_b_path = "data/derived/phase03-cadence-first-v1/freeze-b.json"
    freeze_c_path = "data/derived/phase03-cadence-first-v1/freeze-c-distinct-preparation.json"
    freeze_b = _read(root, freeze_b_path)
    freeze_c = _read(root, freeze_c_path)
    from indoria.phase04.corpus import sha256_file

    expected = {
        freeze_b_path: "d46fa6a5f4ee26cc62fde10f55309131daaa255177066a525f7ce1050d8ee76b",
        freeze_c_path: "a510faa9c11bb42532b1eb6648dc84eb78e09a29ea77886921367ce6ef4d2621",
    }
    for relative, digest in expected.items():
        if sha256_file(_root_path(root, relative))[0] != digest:
            raise NativeRosterError("accepted_phase03_freeze_hash_mismatch")
    if freeze_b.get("status") != "success" or freeze_c.get("status") != "success":
        raise NativeRosterError("accepted_phase03_freeze_status_invalid")
    if [case["case_id"] for case in freeze_b.get("cases", [])] != freeze_c.get("case_order"):
        raise NativeRosterError("phase03_freeze_case_order_mismatch")
    if len(freeze_b.get("cases", [])) != 8 or len(freeze_c.get("cases", [])) != 8:
        raise NativeRosterError("accepted_phase03_case_count_invalid")
    freeze_c_cases = {case["case_id"]: case for case in freeze_c.get("cases", [])}
    cases = []
    exposed_objects: set[str] = set()
    exposed_products: set[tuple[str, int, int, int, str]] = set()
    exposed_exposures: set[str] = set()
    exposed_windows: set[str] = set()
    exposed_field_nights: set[tuple[str, int]] = set()
    exposed_nights: set[str] = set()
    exposed_fields: set[int] = set()
    for case in freeze_b["cases"]:
        case_id = case["case_id"]
        bundle_path = case["bundle"]["path"]
        from indoria.phase04.corpus import sha256_file

        bundle_file = _root_path(root, bundle_path)
        if sha256_file(bundle_file) != (case["bundle"]["sha256"], case["bundle"]["size_bytes"]):
            raise NativeRosterError("accepted_phase03_bundle_hash_mismatch")
        bundle = _read(root, bundle_path)
        output_case = freeze_c_cases.get(case_id)
        if output_case is None or output_case.get("bundle") != case["bundle"]:
            raise NativeRosterError("accepted_phase03_output_bundle_mismatch")
        observation_path = bundle["observation_set"]
        bundled_observation_path = (bundle_file.parent / observation_path).resolve()
        observation_descriptor = next(
            (
                artifact
                for artifact in bundle.get("inputs", [])
                if artifact.get("kind") == "observation_input"
                and artifact.get("path") == observation_path
                and artifact.get("media_type") == "application/json"
            ),
            None,
        )
        if observation_descriptor is None:
            raise NativeRosterError("accepted_phase03_observation_descriptor_missing")
        try:
            bundled_observation_path.relative_to(bundle_file.parent.resolve())
            bundled_observation_path.relative_to(root.resolve())
        except ValueError as error:
            raise NativeRosterError("accepted_phase03_observation_path_escape") from error
        if sha256_file(bundled_observation_path) != (
            observation_descriptor["sha256"],
            observation_descriptor["size_bytes"],
        ):
            raise NativeRosterError("accepted_phase03_observation_hash_mismatch")
        observation = json.loads(bundled_observation_path.read_text("utf-8"))
        identities = []
        nights = set()
        fields = set()
        for exposure in observation.get("exposures", []):
            exposure_id = exposure["exposure_id"]
            parts = _exposure_identity(exposure_id)
            exposed_exposures.add(exposure_id)
            exposed_products.add(parts)
            filefracday, field_id = parts[0], parts[1]
            nights.add(f"{filefracday[:4]}-{filefracday[4:6]}-{filefracday[6:8]}")
            fields.add(field_id)
            identities.append(exposure_id)
        if len(nights) != 1 or len(fields) != 1:
            raise NativeRosterError("accepted_phase03_case_not_single_field_night")
        night, field = next(iter(nights)), next(iter(fields))
        exposed_field_nights.add((night, field))
        exposed_nights.add(night)
        exposed_fields.add(field)
        exposed_objects.add(str(case["object_number"]))
        exposed_windows.add(str(case["window_id"]))
        cases.append(
            {
                "case_id": case_id,
                "object_number": case["object_number"],
                "window_id": case["window_id"],
                "utc_night": night,
                "field_id": field,
                "exposure_ids": sorted(identities),
            }
        )
    result = {
        "freeze_b_sha256": expected[freeze_b_path],
        "freeze_c_sha256": expected[freeze_c_path],
        "cases": cases,
        "exposed_objects": sorted(exposed_objects, key=int),
        "exposed_exposures": sorted(exposed_exposures),
        "exposed_product_identities": [list(row) for row in sorted(exposed_products)],
        "exposed_windows": sorted(exposed_windows),
        "exposed_field_nights": [list(row) for row in sorted(exposed_field_nights)],
        "exposed_utc_nights": sorted(exposed_nights),
        "exposed_field_ids": sorted(exposed_fields),
    }
    return result


def accepted_phase02_context(root: Path) -> dict[str, Any]:
    path = "runs/phase02/phase02-closure-retained-optimized2-20261105/observation-set.json"
    record = _read(root, path)
    from indoria.phase04.corpus import sha256_file

    if (
        sha256_file(root / path)[0]
        != "68265aac3abf08c9f344d9858329c8eac4ff085acf84a05355cb2420491f6977"
    ):
        raise NativeRosterError("accepted_phase02_observation_set_hash_mismatch")
    exposures = record.get("exposures")
    if not isinstance(exposures, list) or len(exposures) != 6:
        raise NativeRosterError("accepted_phase02_observation_set_unexpected")
    exposure_ids = sorted(item["exposure_id"] for item in exposures)
    products = sorted({_exposure_identity(item) for item in exposure_ids})
    field_nights = sorted(
        {
            (
                f"{row[0][:4]}-{row[0][4:6]}-{row[0][6:8]}",
                row[1],
            )
            for row in products
        }
    )
    utc_nights = sorted({row[0] for row in field_nights})
    field_ids = sorted({row[1] for row in field_nights})
    return {
        "observation_set_path": path,
        "exposure_ids": exposure_ids,
        "product_identities": [list(row) for row in products],
        "field_nights": [list(row) for row in field_nights],
        "utc_nights": utc_nights,
        "field_ids": field_ids,
    }


def build_native_roster(root: Path, *, limit: int = 32) -> dict[str, Any]:
    """Select a bounded deterministic truth-free roster, without new queries."""
    if type(limit) is not int or not 0 <= limit <= 32:
        raise NativeRosterError("native_window_limit_out_of_range")
    population_path = "data/derived/phase03-cadence-first-v1/cadence-population.json"
    population = _read(root, population_path)
    from indoria.phase04.corpus import sha256_file

    if sha256_file(_root_path(root, population_path))[0] != CADENCE_POPULATION_SHA256:
        raise NativeRosterError("retained_phase03_population_hash_mismatch")
    if population.get("truth_free") is not True or population.get("status") != "success":
        raise NativeRosterError("retained_cadence_population_not_frozen_truth_free")
    if population.get("frozen_window_count") != len(population.get("frozen_windows", [])):
        raise NativeRosterError("retained_cadence_population_count_mismatch")
    phase02 = accepted_phase02_context(root)
    phase03 = phase03_exposed_context(root)
    excluded_nights = set(phase03["exposed_utc_nights"]) | set(phase02["utc_nights"])
    excluded_fields = set(phase03["exposed_field_ids"]) | set(phase02["field_ids"])
    excluded_exposures = set(phase03["exposed_exposures"]) | set(phase02["exposure_ids"])
    excluded_products = {tuple(row) for row in phase03["exposed_product_identities"]} | {
        tuple(row) for row in phase02["product_identities"]
    }
    candidate_rows = []
    rejection_counts: dict[str, int] = {}
    for window in population["frozen_windows"]:
        group = window.get("group")
        if not isinstance(group, list) or len(group) != 3:
            raise NativeRosterError("cadence_window_group_invalid")
        night, field, filter_code = str(group[0]), int(group[1]), str(group[2])
        if filter_code != "zr":
            rejection_counts["non_zr"] = rejection_counts.get("non_zr", 0) + 1
            continue
        if connected_to_exposed_case(
            night,
            field,
            exposed_nights=excluded_nights,
            exposed_fields=excluded_fields,
        ):
            reason = (
                "connected_exposed_utc_night_and_field"
                if night in excluded_nights and field in excluded_fields
                else "connected_exposed_utc_night"
                if night in excluded_nights
                else "connected_exposed_field"
            )
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            continue
        alternatives = [
            item for item in window.get("alternatives", []) if item.get("status") == "eligible"
        ]
        alternatives.sort(key=lambda item: (int(item["ccdid"]), int(item["qid"])))
        if not alternatives:
            rejection_counts["no_eligible_detector_alternative"] = (
                rejection_counts.get("no_eligible_detector_alternative", 0) + 1
            )
            continue
        alt = alternatives[0]
        products = [_product_id(item) for item in alt.get("product_identities", [])]
        exposure_ids = [str(item) for item in alt.get("exposure_ids", [])]
        if len(products) != 6 or len(exposure_ids) != 6:
            raise NativeRosterError("native_schedule_not_six_exposures")
        if any(item in excluded_exposures for item in exposure_ids) or any(
            item in excluded_products for item in products
        ):
            rejection_counts["phase02_or_phase03_exposed_product_overlap"] = (
                rejection_counts.get("phase02_or_phase03_exposed_product_overlap", 0) + 1
            )
            continue
        canonical = {
            "utc_night": night,
            "field_id": field,
            "filter": filter_code,
            "window_exposure_ids": exposure_ids,
            "detector": {"ccdid": int(alt["ccdid"]), "qid": int(alt["qid"])},
            "product_identities": [list(item) for item in products],
        }
        rank_hash = hashlib.sha256(
            (
                "phase04-native-v1|" + json.dumps(canonical, sort_keys=True, separators=(",", ":"))
            ).encode()
        ).hexdigest()
        candidate_rows.append(
            {
                **canonical,
                "source_phase03_window": canonical_sha256(window),
                "retained_phase03_metadata_exposure": True,
                "rank_sha256": rank_hash,
                "window_id": rank_hash[:24],
            }
        )
    candidate_rows.sort(key=lambda item: (item["rank_sha256"], item["utc_night"], item["field_id"]))
    chosen = candidate_rows[:limit]
    for item in chosen:
        del item["rank_sha256"]
    result = {
        "schema_name": "phase04_native_truth_free_roster",
        "schema_version": 1,
        "campaign_id": "phase04-v1",
        "source_artifact": {
            "path": population_path,
            "sha256": hashlib.sha256(_root_path(root, population_path).read_bytes()).hexdigest(),
        },
        "phase02_exclusion": phase02,
        "phase03_exposed_cases": phase03,
        "prior_curation_exposure": "Metadata/truth curation can overlap the retained 2018 survey roster; no blanket exclusion of all nonselected Phase 03 groups is applied.",
        "selection_rule": "one six-exposure schedule per retained UTC-night/field, first eligible CCD/Q sorted numerically, then SHA-256 rank by phase04-native-v1 canonical identity; no truth or detector output consulted",
        "candidate_count_before_cap": len(candidate_rows),
        "selected_count": len(chosen),
        "excluded_utc_night_count": len(excluded_nights),
        "excluded_field_id_count": len(excluded_fields),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "windows": chosen,
    }
    result["record_sha256"] = canonical_sha256(result)
    return result
