"""Strict Phase 03 envelope; scientific Phase 02 cuts remain in their frozen config."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

PLAN_ID = "phase-03"
PLAN_SHA256 = "b85d9d50363bab744efb7f3116acf74b3c83891afaec79179dd9bc9d2c23641a"
OBJECT_AWARE_PLAN_SHA256 = "754439cb5fb184223b6f46d81883c63f0e591d8d7ed0d22840951d3765436869"
ENGINE_BASE = "906cd066d4828eb50e0363e11c56095d121510f6"

EXPECTED = {
    "plan": {"id", "sha256"},
    "engine": {"base_code_sha", "config_path", "config_sha256"},
    "selection": {
        "max_groups",
        "windows_per_group",
        "max_windows_prepared",
        "max_cases",
        "max_cases_per_window",
        "max_cases_per_object",
        "max_numbered_asteroids_per_window",
        "minimum_cases",
        "minimum_objects",
        "minimum_windows",
        "minimum_strata",
        "minimum_brief_clean",
        "skybot_radius_deg",
        "maximum_speed_arcsec_min",
        "minimum_speed_arcsec_min",
        "central_roi_margin_px",
        "crowding_mesh_px",
        "crowding_sigma",
    },
    "network": {
        "max_requests",
        "attempts_per_request",
        "request_interval_seconds",
        "request_timeout_seconds",
        "max_response_bytes",
        "active_seconds",
    },
    "acquisition": {"max_unique_pairs", "max_bytes", "active_seconds"},
    "scoring": {
        "match_radius_arcsec",
        "minimum_tracklet_members",
        "minimum_purity",
        "minimum_span_minutes",
    },
}

HASH = set("0123456789abcdef")

OBJECT_AWARE_EXPECTED = {
    "curation_mode",
    "plan",
    "engine",
    "exposure_exclusions",
    "object_pool",
    "discovery",
    "truth",
    "acquisition",
    "selection",
    "scoring",
}
OBJECT_AWARE_FIELDS = {
    "plan": {"id", "sha256"},
    "engine": {"base_code_sha", "config_path", "config_sha256"},
    "exposure_exclusions": {"path", "sha256", "identity_count", "identity_set_sha256"},
    "object_pool": {
        "max_sbdb_requests",
        "max_response_bytes",
        "max_rows",
        "hash_prefix",
        "h_bin_targets",
        "min_selected_objects",
        "min_neo_objects",
        "eligible_max_h",
        "max_condition_code",
    },
    "discovery": {
        "start_utc",
        "end_utc",
        "split_utc",
        "max_most_requests",
        "max_most_table_retrievals",
        "max_ibe_requests",
        "max_object_window_proposals",
        "max_anchor_windows",
        "max_full_windows",
        "max_response_bytes",
        "max_total_response_bytes",
        "max_rows_per_response",
        "most_ephem_step_day",
    },
    "truth": {
        "max_horizons_requests",
        "max_skybot_requests",
        "max_response_bytes",
        "active_seconds",
        "request_timeout_seconds",
        "attempts_per_request",
        "request_interval_seconds",
        "jpl_user_agent_contact",
    },
    "acquisition": {
        "max_pairs",
        "max_products",
        "max_bytes",
        "active_seconds",
        "product_timeout_seconds",
    },
    "selection": {
        "target_cases",
        "minimum_cases",
        "minimum_objects",
        "minimum_windows",
        "minimum_utc_nights",
        "minimum_strata",
        "minimum_bright_clean",
        "max_cases_per_object",
        "max_cases_per_window",
        "max_cases_per_utc_night",
        "max_anchor_windows",
        "max_full_windows",
        "max_object_window_proposals",
        "max_group_queries",
        "central_roi_pixels",
        "central_roi_margin_px",
        "screening_padding_px",
        "minimum_speed_arcsec_min",
        "maximum_speed_arcsec_min",
        "minimum_usable_frames",
        "minimum_span_minutes",
        "maximum_truth_uncertainty_arcsec_3sigma",
        "maximum_predicted_v",
    },
    "scoring": {
        "match_radius_arcsec",
        "minimum_tracklet_members",
        "minimum_purity",
        "minimum_span_minutes",
    },
}


@dataclass(frozen=True)
class BenchmarkConfig:
    raw: dict
    path: Path
    sha256: str

    @property
    def curation_mode(self) -> str:
        return self.raw.get("curation_mode", "retained_domain_v1")


def load_config(path: Path, workspace: Path) -> BenchmarkConfig:
    root = workspace.resolve()
    config_path = path.resolve(strict=True)
    config_path.relative_to(root)
    raw_bytes = config_path.read_bytes()
    raw = tomllib.loads(raw_bytes.decode("utf-8"))
    if raw.get("curation_mode") == "object_aware_v1":
        return _load_object_aware(raw, config_path, raw_bytes)
    if set(raw) != set(EXPECTED):
        raise ValueError("phase03_config_fields_invalid")
    for section, fields in EXPECTED.items():
        if not isinstance(raw[section], dict) or set(raw[section]) != fields:
            raise ValueError(f"phase03_config_{section}_fields_invalid")
    if raw["plan"] != {"id": PLAN_ID, "sha256": PLAN_SHA256}:
        raise ValueError("phase03_plan_identity_mismatch")
    if raw["engine"]["base_code_sha"] != ENGINE_BASE:
        raise ValueError("phase03_engine_base_mismatch")
    if not _is_hash(raw["engine"]["config_sha256"]):
        raise ValueError("phase03_engine_config_hash_invalid")
    if raw["engine"]["config_path"] != "configs/phase02/detect-link.toml":
        raise ValueError("phase03_engine_config_path_invalid")
    _validate_bounded_values(raw)
    if any(
        token in json.dumps(raw).lower()
        for token in ("password", "secret", "token", "credential", "api_key")
    ):
        raise ValueError("phase03_config_must_not_contain_credentials")
    return BenchmarkConfig(raw, config_path, hashlib.sha256(raw_bytes).hexdigest())


def _load_object_aware(raw: dict, path: Path, raw_bytes: bytes) -> BenchmarkConfig:
    if set(raw) != OBJECT_AWARE_EXPECTED:
        raise ValueError("phase03_object_aware_config_fields_invalid")
    for section, fields in OBJECT_AWARE_FIELDS.items():
        if not isinstance(raw.get(section), dict) or set(raw[section]) != fields:
            raise ValueError(f"phase03_object_aware_{section}_fields_invalid")
    if raw["curation_mode"] != "object_aware_v1":
        raise ValueError("phase03_curation_mode_invalid")
    if raw["plan"] != {"id": PLAN_ID, "sha256": OBJECT_AWARE_PLAN_SHA256}:
        raise ValueError("phase03_object_aware_plan_identity_mismatch")
    if raw["engine"]["base_code_sha"] != ENGINE_BASE:
        raise ValueError("phase03_engine_base_mismatch")
    if raw["engine"]["config_path"] != "configs/phase02/detect-link.toml":
        raise ValueError("phase03_engine_config_path_invalid")
    if not _is_hash(raw["engine"]["config_sha256"]):
        raise ValueError("phase03_engine_config_hash_invalid")
    if (
        raw["exposure_exclusions"]["path"]
        != "data/reference/phase03-object-aware-exposure-exclusions.json"
        or not _is_hash(raw["exposure_exclusions"]["sha256"])
        or type(raw["exposure_exclusions"]["identity_count"]) is not int
        or raw["exposure_exclusions"]["identity_count"] < 1
        or not _is_hash(raw["exposure_exclusions"]["identity_set_sha256"])
    ):
        raise ValueError("phase03_exposure_exclusion_config_invalid")
    numbers = [
        section[key]
        for section in (raw[name] for name in OBJECT_AWARE_FIELDS if name not in {"plan", "engine"})
        for key in section
        if key != "jpl_user_agent_contact" and type(section[key]) in (int, float)
    ]
    if any(not math.isfinite(value) for value in numbers):
        raise ValueError("phase03_object_aware_values_must_be_finite")
    if (
        raw["object_pool"]["max_sbdb_requests"] != 2
        or raw["object_pool"]["max_response_bytes"] != 25 * 1024**2
        or raw["object_pool"]["max_rows"] != 100000
        or raw["object_pool"]["hash_prefix"] != "indoria-phase03-object-aware-v1|"
        or raw["object_pool"]["min_selected_objects"] != 48
        or raw["object_pool"]["min_neo_objects"] != 8
        or raw["discovery"]["max_most_requests"] != 128
        or raw["discovery"]["max_most_table_retrievals"] != 128
        or raw["discovery"]["max_ibe_requests"] != 128
        or raw["discovery"]["max_object_window_proposals"] != 96
        or raw["discovery"]["max_anchor_windows"] != 96
        or raw["discovery"]["max_full_windows"] != 24
        or raw["discovery"]["max_total_response_bytes"] != 1024**3
        or raw["discovery"]["max_response_bytes"] != 20 * 1024**2
        or raw["discovery"]["max_rows_per_response"] != 100000
        or raw["discovery"]["most_ephem_step_day"] != 0.01
        or raw["truth"]["max_horizons_requests"] != 128
        or raw["truth"]["max_skybot_requests"] != 0
        or raw["truth"]["max_response_bytes"] != 5 * 1024**2
        or raw["truth"]["active_seconds"] != 12 * 3600
        or raw["truth"]["request_timeout_seconds"] != 60
        or raw["truth"]["attempts_per_request"] != 3
        or raw["truth"]["request_interval_seconds"] < 1
        or raw["truth"]["jpl_user_agent_contact"] != "research@indoria.org"
        or raw["acquisition"]["max_pairs"] != 288
        or raw["acquisition"]["max_products"] != 576
        or raw["acquisition"]["max_bytes"] != 36 * 1024**3
        or raw["acquisition"]["active_seconds"] != 12 * 3600
        or raw["acquisition"]["product_timeout_seconds"] > 180
    ):
        raise ValueError("phase03_object_aware_resource_bounds_mismatch")
    selection = raw["selection"]
    if raw["object_pool"]["h_bin_targets"] != [12, 12, 12, 12]:
        raise ValueError("phase03_object_aware_pool_bins_mismatch")
    if (
        raw["discovery"]["start_utc"] != "2018-06-01T00:00:00Z"
        or raw["discovery"]["split_utc"] != "2018-12-01T00:00:00Z"
        or raw["discovery"]["end_utc"] != "2019-06-01T00:00:00Z"
    ):
        raise ValueError("phase03_object_aware_date_envelope_mismatch")
    if selection["max_group_queries"] != 128:
        raise ValueError("phase03_object_aware_group_query_cap_mismatch")
    if (
        selection["target_cases"] != 12
        or selection["minimum_cases"] != 8
        or selection["minimum_objects"] != 6
        or selection["minimum_windows"] != 6
        or selection["minimum_utc_nights"] != 4
        or selection["minimum_strata"] != 3
        or selection["minimum_bright_clean"] != 2
        or selection["max_cases_per_object"] != 2
        or selection["max_cases_per_window"] != 1
        or selection["max_cases_per_utc_night"] != 3
        or selection["central_roi_pixels"] != 1024
        or selection["central_roi_margin_px"] != 20
        or selection["screening_padding_px"] != 128
        or selection["minimum_speed_arcsec_min"] != 0.3
        or selection["maximum_speed_arcsec_min"] != 30
        or selection["minimum_usable_frames"] != 4
        or selection["minimum_span_minutes"] != 20
        or selection["maximum_truth_uncertainty_arcsec_3sigma"] != 1.0
        or selection["maximum_predicted_v"] != 21.5
    ):
        raise ValueError("phase03_object_aware_selection_bounds_mismatch")
    if raw["scoring"] != {
        "match_radius_arcsec": 2.0,
        "minimum_tracklet_members": 4,
        "minimum_purity": 0.8,
        "minimum_span_minutes": 20,
    }:
        raise ValueError("phase03_scoring_constants_mismatch")
    if not isinstance(raw["truth"]["jpl_user_agent_contact"], str):
        raise TypeError("phase03_user_agent_contact_invalid")
    if any(
        token in json.dumps(raw).lower()
        for token in ("password", "secret", "token", "credential", "api_key")
    ):
        raise ValueError("phase03_config_must_not_contain_credentials")
    return BenchmarkConfig(raw, path, hashlib.sha256(raw_bytes).hexdigest())


def _is_hash(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HASH


def _validate_bounded_values(raw: dict) -> None:
    selection = raw["selection"]
    network = raw["network"]
    acquisition = raw["acquisition"]
    scoring = raw["scoring"]
    for section in (selection, network, acquisition, scoring):
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in section.values()
        ):
            raise ValueError("phase03_config_values_must_be_finite_numbers")
    if not 0 < selection["skybot_radius_deg"] <= 2:
        raise ValueError("phase03_skybot_radius_exceeds_plan")
    if selection["max_groups"] != 24 or selection["windows_per_group"] != 3:
        raise ValueError("phase03_selection_bounds_mismatch")
    if selection["max_windows_prepared"] != 12 or selection["max_cases"] != 12:
        raise ValueError("phase03_case_bounds_mismatch")
    if selection["max_numbered_asteroids_per_window"] != 20:
        raise ValueError("phase03_object_bound_mismatch")
    if network["max_requests"] != 300 or network["attempts_per_request"] != 3:
        raise ValueError("phase03_truth_network_bounds_mismatch")
    if network["request_timeout_seconds"] != 60 or network["max_response_bytes"] != 5 * 1024**2:
        raise ValueError("phase03_truth_response_bounds_mismatch")
    if network["request_interval_seconds"] < 1 or network["active_seconds"] != 7200:
        raise ValueError("phase03_truth_deadline_bounds_mismatch")
    if acquisition["max_unique_pairs"] != 72 or acquisition["max_bytes"] != 18 * 1024**3:
        raise ValueError("phase03_product_bounds_mismatch")
    if acquisition["active_seconds"] != 43200:
        raise ValueError("phase03_product_deadline_mismatch")
    if scoring != {
        "match_radius_arcsec": 2.0,
        "minimum_tracklet_members": 4,
        "minimum_purity": 0.8,
        "minimum_span_minutes": 20,
    }:
        raise ValueError("phase03_scoring_constants_mismatch")
