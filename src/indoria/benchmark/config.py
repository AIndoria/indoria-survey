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


@dataclass(frozen=True)
class BenchmarkConfig:
    raw: dict
    path: Path
    sha256: str


def load_config(path: Path, workspace: Path) -> BenchmarkConfig:
    root = workspace.resolve()
    config_path = path.resolve(strict=True)
    config_path.relative_to(root)
    raw_bytes = config_path.read_bytes()
    raw = tomllib.loads(raw_bytes.decode("utf-8"))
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
