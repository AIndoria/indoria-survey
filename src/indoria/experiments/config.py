"""Strict Phase 02 configuration loader with immutable scientific cuts."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PLAN_ID = "phase-02"
PLAN_SHA256 = "66ecc35fa8cb3cd4d769b815473344b6441bf491594afad14cd34f58e6eee1e2"
PLAN_SHA256_HISTORY = {
    PLAN_SHA256,
    "7b039c8e297c866748815d8badeeaa0b2f461bb4bed470fd66749084f393b5f9",
    "bb3f05202a9d1f004966f8bdf6a34d58d92df4b4761b54e72e6938bff510b8a2",
    "6a36dfc195e73dabf0894f1d7c366c81e466bba877b92f0e7da695ec909908cd",
    "1ac5a2dbeed7f6b2fdd169b186c943fa1bb7d4679cad216c187e806e2aa0028a",
    "711a13425e928f8a17235cb2982094cbd23a980c5501a14c4b8f8dd5b77f0a4b",
}
HARD_LIMITS = {
    "metadata_queries": 18,
    "candidate_windows": 3,
    "product_pairs": 24,
    "product_bytes": 6 * 1024**3,
    "active_seconds": 10_800,
    "detections_per_exposure": 20_000,
    # The committed default remains 200k; the PlanDoc authorizes one
    # evidence-gated runtime fallback to at most 1M root-viable seeds.
    "seed_pairs": 1_000_000,
    "active_hypotheses": 100_000,
    "final_hypotheses": 10_000,
    "linker_seconds": 600,
    "tier_hours": 4,
}
EXPECTED = {
    "plan": {"id", "sha256"},
    "paths": {"raw", "cache", "runs", "derived"},
    "acquisition": {
        "filters",
        "roi_px",
        "min_exposures",
        "max_exposures",
        "min_span_minutes",
        "max_span_minutes",
        "min_gap_minutes",
        "max_gap_minutes",
        "centers_stage_1",
        "centers_stage_2",
        "stage_1_start_utc",
        "stage_2_start_utc",
    },
    "preparation": {
        "mask_policy",
        "bad_bits",
        "allowed_source_bits",
        "unknown_bits_masked",
        "roi_pixels",
        "minimum_overlap",
        "minimum_usable_fraction",
        "registration_max_offset_arcsec",
        "registration_max_scatter_arcsec",
        "seeing_min_px",
        "seeing_max_px",
        "time_consistency_seconds",
        "pixel_scale_min_arcsec",
        "pixel_scale_max_arcsec",
    },
    "extraction": {
        "background_mesh_px",
        "threshold_sigma",
        "min_area_px",
        "filter_kernel",
        "deblend_thresholds",
        "deblend_contrast",
        "aperture_seeing_multiplier",
        "minimum_snr",
        "fwhm_seeing_ratio_min",
        "fwhm_seeing_ratio_max",
        "axis_ratio_max",
        "centroid_window_sigma",
        "centroid_window_radius_sigma",
        "registration_floor_arcsec",
    },
    "stationary": {
        "radius_arcsec",
        "min_exposures",
        "min_span_minutes",
        "max_group_diameter_arcsec",
        "max_reduced_chi2",
        "max_mahalanobis",
        "max_center_offset_arcsec",
    },
    "linking": {
        "min_members",
        "min_span_minutes",
        "max_span_minutes",
        "min_speed_arcsec_min",
        "max_speed_arcsec_min",
        "max_reduced_chi2",
        "max_mahalanobis",
        "max_residual_arcsec",
        "min_displacement_arcsec",
        "min_displacement_sigma",
        "minimum_speed_snr",
        "maximum_missed_exposures",
        "minimum_seed_gap_minutes",
    },
    "covariance": {"global_scale", "low_snr_inflation"},
    "injection": {
        "seed",
        "snr_grid",
        "speed_grid_arcsec_min",
        "direction_grid_deg",
        "fractional_positions",
        "available_exposure_counts",
        "missing_exposure_indices",
        "exposure_seconds",
        "tier_a_size_px",
        "temporal_step_seconds",
        "max_motion_step_px",
        "pixel_quadrature",
        "gain_fallback",
    },
    "limits": set(HARD_LIMITS),
}


@dataclass(frozen=True)
class Phase02Config:
    values: dict
    source_path: Path
    source_sha256: str
    normalized_sha256: str
    path_values: dict[str, Path]

    def __getitem__(self, key: str):
        return self.values[key]


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_phase02_config(path: Path, workspace: Path) -> Phase02Config:
    root = workspace.resolve()
    config_path = path.resolve()
    config_path.relative_to(root)
    raw = tomllib.loads(config_path.read_text("utf-8"))
    if set(raw) != set(EXPECTED):
        raise ValueError("invalid Phase 02 top-level config keys")
    for name, allowed in EXPECTED.items():
        if not isinstance(raw[name], dict) or set(raw[name]) != allowed:
            raise ValueError(f"invalid Phase 02 {name} keys")
    strings = {
        "id",
        "sha256",
        "raw",
        "cache",
        "runs",
        "derived",
        "mask_policy",
        "stage_1_start_utc",
        "stage_2_start_utc",
    }
    bools = {"unknown_bits_masked", "low_snr_inflation"}
    list_fields = {
        "filters",
        "centers_stage_1",
        "centers_stage_2",
        "allowed_source_bits",
        "filter_kernel",
        "snr_grid",
        "speed_grid_arcsec_min",
        "direction_grid_deg",
        "fractional_positions",
        "available_exposure_counts",
        "missing_exposure_indices",
        "gain_fallback",
    }
    integer_fields = {
        "min_exposures",
        "max_exposures",
        "min_gap_minutes",
        "max_gap_minutes",
        "bad_bits",
        "roi_px",
        "roi_pixels",
        "background_mesh_px",
        "min_area_px",
        "deblend_thresholds",
        "seed",
        "tier_a_size_px",
        "pixel_quadrature",
        *HARD_LIMITS.keys(),
    }
    for section, entries in raw.items():
        for key, value in entries.items():
            if key in strings and not isinstance(value, str):
                raise ValueError(f"invalid string configuration field: {section}.{key}")
            if key in bools and type(value) is not bool:
                raise ValueError(f"invalid boolean configuration field: {section}.{key}")
            if key in integer_fields and type(value) is not int:
                raise ValueError(f"invalid integer configuration field: {section}.{key}")
            if key in list_fields and not isinstance(value, list):
                raise ValueError(f"invalid list configuration field: {section}.{key}")
            if key not in strings | bools | integer_fields | list_fields and (
                type(value) not in (int, float) or not math.isfinite(float(value))
            ):
                raise ValueError(f"invalid finite numeric configuration field: {section}.{key}")

    # Reject credential-bearing or non-serializable nested values before any work begins.
    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if any(
                    term in key.lower()
                    for term in ("password", "secret", "token", "credential", "api_key")
                ):
                    raise ValueError("credentials are forbidden in Phase 02 configuration")
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, float) and not math.isfinite(node):
            raise ValueError("nonfinite Phase 02 configuration value")
        elif not isinstance(node, (str, int, float, bool)) and node is not None:
            raise ValueError("unsupported Phase 02 configuration value")

    walk(raw)
    plan = raw["plan"]
    if (
        set(plan) != {"id", "sha256"}
        or plan.get("id") != PLAN_ID
        or plan.get("sha256") not in PLAN_SHA256_HISTORY
    ):
        raise ValueError("Phase 02 plan identity mismatch")
    normalized_paths: dict[str, Path] = {}
    for name, value in raw["paths"].items():
        if (
            not isinstance(value, str)
            or not value
            or "\\" in value
            or Path(value).is_absolute()
            or ".." in Path(value).parts
        ):
            raise ValueError("Phase 02 paths must be contained relative paths")
        resolved = (root / value).resolve()
        resolved.relative_to(root)
        normalized_paths[name] = resolved
    path_values = list(normalized_paths.values())
    for i, a in enumerate(path_values):
        for b in path_values[i + 1 :]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("Phase 02 paths overlap")
    acq = raw["acquisition"]
    if acq["filters"] != ["zr"] or (acq["min_exposures"], acq["max_exposures"]) != (4, 8):
        raise ValueError("acquisition scientific cuts are frozen")
    if (
        acq["min_span_minutes"],
        acq["max_span_minutes"],
        acq["min_gap_minutes"],
        acq["max_gap_minutes"],
    ) != (20, 120, 2, 40):
        raise ValueError("acquisition cadence cuts are frozen")
    for field in ("centers_stage_1", "centers_stage_2"):
        centers = acq[field]
        if not isinstance(centers, list) or not centers:
            raise ValueError("acquisition sky centers must be nonempty coordinate lists")
        for center in centers:
            if (
                not isinstance(center, list)
                or len(center) != 2
                or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in center)
            ):
                raise ValueError("invalid acquisition sky center")
            if not 0 <= center[0] < 360 or not -90 <= center[1] <= 90:
                raise ValueError("acquisition sky center outside ICRS bounds")
    for key in ("stage_1_start_utc", "stage_2_start_utc"):
        value = acq[key]
        if not isinstance(value, str) or not value.endswith("Z"):
            raise ValueError("acquisition timestamps must be explicit UTC")
        try:
            datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError("invalid acquisition UTC timestamp") from error
    prep = raw["preparation"]
    if (
        prep["mask_policy"] != "ztf-science-mask-bad-bits-v1"
        or prep["bad_bits"] != 6141
        or prep["allowed_source_bits"] != [1, 11]
        or prep["unknown_bits_masked"] is not True
    ):
        raise ValueError("ZTF mask semantics are frozen")
    if (
        prep["roi_pixels"] != 1024
        or not 0.70 <= float(prep["minimum_overlap"]) <= 1
        or not 0.70 <= float(prep["minimum_usable_fraction"]) <= 1
    ):
        raise ValueError("preparation cuts are outside approved bounds")
    if not 1.5 <= float(prep["seeing_min_px"]) < float(prep["seeing_max_px"]) <= 6.0:
        raise ValueError("seeing bounds are outside approved limits")
    if (
        float(prep["registration_max_offset_arcsec"]) != 0.5
        or float(prep["registration_max_scatter_arcsec"]) != 0.5
        or float(prep["time_consistency_seconds"]) != 1.0
    ):
        raise ValueError("preparation validation cuts are frozen")
    ext = raw["extraction"]
    if (
        ext["background_mesh_px"] != 64
        or ext["threshold_sigma"] != 3.0
        or ext["min_area_px"] != 5
        or ext["filter_kernel"] != [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    ):
        raise ValueError("SEP extraction parameters are frozen")
    if (
        ext["minimum_snr"] != 5
        or ext["aperture_seeing_multiplier"] != 1.5
        or ext["deblend_thresholds"] != 32
        or ext["deblend_contrast"] != 0.005
    ):
        raise ValueError("candidate quality cuts are frozen")
    if (
        ext["centroid_window_sigma"] != 2.354820045
        or ext["centroid_window_radius_sigma"] != 3
        or ext["registration_floor_arcsec"] != 0.2
    ):
        raise ValueError("centroid uncertainty model is frozen")
    stat = raw["stationary"]
    if stat["radius_arcsec"] != 1.0 or stat["min_exposures"] != 3 or stat["min_span_minutes"] != 20:
        raise ValueError("stationary suppression cuts are frozen")
    if (
        stat["max_group_diameter_arcsec"] != 2.0
        or stat["max_reduced_chi2"] != 3
        or stat["max_mahalanobis"] != 3
        or stat["max_center_offset_arcsec"] != 1.0
    ):
        raise ValueError("stationary suppression cuts are frozen")
    link = raw["linking"]
    if (
        link["min_members"] != 4
        or link["min_span_minutes"] != 20
        or link["max_span_minutes"] != 120
        or link["min_speed_arcsec_min"] != 0.3
        or link["max_speed_arcsec_min"] != 30.0
    ):
        raise ValueError("linking cuts are frozen")
    if (
        link["maximum_missed_exposures"] != 2
        or link["max_reduced_chi2"] != 3
        or link["max_mahalanobis"] != 3.5
    ):
        raise ValueError("association cuts are frozen")
    if (
        link["max_residual_arcsec"] != 1.5
        or link["min_displacement_arcsec"] != 3
        or link["min_displacement_sigma"] != 5
        or link["minimum_speed_snr"] != 5
        or link["minimum_seed_gap_minutes"] != 10
    ):
        raise ValueError("association cuts are frozen")
    inj = raw["injection"]
    if (
        inj["seed"] != 20261102
        or inj["snr_grid"] != [3, 5, 10, 20]
        or inj["speed_grid_arcsec_min"] != [0.3, 1, 5, 15]
        or inj["available_exposure_counts"] != [4, 6]
        or inj["missing_exposure_indices"] != ["none", 2]
    ):
        raise ValueError("injection grid is frozen")
    if (
        inj["direction_grid_deg"] != [0, 90, 180, 270]
        or inj["fractional_positions"] != [[0.15, 0.35], [0.65, 0.85]]
        or inj["exposure_seconds"] != 30
        or inj["temporal_step_seconds"] != 1
        or inj["max_motion_step_px"] != 0.1
        or inj["pixel_quadrature"] != 5
        or inj["gain_fallback"] != ["exact", "approximate", "omitted"]
    ):
        raise ValueError("injection renderer configuration is frozen")
    limits = raw["limits"]
    for key, cap in HARD_LIMITS.items():
        value = limits[key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(float(value))
            or value <= 0
            or value > cap
        ):
            raise ValueError(f"hard resource limit exceeded: {key}")
    if raw["covariance"]["global_scale"] < 1:
        raise ValueError("covariance scale must be at least one")
    serialized = _canonical(raw)
    return Phase02Config(
        raw,
        config_path,
        hashlib.sha256(config_path.read_bytes()).hexdigest(),
        hashlib.sha256(serialized).hexdigest(),
        normalized_paths,
    )
