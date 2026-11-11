"""Strict Phase 02 JSON record validation and canonical identities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import PurePosixPath

RECORD_FIELDS = {
    "observation_set": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "status",
        "parents",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "config_sha256",
        "original_config",
        "exposures",
        "query_artifacts",
        "selection_config_sha256",
        "temporal_selection",
        "set_quality",
    },
    "motion_run": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "status",
        "parents",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "config_sha256",
        "original_config",
        "command",
        "environment",
        "inputs",
        "outputs",
        "error",
    },
    "candidate_table": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "status",
        "parents",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "config_sha256",
        "original_config",
        "observation_set_sha256",
        "detections",
        "stationary_groups",
        "ambiguous_stationary_matches",
        "stationary_detection_ids",
        "extraction_counts",
        "registration",
    },
    "tracklet_table": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "status",
        "parents",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "config_sha256",
        "original_config",
        "candidate_table_sha256",
        "tracklets",
        "discarded_subsets",
        "counts",
    },
    "injection_set": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "status",
        "parents",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "config_sha256",
        "original_config",
        "generator",
        "seed",
        "scenarios",
        "truth_path",
        "truth_sha256",
    },
    "motion_metrics": {
        "schema_name",
        "schema_version",
        "record_id",
        "created_at_utc",
        "status",
        "parents",
        "plan_id",
        "plan_sha256",
        "code_head",
        "code_dirty",
        "source_inventory",
        "config_sha256",
        "original_config",
        "denominators",
        "metrics",
        "failures",
        "timing",
    },
    "phase02_covariance_validation_run": {
        "schema_name",
        "schema_version",
        "record_id",
        "status",
        "plan_id",
        "plan_sha256",
        "code_identity",
        "environment",
        "config",
        "covariance_model",
        "command",
        "seed",
        "repetitions_per_cell",
        "raw_validation",
        "score",
    },
}
HASH = re.compile(r"^[0-9a-f]{64}$")
PHASE02_PLAN_SHA256 = "66ecc35fa8cb3cd4d769b815473344b6441bf491594afad14cd34f58e6eee1e2"
PHASE02_PLAN_SHA256_HISTORY = {
    PHASE02_PLAN_SHA256,
    "7b039c8e297c866748815d8badeeaa0b2f461bb4bed470fd66749084f393b5f9",
    "bb3f05202a9d1f004966f8bdf6a34d58d92df4b4761b54e72e6938bff510b8a2",
    "6a36dfc195e73dabf0894f1d7c366c81e466bba877b92f0e7da695ec909908cd",
    "1ac5a2dbeed7f6b2fdd169b186c943fa1bb7d4679cad216c187e806e2aa0028a",
    "711a13425e928f8a17235cb2982094cbd23a980c5501a14c4b8f8dd5b77f0a4b",
}


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def relative_path(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(x not in ("", ".", "..") for x in path.parts)


def _validate_common(record: dict) -> None:
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("unsupported Phase 02 record schema version")
    if record["status"] not in {"running", "success", "failed"}:
        raise ValueError("invalid Phase 02 record status")
    if (
        not isinstance(record["record_id"], str)
        or not record["record_id"].startswith("sha256:")
        or not HASH.fullmatch(record["record_id"][7:])
    ):
        raise ValueError("invalid Phase 02 record identity")
    if record["plan_id"] != "phase-02" or record["plan_sha256"] not in PHASE02_PLAN_SHA256_HISTORY:
        raise ValueError("invalid Phase 02 plan identity")
    if record["code_head"] is not None and (
        not isinstance(record["code_head"], str)
        or not re.fullmatch(r"[0-9a-f]{40,64}", record["code_head"])
    ):
        raise ValueError("invalid code revision")
    if (
        record["code_dirty"] is not None
        and type(record["code_dirty"]) is not bool
        or not isinstance(record["source_inventory"], dict)
    ):
        raise ValueError("invalid source identity")
    if not HASH.fullmatch(record["config_sha256"]):
        raise ValueError("invalid normalized configuration digest")
    artifact = record["original_config"]
    if not isinstance(artifact, dict) or set(artifact) != {
        "path",
        "sha256",
        "size_bytes",
        "media_type",
        "kind",
    }:
        raise ValueError("invalid original config artifact")
    if (
        not relative_path(artifact["path"])
        or not HASH.fullmatch(artifact["sha256"])
        or type(artifact["size_bytes"]) is not int
        or artifact["size_bytes"] < 0
    ):
        raise ValueError("invalid original config artifact values")
    if (
        not isinstance(artifact["media_type"], str)
        or not artifact["media_type"]
        or not isinstance(artifact["kind"], str)
        or not artifact["kind"]
    ):
        raise ValueError("invalid original config artifact metadata")
    if not isinstance(record["created_at_utc"], str) or not record["created_at_utc"].endswith("Z"):
        raise ValueError("invalid UTC record timestamp")
    try:
        from datetime import datetime

        parsed_time = datetime.fromisoformat(record["created_at_utc"])
        if parsed_time.utcoffset() is None or parsed_time.utcoffset().total_seconds() != 0:
            raise ValueError("invalid UTC record timestamp")
    except (TypeError, ValueError) as error:
        raise ValueError("invalid UTC record timestamp") from error
    if not isinstance(record["parents"], list):
        raise TypeError("invalid parent list")
    for parent in record["parents"]:
        if (
            not isinstance(parent, dict)
            or set(parent) != {"role", "sha256"}
            or not isinstance(parent["role"], str)
            or not HASH.fullmatch(parent["sha256"])
        ):
            raise ValueError("invalid parent record")
    if any(
        not relative_path(k) or not HASH.fullmatch(v) for k, v in record["source_inventory"].items()
    ):
        raise ValueError("invalid source inventory hashes")


def _validate_covariance_run(record: dict, *, require_success: bool) -> None:
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("unsupported covariance validation schema version")
    if record["status"] not in {"success", "failed"}:
        raise ValueError("invalid covariance validation status")
    if require_success and record["status"] != "success":
        raise ValueError("covariance validation record is not successful")
    if record["plan_id"] != "phase-02" or record["plan_sha256"] not in PHASE02_PLAN_SHA256_HISTORY:
        raise ValueError("invalid covariance validation plan identity")
    identity_body = dict(record)
    record_id = identity_body.pop("record_id")
    if record_id != "sha256:" + canonical_sha256(identity_body):
        raise ValueError("covariance validation record identity mismatch")
    if record["seed"] not in {20261105, 20261106} or type(record["seed"]) is not int:
        raise ValueError("invalid covariance validation seed")
    if record["repetitions_per_cell"] != 100 or type(record["repetitions_per_cell"]) is not int:
        raise ValueError("invalid covariance validation repetitions")
    expected_command = (
        f"uv run --locked python -m tools.phase02_covariance_validate --seed {record['seed']}"
    )
    if record["command"] != expected_command:
        raise ValueError("covariance validation command identity mismatch")
    identity = record["code_identity"]
    if not isinstance(identity, dict) or set(identity) != {
        "git_head",
        "git_dirty",
        "source_inventory",
    }:
        raise ValueError("invalid covariance validation source identity")
    if identity["git_head"] is not None and (
        not isinstance(identity["git_head"], str)
        or not re.fullmatch(r"[0-9a-f]{40,64}", identity["git_head"])
    ):
        raise ValueError("invalid covariance validation code revision")
    if identity["git_dirty"] is not None and type(identity["git_dirty"]) is not bool:
        raise ValueError("invalid covariance validation dirty status")
    if not isinstance(identity["source_inventory"], dict) or any(
        not relative_path(path) or not HASH.fullmatch(digest)
        for path, digest in identity["source_inventory"].items()
    ):
        raise ValueError("invalid covariance validation source inventory")
    environment = record["environment"]
    if not isinstance(environment, dict) or set(environment) != {
        "python",
        "platform",
        "indoria_version",
        "dependencies",
        "uv_lock_sha256",
        "machine",
    }:
        raise ValueError("invalid covariance validation environment")
    if any(
        not isinstance(environment[key], str) or not environment[key]
        for key in ("python", "platform", "indoria_version", "machine")
    ) or not isinstance(environment["dependencies"], dict):
        raise ValueError("invalid covariance validation environment values")
    if environment["uv_lock_sha256"] is not None and not HASH.fullmatch(
        environment["uv_lock_sha256"]
    ):
        raise ValueError("invalid covariance validation lockfile digest")
    if any(
        not isinstance(key, str) or (value is not None and not isinstance(value, str))
        for key, value in environment["dependencies"].items()
    ):
        raise ValueError("invalid covariance validation dependency inventory")
    config = record["config"]
    if not isinstance(config, dict) or set(config) != {
        "path",
        "sha256",
        "normalized_sha256",
        "size_bytes",
    }:
        raise ValueError("invalid covariance validation config identity")
    if (
        not relative_path(config["path"])
        or not HASH.fullmatch(config["sha256"])
        or not HASH.fullmatch(config["normalized_sha256"])
        or type(config["size_bytes"]) is not int
        or config["size_bytes"] < 0
    ):
        raise ValueError("invalid covariance validation config values")
    model = record["covariance_model"]
    if not isinstance(model, dict) or set(model) != {
        "global_scale",
        "low_snr_inflation",
        "formula",
    }:
        raise ValueError("invalid covariance model identity")
    if (
        type(model["global_scale"]) not in (int, float)
        or not math.isfinite(float(model["global_scale"]))
        or model["global_scale"] < 1
        or type(model["low_snr_inflation"]) is not bool
        or model["low_snr_inflation"] != (record["seed"] == 20261106)
        or model["formula"]
        != ("g*C0" if not model["low_snr_inflation"] else "g*(1+(5/S)^2)*C0 for S>=5")
    ):
        raise ValueError("invalid covariance model values")
    raw = record["raw_validation"]
    if not isinstance(raw, dict) or set(raw) != {
        "schema_name",
        "schema_version",
        "seed",
        "repetitions_per_cell",
        "cells",
        "observations",
        "losses",
        "low_snr_inflation",
        "covariance_scale",
        "matching",
    }:
        raise ValueError("invalid raw covariance validation fields")
    if (
        raw["schema_name"] != "centroid_covariance_monte_carlo"
        or raw["schema_version"] != 1
        or raw["seed"] != record["seed"]
        or raw["repetitions_per_cell"] != 100
        or raw["low_snr_inflation"] != model["low_snr_inflation"]
        or raw["covariance_scale"] != model["global_scale"]
        or not isinstance(raw["cells"], dict)
        or len(raw["cells"]) != 24
        or not isinstance(raw["observations"], list)
        or not isinstance(raw["losses"], list)
        or raw["matching"]
        != "nearest production-eligible detection within 2 seeing FWHM; ineligible and unmatched are losses"
    ):
        raise ValueError("raw covariance validation identity mismatch")
    score = record["score"]
    if not isinstance(score, dict) or set(score) != {
        "schema_name",
        "schema_version",
        "seed",
        "repetitions_per_cell",
        "global_scale",
        "low_snr_inflation",
        "valid_matches",
        "attempts",
        "missed_or_ineligible",
        "losses_by_reason",
        "pooled",
        "strata",
        "cells",
        "failures",
        "low_snr_fallback_authorized",
        "passed",
    }:
        raise ValueError("invalid covariance validation score fields")
    if (
        score["schema_name"] != "phase02_covariance_validation"
        or score["schema_version"] != 1
        or score["seed"] != record["seed"]
        or score["repetitions_per_cell"] != 100
        or score["global_scale"] != model["global_scale"]
        or score["low_snr_inflation"] != model["low_snr_inflation"]
        or score["attempts"] != 2400
        or score["valid_matches"] != len(raw["observations"])
        or score["missed_or_ineligible"] != 2400 - score["valid_matches"]
        or not isinstance(score["losses_by_reason"], dict)
        or not isinstance(score["pooled"], dict)
        or not isinstance(score["strata"], dict)
        or not isinstance(score["cells"], dict)
        or len(score["cells"]) != 24
        or not isinstance(score["failures"], list)
        or any(not isinstance(item, str) for item in score["failures"])
        or type(score["low_snr_fallback_authorized"]) is not bool
        or type(score["passed"]) is not bool
        or (record["status"] == "success") != score["passed"]
    ):
        raise ValueError("covariance validation score is incomplete or inconsistent")
    if model["low_snr_inflation"] and score["low_snr_fallback_authorized"]:
        raise ValueError("final covariance validation cannot authorize another fallback")


def validate_record(value: object, *, require_success: bool = False) -> dict:
    if not isinstance(value, dict) or value.get("schema_name") not in RECORD_FIELDS:
        raise ValueError("unknown Phase 02 record type")
    kind = value["schema_name"]
    if set(value) != RECORD_FIELDS[kind]:
        raise ValueError(f"invalid {kind} record fields")
    if kind == "phase02_covariance_validation_run":
        _validate_covariance_run(value, require_success=require_success)
        return value
    _validate_common(value)
    identity_body = dict(value)
    recorded_id = identity_body.pop("record_id")
    if recorded_id != "sha256:" + canonical_sha256(identity_body):
        raise ValueError("Phase 02 record content identity mismatch")
    if require_success and value["status"] != "success":
        raise ValueError("Phase 02 replay requires a successful record")
    if kind == "motion_run":
        if value["command"] not in {"acquire", "detect-link", "inject", "evaluate", "replay"}:
            raise ValueError("invalid motion command")
        if (
            not isinstance(value["environment"], dict)
            or not isinstance(value["inputs"], list)
            or not isinstance(value["outputs"], list)
        ):
            raise ValueError("invalid motion run evidence")
        env = value["environment"]
        if (
            set(env)
            != {
                "python",
                "platform",
                "indoria_version",
                "dependencies",
                "uv_lock_sha256",
                "machine",
            }
            or any(
                not isinstance(env[k], str) or not env[k]
                for k in ("python", "platform", "indoria_version", "machine")
            )
            or not isinstance(env["dependencies"], dict)
        ):
            raise ValueError("invalid motion environment identity")
        if env["uv_lock_sha256"] is not None and not HASH.fullmatch(env["uv_lock_sha256"]):
            raise ValueError("invalid lockfile identity")
        if any(
            not isinstance(k, str) or (v is not None and not isinstance(v, str))
            for k, v in env["dependencies"].items()
        ):
            raise ValueError("invalid runtime dependency inventory")
        for artifact in (*value["inputs"], *value["outputs"]):
            if not isinstance(artifact, dict) or set(artifact) != {
                "path",
                "sha256",
                "size_bytes",
                "media_type",
                "kind",
            }:
                raise ValueError("invalid motion artifact")
            if (
                not relative_path(artifact["path"])
                or not HASH.fullmatch(artifact["sha256"])
                or type(artifact["size_bytes"]) is not int
                or artifact["size_bytes"] < 0
            ):
                raise ValueError("invalid motion artifact values")
            if (
                not isinstance(artifact["media_type"], str)
                or not artifact["media_type"]
                or not isinstance(artifact["kind"], str)
                or not artifact["kind"]
            ):
                raise ValueError("invalid motion artifact kind/media type")
        output_kinds = {x["kind"] for x in value["outputs"]}
        if value["status"] == "failed" and (
            not isinstance(value["error"], str) or not value["error"]
        ):
            raise ValueError("failed motion run lacks a stable error code")
        if value["status"] == "success" and value["error"] is not None:
            raise ValueError("successful motion run contains an error")
        if value["command"] == "detect-link":
            if value["status"] == "success":
                if (
                    len(value["inputs"]) != 1
                    or value["inputs"][0]["kind"] != "observation_set"
                    or len(value["parents"]) != 1
                    or value["parents"][0]
                    != {"role": "observation_set", "sha256": value["inputs"][0]["sha256"]}
                    or not {"preparation", "candidates", "tracklets"} <= output_kinds
                ):
                    raise ValueError("detect-link run provenance chain is incomplete")
            elif value["inputs"] and (
                len(value["inputs"]) != 1
                or value["inputs"][0]["kind"] != "observation_set"
                or len(value["parents"]) != 1
                or value["parents"][0]
                != {"role": "observation_set", "sha256": value["inputs"][0]["sha256"]}
            ):
                raise ValueError("failed detect-link run has invalid parent linkage")
        elif value["command"] == "acquire":
            if (
                value["inputs"]
                or value["parents"]
                or value["status"] == "success"
                and "observation_set" not in output_kinds
            ):
                raise ValueError("acquisition run provenance is incomplete")
        elif (
            value["command"] == "inject"
            and value["status"] == "success"
            and (
                not {
                    "injection_freeze",
                    "scenario_results",
                    "control",
                    "injection_set",
                    "truth_set",
                }
                <= output_kinds
            )
        ):
            raise ValueError("injection run outputs are incomplete")
        elif (
            value["command"] == "evaluate"
            and value["status"] == "success"
            and (
                len(value["inputs"]) != 2
                or not {"motion_run_manifest", "truth_set"} <= {x["kind"] for x in value["inputs"]}
                or "motion_metrics" not in output_kinds
            )
        ):
            raise ValueError("evaluation run linkage is incomplete")
    if kind == "candidate_table":
        if (
            not HASH.fullmatch(value["observation_set_sha256"])
            or not isinstance(value["detections"], list)
            or not isinstance(value["stationary_groups"], list)
            or not isinstance(value["ambiguous_stationary_matches"], list)
            or not isinstance(value["stationary_detection_ids"], list)
            or not isinstance(value["extraction_counts"], dict)
            or not isinstance(value["registration"], list)
        ):
            raise ValueError("invalid candidate table structure")
        if len(value["parents"]) != 1 or value["parents"][0] != {
            "role": "observation_set",
            "sha256": value["observation_set_sha256"],
        }:
            raise ValueError("candidate table observation parent mismatch")
        ids = set()
        for detection in value["detections"]:
            keys = {
                "detection_id",
                "exposure_id",
                "exposure_index",
                "time_tai_mjd",
                "ra_deg",
                "dec_deg",
                "pixel_xy_zero_based",
                "covariance_east_north_arcsec2",
                "covariance_pixel_xy",
                "base_covariance_pixel_xy",
                "covariance_global_scale",
                "covariance_snr_inflation",
                "measured_moment_pixel2",
                "flux_image_units",
                "flux_error_image_units",
                "snr",
                "fwhm_px",
                "axis_ratio",
                "sep_flags",
                "sep_second_moment_errors",
                "aperture_mask_fraction",
                "eligible",
                "quality_reasons",
                "stationary_group_id",
                "exposure_seconds",
                "time_source",
            }
            if not isinstance(detection, dict) or set(detection) != keys:
                raise ValueError("invalid candidate detection fields")
            if (
                not isinstance(detection["detection_id"], str)
                or not detection["detection_id"]
                or detection["detection_id"] in ids
            ):
                raise ValueError("duplicate candidate detection ID")
            ids.add(detection["detection_id"])
            if (
                not isinstance(detection["exposure_id"], str)
                or type(detection["exposure_index"]) is not int
                or detection["exposure_index"] < 0
            ):
                raise ValueError("invalid candidate exposure linkage")
            if (
                type(detection["sep_flags"]) is not int
                or type(detection["eligible"]) is not bool
                or not isinstance(detection["quality_reasons"], list)
                or any(not isinstance(x, str) for x in detection["quality_reasons"])
            ):
                raise ValueError("invalid candidate quality fields")
            if detection["stationary_group_id"] is not None and not isinstance(
                detection["stationary_group_id"], str
            ):
                raise ValueError("invalid stationary group reference")
            for key in (
                "time_tai_mjd",
                "ra_deg",
                "dec_deg",
                "flux_image_units",
                "flux_error_image_units",
                "snr",
                "fwhm_px",
                "axis_ratio",
                "covariance_global_scale",
                "covariance_snr_inflation",
                "aperture_mask_fraction",
                "exposure_seconds",
            ):
                if type(detection[key]) not in (int, float) or not math.isfinite(
                    float(detection[key])
                ):
                    raise ValueError("nonfinite candidate measurement")
            if (
                not 0 <= detection["ra_deg"] < 360
                or not -90 <= detection["dec_deg"] <= 90
                or not 0 <= detection["aperture_mask_fraction"] <= 1
                or detection["exposure_seconds"] <= 0
            ):
                raise ValueError("candidate measurement outside bounds")
            _finite_matrix(
                detection["covariance_east_north_arcsec2"], (2, 2), positive_definite=True
            )
            _finite_matrix(detection["covariance_pixel_xy"], (2, 2), positive_definite=True)
            _finite_matrix(detection["base_covariance_pixel_xy"], (2, 2), positive_definite=True)
            _finite_matrix(detection["measured_moment_pixel2"], (2, 2), positive_definite=True)
            if detection["covariance_global_scale"] < 1:
                raise ValueError("invalid positional covariance scale")
            if detection["covariance_snr_inflation"] < 1:
                raise ValueError("invalid positional covariance SNR inflation")
            _finite_vector(detection["pixel_xy_zero_based"], 2)
            _finite_nullable_vector(detection["sep_second_moment_errors"], 3)
        if set(value["stationary_detection_ids"]) - ids:
            raise ValueError("stationary suppression references unknown detections")
        for ambiguous in value["ambiguous_stationary_matches"]:
            if (
                not isinstance(ambiguous, dict)
                or set(ambiguous) != {"exposure_ids", "detection_ids", "reason"}
                or ambiguous["reason"] != "nearest_neighbors_within_0.1_arcsec"
                or not isinstance(ambiguous["exposure_ids"], list)
                or len(ambiguous["exposure_ids"]) != 2
                or not all(isinstance(x, str) for x in ambiguous["exposure_ids"])
                or not isinstance(ambiguous["detection_ids"], list)
                or len(ambiguous["detection_ids"]) < 3
                or set(ambiguous["detection_ids"]) - ids
            ):
                raise ValueError("invalid ambiguous stationary-match evidence")
        group_ids = set()
        for group in value["stationary_groups"]:
            if not isinstance(group, dict) or set(group) != {
                "group_id",
                "member_ids",
                "mean_arcsec",
                "covariance_arcsec2",
                "chi2",
                "dof",
            }:
                raise ValueError("invalid stationary group fields")
            if (
                not isinstance(group["group_id"], str)
                or group["group_id"] in group_ids
                or not isinstance(group["member_ids"], list)
                or len(group["member_ids"]) < 3
                or set(group["member_ids"]) - ids
            ):
                raise ValueError("invalid stationary group members")
            group_ids.add(group["group_id"])
            _finite_vector(group["mean_arcsec"], 2)
            _finite_matrix(group["covariance_arcsec2"], (2, 2), positive_definite=True)
            if (
                type(group["dof"]) is not int
                or group["dof"] != 2 * len(group["member_ids"]) - 2
                or type(group["chi2"]) not in (int, float)
                or not math.isfinite(float(group["chi2"]))
            ):
                raise ValueError("invalid stationary fit")
        if any(
            d["stationary_group_id"] is not None and d["stationary_group_id"] not in group_ids
            for d in value["detections"]
        ):
            raise ValueError("candidate references an unknown stationary group")
        if any(
            not isinstance(item, dict)
            or set(item)
            != {"frame_index", "matches", "median_offset_arcsec", "axis_mad_arcsec", "quadrants"}
            or type(item["frame_index"]) is not int
            or type(item["matches"]) is not int
            or item["matches"] < 20
            or type(item["quadrants"]) is not int
            or item["quadrants"] != 4
            for item in value["registration"]
        ):
            raise ValueError("invalid relative-registration evidence")
        for item in value["registration"]:
            _finite_vector(item["median_offset_arcsec"], 2)
            _finite_vector(item["axis_mad_arcsec"], 2)
        if any(
            type(value["extraction_counts"].get(k)) is not int or value["extraction_counts"][k] < 0
            for k in ("total", "eligible", "stationary", "suppressed_for_linking")
        ):
            raise ValueError("invalid candidate extraction counts")
    if kind == "tracklet_table":
        if (
            not HASH.fullmatch(value["candidate_table_sha256"])
            or not isinstance(value["tracklets"], list)
            or not isinstance(value["discarded_subsets"], list)
            or not isinstance(value["counts"], dict)
        ):
            raise ValueError("invalid tracklet table structure")
        detection_ids = {
            p
            for parent in value["parents"]
            if parent["role"] == "candidate_table"
            for p in [parent["sha256"]]
        }
        if len(detection_ids) != 1 or next(iter(detection_ids)) != value["candidate_table_sha256"]:
            raise ValueError("tracklet table candidate parent mismatch")
        seen = set()
        for tracklet in value["tracklets"]:
            keys = {
                "tracklet_id",
                "member_detection_ids",
                "member_times_tai_mjd",
                "member_sky_coordinates_icrs_deg",
                "epoch_tai_mjd",
                "plane_origin_icrs_deg",
                "position_arcsec",
                "velocity_east_north_arcsec_min",
                "parameter_covariance",
                "parameter_correlation",
                "predicted_position_arcsec",
                "residuals_east_north_arcsec",
                "residual_magnitude_arcsec",
                "chi2",
                "chi2_survival_diagnostic",
                "dof",
                "reduced_chi2",
                "speed_arcsec_min",
                "position_angle_deg_east_of_north",
                "speed_snr",
                "flags",
                "conflict_group",
                "rank",
                "member_exposure_seconds",
                "exposure_duration_trail_arcsec",
                "timing_source_flags",
            }
            if not isinstance(tracklet, dict) or set(tracklet) != keys:
                raise ValueError("invalid tracklet fields")
            members = tracklet["member_detection_ids"]
            if (
                not isinstance(members, list)
                or len(members) < 4
                or len(members) != len(set(members))
                or not all(isinstance(x, str) for x in members)
            ):
                raise ValueError("invalid tracklet members")
            if (
                tracklet["tracklet_id"] != canonical_sha256(members)
                or tracklet["tracklet_id"] in seen
            ):
                raise ValueError("tracklet content identity mismatch or duplicate")
            seen.add(tracklet["tracklet_id"])
            if (
                not isinstance(tracklet["member_times_tai_mjd"], list)
                or len(tracklet["member_times_tai_mjd"]) != len(members)
                or any(
                    b <= a
                    for a, b in zip(
                        tracklet["member_times_tai_mjd"], tracklet["member_times_tai_mjd"][1:]
                    )
                )
            ):
                raise ValueError("invalid tracklet times")
            _finite_vector(tracklet["member_times_tai_mjd"], len(members))
            if (
                not isinstance(tracklet["member_sky_coordinates_icrs_deg"], list)
                or len(tracklet["member_sky_coordinates_icrs_deg"]) != len(members)
                or not isinstance(tracklet["residuals_east_north_arcsec"], list)
                or len(tracklet["residuals_east_north_arcsec"]) != len(members)
            ):
                raise ValueError("invalid tracklet coordinate/residual arrays")
            for coordinate in tracklet["member_sky_coordinates_icrs_deg"]:
                _finite_vector(coordinate, 2)
                if not 0 <= coordinate[0] < 360 or not -90 <= coordinate[1] <= 90:
                    raise ValueError("tracklet coordinate outside ICRS range")
            for residual in tracklet["residuals_east_north_arcsec"]:
                _finite_vector(residual, 2)
            _finite_vector(tracklet["plane_origin_icrs_deg"], 2)
            _finite_vector(tracklet["position_arcsec"], 2)
            _finite_vector(tracklet["velocity_east_north_arcsec_min"], 2)
            _finite_matrix(tracklet["parameter_covariance"], (4, 4), positive_definite=True)
            _finite_matrix(tracklet["parameter_correlation"], (4, 4))
            if not isinstance(tracklet["predicted_position_arcsec"], list) or len(
                tracklet["predicted_position_arcsec"]
            ) != len(members):
                raise ValueError("invalid tracklet predictions")
            for point in tracklet["predicted_position_arcsec"]:
                _finite_vector(point, 2)
            _finite_vector(tracklet["residual_magnitude_arcsec"], len(members))
            if (
                not isinstance(tracklet["member_exposure_seconds"], list)
                or len(tracklet["member_exposure_seconds"]) != len(members)
                or any(
                    x is not None
                    and (type(x) not in (int, float) or not math.isfinite(float(x)) or x <= 0)
                    for x in tracklet["member_exposure_seconds"]
                )
            ):
                raise ValueError("invalid tracklet member exposure durations")
            if not isinstance(tracklet["exposure_duration_trail_arcsec"], list) or len(
                tracklet["exposure_duration_trail_arcsec"]
            ) != len(members):
                raise ValueError("invalid tracklet exposure trail estimates")
            if not isinstance(tracklet["timing_source_flags"], list) or any(
                not isinstance(x, dict)
                or set(x) != {"exposure_id", "source"}
                or not all(isinstance(x[k], str) for k in x)
                for x in tracklet["timing_source_flags"]
            ):
                raise ValueError("invalid tracklet timing-source flags")
            if (
                type(tracklet["dof"]) is not int
                or tracklet["dof"] != 2 * len(members) - 4
                or type(tracklet["rank"]) is not int
                or tracklet["rank"] < 1
            ):
                raise ValueError("invalid tracklet fit degrees of freedom or rank")
            for key in (
                "epoch_tai_mjd",
                "chi2",
                "chi2_survival_diagnostic",
                "reduced_chi2",
                "speed_arcsec_min",
                "position_angle_deg_east_of_north",
                "speed_snr",
            ):
                if type(tracklet[key]) not in (int, float) or not math.isfinite(
                    float(tracklet[key])
                ):
                    raise ValueError("nonfinite tracklet fit parameter")
            if (
                tracklet["chi2"] < 0
                or tracklet["speed_arcsec_min"] < 0
                or not 0 <= tracklet["chi2_survival_diagnostic"] <= 1
                or not isinstance(tracklet["flags"], list)
            ):
                raise ValueError("invalid tracklet fit values")
            if tracklet["conflict_group"] is not None and not isinstance(
                tracklet["conflict_group"], str
            ):
                raise ValueError("invalid tracklet conflict group")
        for discarded in value["discarded_subsets"]:
            if (
                not isinstance(discarded, dict)
                or set(discarded) != {"member_ids", "reason", "superset_member_ids"}
                or discarded["reason"] != "passing_strict_superset"
                or not isinstance(discarded["member_ids"], (list, tuple))
                or not isinstance(discarded["superset_member_ids"], (list, tuple))
            ):
                raise ValueError("invalid discarded tracklet subset record")
            if not set(discarded["member_ids"]) < set(discarded["superset_member_ids"]):
                raise ValueError("invalid discarded subset relationship")
        required_counts = (
            "duplicate_candidates",
            "seed_pairs",
            "active_hypotheses",
            "final_hypotheses",
            "conflict_groups",
        )
        if any(
            type(value["counts"].get(k)) is not int or value["counts"][k] < 0
            for k in required_counts
        ):
            raise ValueError("invalid linker counts")
        visited = value["counts"].get(
            "visited_hypothesis_nodes", value["counts"]["active_hypotheses"]
        )
        if (
            type(visited) is not int
            or visited < 0
            or value["counts"]["active_hypotheses"] != visited
        ):
            raise ValueError("legacy active_hypotheses alias does not match cumulative node count")
    if kind == "observation_set":
        exposures = value["exposures"]
        queries = value["query_artifacts"]
        if (
            not isinstance(exposures, list)
            or not 4 <= len(exposures) <= 8
            or not isinstance(queries, list)
        ):
            raise ValueError("invalid observation set size or query artifacts")
        if not isinstance(value["set_quality"], dict):
            raise ValueError("invalid observation-set quality evidence")
        selection = value["temporal_selection"]
        if value["set_quality"].get("synthetic_fixture") is True:
            if (
                queries
                or value["parents"]
                or value["set_quality"].get("roi_pixels") not in (256, 1024)
                or selection != {"method": "synthetic_fixture", "skipped_intervening": []}
            ):
                raise ValueError("invalid synthetic observation-set identity")
        else:
            selection_mode = _observation_selection_mode(selection)
            retained_mode = selection_mode == "retained_metadata_temporal_subsequence_v1"
            if (
                selection["member_count"] != len(exposures)
                or not isinstance(selection["selected_identities"], list)
                or len(selection["selected_identities"]) != len(exposures)
                or not isinstance(selection["skipped_intervening"], list)
            ):
                raise ValueError("invalid temporal selection values")
            if retained_mode and (
                not relative_path(selection["source_census_path"])
                or not HASH.fullmatch(selection["source_census_sha256"])
                or type(selection["candidate_index"]) is not int
                or selection["candidate_index"] < 1
            ):
                raise ValueError("invalid retained-census temporal selection values")
            selected_identity_rows = [
                [e["row"][k] for k in ("filefracday", "field", "ccdid", "qid", "filtercode")]
                for e in exposures
            ]
            if selection["selected_identities"] != selected_identity_rows:
                raise ValueError("temporal selected member list differs from exposure rows")
            if any(
                not isinstance(item, dict)
                or set(item) != {"identity", "obsjd", "pid"}
                or not isinstance(item["identity"], list)
                or len(item["identity"]) != 5
                or not isinstance(item["obsjd"], str)
                or not isinstance(item["pid"], str)
                for item in selection["skipped_intervening"]
            ):
                raise ValueError("invalid skipped intervening metadata")
            query_hashes = {q.get("sha256") for q in queries if isinstance(q, dict)}
            if (
                not queries
                or {p["sha256"] for p in value["parents"] if p["role"] == "query_metadata"}
                != query_hashes
            ):
                raise ValueError("observation-set metadata parents are incomplete")
            if selection_mode == "phase05_frozen_blind_roster_v1":
                if (
                    value["set_quality"].get("registration_status")
                    != "computed_by_blind_phase02_execution"
                    or value["set_quality"].get("registration_scatter_arcsec") is not None
                    or value["set_quality"].get("registration") != []
                    or value["set_quality"].get("roi_pixels") != 1024
                ):
                    raise ValueError(
                        "Phase 05 input must leave source registration to blind engine"
                    )
            elif value["set_quality"].get("registration_scatter_arcsec") is None or not isinstance(
                value["set_quality"].get("registration"), list
            ):
                raise ValueError("observation-set registration evidence is missing")
        identities = set()
        previous_time = None
        for exposure in exposures:
            required = {
                "exposure_id",
                "row",
                "query_artifact_sha256",
                "science",
                "mask",
                "inspection",
                "mask_evidence",
                "quality",
                "start_utc",
                "start_tai_mjd",
                "midpoint_tai_mjd",
                "exposure_seconds",
                "seeing_fwhm_px",
            }
            if not isinstance(exposure, dict) or set(exposure) != required:
                raise ValueError("invalid observation exposure fields")
            if (
                not isinstance(exposure["exposure_id"], str)
                or not exposure["exposure_id"]
                or exposure["exposure_id"] in identities
            ):
                raise ValueError("duplicate or invalid observation exposure identity")
            identities.add(exposure["exposure_id"])
            row = exposure["row"]
            if not isinstance(row, dict) or any(
                not isinstance(row.get(k), str) or not row[k]
                for k in (
                    "pid",
                    "filefracday",
                    "field",
                    "ccdid",
                    "qid",
                    "filtercode",
                    "obsdate",
                    "obsjd",
                    "exptime",
                )
            ):
                raise ValueError("invalid selected IRSA metadata row")
            for name in ("science", "mask"):
                product = exposure[name]
                expected_product_fields = {
                    "artifact_id",
                    "sha256",
                    "size_bytes",
                    "path",
                    "kind",
                    "media_type",
                    "source_service",
                    "request_url",
                    "request_params",
                    "retrieved_at_utc",
                    "request_evidence",
                    "selected_row_identity",
                    "parent_artifact_ids",
                }
                if (
                    not isinstance(product, dict)
                    or set(product) != expected_product_fields
                    or not relative_path(product["path"])
                    or not HASH.fullmatch(product["sha256"])
                    or product["artifact_id"] != "sha256:" + product["sha256"]
                    or type(product["size_bytes"]) is not int
                    or product["size_bytes"] <= 0
                ):
                    raise ValueError("invalid immutable product record")
                identity = {
                    k: row[k] for k in ("pid", "filefracday", "field", "ccdid", "qid", "filtercode")
                }
                if product["selected_row_identity"] != identity:
                    raise ValueError("product request is not linked to exact selected metadata row")
                if product["kind"] == "synthetic_fixture":
                    if (
                        product["media_type"] != "application/fits"
                        or product["source_service"] != "indoria_synthetic"
                        or any(
                            product[k] is not None
                            for k in (
                                "request_url",
                                "request_params",
                                "retrieved_at_utc",
                                "request_evidence",
                            )
                        )
                        or product["parent_artifact_ids"]
                    ):
                        raise ValueError("invalid synthetic fixture product provenance")
                    if value["query_artifacts"] or exposure["query_artifact_sha256"] is not None:
                        raise ValueError(
                            "synthetic fixture must not fabricate archive query provenance"
                        )
                else:
                    from indoria.provenance.manifests import validate_artifact_record

                    archive_product = {**product, "relative_path": product["path"]}
                    archive_product.pop("path")
                    validate_artifact_record(archive_product)
                    if not isinstance(exposure["query_artifact_sha256"], str) or exposure[
                        "query_artifact_sha256"
                    ] not in {x.get("sha256") for x in queries}:
                        raise ValueError("selected row query artifact linkage is missing")
                    if product["source_service"] != "irsa_ztf" or not isinstance(
                        product["request_url"], str
                    ):
                        raise ValueError("archive product request provenance is missing")
                    from indoria.archive.http import safe_url
                    from indoria.archive.irsa import ScienceExposure

                    expected_kind = "science" if name == "science" else "mask"
                    if (
                        product["kind"] != ("science_full" if name == "science" else "mask_full")
                        or product["media_type"] != "application/fits"
                    ):
                        raise ValueError("archive product kind/media type mismatch")
                    if product["request_url"] != ScienceExposure(row).product_url_for(
                        expected_kind
                    ):
                        raise ValueError("product request URL differs from selected row")
                    response = product["request_evidence"]["response_url"]
                    if (
                        not safe_url(response)
                        or product["request_evidence"]["request_url"] != product["request_url"]
                        or product["request_evidence"]["source_service"] != "irsa_ztf"
                        or product["parent_artifact_ids"]
                        != ["sha256:" + exposure["query_artifact_sha256"]]
                    ):
                        raise ValueError("unsafe product response URL")
            if (
                not isinstance(exposure["inspection"], dict)
                or not isinstance(exposure["mask_evidence"], dict)
                or not isinstance(exposure["quality"], dict)
            ):
                raise TypeError("missing exposure preparation evidence")
            timestamps = exposure["inspection"].get("timestamps")
            if not isinstance(timestamps, list) or not any(
                isinstance(t, dict)
                and t.get("normalized_utc")
                and t.get("source_type") in {"fits_header", "irsa_metadata"}
                for t in timestamps
            ):
                raise ValueError("observation product lacks documented timestamp provenance")
            quality = exposure["quality"]
            if (
                type(quality.get("usable_fraction")) not in (int, float)
                or not 0.70 <= quality["usable_fraction"] <= 1
                or type(quality.get("wcs_max_roundtrip_error_px")) not in (int, float)
                or quality["wcs_max_roundtrip_error_px"] >= 0.05
                or type(quality.get("local_scale_arcsec_per_px")) not in (int, float)
                or not 0.5 <= quality["local_scale_arcsec_per_px"] <= 2
            ):
                raise ValueError("observation quality checks do not meet frozen thresholds")
            if any(
                type(exposure[k]) not in (int, float) or not math.isfinite(float(exposure[k]))
                for k in ("start_tai_mjd", "midpoint_tai_mjd", "exposure_seconds", "seeing_fwhm_px")
            ):
                raise ValueError("invalid exposure time/seeing values")
            if (
                not isinstance(exposure["start_utc"], str)
                or not exposure["start_utc"].endswith("Z")
                or exposure["exposure_seconds"] <= 0
                or not 1.5 <= exposure["seeing_fwhm_px"] <= 6
            ):
                raise ValueError("invalid exposure duration or seeing")
            if (
                abs(
                    exposure["midpoint_tai_mjd"]
                    - exposure["start_tai_mjd"]
                    - exposure["exposure_seconds"] / 2 / 86400
                )
                > 1e-7
            ):
                raise ValueError("exposure midpoint is inconsistent with start and duration")
            if previous_time is not None and exposure["midpoint_tai_mjd"] <= previous_time:
                raise ValueError("observation exposures are not chronologically ordered")
            previous_time = exposure["midpoint_tai_mjd"]
        for query in queries:
            if (
                not isinstance(query, dict)
                or query.get("kind") != "metadata_csv"
                or not HASH.fullmatch(query.get("sha256", ""))
            ):
                raise ValueError("invalid observation query artifact")
            from indoria.provenance.manifests import validate_artifact_record

            validate_artifact_record(query)
        if any(
            e["query_artifact_sha256"] is not None
            and e["query_artifact_sha256"] not in {q.get("sha256") for q in queries}
            for e in exposures
        ):
            raise ValueError("observation row references an unlisted query artifact")
    if kind == "injection_set" and (
        type(value["seed"]) is not int
        or not isinstance(value["scenarios"], list)
        or not relative_path(value["truth_path"])
        or not HASH.fullmatch(value["truth_sha256"])
    ):
        raise ValueError("invalid injection set")
    if kind == "motion_metrics":
        if (
            not isinstance(value["denominators"], dict)
            or not isinstance(value["metrics"], dict)
            or not isinstance(value["failures"], dict)
            or not isinstance(value["timing"], dict)
        ):
            raise ValueError("invalid motion metrics")

        def finite_tree(node):
            if isinstance(node, float) and not math.isfinite(node):
                raise ValueError("nonfinite metric")
            if isinstance(node, dict):
                for child in node.values():
                    finite_tree(child)
            elif isinstance(node, list):
                for child in node:
                    finite_tree(child)

        finite_tree(value["metrics"])
    return value


def seal_record(record: dict) -> dict:
    if "record_id" not in record:
        body = dict(record)
        record["record_id"] = "sha256:" + canonical_sha256(body)
    return validate_record(record)


def _finite_vector(value: object, length: int) -> None:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in value)
    ):
        raise ValueError("invalid finite vector")


def _observation_selection_mode(selection: object) -> str:
    """Validate the exact temporal-selection shape used by a Phase 03 curator."""
    if not isinstance(selection, dict):
        raise TypeError("invalid temporal selection evidence")
    method = selection.get("method")
    if method == "retained_metadata_temporal_subsequence_v1":
        expected = {
            "method",
            "candidate_index",
            "member_count",
            "selected_identities",
            "skipped_intervening",
            "source_census_path",
            "source_census_sha256",
        }
    elif method in {
        "object_aware_first_most_proximity_v1",
        "cadence_first_predeclared_six_exposure_v1",
        "phase04_frozen_roster_pretruth_v1",
        "phase05_frozen_blind_roster_v1",
    }:
        expected = {"method", "member_count", "selected_identities", "skipped_intervening"}
    else:
        raise ValueError("unsupported temporal selection method")
    if set(selection) != expected:
        raise ValueError("invalid temporal selection fields")
    return method


def _finite_nullable_vector(value: object, length: int) -> None:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(
            item is not None and (type(item) not in (int, float) or not math.isfinite(float(item)))
            for item in value
        )
    ):
        raise ValueError("invalid finite or unavailable vector")


def _finite_matrix(
    value: object, shape: tuple[int, int], *, positive_definite: bool = False
) -> None:
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError("invalid finite matrix")
    for row in value:
        _finite_vector(row, shape[1])
    if positive_definite:
        # Cholesky-free leading-minor test keeps schema validation independent of NumPy.
        if shape == (2, 2):
            a, b = float(value[0][0]), float(value[0][1])
            c, d = float(value[1][0]), float(value[1][1])
            if abs(b - c) > 1e-10 or a <= 0 or a * d - b * c <= 0:
                raise ValueError("covariance must be symmetric positive definite")
        elif shape == (4, 4):
            import numpy as np

            matrix = np.asarray(value, dtype=float)
            if (
                not np.allclose(matrix, matrix.T, atol=1e-10)
                or np.min(np.linalg.eigvalsh(matrix)) <= 0
            ):
                raise ValueError("parameter covariance must be positive definite")
