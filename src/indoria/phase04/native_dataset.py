"""Build a truth-audited Phase 04 native candidate corpus from frozen evidence.

This is a local, post-freeze dataset operation. It never performs network I/O,
reruns extraction/linking, or changes the frozen native window roster.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from indoria.experiments.provenance import source_identity
from indoria.images.preparation import _select_image
from indoria.motion.extract import mask_from_ztf_bits
from indoria.phase04.budget import Phase04BudgetLedger
from indoria.phase04.corpus import canonical_sha256, sha256_file, validate_sample
from indoria.phase04.leakage import (
    content_sha256,
    exposed_sample_ids_from_context,
    make_split_manifest,
    near_duplicate_pairs,
)
from indoria.phase04.native import accepted_phase02_context, phase03_exposed_context
from indoria.phase04.native_samples import (
    attach_local_crowding,
    deterministic_sample_frame,
    high_confidence_truth_matches,
    inference_population,
    normalize_native_cutout,
)
from indoria.provenance.storage import atomic_json

EXPECTED_ROSTER_SHA256 = "1851bdb5a1aa0fa37f8e2bf7f6505272355d6dca3621236b85bf1b832cbbb6f6"
EXPECTED_PRODUCT_SHA256 = "78ba5a75ed279fa279c9a54d5f05525e5277021e49f6a8a451f3001aa07ef41e"
EXPECTED_CANDIDATE_CAMPAIGN_SHA256 = (
    "540df808516810b25eb61a7e75f0fef828e2b932f5cc8302f88b38c6a2c17606"
)
EXPECTED_CANDIDATE_FREEZE_FILE_SHA256 = (
    "792101fcb2345c070c020a6651088eab38264875a2da7aaa2e92831618655929"
)
EXPECTED_CANDIDATE_FREEZE_RECORD_SHA256 = (
    "cd933e8bb495c1a8adec0627e218441b747ae92875da3993d4bba1bb3da32542"
)
EXPECTED_TRUTH_SHA256 = "5d88262757961f76bc1f036c3de6e111e4064b7b403f36a7bbfb0bc8fb4418d9"
MAX_SELECTED_CUTOUTS = 12_000


class NativeDatasetError(ValueError):
    """Frozen native corpus evidence is invalid or incomplete."""


def _inside(root: Path, value: str | Path) -> Path:
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise NativeDatasetError("native_dataset_path_escape") from error
    return path


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise NativeDatasetError(f"native_dataset_json_unreadable:{path}") from error


def _descriptor(root: Path, path: Path, *, role: str) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise NativeDatasetError("native_dataset_artifact_path_escape") from error
    digest, size = sha256_file(resolved)
    return {"path": relative, "role": role, "sha256": digest, "size_bytes": size}


def _verify_descriptor(root: Path, item: dict[str, Any]) -> Path:
    if not isinstance(item, dict) or not isinstance(item.get("path"), str):
        raise NativeDatasetError("native_frozen_artifact_descriptor_invalid")
    path = _inside(root, item["path"])
    if sha256_file(path) != (item.get("sha256"), item.get("size_bytes")):
        raise NativeDatasetError("native_frozen_artifact_hash_mismatch")
    return path


def _exposure_product_identity(exposure_id: str) -> tuple[str, int, int, int, str]:
    fields = exposure_id.split(":")
    if len(fields) != 5:
        raise NativeDatasetError("native_exposure_identity_invalid")
    try:
        return fields[0], int(fields[1]), int(fields[2]), int(fields[3]), fields[4]
    except ValueError as error:
        raise NativeDatasetError("native_exposure_identity_invalid") from error


def _image_and_bad_mask(
    science_path: Path, mask_path: Path
) -> tuple[np.ndarray, np.ndarray, float | None]:
    image, header = _select_image(science_path)
    raw_mask, _ = _select_image(mask_path)
    if raw_mask.shape != image.shape or not np.all(np.isfinite(raw_mask)):
        raise NativeDatasetError("native_science_mask_shape_or_value_invalid")
    if np.any(raw_mask != np.floor(raw_mask)):
        raise NativeDatasetError("native_mask_noninteger")
    bad, _evidence = mask_from_ztf_bits(raw_mask.astype(np.int64))
    bad |= ~np.isfinite(image)
    saturation = None
    if "SATURATE" in header:
        saturation = float(header["SATURATE"])
        if not np.isfinite(saturation):
            raise NativeDatasetError("native_saturation_header_invalid")
        bad |= image >= saturation
    return image, bad, saturation


def _truth_frames(
    truth: dict[str, Any],
    windows: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], list[dict[str, Any]]]:
    frames: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    appearances = []
    for prospect in truth.get("horizons_prospects", []):
        if prospect.get("status") != "complete":
            continue
        window_id = prospect.get("window_id")
        window = windows.get(window_id)
        eligibility = prospect.get("eligibility")
        ephemeris = prospect.get("ephemeris")
        if window is None or not isinstance(eligibility, dict) or not isinstance(ephemeris, list):
            continue
        projected = eligibility.get("projected_positions", [])
        if not isinstance(projected, list):
            raise NativeDatasetError("native_truth_projection_invalid")
        projected_by_exposure = {
            item.get("exposure_id"): item for item in projected if isinstance(item, dict)
        }
        uncertainty_ok = eligibility.get("truth_uncertainty_qualified_by_exposure", [])
        if len(ephemeris) != 6:
            raise NativeDatasetError("native_truth_exposure_cardinality_mismatch")
        if len(window.get("exposures", [])) != 6:
            if (
                eligibility.get("missing_science_wcs")
                or eligibility.get("available_science_wcs_count", 6) < 6
            ):
                continue
            raise NativeDatasetError("native_truth_exposure_cardinality_mismatch")
        if uncertainty_ok and len(uncertainty_ok) != 6:
            raise NativeDatasetError("native_truth_uncertainty_cardinality_mismatch")
        speed = eligibility.get("truth_speed_arcsec_min")
        magnitude = prospect.get("exact_magnitude_median")
        try:
            speed_value = float(speed)
            magnitude_value = float(magnitude)
        except (TypeError, ValueError):
            continue
        if not 0.3 <= speed_value <= 30.0 or magnitude_value > 21.5:
            continue
        for index, (exp, position) in enumerate(zip(window["exposures"], ephemeris, strict=True)):
            exposure_id = exp.get("exposure_id")
            try:
                expected_midpoint = Time(float(exp["midpoint_tai_mjd"]), format="mjd", scale="tai")
                parsed_midpoint = Time(str(position["time_utc"]), scale="utc")
                midpoint_delta_seconds = abs(
                    float((parsed_midpoint - expected_midpoint).to_value("sec"))
                )
            except (KeyError, TypeError, ValueError) as error:
                raise NativeDatasetError("native_truth_exact_timestamp_invalid") from error
            if (
                midpoint_delta_seconds > 0.01
                or position.get("coordinate_frame") != "ICRF"
                or position.get("angular_units") != "degrees"
                or position.get("uncertainty_semantics") != "formal_3sigma"
            ):
                raise NativeDatasetError("native_truth_time_frame_or_uncertainty_contract_mismatch")
            projection = projected_by_exposure.get(exposure_id)
            if not isinstance(projection, dict):
                continue
            uncertainty = position.get("ellipse_major_3sigma_arcsec")
            try:
                uncertainty_value = float(uncertainty)
                ra, dec = float(position["ra_deg"]), float(position["dec_deg"])
                predicted_v = float(position["predicted_v"])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                projection.get("inside_margin") is not True
                or uncertainty_value > 1.0
                or (uncertainty_ok and uncertainty_ok[index] is not True)
                or predicted_v > 21.5
            ):
                continue
            row = {
                "object_number": int(prospect["object_number"]),
                "ra_deg": ra,
                "dec_deg": dec,
                "predicted_v": predicted_v,
                "speed_arcsec_min": speed_value,
                "formal_3sigma_major_arcsec": uncertainty_value,
                "truth_response_sha256": prospect["response"]["sha256"],
                "window_id": window_id,
                "exposure_id": exposure_id,
                "time_utc": position.get("time_utc"),
                "roi_xy": [float(projection["x_crop"]), float(projection["y_crop"])],
            }
            frames[(window_id, exposure_id)].append(row)
            appearances.append(row)
    return dict(frames), appearances


def build_native_dataset(
    root: Path,
    *,
    candidate_freeze_path: Path,
    samples_path: Path,
    tensors_path: Path,
    splits_path: Path,
    duplicate_edges_path: Path,
    parents_path: Path,
    expected_code_head: str,
) -> dict[str, Any]:
    """Materialize sampled native cutouts and truth labels from frozen inputs."""
    root = root.resolve()
    started = time.monotonic()
    output_paths = [
        _inside(root, value)
        for value in (samples_path, tensors_path, splits_path, duplicate_edges_path, parents_path)
    ]
    report_path = output_paths[0].with_name("native-sample-build-report.json")
    if any(path.exists() or path.is_symlink() for path in (*output_paths, report_path)):
        raise NativeDatasetError("native_sample_corpus_outputs_are_immutable")
    if candidate_freeze_path.is_symlink() or not candidate_freeze_path.is_file():
        raise NativeDatasetError("candidate_output_freeze_file_missing_or_symlinked")
    identity = source_identity(root)
    if identity.get("git_head") != expected_code_head:
        raise NativeDatasetError("native_dataset_code_head_mismatch")
    if identity.get("git_dirty") is not False:
        raise NativeDatasetError("native_dataset_requires_clean_committed_code")

    roster_path = root / "data/derived/phase04/native-roster.json"
    product_path = root / "data/derived/phase04/native-campaign/product-acquisition.json"
    candidate_path = (
        root / "data/derived/phase04/native-campaign/native-window-campaign-corrected-1.json"
    )
    truth_path = root / "data/derived/phase04/native-campaign/truth-discovery-corrected-1.json"
    for path, expected in (
        (roster_path, EXPECTED_ROSTER_SHA256),
        (product_path, EXPECTED_PRODUCT_SHA256),
        (candidate_path, EXPECTED_CANDIDATE_CAMPAIGN_SHA256),
        (truth_path, EXPECTED_TRUTH_SHA256),
        (candidate_freeze_path, EXPECTED_CANDIDATE_FREEZE_FILE_SHA256),
    ):
        if sha256_file(path)[0] != expected:
            raise NativeDatasetError(f"native_dataset_parent_hash_mismatch:{path.name}")

    roster = _read_json(roster_path)
    products = _read_json(product_path)
    candidate_campaign = _read_json(candidate_path)
    truth = _read_json(truth_path)
    candidate_freeze = _read_json(candidate_freeze_path)
    if (
        roster.get("selected_count") != 32
        or candidate_freeze.get("freeze_sha256") != EXPECTED_CANDIDATE_FREEZE_RECORD_SHA256
        or candidate_freeze.get("candidate_campaign", {}).get("sha256")
        != EXPECTED_CANDIDATE_CAMPAIGN_SHA256
        or candidate_freeze.get("candidate_campaign_summary", {}).get("frozen_roster_windows") != 32
        or candidate_freeze.get("freeze_order", {}).get(
            "candidate_outputs_frozen_before_truth_reveal"
        )
        is not True
        or truth.get("candidate_freeze_sha256") != EXPECTED_CANDIDATE_FREEZE_FILE_SHA256
        or truth.get("roster_sha256") != EXPECTED_ROSTER_SHA256
        or truth.get("status") != "complete"
        or truth.get("observer") != {"horizons": "I41@399", "skybot": "I41"}
    ):
        raise NativeDatasetError("native_dataset_freeze_chain_invalid")

    frozen_artifacts = []
    frozen_by_window: dict[str, dict[str, Any]] = {}
    for window in candidate_freeze.get("windows", []):
        if window.get("window_id") in frozen_by_window:
            raise NativeDatasetError("native_candidate_freeze_duplicate_window")
        frozen_by_window[window["window_id"]] = window
        for artifact in window.get("artifacts", []):
            path = _verify_descriptor(root, artifact)
            frozen_artifacts.append((artifact, path))
    if len(frozen_by_window) != 32 or len(frozen_artifacts) != candidate_freeze.get(
        "artifact_count"
    ):
        raise NativeDatasetError("native_candidate_freeze_artifact_count_invalid")

    windows_by_id = {item["window_id"]: item for item in candidate_campaign.get("windows", [])}
    if len(windows_by_id) != 32 or set(windows_by_id) != set(frozen_by_window):
        raise NativeDatasetError("native_candidate_campaign_window_set_mismatch")
    truth_frames, truth_appearances = _truth_frames(truth, windows_by_id)

    candidate_tables: dict[str, dict[str, Any]] = {}
    candidate_path_by_window: dict[str, Path] = {}
    for window_id, frozen_window in frozen_by_window.items():
        descriptor = next(
            (
                item
                for item in frozen_window.get("artifacts", [])
                if item.get("role") == "candidates"
            ),
            None,
        )
        if descriptor is None:
            continue
        candidate_table_path = _inside(root, descriptor["path"])
        candidate_table = _read_json(candidate_table_path)
        if (
            candidate_table.get("schema_name") != "candidate_table"
            or candidate_table.get("status") != "success"
        ):
            raise NativeDatasetError("native_frozen_candidate_table_invalid")
        candidate_tables[window_id] = candidate_table
        candidate_path_by_window[window_id] = candidate_table_path

    candidates_by_frame: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    all_post_stationary: list[dict[str, Any]] = []
    raw_match_frames: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for window_id, table in candidate_tables.items():
        frozen_window = frozen_by_window[window_id]
        for row in table.get("detections", []):
            row = dict(row)
            row.update(
                {
                    "window_id": window_id,
                    "utc_night": frozen_window["utc_night"],
                    "field_id": frozen_window["field_id"],
                }
            )
            raw_match_frames[(window_id, row["exposure_id"])].append(row)
        for row in inference_population([table]):
            row.update(
                {
                    "window_id": window_id,
                    "utc_night": frozen_window["utc_night"],
                    "field_id": frozen_window["field_id"],
                }
            )
            candidates_by_frame[(window_id, row["exposure_id"])].append(row)
            all_post_stationary.append(row)
    all_candidates = attach_local_crowding(all_post_stationary)

    raw_truth_matches = high_confidence_truth_matches(truth_frames, raw_match_frames)
    post_stationarity_truth_matches = high_confidence_truth_matches(
        truth_frames, candidates_by_frame
    )
    # The fixed sampler only sees the accepted post-stationarity candidate
    # stream. Truth enrichment is permitted only for high-confidence exact
    # associations; unmatched detections remain ambiguous below.
    sample_frame = deterministic_sample_frame(
        all_candidates,
        post_stationarity_truth_matches,
        total_cap=MAX_SELECTED_CUTOUTS,
    )
    roster_by_window = {item["window_id"]: item for item in roster["windows"]}
    product_by_window_exposure_kind = {
        (item["window_id"], tuple(map(str, item["product_identity"])), item["product_kind"]): item
        for item in products.get("products", [])
    }
    truth_by_detection = post_stationarity_truth_matches
    sample_metadata: list[dict[str, Any]] = []
    tensor_rows: list[np.ndarray] = []
    duplicate_rows: list[dict[str, Any]] = []
    abstentions: list[dict[str, Any]] = []
    cache: dict[
        tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]
    ] = {}
    preparation_by_window: dict[str, dict[str, Any]] = {}
    observation_by_window: dict[str, dict[str, Any]] = {}
    for item in sample_frame["selected"]:
        detection = item["detection"]
        window_id, exposure_id = detection["window_id"], detection["exposure_id"]
        cache_key = (window_id, exposure_id)
        if cache_key not in cache:
            row = windows_by_id[window_id]
            observation_path = _inside(root, row["observation_set"]["path"])
            observation = _read_json(observation_path)
            observation_by_window[window_id] = observation
            if sha256_file(observation_path)[0] != row["observation_set"]["sha256"]:
                raise NativeDatasetError("native_observation_set_hash_mismatch")
            preparation_path = next(
                _inside(root, entry["path"])
                for entry in frozen_by_window[window_id]["artifacts"]
                if entry.get("role") == "preparation"
            )
            preparation = _read_json(preparation_path)
            preparation_by_window[window_id] = preparation
            exposure = next(
                (
                    entry
                    for entry in observation.get("exposures", [])
                    if entry.get("exposure_id") == exposure_id
                ),
                None,
            )
            if exposure is None:
                raise NativeDatasetError("native_sample_exposure_missing_from_observation")
            product_identity = _exposure_product_identity(exposure_id)
            science_product = product_by_window_exposure_kind.get(
                (window_id, tuple(map(str, product_identity)), "science")
            )
            mask_product = product_by_window_exposure_kind.get(
                (window_id, tuple(map(str, product_identity)), "mask")
            )
            if (
                not science_product
                or not mask_product
                or science_product.get("status") not in {"downloaded", "cache_reused"}
                or mask_product.get("status") not in {"downloaded", "cache_reused"}
            ):
                raise NativeDatasetError("native_sample_product_not_successful")
            science_path = _inside(root, science_product["path"])
            mask_path = _inside(root, mask_product["path"])
            if (
                exposure.get("science", {}).get("sha256") != science_product.get("sha256")
                or exposure.get("mask", {}).get("sha256") != mask_product.get("sha256")
                or exposure.get("science", {}).get("path") != science_product.get("path")
                or exposure.get("mask", {}).get("path") != mask_product.get("path")
            ):
                raise NativeDatasetError("native_observation_product_parent_mismatch")
            if sha256_file(science_path) != (
                science_product["sha256"],
                science_product["size_bytes"],
            ):
                raise NativeDatasetError("native_science_product_hash_mismatch")
            if sha256_file(mask_path) != (mask_product["sha256"], mask_product["size_bytes"]):
                raise NativeDatasetError("native_mask_product_hash_mismatch")
            image, bad_mask, saturation = _image_and_bad_mask(science_path, mask_path)
            transforms = preparation.get("roi_transforms", [])
            transform = next((t for t in transforms if t.get("exposure_id") == exposure_id), None)
            if transform is None:
                raise NativeDatasetError("native_sample_roi_transform_missing")
            x0, y0 = int(transform["x0"]), int(transform["y0"])
            side = int(transform["width"])
            if side != 1024 or int(transform["height"]) != 1024:
                raise NativeDatasetError("native_sample_roi_geometry_not_phase02_central_1024")
            image_roi = np.ascontiguousarray(
                image[y0 : y0 + side, x0 : x0 + side], dtype=np.float32
            )
            bad_roi = np.ascontiguousarray(bad_mask[y0 : y0 + side, x0 : x0 + side])
            if image_roi.shape != (1024, 1024) or bad_roi.shape != (1024, 1024):
                raise NativeDatasetError("native_sample_roi_out_of_bounds")
            manifest_descriptor = next(
                (
                    a
                    for a in frozen_by_window[window_id]["artifacts"]
                    if a.get("role") == "candidate_run_manifest"
                ),
                None,
            )
            if manifest_descriptor is None:
                raise NativeDatasetError("native_candidate_run_manifest_missing")
            run_manifest = _read_json(_verify_descriptor(root, manifest_descriptor))
            exp_index = next(
                (
                    i
                    for i, value in enumerate(preparation.get("exposures", []))
                    if value.get("exposure_id") == exposure_id
                ),
                None,
            )
            if exp_index is None:
                raise NativeDatasetError("native_sample_exposure_index_missing")
            background_descriptor = next(
                (
                    a
                    for a in run_manifest.get("outputs", [])
                    if a.get("kind") == "background_rms_maps"
                    and Path(a.get("path", "")).name == f"background-{exp_index:02d}.npz"
                ),
                None,
            )
            if background_descriptor is None:
                raise NativeDatasetError("native_background_map_descriptor_missing")
            background_path = _inside(root, background_descriptor["path"])
            if sha256_file(background_path) != (
                background_descriptor["sha256"],
                background_descriptor["size_bytes"],
            ):
                raise NativeDatasetError("native_background_map_hash_mismatch")
            with np.load(background_path, allow_pickle=False) as archive:
                if set(archive.files) != {"background", "rms"}:
                    raise NativeDatasetError("native_background_map_schema_invalid")
                background = np.asarray(archive["background"], dtype=np.float32)
                rms = np.asarray(archive["rms"], dtype=np.float32)
            if background.shape != (1024, 1024) or rms.shape != (1024, 1024):
                raise NativeDatasetError("native_background_map_shape_invalid")
            cache[cache_key] = (
                image_roi,
                bad_roi,
                background,
                rms,
                {"x0": x0, "y0": y0, "saturation": saturation, "exp_index": exp_index},
            )

        image_roi, bad_roi, background, rms, transform_info = cache[cache_key]
        x, y = map(float, detection["pixel_xy_zero_based"])
        tensor, cutout_info = normalize_native_cutout(image_roi, bad_roi, background, rms, x, y)
        sample_id = detection["detection_id"]
        if tensor is None:
            abstentions.append(
                {
                    "sample_id": sample_id,
                    "window_id": window_id,
                    "exposure_id": exposure_id,
                    "reason": cutout_info["reason"],
                    "center_xy_rounded_crop": cutout_info.get("center_xy_rounded"),
                }
            )
            continue
        truth = truth_by_detection.get(sample_id)
        tensor_rows.append(tensor)
        image = tensor[:, :, 0]
        mask = tensor[:, :, 1] > 0.0
        digest = content_sha256(image, mask)
        evidence = (
            {
                "route": "independent_authority",
                "sources": ["Horizons I41 exact ephemeris", "frozen native candidate output"],
                "evidence_sha256": canonical_sha256(
                    {"truth_match": truth, "detection_id": sample_id, "radius_arcsec": 2.0}
                ),
            }
            if truth
            else {
                "route": "independent_authority_unresolved",
                "sources": ["frozen native candidate output", "retained truth corpus"],
                "reason": "no independent label route established; unmatched is not a bogus label and no human review was performed",
                "evidence_sha256": canonical_sha256(
                    {
                        "detection_id": sample_id,
                        "candidate_table_sha256": sha256_file(candidate_path_by_window[window_id])[
                            0
                        ],
                        "truth_artifact_sha256": EXPECTED_TRUTH_SHA256,
                        "association_radius_arcsec": 2.0,
                    }
                ),
            }
        )
        window_roster = roster_by_window[window_id]
        source_position = {
            "ra_deg": float(detection["ra_deg"]),
            "dec_deg": float(detection["dec_deg"]),
        }
        group_keys: dict[str, Any] = {
            "observing_night": window_roster["utc_night"],
            "field_id": int(window_roster["field_id"]),
            "exposure_ids": [exposure_id],
            "window_id": window_id,
            "source_position_icrs_deg": source_position,
        }
        if truth:
            group_keys["known_object_id"] = str(truth["object_number"])
        sample = {
            "sample_id": sample_id,
            "domain": "native",
            "source_uri": f"candidate://{window_id}/{exposure_id}/{sample_id}",
            "source_sha256": digest,
            "content_sha256": digest,
            "label": "real_mover" if truth else "ambiguous",
            "label_evidence": evidence,
            "group_keys": group_keys,
            "exposed_status": False,
            "quality": {
                "snr": float(detection["snr"]),
                "local_neighbor_count_31px": int(detection["phase04_local_neighbor_count_31px"]),
            },
            "sampling": {
                "routes": item["sampling_routes"],
                "quality_crowding_cell": item["quality_crowding_cell"],
                "inclusion_probability": item["inclusion_probability"],
            },
            "candidate_identity": {
                "detection_id": sample_id,
                "window_id": window_id,
                "exposure_id": exposure_id,
                "candidate_table_sha256": sha256_file(candidate_path_by_window[window_id])[0],
                "pixel_xy_zero_based_crop": [x, y],
                "pixel_xy_zero_based_detector": [
                    cutout_info["center_xy_rounded"][0] + transform_info["x0"],
                    cutout_info["center_xy_rounded"][1] + transform_info["y0"],
                ],
            },
            "tensor_row": len(tensor_rows) - 1,
            "cutout": cutout_info,
            "phase03_known_mover": truth,
        }
        validate_sample(sample)
        sample_metadata.append(sample)
        duplicate_rows.append({"sample_id": sample_id, "science": image, "mask": mask})

    if len(tensor_rows) != len(sample_metadata):
        raise NativeDatasetError("native_tensor_sample_count_mismatch")
    duplicate_pairs = near_duplicate_pairs(duplicate_rows)
    duplicate_edges = [[left, right] for left, right, _corr in duplicate_pairs]
    # The accepted eight Phase 03 cases and all Phase 02 scientific contexts
    # are the only automatic held-out exclusions; metadata-only Phase 03
    # curation does not blanket-exclude the 123-key domain.
    phase02 = accepted_phase02_context(root)
    phase03 = phase03_exposed_context(root)
    excluded_ids = exposed_sample_ids_from_context(
        sample_metadata,
        exposed_nights=phase02["utc_nights"] + phase03["exposed_utc_nights"],
        exposed_fields=phase02["field_ids"] + phase03["exposed_field_ids"],
        exposed_exposures=phase02["exposure_ids"] + phase03["exposed_exposures"],
        exposed_windows=phase03["exposed_windows"],
        exposed_objects=phase03["exposed_objects"],
    )
    for sample in sample_metadata:
        sample["exposed_status"] = sample["sample_id"] in excluded_ids
        validate_sample(sample)
    split_manifest = make_split_manifest(sample_metadata, extra_edges=duplicate_edges)
    samples_path, tensors_path, splits_path, duplicate_edges_path, parents_path = output_paths
    samples_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tensors_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    duplicate_edges_path.parent.mkdir(parents=True, exist_ok=True)
    parents_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(samples_path.parent, 0o700)
    atomic_json(samples_path, sample_metadata)
    atomic_json(duplicate_edges_path, duplicate_edges)
    np.savez_compressed(tensors_path, cutouts=np.asarray(tensor_rows, dtype=np.float32))
    atomic_json(splits_path, split_manifest)
    outputs = [
        _descriptor(root, samples_path, role="native_sample_labels_vault"),
        _descriptor(root, tensors_path, role="native_cutouts_vault"),
        _descriptor(root, duplicate_edges_path, role="near_duplicate_edges"),
        _descriptor(root, splits_path, role="native_split_manifest"),
    ]
    budget = Phase04BudgetLedger(root / "data/derived/phase04/budget-ledger.json")
    budget_state = budget.snapshot()
    prior_counters = budget_state["counters"]
    if prior_counters.get("native_cutouts", 0) or prior_counters.get("decoded_native_stamps", 0):
        raise NativeDatasetError("native_cutout_counter_already_charged_without_dataset_event")
    budget.charge_counters(
        {
            "native_cutouts": len(tensor_rows),
            "decoded_native_stamps": len(sample_frame["selected"]),
        }
    )
    budget.charge_disk_artifacts(
        event_id="phase04-native-sample-corpus-corrected-1",
        artifacts=outputs,
        reason="bounded native cutout/sample manifest materialization from frozen candidate outputs and exact retained truth",
    )
    processing_seconds = time.monotonic() - started
    budget.charge_counters(
        {"active_seconds": processing_seconds, "automated_wall_seconds": processing_seconds}
    )
    budget_after_processing = budget.snapshot()
    split_counts = Counter(split_manifest["sample_assignments"].values())
    label_counts = Counter(sample["label"] for sample in sample_metadata)
    sample_report = {
        "schema_name": "phase04_native_sample_build_report",
        "schema_version": 1,
        "campaign_id": "phase04-cadence-first-v1",
        "code_head": identity["git_head"],
        "roster_sha256": EXPECTED_ROSTER_SHA256,
        "product_acquisition_sha256": EXPECTED_PRODUCT_SHA256,
        "candidate_campaign_sha256": EXPECTED_CANDIDATE_CAMPAIGN_SHA256,
        "candidate_freeze_file_sha256": EXPECTED_CANDIDATE_FREEZE_FILE_SHA256,
        "candidate_freeze_record_sha256": EXPECTED_CANDIDATE_FREEZE_RECORD_SHA256,
        "truth_sha256": EXPECTED_TRUTH_SHA256,
        "candidate_freeze_artifact_count_verified": len(frozen_artifacts),
        "candidate_tables_used": len(candidate_tables),
        "candidate_detections_all": sum(
            len(table.get("detections", [])) for table in candidate_tables.values()
        ),
        "candidate_detections_post_stationarity": len(all_candidates),
        "truth_appearances_with_roi_uncertainty_and_magnitude_eligibility": len(truth_appearances),
        "truth_appearances_associated_raw": len(raw_truth_matches),
        "truth_appearances_associated_post_stationarity": len(post_stationarity_truth_matches),
        "post_stationarity_known_mover_ids": sorted(post_stationarity_truth_matches),
        "sample_frame": sample_frame,
        "sampled_retained_count": len(sample_metadata),
        "sampled_abstention_count": len(abstentions),
        "abstentions": abstentions,
        "labels": dict(sorted(label_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "split_component_count": split_manifest["component_count"],
        "component_count_by_split": {
            key: sum(
                all(
                    split_manifest["sample_assignments"].get(sample_id) == key
                    for sample_id in component
                )
                for component in split_manifest["components"]
            )
            for key in ("train", "validation", "test", "diagnostic_only")
        },
        "duplicate_pair_count": len(duplicate_pairs),
        "annotation": {"human_review_count": 0, "double_reviewed_count": 0, "person_seconds": 0},
        "source_queries_added": {"ibe": 0, "skybot": 0, "horizons": 0, "alert": 0},
        "processing_seconds": processing_seconds,
        "split_manifest": split_manifest,
        "budget_counters_before_cutout_build": prior_counters,
        "budget_counters_after_cutout_build": budget_after_processing["counters"],
        "outputs": outputs,
    }
    atomic_json(report_path, sample_report)
    report_descriptor = _descriptor(root, report_path, role="native_sample_build_report")
    outputs.append(report_descriptor)
    parent_records = [
        {
            "path": "data/derived/phase04/native-roster.json",
            "sha256": EXPECTED_ROSTER_SHA256,
            "size_bytes": roster_path.stat().st_size,
            "role": "frozen_truth_free_roster",
        },
        {
            "path": "data/derived/phase04/native-campaign/product-acquisition.json",
            "sha256": EXPECTED_PRODUCT_SHA256,
            "size_bytes": product_path.stat().st_size,
            "role": "product_acquisition",
        },
        {
            "path": "data/derived/phase04/native-campaign/native-window-campaign-corrected-1.json",
            "sha256": EXPECTED_CANDIDATE_CAMPAIGN_SHA256,
            "size_bytes": candidate_path.stat().st_size,
            "role": "frozen_candidate_campaign",
        },
        {
            "path": "records/PHASE-04-NATIVE-CANDIDATE-OUTPUT-FREEZE.json",
            "repository": "AIndoria/indoria-survey-plans",
            "sha256": EXPECTED_CANDIDATE_FREEZE_FILE_SHA256,
            "size_bytes": candidate_freeze_path.stat().st_size,
            "role": "candidate_output_freeze",
        },
        {
            "path": "data/derived/phase04/native-campaign/truth-discovery-corrected-1.json",
            "sha256": EXPECTED_TRUTH_SHA256,
            "size_bytes": truth_path.stat().st_size,
            "role": "retained_truth_corpus",
        },
        *outputs,
    ]
    parent_record = {
        "schema_name": "phase04_native_sample_parent_manifest",
        "schema_version": 1,
        "evidence_parents": parent_records,
        "split_manifest_sha256": canonical_sha256(split_manifest),
        "phase03_exposed_cases_excluded_by_context": len(excluded_ids),
        "truth_population_is_post_freeze_only": True,
        "no_detector_or_linker_rerun": True,
    }
    atomic_json(parents_path, parent_record)
    metadata_artifacts = [
        _descriptor(root, report_path, role="native_sample_build_report"),
        _descriptor(root, parents_path, role="native_sample_parent_manifest"),
    ]
    budget.charge_disk_artifacts(
        event_id="phase04-native-sample-corpus-metadata-corrected-1",
        artifacts=metadata_artifacts,
        reason="bounded native sample corpus report and provenance parent manifest",
    )
    budget_after_metadata = budget.snapshot()
    for path in (
        samples_path,
        tensors_path,
        splits_path,
        duplicate_edges_path,
        report_path,
        parents_path,
    ):
        os.chmod(path, 0o600)
    return {
        "samples_path": samples_path.relative_to(root).as_posix(),
        "samples_sha256": sha256_file(samples_path)[0],
        "tensors_path": tensors_path.relative_to(root).as_posix(),
        "tensors_sha256": sha256_file(tensors_path)[0],
        "duplicate_edges_path": duplicate_edges_path.relative_to(root).as_posix(),
        "duplicate_edges_sha256": sha256_file(duplicate_edges_path)[0],
        "splits_path": splits_path.relative_to(root).as_posix(),
        "splits_sha256": sha256_file(splits_path)[0],
        "report_path": report_path.relative_to(root).as_posix(),
        "report_sha256": sha256_file(report_path)[0],
        "parents_path": parents_path.relative_to(root).as_posix(),
        "parents_sha256": sha256_file(parents_path)[0],
        "sample_count": len(sample_metadata),
        "label_counts": dict(sorted(label_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "component_count": split_manifest["component_count"],
        "post_stationarity_known_mover_matches": len(post_stationarity_truth_matches),
        "raw_truth_matches": len(raw_truth_matches),
        "budget_counters": budget_after_metadata["counters"],
    }
