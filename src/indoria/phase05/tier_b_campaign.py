"""Bounded Phase 05 Tier B real-background injection study.

The campaign scheduler is separate from the accepted Phase 02 science.  It
reuses Phase 02 preparation, rendering, extraction, registration, suppression,
linking and evaluation code without changing their cuts or constants.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import resource
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from indoria.experiments.config import Phase02Config, load_phase02_config
from indoria.experiments.inject import (
    GainEvidence,
    make_tier_a_sequence,
    resolve_tier_b_gain,
)
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import canonical_sha256, seal_record
from indoria.experiments.tier_b import (
    _background_variance,
    _psf_ellipse,
    _render_real_mover,
    _run_real_images,
)
from indoria.experiments.workflow import (
    _crop_set,
    _file_artifact,
    _observation_value,
    _registration,
)
from indoria.images.preparation import PreparedExposure, _select_image, prepare_exposure
from indoria.motion.extract import extract_candidates
from indoria.phase05.roster import (
    PHASE02_TIER_B_OBSERVATION,
    PHASE02_TIER_B_SHA256,
    PHASE04_NATIVE_ROSTER_PATH,
    PHASE04_NATIVE_ROSTER_SHA256,
)
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PLAN_SHA256 = "1764fb852b6236a39c011c4ba51ad17f1a1f47d2e02adb429bd1eb2f6ea861fe"
PLAN_COMMIT = "ed37afcd60764e0e21a07fc0d6e3c11ccb7b7fb3"
ROSTER_SHA256 = "b864a1e5a64c3f5e5e763cebd9b273ec305ab7aef68a8aa603abfc6c712d616f"
ROSTER_PLANNING_COMMIT = "f68366279efba946bb4344f944116594f3450218"
ACCEPTED_DETECT_LINK_SHA256 = "0642a5e8911c2c1f9b9fe027f332056a9b764badc1eb8f1a2bfea9d96050c521"
CAMPAIGN_ID = "phase05-tier-b-balanced-v1"
MAX_SECONDS = 18 * 60 * 60
MAX_WORKERS = 2
MAX_RSS_BYTES = 4 * 1024**3
SNR_GRID = (3.0, 5.0, 10.0, 20.0)
SPEED_GRID = (0.3, 1.0, 5.0, 15.0)
DIRECTION_GRID = (0.0, 90.0, 180.0, 270.0)
FRACTION_GRID = ((0.15, 0.35), (0.65, 0.85))
EXPOSURE_COUNTS = (4, 6)
MISSING_CHOICES = (None, 2)
BACKGROUND_ORDER = ("phase02-tier-b", "phase04-native")


class TierBCampaignError(RuntimeError):
    """The frozen Phase 05 Tier B contract could not be satisfied."""


@dataclass(frozen=True)
class Phase05Scenario:
    scenario_id: str
    seed: int
    target_snr: float
    speed_arcsec_min: float
    direction_deg_east_of_north: float
    start_fraction_xy: tuple[float, float]
    available_exposures: int
    missing_exposure_index: int | None
    snr_index: int
    speed_index: int
    direction_index: int
    background_id: str
    background_observation_set_sha256: str


@dataclass
class PreparedBackground:
    background_id: str
    observation_path: Path
    observation: dict
    observation_sha256: str
    artifact: dict
    exposures: tuple[PreparedExposure, ...]
    base_images: tuple[np.ndarray, ...]
    variances: tuple[np.ndarray, ...]
    variance_evidence: tuple[dict, ...]
    gains: tuple[GainEvidence, ...]
    psfs: tuple[dict, ...]
    preparation_record: dict


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _exact_grid(config: Phase02Config) -> tuple[int, tuple[float, ...], tuple[float, ...]]:
    injection = config.values["injection"]
    expected = {
        "snr_grid": list(SNR_GRID),
        "speed_grid_arcsec_min": list(SPEED_GRID),
        "direction_grid_deg": list(DIRECTION_GRID),
        "fractional_positions": [list(value) for value in FRACTION_GRID],
        "available_exposure_counts": list(EXPOSURE_COUNTS),
        "missing_exposure_indices": ["none", 2],
    }
    for key, value in expected.items():
        actual = injection[key]
        if key in {"snr_grid", "speed_grid_arcsec_min", "direction_grid_deg"}:
            actual = [float(x) for x in actual]
        if actual != value:
            raise TierBCampaignError(f"frozen_phase02_injection_grid_mismatch:{key}")
    return int(injection["seed"]), SNR_GRID, SPEED_GRID


def build_balanced_scenarios(
    config: Phase02Config, backgrounds: list[dict]
) -> tuple[Phase05Scenario, ...]:
    """Return the exact 64-case grid in the frozen k, i, j order."""
    if len(backgrounds) != 2:
        raise TierBCampaignError("exactly_two_frozen_backgrounds_required")
    if [item.get("background_id") for item in backgrounds] != list(BACKGROUND_ORDER):
        raise TierBCampaignError("frozen_background_order_mismatch")
    for item in backgrounds:
        digest = item.get("observation_set_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise TierBCampaignError("background_observation_parent_missing")

    seed, snrs, speeds = _exact_grid(config)
    scenarios: list[Phase05Scenario] = []
    for k, direction in enumerate(DIRECTION_GRID):
        frac_index = k // 2
        for i, snr in enumerate(snrs):
            for j, speed in enumerate(speeds):
                bg_index = (i + j + k) % 2
                exposure_index = (i + frac_index) % 2
                missing_index = (j + frac_index) % 2
                parent = backgrounds[bg_index]
                identity = {
                    "campaign_id": CAMPAIGN_ID,
                    "seed": seed,
                    "snr_index": i,
                    "speed_index": j,
                    "direction_index": k,
                    "target_snr": snr,
                    "speed_arcsec_min": speed,
                    "direction_deg_east_of_north": direction,
                    "start_fraction_xy": FRACTION_GRID[frac_index],
                    "available_exposures": EXPOSURE_COUNTS[exposure_index],
                    "missing_exposure_index": MISSING_CHOICES[missing_index],
                    "background_id": parent["background_id"],
                    "background_observation_set_sha256": parent["observation_set_sha256"],
                }
                scenario_id = _json_sha256(identity)
                scenarios.append(
                    Phase05Scenario(
                        scenario_id=scenario_id,
                        seed=int(scenario_id[:8], 16) ^ seed,
                        target_snr=snr,
                        speed_arcsec_min=speed,
                        direction_deg_east_of_north=direction,
                        start_fraction_xy=FRACTION_GRID[frac_index],
                        available_exposures=EXPOSURE_COUNTS[exposure_index],
                        missing_exposure_index=MISSING_CHOICES[missing_index],
                        snr_index=i,
                        speed_index=j,
                        direction_index=k,
                        background_id=parent["background_id"],
                        background_observation_set_sha256=parent["observation_set_sha256"],
                    )
                )
    _validate_scenarios(scenarios)
    return tuple(scenarios)


def _validate_scenarios(scenarios: list[Phase05Scenario]) -> None:
    if len(scenarios) != 64 or len({s.scenario_id for s in scenarios}) != 64:
        raise TierBCampaignError("balanced_tier_b_scenario_population_invalid")
    if [(s.direction_index, s.snr_index, s.speed_index) for s in scenarios] != [
        (k, i, j) for k in range(4) for i in range(4) for j in range(4)
    ]:
        raise TierBCampaignError("balanced_tier_b_scenario_order_invalid")
    by_cell: dict[tuple[int, int], list[Phase05Scenario]] = {}
    for scenario in scenarios:
        by_cell.setdefault((scenario.snr_index, scenario.speed_index), []).append(scenario)
    if len(by_cell) != 16 or any(len(items) != 4 for items in by_cell.values()):
        raise TierBCampaignError("balanced_tier_b_snr_speed_coverage_invalid")
    for items in by_cell.values():
        if {item.background_id for item in items} != set(BACKGROUND_ORDER):
            raise TierBCampaignError("balanced_tier_b_background_coverage_invalid")
        if any(sum(item.background_id == name for item in items) != 2 for name in BACKGROUND_ORDER):
            raise TierBCampaignError("balanced_tier_b_background_balance_invalid")
    for scenario in scenarios:
        if scenario.available_exposures not in EXPOSURE_COUNTS:
            raise TierBCampaignError("scenario_exposure_count_invalid")
        if scenario.missing_exposure_index not in MISSING_CHOICES:
            raise TierBCampaignError("scenario_missing_appearance_invalid")
        if (
            scenario.missing_exposure_index is not None
            and scenario.missing_exposure_index >= scenario.available_exposures
        ):
            raise TierBCampaignError("missing_appearance_outside_selected_exposure_count")


def _registration_check(exposures: tuple[PreparedExposure, ...], config: Phase02Config) -> dict:
    """Run the accepted source-registration check and retain only its metrics."""

    def extract(scatter: float) -> list[list]:
        frames = []
        for exposure in exposures:
            frames.append(
                extract_candidates(
                    exposure.image,
                    exposure.mask,
                    exposure.wcs,
                    exposure_id=exposure.exposure_id,
                    time_tai_mjd=exposure.midpoint_tai_mjd,
                    seeing_fwhm_px=exposure.seeing_fwhm_px,
                    registration_scatter_arcsec=scatter,
                    exposure_seconds=exposure.exposure_seconds,
                    time_source=exposure.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                )
            )
        return frames

    detections = extract(0.2)
    scatter, records = _registration(detections[0], detections[1:], exposures[0].image.shape)
    if scatter > 0.2:
        detections = extract(scatter)
        scatter, records = _registration(detections[0], detections[1:], exposures[0].image.shape)
    if scatter > float(config.values["preparation"]["registration_max_scatter_arcsec"]):
        raise TierBCampaignError("phase02_registration_quality_rejected_background")
    return {
        "status": "passed",
        "scatter_arcsec": scatter,
        "frame_checks": records,
        "source_detection_artifacts_retained": False,
        "rule": "accepted_phase02_mutual_star_registration_v1",
    }


def _verify_observation_products(root: Path, observation_path: Path) -> tuple[dict, dict]:
    observation_path = observation_path.resolve()
    try:
        observation_path.relative_to(root.resolve())
    except ValueError as error:
        raise TierBCampaignError("observation_path_outside_workspace") from error
    observation = _observation_value(observation_path, root)
    if observation.get("schema_name") != "observation_set":
        raise TierBCampaignError("background_parent_not_observation_set")
    if len(observation.get("exposures", [])) != 6:
        raise TierBCampaignError("background_requires_exactly_six_exposures")
    exposures = observation["exposures"]
    ids = [str(item.get("exposure_id", "")) for item in exposures]
    if len(set(ids)) != 6 or any(not value for value in ids):
        raise TierBCampaignError("background_exposure_identity_invalid")
    rows = [item.get("row", {}) for item in exposures]
    if any(str(row.get("filtercode", "")) != "zr" for row in rows):
        raise TierBCampaignError("background_filter_must_be_zr")
    field_nights = {
        (str(item.get("start_utc", ""))[:10], int(item["row"]["field"])) for item in exposures
    }
    if len(field_nights) != 1:
        raise TierBCampaignError("background_must_be_one_field_night")
    prepared = []
    for item in exposures:
        science = (root / item["science"]["path"]).resolve()
        mask = (root / item["mask"]["path"]).resolve()
        science.relative_to(root.resolve())
        mask.relative_to(root.resolve())
        if sha256_file(science) != (item["science"]["sha256"], item["science"]["size_bytes"]):
            raise TierBCampaignError("background_science_product_hash_mismatch")
        if sha256_file(mask) != (item["mask"]["sha256"], item["mask"]["size_bytes"]):
            raise TierBCampaignError("background_mask_product_hash_mismatch")
        prepared.append(
            prepare_exposure(science, mask, item["row"], exposure_id=item["exposure_id"])
        )
    prepared, transforms = _crop_set(prepared, 1024)
    if len(prepared) != 6 or any(item.image.shape != (1024, 1024) for item in prepared):
        raise TierBCampaignError("background_fixed_phase02_roi_invalid")
    if [item.exposure_id for item in prepared] != ids:
        raise TierBCampaignError("background_prepare_order_changed")
    if any(
        item.midpoint_tai_mjd >= next_item.midpoint_tai_mjd
        for item, next_item in pairwise(prepared)
    ):
        raise TierBCampaignError("background_times_not_strictly_increasing")
    metadata = {
        "observation_set_sha256": sha256_file(observation_path)[0],
        "observation_set_path": observation_path.relative_to(root.resolve()).as_posix(),
        "field_id": int(rows[0]["field"]),
        "utc_night": str(exposures[0]["start_utc"])[:10],
        "filter": "zr",
        "exposure_ids": ids,
        "product_identities": [
            [
                str(item["row"]["filefracday"]),
                int(item["row"]["field"]),
                int(item["row"]["ccdid"]),
                int(item["row"]["qid"]),
                str(item["row"]["filtercode"]),
            ]
            for item in exposures
        ],
        "science_products": [
            {key: item["science"][key] for key in ("path", "sha256", "size_bytes")}
            for item in exposures
        ],
        "mask_products": [
            {key: item["mask"][key] for key in ("path", "sha256", "size_bytes")}
            for item in exposures
        ],
        "preparation": [
            {
                "exposure_id": item.exposure_id,
                "science_sha256": item.science_sha256,
                "mask_sha256": item.mask_sha256,
                "prepared_image_sha256": _array_sha256(item.image),
                "prepared_mask_sha256": _array_sha256(item.mask),
                "midpoint_tai_mjd": item.midpoint_tai_mjd,
                "seeing_fwhm_px": item.seeing_fwhm_px,
                "quality": item.quality,
                "mask_evidence": item.mask_evidence,
            }
            for item in prepared
        ],
        "roi_transforms": transforms,
        "common_overlap_fraction": min(
            float(item["common_sky_overlap_fraction"]) for item in transforms
        ),
        "usable_fraction_min": min(float(item.quality["usable_fraction"]) for item in prepared),
        "span_seconds": (prepared[-1].midpoint_tai_mjd - prepared[0].midpoint_tai_mjd) * 86400.0,
    }
    return observation, {"metadata": metadata, "prepared": tuple(prepared)}


def _preparation_background(
    root: Path,
    background_id: str,
    observation_path: Path,
    config: Phase02Config,
    *,
    observation_sha256: str | None = None,
) -> PreparedBackground:
    observation_path = observation_path.resolve()
    if observation_sha256 is not None and sha256_file(observation_path)[0] != observation_sha256:
        raise TierBCampaignError("frozen_background_observation_hash_mismatch")
    observation, loaded = _verify_observation_products(root, observation_path)
    exposures = loaded["prepared"]
    registration = _registration_check(exposures, config)
    images = tuple(np.asarray(item.image, dtype=np.float32).copy() for item in exposures)
    variance_records, variances, psfs, gains = [], [], [], []
    for exposure, item, image in zip(exposures, observation["exposures"], images, strict=True):
        variance, variance_evidence = _background_variance(image, exposure.mask)
        variance_records.append(variance_evidence)
        variances.append(variance)
        psfs.append(_psf_ellipse(image, exposure.mask, exposure.seeing_fwhm_px))
        _, header = _select_image(exposure.science_path)
        gains.append(resolve_tier_b_gain(dict(header), item["row"]["filtercode"]))
    observation_sha = sha256_file(observation_path)[0]
    record = {
        "background_id": background_id,
        "observation_set_sha256": observation_sha,
        "observation_set_record_id": observation.get("record_id"),
        "observation_set_path": observation_path.relative_to(root.resolve()).as_posix(),
        "source_phase": "phase02" if background_id == "phase02-tier-b" else "phase04",
        "field_id": loaded["metadata"]["field_id"],
        "utc_night": loaded["metadata"]["utc_night"],
        "filter": "zr",
        "exposure_ids": loaded["metadata"]["exposure_ids"],
        "product_identities": loaded["metadata"]["product_identities"],
        "science_products": loaded["metadata"]["science_products"],
        "mask_products": loaded["metadata"]["mask_products"],
        "preparation": loaded["metadata"]["preparation"],
        "roi_transforms": loaded["metadata"]["roi_transforms"],
        "common_overlap_fraction": loaded["metadata"]["common_overlap_fraction"],
        "usable_fraction_min": loaded["metadata"]["usable_fraction_min"],
        "span_seconds": loaded["metadata"]["span_seconds"],
        "registration": registration,
        "variance": variance_records,
        "psf": list(psfs),
        "gain": [asdict(gain) for gain in gains],
        "gain_policy": "exact, defensible authoritative approximate if present, otherwise omitted; no fabricated gain",
    }
    for image in images:
        image.setflags(write=False)
    frozen_variances = tuple(np.asarray(item, dtype=np.float64) for item in variances)
    for variance in frozen_variances:
        variance.setflags(write=False)
    return PreparedBackground(
        background_id=background_id,
        observation_path=observation_path,
        observation=observation,
        observation_sha256=observation_sha,
        artifact=_file_artifact(
            observation_path,
            root.resolve(),
            kind="observation_set",
            media_type="application/json",
        ),
        exposures=exposures,
        base_images=images,
        variances=frozen_variances,
        variance_evidence=tuple(variance_records),
        gains=tuple(gains),
        psfs=tuple(psfs),
        preparation_record=record,
    )


def prepare_frozen_backgrounds(
    root: Path,
    config: Phase02Config,
    *,
    phase02_observation_path: Path = PHASE02_TIER_B_OBSERVATION,
    phase04_roster_path: Path = PHASE04_NATIVE_ROSTER_PATH,
) -> tuple[list[PreparedBackground], list[dict]]:
    """Prepare the accepted Phase 02 parent and first eligible Phase 04 window."""
    root = root.resolve()
    phase02_observation_path = (root / phase02_observation_path).resolve()
    phase02 = _preparation_background(
        root,
        "phase02-tier-b",
        phase02_observation_path,
        config,
        observation_sha256=PHASE02_TIER_B_SHA256,
    )
    backgrounds = [phase02]
    phase02_key = (phase02.preparation_record["utc_night"], phase02.preparation_record["field_id"])

    roster_path = (root / phase04_roster_path).resolve()
    if sha256_file(roster_path)[0] != PHASE04_NATIVE_ROSTER_SHA256:
        raise TierBCampaignError("phase04_native_roster_hash_mismatch")
    roster = json.loads(roster_path.read_text("utf-8"))
    if roster.get("campaign_id") != "phase04-v1" or len(roster.get("windows", [])) != 32:
        raise TierBCampaignError("phase04_native_roster_invalid")
    sorted_windows = sorted(
        roster["windows"],
        key=lambda window: (
            str(window["utc_night"]),
            int(window["field_id"]),
            int(window["product_identities"][0][2]),
            int(window["product_identities"][0][3]),
            tuple(str(value) for value in window["window_exposure_ids"]),
        ),
    )
    attempted = []
    selected = None
    for window in sorted_windows:
        key = (str(window["utc_night"]), int(window["field_id"]))
        if key == phase02_key:
            attempted.append(
                {"window_id": window["window_id"], "status": "rejected_same_field_night"}
            )
            continue
        observation_path = (
            root
            / "data/derived/phase04/native-campaign/observations"
            / (str(window["window_id"]) + ".json")
        )
        if not observation_path.is_file():
            attempted.append(
                {"window_id": window["window_id"], "status": "rejected_observation_missing"}
            )
            continue
        try:
            observation = json.loads(observation_path.read_text("utf-8"))
            if observation.get("status") != "success" or len(observation.get("exposures", [])) != 6:
                raise TierBCampaignError("phase04_observation_not_complete_six_frame")
            stored_scatter = float(observation["set_quality"]["registration_scatter_arcsec"])
            if stored_scatter > float(
                config.values["preparation"]["registration_max_scatter_arcsec"]
            ):
                raise TierBCampaignError("stored_phase04_registration_limit_failed")
            digest = sha256_file(observation_path)[0]
            candidate = _preparation_background(
                root,
                "phase04-native",
                observation_path,
                config,
                observation_sha256=digest,
            )
            if (
                candidate.preparation_record["utc_night"],
                candidate.preparation_record["field_id"],
            ) == phase02_key:
                raise TierBCampaignError("phase04_background_not_distinct_from_phase02_parent")
            candidate.preparation_record["phase04_window_id"] = window["window_id"]
            candidate.preparation_record["phase04_roster_sha256"] = PHASE04_NATIVE_ROSTER_SHA256
            candidate.preparation_record["stored_phase04_registration_scatter_arcsec"] = (
                stored_scatter
            )
            selected = candidate
            attempted.append(
                {"window_id": window["window_id"], "status": "selected_first_complete_quality_pass"}
            )
            break
        except Exception as error:  # noqa: BLE001 - rejected backgrounds remain in the frozen selection trace.
            attempted.append(
                {
                    "window_id": window["window_id"],
                    "status": "rejected_accepted_quality_or_product_check",
                    "reason": f"{type(error).__name__}:{str(error)[:240]}",
                }
            )
    if selected is None:
        raise TierBCampaignError("no_eligible_phase04_background_for_tier_b")
    backgrounds.append(selected)
    if (
        len(
            {
                (x.preparation_record["utc_night"], x.preparation_record["field_id"])
                for x in backgrounds
            }
        )
        != 2
    ):
        raise TierBCampaignError("tier_b_background_field_night_not_independent")
    if list(BACKGROUND_ORDER) != [x.background_id for x in backgrounds]:
        raise TierBCampaignError("tier_b_background_order_mismatch")
    return backgrounds, attempted


def _scenario_payload(scenario: Phase05Scenario) -> dict:
    payload = asdict(scenario)
    payload["start_fraction_xy"] = list(scenario.start_fraction_xy)
    return payload


def _background_scenario_payload(background: PreparedBackground) -> dict:
    return {
        "background_id": background.background_id,
        "observation_set_sha256": background.observation_sha256,
        "exposures": background.exposures,
        "base_images": background.base_images,
        "variances": background.variances,
        "gains": background.gains,
        "psfs": background.psfs,
    }


def _execute_one_scenario(
    background: PreparedBackground, scenario: Phase05Scenario, config: Phase02Config
) -> tuple[dict, dict, dict]:
    start_wall = time.monotonic()
    start_cpu = time.thread_time()
    n = scenario.available_exposures
    exposures = background.exposures[:n]
    try:
        images, renderer = _render_real_mover(
            list(exposures),
            background.base_images[:n],
            background.variances[:n],
            background.gains[:n],
            background.psfs[:n],
            scenario,
        )
        result = _run_real_images(exposures, images, config, scenario.scenario_id)
        result.update(
            {
                "status": "success",
                "scenario": _scenario_payload(scenario),
                "background_id": background.background_id,
                "derived_image_sha256": [_array_sha256(image) for image in images],
                "requested_pre_render_target_snr": scenario.target_snr,
                "gain_mode": renderer["gain_mode"],
            }
        )
        truth_bundle = {
            **renderer,
            "background_id": background.background_id,
            "background_observation_set_sha256": background.observation_sha256,
            "scenario": _scenario_payload(scenario),
            "image_size_px": int(exposures[0].image.shape[0]),
        }
    except Exception as error:  # noqa: BLE001 - every committed scenario keeps a failure row.
        result = {
            "scenario_id": scenario.scenario_id,
            "status": "failed",
            "scenario": _scenario_payload(scenario),
            "background_id": background.background_id,
            "error": f"{type(error).__name__}:{str(error)[:300]}",
            "linker_diagnostics": getattr(error, "diagnostics", None),
            "detections": [],
            "tracklets": [],
        }
        truth_bundle = {
            "scenario": _scenario_payload(scenario),
            "background_id": background.background_id,
            "background_observation_set_sha256": background.observation_sha256,
            "truth": [],
            "failed_reason": result["error"],
            "gain_mode": "failed",
            "gain_limitation": "scenario failed before complete render/evaluation record",
            "image_size_px": int(exposures[0].image.shape[0]),
        }
    result["wall_seconds"] = time.monotonic() - start_wall
    result["thread_cpu_seconds"] = time.thread_time() - start_cpu
    return result, truth_bundle, _scientific_projection(result, truth_bundle)


def _scientific_projection(result: dict, truth_bundle: dict) -> dict:
    link_counts = dict(result.get("link_counts", {}))
    link_counts.pop("linker_elapsed_seconds", None)
    link_counts.pop("peak_rss_bytes", None)
    return {
        "scenario_id": result["scenario_id"],
        "status": result["status"],
        "scenario": result["scenario"],
        "background_id": result["background_id"],
        "derived_image_sha256": result.get("derived_image_sha256"),
        "detections": result.get("detections", []),
        "stationary_detection_ids": result.get("stationary_detection_ids", []),
        "stationary_groups": result.get("stationary_groups", []),
        "ambiguous_stationary_matches": result.get("ambiguous_stationary_matches", []),
        "tracklets": result.get("tracklets", []),
        "link_counts": link_counts,
        "exposure_count": result.get("exposure_count"),
        "eligible_detection_count": result.get("eligible_detection_count"),
        "registration_scatter_arcsec": result.get("registration_scatter_arcsec"),
        "registration": result.get("registration", []),
        "truth": truth_bundle,
    }


def _ru_maxrss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB; this application runs on the supported Linux pipeline.
    return value * 1024


def _run_controls(backgrounds: list[PreparedBackground], config: Phase02Config) -> list[dict]:
    controls = []
    for background in backgrounds:
        if _ru_maxrss_bytes() > MAX_RSS_BYTES:
            controls.append(
                {
                    "scenario_id": f"phase05-tier-b-control:{background.background_id}",
                    "status": "unavailable",
                    "background_id": background.background_id,
                    "observation_set_sha256": background.observation_sha256,
                    "error": "aggregate_worker_rss_limit_exceeded",
                    "tracklets": [],
                }
            )
            continue
        try:
            result = _run_real_images(
                background.exposures,
                background.base_images,
                config,
                f"phase05-tier-b-control:{background.background_id}",
            )
            result["status"] = "success"
        except Exception as error:  # noqa: BLE001 - both controls remain denominator entries.
            result = {
                "scenario_id": f"phase05-tier-b-control:{background.background_id}",
                "status": "failed",
                "error": f"{type(error).__name__}:{str(error)[:300]}",
                "detections": [],
                "tracklets": [],
            }
        result["background_id"] = background.background_id
        result["observation_set_sha256"] = background.observation_sha256
        controls.append(result)
    return controls


def build_campaign_freeze_payload(
    root: Path,
    config: Phase02Config,
    backgrounds: list[PreparedBackground],
    roster_commit: str,
    *,
    serial_parallel_proof: dict,
    preparation_wall_seconds: float,
    background_selection_trace: list[dict],
) -> dict:
    """Build the complete pre-injection commitment payload."""
    if len(backgrounds) != 2 or not serial_parallel_proof.get("passed"):
        raise TierBCampaignError("pre-injection_freeze_prerequisites_missing")
    if int(serial_parallel_proof.get("process_peak_rss_bytes", 0)) > MAX_RSS_BYTES:
        raise TierBCampaignError("serial_parallel_proof_exceeded_phase05_tier_b_rss_cap")
    identity = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    if dirty:
        raise TierBCampaignError("campaign_code_must_be_clean_before_freeze")
    if not roster_commit or len(roster_commit) != 40:
        raise TierBCampaignError("combined_roster_commit_required")
    if roster_commit != ROSTER_PLANNING_COMMIT:
        raise TierBCampaignError("combined_roster_commit_mismatch")
    background_records = [x.preparation_record for x in backgrounds]
    background_refs = [
        {
            "background_id": x.background_id,
            "observation_set_sha256": x.observation_sha256,
        }
        for x in backgrounds
    ]
    scenarios = [_scenario_payload(x) for x in build_balanced_scenarios(config, background_refs)]
    config_digest, config_size = sha256_file(config.source_path)
    detect_config = root / "configs/phase02/detect-link.toml"
    detect_digest, detect_size = sha256_file(detect_config)
    if detect_digest != ACCEPTED_DETECT_LINK_SHA256:
        raise TierBCampaignError("accepted_phase02_detect_link_config_mismatch")
    payload = {
        "schema_name": "phase05_tier_b_preinjection_freeze",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan": {"sha256": PLAN_SHA256, "commit": PLAN_COMMIT},
        "combined_roster": {
            "sha256": ROSTER_SHA256,
            "planning_commit": ROSTER_PLANNING_COMMIT,
            "gate": {"minimum": 16, "selected": 24},
        },
        "code": {"commit": identity, "dirty": False},
        "configs": {
            "injection_grid": {
                "path": config.source_path.relative_to(root).as_posix(),
                "sha256": config_digest,
                "size_bytes": config_size,
                "normalized_sha256": config.normalized_sha256,
            },
            "phase02_detect_link": {
                "path": detect_config.relative_to(root).as_posix(),
                "sha256": detect_digest,
                "size_bytes": detect_size,
                "accepted_sha256": ACCEPTED_DETECT_LINK_SHA256,
            },
        },
        "background_selection": {
            "rule": "accepted_phase02_tier_b_parent_then_lexicographically_first_complete_phase04_native_product_window_on_distinct_field_night_passing_prepare_and_registration_v1",
            "ordering": [
                "utc_night",
                "numeric_field",
                "numeric_ccd",
                "numeric_qid",
                "ordered_exposure_ids",
            ],
            "selection_trace": background_selection_trace,
            "backgrounds": background_records,
        },
        "recipe": {
            "source": "accepted Phase 02 Tier B renderer and frozen injection grid",
            "scenario_count": 64,
            "scenario_order": "outer direction k, then ascending SNR index i, then ascending speed index j",
            "grid": {
                "target_snr": list(SNR_GRID),
                "speed_arcsec_min": list(SPEED_GRID),
                "direction_deg_east_of_north": list(DIRECTION_GRID),
                "fractional_positions": [list(x) for x in FRACTION_GRID],
                "available_exposure_counts": list(EXPOSURE_COUNTS),
                "missing_exposure_indices": [None, 2],
            },
            "assignment": {
                "background_index": "(i+j+k) mod 2",
                "subpixel_offset_index": "floor(k/2)",
                "available_count_index": "(i+floor(k/2)) mod 2",
                "missing_index": "(j+floor(k/2)) mod 2",
            },
            "scenario_seed": "accepted SHA-256 identity prefix XOR configured seed; identity includes complete scenario recipe and background observation-set SHA",
            "scenario_digest": canonical_sha256(scenarios),
            "scenarios": scenarios,
            "unmodified_controls": [
                {"background_id": x.background_id, "exposure_count": 6} for x in backgrounds
            ],
        },
        "parallel_execution": {
            **serial_parallel_proof,
            "worker_count": 2,
            "maximum_in_flight_scenarios": 2,
            "submission_order": "frozen scenario order",
            "result_commit_order": "frozen scenario order",
            "worker_state": "immutable read-only parent arrays; separate scenario allocations; no shared cache or mutable run directory",
        },
        "resource_limits": {
            "tier_b_wall_seconds": MAX_SECONDS,
            "workers": MAX_WORKERS,
            "aggregate_process_tree_rss_bytes": MAX_RSS_BYTES,
            "all_scenarios_and_controls_precommitted": 66,
            "new_archive_requests": 0,
            "new_archive_bytes": 0,
            "prior_metadata_response_bytes": 1310793113,
            "metadata_budget_bytes": 3221225472,
            "preparation_wall_seconds_before_freeze": preparation_wall_seconds,
        },
        "gain_disposition": "exact source-header gain only when units/values validate; otherwise omit source shot noise; no fabricated gain",
        "truth_boundary": "synthetic injection truth is sealed separately from candidate outputs; detector APIs receive images and accepted Phase 02 config only",
        "prohibition": "no Phase 05 science/mask product acquisition, Freeze A, blind execution, catalog truth or candidate selection occurs in this Tier B branch",
    }
    return payload


def _fixture_prepared_exposures(seed: int) -> tuple[PreparedExposure, ...]:
    sequence = make_tier_a_sequence(size=256, seed=seed)
    from astropy.time import Time

    exposures = []
    for index in range(6):
        midpoint = float(sequence.times_tai_mjd[index])
        exposures.append(
            PreparedExposure(
                exposure_id=f"fixture-{seed}-{index}",
                science_path=Path(f"fixture-science-{seed}-{index}.fits"),
                mask_path=Path(f"fixture-mask-{seed}-{index}.fits"),
                image=np.asarray(sequence.images[index], dtype=np.float32),
                mask=np.asarray(sequence.masks[index], dtype=bool),
                wcs=sequence.wcs.deepcopy(),
                start_utc=Time(midpoint, format="mjd", scale="tai").utc.isot + "Z",
                start_tai_mjd=midpoint - 30.0 / 172800.0,
                midpoint_tai_mjd=midpoint,
                exposure_seconds=30.0,
                seeing_fwhm_px=float(sequence.seeing_fwhm_px[index]),
                inspection={"fixture": True},
                mask_evidence={"fixture": True},
                quality={"source_time_keyword": "OBSJD"},
                science_sha256=hashlib.sha256(f"science-{seed}-{index}".encode()).hexdigest(),
                mask_sha256=hashlib.sha256(f"mask-{seed}-{index}".encode()).hexdigest(),
            )
        )
    return tuple(exposures)


def _fixture_background(background_id: str, seed: int) -> PreparedBackground:
    exposures = _fixture_prepared_exposures(seed)
    images = tuple(np.asarray(item.image, dtype=np.float32).copy() for item in exposures)
    variances = []
    variance_evidence = []
    psfs = []
    gains = []
    for exposure, image in zip(exposures, images, strict=True):
        variance, evidence = _background_variance(image, exposure.mask)
        variances.append(variance)
        variance_evidence.append(evidence)
        psfs.append(_psf_ellipse(image, exposure.mask, exposure.seeing_fwhm_px))
        gains.append(
            GainEvidence("omitted", None, None, None, "synthetic fixture source gain omitted")
        )
    for image in images:
        image.setflags(write=False)
    for item in variances:
        item.setflags(write=False)
    digest = hashlib.sha256(f"fixture-{background_id}-{seed}".encode()).hexdigest()
    return PreparedBackground(
        background_id=background_id,
        observation_path=Path(f"fixture-{background_id}.json"),
        observation={},
        observation_sha256=digest,
        artifact={},
        exposures=exposures,
        base_images=images,
        variances=tuple(variances),
        variance_evidence=tuple(variance_evidence),
        gains=tuple(gains),
        psfs=tuple(psfs),
        preparation_record={"background_id": background_id, "fixture": True},
    )


def prove_serial_parallel_equivalence(config: Phase02Config) -> dict:
    """Compare two deterministic synthetic cases through the actual Tier B runner."""
    backgrounds = [
        _fixture_background("phase02-tier-b", 73101),
        _fixture_background("phase04-native", 73102),
    ]
    refs = [
        {"background_id": item.background_id, "observation_set_sha256": item.observation_sha256}
        for item in backgrounds
    ]
    all_scenarios = build_balanced_scenarios(config, refs)
    scenarios = (all_scenarios[0], all_scenarios[1])
    by_id = {item.background_id: item for item in backgrounds}
    start = time.monotonic()
    serial = [_execute_one_scenario(by_id[item.background_id], item, config) for item in scenarios]
    serial_wall = time.monotonic() - start
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = list(
            pool.map(
                lambda scenario: _execute_one_scenario(
                    by_id[scenario.background_id], scenario, config
                ),
                scenarios,
            )
        )
    parallel_wall = time.monotonic() - start
    serial_projection = [row[2] for row in serial]
    parallel_projection = [row[2] for row in parallel]
    digest_serial = canonical_sha256(serial_projection)
    digest_parallel = canonical_sha256(parallel_projection)
    passed = digest_serial == digest_parallel and all(
        result.get("status") == "success" for result, _, _ in serial + parallel
    )
    return {
        "passed": passed,
        "fixture_scenario_ids": [item.scenario_id for item in scenarios],
        "fixture_backgrounds": [item.preparation_record for item in backgrounds],
        "serial_scientific_projection_sha256": digest_serial,
        "parallel_scientific_projection_sha256": digest_parallel,
        "serial_wall_seconds": serial_wall,
        "parallel_wall_seconds": parallel_wall,
        "serial_cpu_seconds": sum(row[0]["thread_cpu_seconds"] for row in serial),
        "parallel_thread_cpu_seconds": sum(row[0]["thread_cpu_seconds"] for row in parallel),
        "process_peak_rss_bytes": _ru_maxrss_bytes(),
        "worker_count": 2,
        "fixtures_only": True,
        "real_backgrounds_or_campaign_scenarios_used": False,
    }


def build_and_write_freeze(
    root: Path,
    run_id: str,
    config: Phase02Config,
    output_path: Path,
    *,
    roster_commit: str = ROSTER_PLANNING_COMMIT,
) -> dict:
    if not run_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in run_id
    ):
        raise TierBCampaignError("tier_b_run_id_invalid")
    root = root.resolve()
    start = time.monotonic()
    backgrounds, selection_trace = prepare_frozen_backgrounds(root, config)
    preparation_wall = time.monotonic() - start
    proof = prove_serial_parallel_equivalence(config)
    payload = build_campaign_freeze_payload(
        root,
        config,
        backgrounds,
        roster_commit,
        serial_parallel_proof=proof,
        preparation_wall_seconds=preparation_wall,
        background_selection_trace=selection_trace,
    )
    payload["run_id"] = run_id
    payload["created_at_utc"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    payload["resource_limits"]["preinjection_elapsed_seconds"] = time.monotonic() - start
    payload["record_sha256"] = canonical_sha256(payload)
    output_path = output_path if output_path.is_absolute() else root / output_path
    output_path = output_path.resolve()
    output_path.relative_to(root.resolve())
    atomic_json(output_path, payload)
    return payload


def _check_freeze(root: Path, freeze_path: Path, config: Phase02Config) -> dict:
    freeze_path = freeze_path.resolve()
    freeze_path.relative_to(root.resolve())
    freeze = json.loads(freeze_path.read_text("utf-8"))
    stored = freeze.get("record_sha256")
    if stored != canonical_sha256(
        {key: value for key, value in freeze.items() if key != "record_sha256"}
    ):
        raise TierBCampaignError("preinjection_freeze_record_hash_invalid")
    identity = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    if freeze.get("code", {}).get("commit") != identity or dirty:
        raise TierBCampaignError("clean_code_head_differs_from_preinjection_freeze")
    if (
        freeze.get("schema_name") != "phase05_tier_b_preinjection_freeze"
        or freeze.get("schema_version") != 1
        or freeze.get("campaign_id") != CAMPAIGN_ID
    ):
        raise TierBCampaignError("preinjection_freeze_schema_or_campaign_mismatch")
    if (
        freeze.get("plan", {}).get("sha256") != PLAN_SHA256
        or freeze.get("plan", {}).get("commit") != PLAN_COMMIT
    ):
        raise TierBCampaignError("phase05_plan_digest_mismatch")
    if freeze.get("combined_roster", {}).get("sha256") != ROSTER_SHA256:
        raise TierBCampaignError("phase05_roster_digest_mismatch")
    if freeze.get("combined_roster", {}).get("planning_commit") != ROSTER_PLANNING_COMMIT:
        raise TierBCampaignError("phase05_roster_commit_mismatch")
    if config.normalized_sha256 != freeze["configs"]["injection_grid"]["normalized_sha256"]:
        raise TierBCampaignError("injection_configuration_differs_from_freeze")
    if sha256_file(config.source_path)[0] != freeze["configs"]["injection_grid"]["sha256"]:
        raise TierBCampaignError("injection_config_bytes_differs_from_freeze")
    detect_config = root / "configs/phase02/detect-link.toml"
    detect_digest, _ = sha256_file(detect_config)
    expected_detect = freeze["configs"]["phase02_detect_link"]
    if (
        detect_digest != expected_detect["sha256"]
        or expected_detect["accepted_sha256"] != ACCEPTED_DETECT_LINK_SHA256
        or detect_digest != ACCEPTED_DETECT_LINK_SHA256
    ):
        raise TierBCampaignError("accepted_phase02_detect_link_config_mismatch")
    limits = freeze.get("resource_limits", {})
    if (
        limits.get("tier_b_wall_seconds") != MAX_SECONDS
        or limits.get("workers") != MAX_WORKERS
        or limits.get("aggregate_process_tree_rss_bytes") != MAX_RSS_BYTES
        or limits.get("all_scenarios_and_controls_precommitted") != 66
        or limits.get("new_archive_requests") != 0
        or limits.get("new_archive_bytes") != 0
        or limits.get("prior_metadata_response_bytes") != 1_310_793_113
        or limits.get("metadata_budget_bytes") != 3 * 1024**3
    ):
        raise TierBCampaignError("tier_b_resource_freeze_mismatch")
    refs = freeze.get("background_selection", {}).get("backgrounds", [])
    if len(refs) != 2 or [item.get("background_id") for item in refs] != list(BACKGROUND_ORDER):
        raise TierBCampaignError("preinjection_background_binding_invalid")
    expected_scenarios = [
        _scenario_payload(item)
        for item in build_balanced_scenarios(
            config,
            [
                {
                    "background_id": item["background_id"],
                    "observation_set_sha256": item["observation_set_sha256"],
                }
                for item in refs
            ],
        )
    ]
    if freeze.get("recipe", {}).get("scenarios") != expected_scenarios:
        raise TierBCampaignError("preinjection_scenario_order_or_recipe_invalid")
    return freeze


def _run_ordered_scenarios(
    scenarios: tuple[Phase05Scenario, ...],
    backgrounds: dict[str, PreparedBackground],
    config: Phase02Config,
    *,
    max_workers: int,
    time_remaining: float,
) -> list[tuple[dict, dict, dict]]:
    if max_workers != MAX_WORKERS:
        raise TierBCampaignError("campaign_worker_count_must_match_freeze")
    results: list[tuple[dict, dict, dict] | None] = [None] * len(scenarios)
    pending: dict[int, concurrent.futures.Future] = {}
    deadline = time.monotonic() + time_remaining
    stop_reason: str | None = None
    if _ru_maxrss_bytes() > MAX_RSS_BYTES:
        stop_reason = "aggregate_worker_rss_limit_exceeded"
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        submit_index = 0
        while (
            submit_index < min(max_workers, len(scenarios))
            and time.monotonic() < deadline
            and stop_reason is None
        ):
            scenario = scenarios[submit_index]
            pending[submit_index] = pool.submit(
                _execute_one_scenario, backgrounds[scenario.background_id], scenario, config
            )
            submit_index += 1
        for index, scenario in enumerate(scenarios):
            future = pending.pop(index, None)
            if future is None:
                reason = stop_reason or "tier_b_wall_budget_exhausted"
                results[index] = _unavailable_result(scenario, reason)
                continue
            try:
                results[index] = future.result()
            except Exception as error:  # noqa: BLE001 - unexpected worker exits remain denominator rows.
                results[index] = _failed_result(scenario, error)
            if _ru_maxrss_bytes() > MAX_RSS_BYTES:
                stop_reason = "aggregate_worker_rss_limit_exceeded"
            elif time.monotonic() >= deadline:
                stop_reason = "tier_b_wall_budget_exhausted"
            if submit_index < len(scenarios) and stop_reason is None:
                next_scenario = scenarios[submit_index]
                pending[submit_index] = pool.submit(
                    _execute_one_scenario,
                    backgrounds[next_scenario.background_id],
                    next_scenario,
                    config,
                )
                submit_index += 1
    return [
        item if item is not None else _unavailable_result(scenarios[i], "worker_result_missing")
        for i, item in enumerate(results)
    ]


def _unavailable_result(scenario: Phase05Scenario, reason: str) -> tuple[dict, dict, dict]:
    result = {
        "scenario_id": scenario.scenario_id,
        "status": "unavailable",
        "scenario": _scenario_payload(scenario),
        "background_id": scenario.background_id,
        "error": reason,
        "detections": [],
        "tracklets": [],
        "wall_seconds": 0.0,
        "thread_cpu_seconds": 0.0,
    }
    truth = {
        "scenario": _scenario_payload(scenario),
        "background_id": scenario.background_id,
        "background_observation_set_sha256": scenario.background_observation_set_sha256,
        "truth": [],
        "unavailable_reason": reason,
        "gain_mode": "unavailable",
        "gain_limitation": reason,
        "image_size_px": 1024,
    }
    return result, truth, _scientific_projection(result, truth)


def _failed_result(scenario: Phase05Scenario, error: Exception) -> tuple[dict, dict, dict]:
    result = {
        "scenario_id": scenario.scenario_id,
        "status": "failed",
        "scenario": _scenario_payload(scenario),
        "background_id": scenario.background_id,
        "error": f"{type(error).__name__}:{str(error)[:300]}",
        "detections": [],
        "tracklets": [],
        "wall_seconds": 0.0,
        "thread_cpu_seconds": 0.0,
    }
    truth = {
        "scenario": _scenario_payload(scenario),
        "background_id": scenario.background_id,
        "background_observation_set_sha256": scenario.background_observation_set_sha256,
        "truth": [],
        "failed_reason": result["error"],
        "gain_mode": "failed",
        "gain_limitation": "scenario worker failed",
        "image_size_px": 1024,
    }
    return result, truth, _scientific_projection(result, truth)


def run_frozen_tier_b_campaign(
    root: Path,
    run_id: str,
    config: Phase02Config,
    freeze_path: Path,
    *,
    max_workers: int = MAX_WORKERS,
) -> dict:
    """Execute exactly the frozen two-control/64-injection Tier B study."""
    root = root.resolve()
    if not run_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in run_id
    ):
        raise TierBCampaignError("tier_b_run_id_invalid")
    freeze = _check_freeze(root, freeze_path, config)
    if run_id != freeze.get("run_id"):
        raise TierBCampaignError("tier_b_resume_must_reuse_preinjection_run_id")
    output_root = root / "data/derived/phase05/tier-b-v1" / run_id
    if output_root.exists():
        raise TierBCampaignError("tier_b_run_id_already_has_output_no_budget_reset")
    started = time.monotonic()
    backgrounds, selection_trace = prepare_frozen_backgrounds(root, config)
    prepared = [x.preparation_record for x in backgrounds]
    if canonical_sha256(prepared) != canonical_sha256(
        freeze["background_selection"]["backgrounds"]
    ):
        raise TierBCampaignError("reprepared_backgrounds_differ_from_freeze")
    frozen_trace = freeze["background_selection"]["selection_trace"]
    if selection_trace != frozen_trace:
        raise TierBCampaignError("background_selection_trace_differs_from_freeze")
    scenario_specs = freeze["recipe"]["scenarios"]
    scenarios = build_balanced_scenarios(
        config,
        [
            {
                "background_id": item["background_id"],
                "observation_set_sha256": item["observation_set_sha256"],
            }
            for item in prepared
        ],
    )
    if [_scenario_payload(item) for item in scenarios] != scenario_specs:
        raise TierBCampaignError("scenario_order_or_recipe_differs_from_freeze")
    output_root.mkdir(parents=True, exist_ok=False)
    controls = _run_controls(backgrounds, config)
    control_payload = {
        "schema_name": "phase05_tier_b_controls",
        "schema_version": 1,
        "controls": controls,
        "interpretation": "unmodified real-background tracklets remain unclassified",
    }
    atomic_json(output_root / "controls-by-background.json", control_payload)
    combined_control_tracklets = []
    for control in controls:
        for tracklet in control.get("tracklets", []):
            combined_control_tracklets.append(
                {**tracklet, "background_id": control["background_id"]}
            )
    atomic_json(
        output_root / "no-injection-control.json",
        {
            "scenario_id": f"{CAMPAIGN_ID}:combined-controls",
            "status": "success"
            if all(item["status"] == "success" for item in controls)
            else "failed",
            "tracklets": combined_control_tracklets,
            "interpretation": "unclassified real-background candidates, not a false-tracklet count",
        },
    )
    by_id = {item.background_id: item for item in backgrounds}
    all_results = _run_ordered_scenarios(
        scenarios,
        by_id,
        config,
        max_workers=max_workers,
        time_remaining=max(
            0.0,
            MAX_SECONDS
            - float(freeze["resource_limits"]["preinjection_elapsed_seconds"])
            - (time.monotonic() - started),
        ),
    )
    with (output_root / "scenarios.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for result, _, _ in all_results:
            stream.write(
                json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            )
            stream.flush()
    truth_record = {
        "schema_name": "phase02_truth_set",
        "schema_version": 1,
        "tier": "B",
        "campaign_id": CAMPAIGN_ID,
        "scenario_count": len(all_results),
        "target_scenario_count": len(scenarios),
        "scenarios": [truth for _, truth, _ in all_results],
    }
    atomic_json(output_root / "truth.json", truth_record)
    result_statuses = [result[0]["status"] for result in all_results]
    control_success = sum(control["status"] == "success" for control in controls)
    elapsed = (
        time.monotonic()
        - started
        + float(freeze["resource_limits"]["preinjection_elapsed_seconds"])
    )
    peak_rss = _ru_maxrss_bytes()
    if peak_rss > MAX_RSS_BYTES:
        # Do not prune the population; preserve this as a campaign capacity failure.
        resource_failure = "aggregate_worker_rss_limit_exceeded"
    elif elapsed > MAX_SECONDS:
        resource_failure = "tier_b_wall_budget_exceeded"
    else:
        resource_failure = None
    if resource_failure:
        for index, scenario in enumerate(scenarios):
            if (
                result_statuses[index] == "unavailable"
                and all_results[index][0].get("error") == "tier_b_wall_budget_exhausted"
            ):
                all_results[index] = _unavailable_result(scenario, resource_failure)
        result_statuses = [result[0]["status"] for result in all_results]
        truth_record["scenarios"] = [truth for _, truth, _ in all_results]
        atomic_json(output_root / "truth.json", truth_record)
        with (output_root / "scenarios.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for result, _, _ in all_results:
                stream.write(
                    json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    + "\n"
                )
    config_artifact = _file_artifact(
        config.source_path, root, kind="config", media_type="application/toml"
    )
    parent_artifacts = [background.artifact for background in backgrounds]
    truth_hash, truth_size = sha256_file(output_root / "truth.json")
    complete = (
        len(all_results) == 64
        and all(status in {"success", "failed"} for status in result_statuses)
        and control_success == 2
        and resource_failure is None
    )
    code = source_identity(root)
    if code["git_head"] != freeze["code"]["commit"] or code["git_dirty"]:
        raise TierBCampaignError("code_changed_after_preinjection_freeze")
    injection_set = seal_record(
        {
            "schema_name": "injection_set",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "status": "success" if complete else "failed",
            "parents": [
                {"role": "observation_set", "sha256": item["sha256"]} for item in parent_artifacts
            ],
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": code["git_head"],
            "code_dirty": code["git_dirty"],
            "source_inventory": code["source_inventory"],
            "config_sha256": config.normalized_sha256,
            "original_config": config_artifact,
            "generator": "src/indoria/experiments/tier_b.py:integrated-local-elliptical-gaussian-psf-v1",
            "seed": int(config.values["injection"]["seed"]),
            "scenarios": scenario_specs,
            "truth_path": (output_root / "truth.json").relative_to(root).as_posix(),
            "truth_sha256": truth_hash,
        }
    )
    atomic_json(output_root / "injection-set.json", injection_set)
    execution_freeze = {
        "schema_name": "phase05_tier_b_execution_freeze",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "preinjection_record_sha256": freeze["record_sha256"],
        "preinjection_run_id": freeze["run_id"],
        "scenario_order_sha256": canonical_sha256(scenario_specs),
        "background_order": [item["background_id"] for item in prepared],
        "code_commit": freeze["code"]["commit"],
        "status": "complete" if len(all_results) == 64 else "incomplete",
    }
    atomic_json(output_root / "injection-freeze.json", execution_freeze)
    outputs = []
    for path, kind in (
        (output_root / "injection-freeze.json", "injection_freeze"),
        (output_root / "scenarios.jsonl", "scenario_results"),
        (output_root / "no-injection-control.json", "control"),
        (output_root / "injection-set.json", "injection_set"),
        (output_root / "controls-by-background.json", "controls_by_background"),
        (output_root / "truth.json", "truth_set"),
    ):
        digest, size = sha256_file(path)
        outputs.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "kind": kind,
                "media_type": "application/x-ndjson"
                if path.suffix == ".jsonl"
                else "application/json",
            }
        )
    manifest = seal_record(
        {
            "schema_name": "motion_run",
            "schema_version": 1,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "success" if complete else "failed",
            "parents": [
                {"role": "observation_set", "sha256": item["sha256"]} for item in parent_artifacts
            ],
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": code["git_head"],
            "code_dirty": code["git_dirty"],
            "source_inventory": code["source_inventory"],
            "config_sha256": config.normalized_sha256,
            "original_config": config_artifact,
            "command": "inject",
            "environment": environment_identity(root),
            "inputs": parent_artifacts,
            "outputs": outputs,
            "error": resource_failure,
        }
    )
    atomic_json(output_root / "manifest.json", manifest)
    metrics = None
    per_background_summary: dict[str, dict] = {}
    if complete:
        from indoria.experiments.tier_a import evaluate_tier_a

        metrics = evaluate_tier_a(root, output_root / "manifest.json")
        if metrics["scenario_count"] != 64 or metrics["target_scenario_count"] != 64:
            raise TierBCampaignError("tier_b_evaluator_scenario_denominator_mismatch")
        metrics["per_background_controls"] = {
            item["background_id"]: {
                "status": item["status"],
                "unclassified_tracklet_count": len(item.get("tracklets", [])),
            }
            for item in controls
        }
        cell_by_scenario = {item["scenario_id"]: item for item in metrics["cells"]}
        for background_id in BACKGROUND_ORDER:
            selected = [
                (result, truth, cell_by_scenario.get(result["scenario_id"], {}))
                for result, truth, _ in all_results
                if result["background_id"] == background_id
            ]
            gains = sorted({str(truth.get("gain_mode", "unknown")) for _, truth, _ in selected})
            per_background_summary[background_id] = {
                "scenario_count": len(selected),
                "status_counts": {
                    status: sum(result["status"] == status for result, _, _ in selected)
                    for status in sorted({result["status"] for result, _, _ in selected})
                },
                "gain_modes": gains,
                "usable_appearances": sum(
                    cell.get("visible_appearances", 0) for _, _, cell in selected
                ),
                "raw_matched_appearances": sum(
                    cell.get("matched_raw_appearances", 0) for _, _, cell in selected
                ),
                "post_stationarity_matched_appearances": sum(
                    cell.get("matched_post_suppression_appearances", 0) for _, _, cell in selected
                ),
                "accepted_tracklets": sum(
                    len(result.get("tracklets", [])) for result, _, _ in selected
                ),
                "recovered_object_windows": sum(
                    bool(cell.get("recovered_tracklet")) for _, _, cell in selected
                ),
                "thread_cpu_seconds": sum(
                    result.get("thread_cpu_seconds", 0.0) for result, _, _ in selected
                ),
                "wall_seconds": sum(result.get("wall_seconds", 0.0) for result, _, _ in selected),
                "control_status": next(
                    item["status"] for item in controls if item["background_id"] == background_id
                ),
                "unclassified_control_tracklets": len(
                    next(item for item in controls if item["background_id"] == background_id).get(
                        "tracklets", []
                    )
                ),
            }
        metrics["per_background"] = per_background_summary
        metrics["campaign_id"] = CAMPAIGN_ID
        atomic_json(output_root / "metrics.json", metrics)
    status_counts = {key: result_statuses.count(key) for key in sorted(set(result_statuses))}
    cell_success: dict[tuple[int, int], dict[str, int]] = {}
    cell_assigned: dict[tuple[int, int], dict[str, int]] = {}
    for result, _, _ in all_results:
        scenario = result["scenario"]
        cell = (int(scenario["snr_index"]), int(scenario["speed_index"]))
        background_id = str(scenario["background_id"])
        cell_success.setdefault(cell, {name: 0 for name in BACKGROUND_ORDER})
        cell_assigned.setdefault(cell, {name: 0 for name in BACKGROUND_ORDER})
        cell_assigned[cell][background_id] += 1
        if result["status"] == "success":
            cell_success[cell][background_id] += 1
    min_success_by_cell = min(
        (sum(counts.values()) for counts in cell_success.values()),
        default=0,
    )
    scientific_gate = {
        "all_66_scenarios_and_controls_accounted": len(all_results) == 64 and len(controls) == 2,
        "successful_injections_at_least_48": status_counts.get("success", 0) >= 48,
        "at_least_three_successful_injections_per_snr_speed_cell": min_success_by_cell >= 3,
        "both_backgrounds_represented_in_every_snr_speed_cell": all(
            all(counts[name] == 2 for name in BACKGROUND_ORDER) for counts in cell_assigned.values()
        ),
        "both_controls_completed": control_success == 2,
        "successful_injection_count": status_counts.get("success", 0),
        "minimum_success_per_snr_speed_cell": min_success_by_cell,
        "per_cell_background_successes": [
            {
                "snr_index": i,
                "speed_index": j,
                "assigned_by_background": cell_assigned[(i, j)],
                "successful_by_background": cell_success[(i, j)],
                "successful_total": sum(cell_success[(i, j)].values()),
            }
            for i in range(4)
            for j in range(4)
        ],
        "passed": status_counts.get("success", 0) >= 48
        and min_success_by_cell >= 3
        and all(
            all(counts[name] == 2 for name in BACKGROUND_ORDER) for counts in cell_assigned.values()
        )
        and control_success == 2,
    }
    atomic_json(
        output_root / "campaign-report.json",
        {
            "schema_name": "phase05_tier_b_campaign_report",
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "preinjection_record_sha256": freeze["record_sha256"],
            "run_manifest_record_id": manifest["record_id"],
            "run_manifest_sha256": sha256_file(output_root / "manifest.json")[0],
            "scenario_status_counts": status_counts,
            "controls_successful": control_success,
            "scientific_gate": scientific_gate,
            "per_background": per_background_summary,
            "resource_totals": {
                "preinjection_elapsed_seconds": freeze["resource_limits"][
                    "preinjection_elapsed_seconds"
                ],
                "execution_elapsed_seconds": time.monotonic() - started,
                "total_tier_b_elapsed_seconds": elapsed,
                "peak_rss_bytes": peak_rss,
                "new_archive_requests": 0,
                "new_archive_bytes": 0,
                "tier_b_archive_acquisition": "none; exact retained product identities reused",
            },
            "gains": [background["gain"] for background in prepared],
        },
    )
    return {
        "run_path": output_root.relative_to(root).as_posix(),
        "manifest": manifest,
        "manifest_sha256": sha256_file(output_root / "manifest.json")[0],
        "scenario_count": len(all_results),
        "scenario_status_counts": status_counts,
        "controls_successful": control_success,
        "elapsed_seconds_including_preinjection_prep": elapsed,
        "preparation_wall_seconds_before_freeze": freeze["resource_limits"][
            "preparation_wall_seconds_before_freeze"
        ],
        "campaign_peak_rss_bytes": peak_rss,
        "thread_cpu_seconds_by_scenario": [
            result[0].get("thread_cpu_seconds", 0.0) for result in all_results
        ],
        "resource_failure": resource_failure,
        "complete": complete,
        "scientific_gate": scientific_gate,
        "metrics": metrics,
        "outputs": outputs,
        "truth_sha256": truth_hash,
        "truth_size_bytes": truth_size,
        "freeze_sha256": freeze["record_sha256"],
    }


def _load_config(root: Path, config_path: Path) -> Phase02Config:
    return load_phase02_config((root / config_path).resolve(), root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phase05-tier-b")
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--root", type=Path, default=Path.cwd())
    freeze_parser.add_argument(
        "--config", type=Path, default=Path("configs/phase02/inject-grid.toml")
    )
    freeze_parser.add_argument("--output", type=Path, required=True)
    freeze_parser.add_argument("--run-id", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--root", type=Path, default=Path.cwd())
    run_parser.add_argument("--config", type=Path, default=Path("configs/phase02/inject-grid.toml"))
    run_parser.add_argument("--freeze", type=Path, required=True)
    run_parser.add_argument("--run-id", required=True)
    run_parser.add_argument("--workers", type=int, choices=[2], default=2)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = _load_config(root, args.config)
    if args.command == "freeze":
        payload = build_and_write_freeze(root, args.run_id, config, args.output)
        print(
            json.dumps(
                {"status": "preinjection_frozen", "record_sha256": payload["record_sha256"]},
                sort_keys=True,
            )
        )
        return 0
    result = run_frozen_tier_b_campaign(
        root, args.run_id, config, args.freeze, max_workers=args.workers
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "metrics"}, sort_keys=True
        )
    )
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
