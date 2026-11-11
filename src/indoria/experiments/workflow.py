"""Local Phase 02 preparation, candidate, suppression, link and replay workflow."""

from __future__ import annotations

import csv
import io
import json
import math
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from indoria.errors import CapacityError, FitsError, ReplayError
from indoria.experiments.config import Phase02Config
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import canonical_sha256, seal_record, validate_record
from indoria.images.preparation import PreparedExposure, prepare_exposure
from indoria.motion.extract import Detection, extract_candidates
from indoria.motion.link import bounded_link_result, suppress_stationary
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import verify_artifact
from indoria.provenance.storage import atomic_json


def _utcnow() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _file_artifact(path: Path, root: Path, *, kind: str, media_type: str) -> dict:
    digest, size = sha256_file(path)
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "media_type": media_type,
        "kind": kind,
    }


def _query_metadata_rows(body: bytes, artifact: dict) -> list[dict[str, str]]:
    """Validate a retained query CSV against the exact requested column contract.

    Phase 02's original search includes sky-position columns. Phase 05's frozen
    metadata-only archive request intentionally omits them; those values are
    not used by the blind engine. In that case, validate and compare every
    returned source column without inventing unavailable fields.
    """
    params = artifact.get("request_params") or {}
    declared = params.get("COLUMNS") if isinstance(params, dict) else None
    if not isinstance(declared, str) or not declared.strip():
        from indoria.archive.irsa import parse_csv

        return [item.row for item in parse_csv(body)]
    columns = [item.strip() for item in declared.split(",")]
    if not columns or any(not item for item in columns) or len(columns) != len(set(columns)):
        raise ValueError("invalid retained query column declaration")
    original_columns = {
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "filtercode",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "ra",
        "dec",
    }
    if original_columns.issubset(columns):
        from indoria.archive.irsa import parse_csv

        return [item.row for item in parse_csv(body)]
    phase05_required = {
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "rcid",
        "filtercode",
        "nid",
        "expid",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "infobits",
    }
    if set(columns) != phase05_required:
        raise ValueError("unsupported retained metadata-only query schema")
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    if reader.fieldnames != columns:
        raise ValueError("retained query header differs from request contract")
    rows: dict[tuple[str, ...], dict[str, str]] = {}
    for row in reader:
        if None in row or any(row.get(key) in (None, "") for key in columns):
            raise ValueError("retained metadata-only row is truncated or null")
        typed = {key: str(row[key]) for key in columns}
        if (
            len(typed["filefracday"]) != 14
            or not typed["filefracday"].isdigit()
            or typed["filtercode"] not in {"zg", "zr", "zi"}
            or typed["imgtypecode"] != "o"
        ):
            raise ValueError("retained metadata-only identity is invalid")
        try:
            for key in ("pid", "field", "ccdid", "qid", "rcid", "nid", "expid", "infobits"):
                int(typed[key])
            if not math.isfinite(float(typed["obsjd"])) or float(typed["exptime"]) <= 0:
                raise ValueError("retained metadata-only time or exposure is invalid")
            if not math.isfinite(float(typed["exptime"])):
                raise ValueError("retained metadata-only exposure is invalid")
        except ValueError as error:
            raise ValueError("retained metadata-only numeric value is invalid") from error
        identity = tuple(
            typed[key] for key in ("filefracday", "field", "ccdid", "qid", "filtercode")
        )
        previous = rows.get(identity)
        if previous is not None and previous != typed:
            raise ValueError("conflicting duplicate retained metadata identity")
        rows[identity] = typed
    return [rows[key] for key in sorted(rows)]


def _observation_value(path: Path, root: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
        validate_record(value, require_success=True)
        if value["schema_name"] != "observation_set":
            raise ValueError("wrong record family")
        query_rows = {}
        for artifact in value["query_artifacts"]:
            query_file = verify_artifact(artifact, root)
            rows = _query_metadata_rows(query_file.read_bytes(), artifact)
            query_rows[artifact["sha256"]] = rows
        for exposure in value["exposures"]:
            parent_hash = exposure["query_artifact_sha256"]
            if parent_hash is not None and exposure["row"] not in query_rows.get(parent_hash, []):
                raise ValueError("selected metadata row is absent from linked query CSV")
        return value
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise FitsError("observation_set_invalid") from error


def _crop_set(
    exposures: list[PreparedExposure], roi_side: int
) -> tuple[list[PreparedExposure], list[dict]]:
    anchor = exposures[0]
    height, width = anchor.image.shape
    side = min(roi_side, height, width) if min(height, width) < roi_side else roi_side
    center = ((width - 1) / 2, (height - 1) / 2)
    sky_center = anchor.wcs.pixel_to_world_values(*center)
    derived, transforms = [], []
    common_grid = np.linspace(20, side - 21, 17)
    gx, gy = np.meshgrid(common_grid, common_grid)
    anchor_sky = anchor.wcs.pixel_to_world_values(
        gx + (width - side) // 2, gy + (height - side) // 2
    )
    common_valid = np.ones(gx.shape, dtype=bool)
    for exposure in exposures:
        x, y = exposure.wcs.world_to_pixel_values(*sky_center)
        x0, y0 = round(float(x) - (side - 1) / 2), round(float(y) - (side - 1) / 2)
        x1, y1 = x0 + side, y0 + side
        footprint_pixels = exposure.wcs.world_to_pixel_values(*anchor_sky)
        common_valid &= (
            np.isfinite(footprint_pixels[0])
            & np.isfinite(footprint_pixels[1])
            & (footprint_pixels[0] >= 20)
            & (footprint_pixels[1] >= 20)
            & (footprint_pixels[0] < exposure.image.shape[1] - 20)
            & (footprint_pixels[1] < exposure.image.shape[0] - 20)
        )
        if (
            x0 < 20
            or y0 < 20
            or x1 > exposure.image.shape[1] - 20
            or y1 > exposure.image.shape[0] - 20
        ):
            if side == min(roi_side, height, width) and min(height, width) < roi_side:
                x0, y0, x1, y1 = 0, 0, exposure.image.shape[1], exposure.image.shape[0]
            else:
                raise FitsError("common_roi_edge_margin_failed")
        sl = (slice(y0, y1), slice(x0, x1))
        wcs = exposure.wcs.slice(sl, numpy_order=True)
        derived.append(replace(exposure, image=exposure.image[sl], mask=exposure.mask[sl], wcs=wcs))
        transforms.append(
            {
                "exposure_id": exposure.exposure_id,
                "x0": x0,
                "y0": y0,
                "width": x1 - x0,
                "height": y1 - y0,
                "source_shape_yx": list(exposure.image.shape),
                "translated_crpix": list(map(float, wcs.wcs.crpix)),
            }
        )
    area_fraction = min(x["width"] * x["height"] / (roi_side * roi_side) for x in transforms)
    overlap_fraction = float(common_valid.mean())
    if side == roi_side and (area_fraction < 0.70 or overlap_fraction < 0.70):
        raise FitsError("common_roi_overlap_below_70_percent")
    if transforms:
        for transform in transforms:
            transform["common_sky_overlap_fraction"] = overlap_fraction
    return derived, transforms


def _registration(
    anchor: list[Detection], others: list[list[Detection]], roi_shape: tuple[int, int]
) -> tuple[float, list[dict]]:
    from scipy.spatial import cKDTree

    reference = [d for d in anchor if d.eligible and d.snr >= 20]
    if len(reference) < 20:
        raise FitsError("registration_requires_20_anchor_stars")
    records = []
    scatters = []
    ref_xy = np.array([[d.ra_deg, d.dec_deg] for d in reference])
    ref_unit = _sky_unit(ref_xy)
    for frame_index, detections in enumerate(others, start=1):
        targets = [d for d in detections if d.eligible and d.snr >= 20]
        if len(targets) < 20:
            raise FitsError("registration_requires_20_frame_stars")
        target_xy = np.array([[d.ra_deg, d.dec_deg] for d in targets])
        target_unit = _sky_unit(target_xy)
        ref_tree, target_tree = cKDTree(ref_unit), cKDTree(target_unit)
        d1, i1 = target_tree.query(ref_unit, k=1, distance_upper_bound=2 * np.deg2rad(1 / 3600))
        _, i2 = ref_tree.query(target_unit, k=1, distance_upper_bound=2 * np.deg2rad(1 / 3600))
        pairs = [
            (i, j)
            for i, (dist, j) in enumerate(zip(d1, i1, strict=True))
            if np.isfinite(dist) and j < len(targets) and i2[j] == i
        ]
        if len(pairs) < 20:
            raise FitsError("registration_has_fewer_than_20_mutual_matches")
        offsets = np.array([_offset_arcsec(reference[i], targets[j]) for i, j in pairs])
        median = np.median(offsets, axis=0)
        residual = offsets - median
        axis_mad = 1.4826 * np.median(np.abs(residual), axis=0)
        scatter = float(np.hypot(*axis_mad))
        bulk = float(np.linalg.norm(median))
        if bulk > 0.5 or max(axis_mad) > 0.5:
            raise FitsError("relative_registration_offset_or_scatter_exceeds_0.5_arcsec")
        # Ensure matches span the ROI rather than one crowded patch.
        quadrants = set()
        h, w = roi_shape
        for i, _ in pairs:
            d = reference[i]
            quadrants.add((int(d.x >= w / 2), int(d.y >= h / 2)))
        if len(quadrants) < 4:
            raise FitsError("registration_matches_not_well_spread")
        records.append(
            {
                "frame_index": frame_index,
                "matches": len(pairs),
                "median_offset_arcsec": median.tolist(),
                "axis_mad_arcsec": axis_mad.tolist(),
                "quadrants": len(quadrants),
            }
        )
        scatters.append(scatter)
    return max(scatters, default=0.0), records


def _sky_unit(points: np.ndarray) -> np.ndarray:
    ra, dec = np.deg2rad(points[:, 0]), np.deg2rad(points[:, 1])
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def _offset_arcsec(a: Detection, b: Detection) -> np.ndarray:
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    first = SkyCoord(a.ra_deg, a.dec_deg, unit="deg")
    second = SkyCoord(b.ra_deg, b.dec_deg, unit="deg")
    east, north = first.spherical_offsets_to(second)
    return np.array([east.to_value(u.arcsec), north.to_value(u.arcsec)])


def detection_record(
    d: Detection, *, exposure_index: int, stationary_group: str | None = None
) -> dict:
    return {
        "detection_id": d.detection_id,
        "exposure_id": d.exposure_id,
        "exposure_index": exposure_index,
        "time_tai_mjd": d.time_tai_mjd,
        "ra_deg": d.ra_deg,
        "dec_deg": d.dec_deg,
        "pixel_xy_zero_based": [d.x, d.y],
        "covariance_east_north_arcsec2": [list(x) for x in d.covariance_arcsec2],
        "covariance_pixel_xy": [list(x) for x in d.centroid_covariance_pixel],
        "base_covariance_pixel_xy": [list(x) for x in d.base_centroid_covariance_pixel],
        "covariance_global_scale": d.covariance_scale,
        "covariance_snr_inflation": d.covariance_snr_inflation,
        "measured_moment_pixel2": [list(x) for x in d.measured_moment_pixel2],
        "flux_image_units": d.flux,
        "flux_error_image_units": d.flux_error,
        "snr": d.snr,
        "fwhm_px": d.fwhm,
        "axis_ratio": d.axis_ratio,
        "sep_flags": d.flags,
        # JSON has no representation for NaN/inf. SEP can report those for a
        # moment-error estimate even when the measured moments and positional
        # covariance remain valid; preserve the unavailable estimate as null.
        "sep_second_moment_errors": [
            float(value) if math.isfinite(float(value)) else None
            for value in d.second_moment_errors
        ],
        "aperture_mask_fraction": d.aperture_mask_fraction,
        "eligible": d.eligible,
        "quality_reasons": list(d.quality_reasons),
        "stationary_group_id": stationary_group,
        "exposure_seconds": d.exposure_seconds,
        "time_source": d.time_source,
    }


def tracklet_record(tracklet, detections: list[Detection] | None = None) -> dict:
    def native(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (tuple, list)):
            return [native(item) for item in value]
        return value

    parameter_covariance = np.asarray(tracklet.parameter_covariance, dtype=float)
    scale = np.sqrt(np.diag(parameter_covariance))
    parameter_correlation = parameter_covariance / np.outer(scale, scale)
    tau_minutes = (
        np.asarray(tracklet.member_times_tai_mjd, dtype=float) - tracklet.epoch_tai_mjd
    ) * 1440.0
    predictions = np.column_stack(
        (
            tracklet.position_arcsec[0] + tracklet.velocity_arcsec_min[0] * tau_minutes,
            tracklet.position_arcsec[1] + tracklet.velocity_arcsec_min[1] * tau_minutes,
        )
    )
    members = {d.detection_id: d for d in (detections or [])}
    durations = [
        float(members[x].exposure_seconds) if x in members else None for x in tracklet.member_ids
    ]
    timing_sources = [
        {"exposure_id": members[x].exposure_id, "source": members[x].time_source}
        for x in tracklet.member_ids
        if x in members
    ]
    speed = float(tracklet.speed_arcsec_min)
    trail = [speed * value / 60.0 if value is not None else None for value in durations]
    from scipy.stats import chi2

    return {
        "tracklet_id": canonical_sha256(list(tracklet.member_ids)),
        "member_detection_ids": list(tracklet.member_ids),
        "member_times_tai_mjd": native(tracklet.member_times_tai_mjd),
        "member_sky_coordinates_icrs_deg": native(tracklet.member_sky_coordinates_deg),
        "epoch_tai_mjd": native(tracklet.epoch_tai_mjd),
        "plane_origin_icrs_deg": native([tracklet.origin_ra_deg, tracklet.origin_dec_deg]),
        "position_arcsec": native(tracklet.position_arcsec),
        "velocity_east_north_arcsec_min": native(tracklet.velocity_arcsec_min),
        "parameter_covariance": native(tracklet.parameter_covariance),
        "parameter_correlation": native(parameter_correlation),
        "predicted_position_arcsec": native(predictions),
        "residuals_east_north_arcsec": native(tracklet.residuals_arcsec),
        "residual_magnitude_arcsec": native(
            np.linalg.norm(np.asarray(tracklet.residuals_arcsec), axis=1)
        ),
        "chi2": native(tracklet.chi2),
        "chi2_survival_diagnostic": float(chi2.sf(tracklet.chi2, tracklet.dof)),
        "dof": tracklet.dof,
        "reduced_chi2": native(tracklet.reduced_chi2),
        "speed_arcsec_min": native(tracklet.speed_arcsec_min),
        "position_angle_deg_east_of_north": native(tracklet.pa_deg_east_of_north),
        "speed_snr": native(tracklet.speed_snr),
        "flags": list(tracklet.flags),
        "conflict_group": tracklet.conflict_group,
        "rank": tracklet.rank,
        "member_exposure_seconds": durations,
        "exposure_duration_trail_arcsec": trail,
        "timing_source_flags": timing_sources,
    }


def run_detect_link(
    root: Path,
    run_id: str,
    config: Phase02Config,
    observations_path: Path,
) -> dict:
    root = root.resolve()
    obs_path = (root / observations_path).resolve()
    obs_path.relative_to(root)
    observation_set = _observation_value(obs_path, root)
    started = time.monotonic()
    prepared: list[PreparedExposure] = []
    for entry in observation_set["exposures"]:
        science = (root / entry["science"]["path"]).resolve()
        science.relative_to(root)
        mask_path = (root / entry["mask"]["path"]).resolve()
        mask_path.relative_to(root)
        if sha256_file(science) != (
            entry["science"]["sha256"],
            entry["science"]["size_bytes"],
        ) or sha256_file(mask_path) != (entry["mask"]["sha256"], entry["mask"]["size_bytes"]):
            raise FitsError("observation_product_integrity_failure")
        item = prepare_exposure(science, mask_path, entry["row"], exposure_id=entry["exposure_id"])
        prepared.append(item)
    if len(prepared) < config.values["linking"]["min_members"]:
        raise FitsError("fewer_than_four_valid_exposures")
    prepared, roi_transforms = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))
    background_evidence = []
    background_maps = []

    def extract_all(scatter: float):
        detections_by_frame = []
        background_evidence.clear()
        background_maps.clear()
        for exposure in prepared:
            evidence = {}
            maps = {}
            detections_by_frame.append(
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
                    background_evidence=evidence,
                    background_maps=maps,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                )
            )
            background_evidence.append(evidence)
            background_maps.append(maps)
        return detections_by_frame

    all_detections = extract_all(0.2)
    reg_scatter, registration = _registration(
        all_detections[0], all_detections[1:], prepared[0].image.shape
    )
    if reg_scatter > 0.2:
        all_detections = extract_all(reg_scatter)
    detections = [d for frame in all_detections for d in frame]
    stationary_ids, stationary_groups, ambiguous_stationary = suppress_stationary(
        [d for d in detections if d.eligible]
    )
    stationary_records = [
        {"group_id": f"stationary-{i:04d}", **record} for i, record in enumerate(stationary_groups)
    ]
    link_input = [
        replace(
            d,
            eligible=False,
            quality_reasons=tuple(sorted({*d.quality_reasons, "stationary_source"})),
        )
        if d.detection_id in stationary_ids
        else d
        for d in detections
    ]
    run_dir = config.path_values["runs"] / "phase02" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    inputs = [_file_artifact(obs_path, root, kind="observation_set", media_type="application/json")]
    identity = source_identity(root)
    config_artifact = _file_artifact(
        config.source_path, root, kind="config", media_type="application/toml"
    )

    def table_base(schema_name: str, parents: list[dict]) -> dict:
        return {
            "schema_name": schema_name,
            "schema_version": 1,
            "created_at_utc": _utcnow(),
            "status": "success",
            "parents": parents,
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": identity["git_head"],
            "code_dirty": identity["git_dirty"],
            "source_inventory": identity["source_inventory"],
            "config_sha256": config.normalized_sha256,
            "original_config": config_artifact,
        }

    preparation = {
        "schema_name": "phase02_preparation",
        "schema_version": 1,
        "observation_set_sha256": inputs[0]["sha256"],
        "roi_transforms": roi_transforms,
        "exposures": [
            {
                "exposure_id": x.exposure_id,
                "science_sha256": x.science_sha256,
                "mask_sha256": x.mask_sha256,
                "start_utc": x.start_utc,
                "start_tai_mjd": x.start_tai_mjd,
                "midpoint_tai_mjd": x.midpoint_tai_mjd,
                "exposure_seconds": x.exposure_seconds,
                "seeing_fwhm_px": x.seeing_fwhm_px,
                "mask_evidence": x.mask_evidence,
                "quality": x.quality,
                "inspection": x.inspection,
                "background_evidence": background_evidence[i],
            }
            for i, x in enumerate(prepared)
        ],
        "registration": registration,
        "registration_scatter_arcsec": reg_scatter,
    }
    candidates = seal_record(
        table_base("candidate_table", [{"role": "observation_set", "sha256": inputs[0]["sha256"]}])
        | {
            "observation_set_sha256": inputs[0]["sha256"],
            "detections": [
                detection_record(
                    d,
                    exposure_index=next(
                        i for i, e in enumerate(prepared) if e.exposure_id == d.exposure_id
                    ),
                    stationary_group=next(
                        (
                            g["group_id"]
                            for g in stationary_records
                            if d.detection_id in g["member_ids"]
                        ),
                        None,
                    ),
                )
                for d in detections
            ],
            "stationary_groups": stationary_records,
            "ambiguous_stationary_matches": ambiguous_stationary,
            "stationary_detection_ids": sorted(stationary_ids),
            "extraction_counts": {
                "total": len(detections),
                "eligible": sum(d.eligible for d in detections),
                "stationary": len(stationary_ids),
                "suppressed_for_linking": len(stationary_ids),
            },
            "registration": registration,
        }
    )
    atomic_json(run_dir / "preparation.json", preparation)
    background_names = []
    for index, maps in enumerate(background_maps):
        name = f"background-{index:02d}.npz"
        np.savez_compressed(run_dir / name, **maps)
        background_names.append(name)
    atomic_json(run_dir / "candidates.json", candidates)
    candidate_table_sha256 = sha256_file(run_dir / "candidates.json")[0]
    # Persist measured detections and stationary suppression before linking. A
    # bounded linker capacity failure must retain those valid upstream results
    # as safe partial evidence instead of losing the entire observation pass.
    try:
        link_result = bounded_link_result(
            link_input,
            min_speed=config.values["linking"]["min_speed_arcsec_min"],
            max_speed=config.values["linking"]["max_speed_arcsec_min"],
            max_chi2_reduced=config.values["linking"]["max_reduced_chi2"],
            max_hypotheses=config.values["limits"]["active_hypotheses"],
            max_seed_pairs=config.values["limits"]["seed_pairs"],
            max_final_hypotheses=config.values["limits"]["final_hypotheses"],
            deadline_seconds=config.values["limits"]["linker_seconds"],
        )
    except CapacityError as error:
        # Preserve search accounting even when a hard guard prevents a complete
        # link result. This is diagnostic evidence, never a partial success.
        atomic_json(
            run_dir / "linker-capacity-failure.json",
            {
                "schema_name": "linker_capacity_failure",
                "schema_version": 1,
                "error": str(error),
                "diagnostics": getattr(error, "diagnostics", {}),
                "limits": config.values["limits"],
                "observation_set_sha256": inputs[0]["sha256"],
                "candidate_table_sha256": candidate_table_sha256,
                "code_head": identity["git_head"],
            },
        )
        raise
    links = seal_record(
        table_base(
            "tracklet_table", [{"role": "candidate_table", "sha256": candidate_table_sha256}]
        )
        | {
            "candidate_table_sha256": candidate_table_sha256,
            "tracklets": [tracklet_record(x, detections) for x in link_result.tracklets],
            "discarded_subsets": list(link_result.discarded_subsets),
            "counts": {
                "duplicate_candidates": link_result.duplicate_member_sets,
                "seed_pairs": link_result.seed_pairs,
                "raw_candidate_pairs": link_result.raw_candidate_pairs,
                "exact_admissible_seed_pairs": link_result.exact_admissible_seed_pairs,
                "root_impossible_seeds": link_result.root_impossible_seeds,
                "root_viable_seeds": link_result.root_viable_seeds,
                "active_hypotheses": link_result.active_hypotheses,
                "visited_hypothesis_nodes": link_result.visited_hypothesis_nodes,
                "final_hypotheses": link_result.final_hypotheses,
                "conflict_groups": link_result.conflict_groups,
                "linker_elapsed_seconds": link_result.linker_elapsed_seconds,
                "peak_rss_bytes": link_result.peak_rss_bytes,
            },
        }
    )
    atomic_json(run_dir / "tracklets.json", links)
    outputs = [
        _file_artifact(
            run_dir / name, root, kind=name.removesuffix(".json"), media_type="application/json"
        )
        for name in ("preparation.json", "candidates.json", "tracklets.json")
    ]
    outputs.extend(
        _file_artifact(
            run_dir / name, root, kind="background_rms_maps", media_type="application/x-npz"
        )
        for name in background_names
    )
    run_record = {
        "schema_name": "motion_run",
        "schema_version": 1,
        "created_at_utc": _utcnow(),
        "status": "success",
        "parents": [{"role": "observation_set", "sha256": inputs[0]["sha256"]}],
        "plan_id": "phase-02",
        "plan_sha256": config.values["plan"]["sha256"],
        "code_head": identity["git_head"],
        "code_dirty": identity["git_dirty"],
        "source_inventory": identity["source_inventory"],
        "config_sha256": config.normalized_sha256,
        "original_config": config_artifact,
        "command": "detect-link",
        "environment": environment_identity(root),
        "inputs": inputs,
        "outputs": outputs,
        "error": None,
    }
    run_record = seal_record(run_record)
    atomic_json(run_dir / "manifest.json", run_record)
    return {
        "run_path": run_dir.relative_to(root).as_posix(),
        "manifest": run_record,
        "exposure_count": len(prepared),
        "candidate_count": len(detections),
        "eligible_candidate_count": sum(d.eligible for d in detections),
        "stationary_count": len(stationary_ids),
        "tracklet_count": len(link_result.tracklets),
        "ambiguous_tracklet_count": sum(
            t.conflict_group is not None for t in link_result.tracklets
        ),
        "link_counts": links["counts"],
        "elapsed_seconds": time.monotonic() - started,
    }


def replay_motion_run(root: Path, manifest_path: Path) -> dict:
    root = root.resolve()
    path = manifest_path.resolve()
    path.relative_to(root)
    try:
        manifest = validate_record(json.loads(path.read_text("utf-8")), require_success=True)
        if manifest["schema_name"] != "motion_run":
            raise ValueError("not a motion run manifest")
        for artifact in (*manifest["inputs"], *manifest["outputs"], manifest["original_config"]):
            target = (root / artifact["path"]).resolve()
            target.relative_to(root)
            if sha256_file(target) != (artifact["sha256"], artifact["size_bytes"]):
                raise ValueError("artifact hash or size mismatch")
        if manifest["command"] == "acquire":
            return _replay_acquisition(root, path, manifest)
        observation = (root / manifest["inputs"][0]["path"]).resolve()
        config_path = (root / manifest["original_config"]["path"]).resolve()
        from indoria.experiments.config import load_phase02_config

        config = load_phase02_config(config_path, root)
        import uuid

        replay_id = f"replay-{uuid.uuid4().hex[:16]}"
        rebuilt = run_detect_link(root, replay_id, config, observation.relative_to(root))
        original_tracks = json.loads((path.parent / "tracklets.json").read_text())
        rebuilt_tracks = json.loads((root / rebuilt["run_path"] / "tracklets.json").read_text())
        original_preparation = json.loads((path.parent / "preparation.json").read_text())
        rebuilt_preparation = json.loads(
            (root / rebuilt["run_path"] / "preparation.json").read_text()
        )
        if original_preparation != rebuilt_preparation:
            raise ValueError("replay preparation, WCS, mask, or background evidence differs")
        import hashlib

        map_artifacts = sorted(
            (x for x in manifest["outputs"] if x["kind"] == "background_rms_maps"),
            key=lambda x: x["path"],
        )
        if len(map_artifacts) != len(original_preparation["exposures"]):
            raise ValueError("background/RMS map outputs are incomplete")
        for artifact, exposure in zip(
            map_artifacts, original_preparation["exposures"], strict=True
        ):
            with np.load(root / artifact["path"], allow_pickle=False) as maps:
                for name, evidence_key in (
                    ("background", "background_map_sha256"),
                    ("rms", "rms_map_sha256"),
                ):
                    array = np.ascontiguousarray(maps[name], dtype=np.float32)
                    if (
                        hashlib.sha256(array.tobytes()).hexdigest()
                        != exposure["background_evidence"][evidence_key]
                    ):
                        raise ValueError(
                            "background/RMS map content does not match preparation evidence"
                        )
        if original_tracks["tracklets"] != rebuilt_tracks["tracklets"]:
            raise ValueError("replay tracklet membership or values differ")
        scientific_count_keys = set(original_tracks["counts"]) | set(rebuilt_tracks["counts"])
        scientific_count_keys -= {
            "seed_pairs",
            "raw_candidate_pairs",
            "exact_admissible_seed_pairs",
            "root_impossible_seeds",
            "root_viable_seeds",
            "active_hypotheses",
            "visited_hypothesis_nodes",
            "linker_elapsed_seconds",
            "peak_rss_bytes",
        }
        if any(
            original_tracks["counts"].get(key) != rebuilt_tracks["counts"].get(key)
            for key in scientific_count_keys
        ):
            raise ValueError("replay association counts differ")
        original_candidates = json.loads((path.parent / "candidates.json").read_text())
        rebuilt_candidates = json.loads(
            (root / rebuilt["run_path"] / "candidates.json").read_text()
        )
        for candidate_table in (original_candidates, rebuilt_candidates):
            tracklet_table = (
                original_tracks if candidate_table is original_candidates else rebuilt_tracks
            )
            detection_by_id = {d["detection_id"]: d for d in candidate_table["detections"]}
            stationary_ids = set(candidate_table["stationary_detection_ids"])
            for tracklet in tracklet_table["tracklets"]:
                if set(tracklet["member_detection_ids"]) - detection_by_id.keys():
                    raise ValueError("tracklet member does not resolve to candidate detection")
                member_records = [detection_by_id[x] for x in tracklet["member_detection_ids"]]
                if len({x["exposure_id"] for x in member_records}) != len(member_records) or any(
                    not x["eligible"] or x["detection_id"] in stationary_ids for x in member_records
                ):
                    raise ValueError("tracklet contains ineligible or stationary member")
                if [x["time_tai_mjd"] for x in member_records] != tracklet["member_times_tai_mjd"]:
                    raise ValueError("tracklet member times do not match candidate table")
        # Code identity is retained and reported separately. A relocated data
        # workspace commonly has no .git tree or source checkout, but that must
        # not make byte-identical scientific outputs unreplayable.
        provenance_only = {
            "record_id",
            "created_at_utc",
            "code_head",
            "code_dirty",
            "source_inventory",
        }
        comparable_original = {
            k: v for k, v in original_candidates.items() if k not in provenance_only
        }
        comparable_rebuilt = {
            k: v for k, v in rebuilt_candidates.items() if k not in provenance_only
        }
        if comparable_original != comparable_rebuilt:
            raise ValueError("replay candidate or stationary-suppression outputs differ")
        current_environment = environment_identity(root)
        current_source = source_identity(root)
        difference = {
            key: {
                "recorded": manifest["environment"].get(key),
                "current": current_environment.get(key),
            }
            for key in set(manifest["environment"]) | set(current_environment)
            if manifest["environment"].get(key) != current_environment.get(key)
        }
        return {
            "status": "success",
            "replay_run": rebuilt["run_path"],
            "source_run": path.parent.relative_to(root).as_posix(),
            "environment": current_environment,
            "environment_differences": difference,
            "source_identity_differences": {
                "recorded_code_head": manifest["code_head"],
                "current_code_head": current_source["git_head"],
                "recorded_git_dirty": manifest["code_dirty"],
                "current_git_dirty": current_source["git_dirty"],
                "source_inventory_matches": manifest["source_inventory"]
                == current_source["source_inventory"],
                "recorded_inventory_file_count": len(manifest["source_inventory"]),
                "current_inventory_file_count": len(current_source["source_inventory"]),
            },
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ReplayError("motion_manifest_invalid_or_replay_mismatch") from error


def _replay_acquisition(root: Path, manifest_path: Path, manifest: dict) -> dict:
    """Verify a fetched observation set and its preparation without archive access."""
    from indoria.archive.observation_sets import _validate_window

    outputs = {artifact["kind"]: artifact for artifact in manifest["outputs"]}
    required = {"census_evidence", "candidate_window_evidence", "observation_set"}
    if not required <= outputs.keys():
        raise ValueError("successful acquisition manifest outputs are incomplete")

    observation_artifact = outputs["observation_set"]
    observation_path = (root / observation_artifact["path"]).resolve()
    observation_path.relative_to(root)
    observation = _observation_value(observation_path, root)
    selection = observation["temporal_selection"]
    if (
        observation["plan_id"] != manifest["plan_id"]
        or observation["plan_sha256"] != manifest["plan_sha256"]
    ):
        raise ValueError("acquisition and observation-set plan identities differ")
    if observation["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("acquisition and observation-set configuration identities differ")

    census_artifact = outputs["census_evidence"]
    census_path = (root / census_artifact["path"]).resolve()
    census_path.relative_to(root)
    census = json.loads(census_path.read_text("utf-8"))
    if (
        census.get("status") != "success"
        or census.get("metadata_query_count") != 0
        or census.get("source_census_sha256") != selection["source_census_sha256"]
        or census.get("selected", {}).get("record_id") != observation["record_id"]
        or census.get("selected", {}).get("path") != observation_artifact["path"]
    ):
        raise ValueError("acquisition census does not identify the selected observation set")
    source_census_path = (root / selection["source_census_path"]).resolve()
    source_census_path.relative_to(root)
    if sha256_file(source_census_path)[0] != selection["source_census_sha256"]:
        raise ValueError("retained metadata census hash mismatch")

    attempts_artifact = outputs["candidate_window_evidence"]
    attempts_path = (root / attempts_artifact["path"]).resolve()
    attempts_path.relative_to(root)
    attempts_reference = census.get("candidate_attempts_artifact", {})
    if (
        attempts_reference.get("path") != attempts_artifact["path"]
        or attempts_reference.get("sha256") != attempts_artifact["sha256"]
        or attempts_reference.get("size_bytes") != attempts_artifact["size_bytes"]
    ):
        raise ValueError("census candidate-attempt artifact linkage is invalid")
    accepted = []
    with attempts_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("accepted") is True:
                accepted.append(item)
    selected_from_attempts = (
        [[str(value) for value in identity] for identity in accepted[0]["selected_identities"]]
        if len(accepted) == 1
        else None
    )
    if (
        len(accepted) != 1
        or accepted[0].get("candidate_index") != selection["candidate_index"]
        or selected_from_attempts != selection["selected_identities"]
        or accepted[0].get("skipped_intervening") != selection["skipped_intervening"]
    ):
        raise ValueError("candidate-window evidence does not match frozen selection")

    config_path = (root / manifest["original_config"]["path"]).resolve()
    config_path.relative_to(root)
    from indoria.experiments.config import load_phase02_config

    config = load_phase02_config(config_path, root)
    if config.normalized_sha256 != manifest["config_sha256"]:
        raise ValueError("acquisition normalized configuration hash mismatch")

    prepared = []
    for entry in observation["exposures"]:
        products = []
        for kind in ("science", "mask"):
            artifact = entry[kind]
            product_path = (root / artifact["path"]).resolve()
            product_path.relative_to(root)
            if sha256_file(product_path) != (artifact["sha256"], artifact["size_bytes"]):
                raise ValueError(f"{kind} product integrity mismatch")
            products.append(product_path)
        item = prepare_exposure(
            products[0], products[1], entry["row"], exposure_id=entry["exposure_id"]
        )
        if (
            item.science_sha256 != entry["science"]["sha256"]
            or item.mask_sha256 != entry["mask"]["sha256"]
            or item.inspection != entry["inspection"]
            or item.mask_evidence != entry["mask_evidence"]
            or item.quality != entry["quality"]
            or item.start_utc != entry["start_utc"]
            or item.start_tai_mjd != entry["start_tai_mjd"]
            or item.midpoint_tai_mjd != entry["midpoint_tai_mjd"]
            or item.exposure_seconds != entry["exposure_seconds"]
            or item.seeing_fwhm_px != entry["seeing_fwhm_px"]
        ):
            raise ValueError("prepared exposure differs from frozen observation evidence")
        prepared.append(item)
    if _validate_window(prepared) != observation["set_quality"]:
        raise ValueError("replayed observation-window quality or registration differs")

    current_environment = environment_identity(root)
    current_source = source_identity(root)
    environment_differences = {
        key: {"recorded": manifest["environment"].get(key), "current": current_environment.get(key)}
        for key in set(manifest["environment"]) | set(current_environment)
        if manifest["environment"].get(key) != current_environment.get(key)
    }
    return {
        "status": "success",
        "replay_kind": "acquisition",
        "source_run": manifest_path.parent.relative_to(root).as_posix(),
        "observation_set_record_id": observation["record_id"],
        "observation_set_sha256": observation_artifact["sha256"],
        "exposure_count": len(prepared),
        "metadata_query_count": census["metadata_query_count"],
        "environment": current_environment,
        "environment_differences": environment_differences,
        "source_identity_differences": {
            "recorded_code_head": manifest["code_head"],
            "current_code_head": current_source["git_head"],
            "recorded_git_dirty": manifest["code_dirty"],
            "current_git_dirty": current_source["git_dirty"],
            "source_inventory_matches": manifest["source_inventory"]
            == current_source["source_inventory"],
        },
    }
