from __future__ import annotations

import json
import math
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from indoria.phase06 import APPROVAL_COMMIT, PHASE05_CODE_PARENT, PLAN_COMMIT, PLAN_SHA256
from indoria.phase06.contracts import (
    ProvenanceError,
    SchemaError,
    safe_file,
    spherical_separation_arcsec,
    validate_member,
    verify_record_digest,
)
from indoria.phase06.loader import (
    ProductHeader,
    compare_member_to_product,
    load_product_header,
    verify_pair,
)
from indoria.provenance.hashing import sha256_file

PHASE05_ROOT = Path("reports/evidence/phase05")
PLAN_PATH = Path("plans/PHASE-06-PLAN.md")
APPROVAL_PATH = Path("records/PHASE-06-PLAN-APPROVAL.md")

PARENT_FILES = {
    "freeze_a": (
        PHASE05_ROOT / "product-acquisition-v1/freeze-a.json",
        "187f7bd965495592c35135cd7e03ae7d4d96d868c70ed1c159f2e60ed9345eef",
    ),
    "freeze_b": (
        PHASE05_ROOT / "blind-v1/freeze-b.json",
        "f89bf36c2a065502dc64d6d37c854aa683c874b37c5a2eb428e9a06ed82ba463",
    ),
    "scorer_freeze": (
        PHASE05_ROOT / "truth-v1/scorer-freeze.json",
        "d3080ba6ac014016dee1235d9335b19f68a85acfab90157a84cf840d6cb70d85",
    ),
    "execution_bundle": (
        PHASE05_ROOT / "truth-v1/final-score-execution-bundle.json",
        "59d8e77d25a536b4ec09aa1b05d6947227801e59d307f13d279bac5c9642ef91",
    ),
}

DATA_FILES = {
    "freeze_a": (
        Path("data/derived/phase05/product-acquisition-v1/freeze-a.json"),
        "187f7bd965495592c35135cd7e03ae7d4d96d868c70ed1c159f2e60ed9345eef",
    ),
    "freeze_b": (
        Path("data/derived/phase05/blind-v1-execution-v4/freeze-b.json"),
        "f89bf36c2a065502dc64d6d37c854aa683c874b37c5a2eb428e9a06ed82ba463",
    ),
    "truth_inventory": (
        Path("data/derived/phase05/truth-v1/truth-inventory.json"),
        "2da2fc6c1b1acd00e851af8cfab728b27a3250877e06d9dd5bc5a0c1dc7e041a",
    ),
}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProvenanceError("required JSON parent is unreadable") from error
    if not isinstance(value, dict):
        raise SchemaError("required JSON parent is not an object")
    return value


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        detail = (
            error.stderr[-500:].strip() if isinstance(error, subprocess.CalledProcessError) else ""
        )
        raise ProvenanceError(
            "canonical repository reference cannot be verified" + (f": {detail}" if detail else "")
        ) from error
    return result.stdout.strip()


def _verify_git_ancestor(repo: Path, ancestor: str, descendant: str) -> None:
    _git(repo, "cat-file", "-e", f"{ancestor}^{{commit}}")
    result = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
        capture_output=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise ProvenanceError("approved reference is not in the current repository history")


def verify_approved_refs(planning_root: Path, code_root: Path) -> dict[str, str]:
    plan_path = safe_file(planning_root, PLAN_PATH)
    approval_path = safe_file(planning_root, APPROVAL_PATH)
    if sha256_file(plan_path)[0] != PLAN_SHA256:
        raise ProvenanceError("approved Phase 06 plan digest changed")
    if _git(planning_root, "show", f"{PLAN_COMMIT}:{PLAN_PATH.as_posix()}") != plan_path.read_text(
        "utf-8"
    ).rstrip("\n"):
        raise ProvenanceError("working Phase 06 plan differs from its approved commit")
    approval_blob = _git(planning_root, "show", f"{APPROVAL_COMMIT}:{APPROVAL_PATH.as_posix()}")
    if approval_blob != approval_path.read_text("utf-8").rstrip("\n"):
        raise ProvenanceError("working approval record differs from its approved commit")
    if PLAN_COMMIT not in approval_blob or PLAN_SHA256 not in approval_blob:
        raise ProvenanceError("approval record does not bind the exact approved plan")

    planning_head = _git(planning_root, "rev-parse", "HEAD")
    code_head = _git(code_root, "rev-parse", "HEAD")
    _verify_git_ancestor(planning_root, PLAN_COMMIT, planning_head)
    _verify_git_ancestor(planning_root, APPROVAL_COMMIT, planning_head)
    _verify_git_ancestor(code_root, PHASE05_CODE_PARENT, code_head)
    scorer_commit = _git(planning_root, "rev-parse", "9f9212a45ea6702c52c00e63af14a6d8f14d0fdd")
    return {
        "plan_commit": PLAN_COMMIT,
        "plan_sha256": PLAN_SHA256,
        "approval_commit": APPROVAL_COMMIT,
        "planning_head": planning_head,
        "code_parent": PHASE05_CODE_PARENT,
        "code_head": code_head,
        "scorer_freeze_commit": scorer_commit,
    }


def _check_file(root: Path, rel: Path, expected: str) -> tuple[Path, dict[str, Any]]:
    path = safe_file(root, rel)
    digest, _ = sha256_file(path)
    if digest != expected:
        raise ProvenanceError(f"frozen parent digest mismatch: {rel.as_posix()}")
    return path, _read_json(path)


def _verify_planning_blob(planning_root: Path, relative: Path, path: Path) -> None:
    if _git(planning_root, "show", f"HEAD:{relative.as_posix()}") != path.read_text("utf-8").rstrip(
        "\n"
    ):
        raise ProvenanceError(f"planning evidence is not the committed file: {relative.as_posix()}")


def _verify_raw_responses(
    planning_root: Path, code_root: Path, handoff: dict[str, Any]
) -> dict[str, int]:
    truth_root = Path("data/derived/phase05/truth-v1")
    skybot = _read_json(safe_file(code_root, truth_root / "skybot-results.json"))
    horizons = _read_json(safe_file(code_root, truth_root / "horizons-results-progress.json"))
    skybot_commit_path = PHASE05_ROOT / "truth-v1/skybot-results-commitment.json"
    horizons_commit_path = PHASE05_ROOT / "truth-v1/horizons-response-corpus-commitment.json"
    skybot_commit_file = safe_file(planning_root, skybot_commit_path)
    horizons_commit_file = safe_file(planning_root, horizons_commit_path)
    _verify_planning_blob(planning_root, skybot_commit_path, skybot_commit_file)
    _verify_planning_blob(planning_root, horizons_commit_path, horizons_commit_file)
    skybot_commit = _read_json(skybot_commit_file)
    horizons_commit = _read_json(horizons_commit_file)
    skybot_commit_sha = verify_record_digest(skybot_commit)
    horizons_commit_sha = verify_record_digest(horizons_commit)
    skybot_record_sha = verify_record_digest(skybot)
    skybot_file_sha = sha256_file(safe_file(code_root, truth_root / "skybot-results.json"))[0]
    horizons_file_sha = sha256_file(
        safe_file(code_root, truth_root / "horizons-results-progress.json")
    )[0]
    if (
        skybot_commit.get("results_file_sha256") != skybot_file_sha
        or horizons_commit.get("results_progress_file_sha256") != horizons_file_sha
        or skybot_commit.get("freeze_a_file_sha256") != PARENT_FILES["freeze_a"][1]
        or skybot_commit.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or horizons_commit.get("freeze_a_file_sha256") != PARENT_FILES["freeze_a"][1]
        or horizons_commit.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or horizons_commit.get("skybot_results_sha256")
        != skybot_commit.get("skybot_results_sha256")
        or skybot_commit.get("skybot_results_sha256") != skybot_record_sha
    ):
        raise ProvenanceError(
            "SkyBoT/Horizons corpus commitments do not close to their exact parent files"
        )

    sky_rows = skybot.get("results", [])
    horizons_rows = horizons.get("results", [])
    horizons_manifest = horizons_commit.get("response_manifest", [])
    sky_manifest = skybot_commit.get("ordered_response_manifest", [])
    if not all(
        isinstance(rows, list)
        for rows in (sky_rows, horizons_rows, horizons_manifest, sky_manifest)
    ):
        raise SchemaError("raw-response manifest rows are not ordered lists")
    sky_by_window = {row.get("window_id"): row for row in sky_rows}
    horizons_by_identity = {
        (row.get("window_id"), int(row.get("object_number", -1))): row for row in horizons_rows
    }
    hmanifest_by_identity = {
        (row.get("window_id"), int(row.get("object_number", -1))): row for row in horizons_manifest
    }
    sky_commit_by_window = {row.get("window_id"): row for row in sky_manifest}
    if (
        len(sky_by_window) != len(sky_rows)
        or len(horizons_by_identity) != len(horizons_rows)
        or len(hmanifest_by_identity) != len(horizons_manifest)
        or len(sky_commit_by_window) != len(sky_manifest)
    ):
        raise ProvenanceError("raw-response results or commitment manifests repeat identities")
    response_count = 0
    response_bytes = 0
    request_count = 0
    branch_windows = 0
    for entry in handoff.get("entries", []):
        if entry.get("association_status") not in {"unmatched", "truth_unavailable"}:
            continue
        branch_windows += 1
        window_id = entry.get("window_id")
        coverage = entry.get("catalog_coverage")
        if not isinstance(coverage, dict):
            raise SchemaError("branch catalog coverage manifest is absent")
        sky_row = sky_by_window.get(window_id)
        sky_commit_row = sky_commit_by_window.get(window_id)
        sky_artifact = sky_row.get("response_artifact") if isinstance(sky_row, dict) else None
        if (
            not isinstance(sky_artifact, dict)
            or sky_row.get("status") != "complete"
            or sky_artifact.get("sha256") != coverage.get("skybot_response_sha256")
            or sky_artifact.get("request_sha256") != coverage.get("skybot_request_sha256")
            or sky_commit_row is None
            or sky_commit_row.get("response_sha256") != sky_artifact.get("sha256")
            or sky_commit_row.get("request_sha256") != sky_artifact.get("request_sha256")
        ):
            raise ProvenanceError("SkyBoT raw response manifest does not close to the handoff")
        sky_path = safe_file(code_root, str(sky_artifact.get("path", "")))
        sky_sha, sky_size = sha256_file(sky_path)
        if sky_sha != sky_artifact["sha256"] or sky_size != int(sky_artifact["size_bytes"]):
            raise ProvenanceError("SkyBoT retained response bytes fail their manifest")
        response_count += 1
        response_bytes += sky_size

        expected_horizons = coverage.get("horizons_requests")
        if not isinstance(expected_horizons, list):
            raise SchemaError("Horizons response roster is malformed")
        if (
            len(expected_horizons) != int(coverage.get("horizons_requests_completed", -1))
            or len(expected_horizons) != int(coverage.get("horizons_requests_planned", -2))
            or int(coverage.get("horizons_requests_failed", -1)) != 0
        ):
            raise ProvenanceError("Horizons request and completion denominators disagree")
        request_count += len(expected_horizons)
        for item in expected_horizons:
            identity = (window_id, int(item.get("object_number", -1)))
            row = horizons_by_identity.get(identity)
            manifest_row = hmanifest_by_identity.get(identity)
            artifact = row.get("response_artifact") if isinstance(row, dict) else None
            if (
                row is None
                or row.get("status") != "complete"
                or not isinstance(artifact, dict)
                or artifact.get("sha256") != item.get("response_sha256")
                or artifact.get("request_sha256") != item.get("request_sha256")
                or manifest_row is None
                or manifest_row.get("response_sha256") != item.get("response_sha256")
                or manifest_row.get("request_sha256") != item.get("request_sha256")
                or manifest_row.get("status") != "complete"
            ):
                raise ProvenanceError(
                    "Horizons raw response manifest does not close to the handoff"
                )
            path = safe_file(code_root, str(artifact.get("path", "")))
            digest, size = sha256_file(path)
            if digest != artifact["sha256"] or size != int(artifact["size_bytes"]):
                raise ProvenanceError("Horizons retained response bytes fail their manifest")
            if int(manifest_row.get("response_size_bytes", -1)) != size:
                raise ProvenanceError(
                    "Horizons response byte count differs from the committed manifest"
                )
            response_count += 1
            response_bytes += size

        overflow = coverage.get("overflow_objects")
        if not isinstance(overflow, list) or len(overflow) != (
            49 if entry["association_status"] == "truth_unavailable" else 0
        ):
            raise ProvenanceError("coverage overflow denominator differs from the accepted handoff")
        if entry["association_status"] == "truth_unavailable":
            if (
                len(expected_horizons) != 20
                or len(overflow) != 49
                or coverage.get("coverage_complete_for_frozen_service_contract") is not False
            ):
                raise ProvenanceError("truth-unavailable overflow scope is not preserved")
        elif (
            len(expected_horizons) != 3
            or coverage.get("coverage_complete_for_frozen_service_contract") is not True
        ):
            raise ProvenanceError("unmatched scoped coverage is not complete as recorded")

    if branch_windows != 2 or request_count != 23 or response_count != 25:
        raise ProvenanceError("Phase 06 branch raw-response manifest counts are incomplete")
    return {
        "branch_windows": branch_windows,
        "horizons_responses": request_count,
        "skybot_responses": branch_windows,
        "response_bodies_verified": response_count,
        "response_bytes_verified": response_bytes,
        "skybot_commitment_record_sha256": skybot_commit_sha,
        "horizons_commitment_record_sha256": horizons_commit_sha,
        "skybot_results_file_sha256": skybot_file_sha,
        "skybot_results_record_sha256": skybot_record_sha,
        "horizons_results_file_sha256": horizons_file_sha,
    }


@dataclass(frozen=True)
class ResolvedTracklet:
    case_id: str
    window_id: str
    association_status: str
    tracklet_id: str
    members: tuple[dict[str, Any], ...]
    product_pairs: tuple[tuple[ProductHeader, ProductHeader], ...]


def _resolve_tracklets(
    code_root: Path, freeze_a: dict, freeze_b: dict, handoff: dict
) -> tuple[list[ResolvedTracklet], dict[str, int]]:
    case_rows = freeze_b.get("ordered_cases")
    window_rows = freeze_a.get("ordered_windows")
    if not isinstance(case_rows, list) or not isinstance(window_rows, list):
        raise SchemaError("frozen case/window rosters are malformed")
    cases = {row.get("case_id"): row for row in case_rows}
    windows = {row.get("window_id"): row for row in window_rows}
    if len(cases) != len(case_rows) or len(windows) != len(window_rows):
        raise ProvenanceError("Freeze A/B repeats a canonical case or window identity")
    resolved: list[ResolvedTracklet] = []
    member_count = 0
    product_pairs_count = 0
    target_statuses = {"unmatched", "truth_unavailable"}
    control_count = 0
    for entry in handoff.get("entries", []):
        status = entry.get("association_status")
        if status not in target_statuses | {"matched_known"}:
            continue
        is_control = status == "matched_known"
        control_count += int(is_control)
        case_id = entry.get("case_id")
        case = cases.get(case_id)
        window_id = entry.get("window_id")
        window = windows.get(window_id)
        if case is None or window is None or case.get("window_id") != window_id:
            raise ProvenanceError("handoff case/window does not resolve to Freeze B and Freeze A")

        artifacts = case.get("artifacts")
        if not isinstance(artifacts, list):
            raise SchemaError("Freeze B case artifact roster is malformed")
        for kind in ("tracklets", "candidates", "preparation"):
            if sum(item.get("kind") == kind for item in artifacts if isinstance(item, dict)) != 1:
                raise ProvenanceError(f"Freeze B case needs exactly one {kind} artifact")
        by_kind = {item.get("kind"): item for item in artifacts if isinstance(item, dict)}
        tracklet_artifact = by_kind.get("tracklets")
        candidate_artifact = by_kind.get("candidates")
        preparation_artifact = by_kind.get("preparation")
        if (
            not isinstance(tracklet_artifact, dict)
            or not isinstance(candidate_artifact, dict)
            or not isinstance(preparation_artifact, dict)
        ):
            raise ProvenanceError("frozen tracklet or detection table is unavailable")
        for artifact in (tracklet_artifact, candidate_artifact, preparation_artifact):
            path = safe_file(code_root, str(artifact.get("path", "")))
            digest, size = sha256_file(path)
            if digest != artifact.get("sha256") or size != int(artifact.get("size_bytes", -1)):
                raise ProvenanceError("Freeze B detection/tracklet artifact digest mismatch")

        tracklets = _read_json(safe_file(code_root, tracklet_artifact["path"])).get("tracklets")
        if not isinstance(tracklets, list):
            raise SchemaError("Freeze B tracklet table is malformed")
        if len({row.get("tracklet_id") for row in tracklets}) != len(tracklets):
            raise ProvenanceError("Freeze B tracklet table repeats identities")
        matching = [row for row in tracklets if row.get("tracklet_id") == entry.get("tracklet_id")]
        if len(matching) != 1:
            raise ProvenanceError("handoff tracklet does not resolve uniquely in Freeze B")
        tracklet = matching[0]
        ids = entry.get("member_detection_ids")
        members_raw = entry.get("members")
        frozen_ids = tracklet.get("member_detection_ids")
        if (
            not isinstance(ids, list)
            or not isinstance(members_raw, list)
            or len(ids) < 4
            or len(members_raw) != len(ids)
            or not isinstance(frozen_ids, list)
            or len(frozen_ids) != len(ids)
            or frozen_ids != ids
            or (status in target_statuses and len(ids) != 4)
        ):
            raise ProvenanceError("handoff member roster differs from the frozen tracklet")
        members = tuple(validate_member(row) for row in members_raw)
        candidate_doc = _read_json(safe_file(code_root, candidate_artifact["path"]))
        preparation_doc = _read_json(safe_file(code_root, preparation_artifact["path"]))
        detections = candidate_doc.get("detections")
        if not isinstance(detections, list):
            raise SchemaError("Freeze B detection table is malformed")
        detection_by_id = {row.get("detection_id"): row for row in detections}
        if len(detection_by_id) != len(detections):
            raise ProvenanceError("Freeze B detection table repeats detection identities")

        prep_exposures = window.get("preparation", {}).get("exposures")
        if not isinstance(prep_exposures, list):
            raise ProvenanceError("Freeze A per-exposure preparation provenance is absent")
        prep_by_id = {str(row.get("exposure_id")): row for row in prep_exposures}
        if len(prep_by_id) != len(prep_exposures):
            raise ProvenanceError("Freeze A preparation repeats an exposure identity")
        roi_transforms = preparation_doc.get("roi_transforms")
        if not isinstance(roi_transforms, list):
            raise ProvenanceError("Freeze B ROI-to-detector WCS transform roster is absent")
        roi_by_id = {str(row.get("exposure_id")): row for row in roi_transforms}
        if len(roi_by_id) != len(roi_transforms):
            raise ProvenanceError("Freeze B ROI-to-detector transform repeats an exposure")
        products_by_exposure: dict[str, dict[str, dict]] = {}
        for record in window.get("products", []):
            if not isinstance(record, dict):
                raise SchemaError("Freeze A product descriptor is malformed")
            exposure_id = str(record.get("exposure_id"))
            kind = str(record.get("product_kind"))
            if kind not in {"science", "mask"}:
                raise SchemaError("Freeze A product kind is invalid")
            pair = products_by_exposure.setdefault(exposure_id, {})
            if kind in pair:
                raise ProvenanceError("Freeze A repeats a product for an exposure")
            pair[kind] = record

        pairs: list[tuple[ProductHeader, ProductHeader]] = []
        seen_exposures: set[str] = set()
        for index, member in enumerate(members):
            detection = detection_by_id.get(member["detection_id"])
            if not isinstance(detection, dict):
                raise ProvenanceError("handoff member is missing from the frozen detection table")
            if (
                str(detection.get("exposure_id")) != member["exposure_id"]
                or abs(float(detection.get("time_tai_mjd")) - member["time_tai_mjd"]) * 86400 > 1e-6
                or spherical_separation_arcsec(
                    (float(detection.get("ra_deg")), float(detection.get("dec_deg"))),
                    tuple(member["position_icrs_deg"]),
                )
                > 1e-6
                or not np.allclose(
                    np.asarray(detection.get("covariance_east_north_arcsec2"), dtype=float),
                    np.asarray(member["covariance_east_north_arcsec2"], dtype=float),
                    rtol=0,
                    atol=1e-12,
                )
            ):
                raise ProvenanceError(
                    "handoff astrometry/covariance differs from the frozen detection"
                )
            tracklet_time = float(tracklet["member_times_tai_mjd"][index])
            tracklet_position = tuple(tracklet["member_sky_coordinates_icrs_deg"][index])
            if (
                abs(tracklet_time - member["time_tai_mjd"]) * 86400 > 1e-6
                or spherical_separation_arcsec(
                    tracklet_position, tuple(member["position_icrs_deg"])
                )
                > 1e-6
            ):
                raise ProvenanceError(
                    "handoff member differs from the Freeze B tracklet descriptor"
                )
            exposure_id = member["exposure_id"]
            if exposure_id in seen_exposures:
                raise ProvenanceError("tracklet reuses an exposure for multiple members")
            seen_exposures.add(exposure_id)
            pair_records = products_by_exposure.get(exposure_id)
            prep = prep_by_id.get(exposure_id)
            if pair_records is None or set(pair_records) != {"science", "mask"} or prep is None:
                raise ProvenanceError(
                    "member does not resolve to an exact Freeze A science/mask pair"
                )
            science = load_product_header(code_root, pair_records["science"])
            mask = load_product_header(code_root, pair_records["mask"])
            verify_pair(science, mask)
            for role, actual in (("science", science), ("mask", mask)):
                expected_sha = prep.get(f"{role}_sha256")
                if expected_sha != actual.sha256:
                    raise ProvenanceError(
                        "Freeze A preparation file digest differs from product record"
                    )
            if (
                abs(float(prep.get("midpoint_tai_mjd")) - science.midpoint_tai_mjd) * 86400 > 0.001
                or abs(float(prep.get("exposure_seconds")) - science.exposure_seconds) > 1e-9
            ):
                raise ProvenanceError(
                    "actual product clock differs from Freeze A preparation metadata"
                )
            inspection = prep.get("inspection", {}).get("selected_image", {})
            expected_header = inspection.get("header", {})
            expected_wcs = inspection.get("wcs", {})
            if tuple(inspection.get("shape", [])) != science.shape_yx:
                raise ProvenanceError("actual product dimensions differ from Freeze A metadata")
            for key in ("OBSJD", "OBSMJD", "EXPTIME", "FILTER", "CCDID", "QID"):
                if expected_header.get(key) != science.header_cards.get(key):
                    raise ProvenanceError(
                        "actual product header differs from Freeze A time/identity metadata"
                    )
            if expected_wcs and (
                tuple(expected_wcs.get("ctype", [])) != science.wcs_fingerprint[0]
                or tuple(expected_wcs.get("cunit", [])) != science.wcs_fingerprint[1]
                or not np.allclose(
                    expected_wcs.get("crpix", []), science.wcs_fingerprint[2], rtol=0, atol=1e-10
                )
                or not np.allclose(
                    expected_wcs.get("crval", []), science.wcs_fingerprint[3], rtol=0, atol=1e-10
                )
            ):
                raise ProvenanceError("actual product WCS differs from Freeze A metadata")
            product_match = compare_member_to_product(member, science)
            pixel = detection.get("pixel_xy_zero_based")
            roi = roi_by_id.get(exposure_id)
            if (
                not isinstance(pixel, list)
                or len(pixel) != 2
                or not isinstance(roi, dict)
                or list(roi.get("source_shape_yx", [])) != list(science.shape_yx)
                or int(roi.get("width", -1)) <= 0
                or int(roi.get("height", -1)) <= 0
                or not (0 <= float(pixel[0]) < int(roi["width"]))
                or not (0 <= float(pixel[1]) < int(roi["height"]))
                or math.dist(
                    [float(pixel[0]) + int(roi["x0"]), float(pixel[1]) + int(roi["y0"])],
                    product_match["member_pixel_zero_based"],
                )
                > 0.05
                or not np.allclose(
                    roi.get("translated_crpix", []),
                    [
                        science.wcs_fingerprint[2][0] - int(roi["x0"]),
                        science.wcs_fingerprint[2][1] - int(roi["y0"]),
                    ],
                    rtol=0,
                    atol=1e-10,
                )
            ):
                raise ProvenanceError(
                    "frozen member position and ROI transform do not resolve through product WCS"
                )
            pairs.append((science, mask))
            product_pairs_count += 1
            member_count += 1

        if len(pairs) != len(members) or (status in target_statuses and len(pairs) != 4):
            raise ProvenanceError("candidate member closure is incomplete")
        resolved.append(
            ResolvedTracklet(
                case_id=str(case_id),
                window_id=str(window_id),
                association_status=str(status),
                tracklet_id=str(entry["tracklet_id"]),
                members=members,
                product_pairs=tuple(pairs),
            )
        )
    if len([item for item in resolved if item.association_status in target_statuses]) != 2:
        raise ProvenanceError("Phase 06 candidate branch count differs from the accepted handoff")
    if control_count != 2:
        raise ProvenanceError("both fixed matched-known controls are required")
    return resolved, {
        "tracklets_resolved": len(resolved),
        "branch_tracklets": 2,
        "known_controls": control_count,
        "members_resolved": member_count,
        "science_mask_pairs_loaded": product_pairs_count,
    }


def _representative_quadrant_geometry(
    resolved: list[ResolvedTracklet],
) -> dict[str, Any]:
    products = {
        product.path: product
        for tracklet in resolved
        for pair in tracklet.product_pairs
        for product in pair
        if product.product_kind == "science"
    }
    shapes = sorted({tuple(product.shape_yx) for product in products.values()})
    pixel_scales = []
    widths = []
    heights = []
    for product in products.values():
        matrix = np.asarray(product.wcs.pixel_scale_matrix, dtype=float)
        pixel_scales.extend(np.linalg.svd(matrix, compute_uv=False) * 3600.0)
        height, width = product.shape_yx
        px = np.asarray([0.0, width - 1.0, width - 1.0, 0.0])
        py = np.asarray([0.0, 0.0, height - 1.0, height - 1.0])
        ra, dec = product.wcs.pixel_to_world_values(px, py)
        center = SkyCoord(
            ra=float(product.wcs.wcs.crval[0]) * u.deg,
            dec=float(product.wcs.wcs.crval[1]) * u.deg,
            frame="icrs",
        )
        corners = SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, frame="icrs")
        east, north = center.spherical_offsets_to(corners)
        widths.append(float(east.max().to_value(u.deg) - east.min().to_value(u.deg)))
        heights.append(float(north.max().to_value(u.deg) - north.min().to_value(u.deg)))
    if not products:
        raise ProvenanceError("no retained science products support quadrant geometry summary")
    return {
        "source": "header-only WCS from exact retained Phase 05 science products",
        "unique_science_products": len(products),
        "shapes_yx": [list(shape) for shape in shapes],
        "pixel_scale_arcsec_min_max": [float(min(pixel_scales)), float(max(pixel_scales))],
        "footprint_width_deg_min_max": [min(widths), max(widths)],
        "footprint_height_deg_min_max": [min(heights), max(heights)],
    }


def audit_phase05_parents(planning_root: Path, code_root: Path) -> dict[str, Any]:
    """Close the approved Phase 05 parent chain using metadata and headers only."""

    refs = verify_approved_refs(planning_root, code_root)
    planning_docs: dict[str, dict[str, Any]] = {}
    for name, (relative, expected) in PARENT_FILES.items():
        path, document = _check_file(planning_root, relative, expected)
        _verify_planning_blob(planning_root, relative, path)
        planning_docs[name] = document
        if "record_sha256" in document:
            verify_record_digest(document)
    data_docs: dict[str, dict[str, Any]] = {}
    for name, (relative, expected) in DATA_FILES.items():
        _, document = _check_file(code_root, relative, expected)
        data_docs[name] = document
        if "record_sha256" in document:
            verify_record_digest(document)

    freeze_a = data_docs["freeze_a"]
    freeze_b = data_docs["freeze_b"]
    handoff_path, handoff = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/phase06-unmatched-handoff.json",
        "b9c61212824ed2cb53fcd3efc7a1d88a4e46acac18fdbb97d8561edea0c83c48",
    )
    verify_record_digest(
        handoff, "3a30f67c12fe1ba43cf5d92a23d115373f9144438e5076944fa9b189bf75cc61"
    )
    _commitment_path, commitment = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/phase06-handoff-commitment.json",
        "525f60ac31489b0924ad030c13c17421c74604d1ba20c25346d01513a53e07f7",
    )
    verify_record_digest(
        commitment, "c86516b8f4ef3725d55b81be4a931f1c1d823d9d340a5e34a14444edee9179bd"
    )
    _replay_path, replay = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/score-replay-evidence-2026-11-12.json",
        "66705cb182997964c4ee1a3d2e45944146fc3bc4944b6935dc5baabb1b2212f6",
    )
    verify_record_digest(replay, "b688be2bc9ff4666b0f88bc2d1577fd17c5def308e8d9e5cc93f33e9fa46e316")
    sealed_score_path, sealed_score = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/sealed-score.json",
        "2bdb6fc1cafc233f49663d1a46cc19a7941469651f118f3c16a60a3132e01f22",
    )
    verify_record_digest(
        sealed_score, "4c718204767ffa176538654aff76597881fe04cfb96eb4d87e10b2087e388332"
    )
    score_commitment_path, score_commitment = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/sealed-score-commitment.json",
        "4001565fcb0c770b4182eb0c4bd141973ca4ce911dd07fdefef8a3f1b024cb71",
    )
    verify_record_digest(
        score_commitment,
        "cb1940ad8d3d3f3a05be2a1ed4792b9fb054d1dd1bdfef097c09ce50874d9359",
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/phase06-unmatched-handoff.json",
        handoff_path,
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/phase06-handoff-commitment.json",
        _commitment_path,
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/score-replay-evidence-2026-11-12.json",
        _replay_path,
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/sealed-score.json",
        sealed_score_path,
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/sealed-score-commitment.json",
        score_commitment_path,
    )

    inventory_commitment_path, inventory_commitment = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/truth-inventory-commitment.json",
        "48e7fb4923eb91f6a9999e9e6a1d427c90a8c8c8cf195f3116ebd2643553ed4a",
    )
    inventory_binding_path, inventory_binding = _check_file(
        planning_root,
        PHASE05_ROOT / "truth-v1/post-truth-inventory-correction-binding-v2.json",
        "d3a22b217bee89c52d0f5fa646e0fa1247ab14b6a8ab0986d410f00f467da946",
    )
    verify_record_digest(
        inventory_commitment,
        "3fe0f3f380222c276e948a601572dcbb4c8e52f8ffe67e7498396b7dbd8f0b58",
    )
    verify_record_digest(
        inventory_binding,
        "0dd309ddbefb0b48a62c7cccbd3d451f8d87da3bd1dbd3723d40692aaede9987",
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/truth-inventory-commitment.json",
        inventory_commitment_path,
    )
    _verify_planning_blob(
        planning_root,
        PHASE05_ROOT / "truth-v1/post-truth-inventory-correction-binding-v2.json",
        inventory_binding_path,
    )

    for name, (relative, expected) in DATA_FILES.items():
        code_file = code_root / relative
        plan_copy = planning_root / (
            PHASE05_ROOT / "product-acquisition-v1/freeze-a.json"
            if name == "freeze_a"
            else PHASE05_ROOT / "blind-v1/freeze-b.json"
            if name == "freeze_b"
            else Path("__no_planning_copy__")
        )
        if name != "truth_inventory" and sha256_file(plan_copy)[0] != expected:
            raise ProvenanceError("canonical planning parent file differs from code evidence")
        if sha256_file(code_file)[0] != expected:
            raise ProvenanceError("code evidence parent differs from its immutable digest")

    if (
        freeze_a.get("freeze_sha256")
        != "da59333be560a81fca7c429ebdb434b0d04ce6086e5280a1283b3c8def66ea04"
        or freeze_b.get("freeze_b_sha256")
        != "db936329ab8b3c4071c87f56836e3011dcccb96f3ae5d70aa458c97d2fbd92cb"
        or handoff.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or handoff.get("sealed_score_sha256")
        != "4c718204767ffa176538654aff76597881fe04cfb96eb4d87e10b2087e388332"
        or commitment.get("phase06_handoff_file_sha256") != sha256_file(handoff_path)[0]
        or commitment.get("phase06_handoff_sha256") != handoff["record_sha256"]
        or commitment.get("truth_inventory_sha256") != data_docs["truth_inventory"]["record_sha256"]
        or commitment.get("sealed_score_sha256") != sealed_score["record_sha256"]
        or commitment.get("scorer_freeze_file_sha256") != PARENT_FILES["scorer_freeze"][1]
        or commitment.get("freeze_a_file_sha256") != PARENT_FILES["freeze_a"][1]
        or commitment.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or score_commitment.get("sealed_score_file_sha256") != sha256_file(sealed_score_path)[0]
        or score_commitment.get("sealed_score_sha256") != sealed_score["record_sha256"]
        or score_commitment.get("scorer_freeze_file_sha256") != PARENT_FILES["scorer_freeze"][1]
        or score_commitment.get("freeze_a_file_sha256") != PARENT_FILES["freeze_a"][1]
        or score_commitment.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or score_commitment.get("truth_inventory_sha256")
        != data_docs["truth_inventory"]["record_sha256"]
        or sealed_score.get("freeze_a_file_sha256") != PARENT_FILES["freeze_a"][1]
        or sealed_score.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or sealed_score.get("truth_inventory_sha256")
        != data_docs["truth_inventory"]["record_sha256"]
        or replay.get("sealed_score_sha256") != sealed_score["record_sha256"]
        or replay.get("phase06_handoff_sha256") != handoff["record_sha256"]
    ):
        raise ProvenanceError("Phase 05 parent chain does not close across the handoff commitment")
    status_counts = Counter(row.get("association_status") for row in handoff.get("entries", []))
    if status_counts != Counter({"matched_known": 2, "unmatched": 1, "truth_unavailable": 1}):
        raise ProvenanceError("coverage-aware Phase 05 status counts changed")

    raw = _verify_raw_responses(planning_root, code_root, handoff)
    scorer_freeze = planning_docs["scorer_freeze"]
    scorer_freeze_path = safe_file(planning_root, PARENT_FILES["scorer_freeze"][0])
    if _git(
        planning_root,
        "show",
        f"{refs['scorer_freeze_commit']}:{PARENT_FILES['scorer_freeze'][0].as_posix()}",
    ) != scorer_freeze_path.read_text("utf-8").rstrip("\n"):
        raise ProvenanceError("scorer freeze file differs from its canonical committed revision")
    if (
        scorer_freeze.get("code_head") != PHASE05_CODE_PARENT
        or scorer_freeze.get("freeze_a_file_sha256") != PARENT_FILES["freeze_a"][1]
        or scorer_freeze.get("freeze_b_file_sha256") != PARENT_FILES["freeze_b"][1]
        or scorer_freeze.get("horizons_response_corpus_commitment_sha256")
        != raw["horizons_commitment_record_sha256"]
        or scorer_freeze.get("skybot_results_sha256") != raw["skybot_results_record_sha256"]
        or inventory_commitment.get("truth_inventory_file_sha256")
        != DATA_FILES["truth_inventory"][1]
        or inventory_commitment.get("truth_inventory_sha256")
        != data_docs["truth_inventory"].get("record_sha256")
        or inventory_commitment.get("horizons_response_corpus_commitment_sha256")
        != raw["horizons_commitment_record_sha256"]
        or inventory_binding.get("truth_inventory_file_sha256") != DATA_FILES["truth_inventory"][1]
        or inventory_binding.get("truth_inventory_record_sha256")
        != data_docs["truth_inventory"].get("record_sha256")
        or inventory_binding.get("horizons_response_corpus_commitment_sha256")
        != raw["horizons_commitment_record_sha256"]
        or inventory_binding.get("retained_progress_file_sha256")
        != raw["horizons_results_file_sha256"]
    ):
        raise ProvenanceError(
            "truth-inventory and scorer commitments do not close the raw-response chain"
        )
    resolved, structural = _resolve_tracklets(code_root, freeze_a, freeze_b, handoff)
    quadrant_geometry = _representative_quadrant_geometry(resolved)
    bundle = planning_docs["execution_bundle"]
    bundle_summary = bundle.get("dependency_summary", {})
    if (
        bundle.get("exact_code_commit") != PHASE05_CODE_PARENT
        or bundle.get("sibling_dependency", {}).get("scientific_data_sibling_dependencies") != 0
        or int(bundle_summary.get("file_count", -1)) != 563
    ):
        raise ProvenanceError("Phase 05 execution-bundle provenance changed")
    for item in resolved:
        if len(item.members) != len(item.product_pairs) or (
            item.association_status in {"unmatched", "truth_unavailable"} and len(item.members) != 4
        ):
            raise ProvenanceError("resolved tracklet is incomplete")

    return {
        "status": "verified_metadata_only",
        "refs": refs,
        "parent_digests": {
            name: expected for name, (_, expected) in {**PARENT_FILES, **DATA_FILES}.items()
        }
        | {
            "sealed_score_record_sha256": "4c718204767ffa176538654aff76597881fe04cfb96eb4d87e10b2087e388332",
            "sealed_score_file_sha256": sha256_file(sealed_score_path)[0],
            "sealed_score_commitment_file_sha256": sha256_file(score_commitment_path)[0],
            "sealed_score_commitment_record_sha256": score_commitment["record_sha256"],
            "phase06_handoff_record_sha256": handoff["record_sha256"],
            "phase06_handoff_commitment_record_sha256": commitment["record_sha256"],
            "relocation_replay_record_sha256": replay["record_sha256"],
        },
        "status_counts": dict(status_counts),
        "raw_response_closure": raw,
        "structural_closure": structural,
        "representative_quadrant_geometry": quadrant_geometry,
        "phase03_ibe_corpus_required_by_phase06_loader": False,
        "phase03_ibe_corpus_reason": "the narrow loader reads only committed handoff, Freeze A/B, detection metadata, and exact product headers; it does not invoke the campaign scorer or acquisition path",
        "execution_bundle_file_count": int(bundle_summary["file_count"]),
        "execution_bundle_total_bytes": int(bundle_summary["total_bytes"]),
        "candidate_pixel_arrays_opened": 0,
        "resolved_tracklets": resolved,
    }
