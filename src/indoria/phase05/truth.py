"""Post-Freeze-B Phase 05 truth acquisition and scoring.

This module is never imported by the blind runner. SkyBoT shortlist construction
uses only its full response and frozen image geometry; candidate tables are
opened only after the truth inventory is sealed for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS

from indoria.benchmark.cadence_first import CadenceGroupKey, parse_metadata_csv
from indoria.benchmark.score import (
    _detection_match_maps,
    _offset_east_north_arcsec,
    _tracklet_edges_for_window,
    _velocity_residual_matrix,
    match_detections,
)
from indoria.benchmark.truth import (
    HORIZONS_URL,
    SKYBOT_URL,
    horizons_params,
    load_i41_observatory_source,
    parse_horizons_ephemeris,
    parse_skybot_response,
    require_horizons_observer,
    skybot_params,
    utc_time_stamp,
)
from indoria.benchmark.truth_client import TruthClient, TruthRequestError
from indoria.experiments.provenance import source_identity
from indoria.images.preparation import prepare_exposure
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

CAMPAIGN_ID = "phase05-blind-v1"
PLAN_SHA256 = "1764fb852b6236a39c011c4ba51ad17f1a1f47d2e02adb429bd1eb2f6ea861fe"
PLAN_COMMIT = "ed37afcd60764e0e21a07fc0d6e3c11ccb7b7fb3"
FREEZE_A_PATH = Path("data/derived/phase05/product-acquisition-v1/freeze-a.json")
FREEZE_A_FILE_SHA256 = "187f7bd965495592c35135cd7e03ae7d4d96d868c70ed1c159f2e60ed9345eef"
FREEZE_A_SHA256 = "da59333be560a81fca7c429ebdb434b0d04ce6086e5280a1283b3c8def66ea04"
FREEZE_B_PATH = Path("data/derived/phase05/blind-v1-execution-v4/freeze-b.json")
FREEZE_B_FILE_SHA256 = "f89bf36c2a065502dc64d6d37c854aa683c874b37c5a2eb428e9a06ed82ba463"
FREEZE_B_SHA256 = "db936329ab8b3c4071c87f56836e3011dcccb96f3ae5d70aa458c97d2fbd92cb"
FREEZE_B_COMMIT = "f9ed6fdbd10d9f2239e36956dce5549330a52df5"
FREEZE_B_PLANNING_PATH = "reports/evidence/phase05/blind-v1/freeze-b.json"
COORDINATOR_RECORD = Path(
    "reports/evidence/phase05/blind-v1/freeze-b-coordinator-verification.json"
)
COORDINATOR_RECORD_SHA256 = "d508392d86ad5996b570f21c3473f95128e20936b15afcb011049324a9b3430c"
COORDINATOR_RECORD_FILE_SHA256 = "413c5b6ebd8d4f30ff7b4641dc57616eea142b644b6f5ee40f87650a91a4a350"
COORDINATOR_COMMIT = "b2c5ed1deea7433e050b8eab5b3c5573408febd3"
PRODUCT_STATE_PATH = Path("data/derived/phase05/product-acquisition-v1/progress.json")
DATABASE_PATH = Path("data/derived/phase05/metadata-expansion-v1/normalized-products.sqlite3")
PRODUCT_PROGRESS_PATH = Path("data/derived/phase05/product-acquisition-v1/progress.json")
TRUTH_ROOT = Path("data/derived/phase05/truth-v1")
RAW_TRUTH_ROOT = Path("data/raw/phase05-truth-v1")
SKYBOT_QUEUE_PATH = TRUTH_ROOT / "skybot-queue.json"
SKYBOT_RESULTS_PATH = TRUTH_ROOT / "skybot-results.json"
HORIZONS_QUEUE_PATH = TRUTH_ROOT / "horizons-queue.json"
HORIZONS_PROGRESS_PATH = TRUTH_ROOT / "horizons-results-progress.json"
HORIZONS_REPARSE_PATH = TRUTH_ROOT / "horizons-results-offline-reparse.json"
TRUTH_INVENTORY_PATH = TRUTH_ROOT / "truth-inventory.json"
RESOURCE_LEDGER_PATH = TRUTH_ROOT / "resource-ledger.json"
SCORING_ATTEMPT_PATH = TRUTH_ROOT / "score-attempt.json"
SCORE_PATH = TRUTH_ROOT / "sealed-score.json"
PHASE06_HANDOFF_PATH = TRUTH_ROOT / "phase06-unmatched-handoff.json"
SKYBOT_COMMITMENT = "reports/evidence/phase05/truth-v1/skybot-queue-commitment.json"
TRUTH_BINDING = "reports/evidence/phase05/truth-v1/post-freeze-truth-binding.json"
SKYBOT_RESULTS_COMMITMENT = "reports/evidence/phase05/truth-v1/skybot-results-commitment.json"
HORIZONS_QUEUE_COMMITMENT = "reports/evidence/phase05/truth-v1/horizons-queue-commitment.json"
HORIZONS_RESPONSE_COMMITMENT = (
    "reports/evidence/phase05/truth-v1/horizons-response-corpus-commitment.json"
)
HORIZONS_BUILD_FAILURE_RECORD = (
    "reports/evidence/phase05/truth-v1/horizons-inventory-build-failure.json"
)
SCORER_FREEZE_COMMITMENT = "reports/evidence/phase05/truth-v1/scorer-freeze.json"
TRUTH_INVENTORY_COMMITMENT = "reports/evidence/phase05/truth-v1/truth-inventory-commitment.json"
SCORE_COMMITMENT = "reports/evidence/phase05/truth-v1/sealed-score-commitment.json"
PHASE06_HANDOFF_COMMITMENT = "reports/evidence/phase05/truth-v1/phase06-handoff-commitment.json"

MAX_SKYBOT = 24
MAX_HORIZONS = 480
MAX_PER_WINDOW = 20
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_SECONDS = 60
MAX_RESPONSE_BYTES = 5 * 1024**2
MAX_CAMPAIGN_SOURCE_BYTES = int(2.5 * 1024**3)
MAX_TRUTH_ACTIVE_SECONDS = 4 * 60 * 60
MAX_CAMPAIGN_ACTIVE_SECONDS = 36 * 60 * 60
PRE_TRUTH_SOURCE_BYTES = 1_310_793_113
MAX_MOTION_ARCSEC_MIN = 30.0
EXTRA_SCREEN_MARGIN_DEG = 0.25
MAX_RADIUS_DEG = 2.0
ROI_PIXELS = 1024
ROI_MARGIN_PIXELS = 20
MAX_V_MAG = 21.5
MAX_TRUTH_3SIGMA_ARCSEC = 1.0
MIN_SPEED_ARCSEC_MIN = 0.3
MAX_SPEED_ARCSEC_MIN = 30.0
MIN_USABLE_APPEARANCES = 4
MIN_USABLE_SPAN_MINUTES = 20.0
PHASE02_CONFIG_SHA256 = "0642a5e8911c2c1f9b9fe027f332056a9b764badc1eb8f1a2bfea9d96050c521"


class Phase05TruthError(ValueError):
    """A frozen Phase 05 truth, resource, or scoring invariant failed."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _require_record_digest(record: dict, field: str = "record_sha256") -> str:
    identity = record.get(field)
    if (
        not isinstance(identity, str)
        or _sha({k: v for k, v in record.items() if k != field}) != identity
    ):
        raise Phase05TruthError(f"planning_or_truth_record_digest_mismatch:{field}")
    return identity


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Phase05TruthError(f"truth_artifact_unreadable:{path}") from error
    if not isinstance(value, dict):
        raise Phase05TruthError(f"truth_artifact_not_object:{path}")
    return value


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise Phase05TruthError("planning_provenance_git_check_failed") from error
    return result.stdout.strip()


def _read_remote_planning_record(planning_root: Path, relative_path: str) -> dict:
    planning_root = planning_root.resolve()
    if (
        _git(planning_root, "rev-parse", "HEAD") != _git(planning_root, "rev-parse", "origin/main")
        or _git(planning_root, "branch", "--show-current") != "main"
    ):
        raise Phase05TruthError("planning_commitment_requires_current_private_main")
    local = planning_root / relative_path
    if not local.is_file() or local.is_symlink():
        raise Phase05TruthError(f"planning_commitment_missing:{relative_path}")
    try:
        canonical = subprocess.run(
            ["git", "-C", str(planning_root), "show", f"HEAD:{relative_path}"],
            check=True,
            capture_output=True,
            timeout=15,
        ).stdout
        record = json.loads(canonical)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        raise Phase05TruthError(f"planning_commitment_not_canonical:{relative_path}") from error
    if canonical != local.read_bytes() or not isinstance(record, dict):
        raise Phase05TruthError(f"planning_commitment_local_remote_mismatch:{relative_path}")
    return record


def _verify_gate(root: Path, planning_root: Path, *, require_code_head: str | None = None) -> dict:
    root, planning_root = root.resolve(), planning_root.resolve()
    fa_path, fb_path = root / FREEZE_A_PATH, root / FREEZE_B_PATH
    if (
        sha256_file(fa_path)[0] != FREEZE_A_FILE_SHA256
        or sha256_file(fb_path)[0] != FREEZE_B_FILE_SHA256
    ):
        raise Phase05TruthError("freeze_a_or_b_file_hash_mismatch")
    fa, fb = _read(fa_path), _read(fb_path)
    for record, key, expected in (
        (fa, "freeze_sha256", FREEZE_A_SHA256),
        (fb, "freeze_b_sha256", FREEZE_B_SHA256),
    ):
        body = dict(record)
        identity = body.pop(key, None)
        if identity != expected or _sha(body) != identity:
            raise Phase05TruthError(f"{key}_identity_mismatch")
    if (
        fb.get("parent_freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or fb.get("parent_freeze_a_sha256") != FREEZE_A_SHA256
        or fb.get("ordered_case_count") != 24
        or len(fb.get("ordered_cases", [])) != 24
        or fb.get("truth_access") is not False
        or fb.get("blind_network_denied") is not True
        or fb.get("success_count") != 19
        or fb.get("failure_count") != 5
        or [x.get("window_id") for x in fb["ordered_cases"]]
        != [x.get("window_id") for x in fa["ordered_windows"]]
    ):
        raise Phase05TruthError("freeze_b_parent_order_or_isolation_mismatch")
    if not planning_root.is_dir() or planning_root.is_symlink():
        raise Phase05TruthError("planning_repository_root_invalid")
    head = _git(planning_root, "rev-parse", "HEAD")
    if (
        head != _git(planning_root, "rev-parse", "origin/main")
        or _git(planning_root, "branch", "--show-current") != "main"
    ):
        raise Phase05TruthError("truth_requires_current_private_planning_main")
    try:
        remote_b = subprocess.run(
            [
                "git",
                "-C",
                str(planning_root),
                "show",
                f"{FREEZE_B_COMMIT}:{FREEZE_B_PLANNING_PATH}",
            ],
            check=True,
            capture_output=True,
            timeout=15,
        ).stdout
        remote_coordinator = subprocess.run(
            [
                "git",
                "-C",
                str(planning_root),
                "show",
                f"{COORDINATOR_COMMIT}:{COORDINATOR_RECORD.as_posix()}",
            ],
            check=True,
            capture_output=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise Phase05TruthError("canonical_freeze_b_or_coordinator_missing") from error
    if (
        hashlib.sha256(remote_b).hexdigest() != FREEZE_B_FILE_SHA256
        or hashlib.sha256(remote_coordinator).hexdigest() != COORDINATOR_RECORD_FILE_SHA256
    ):
        raise Phase05TruthError("canonical_freeze_or_coordinator_hash_mismatch")
    local_coordinator = planning_root / COORDINATOR_RECORD
    if local_coordinator.read_bytes() != remote_coordinator:
        raise Phase05TruthError("coordinator_record_differs_from_canonical_remote_bytes")
    coordinator = json.loads(remote_coordinator)
    if (
        coordinator.get("record_sha256") != COORDINATOR_RECORD_SHA256
        or _sha({k: v for k, v in coordinator.items() if k != "record_sha256"})
        != COORDINATOR_RECORD_SHA256
        or coordinator.get("status") != "verified_before_truth_access"
        or coordinator.get("truth_access") is not False
        or coordinator.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or coordinator.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or coordinator.get("freeze_a_sha256") != FREEZE_A_SHA256
        or coordinator.get("freeze_b_sha256") != FREEZE_B_SHA256
        or coordinator.get("freeze_b_commit") != FREEZE_B_COMMIT
        or coordinator.get("freeze_b_path") != FREEZE_B_PLANNING_PATH
        or coordinator.get("code_head") != fb.get("code_head")
        or coordinator.get("result_records_verified") != 24
        or coordinator.get("output_artifact_hashes_verified") != 236
        or coordinator.get("ordered_case_ids") != [case["case_id"] for case in fb["ordered_cases"]]
        or coordinator.get("network_requests") != 0
        or coordinator.get("repository_private") is not True
    ):
        raise Phase05TruthError("coordinator_verification_content_mismatch")
    _verify_all_blind_artifacts(root, fb)
    identity = source_identity(root)
    if require_code_head is not None and (
        identity.get("git_dirty") is not False or identity.get("git_head") != require_code_head
    ):
        raise Phase05TruthError("truth_code_head_not_clean_frozen_identity")
    return {"freeze_a": fa, "freeze_b": fb, "coordinator": coordinator, "planning_head": head}


def _load_products(root: Path, freeze_a: dict) -> tuple[dict, dict]:
    progress = _read(root / Path("data/derived/phase05/product-acquisition-v1/progress.json"))
    products = {}
    for item in progress.get("products", []):
        key = (str(item.get("window_id")), str(item.get("exposure_id")), item.get("product_kind"))
        if key in products:
            raise Phase05TruthError("duplicate_phase05_product_identity")
        products[key] = item
    metadata_parents = freeze_a.get("metadata_parents", {})
    db_path = root / DATABASE_PATH
    database_parents = [
        item
        for item in metadata_parents.values()
        if isinstance(item, dict) and item.get("path") == DATABASE_PATH.as_posix()
    ]
    if len(database_parents) != 1 or sha256_file(db_path) != (
        database_parents[0].get("sha256"),
        database_parents[0].get("size_bytes"),
    ):
        raise Phase05TruthError("normalized_metadata_database_parent_mismatch")
    needed_keys: set[str] = set()
    for window in freeze_a.get("ordered_windows", []):
        for exposure in window.get("preparation", {}).get("exposures", []):
            try:
                identity = json.loads(exposure["metadata_identity"])
                if not isinstance(identity, list) or len(identity) != 5:
                    raise ValueError
                key = json.dumps(
                    [
                        str(identity[0]),
                        int(identity[1]),
                        int(identity[2]),
                        int(identity[3]),
                        str(identity[4]),
                    ],
                    separators=(",", ":"),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise Phase05TruthError("freeze_a_metadata_identity_invalid") from error
            needed_keys.add(key)
    rows: dict[str, dict] = {}
    corpus_parents = [
        item
        for item in metadata_parents.values()
        if isinstance(item, dict)
        and item.get("path") == "data/derived/phase03-cadence-first-v1/ibe-corpus.json"
    ]
    if needed_keys and len(corpus_parents) != 1:
        raise Phase05TruthError("retained_metadata_corpus_parent_missing")
    if corpus_parents:
        corpus_parent = corpus_parents[0]
        corpus_path = Path(corpus_parent["path"])
        if (
            corpus_path.is_absolute()
            or ".." in corpus_path.parts
            or sha256_file(root / corpus_path)
            != (corpus_parent.get("sha256"), corpus_parent.get("size_bytes"))
        ):
            raise Phase05TruthError("retained_metadata_corpus_parent_mismatch")
        corpus = _read(root / corpus_path)
        if (
            corpus.get("inventory_complete") is not True
            or corpus.get("truth_or_detector_outputs_consulted") is not False
        ):
            raise Phase05TruthError("retained_metadata_corpus_not_complete_truth_free")
        responses = metadata_parents.get("phase03_selected_response_parents", [])
        if not isinstance(responses, list):
            raise Phase05TruthError("retained_metadata_response_parents_invalid")
        for response_parent in responses:
            response = response_parent.get("response", {})
            response_path = Path(str(response.get("path", "")))
            if (
                response_path.is_absolute()
                or ".." in response_path.parts
                or sha256_file(root / response_path)
                != (response.get("sha256"), response.get("size_bytes"))
            ):
                raise Phase05TruthError("retained_metadata_response_parent_mismatch")
            key = CadenceGroupKey(
                str(response_parent["utc_night"]), int(response_parent["field_id"])
            )
            for row in parse_metadata_csv((root / response_path).read_bytes(), key):
                product_key = json.dumps(
                    [
                        str(row["filefracday"]),
                        int(row["field"]),
                        int(row["ccdid"]),
                        int(row["qid"]),
                        str(row["filtercode"]),
                    ],
                    separators=(",", ":"),
                )
                if product_key not in needed_keys:
                    continue
                previous = rows.get(product_key)
                if previous is not None and previous != row:
                    raise Phase05TruthError("retained_metadata_product_identity_conflict")
                rows[product_key] = row
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        for identity in sorted(needed_keys - set(rows)):
            found = connection.execute(
                "SELECT row_json FROM products WHERE product_key = ?", (identity,)
            ).fetchall()
            if len(found) != 1:
                raise Phase05TruthError("frozen_window_metadata_exact_join_failed")
            row = json.loads(found[0][0])
            row_key = json.dumps(
                [
                    str(row["filefracday"]),
                    int(row["field"]),
                    int(row["ccdid"]),
                    int(row["qid"]),
                    str(row["filtercode"]),
                ],
                separators=(",", ":"),
            )
            if row_key != identity:
                raise Phase05TruthError("expanded_metadata_row_identity_mismatch")
            rows[identity] = row
    finally:
        connection.close()
    if set(rows) != needed_keys:
        raise Phase05TruthError("freeze_a_metadata_rows_incomplete")
    return products, rows


def _phase02_rois(science: list[dict]) -> list[dict]:
    """Reproduce the fixed sky-centered Phase 02 crop without detections."""
    first = science[0]
    width, height = first["shape_xy"]
    anchor = first["wcs"].pixel_to_world_values((width - 1) / 2.0, (height - 1) / 2.0)
    result = []
    inset_corners = ((20.0, 20.0), (1003.0, 20.0), (20.0, 1003.0), (1003.0, 1003.0))
    for item in science:
        wcs, width, height = item["wcs"], *item["shape_xy"]
        x, y = wcs.world_to_pixel_values(*anchor)
        x0, y0 = round(float(x) - (ROI_PIXELS - 1) / 2.0), round(float(y) - (ROI_PIXELS - 1) / 2.0)
        x1, y1 = x0 + ROI_PIXELS, y0 + ROI_PIXELS
        if x0 < 20 or y0 < 20 or x1 > width - 20 or y1 > height - 20:
            raise Phase05TruthError("phase02_fixed_roi_margin_failed_in_truth_geometry")
        roi_wcs = wcs.slice((slice(y0, y1), slice(x0, x1)), numpy_order=True)
        center = roi_wcs.pixel_to_world_values((ROI_PIXELS - 1) / 2.0, (ROI_PIXELS - 1) / 2.0)
        corners = [roi_wcs.pixel_to_world_values(px, py) for px, py in inset_corners]
        center_coord = SkyCoord(*center, unit=u.deg, frame="icrs")
        radius = max(
            float(center_coord.separation(SkyCoord(*point, unit=u.deg, frame="icrs")).arcsec)
            for point in corners
        )
        result.append(
            {
                "center_icrs_deg": [float(center[0]), float(center[1])],
                "inset_corner_icrs_deg": [[float(p[0]), float(p[1])] for p in corners],
                "roi_corner_radius_arcsec": radius,
                "roi_origin_xy": [int(x0), int(y0)],
                "roi_pixels": ROI_PIXELS,
                "margin_pixels": ROI_MARGIN_PIXELS,
            }
        )
    return result


def _science_wcs(root: Path, product: dict, row: dict) -> dict:
    rel = Path(product["path"])
    if rel.is_absolute() or ".." in rel.parts:
        raise Phase05TruthError("science_product_path_not_relative")
    path = root / rel
    if path.is_symlink() or sha256_file(path) != (product.get("sha256"), product.get("size_bytes")):
        raise Phase05TruthError("science_product_hash_mismatch")
    with fits.open(path, mode="readonly", memmap=True, checksum=True) as hdus:
        hdus.verify("exception")
        hdu = next((x for x in hdus if x.data is not None and np.ndim(x.data) == 2), None)
        if hdu is None:
            raise Phase05TruthError("science_image_hdu_missing")
        wcs = WCS(hdu.header).celestial
        shape = tuple(map(int, hdu.data.shape))
        for hk, rk in (("FIELD", "field"), ("CCDID", "ccdid"), ("QID", "qid")):
            if hk in hdu.header and int(hdu.header[hk]) != int(row[rk]):
                raise Phase05TruthError(f"science_{hk.lower()}_identity_mismatch")
        if "FILTER" in hdu.header and str(hdu.header["FILTER"]).strip().lower() not in {
            "zr",
            "ztf_r",
        }:
            raise Phase05TruthError("science_filter_mismatch")
    if not wcs.has_celestial:
        raise Phase05TruthError("science_wcs_missing")
    if min(shape) < ROI_PIXELS:
        raise Phase05TruthError("science_image_smaller_than_phase02_roi")
    return {
        "wcs": wcs,
        "shape_xy": [shape[1], shape[0]],
        "path": rel.as_posix(),
        "sha256": product["sha256"],
    }


def _window_geometry(root: Path, window: dict, products: dict, rows: dict) -> dict:
    exposures = window.get("preparation", {}).get("exposures", [])
    if len(exposures) != 6:
        raise Phase05TruthError("prepared_window_does_not_have_six_exposures")
    science, mids, starts, ends, exposure_ids = [], [], [], [], []
    for exposure in exposures:
        eid = str(exposure["exposure_id"])
        sci = products.get((str(window["window_id"]), eid, "science"))
        mask = products.get((str(window["window_id"]), eid, "mask"))
        row = rows.get(str(exposure["metadata_identity"]))
        if (
            sci is None
            or mask is None
            or row is None
            or sci.get("status") not in {"downloaded", "cache_reused"}
            or mask.get("status") not in {"downloaded", "cache_reused"}
        ):
            raise Phase05TruthError("prepared_window_source_products_unavailable")
        science.append(_science_wcs(root, sci, row))
        mid = Time(float(exposure["midpoint_tai_mjd"]), format="mjd", scale="tai").utc
        duration = float(exposure["exposure_seconds"])
        mids.append(mid)
        starts.append(mid - TimeDelta(duration / 2.0, format="sec"))
        ends.append(mid + TimeDelta(duration / 2.0, format="sec"))
        exposure_ids.append(eid)
    rois = _phase02_rois(science)
    epoch = Time(float(np.median([x.tai.jd for x in mids])), format="jd", scale="tai").utc
    center_index = min(range(6), key=lambda i: (abs((mids[i].tai - epoch.tai).to_value(u.s)), i))
    query_center = rois[center_index]["center_icrs_deg"]
    query_coord = SkyCoord(*query_center, unit=u.deg, frame="icrs")
    roi_outer = max(
        float(
            query_coord.separation(
                SkyCoord(*roi["center_icrs_deg"], unit=u.deg, frame="icrs")
            ).arcsec
        )
        + roi["roi_corner_radius_arcsec"]
        for roi in rois
    )
    max_offset = max(float(abs((x.tai - epoch.tai).to_value(u.min))) for x in mids)
    motion = MAX_MOTION_ARCSEC_MIN * max_offset
    radius_deg = (roi_outer + motion) / 3600.0 + EXTRA_SCREEN_MARGIN_DEG
    if not math.isfinite(radius_deg) or radius_deg > MAX_RADIUS_DEG:
        raise Phase05TruthError("skybot_cone_exceeds_two_degree_cap")
    return {
        "window_id": window["window_id"],
        "ordinal": int(window["ordinal"]),
        "field_id": int(window["field_id"]),
        "utc_night": window["utc_night"],
        "cadence_stratum": window["stratum"],
        "query_epoch_utc": epoch.isot + "Z",
        "query_center_icrs_deg": query_center,
        "query_center_exposure_index": center_index,
        "query_radius_deg": radius_deg,
        "roi_outer_radius_arcsec": roi_outer,
        "max_offset_minutes": max_offset,
        "motion_envelope_arcsec": motion,
        "extra_screen_margin_deg": EXTRA_SCREEN_MARGIN_DEG,
        "exposure_ids": exposure_ids,
        "midpoint_utc": [x.isot + "Z" for x in mids],
        "midpoint_tai_mjd": [float(x.tai.mjd) for x in mids],
        "start_utc": [x.isot + "Z" for x in starts],
        "end_utc": [x.isot + "Z" for x in ends],
        "roi_geometry": rois,
        "science_products": [x["path"] for x in science],
        "metadata_rows": [rows[str(x["metadata_identity"])] for x in exposures],
    }


def build_skybot_queue(root: Path, planning_root: Path, *, code_head: str) -> dict:
    gate = _verify_gate(root, planning_root, require_code_head=code_head)
    products, rows = _load_products(root, gate["freeze_a"])
    items = []
    for window in gate["freeze_a"]["ordered_windows"]:
        item = {
            "window_id": window["window_id"],
            "ordinal": window["ordinal"],
            "geometry_status": "unavailable",
        }
        try:
            geometry = _window_geometry(root, window, products, rows)
            params = skybot_params(
                Time(geometry["query_epoch_utc"].removesuffix("Z"), format="isot", scale="utc"),
                *geometry["query_center_icrs_deg"],
                geometry["query_radius_deg"],
                maximum_radius_deg=MAX_RADIUS_DEG,
            )
            item.update(
                {
                    "geometry_status": "queryable",
                    "geometry": geometry,
                    "request": {
                        "method": "GET",
                        "url": SKYBOT_URL,
                        "params": [list(x) for x in params],
                        "request_sha256": hashlib.sha256(
                            _canonical_bytes([SKYBOT_URL, params])
                        ).hexdigest(),
                        "observer": "I41",
                        "object_filter": "numbered asteroid only",
                    },
                }
            )
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            item["reason"] = f"{type(error).__name__}:{str(error)[:400]}"
        items.append(item)
    count = sum(x["geometry_status"] == "queryable" for x in items)
    if count > MAX_SKYBOT:
        raise Phase05TruthError("skybot_request_cap_exceeded")
    record = {
        "schema_name": "phase05_truth_skybot_queue",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan": {"sha256": PLAN_SHA256, "commit": PLAN_COMMIT},
        "code_head": code_head,
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_a_sha256": FREEZE_A_SHA256,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "freeze_b_sha256": FREEZE_B_SHA256,
        "coordinator_verification_sha256": COORDINATOR_RECORD_SHA256,
        "coordinator_verification_commit": COORDINATOR_COMMIT,
        "queue": items,
        "logical_request_count": count,
        "blind_outputs_not_used": True,
    }
    record["queue_sha256"] = _sha(record)
    return record


def _read_budget(root: Path, freeze_b: dict) -> dict:
    path = root / RESOURCE_LEDGER_PATH
    if path.exists():
        ledger = _read(path)
        if ledger.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256:
            raise Phase05TruthError("truth_budget_parent_conflict")
        _validate_resource_ledger(ledger)
        return ledger
    recorded_source_bytes = freeze_b.get("resource_totals", {}).get(
        "pre_truth_source_response_bytes"
    )
    if recorded_source_bytes is not None and recorded_source_bytes != PRE_TRUTH_SOURCE_BYTES:
        raise Phase05TruthError("pretruth_source_response_bytes_do_not_match_frozen_ledger")
    ledger = {
        "schema_name": "phase05_truth_resource_ledger",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "pre_truth_source_response_bytes": PRE_TRUTH_SOURCE_BYTES,
        "pre_truth_campaign_active_seconds": float(
            freeze_b["resource_totals"]["campaign_active_seconds_total"]
        ),
        "truth_active_seconds": 0.0,
        "skybot_logical_requests": 0,
        "horizons_logical_requests": 0,
        "source_response_bytes": 0,
        "attempt_count": 0,
        "last_request_started_epoch": None,
        "requests": [],
        "limits": {
            "skybot": MAX_SKYBOT,
            "horizons": MAX_HORIZONS,
            "per_window_horizons": MAX_PER_WINDOW,
            "attempts_per_request": MAX_ATTEMPTS,
            "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "bytes_per_attempt": MAX_RESPONSE_BYTES,
            "campaign_source_bytes": MAX_CAMPAIGN_SOURCE_BYTES,
            "truth_active_seconds": MAX_TRUTH_ACTIVE_SECONDS,
            "campaign_active_seconds": MAX_CAMPAIGN_ACTIVE_SECONDS,
        },
    }
    _write(path, ledger)
    return ledger


def _validate_resource_ledger(ledger: dict) -> None:
    requests = ledger.get("requests")
    if not isinstance(requests, list):
        raise Phase05TruthError("truth_resource_ledger_requests_invalid")
    unique = set()
    expected = {
        "skybot_logical_requests": 0,
        "horizons_logical_requests": 0,
        "attempt_count": 0,
        "source_response_bytes": 0,
        "truth_active_seconds": 0.0,
        "reserved_attempt_count": 0,
        "reserved_source_response_bytes": 0,
        "reserved_truth_active_seconds": 0.0,
    }
    for row in requests:
        if not isinstance(row, dict) or row.get("service") not in {"skybot", "horizons"}:
            raise Phase05TruthError("truth_resource_ledger_request_row_invalid")
        identity = row.get("request_sha256")
        if not isinstance(identity, str) or identity in unique:
            raise Phase05TruthError("truth_resource_ledger_request_identity_duplicate")
        unique.add(identity)
        service_key = f"{row['service']}_logical_requests"
        expected[service_key] += 1
        if row.get("status") == "reserved_before_transport":
            values = (
                row.get("reserved_max_attempts"),
                row.get("reserved_max_bytes"),
                row.get("reserved_max_active_seconds"),
            )
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    for value in values
                )
                or values[0] != MAX_ATTEMPTS
                or values[1] != MAX_ATTEMPTS * MAX_RESPONSE_BYTES
                or values[2] <= 0
            ):
                raise Phase05TruthError("truth_resource_ledger_reservation_invalid")
            expected["attempt_count"] += int(values[0])
            expected["source_response_bytes"] += int(values[1])
            expected["truth_active_seconds"] += float(values[2])
            expected["reserved_attempt_count"] += int(values[0])
            expected["reserved_source_response_bytes"] += int(values[1])
            expected["reserved_truth_active_seconds"] += float(values[2])
        elif row.get("status") in {"complete", "failed"}:
            attempts = row.get("transport_evidence", {}).get("attempts", [])
            if not isinstance(attempts, list) or row.get("attempt_count") != len(attempts):
                raise Phase05TruthError("truth_resource_ledger_attempt_reconciliation_failed")
            expected["attempt_count"] += len(attempts)
            expected["source_response_bytes"] += sum(
                int(item.get("bytes", 0)) for item in attempts if isinstance(item, dict)
            )
            expected["source_response_bytes"] += MAX_RESPONSE_BYTES * sum(
                1 for item in attempts if isinstance(item, dict) and "bytes" not in item
            )
            elapsed = row.get("elapsed_seconds")
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
                raise Phase05TruthError("truth_resource_ledger_elapsed_invalid")
            expected["truth_active_seconds"] += float(elapsed)
        else:
            raise Phase05TruthError("truth_resource_ledger_request_status_invalid")
    for key in (
        "skybot_logical_requests",
        "horizons_logical_requests",
        "attempt_count",
        "source_response_bytes",
    ):
        if ledger.get(key) != expected[key]:
            raise Phase05TruthError(f"truth_resource_ledger_counter_mismatch:{key}")
    for key in ("truth_active_seconds", "reserved_truth_active_seconds"):
        if not math.isclose(
            float(ledger.get(key, 0.0)), float(expected[key]), rel_tol=0, abs_tol=1e-6
        ):
            raise Phase05TruthError(f"truth_resource_ledger_counter_mismatch:{key}")
    for key in ("reserved_attempt_count", "reserved_source_response_bytes"):
        if int(ledger.get(key, 0)) != int(expected[key]):
            raise Phase05TruthError(f"truth_resource_ledger_counter_mismatch:{key}")
    if (
        ledger["skybot_logical_requests"] > MAX_SKYBOT
        or ledger["horizons_logical_requests"] > MAX_HORIZONS
        or ledger["source_response_bytes"] + PRE_TRUTH_SOURCE_BYTES > MAX_CAMPAIGN_SOURCE_BYTES
        or ledger["truth_active_seconds"] > MAX_TRUTH_ACTIVE_SECONDS
        or ledger["pre_truth_campaign_active_seconds"] + ledger["truth_active_seconds"]
        > MAX_CAMPAIGN_ACTIVE_SECONDS
    ):
        raise Phase05TruthError("truth_resource_ledger_cap_exceeded")


def _settle(
    root: Path,
    ledger: dict,
    service: str,
    item: dict,
    evidence: dict | None,
    error: str | None,
    elapsed: float,
    started_epoch: float,
) -> None:
    attempts = (evidence or {}).get("attempts", [])
    if evidence and evidence.get("cache_hit") is True and not attempts:
        cache_key = evidence.get("request_key")
        cache_path = root / RAW_TRUTH_ROOT / "requests" / f"{cache_key}.json"
        if cache_key and cache_path.is_file() and not cache_path.is_symlink():
            cached = json.loads(cache_path.read_text("utf-8"))
            attempts = cached.get("evidence", {}).get("attempts", [])
            # A response recovered after a crash is charged the maximum permitted
            # per-attempt duration because the interrupted wall interval is unknown.
            elapsed = REQUEST_TIMEOUT_SECONDS * len(attempts)
    bytes_received = sum(
        int(a.get("bytes", 0))
        for a in attempts
        if isinstance(a, dict) and type(a.get("bytes")) is int
    )
    bytes_received += MAX_RESPONSE_BYTES * sum(
        1 for attempt in attempts if isinstance(attempt, dict) and "bytes" not in attempt
    )
    identity = item["request"]["request_sha256"]
    prior = _request_prior(ledger, identity)
    if prior is None:
        # The transport path should always reserve before entering the client.
        # Fail closed if it does not, rather than creating an unbudgeted row.
        raise Phase05TruthError("truth_request_settled_without_prior_reservation")
    if prior.get("status") == "reserved_before_transport":
        ledger["attempt_count"] -= int(prior["reserved_max_attempts"])
        ledger["source_response_bytes"] -= int(prior["reserved_max_bytes"])
        ledger["truth_active_seconds"] -= float(prior["reserved_max_active_seconds"])
        ledger["reserved_attempt_count"] -= int(prior["reserved_max_attempts"])
        ledger["reserved_source_response_bytes"] -= int(prior["reserved_max_bytes"])
        ledger["reserved_truth_active_seconds"] -= float(prior["reserved_max_active_seconds"])
    elif prior.get("status") not in {"complete", "failed"}:
        raise Phase05TruthError("truth_request_has_unreconciled_prior_reservation")
    else:
        # A complete cache replay does not consume a new logical request.
        return
    actual_elapsed = max(0.0, elapsed)
    if (evidence or {}).get("cache_hit") is True:
        # Recovering a response after an interruption cannot prove how long the
        # original attempt tree ran. Charge the reserved worst case.
        actual_elapsed = float(prior["reserved_max_active_seconds"])
    settled_evidence = {**(evidence or {}), "attempts": attempts}
    ledger["attempt_count"] += len(attempts)
    ledger["source_response_bytes"] += bytes_received
    ledger["truth_active_seconds"] += actual_elapsed
    settled = {
        "service": service,
        "ordinal": item.get("ordinal"),
        "window_id": item.get("window_id"),
        "object_number": item.get("object_number"),
        "request_sha256": identity,
        "request": item["request"],
        "transport_evidence": settled_evidence,
        "response_body_sha256": (evidence or {}).get("response_sha256"),
        "response_body_size_bytes": (evidence or {}).get("response_size_bytes"),
        "error": error,
        "attempt_count": len(attempts),
        "elapsed_seconds": actual_elapsed,
        "request_started_epoch": started_epoch,
    }
    settled["status"] = "failed" if error is not None else "complete"
    ledger["requests"][ledger["requests"].index(prior)] = settled
    ledger["last_request_started_epoch"] = started_epoch
    if PRE_TRUTH_SOURCE_BYTES + ledger["source_response_bytes"] > MAX_CAMPAIGN_SOURCE_BYTES:
        raise Phase05TruthError("campaign_source_response_cap_exceeded")
    if ledger["truth_active_seconds"] > MAX_TRUTH_ACTIVE_SECONDS:
        raise Phase05TruthError("truth_active_time_cap_exceeded")
    if (
        ledger["pre_truth_campaign_active_seconds"] + ledger["truth_active_seconds"]
        > MAX_CAMPAIGN_ACTIVE_SECONDS
    ):
        raise Phase05TruthError("campaign_active_time_cap_exceeded")
    ledger["last_updated_at_utc"] = _now()
    _write(root / RESOURCE_LEDGER_PATH, ledger)


def _new_client(root: Path, ledger: dict) -> TruthClient:
    total_before = ledger["skybot_logical_requests"] + ledger["horizons_logical_requests"]
    return TruthClient(
        root,
        cache_directory=Path("data/raw/phase05-truth-v1/requests"),
        deadline_seconds=MAX_TRUTH_ACTIVE_SECONDS,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_bytes=MAX_RESPONSE_BYTES,
        max_requests=MAX_SKYBOT + MAX_HORIZONS,
        attempts_per_request=MAX_ATTEMPTS,
        initial_request_count=total_before,
        initial_elapsed_seconds=float(ledger["truth_active_seconds"]),
        preserve_invalid_skybot_positions=True,
    )


def run_skybot(root: Path, planning_root: Path, *, code_head: str) -> dict:
    gate = _verify_gate(root, planning_root, require_code_head=code_head)
    queue = _read(root / SKYBOT_QUEUE_PATH)
    if (
        queue.get("queue_sha256") != _sha({k: v for k, v in queue.items() if k != "queue_sha256"})
        or queue.get("code_head") != code_head
    ):
        raise Phase05TruthError("skybot_queue_integrity_or_code_mismatch")
    commitment_path = planning_root / SKYBOT_COMMITMENT
    if not commitment_path.is_file():
        raise Phase05TruthError("skybot_queue_not_committed_before_truth")
    commitment = _read(commitment_path)
    _require_record_digest(commitment)
    if (
        commitment.get("queue_sha256") != queue["queue_sha256"]
        or commitment.get("code_head") != code_head
        or commitment.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or commitment.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or commitment.get("coordinator_verification_sha256") != COORDINATOR_RECORD_SHA256
    ):
        raise Phase05TruthError("skybot_queue_commitment_mismatch")
    canonical = subprocess.run(
        ["git", "-C", str(planning_root), "show", f"HEAD:{SKYBOT_COMMITMENT}"],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout
    if canonical != commitment_path.read_bytes():
        raise Phase05TruthError("skybot_queue_commitment_not_remote_canonical")
    binding_path = planning_root / TRUTH_BINDING
    if not binding_path.is_file():
        raise Phase05TruthError("post_freeze_truth_binding_not_pushed")
    binding = _read(binding_path)
    _require_record_digest(binding)
    binding_bytes = subprocess.run(
        ["git", "-C", str(planning_root), "show", f"HEAD:{TRUTH_BINDING}"],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout
    if (
        binding_bytes != binding_path.read_bytes()
        or binding.get("code_head") != code_head
        or binding.get("plan_sha256") != PLAN_SHA256
        or binding.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or binding.get("freeze_a_sha256") != FREEZE_A_SHA256
        or binding.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or binding.get("freeze_b_sha256") != FREEZE_B_SHA256
        or binding.get("skybot_queue_sha256") != queue["queue_sha256"]
    ):
        raise Phase05TruthError("post_freeze_truth_binding_mismatch")
    ledger = _read_budget(root, gate["freeze_b"])
    if ledger.get("skybot_results_sha256"):
        record = _read(root / SKYBOT_RESULTS_PATH)
        if (
            record.get("record_sha256")
            != _sha({k: v for k, v in record.items() if k != "record_sha256"})
            or record.get("record_sha256") != ledger["skybot_results_sha256"]
        ):
            raise Phase05TruthError("sealed_skybot_results_hash_mismatch")
        return record
    results = []
    client = _new_client(root, ledger)
    try:
        for item in queue["queue"]:
            row = {
                "window_id": item["window_id"],
                "ordinal": item["ordinal"],
                "status": "unavailable",
            }
            if item["geometry_status"] != "queryable":
                row["reason"] = item.get("reason")
                results.append(row)
                continue
            prior = _request_prior(ledger, item["request"]["request_sha256"])
            if prior is not None and prior.get("status") == "failed":
                row.update(
                    {
                        "status": "failed",
                        "error": prior["error"],
                        "evidence": prior.get("transport_evidence"),
                    }
                )
                results.append(row)
                continue
            if prior is not None and prior.get("status") == "reserved_before_transport":
                cache = (
                    root / RAW_TRUTH_ROOT / "requests" / f"{item['request']['request_sha256']}.json"
                )
                if not cache.is_file() or cache.is_symlink():
                    row.update(
                        {
                            "status": "failed",
                            "error": "interrupted_request_reservation_without_reusable_response",
                            "budget_reservation_remains_charged": True,
                        }
                    )
                    results.append(row)
                    _write(
                        root / SKYBOT_RESULTS_PATH,
                        {
                            "schema_name": "phase05_skybot_results_progress",
                            "schema_version": 1,
                            "campaign_id": CAMPAIGN_ID,
                            "queue_sha256": queue["queue_sha256"],
                            "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
                            "results": results.copy(),
                        },
                    )
                    continue
            elif prior is not None and prior.get("status") == "complete":
                cache = (
                    root / RAW_TRUTH_ROOT / "requests" / f"{item['request']['request_sha256']}.json"
                )
                if not cache.is_file() or cache.is_symlink():
                    row.update(
                        {
                            "status": "failed",
                            "error": "previously_completed_request_cache_missing_no_repeat_allowed",
                        }
                    )
                    results.append(row)
                    continue
            elif prior is None:
                _reserve_request_row(root, ledger, "skybot", item)
            started = time.monotonic()
            evidence_start = len(client.evidence)
            if ledger.get("last_request_started_epoch") is not None:
                time.sleep(
                    max(0.0, 1.0 - (time.time() - float(ledger["last_request_started_epoch"])))
                )
            started_epoch = time.time()
            try:
                params = [(str(k), str(v)) for k, v in item["request"]["params"]]
                path, evidence = client.get(item["request"]["url"], params)
                body = path.read_bytes() if path else None
                hits = parse_skybot_response(
                    body,
                    evidence["response_semantics"],
                    preserve_invalid_positions=True,
                )
                elapsed = time.monotonic() - started
                if prior is None or prior.get("status") == "reserved_before_transport":
                    _settle(root, ledger, "skybot", item, evidence, None, elapsed, started_epoch)
                row.update(
                    {
                        "status": "complete",
                        "evidence": evidence,
                        "hits": hits,
                        "response_artifact": {
                            "path": evidence.get("response_path") or evidence.get("path"),
                            "sha256": evidence.get("response_sha256") or evidence.get("sha256"),
                            "size_bytes": evidence.get(
                                "response_size_bytes", evidence.get("size_bytes", 0)
                            ),
                            "http_status": evidence.get("http_status"),
                            "request_sha256": item["request"]["request_sha256"],
                        },
                    }
                )
            except Phase05TruthError:
                raise
            except (TruthRequestError, OSError, ValueError, TypeError, KeyError) as error:
                new_evidence = client.evidence[evidence_start:]
                if not new_evidence:
                    # Never attach a previous request's evidence to this row or
                    # release the durable worst-case reservation without proof
                    # of this request's attempts. The unresolved reservation
                    # remains charged and stops the campaign for review.
                    raise Phase05TruthError(
                        "skybot_request_failed_without_its_own_transport_evidence"
                    ) from error
                evidence = new_evidence[-1]
                elapsed = time.monotonic() - started
                if prior is None or prior.get("status") == "reserved_before_transport":
                    _settle(
                        root,
                        ledger,
                        "skybot",
                        item,
                        evidence,
                        f"{type(error).__name__}:{error}",
                        elapsed,
                        started_epoch,
                    )
                row.update(
                    {
                        "status": "failed",
                        "error": f"{type(error).__name__}:{str(error)[:500]}",
                        "evidence": evidence,
                    }
                )
            results.append(row)
            _write(
                root / SKYBOT_RESULTS_PATH,
                {
                    "schema_name": "phase05_skybot_results_progress",
                    "schema_version": 1,
                    "campaign_id": CAMPAIGN_ID,
                    "queue_sha256": queue["queue_sha256"],
                    "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
                    "results": results.copy(),
                },
            )
    finally:
        client.close()
    record = {
        "schema_name": "phase05_truth_skybot_results",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "created_at_utc": _now(),
        "queue_sha256": queue["queue_sha256"],
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "results": results,
        "resource_ledger": {
            k: ledger[k]
            for k in (
                "skybot_logical_requests",
                "horizons_logical_requests",
                "source_response_bytes",
                "truth_active_seconds",
                "attempt_count",
            )
        },
    }
    record["record_sha256"] = _sha(record)
    _write(root / SKYBOT_RESULTS_PATH, record)
    ledger["skybot_results_sha256"] = record["record_sha256"]
    _write(root / RESOURCE_LEDGER_PATH, ledger)
    return record


def _skybot_screen(hit: dict, geometry: dict) -> dict:
    raw = hit.get("raw", {})
    try:
        err = float(raw.get("Err (arcsec)"))
        if not math.isfinite(err) or err < 0:
            err = None
    except (TypeError, ValueError):
        err = None
    try:
        ra, dec = float(hit["ra_deg"]), float(hit["dec_deg"])
        coordinate_valid = (
            math.isfinite(ra) and math.isfinite(dec) and 0 <= ra < 360 and -90 <= dec <= 90
        )
    except (TypeError, ValueError, KeyError):
        ra = dec = None
        coordinate_valid = False
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs") if coordinate_valid else None
    decisions = []
    for index, roi in enumerate(geometry["roi_geometry"]):
        center = SkyCoord(*roi["center_icrs_deg"], unit=u.deg, frame="icrs")
        sep = float(center.separation(coord).arcsec) if coord is not None else None
        epoch = Time(geometry["midpoint_utc"][index].removesuffix("Z"), format="isot", scale="utc")
        query_epoch = Time(
            geometry["query_epoch_utc"].removesuffix("Z"), format="isot", scale="utc"
        )
        travel = MAX_MOTION_ARCSEC_MIN * abs(float((epoch.tai - query_epoch.tai).to_value(u.min)))
        bound = roi["roi_corner_radius_arcsec"] + travel + EXTRA_SCREEN_MARGIN_DEG * 3600.0
        possible = True if err is None or sep is None else sep <= bound + err
        decisions.append(
            {
                "exposure_index": index,
                "exposure_id": geometry["exposure_ids"][index],
                "separation_arcsec": sep,
                "roi_radius_arcsec": roi["roi_corner_radius_arcsec"],
                "motion_envelope_arcsec": travel,
                "reported_error_arcsec": err,
                "margin_arcsec": EXTRA_SCREEN_MARGIN_DEG * 3600.0,
                "possible": bool(possible),
                "reason": (
                    "invalid_or_unavailable_position_conservatively_retained"
                    if sep is None
                    else (
                        "unknown_uncertainty_conservatively_retained"
                        if err is None
                        else (
                            "possible_intersection" if possible else "provably_outside_outer_bound"
                        )
                    )
                ),
            }
        )
    return {
        "object_number": int(hit["number"]),
        "ra_deg": ra,
        "dec_deg": dec,
        "position_status": hit.get("position_status", "valid")
        if coordinate_valid
        else "invalid_or_unavailable_conservatively_retained",
        "reported_error_arcsec": err,
        "plausible": not coordinate_valid or err is None or any(x["possible"] for x in decisions),
        "exposure_decisions": decisions,
    }


def build_horizons_queue(root: Path, planning_root: Path, *, code_head: str) -> dict:
    _verify_gate(root, planning_root, require_code_head=code_head)
    identity = source_identity(root)
    if identity.get("git_dirty") is not False or identity.get("git_head") != code_head:
        raise Phase05TruthError("horizons_queue_requires_clean_code_identity")
    skyq, sky = _read(root / SKYBOT_QUEUE_PATH), _read(root / SKYBOT_RESULTS_PATH)
    if sky.get("queue_sha256") != skyq.get("queue_sha256") or len(sky.get("results", [])) != len(
        skyq.get("queue", [])
    ):
        raise Phase05TruthError("complete_skybot_corpus_required")
    planning_root = planning_root.resolve()
    if (
        _git(planning_root, "rev-parse", "HEAD") != _git(planning_root, "rev-parse", "origin/main")
        or _git(planning_root, "branch", "--show-current") != "main"
    ):
        raise Phase05TruthError("horizons_queue_requires_current_private_planning_main")
    sky_commit_path = planning_root / SKYBOT_RESULTS_COMMITMENT
    if not sky_commit_path.is_file():
        raise Phase05TruthError("skybot_response_corpus_not_committed_before_horizons_queue")
    sky_commit = _read(sky_commit_path)
    remote_sky_commit = subprocess.run(
        ["git", "-C", str(planning_root), "show", f"HEAD:{SKYBOT_RESULTS_COMMITMENT}"],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout
    if (
        remote_sky_commit != sky_commit_path.read_bytes()
        or sky_commit.get("skybot_results_sha256") != sky.get("record_sha256")
        or sky_commit.get("skybot_queue_sha256") != skyq.get("queue_sha256")
    ):
        raise Phase05TruthError("skybot_response_corpus_commitment_mismatch")
    result_by_window = {x["window_id"]: x for x in sky["results"]}
    requests = []
    screens_by_window = {
        item["window_id"]: {
            "status": "geometry_unavailable",
            "reason": item.get("reason"),
            "skybot_rows": 0,
            "plausible_objects": 0,
            "selected_horizons": [],
            "overflow_objects": [],
            "coverage_partial": True,
            "request_ordinals": [],
        }
        for item in skyq["queue"]
        if item["geometry_status"] != "queryable"
    }
    for item in skyq["queue"]:
        if item["geometry_status"] != "queryable":
            continue
        result = result_by_window[item["window_id"]]
        if result.get("status") != "complete":
            screens_by_window[item["window_id"]] = {
                "status": "catalog_unavailable",
                "requests": [],
                "coverage_partial": True,
            }
            continue
        hits = result.get("hits", [])
        screened = [_skybot_screen(hit, item["geometry"]) for hit in hits]
        by_number: dict[int, list[tuple[dict, dict]]] = {}
        for hit, screen in zip(hits, screened, strict=True):
            by_number.setdefault(int(hit["number"]), []).append((hit, screen))
        plausible = sorted(
            number
            for number, values in by_number.items()
            if any(screen["plausible"] for _, screen in values)
        )
        chosen, overflow = plausible[:MAX_PER_WINDOW], plausible[MAX_PER_WINDOW:]
        window_requests = []
        for number in chosen:
            times = []
            indices = {"start": [], "midpoint": [], "end": []}
            for start, mid, end in zip(
                item["geometry"]["start_utc"],
                item["geometry"]["midpoint_utc"],
                item["geometry"]["end_utc"],
                strict=True,
            ):
                for kind, stamp in (("start", start), ("midpoint", mid), ("end", end)):
                    times.append(Time(stamp.removesuffix("Z"), format="isot", scale="utc"))
            unique = {}
            for value in times:
                unique[(float(value.tai.jd1), float(value.tai.jd2))] = value
            exact_times = sorted(
                unique.values(), key=lambda x: (float(x.tai.jd1), float(x.tai.jd2))
            )
            for kind, stamps in (
                ("start", item["geometry"]["start_utc"]),
                ("midpoint", item["geometry"]["midpoint_utc"]),
                ("end", item["geometry"]["end_utc"]),
            ):
                indices[kind] = [
                    min(
                        range(len(exact_times)),
                        key=lambda j: abs(
                            float(
                                (
                                    exact_times[j].tai
                                    - Time(stamp.removesuffix("Z"), format="isot", scale="utc").tai
                                ).to_value(u.s)
                            )
                        ),
                    )
                    for stamp in stamps
                ]
            params = horizons_params(number, exact_times)
            req = {
                "ordinal": len(requests),
                "window_id": item["window_id"],
                "window_ordinal": item["ordinal"],
                "object_number": number,
                "times_utc": [x.utc.isot + "Z" for x in exact_times],
                "time_indices": indices,
                "skybot_rows": [hit for hit, _ in by_number[number]],
                "screening": next(
                    (screen for _, screen in by_number[number] if screen["plausible"]),
                    by_number[number][0][1],
                ),
                "skybot_response_artifact": result.get("response_artifact"),
                "request": {
                    "method": "GET",
                    "url": HORIZONS_URL,
                    "params": [list(x) for x in params],
                    "request_sha256": hashlib.sha256(
                        _canonical_bytes([HORIZONS_URL, params])
                    ).hexdigest(),
                    "observer": "I41@399",
                    "quantities": [1, 9, 36, 37],
                    "frame": "ICRF",
                    "time_scale": "UTC",
                },
            }
            requests.append(req)
            window_requests.append(req["ordinal"])
        screens_by_window[item["window_id"]] = {
            "status": "complete",
            "skybot_rows": len(hits),
            "distinct_numbered_objects": len(by_number),
            "plausible_objects": len(plausible),
            "selected_horizons": chosen,
            "overflow_objects": overflow,
            "coverage_partial": bool(overflow),
            "screens": screened,
            "request_ordinals": window_requests,
        }
    if len(requests) > MAX_HORIZONS:
        raise Phase05TruthError("horizons_total_cap_exceeded")
    record = {
        "schema_name": "phase05_truth_horizons_queue",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "code_head": code_head,
        "plan_sha256": PLAN_SHA256,
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "coordinator_verification_sha256": COORDINATOR_RECORD_SHA256,
        "skybot_queue_sha256": skyq["queue_sha256"],
        "skybot_results_sha256": sky.get("record_sha256"),
        "screening_by_window": screens_by_window,
        "ordered_requests": requests,
        "logical_request_count": len(requests),
        "numeric_order_applied_after_geometry_only": True,
        "candidate_outputs_not_used": True,
    }
    record["queue_sha256"] = _sha(record)
    return record


def _reserve_request(ledger: dict, service: str) -> None:
    service_cap = MAX_SKYBOT if service == "skybot" else MAX_HORIZONS
    if int(ledger[f"{service}_logical_requests"]) >= service_cap:
        raise Phase05TruthError(f"{service}_logical_request_cap_exhausted")
    if (
        PRE_TRUTH_SOURCE_BYTES
        + int(ledger["source_response_bytes"])
        + MAX_RESPONSE_BYTES * MAX_ATTEMPTS
        > MAX_CAMPAIGN_SOURCE_BYTES
    ):
        raise Phase05TruthError(
            "insufficient_cumulative_source_response_budget_for_retry_reservation"
        )
    remaining_truth_active = MAX_TRUTH_ACTIVE_SECONDS - float(ledger["truth_active_seconds"])
    if remaining_truth_active <= 0:
        raise Phase05TruthError("truth_active_time_cap_exhausted")
    if (
        float(ledger["pre_truth_campaign_active_seconds"])
        + float(ledger["truth_active_seconds"])
        + remaining_truth_active
        > MAX_CAMPAIGN_ACTIVE_SECONDS
    ):
        raise Phase05TruthError("insufficient_campaign_active_budget_for_retry_reservation")


def _request_prior(ledger: dict, identity: str) -> dict | None:
    return next((x for x in ledger["requests"] if x.get("request_sha256") == identity), None)


def _reserve_request_row(root: Path, ledger: dict, service: str, item: dict) -> None:
    """Durably reserve one logical request before transport can begin.

    A process interruption after this write must not make an unrecorded request
    available again. Unresolved reservations are treated as exhausted until an
    operator reconciles immutable transport evidence.
    """
    identity = item["request"]["request_sha256"]
    if _request_prior(ledger, identity) is not None:
        raise Phase05TruthError("truth_request_already_reserved_or_charged")
    _reserve_request(ledger, service)
    ledger[f"{service}_logical_requests"] += 1
    row = {
        "service": service,
        "ordinal": item.get("ordinal"),
        "window_id": item.get("window_id"),
        "object_number": item.get("object_number"),
        "request_sha256": identity,
        "request": item["request"],
        "status": "reserved_before_transport",
        "reserved_max_attempts": MAX_ATTEMPTS,
        "reserved_max_bytes": MAX_ATTEMPTS * MAX_RESPONSE_BYTES,
        "reserved_max_active_seconds": MAX_TRUTH_ACTIVE_SECONDS
        - float(ledger["truth_active_seconds"]),
        "request_started_epoch": time.time(),
    }
    ledger["requests"].append(row)
    ledger["attempt_count"] += MAX_ATTEMPTS
    ledger["source_response_bytes"] += MAX_ATTEMPTS * MAX_RESPONSE_BYTES
    ledger["truth_active_seconds"] += row["reserved_max_active_seconds"]
    ledger["reserved_attempt_count"] = int(ledger.get("reserved_attempt_count", 0)) + MAX_ATTEMPTS
    ledger["reserved_source_response_bytes"] = (
        int(ledger.get("reserved_source_response_bytes", 0)) + MAX_ATTEMPTS * MAX_RESPONSE_BYTES
    )
    ledger["reserved_truth_active_seconds"] = (
        float(ledger.get("reserved_truth_active_seconds", 0.0)) + row["reserved_max_active_seconds"]
    )
    ledger["last_request_started_epoch"] = row["request_started_epoch"]
    if PRE_TRUTH_SOURCE_BYTES + ledger["source_response_bytes"] > MAX_CAMPAIGN_SOURCE_BYTES:
        raise Phase05TruthError("campaign_source_response_cap_exceeded_by_reservation")
    if ledger["truth_active_seconds"] > MAX_TRUTH_ACTIVE_SECONDS:
        raise Phase05TruthError("truth_active_time_cap_exceeded_by_reservation")
    if (
        ledger["pre_truth_campaign_active_seconds"] + ledger["truth_active_seconds"]
        > MAX_CAMPAIGN_ACTIVE_SECONDS
    ):
        raise Phase05TruthError("campaign_active_time_cap_exceeded_by_reservation")
    ledger["last_updated_at_utc"] = _now()
    _write(root / RESOURCE_LEDGER_PATH, ledger)


def _time_for_stamp(stamp: str) -> Time:
    return Time(stamp.removesuffix("Z"), format="isot", scale="utc")


def _utc_midpoint_from_tai_mjd(midpoint_tai_mjd: float) -> str:
    """Render the FITS midpoint at millisecond precision without losing leap seconds."""
    try:
        value = float(midpoint_tai_mjd)
        if not math.isfinite(value):
            raise ValueError
        stamp = utc_time_stamp(Time(value, format="mjd", scale="tai"), milliseconds=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise Phase05TruthError("prepared_exposure_midpoint_time_invalid") from error
    return stamp + "Z"


def run_horizons(root: Path, planning_root: Path, *, code_head: str) -> dict:
    gate = _verify_gate(root, planning_root, require_code_head=code_head)
    queue = _read(root / HORIZONS_QUEUE_PATH)
    if queue.get("queue_sha256") != _sha({k: v for k, v in queue.items() if k != "queue_sha256"}):
        raise Phase05TruthError("horizons_queue_digest_mismatch")
    if (
        queue.get("code_head") != code_head
        or queue.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
    ):
        raise Phase05TruthError("horizons_queue_parent_mismatch")
    commitment_path = planning_root / HORIZONS_QUEUE_COMMITMENT
    if not commitment_path.is_file():
        raise Phase05TruthError("horizons_queue_not_committed_before_horizons")
    commitment = _read(commitment_path)
    _require_record_digest(commitment)
    if (
        commitment.get("queue_sha256") != queue["queue_sha256"]
        or commitment.get("code_head") != code_head
        or commitment.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or commitment.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or commitment.get("skybot_results_sha256") != queue.get("skybot_results_sha256")
        or commitment.get("candidate_outputs_not_used") is not True
    ):
        raise Phase05TruthError("horizons_queue_commitment_mismatch")
    canonical = subprocess.run(
        ["git", "-C", str(planning_root), "show", f"HEAD:{HORIZONS_QUEUE_COMMITMENT}"],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout
    if canonical != commitment_path.read_bytes():
        raise Phase05TruthError("horizons_queue_commitment_not_remote_canonical")
    skybot_commit = _read_remote_planning_record(planning_root, SKYBOT_RESULTS_COMMITMENT)
    _require_record_digest(skybot_commit)
    if skybot_commit.get("skybot_queue_sha256") != queue.get(
        "skybot_queue_sha256"
    ) or skybot_commit.get("skybot_results_sha256") != queue.get("skybot_results_sha256"):
        raise Phase05TruthError("horizons_queue_skybot_parent_not_canonical")
    binding_path = planning_root / TRUTH_BINDING
    binding = _read(binding_path)
    _require_record_digest(binding)
    binding_bytes = subprocess.run(
        ["git", "-C", str(planning_root), "show", f"HEAD:{TRUTH_BINDING}"],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout
    if (
        binding_bytes != binding_path.read_bytes()
        or binding.get("code_head") != code_head
        or binding.get("horizons_queue_sha256") != queue["queue_sha256"]
        or binding.get("skybot_results_sha256") != skybot_commit.get("skybot_results_sha256")
        or binding.get("skybot_results_commitment_sha256")
        != hashlib.sha256((planning_root / SKYBOT_RESULTS_COMMITMENT).read_bytes()).hexdigest()
    ):
        raise Phase05TruthError("horizons_truth_binding_mismatch")
    source_bytes, source_evidence = load_i41_observatory_source(root)
    ledger = _read_budget(root, gate["freeze_b"])
    if ledger.get("horizons_results_sha256"):
        inventory = _read(root / TRUTH_INVENTORY_PATH)
        if (
            inventory.get("record_sha256")
            != _sha({k: v for k, v in inventory.items() if k != "record_sha256"})
            or inventory.get("record_sha256") != ledger["horizons_results_sha256"]
        ):
            raise Phase05TruthError("sealed_truth_inventory_hash_mismatch")
        return inventory
    results_path = root / TRUTH_ROOT / "horizons-results-progress.json"
    results = []
    client = _new_client(root, ledger)
    try:
        for item in queue["ordered_requests"]:
            prior = next(
                (
                    x
                    for x in ledger["requests"]
                    if x["request_sha256"] == item["request"]["request_sha256"]
                ),
                None,
            )
            if prior is not None and prior.get("status") == "failed":
                results.append(
                    {
                        "ordinal": item["ordinal"],
                        "window_id": item["window_id"],
                        "object_number": item["object_number"],
                        "status": "failed",
                        "error": prior["error"],
                        "evidence": prior.get("transport_evidence"),
                    }
                )
                continue
            if prior is not None and prior.get("status") == "reserved_before_transport":
                cache = (
                    root / RAW_TRUTH_ROOT / "requests" / f"{item['request']['request_sha256']}.json"
                )
                if not cache.is_file() or cache.is_symlink():
                    results.append(
                        {
                            "ordinal": item["ordinal"],
                            "window_id": item["window_id"],
                            "object_number": item["object_number"],
                            "status": "failed",
                            "error": "interrupted_request_reservation_without_reusable_response",
                            "budget_reservation_remains_charged": True,
                        }
                    )
                    continue
            elif prior is not None and prior.get("status") == "complete":
                cache = (
                    root / RAW_TRUTH_ROOT / "requests" / f"{item['request']['request_sha256']}.json"
                )
                if not cache.is_file() or cache.is_symlink():
                    results.append(
                        {
                            "ordinal": item["ordinal"],
                            "window_id": item["window_id"],
                            "object_number": item["object_number"],
                            "status": "failed",
                            "error": "previously_completed_request_cache_missing_no_repeat_allowed",
                        }
                    )
                    continue
            elif prior is None:
                _reserve_request_row(root, ledger, "horizons", item)
            if ledger.get("last_request_started_epoch") is not None:
                time.sleep(
                    max(0.0, 1.0 - (time.time() - float(ledger["last_request_started_epoch"])))
                )
            started_epoch = time.time()
            started = time.monotonic()
            evidence_start = len(client.evidence)
            params = [(str(k), str(v)) for k, v in item["request"]["params"]]
            try:
                path, evidence = client.get(item["request"]["url"], params)
                if path is None:
                    raise Phase05TruthError("horizons_response_body_missing")
                body = path.read_bytes()
                observer = require_horizons_observer(
                    body, source_bytes=source_bytes, source_evidence=source_evidence
                )
                times = [_time_for_stamp(stamp) for stamp in item["times_utc"]]
                ephemeris = parse_horizons_ephemeris(
                    body, expected_number=int(item["object_number"]), requested_utc=times
                )
                elapsed = time.monotonic() - started
                if prior is None or prior.get("status") == "reserved_before_transport":
                    _settle(root, ledger, "horizons", item, evidence, None, elapsed, started_epoch)
                results.append(
                    {
                        "ordinal": item["ordinal"],
                        "window_id": item["window_id"],
                        "object_number": item["object_number"],
                        "status": "complete",
                        "request_sha256": item["request"]["request_sha256"],
                        "evidence": evidence,
                        "response_artifact": {
                            "path": evidence.get("response_path") or evidence.get("path"),
                            "sha256": evidence.get("response_sha256") or evidence.get("sha256"),
                            "size_bytes": evidence.get(
                                "response_size_bytes", evidence.get("size_bytes")
                            ),
                            "request_sha256": item["request"]["request_sha256"],
                        },
                        "observer_metadata": observer,
                        "ephemeris": ephemeris,
                    }
                )
            except Phase05TruthError:
                raise
            except (TruthRequestError, OSError, ValueError, TypeError, KeyError) as error:
                new_evidence = client.evidence[evidence_start:]
                if not new_evidence:
                    # Keep the request's prior reservation charged. A later
                    # request's response must never be mistaken for this one.
                    raise Phase05TruthError(
                        "horizons_request_failed_without_its_own_transport_evidence"
                    ) from error
                evidence = new_evidence[-1]
                elapsed = time.monotonic() - started
                if prior is None or prior.get("status") == "reserved_before_transport":
                    _settle(
                        root,
                        ledger,
                        "horizons",
                        item,
                        evidence,
                        f"{type(error).__name__}:{error}",
                        elapsed,
                        started_epoch,
                    )
                results.append(
                    {
                        "ordinal": item["ordinal"],
                        "window_id": item["window_id"],
                        "object_number": item["object_number"],
                        "status": "failed",
                        "error": f"{type(error).__name__}:{str(error)[:500]}",
                        "evidence": evidence,
                    }
                )
            _write(
                results_path,
                {
                    "schema_name": "phase05_horizons_results_progress",
                    "schema_version": 1,
                    "horizons_queue_sha256": queue["queue_sha256"],
                    "results": results.copy(),
                },
            )
    finally:
        client.close()
    inventory = _build_truth_inventory(root, gate["freeze_a"], queue, results, planning_root)
    inventory["created_at_utc"] = _now()
    inventory["resource_ledger"] = {
        key: ledger[key]
        for key in (
            "skybot_logical_requests",
            "horizons_logical_requests",
            "attempt_count",
            "source_response_bytes",
            "truth_active_seconds",
            "pre_truth_source_response_bytes",
            "pre_truth_campaign_active_seconds",
            "requests",
            "limits",
        )
    }
    inventory["record_sha256"] = _sha(inventory)
    _write(root / TRUTH_INVENTORY_PATH, inventory)
    ledger["horizons_results_sha256"] = inventory["record_sha256"]
    _write(root / RESOURCE_LEDGER_PATH, ledger)
    return inventory


def _prepared_window(
    root: Path, window: dict, products: dict, rows: dict
) -> tuple[list, list, list[dict]]:
    from indoria.experiments.workflow import _crop_set

    prepared = []
    for exposure in window.get("preparation", {}).get("exposures", []):
        eid = str(exposure["exposure_id"])
        row = rows.get(str(exposure["metadata_identity"]))
        science = products.get((str(window["window_id"]), eid, "science"))
        mask = products.get((str(window["window_id"]), eid, "mask"))
        if row is None or science is None or mask is None:
            raise Phase05TruthError("prepared_window_source_identity_missing")
        for artifact in (science, mask):
            path = root / artifact["path"]
            if path.is_symlink() or sha256_file(path) != (
                artifact.get("sha256"),
                artifact.get("size_bytes"),
            ):
                raise Phase05TruthError("prepared_window_product_hash_mismatch")
        prepared.append(
            prepare_exposure(root / science["path"], root / mask["path"], row, exposure_id=eid)
        )
    if len(prepared) != 6:
        raise Phase05TruthError("prepared_window_does_not_have_six_products")
    cropped, transforms = _crop_set(prepared, ROI_PIXELS)
    return prepared, cropped, transforms


def _canonical_truth_rows(
    root: Path, window: dict, horizon_item: dict, prepared: list, cropped: list
) -> tuple[list[dict], dict]:
    index = horizon_item["time_indices"]["midpoint"]
    mids = [horizon_item["ephemeris"][int(i)] for i in index]
    appearances = []
    geometric, unmasked, uncertainty_ok = [], [], []
    requested_midpoint_stamps = [
        horizon_item["times_utc"][int(index)] for index in horizon_item["time_indices"]["midpoint"]
    ]
    if len(requested_midpoint_stamps) != len(prepared):
        raise Phase05TruthError("horizons_midpoint_time_index_count_mismatch")
    for idx, (exposure, crop, prediction) in enumerate(zip(prepared, cropped, mids, strict=True)):
        midpoint_stamp = _utc_midpoint_from_tai_mjd(exposure.midpoint_tai_mjd)
        expected_midpoint_stamp = requested_midpoint_stamps[idx]
        midpoint_delta_seconds = abs(
            (
                _time_for_stamp(midpoint_stamp).tai - _time_for_stamp(expected_midpoint_stamp).tai
            ).to_value(u.s)
        )
        if midpoint_delta_seconds > 0.001:
            raise Phase05TruthError("prepared_midpoint_differs_from_frozen_horizons_time")
        x, y = crop.wcs.world_to_pixel_values(
            float(prediction["ra_deg"]), float(prediction["dec_deg"])
        )
        finite = math.isfinite(float(x)) and math.isfinite(float(y))
        inside = (
            finite
            and ROI_MARGIN_PIXELS <= float(x) <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS
            and ROI_MARGIN_PIXELS <= float(y) <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS
        )
        if inside:
            ix, iy = round(float(x)), round(float(y))
            mask_good = (
                0 <= iy < crop.mask.shape[0]
                and 0 <= ix < crop.mask.shape[1]
                and not bool(crop.mask[iy, ix])
            )
        else:
            ix = iy = None
            mask_good = False
        major = prediction.get("ellipse_major_3sigma_arcsec")
        if major is None:
            axes = [prediction.get("ra_3sigma_arcsec"), prediction.get("dec_3sigma_arcsec")]
            try:
                major = max(float(v) for v in axes if v is not None and math.isfinite(float(v)))
            except (TypeError, ValueError):
                major = None
        try:
            major = float(major) if major is not None else None
            formal_ok = (
                major is not None and math.isfinite(major) and 0 <= major <= MAX_TRUTH_3SIGMA_ARCSEC
            )
        except (TypeError, ValueError):
            major, formal_ok = None, False
        usable = bool(mask_good)
        geometric.append(bool(inside))
        unmasked.append(usable)
        uncertainty_ok.append(bool(formal_ok))
        row = dict(prediction)
        row.update(
            {"exposure_id": exposure.exposure_id, "time_tai_mjd": float(exposure.midpoint_tai_mjd)}
        )
        appearances.append(
            {
                "exposure_id": exposure.exposure_id,
                "midpoint_utc": expected_midpoint_stamp,
                "midpoint_prediction": row,
                "geometry": {
                    "x_roi": float(x) if finite else None,
                    "y_roi": float(y) if finite else None,
                    "inside_20px_margin": bool(inside),
                    "rounded_pixel": [ix, iy] if ix is not None else None,
                    "unmasked": bool(mask_good),
                    "formal_3sigma_major_arcsec": major,
                    "formal_uncertainty_ok": bool(formal_ok),
                },
            }
        )
    usable_indices = [i for i, ok in enumerate(unmasked) if ok]
    span = (
        (
            prepared[max(usable_indices)].midpoint_tai_mjd
            - prepared[min(usable_indices)].midpoint_tai_mjd
        )
        * 1440.0
        if usable_indices
        else 0.0
    )
    speeds = _fit_speed(
        mids, [Time(float(x.midpoint_tai_mjd), format="mjd", scale="tai") for x in prepared]
    )
    mags = [
        float(x["predicted_v"])
        for x in mids
        if x.get("predicted_v") is not None and math.isfinite(float(x["predicted_v"]))
    ]
    predicted_v = float(np.median(mags)) if mags else None
    formal_indices = [
        i
        for i, (usable, formal) in enumerate(zip(unmasked, uncertainty_ok, strict=True))
        if usable and formal
    ]
    formal_span = (
        (
            prepared[max(formal_indices)].midpoint_tai_mjd
            - prepared[min(formal_indices)].midpoint_tai_mjd
        )
        * 1440.0
        if formal_indices
        else 0.0
    )
    reasons = []
    if len(usable_indices) < MIN_USABLE_APPEARANCES:
        reasons.append("fewer_than_four_unmasked_central_roi_appearances")
    if span < MIN_USABLE_SPAN_MINUTES:
        reasons.append("unmasked_truth_span_under_20_minutes")
    if not MIN_SPEED_ARCSEC_MIN <= speeds[0] <= MAX_SPEED_ARCSEC_MIN:
        reasons.append("truth_speed_outside_0_3_to_30_arcsec_per_minute")
    if predicted_v is None or predicted_v > MAX_V_MAG:
        reasons.append("median_predicted_v_missing_or_above_21_5")
    if len(formal_indices) < MIN_USABLE_APPEARANCES or formal_span < MIN_USABLE_SPAN_MINUTES:
        reasons.append("fewer_than_four_unmasked_roi_appearances_with_1arcsec_formal_3sigma")
    truth_record = {
        "object_number": int(horizon_item["object_number"]),
        "exposures": appearances,
        "eligibility": {
            "geometrically_usable": unmasked,
            "geometric_roi_flags": geometric,
            "formal_uncertainty_flags": uncertainty_ok,
            "usable_span_minutes": float(span),
            "formal_uncertainty_span_minutes": float(formal_span),
            "usable_appearances": len(usable_indices),
            "formal_uncertainty_usable_appearances": len(formal_indices),
            "median_predicted_v": predicted_v,
            "fit_speed_arcsec_min": speeds[0],
            "fit_velocity_east_north_arcsec_min": speeds[1],
            "eligible": not reasons,
            "rejection_reasons": reasons,
        },
    }
    return mids, truth_record


def _fit_speed(rows: list[dict], times: list[Time]) -> tuple[float, list[float]]:
    from astropy.coordinates import SkyCoord, SkyOffsetFrame

    if len(rows) != len(times) or len(rows) < 2:
        raise Phase05TruthError("truth_motion_fit_input_invalid")
    coords = SkyCoord(
        ra=[float(x["ra_deg"]) for x in rows] * u.deg,
        dec=[float(x["dec_deg"]) for x in rows] * u.deg,
        frame="icrs",
    )
    origin = SkyCoord(ra=coords.ra[0], dec=coords.dec[0], frame="icrs")
    offsets = coords.transform_to(SkyOffsetFrame(origin=origin))
    xy = np.column_stack((offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)))
    minute = np.asarray([(x.tai - times[0].tai).to_value(u.min) for x in times], dtype=float)
    design = np.column_stack((minute, np.ones(len(minute))))
    fit, *_ = np.linalg.lstsq(design, xy, rcond=None)
    return float(np.hypot(fit[0, 0], fit[0, 1])), [float(fit[0, 0]), float(fit[0, 1])]


def _build_truth_inventory(
    root: Path, freeze_a: dict, queue: dict, horizons_results: list[dict], planning_root: Path
) -> dict:
    products, rows = _load_products(root, freeze_a)
    windows_by_id = {x["window_id"]: x for x in freeze_a["ordered_windows"]}
    requests_by_ordinal = {x["ordinal"]: x for x in queue["ordered_requests"]}
    results_by_ordinal = {x["ordinal"]: x for x in horizons_results}
    requests_by_window: dict[str, list[dict]] = {}
    for item in queue["ordered_requests"]:
        requests_by_window.setdefault(item["window_id"], []).append(item)
    object_windows_by_ordinal = {}
    for window_id, window_requests in requests_by_window.items():
        window = windows_by_id[window_id]
        complete_requests = [
            item
            for item in window_requests
            if results_by_ordinal.get(item["ordinal"], {}).get("status") == "complete"
        ]
        if complete_requests:
            prepared, cropped, _transforms = _prepared_window(root, window, products, rows)
        for item in window_requests:
            ordinal = item["ordinal"]
            result = results_by_ordinal.get(ordinal)
            if result is None or result.get("status") != "complete":
                object_windows_by_ordinal[ordinal] = {
                    "window_id": item["window_id"],
                    "object_number": item["object_number"],
                    "truth_status": "unavailable",
                    "failure": None if result is None else result.get("error"),
                    "horizons_request_sha256": item["request"]["request_sha256"],
                }
                continue
            result_copy = dict(item)
            result_copy["ephemeris"] = result["ephemeris"]
            _, truth_record = _canonical_truth_rows(root, window, result_copy, prepared, cropped)
            case_id = hashlib.sha256(
                f"{item['window_id']}:{item['object_number']}".encode()
            ).hexdigest()[:24]
            truth_record.update(
                {
                    "case_id": case_id,
                    "window_id": item["window_id"],
                    "object_number": int(item["object_number"]),
                    "observer_metadata": result["observer_metadata"],
                    "horizons_source": result["response_artifact"],
                    "skybot_source": item.get("skybot_response_artifact"),
                    "horizons_request_sha256": item["request"]["request_sha256"],
                    "skybot_screening": item["screening"],
                }
            )
            object_windows_by_ordinal[ordinal] = {
                "case_id": case_id,
                "window_id": item["window_id"],
                "window_ordinal": item["window_ordinal"],
                "object_number": int(item["object_number"]),
                "truth_status": "complete",
                "truth_record": truth_record,
                "horizons_request_sha256": item["request"]["request_sha256"],
                "eligibility": truth_record["eligibility"],
            }
        if complete_requests:
            del prepared, cropped, _transforms
    object_windows = [object_windows_by_ordinal[ordinal] for ordinal in sorted(requests_by_ordinal)]
    screening = json.loads(json.dumps(queue["screening_by_window"]))
    skybot_queue = _read(root / SKYBOT_QUEUE_PATH)
    skybot_results = _read(root / SKYBOT_RESULTS_PATH)
    skybot_request_by_window = {item["window_id"]: item for item in skybot_queue.get("queue", [])}
    skybot_result_by_window = {
        item["window_id"]: item for item in skybot_results.get("results", [])
    }
    results_by_request = {
        (item.get("window_id"), item.get("object_number")): item for item in horizons_results
    }
    for window_id, row in screening.items():
        skybot_request = skybot_request_by_window.get(window_id, {})
        skybot_result = skybot_result_by_window.get(window_id, {})
        row["skybot_request_sha256"] = skybot_request.get("request", {}).get("request_sha256")
        row["skybot_status"] = skybot_result.get("status", "not_queried_geometry_unavailable")
        row["skybot_response_sha256"] = skybot_result.get("response_artifact", {}).get("sha256")
        planned = requests_by_window.get(window_id, [])
        complete = sum(
            results_by_request.get((window_id, item["object_number"]), {}).get("status")
            == "complete"
            for item in planned
        )
        failed = sum(
            results_by_request.get((window_id, item["object_number"]), {}).get("status")
            != "complete"
            for item in planned
        )
        row["horizons_requests_planned"] = len(planned)
        row["horizons_requests_completed"] = int(complete)
        row["horizons_requests_failed"] = int(failed)
        row["horizons_requests"] = [
            {
                "ordinal": item["ordinal"],
                "object_number": item["object_number"],
                "request_sha256": item["request"]["request_sha256"],
                "status": results_by_request.get((window_id, item["object_number"]), {}).get(
                    "status", "missing_result"
                ),
                "response_sha256": results_by_request.get((window_id, item["object_number"]), {})
                .get("response_artifact", {})
                .get("sha256"),
            }
            for item in planned
        ]
        row["coverage_partial"] = bool(
            row.get("coverage_partial") or failed or (planned and complete != len(planned))
        )
    return {
        "schema_name": "phase05_truth_inventory",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "plan_sha256": PLAN_SHA256,
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "coordinator_verification_sha256": COORDINATOR_RECORD_SHA256,
        "skybot_queue_sha256": queue["skybot_queue_sha256"],
        "skybot_results_sha256": skybot_results.get("record_sha256"),
        "horizons_queue_sha256": queue["queue_sha256"],
        "screening_by_window": screening,
        "object_windows": object_windows,
        "observer": {"skybot": "I41", "horizons": "I41@399"},
        "scoring_constants": {
            "primary_radius_arcsec": 2.0,
            "diagnostic_radius_arcsec": 1.0 / 3.0,
            "min_members": 4,
            "min_purity": 0.8,
            "min_span_minutes": 20.0,
        },
        "catalog_coverage_partial_where_overflow_or_failed": True,
    }


def reparse_horizons_offline(root: Path, planning_root: Path, *, code_head: str) -> dict:
    """Rebuild truth inventory from the already-sealed Horizons response corpus.

    This correction path deliberately has no transport client and never changes
    the request ledger or retained request/response progress. It exists for the
    governed pre-scoring midpoint projection repair only.
    """
    gate = _verify_gate(root, planning_root, require_code_head=code_head)
    if (root / TRUTH_INVENTORY_PATH).exists() or (root / SCORING_ATTEMPT_PATH).exists():
        raise Phase05TruthError("offline_horizons_reparse_requires_unscored_unsealed_inventory")
    if (root / SCORE_PATH).exists():
        raise Phase05TruthError("offline_horizons_reparse_score_already_exists")

    queue = _read(root / HORIZONS_QUEUE_PATH)
    if queue.get("queue_sha256") != _sha(
        {key: value for key, value in queue.items() if key != "queue_sha256"}
    ):
        raise Phase05TruthError("horizons_queue_digest_mismatch")
    if queue.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256:
        raise Phase05TruthError("horizons_queue_parent_mismatch")
    if (root / HORIZONS_QUEUE_PATH).is_symlink():
        raise Phase05TruthError("horizons_queue_symlink_rejected")

    queue_commit = _read_remote_planning_record(planning_root, HORIZONS_QUEUE_COMMITMENT)
    _require_record_digest(queue_commit)
    queue_file_sha, queue_size = sha256_file(root / HORIZONS_QUEUE_PATH)
    if (
        queue_commit.get("horizons_queue_sha256") != queue["queue_sha256"]
        or queue_commit.get("horizons_queue_file_sha256") != queue_file_sha
        or queue_commit.get("horizons_queue_size_bytes") != queue_size
        or queue_commit.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or queue_commit.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or queue_commit.get("horizons_requests_performed_at_freeze") != 0
    ):
        raise Phase05TruthError("offline_horizons_queue_commitment_mismatch")

    truth_binding = _read_remote_planning_record(planning_root, TRUTH_BINDING)
    _require_record_digest(truth_binding)
    if (
        truth_binding.get("code_head") != queue.get("code_head")
        or truth_binding.get("horizons_queue_sha256") != queue["queue_sha256"]
        or truth_binding.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or truth_binding.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or truth_binding.get("truth_requests_performed_at_binding") != 0
    ):
        raise Phase05TruthError("offline_horizons_original_binding_mismatch")

    response_commit = _read_remote_planning_record(planning_root, HORIZONS_RESPONSE_COMMITMENT)
    _require_record_digest(response_commit)
    failure_record = _read_remote_planning_record(planning_root, HORIZONS_BUILD_FAILURE_RECORD)
    _require_record_digest(failure_record)
    if (
        response_commit.get("status") != "immutable_responses_sealed_before_parser_correction"
        or response_commit.get("scorer_entered") is not False
        or response_commit.get("scorer_invocations") != 0
        or response_commit.get("truth_inventory_sealed") is not False
        or response_commit.get("request_code_head") != queue.get("code_head")
        or response_commit.get("horizons_queue_sha256") != queue["queue_sha256"]
        or response_commit.get("response_body_count") != 236
        or response_commit.get("result_count") != 236
        or response_commit.get("result_status_counts") != {"complete": 236, "failed": 0}
        or response_commit.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or response_commit.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or failure_record.get("response_corpus_commitment_sha256")
        != response_commit.get("record_sha256")
        or failure_record.get("score_artifact_exists") is not False
        or failure_record.get("score_attempt_exists") is not False
        or failure_record.get("horizons_requests_completed") != 236
        or failure_record.get("horizons_requests_failed") != 0
        or failure_record.get("source_requests_repeated_after_failure") != 0
    ):
        raise Phase05TruthError("offline_horizons_response_corpus_or_failure_record_mismatch")

    progress_path = root / HORIZONS_PROGRESS_PATH
    if progress_path.is_symlink() or sha256_file(progress_path) != (
        response_commit.get("results_progress_file_sha256"),
        response_commit.get("results_progress_size_bytes"),
    ):
        raise Phase05TruthError("offline_horizons_progress_parent_hash_mismatch")
    progress = _read(progress_path)
    if (
        progress.get("horizons_queue_sha256") != queue["queue_sha256"]
        or not isinstance(progress.get("results"), list)
        or len(progress["results"]) != 236
    ):
        raise Phase05TruthError("offline_horizons_progress_queue_mismatch")

    ledger_path = root / RESOURCE_LEDGER_PATH
    if ledger_path.is_symlink() or sha256_file(ledger_path) != (
        response_commit.get("resource_ledger_file_sha256"),
        response_commit.get("resource_ledger_size_bytes"),
    ):
        raise Phase05TruthError("offline_horizons_ledger_parent_hash_mismatch")
    ledger = _read(ledger_path)
    _validate_resource_ledger(ledger)
    if (
        ledger.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or ledger.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or ledger.get("skybot_logical_requests") != 22
        or ledger.get("horizons_logical_requests") != 236
        or ledger.get("attempt_count") != 258
        or len(ledger.get("requests", [])) != 258
        or any(row.get("status") != "complete" for row in ledger.get("requests", []))
        or ledger.get("source_response_bytes")
        != response_commit.get("resource_totals", {}).get("source_response_bytes")
        or ledger.get("truth_active_seconds")
        != response_commit.get("resource_totals", {}).get("truth_active_seconds")
    ):
        raise Phase05TruthError("offline_horizons_cumulative_ledger_mismatch")

    skybot_commit = _read_remote_planning_record(planning_root, SKYBOT_RESULTS_COMMITMENT)
    _require_record_digest(skybot_commit)
    skybot_queue_commit = _read_remote_planning_record(planning_root, SKYBOT_COMMITMENT)
    _require_record_digest(skybot_queue_commit)
    skybot_results_path = root / SKYBOT_RESULTS_PATH
    if skybot_results_path.is_symlink() or sha256_file(skybot_results_path) != (
        skybot_commit.get("results_file_sha256"),
        skybot_commit.get("results_file_size_bytes"),
    ):
        raise Phase05TruthError("offline_horizons_skybot_results_file_mismatch")
    skybot_queue_path = root / SKYBOT_QUEUE_PATH
    if skybot_queue_path.is_symlink() or sha256_file(skybot_queue_path) != (
        skybot_queue_commit.get("queue_file_sha256"),
        skybot_queue_commit.get("queue_file_size_bytes"),
    ):
        raise Phase05TruthError("offline_horizons_skybot_queue_file_mismatch")
    if (
        response_commit.get("skybot_queue_sha256") != skybot_commit.get("skybot_queue_sha256")
        or response_commit.get("skybot_results_sha256")
        != skybot_commit.get("skybot_results_sha256")
        or truth_binding.get("skybot_results_sha256") != skybot_commit.get("skybot_results_sha256")
    ):
        raise Phase05TruthError("offline_horizons_skybot_parent_mismatch")

    manifest = response_commit.get("response_manifest")
    ordered = queue.get("ordered_requests")
    if (
        not isinstance(manifest, list)
        or not isinstance(ordered, list)
        or len(manifest) != 236
        or len(ordered) != 236
    ):
        raise Phase05TruthError("offline_horizons_manifest_or_queue_count_mismatch")
    manifest_by_ordinal = {row.get("ordinal"): row for row in manifest}
    ledger_by_request = {row.get("request_sha256"): row for row in ledger["requests"]}
    source_bytes, source_evidence = load_i41_observatory_source(root)
    reparsed_results = []
    result_manifest = []
    for index, item in enumerate(ordered):
        progress_row = progress["results"][index]
        ordinal = item.get("ordinal")
        request = item.get("request", {})
        request_sha = request.get("request_sha256")
        manifest_row = manifest_by_ordinal.get(ordinal)
        ledger_row = ledger_by_request.get(request_sha)
        if (
            ordinal != index
            or progress_row.get("ordinal") != ordinal
            or progress_row.get("window_id") != item.get("window_id")
            or progress_row.get("object_number") != item.get("object_number")
            or progress_row.get("request_sha256") != request_sha
            or progress_row.get("status") != "complete"
            or manifest_row is None
            or manifest_row.get("window_id") != item.get("window_id")
            or manifest_row.get("object_number") != item.get("object_number")
            or manifest_row.get("request_sha256") != request_sha
            or manifest_row.get("status") != "complete"
            or manifest_row.get("http_status") != 200
            or ledger_row is None
            or ledger_row.get("service") != "horizons"
            or ledger_row.get("status") != "complete"
            or ledger_row.get("window_id") != item.get("window_id")
            or ledger_row.get("object_number") != item.get("object_number")
            or ledger_row.get("ordinal") != ordinal
            or ledger_row.get("request") != request
        ):
            raise Phase05TruthError("offline_horizons_request_identity_or_ledger_mismatch")
        manifest_attempts = manifest_row.get("attempts")
        ledger_attempts = ledger_row.get("transport_evidence", {}).get("attempts")
        if (
            not isinstance(manifest_attempts, list)
            or not isinstance(ledger_attempts, list)
            or len(manifest_attempts) != 1
            or len(manifest_attempts) != len(ledger_attempts)
            or any(
                any(
                    manifest_attempt.get(key) != ledger_attempt.get(key)
                    for key in ("attempt", "bytes", "elapsed_seconds", "status")
                )
                for manifest_attempt, ledger_attempt in zip(
                    manifest_attempts, ledger_attempts, strict=True
                )
            )
        ):
            raise Phase05TruthError("offline_horizons_attempt_manifest_mismatch")
        artifact = progress_row.get("response_artifact")
        relative = Path(str(artifact.get("path", ""))) if isinstance(artifact, dict) else Path(".")
        if (
            not isinstance(artifact, dict)
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.name != "response"
            or relative.parent.name != manifest_row.get("response_sha256")
            or relative.parts
            != (
                "data",
                "raw",
                "phase05-truth-v1",
                "sha256",
                manifest_row.get("response_sha256"),
                "response",
            )
        ):
            raise Phase05TruthError("offline_horizons_response_path_invalid")
        body_path = root / relative
        path_parts = [
            root / Path(*relative.parts[:index]) for index in range(1, len(relative.parts))
        ]
        if any(path.is_symlink() for path in path_parts) or body_path.is_symlink():
            raise Phase05TruthError("offline_horizons_response_symlink_rejected")
        body = body_path.read_bytes()
        body_sha = hashlib.sha256(body).hexdigest()
        body_size = len(body)
        if (
            body_sha != manifest_row.get("response_sha256")
            or body_size != manifest_row.get("response_size_bytes")
            or body_sha != artifact.get("sha256")
            or body_size != artifact.get("size_bytes")
            or body_size > MAX_RESPONSE_BYTES
            or artifact.get("request_sha256") != request_sha
            or ledger_row.get("response_body_sha256") != body_sha
            or ledger_row.get("response_body_size_bytes") != body_size
            or ledger_row.get("transport_evidence", {}).get("response_sha256") != body_sha
            or ledger_row.get("transport_evidence", {}).get("response_size_bytes") != body_size
        ):
            raise Phase05TruthError("offline_horizons_response_hash_or_size_mismatch")
        observer = require_horizons_observer(
            body, source_bytes=source_bytes, source_evidence=source_evidence
        )
        requested_utc = [_time_for_stamp(stamp) for stamp in item["times_utc"]]
        ephemeris = parse_horizons_ephemeris(
            body, expected_number=int(item["object_number"]), requested_utc=requested_utc
        )
        reparsed_results.append(
            {
                "ordinal": ordinal,
                "window_id": item["window_id"],
                "object_number": item["object_number"],
                "status": "complete",
                "request_sha256": request_sha,
                "evidence": progress_row.get("evidence"),
                "response_artifact": {
                    "path": relative.as_posix(),
                    "sha256": body_sha,
                    "size_bytes": body_size,
                    "request_sha256": request_sha,
                },
                "observer_metadata": observer,
                "ephemeris": ephemeris,
            }
        )
        result_manifest.append(
            {
                "ordinal": ordinal,
                "request_sha256": request_sha,
                "response_sha256": body_sha,
                "response_size_bytes": body_size,
                "ephemeris_rows": len(ephemeris),
            }
        )

    deterministic_results_sha = _sha(reparsed_results)
    reparse = {
        "schema_name": "phase05_horizons_offline_reparse",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "original_request_code_head": response_commit.get("request_code_head"),
        "corrected_code_head": code_head,
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "horizons_queue_sha256": queue["queue_sha256"],
        "response_corpus_commitment_sha256": response_commit["record_sha256"],
        "original_failure_record_sha256": failure_record["record_sha256"],
        "progress_file_sha256": response_commit["results_progress_file_sha256"],
        "resource_ledger_file_sha256": response_commit["resource_ledger_file_sha256"],
        "resource_accounting_unchanged": True,
        "source_requests_repeated": 0,
        "result_count": len(reparsed_results),
        "all_results_complete": len(reparsed_results) == 236,
        "response_manifest": result_manifest,
        "parsed_results_sha256": deterministic_results_sha,
        "results": reparsed_results,
    }
    reparse["record_sha256"] = _sha(reparse)
    _write(root / HORIZONS_REPARSE_PATH, reparse)

    inventory = _build_truth_inventory(
        root, gate["freeze_a"], queue, reparsed_results, planning_root
    )
    inventory["created_at_utc"] = _now()
    inventory["offline_reparse_record_sha256"] = reparse["record_sha256"]
    inventory["horizons_response_corpus_commitment_sha256"] = response_commit["record_sha256"]
    inventory["original_inventory_failure_record_sha256"] = failure_record["record_sha256"]
    inventory["resource_ledger"] = {
        key: ledger[key]
        for key in (
            "skybot_logical_requests",
            "horizons_logical_requests",
            "attempt_count",
            "source_response_bytes",
            "truth_active_seconds",
            "pre_truth_source_response_bytes",
            "pre_truth_campaign_active_seconds",
            "requests",
            "limits",
        )
    }
    inventory["resource_ledger_file_sha256"] = response_commit["resource_ledger_file_sha256"]
    inventory["record_sha256"] = _sha(inventory)
    _write(root / TRUTH_INVENTORY_PATH, inventory)
    return {
        "truth_inventory_sha256": inventory["record_sha256"],
        "offline_reparse_sha256": reparse["record_sha256"],
        "parsed_results_sha256": deterministic_results_sha,
        "horizons_requests_repeated": 0,
        "horizons_requests_reparsed": len(reparsed_results),
        "resource_ledger_file_sha256": response_commit["resource_ledger_file_sha256"],
    }


def _load_candidate_tables(root: Path, freeze_b: dict) -> tuple[list[dict], dict]:
    candidates = []
    all_tracklets = {}
    for frozen in freeze_b["ordered_cases"]:
        if frozen.get("status") != "success":
            continue
        by_kind = {item.get("kind"): item for item in frozen.get("artifacts", [])}
        if not {"candidates", "tracklets"} <= set(by_kind):
            raise Phase05TruthError("successful_freeze_b_case_missing_candidate_or_tracklet_table")
        loaded = {}
        for kind in ("candidates", "tracklets"):
            descriptor = by_kind[kind]
            path = root / descriptor["path"]
            if path.is_symlink() or sha256_file(path) != (
                descriptor["sha256"],
                descriptor["size_bytes"],
            ):
                raise Phase05TruthError(f"freeze_b_{kind}_artifact_hash_mismatch")
            value = json.loads(path.read_text("utf-8"))
            if not isinstance(value, dict):
                raise Phase05TruthError(f"freeze_b_{kind}_artifact_not_object")
            loaded[kind] = value
        candidates.append(
            {
                "window_id": frozen["window_id"],
                "candidate_table": loaded["candidates"],
                "tracklet_table": loaded["tracklets"],
            }
        )
        for tracklet in loaded["tracklets"].get("tracklets", []):
            tracklet_id = str(tracklet["tracklet_id"])
            prior = all_tracklets.get(tracklet_id)
            if prior is not None and prior != tracklet:
                raise Phase05TruthError("conflicting_frozen_tracklet_identity")
            all_tracklets[tracklet_id] = tracklet
    return candidates, all_tracklets


def _safe_summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "median": None, "rms": None, "p95": None}
    arr = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "median": float(np.median(arr)),
        "rms": float(np.sqrt(np.mean(arr**2))),
        "p95": float(np.quantile(arr, 0.95)),
    }


def _unit_sphere(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = np.deg2rad([ra_deg, dec_deg])
    return np.asarray([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def _spherical_quad_area_deg2(points: list[tuple[float, float]]) -> float:
    if len(points) != 4:
        raise Phase05TruthError("common_roi_polygon_must_have_four_vertices")
    a, b, c, d = [_unit_sphere(ra, dec) for ra, dec in points]

    def triangle_area(first: np.ndarray, second: np.ndarray, third: np.ndarray) -> float:
        numerator = abs(float(np.dot(first, np.cross(second, third))))
        denominator = 1.0 + float(
            np.dot(first, second) + np.dot(second, third) + np.dot(third, first)
        )
        return 2.0 * math.atan2(numerator, denominator)

    steradians = triangle_area(a, b, c) + triangle_area(a, c, d)
    return steradians * (180.0 / math.pi) ** 2


def _common_area_time_metrics(root: Path, freeze_a: dict, freeze_b: dict) -> dict:
    """Measure fixed-grid common usable footprint without using candidates."""
    products, rows = _load_products(root, freeze_a)
    successful_ids = {
        row["window_id"] for row in freeze_b["ordered_cases"] if row.get("status") == "success"
    }
    windows = []
    for window in freeze_a["ordered_windows"]:
        try:
            prepared, cropped, _ = _prepared_window(root, window, products, rows)
            anchor = cropped[0]
            valid_count = 0
            edge = ROI_PIXELS - ROI_MARGIN_PIXELS
            for y0 in range(ROI_MARGIN_PIXELS, edge, 64):
                y1 = min(edge, y0 + 64)
                yy, xx = np.mgrid[y0:y1, ROI_MARGIN_PIXELS:edge]
                sky = anchor.wcs.pixel_to_world_values(xx, yy)
                common = np.ones(xx.shape, dtype=bool)
                for frame in cropped:
                    px, py = frame.wcs.world_to_pixel_values(*sky)
                    finite = np.isfinite(px) & np.isfinite(py)
                    ix = np.clip(np.rint(np.where(finite, px, 0)).astype(int), 0, ROI_PIXELS - 1)
                    iy = np.clip(np.rint(np.where(finite, py, 0)).astype(int), 0, ROI_PIXELS - 1)
                    common &= (
                        finite
                        & (px >= ROI_MARGIN_PIXELS)
                        & (px <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS)
                        & (py >= ROI_MARGIN_PIXELS)
                        & (py <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS)
                        & ~frame.mask[iy, ix]
                    )
                valid_count += int(common.sum())
            vertices = [
                anchor.wcs.pixel_to_world_values(x, y)
                for x, y in (
                    (ROI_MARGIN_PIXELS, ROI_MARGIN_PIXELS),
                    (edge - 1, ROI_MARGIN_PIXELS),
                    (edge - 1, edge - 1),
                    (ROI_MARGIN_PIXELS, edge - 1),
                )
            ]
            polygon_area = _spherical_quad_area_deg2(
                [(float(ra), float(dec)) for ra, dec in vertices]
            )
            fraction = valid_count / float((edge - ROI_MARGIN_PIXELS) ** 2)
            area = polygon_area * fraction
            mids = [float(x.midpoint_tai_mjd) for x in prepared]
            span_hours = max(0.0, (max(mids) - min(mids)) * 24.0)
            shutter_seconds = sum(float(x.exposure_seconds) for x in prepared)
            windows.append(
                {
                    "window_id": window["window_id"],
                    "status": "measured",
                    "successful_blind_window": window["window_id"] in successful_ids,
                    "usable_common_roi_solid_angle_sqdeg": area,
                    "unmasked_common_reference_pixels": valid_count,
                    "common_reference_pixel_count": int((edge - ROI_MARGIN_PIXELS) ** 2),
                    "common_masked_fraction": 1.0 - fraction,
                    "first_to_last_midpoint_hours": span_hours,
                    "square_degree_hours": area * span_hours,
                    "summed_six_exposure_shutter_seconds": shutter_seconds,
                }
            )
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            windows.append(
                {
                    "window_id": window["window_id"],
                    "status": "unavailable",
                    "reason": f"{type(error).__name__}:{str(error)[:300]}",
                    "successful_blind_window": window["window_id"] in successful_ids,
                }
            )
    planned = [x for x in windows if x["status"] == "measured"]
    realized = [x for x in planned if x["successful_blind_window"]]
    return {
        "method": "fixed central ROI WCS spherical quadrilateral times common valid unmasked reference-grid fraction and first-to-last midpoint span",
        "windows": windows,
        "planned_measured_windows": len(planned),
        "realized_successful_windows": len(realized),
        "planned_square_degree_hours": float(sum(x["square_degree_hours"] for x in planned)),
        "realized_square_degree_hours": float(sum(x["square_degree_hours"] for x in realized)),
        "realized_usable_shutter_seconds": float(
            sum(x["summed_six_exposure_shutter_seconds"] for x in realized)
        ),
    }


def _phase05_case_summary(case: dict) -> dict:
    """Return a validated workload summary, allowing frozen null summaries only."""
    if "summary" not in case:
        raise Phase05TruthError("freeze_b_case_summary_missing")
    summary = case["summary"]
    if summary is None:
        return {}
    if not isinstance(summary, dict):
        raise Phase05TruthError("freeze_b_case_summary_not_object")
    return summary


def _phase05_window_workload_entry(case: dict, table: dict | None) -> dict:
    """Project frozen per-window workload without inventing data for failures."""
    summary = _phase05_case_summary(case)
    detections = [] if table is None else table["candidate_table"].get("detections", [])
    tracks = [] if table is None else table["tracklet_table"].get("tracklets", [])
    return {
        "ordinal": case["ordinal"],
        "window_id": case["window_id"],
        "execution_status": case["status"],
        "failure_code": case.get("failure_code"),
        "failure_stage": case.get("failure_stage"),
        "raw_detections": len(detections),
        "eligible_detections": sum(x.get("eligible") is True for x in detections),
        "stationary_groups": len(
            [] if table is None else table["candidate_table"].get("stationary_groups", [])
        ),
        "accepted_tracklets": len(tracks),
        "linker_counters": summary.get("linker_counts", {}),
        "runtime_seconds": case.get("execution_provenance", {}).get("elapsed_seconds"),
        "peak_rss_bytes": case.get("execution_provenance", {}).get("peak_rss_bytes"),
    }


def _phase05_linker_totals(cases: list[dict]) -> dict:
    totals = Counter()
    for case in cases:
        summary = _phase05_case_summary(case)
        for key, value in summary.get("linker_counts", {}).items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                totals[key] += value
    return dict(totals)


def _phase05_campaign_skybot_numbered_identities(results: dict) -> set[int]:
    """Return numbered IDs from raw parser rows, respecting unavailable rows.

    The raw parser schema uses ``number``. A failed/unavailable request has
    ``hits: null`` and contributes no returned rows; complete responses must
    carry a list. Malformed raw identities fail closed.
    """
    rows = results.get("results")
    if not isinstance(rows, list):
        raise Phase05TruthError("skybot_results_rows_not_array")
    identities: set[int] = set()
    for window in rows:
        if not isinstance(window, dict):
            raise Phase05TruthError("skybot_result_window_not_object")
        hits = window.get("hits")
        if window.get("status") == "unavailable" and hits is None:
            continue
        if not isinstance(hits, list):
            raise Phase05TruthError("skybot_result_hits_not_array")
        for item in hits:
            if not isinstance(item, dict) or "number" not in item:
                raise Phase05TruthError("raw_skybot_hit_number_missing")
            raw_number = item["number"]
            if not isinstance(raw_number, int) or isinstance(raw_number, bool) or raw_number <= 0:
                raise Phase05TruthError("raw_skybot_hit_number_invalid")
            identities.add(raw_number)
    return identities


def _phase05_screened_distinct_object_total(screening_by_window: dict) -> int:
    """Sum observed per-window distinct counts, preserving unavailable coverage.

    The frozen schema uses a null count only for ``geometry_unavailable``;
    that row contributes no observed IDs, while its unavailable status remains
    present in the inventory and Phase 06 coverage record.
    """
    if not isinstance(screening_by_window, dict):
        raise Phase05TruthError("truth_inventory_screening_not_object")
    total = 0
    for screen in screening_by_window.values():
        if not isinstance(screen, dict):
            raise Phase05TruthError("truth_inventory_screen_not_object")
        count = screen.get("distinct_numbered_objects")
        if screen.get("status") == "geometry_unavailable" and count is None:
            continue
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise Phase05TruthError("truth_inventory_distinct_numbered_count_invalid")
        total += count
    return total


def _score_frozen_campaign(root: Path, freeze_a: dict, freeze_b: dict, inventory: dict) -> dict:
    """Apply the accepted Phase 03 matching/recovery semantics to frozen Phase 05 outputs."""
    candidate_tables, _tracklet_index = _load_candidate_tables(root, freeze_b)
    truth_cases = []
    for item in inventory["object_windows"]:
        if item.get("truth_status") != "complete":
            continue
        record = item["truth_record"]
        truth_cases.append(
            {
                "case_id": record["case_id"],
                "window_id": item["window_id"],
                "object_number": int(item["object_number"]),
                "strata": [freeze_a["ordered_windows"][item["window_ordinal"]]["stratum"]],
                "truth_record": record,
                "truth_rows": [exposure["midpoint_prediction"] for exposure in record["exposures"]],
                "execution": "failed",
            }
        )
    match_maps = _detection_match_maps(truth_cases, candidate_tables)
    cases_by_window: dict[str, list[dict]] = {}
    for case in truth_cases:
        cases_by_window.setdefault(case["window_id"], []).append(case)
    link_by_window = {
        window_id: _tracklet_edges_for_window(
            cases, [x for x in candidate_tables if x["window_id"] == window_id], match_maps
        )
        for window_id, cases in sorted(cases_by_window.items())
    }
    object_rows = []
    all_residuals = []
    all_velocity_vectors = []
    raw_match_count = eligible_match_count = diagnostic_third_count = 0
    tracklet_member_support = 0
    recovered_cases = 0
    for case in truth_cases:
        record = case["truth_record"]
        link = link_by_window[case["window_id"]]
        exposure_flags = record["eligibility"]["geometrically_usable"]
        usable_ids = {
            row["exposure_id"]
            for row, good in zip(case["truth_rows"], exposure_flags, strict=True)
            if good
        }
        raw = [
            v
            for v in match_maps["raw"].values()
            if v["case_id"] == case["case_id"] and v["exposure_id"] in usable_ids
        ]
        eligible = [
            v
            for v in match_maps["eligible"].values()
            if v["case_id"] == case["case_id"] and v["exposure_id"] in usable_ids
        ]
        raw_match_count += len(raw)
        eligible_match_count += len(eligible)
        all_residuals.extend(
            float(np.linalg.norm(_offset_east_north_arcsec(value["truth"], value["detection"])))
            for value in eligible
        )
        link_rows = link["case_tracklets"].get(case["case_id"], [])
        tracklet_member_support += sum(int(row["matched_member_count"]) for row in link_rows)
        all_velocity_vectors.extend(
            row
            for row in link_rows
            if row.get("velocity_residual_east_north_arcsec_min") is not None
        )
        recovered = any(row["recovered"] for row in link_rows)
        recovered_cases += int(recovered)
        object_rows.append(
            {
                "case_id": case["case_id"],
                "window_id": case["window_id"],
                "object_number": case["object_number"],
                "eligibility": record["eligibility"],
                "truth_appearances": len(case["truth_rows"]),
                "geometrically_usable_appearances": len(usable_ids),
                "raw_matched_appearances": len(raw),
                "post_stationarity_matched_appearances": len(eligible),
                "tracklet_member_support": sum(
                    int(row["matched_member_count"]) for row in link_rows
                ),
                "recovered": recovered,
                "tracklets": link_rows,
            }
        )
    # The 1/3-arcsec diagnostic is evaluated on the same truth/output pairs,
    # with the same per-exposure global one-to-one assignment.
    truths_by_key: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    for case in truth_cases:
        for truth in case["truth_rows"]:
            truths_by_key.setdefault((case["window_id"], str(truth["exposure_id"])), []).append(
                (case, truth)
            )
    tables_by_key: dict[tuple[str, str], list[dict]] = {}
    for table in candidate_tables:
        for exposure_id in {
            str(x["exposure_id"]) for x in table["candidate_table"].get("detections", [])
        }:
            tables_by_key.setdefault((table["window_id"], exposure_id), []).extend(
                x
                for x in table["candidate_table"].get("detections", [])
                if str(x["exposure_id"]) == exposure_id
            )
    for key, pairs in truths_by_key.items():
        [x[1] for x in pairs]
        detections = {x["detection_id"]: x for x in tables_by_key.get(key, [])}
        if detections:
            stationary_ids = set().union(
                *(
                    set(item["candidate_table"].get("stationary_detection_ids", []))
                    for item in candidate_tables
                    if item["window_id"] == key[0]
                )
            )
            eligible_dets = [
                x
                for x in detections.values()
                if x.get("eligible") is True
                and x.get("stationary_group_id") is None
                and x["detection_id"] not in stationary_ids
            ]
            usable_truth_rows = [
                row
                for case, row in pairs
                if case["truth_record"]["eligibility"]["geometrically_usable"][
                    next(
                        i
                        for i, candidate in enumerate(case["truth_rows"])
                        if candidate["exposure_id"] == row["exposure_id"]
                    )
                ]
            ]
            diagnostic_third_count += len(
                match_detections(
                    usable_truth_rows,
                    eligible_dets,
                    1.0 / 3.0,
                )["matches"]
            )
    total_raw = sum(len(x["candidate_table"].get("detections", [])) for x in candidate_tables)
    total_eligible = sum(
        sum(bool(d.get("eligible")) for d in x["candidate_table"].get("detections", []))
        for x in candidate_tables
    )
    stationary_groups = sum(
        len(x["candidate_table"].get("stationary_groups", [])) for x in candidate_tables
    )
    total_tracklets = sum(len(x["tracklet_table"].get("tracklets", [])) for x in candidate_tables)
    tracklet_statuses = Counter()
    for table in candidate_tables:
        window_id = table["window_id"]
        link = link_by_window.get(
            window_id,
            {"tracklets": {}, "alternatives": {}, "assignments": {}},
        )
        for tracklet in table["tracklet_table"].get("tracklets", []):
            status, _ = _tracklet_phase06_status(str(tracklet["tracklet_id"]), {window_id: link})
            tracklet_statuses[status] += 1
    output_by_window = {row["window_id"]: row for row in candidate_tables}
    window_workload = []
    for case in freeze_b["ordered_cases"]:
        table = output_by_window.get(case["window_id"])
        window_workload.append(_phase05_window_workload_entry(case, table))
    residual_arr = np.asarray(all_residuals, dtype=float)
    velocity_matrix = _velocity_residual_matrix(all_velocity_vectors)
    speed_errors = [
        row["speed_error_arcsec_min"]
        for row in all_velocity_vectors
        if row.get("speed_error_arcsec_min") is not None
    ]
    direction_errors = [
        row["direction_error_deg"]
        for row in all_velocity_vectors
        if row.get("direction_error_deg") is not None
    ]
    linker_totals = _phase05_linker_totals(freeze_b["ordered_cases"])
    skybot_numbered_identities = _phase05_campaign_skybot_numbered_identities(
        _read(root / SKYBOT_RESULTS_PATH)
    )
    area_time = _common_area_time_metrics(root, freeze_a, freeze_b)
    ledger = _read(root / RESOURCE_LEDGER_PATH)
    score = {
        "schema_name": "phase05_blind_field_score",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "truth_inventory_sha256": inventory["record_sha256"],
        "matching": {
            "primary_radius_arcsec": 2.0,
            "diagnostic_radius_arcsec": 1.0 / 3.0,
            "global_one_to_one": True,
        },
        "recovery": {"minimum_members": 4, "minimum_purity": 0.8, "minimum_span_minutes": 20.0},
        "funnel": {
            "skybot_returned_numbered_rows": sum(
                int(x.get("skybot_rows", 0)) for x in inventory["screening_by_window"].values()
            ),
            "skybot_distinct_numbered_objects": _phase05_screened_distinct_object_total(
                inventory["screening_by_window"]
            ),
            "skybot_distinct_numbered_object_identities_campaign": len(skybot_numbered_identities),
            "skybot_geometrically_plausible_objects": sum(
                int(x.get("plausible_objects", 0))
                for x in inventory["screening_by_window"].values()
            ),
            "horizons_requests": len(inventory["object_windows"]),
            "horizons_failed_requests": sum(
                x.get("truth_status") != "complete" for x in inventory["object_windows"]
            ),
            "horizons_confirmed_object_windows": sum(
                x.get("truth_status") == "complete" for x in inventory["object_windows"]
            ),
            "eligible_object_windows": sum(
                x.get("truth_status") == "complete"
                and x.get("eligibility", {}).get("eligible") is True
                for x in inventory["object_windows"]
            ),
            "distinct_horizons_confirmed_objects": len(
                {
                    int(x["object_number"])
                    for x in inventory["object_windows"]
                    if x.get("truth_status") == "complete"
                }
            ),
            "usable_truth_appearances": sum(
                int(x.get("eligibility", {}).get("usable_appearances", 0))
                for x in inventory["object_windows"]
                if x.get("truth_status") == "complete"
            ),
            "raw_matched_appearances": raw_match_count,
            "post_stationarity_matched_appearances": eligible_match_count,
            "diagnostic_1_3_arcsec_matches": diagnostic_third_count,
            "tracklet_member_support": tracklet_member_support,
            "ambiguous_qualifying_associations": sum(
                bool(row.get("qualifying_alternative_truth_ids") and row.get("ambiguous"))
                for object_row in object_rows
                for row in object_row["tracklets"]
            ),
            "recovered_object_windows": recovered_cases,
            "distinct_recovered_objects": len(
                {x["object_number"] for x in object_rows if x["recovered"]}
            ),
        },
        "operational": {
            "blind_windows": len(freeze_b["ordered_cases"]),
            "blind_successes": freeze_b["success_count"],
            "blind_failures_or_unavailable": freeze_b["failure_count"],
            "raw_detections": total_raw,
            "eligible_detections": total_eligible,
            "stationary_groups": stationary_groups,
            "accepted_tracklets": total_tracklets,
            "windows": window_workload,
            "linker_counters": linker_totals,
            "tracklet_member_support": tracklet_member_support,
            "candidate_output_bytes": freeze_b["resource_totals"]["output_bytes"],
            "runtime_seconds": freeze_b["resource_totals"]["new_active_seconds"],
            "maximum_window_rss_bytes": freeze_b["resource_totals"]["max_window_rss_bytes"],
            "accepted_tracklet_association_status_counts": dict(tracklet_statuses),
            "planned_realized_area_time": area_time,
            "accepted_tracklets_per_realized_square_degree_hour": (
                float(
                    tracklet_statuses["matched_known"]
                    + tracklet_statuses["ambiguous_association"]
                    + tracklet_statuses["unmatched"]
                )
                / area_time["realized_square_degree_hours"]
                if area_time["realized_square_degree_hours"] > 0
                else None
            ),
            "unmatched_tracklets_per_realized_square_degree_hour": (
                float(tracklet_statuses["unmatched"]) / area_time["realized_square_degree_hours"]
                if area_time["realized_square_degree_hours"] > 0
                else None
            ),
            "unmatched_is_not_false_or_discovery": True,
        },
        "resource_ledger": {
            "skybot_logical_requests": int(ledger["skybot_logical_requests"]),
            "horizons_logical_requests": int(ledger["horizons_logical_requests"]),
            "truth_attempts_charged": int(ledger["attempt_count"]),
            "new_truth_source_response_bytes": int(ledger["source_response_bytes"]),
            "cumulative_campaign_source_response_bytes": int(
                PRE_TRUTH_SOURCE_BYTES + ledger["source_response_bytes"]
            ),
            "truth_active_seconds": float(ledger["truth_active_seconds"]),
            "cumulative_campaign_active_seconds": float(
                ledger["pre_truth_campaign_active_seconds"] + ledger["truth_active_seconds"]
            ),
        },
        "astrometry": {
            "matched_residual_count": len(residual_arr),
            "median_arcsec": float(np.median(residual_arr)) if len(residual_arr) else None,
            "rms_arcsec": float(np.sqrt(np.mean(residual_arr**2))) if len(residual_arr) else None,
            "p95_arcsec": float(np.quantile(residual_arr, 0.95)) if len(residual_arr) else None,
            "velocity_residual_count": len(velocity_matrix),
            "velocity_rms_arcsec_min": float(np.sqrt(np.mean(np.sum(velocity_matrix**2, axis=1))))
            if len(velocity_matrix)
            else None,
            "velocity_speed_error_median_arcsec_min": float(np.median(speed_errors))
            if speed_errors
            else None,
            "velocity_direction_error_median_deg": float(np.median(direction_errors))
            if direction_errors
            else None,
        },
        "object_windows": object_rows,
        "failures": [
            {
                "ordinal": x["ordinal"],
                "case_id": x["case_id"],
                "window_id": x["window_id"],
                "status": x["status"],
                "failure_code": x.get("failure_code"),
            }
            for x in freeze_b["ordered_cases"]
            if x["status"] != "success"
        ],
        "limitations": [
            "SkyBoT and Horizons coverage is bounded and is not an all-catalog completeness proof.",
            "Unmatched tracklets remain unresolved; they are not false positives, unknown objects, or discoveries.",
            "A failed or unavailable blind window remains in the unconditional denominator.",
        ],
    }
    score["record_sha256"] = _sha(score)
    return score


def _tracklet_phase06_status(tracklet_id: str, edges_by_window: dict) -> tuple[str, list]:
    alternatives = []
    for window_id, link in edges_by_window.items():
        if tracklet_id in link["tracklets"]:
            alternatives.extend(
                {"window_id": window_id, **item}
                for item in link["alternatives"].get(tracklet_id, [])
            )
    qualified = [
        item
        for item in alternatives
        if item.get("matched_members", 0) >= 4
        and item.get("purity", 0) >= 0.8
        and item.get("matched_span_minutes", 0) >= 20
    ]
    assigned = [
        truth_id
        for link in edges_by_window.values()
        for truth_id, assigned_tracklet in link["assignments"].items()
        if assigned_tracklet == tracklet_id
    ]
    if len(assigned) == 1 and len(qualified) == 1:
        return "matched_known", alternatives
    if alternatives:
        return "ambiguous_association", alternatives
    return "unmatched", alternatives


def _phase06_association_status(
    tracklet_id: str, edges_by_window: dict, coverage: dict
) -> tuple[str, list]:
    status, alternatives = _tracklet_phase06_status(tracklet_id, edges_by_window)
    if status == "unmatched" and coverage.get("coverage_partial", True):
        return "truth_unavailable", alternatives
    return status, alternatives


def _build_phase06_handoff(root: Path, freeze_b: dict, inventory: dict, score: dict) -> dict:
    candidate_tables, _all_tracklets = _load_candidate_tables(root, freeze_b)
    detections_by_id = {
        detection["detection_id"]: detection
        for table in candidate_tables
        for detection in table["candidate_table"].get("detections", [])
    }
    cases = []
    for item in inventory["object_windows"]:
        if item.get("truth_status") == "complete":
            record = item["truth_record"]
            cases.append(
                {
                    "case_id": record["case_id"],
                    "window_id": item["window_id"],
                    "object_number": item["object_number"],
                    "truth_record": record,
                    "truth_rows": [x["midpoint_prediction"] for x in record["exposures"]],
                    "execution": "failed",
                }
            )
    maps = _detection_match_maps(cases, candidate_tables)
    by_window = {}
    for case in cases:
        by_window.setdefault(case["window_id"], []).append(case)
    links = {
        w: _tracklet_edges_for_window(
            cs, [x for x in candidate_tables if x["window_id"] == w], maps
        )
        for w, cs in by_window.items()
    }
    truth_cases_by_id = {
        case["case_id"]: {
            "object_number": case["object_number"],
            "window_id": case["window_id"],
        }
        for case in cases
    }
    coverage = inventory["screening_by_window"]
    by_case = {x["window_id"]: [] for x in inventory["object_windows"]}
    for item in inventory["object_windows"]:
        by_case.setdefault(item["window_id"], []).append(item)
    entries = []
    for case in freeze_b["ordered_cases"]:
        if case.get("status") != "success":
            continue
        kinds = {x["kind"]: x for x in case["artifacts"]}
        track_path = root / kinds["tracklets"]["path"]
        tracks = json.loads(track_path.read_text("utf-8")).get("tracklets", [])
        win_id = case["window_id"]
        window_links = links.get(win_id, {"tracklets": {}, "alternatives": {}, "assignments": {}})
        for track in tracks:
            track_id = str(track["tracklet_id"])
            window_coverage = coverage.get(win_id, {})
            status, alternatives = _phase06_association_status(
                track_id, {win_id: window_links}, window_coverage
            )
            assigned_truth_ids = sorted(
                truth_id
                for truth_id, assigned_tracklet in window_links["assignments"].items()
                if assigned_tracklet == track_id
            )
            members = [
                {
                    "detection_id": detection_id,
                    "exposure_id": detections_by_id.get(detection_id, {}).get("exposure_id"),
                    "position_icrs_deg": [
                        detections_by_id[detection_id].get("ra_deg"),
                        detections_by_id[detection_id].get("dec_deg"),
                    ]
                    if detection_id in detections_by_id
                    else None,
                    "time_tai_mjd": detections_by_id.get(detection_id, {}).get("time_tai_mjd"),
                    "covariance_east_north_arcsec2": detections_by_id.get(detection_id, {}).get(
                        "covariance_east_north_arcsec2"
                    ),
                }
                for detection_id in track.get("member_detection_ids", [])
            ]
            entries.append(
                {
                    "tracklet_id": track_id,
                    "window_id": win_id,
                    "case_id": case["case_id"],
                    "association_status": status,
                    "matched_known_object_windows": [
                        truth_cases_by_id[truth_id]
                        for truth_id in assigned_truth_ids
                        if truth_id in truth_cases_by_id
                    ],
                    "member_detection_ids": track.get("member_detection_ids", []),
                    "members": members,
                    "motion_fit": {
                        "velocity_east_north_arcsec_min": track.get(
                            "velocity_east_north_arcsec_min"
                        ),
                        "plane_origin_icrs_deg": track.get("plane_origin_icrs_deg"),
                    },
                    "parent_freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
                    "catalog_coverage": {
                        "skybot_status": window_coverage.get("status"),
                        "skybot_transport_status": window_coverage.get("skybot_status"),
                        "coverage_complete_for_frozen_service_contract": not window_coverage.get(
                            "coverage_partial", True
                        ),
                        "skybot_request_sha256": window_coverage.get("skybot_request_sha256"),
                        "skybot_response_sha256": window_coverage.get("skybot_response_sha256"),
                        "partial": window_coverage.get("coverage_partial", True),
                        "skybot_rows": window_coverage.get("skybot_rows"),
                        "overflow_objects": window_coverage.get("overflow_objects", []),
                        "horizons_requests_planned": window_coverage.get(
                            "horizons_requests_planned"
                        ),
                        "horizons_requests_completed": window_coverage.get(
                            "horizons_requests_completed"
                        ),
                        "horizons_requests_failed": window_coverage.get("horizons_requests_failed"),
                        "horizons_requests": window_coverage.get("horizons_requests", []),
                    },
                    "association_alternatives": alternatives,
                }
            )
    record = {
        "schema_name": "phase05_phase06_unmatched_tracklet_handoff",
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
        "truth_inventory_sha256": inventory["record_sha256"],
        "sealed_score_sha256": score["record_sha256"],
        "entries": entries,
        "status_counts": dict(Counter(x["association_status"] for x in entries)),
        "window_execution_status": [
            {
                "ordinal": case["ordinal"],
                "window_id": case["window_id"],
                "execution_status": case["status"],
                "failure_code": case.get("failure_code"),
                "failure_stage": case.get("failure_stage"),
                "freeze_b_result_sha256": case.get("result_sha256"),
                "tracklet_count": (
                    len(
                        json.loads(
                            (
                                root
                                / next(
                                    x["path"] for x in case["artifacts"] if x["kind"] == "tracklets"
                                )
                            ).read_text("utf-8")
                        ).get("tracklets", [])
                    )
                    if case.get("status") == "success"
                    else 0
                ),
            }
            for case in freeze_b["ordered_cases"]
        ],
        "novelty_investigation_performed": False,
        "phase06_search_performed": False,
        "limitations": [
            "No unmatched candidate was individually pursued, orbit-fit, searched against a second catalog, or manually ranked."
        ],
    }
    record["record_sha256"] = _sha(record)
    return record


def score_once(
    root: Path,
    planning_root: Path,
    *,
    code_head: str,
    command_argv: list[str] | None = None,
) -> dict:
    gate = _verify_gate(root, planning_root, require_code_head=code_head)
    inventory = _read(root / TRUTH_INVENTORY_PATH)
    if inventory.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256 or inventory.get(
        "record_sha256"
    ) != _sha({k: v for k, v in inventory.items() if k != "record_sha256"}):
        raise Phase05TruthError("truth_inventory_parent_or_digest_mismatch")
    inventory_commit = _read_remote_planning_record(planning_root, TRUTH_INVENTORY_COMMITMENT)
    _require_record_digest(inventory_commit)
    if (
        inventory_commit.get("truth_inventory_sha256") != inventory["record_sha256"]
        or inventory_commit.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or inventory_commit.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or inventory_commit.get("horizons_queue_sha256") != inventory.get("horizons_queue_sha256")
    ):
        raise Phase05TruthError("truth_inventory_commitment_parent_mismatch")
    scorer_freeze = _read_remote_planning_record(planning_root, SCORER_FREEZE_COMMITMENT)
    _require_record_digest(scorer_freeze)
    score_source_sha = sha256_file(root / "src/indoria/benchmark/score.py")[0]
    truth_source_sha = sha256_file(root / "src/indoria/phase05/truth.py")[0]
    if (
        scorer_freeze.get("status") != "frozen_before_scoring"
        or scorer_freeze.get("code_head") != code_head
        or scorer_freeze.get("freeze_a_file_sha256") != FREEZE_A_FILE_SHA256
        or scorer_freeze.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
        or scorer_freeze.get("truth_inventory_sha256") != inventory["record_sha256"]
        or scorer_freeze.get("score_source_sha256") != score_source_sha
        or scorer_freeze.get("truth_source_sha256") != truth_source_sha
        or scorer_freeze.get("phase02_config_sha256") != PHASE02_CONFIG_SHA256
        or scorer_freeze.get("allowed_scoring_invocations") != 1
        or scorer_freeze.get("skybot_queue_sha256") != inventory.get("skybot_queue_sha256")
        or scorer_freeze.get("horizons_queue_sha256") != inventory.get("horizons_queue_sha256")
        or scorer_freeze.get("skybot_results_sha256") != inventory.get("skybot_results_sha256")
        or scorer_freeze.get("matching_constants")
        != {
            "primary_radius_arcsec": 2.0,
            "diagnostic_radius_arcsec": 1.0 / 3.0,
            "minimum_members": 4,
            "minimum_purity": 0.8,
            "minimum_span_minutes": 20.0,
        }
        or scorer_freeze.get("blind_cases_rerun") is not False
        or scorer_freeze.get("candidate_substitution") is not False
    ):
        raise Phase05TruthError("scorer_freeze_or_code_identity_mismatch")
    _verify_all_blind_artifacts(root, gate["freeze_b"])
    if (root / SCORING_ATTEMPT_PATH).exists() or (root / SCORE_PATH).exists():
        raise Phase05TruthError("governed_scoring_attempt_already_entered")
    _write(
        root / SCORING_ATTEMPT_PATH,
        {
            "schema_name": "phase05_scoring_attempt",
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "entered_scorer_at_utc": _now(),
            "code_head": code_head,
            "command_argv": command_argv or [],
            "freeze_a_file_sha256": FREEZE_A_FILE_SHA256,
            "freeze_b_file_sha256": FREEZE_B_FILE_SHA256,
            "truth_inventory_sha256": inventory["record_sha256"],
            "status": "entered",
        },
    )
    try:
        score = _score_frozen_campaign(root, gate["freeze_a"], gate["freeze_b"], inventory)
    except Exception as error:
        attempt = _read(root / SCORING_ATTEMPT_PATH)
        attempt.update(
            {
                "status": "failed_after_scorer_entry",
                "error_type": type(error).__name__,
                "error": str(error)[:1000],
                "completed_at_utc": _now(),
            }
        )
        _write(root / SCORING_ATTEMPT_PATH, attempt)
        raise
    score["code_head"] = code_head
    score["scoring_attempt_path"] = SCORING_ATTEMPT_PATH.as_posix()
    score["record_sha256"] = _sha({k: v for k, v in score.items() if k != "record_sha256"})
    _write(root / SCORE_PATH, score)
    attempt = _read(root / SCORING_ATTEMPT_PATH)
    attempt.update(
        {"status": "success", "score_sha256": score["record_sha256"], "completed_at_utc": _now()}
    )
    _write(root / SCORING_ATTEMPT_PATH, attempt)
    handoff = _build_phase06_handoff(root, gate["freeze_b"], inventory, score)
    _write(root / PHASE06_HANDOFF_PATH, handoff)
    return {"score": score, "phase06_handoff": handoff}


def replay_score(root: Path, planning_root: Path, *, code_head: str) -> dict:
    """Recompute the sealed score projection without opening another attempt."""
    gate = _verify_gate(root, planning_root, require_code_head=code_head)
    inventory = _read(root / TRUTH_INVENTORY_PATH)
    sealed = _read(root / SCORE_PATH)
    attempt = _read(root / SCORING_ATTEMPT_PATH)
    score_commit = _read_remote_planning_record(planning_root, SCORE_COMMITMENT)
    _require_record_digest(score_commit)
    handoff_commit = _read_remote_planning_record(planning_root, PHASE06_HANDOFF_COMMITMENT)
    _require_record_digest(handoff_commit)
    if (
        attempt.get("status") != "success"
        or inventory.get("record_sha256")
        != _sha({k: v for k, v in inventory.items() if k != "record_sha256"})
        or sealed.get("record_sha256")
        != _sha({k: v for k, v in sealed.items() if k != "record_sha256"})
        or sealed.get("record_sha256") != attempt.get("score_sha256")
        or sealed.get("truth_inventory_sha256") != inventory.get("record_sha256")
        or sealed.get("code_head") != code_head
        or score_commit.get("sealed_score_sha256") != sealed.get("record_sha256")
        or score_commit.get("freeze_b_file_sha256") != FREEZE_B_FILE_SHA256
    ):
        raise Phase05TruthError("sealed_score_attempt_or_parent_invalid_for_replay")
    _verify_all_blind_artifacts(root, gate["freeze_b"])
    replay = _score_frozen_campaign(root, gate["freeze_a"], gate["freeze_b"], inventory)
    replay["code_head"] = code_head
    replay["scoring_attempt_path"] = SCORING_ATTEMPT_PATH.as_posix()
    replay["record_sha256"] = _sha({k: v for k, v in replay.items() if k != "record_sha256"})
    replay_handoff = _build_phase06_handoff(root, gate["freeze_b"], inventory, replay)
    stored_handoff = _read(root / PHASE06_HANDOFF_PATH)
    return {
        "score_sha256": replay["record_sha256"],
        "score_matches_sealed": replay["record_sha256"] == sealed["record_sha256"],
        "handoff_sha256": replay_handoff["record_sha256"],
        "handoff_matches_sealed": replay_handoff["record_sha256"]
        == stored_handoff.get("record_sha256")
        == handoff_commit.get("phase06_handoff_sha256"),
    }


def _verify_all_blind_artifacts(root: Path, freeze_b: dict) -> None:
    seen: dict[str, tuple[str, int]] = {}
    artifact_descriptor_count = 0
    result_record_count = 0
    bundle_count = 0
    for case in freeze_b["ordered_cases"]:
        descriptors = list(case.get("artifacts", []))
        artifact_descriptor_count += len(descriptors)
        if case.get("result_path") and case.get("result_sha256"):
            result_record_count += 1
            descriptors.append({"path": case["result_path"], "sha256": case["result_sha256"]})
        if case.get("bundle"):
            bundle_count += 1
            descriptors.append(case["bundle"])
        for descriptor in descriptors:
            relative = Path(descriptor["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise Phase05TruthError("freeze_b_output_path_not_relative")
            path = root / relative
            if path.is_symlink():
                raise Phase05TruthError("freeze_b_output_symlink_rejected")
            identity = sha256_file(path)
            expected = (descriptor.get("sha256"), descriptor.get("size_bytes", identity[1]))
            if identity != expected:
                raise Phase05TruthError("freeze_b_output_artifact_hash_mismatch")
            previous = seen.get(relative.as_posix())
            if previous is not None and previous != identity:
                raise Phase05TruthError("freeze_b_duplicate_output_artifact_conflict")
            seen[relative.as_posix()] = identity
    if (
        artifact_descriptor_count != 236
        or result_record_count != 24
        or bundle_count != 22
        or len(seen) != 282
    ):
        raise Phase05TruthError("freeze_b_artifact_result_or_input_bundle_count_mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Governed Phase 05 post-freeze truth workflow")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--planning-root", type=Path, required=True, help="private planning repository checkout"
    )
    parser.add_argument("--code-head", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in (
        "build-skybot-queue",
        "run-skybot",
        "build-horizons-queue",
        "run-horizons",
        "reparse-horizons-offline",
        "score-once",
        "replay-score",
    ):
        sub.add_parser(command)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    planning_root = args.planning_root.resolve()
    if args.command == "build-skybot-queue":
        result = build_skybot_queue(root, planning_root, code_head=args.code_head)
        _write(root / SKYBOT_QUEUE_PATH, result)
        print(
            json.dumps(
                {
                    "queue_sha256": result["queue_sha256"],
                    "logical_requests": result["logical_request_count"],
                }
            )
        )
        return 0
    if args.command == "run-skybot":
        result = run_skybot(root, planning_root, code_head=args.code_head)
        print(
            json.dumps(
                {
                    "record_sha256": result["record_sha256"],
                    "successful_windows": sum(
                        x.get("status") == "complete" for x in result["results"]
                    ),
                    "failed_windows": sum(x.get("status") == "failed" for x in result["results"]),
                }
            )
        )
        return 0
    if args.command == "build-horizons-queue":
        result = build_horizons_queue(root, planning_root, code_head=args.code_head)
        _write(root / HORIZONS_QUEUE_PATH, result)
        print(
            json.dumps(
                {
                    "queue_sha256": result["queue_sha256"],
                    "logical_requests": result["logical_request_count"],
                }
            )
        )
        return 0
    if args.command == "run-horizons":
        result = run_horizons(root, planning_root, code_head=args.code_head)
        print(
            json.dumps(
                {
                    "truth_inventory_sha256": result["record_sha256"],
                    "horizons_requested": result["resource_ledger"].get(
                        "horizons_logical_requests"
                    ),
                    "complete_object_windows": sum(
                        x.get("truth_status") == "complete" for x in result["object_windows"]
                    ),
                }
            )
        )
        return 0
    if args.command == "reparse-horizons-offline":
        result = reparse_horizons_offline(root, planning_root, code_head=args.code_head)
        print(json.dumps(result))
        return 0
    if args.command == "replay-score":
        result = replay_score(root, planning_root, code_head=args.code_head)
        print(json.dumps(result))
        return 0 if result["score_matches_sealed"] and result["handoff_matches_sealed"] else 1
    result = score_once(
        root,
        planning_root,
        code_head=args.code_head,
        command_argv=[sys.argv[0], *sys.argv[1:]],
    )
    print(
        json.dumps(
            {
                "score_sha256": result["score"]["record_sha256"],
                "phase06_handoff_sha256": result["phase06_handoff"]["record_sha256"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
