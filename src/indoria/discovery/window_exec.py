"""Discovery-side window execution (runs inside the per-window worker process; no truth imports)."""

from __future__ import annotations

import resource
import time
import traceback
from pathlib import Path

from indoria.discovery import records
from indoria.discovery.acquisition import AcquisitionError, acquire_window
from indoria.discovery.config import FROZEN
from indoria.discovery.frontend_a import run_arm_a
from indoria.discovery.frontend_b import run_arm_b
from indoria.discovery.packet import build_candidate_packet
from indoria.discovery.records import build_arm_payload, canonical, sha256_text
from indoria.discovery.registration import RegistrationError
from indoria.discovery.seal_io import seal_arm_output
from indoria.discovery.windows import truth_geometry
from indoria.images.preparation import prepare_exposure

TYPED_FAILURES = (RegistrationError, AcquisitionError)
ARMS = ("A", "B")


class ImmutableOutputError(RuntimeError):
    pass


def write_text(path: Path, text: str, *, readonly: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.stat().st_mode & 0o222:  # governed outputs are written read-only and are never silently replaced
            raise ImmutableOutputError(f"{path} is a read-only governed output and cannot be overwritten")
        path.chmod(0o644)
    path.write_text(text)
    if readonly:
        path.chmod(0o444)
    return sha256_text(text)


# ------------------------------------------------------------------------------------ worker ----
def _failed_payload(arm, wid, sha, exc, software_error):
    return {"arm": arm, "window_id": wid, "config_sha256": sha, "status": "FAILED", "usable_exposure_ids": [],
            "failure": {"type": type(exc).__name__, "message": str(exc)[:500], "software_error": software_error},
            "detections": [], "candidates": []}


def _geometry_json(prepared) -> dict:
    g = truth_geometry(prepared)
    exposures = []
    for e in sorted(prepared, key=lambda x: (x.midpoint_tai_mjd, x.exposure_id)):
        exposures.append({"exposure_id": e.exposure_id, "midpoint_tai_mjd": e.midpoint_tai_mjd, "midpoint_utc": next(
            x["midpoint_utc"] for x in g["exposures"] if x["exposure_id"] == e.exposure_id),
            "shape": list(e.image.shape), "wcs_header": e.wcs.to_header_string(relax=True)})
    return {"center": g["center"], "radius_deg": g["radius_deg"], "exposures": exposures}


def execute_window(window: dict, selection_sha: str, out: Path, fetch, cfg=FROZEN) -> dict:
    wid = window["window_id"]
    wdir = Path(out) / "windows" / wid
    sha = cfg.sha256()
    t0 = time.monotonic()
    result_record = {"window_id": wid, "arms": {}}
    sealed = Path(out) / "sealed"
    try:
        provenance = acquire_window(window["rows"], wdir / "products", fetch)
        write_text(wdir / "acquired-products.json", canonical(provenance))
        prepared, diff_paths = [], {}
        for row in window["rows"]:
            prod = provenance[row["expid"]]
            prepared.append(prepare_exposure(Path(prod["science"]["path"]), Path(prod["mask"]["path"]), row, exposure_id=row["expid"]))
            if prod["difference"]["status"] == 200:
                diff_paths[row["expid"]] = Path(prod["difference"]["path"])
        write_text(wdir / "geometry.json", canonical(_geometry_json(prepared)))
    except Exception as exc:  # window-level acquisition/preparation failure: both arms fail, typed
        typed = isinstance(exc, TYPED_FAILURES)
        for arm in ARMS:
            seal_arm_output(sealed, arm, wid, _failed_payload(arm, wid, sha, exc, not typed), selection_sha)
            result_record["arms"][arm] = {"status": "FAILED", "failure": type(exc).__name__}
        write_text(wdir / "worker-result.json", canonical({**result_record, "traceback": traceback.format_exc()[-2000:]}))
        return result_record
    arm_results = {}
    for arm in ARMS:
        try:
            res = run_arm_a(prepared) if arm == "A" else run_arm_b(prepared, diff_paths)
            arm_results[arm] = res
        except Exception as exc:
            typed = isinstance(exc, TYPED_FAILURES) or type(exc).__name__ == "CapacityError"
            seal_arm_output(sealed, arm, wid, _failed_payload(arm, wid, sha, exc, not typed), selection_sha)
            result_record["arms"][arm] = {"status": "FAILED", "failure": type(exc).__name__}
    for arm, res in arm_results.items():
        if isinstance(res, dict):  # typed Arm-B-unavailable record (sealed so the truth gate stays complete)
            payload = {"arm": arm, "window_id": wid, "config_sha256": sha, "status": "ARM_B_UNAVAILABLE", "usable_exposure_ids": [],
                       "unavailable": res, "detections": [], "candidates": []}
            seal_arm_output(sealed, arm, wid, payload, selection_sha)
            result_record["arms"][arm] = {"status": "ARM_B_UNAVAILABLE"}
            continue
        payload = build_arm_payload(arm, wid, res)
        lookup = {d.detection_id: d for d in res.detections}
        packets, packet_errors = {}, []
        for track in res.link.tracklets:
            row = records.candidate_row(track, lookup)
            try:
                summary = build_candidate_packet(prepared, res, row, wdir / "packets" / arm, diff_paths=diff_paths)
                packets[row["candidate_id"]] = sha256_text(canonical(summary["rows"]))
            except Exception as exc:  # packets are evidence only; the failure is recorded
                packet_errors.append({"candidate_id": row["candidate_id"], "error": repr(exc)})
        payload["packets"] = packets
        payload["packet_errors"] = packet_errors
        payload["registration"] = res.registration
        payload["products"] = {eid: {kind: {k: v for k, v in p.items() if k != "path"} for kind, p in prod.items()}
                               for eid, prod in provenance.items()}
        seal_arm_output(sealed, arm, wid, payload, selection_sha)
        result_record["arms"][arm] = {"status": "EXECUTED", "tiles_complete": res.coverage["complete_exactly_once"]}
    scratch = sum(f.stat().st_size for f in wdir.rglob("*") if f.is_file()) / 2**30
    result_record["resources"] = {"wall_seconds": time.monotonic() - t0, "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                                  "scratch_gib": scratch}
    write_text(wdir / "worker-result.json", canonical(result_record))
    return result_record


