"""Discovery-side window execution (runs inside the per-window worker process; no truth imports)."""

from __future__ import annotations

import json
import resource
import time
import traceback
from pathlib import Path

from indoria.discovery import records, stationary
from indoria.discovery.acquisition import AcquisitionError, acquire_window, difference_availability
from indoria.discovery.config import FROZEN
from indoria.discovery.frontend_a import run_arm_a
from indoria.discovery.frontend_b import run_arm_b
from indoria.discovery.operations import OPS
from indoria.discovery.packet import build_candidate_packet
from indoria.discovery.records import build_arm_payload, canonical, sha256_text
from indoria.discovery.registration import RegistrationError
from indoria.discovery.seal_io import seal_arm_output
from indoria.discovery.windows import truth_geometry
from indoria.images.preparation import prepare_exposure

TYPED_FAILURES = (RegistrationError, AcquisitionError)
ARMS = ("A", "B")
FIRST_PASS_RECORD = "acquired-products.first-pass.json"  # written only for a window deferred to the second pass


class ImmutableOutputError(RuntimeError):
    pass


def write_text(path: Path, text: str, *, readonly: bool = False) -> str:
    """Atomic (temp file + rename) so a crash never leaves a partial governed file; read-only files are never replaced."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.stat().st_mode & 0o222:  # governed outputs are written read-only and are never silently replaced
        raise ImmutableOutputError(f"{path} is a read-only governed output and cannot be overwritten")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():  # left by a crash: never governed content
        tmp.chmod(0o644)
        tmp.unlink()
    tmp.write_text(text)
    if readonly:
        tmp.chmod(0o444)
    os.replace(tmp, path)
    return sha256_text(text)


# ------------------------------------------------------------------------------------ worker ----
def failure_class_for(exc: BaseException) -> str:
    """Typed failure class of an exception raised after acquisition (operations.FAILURE_CLASSES)."""
    if type(exc).__name__ == "CapacityError":
        return "CAPACITY_FAILURE"
    if isinstance(exc, RegistrationError):
        return "PROCESSING_FAILURE"
    return "SOFTWARE_ERROR"


def _failed_payload(arm, wid, sha, exc, software_error, failure_class: str | None = None, status: str = "FAILED"):
    cls = failure_class or ("SOFTWARE_ERROR" if software_error else failure_class_for(exc))
    return {"arm": arm, "window_id": wid, "config_sha256": sha, "status": status, "usable_exposure_ids": [],
            "failure": {"type": type(exc).__name__, "message": str(exc)[:500], "software_error": software_error, "class": cls},
            "detections": [], "candidates": []}


def _geometry_json(prepared) -> dict:
    g = {x["exposure_id"]: x for x in truth_geometry(prepared)["exposures"]}
    exposures = []
    for e in sorted(prepared, key=lambda x: (x.midpoint_tai_mjd, x.exposure_id)):
        x = g[e.exposure_id]
        exposures.append({"exposure_id": e.exposure_id, "midpoint_tai_mjd": e.midpoint_tai_mjd, "midpoint_utc": x["midpoint_utc"],
                          "shape": list(e.image.shape), "wcs_header": e.wcs.to_header_string(relax=True), "truth_cone": x["truth_cone"]})
    return {"exposures": exposures}


def _resources(t_compute0: float, acquisition_wall: float) -> dict:
    """P4 ``wall_seconds`` is processing wall (preparation, both arms, packets) after acquisition finished; archive
    acquisition time (frozen backoff included) is recorded separately and bounded by its own frozen budget."""
    compute = time.monotonic() - t_compute0
    return {"wall_seconds": compute, "acquisition_wall_seconds": acquisition_wall, "total_wall_seconds": compute + acquisition_wall,
            "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def _acquisition_summary(acq: dict) -> dict:
    return {k: acq[k] for k in ("outcome", "failure_class", "decided_by", "wall_seconds", "required_phase_wall_seconds")}


def execute_window(window: dict, selection_sha: str, out: Path, fetch, cfg=FROZEN, *, acquisition_budget_seconds: float | None = None,
                   acquisition_clock=None, acquisition_pass: str | None = None) -> dict:
    """``acquisition_pass``: ``"first"`` leaves an ACQUISITION_UNAVAILABLE window unsealed for the deferred pass (revision 11);
    ``"deferred"`` retries it and always seals; ``None`` seals after a single acquisition (development tools and tests)."""
    wid = window["window_id"]
    wdir = Path(out) / "windows" / wid
    sha = cfg.sha256()
    result_record = {"window_id": wid, "arms": {}}
    sealed = Path(out) / "sealed"
    budget = OPS.window_acquisition_budget_seconds if acquisition_budget_seconds is None else acquisition_budget_seconds
    acq = acquire_window(window["rows"], wdir / "products", fetch, budget_seconds=budget,
                         **({"clock": acquisition_clock} if acquisition_clock is not None else {}))
    if acquisition_pass == "first" and acq["outcome"] == "ACQUISITION_UNAVAILABLE":
        write_text(wdir / FIRST_PASS_RECORD, canonical(acq), readonly=True)
        return {"window_id": wid, "deferred": True, "acquisition": _acquisition_summary(acq)}
    first = None
    if acquisition_pass == "deferred":  # refuses (FileNotFoundError) for any window the first sweep did not defer
        first = _acquisition_summary(json.loads((wdir / FIRST_PASS_RECORD).read_text()))
    write_text(wdir / "acquired-products.json", canonical(acq))
    result_record["acquisition"] = _acquisition_summary(acq)
    if first is not None:
        result_record["acquisition_passes"] = {"first": first, "deferred": _acquisition_summary(acq)}
    if acq["outcome"] != "ACQUIRED":
        # ACQUISITION_UNAVAILABLE (archive/network after the frozen policy) is an infrastructure state, never FAILED;
        # PRODUCT_ABSENT / INVALID_PRODUCT remain typed scientific/pipeline failures.
        exc = AcquisitionError(f"{acq['failure_class']}: {acq['decided_by']}")
        status = "ACQUISITION_UNAVAILABLE" if acq["outcome"] == "ACQUISITION_UNAVAILABLE" else "FAILED"
        for arm in ARMS:
            seal_arm_output(sealed, arm, wid, _failed_payload(arm, wid, sha, exc, False, acq["failure_class"], status=status), selection_sha)
            result_record["arms"][arm] = {"status": status, "failure": acq["failure_class"]}
        write_text(wdir / "worker-result.json", canonical(result_record))
        return result_record
    t0 = time.monotonic()
    provenance = acq["products"]
    try:
        prepared = []
        for row in window["rows"]:
            prod = provenance[row["expid"]]
            prepared.append(prepare_exposure(Path(prod["science"]["path"]), Path(prod["mask"]["path"]), row, exposure_id=row["expid"]))
        diff_paths, diff_reasons = difference_availability(acq)
        write_text(wdir / "geometry.json", canonical(_geometry_json(prepared)))
    except Exception as exc:  # preparation failure on acquired products: both arms fail, typed
        # preparation validates the FITS products (ValueError/OSError: malformed, inconsistent or unreadable product)
        invalid = isinstance(exc, (ValueError, OSError))
        typed = invalid or isinstance(exc, TYPED_FAILURES)
        cls = "INVALID_PRODUCT" if invalid else ("PROCESSING_FAILURE" if typed else "SOFTWARE_ERROR")
        for arm in ARMS:
            seal_arm_output(sealed, arm, wid, _failed_payload(arm, wid, sha, exc, not typed, cls), selection_sha)
            result_record["arms"][arm] = {"status": "FAILED", "failure": type(exc).__name__}
        write_text(wdir / "worker-result.json", canonical({**result_record, "traceback": traceback.format_exc()[-2000:]}))
        return result_record
    arm_results = {}
    for arm in ARMS:
        try:
            res = run_arm_a(prepared) if arm == "A" else run_arm_b(prepared, diff_paths, diff_reasons=diff_reasons)
            arm_results[arm] = res
        except Exception as exc:
            typed = isinstance(exc, TYPED_FAILURES) or type(exc).__name__ == "CapacityError"
            seal_arm_output(sealed, arm, wid, _failed_payload(arm, wid, sha, exc, not typed), selection_sha)
            result_record["arms"][arm] = {"status": "FAILED", "failure": type(exc).__name__, "class": failure_class_for(exc) if typed else "SOFTWARE_ERROR"}
    for arm, res in arm_results.items():
        if isinstance(res, dict):  # typed Arm-B-unavailable record (sealed so the truth gate stays complete)
            payload = {"arm": arm, "window_id": wid, "config_sha256": sha, "status": "ARM_B_UNAVAILABLE", "usable_exposure_ids": [],
                       "unavailable": res, "detections": [], "candidates": []}
            seal_arm_output(sealed, arm, wid, payload, selection_sha)
            result_record["arms"][arm] = {"status": "ARM_B_UNAVAILABLE"}
            continue
        payload = build_arm_payload(arm, wid, res)
        lookup = {d.detection_id: d for d in res.detections}
        packets, packet_errors, evidence = {}, [], {}
        for track in res.link.tracklets:
            row = records.candidate_row(track, lookup)
            try:
                # Arm-B archive products are Arm-B evidence only: an Arm-A packet (and so its P2 stationary evidence) never reads them
                summary = build_candidate_packet(prepared, res, row, wdir / "packets" / arm, diff_paths=diff_paths if arm == "B" else None)
                packets[row["candidate_id"]] = sha256_text(canonical(summary["rows"]))
                evidence[row["candidate_id"]] = stationary.evaluate(summary["rows"])
            except Exception as exc:  # packets are evidence only; the failure is recorded
                packet_errors.append({"candidate_id": row["candidate_id"], "error": repr(exc)})
                evidence[row["candidate_id"]] = stationary.not_evaluable(repr(exc))
        payload["packets"] = packets
        payload["packet_errors"] = packet_errors
        payload["stationary_evidence"] = {"rule": stationary.RULE_ID, "rule_sha256": stationary.RULE.sha256(), "candidates": evidence}
        payload["registration"] = res.registration
        payload["products"] = {eid: {kind: {k: v for k, v in p.items() if k not in ("path", "attempts")} for kind, p in prod.items()}
                               for eid, prod in provenance.items()}
        seal_arm_output(sealed, arm, wid, payload, selection_sha)
        result_record["arms"][arm] = {"status": "EXECUTED", "tiles_complete": res.coverage["complete_exactly_once"]}
    scratch = sum(f.stat().st_size for f in wdir.rglob("*") if f.is_file()) / 2**30
    result_record["resources"] = {**_resources(t0, acq["wall_seconds"]), "scratch_gib": scratch}
    write_text(wdir / "worker-result.json", canonical(result_record))
    return result_record
