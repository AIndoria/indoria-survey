"""Pre-truth governed execution of the prospective benchmark (the ``execute`` half of the state machine).

metadata -> canonical pool -> deterministic selection -> selection seal -> per-window worker (product acquisition,
Arm A, Arm B or typed unavailable record, candidate packets, arm seals) -> verification that every arm record is sealed
-> blind visual products -> STOP with an immutable execute receipt. Every scientific parameter comes from the frozen
package or frozen code; nothing is supplied interactively. One process per window.

This module imports no truth, provider, scoring, acceptance, metrics, serendipity or TruthGate code (tested in a fresh
interpreter along the real ``execute`` command path). The truth-opening half lives in ``finalization``.

Execute -> review -> finalize handoff (verified by ``verify_execute_handoff`` at finalize):

* ``visual/VISUAL-STAGE-RECORD.json`` is written read-only. Its ``record_sha256`` is SHA-256 of
  ``json.dumps(record without "record_sha256", indent=1, sort_keys=True)`` and it carries the sealed-input identity
  (aggregate seal hash), selection SHA, freeze SHA, code commit, spec SHA and the window set.
* ``EXECUTE-RECEIPT.json`` is written read-only. It carries freeze SHA, code commit, selection SHA, aggregate arm-seal hash,
  visual-record hash, visual spec SHA, window set, ``blind_review_requested`` and an ``audit_prefix`` anchor
  (event count and chain head immediately before the stop event).
* every window gets a read-only ``windows/<id>/WINDOW-EXECUTION-SEAL.json`` written after its worker finished: it binds the
  window id, selection SHA, configuration SHA, the SHA-256 (or recorded absence) of ``geometry.json``, ``worker-result.json``
  and ``acquired-products.json``, both arm payload hashes and arm seal-file hashes, and carries a self-hash. The receipt holds
  ``window_seals_sha256``, the hash of the map window -> seal self-hash; finalize re-verifies all of it (and parses the
  truth-query context and P4 resources from the very bytes it hashed) at the handoff and again immediately before truth.
* the audit event ``execute_stopped_before_truth`` carries the receipt file SHA-256, so the receipt is part of the hash chain.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from indoria.discovery import metadata
from indoria.discovery.config import FROZEN
from indoria.discovery.governance import (  # noqa: F401
    TRUTH_EVENT_KINDS,
    Audit,
    AuditIntegrityError,
    AuthorisationError,
    GovernedRunStateError,
    HandoffIntegrityError,
    ReviewGateError,
    RuntimeIdentityError,
    TerminalStateError,
    assert_fresh_output_dir,
    assert_not_terminal,
    load_freeze,
    verify_audit_file,
    verify_runtime_identity,
)
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal, TruthSeparationError, seal_arm_output, verify_seal
from indoria.discovery.selection import SelectionRule, select_windows
from indoria.discovery.visual_spec import VISUAL
from indoria.discovery.window_exec import ARMS, TYPED_FAILURES, _failed_payload, execute_window, write_text  # noqa: F401

FINALIZE_STAGE_KINDS = ("adjudication_sealed", "finalize_start", "finalize_refused", "review_gate")
WINDOW_SEAL_NAME = "WINDOW-EXECUTION-SEAL.json"
WINDOW_SEAL_SCHEMA = "indoria-window-execution-seal-v1"
# every non-arm window file that finalize consumes (truth-query context from geometry; P4 resources from worker-result)
# or that the exploratory/visual stages read; a null hash records legitimate absence (e.g. no geometry for a failed window)
WINDOW_BOUND_FILES = ("geometry.json", "worker-result.json", "acquired-products.json")


def _receipt_path(out: Path) -> Path:
    return Path(out) / "EXECUTE-RECEIPT.json"


def visual_record_digest(record: dict) -> str:
    """Documented self-hash convention of VISUAL-STAGE-RECORD.json."""
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return sha256_text(json.dumps(body, indent=1, sort_keys=True))


def run_execute(out: Path, freeze_path: Path, authorisation_path: Path | None, *, metadata_transport,
                exposure_exclusions: dict, offline_fixture_root: Path | None = None, rule: SelectionRule | None = None,
                python: str = sys.executable, blind_review: bool = True, repo_root: Path | None = None,
                enforce_identity: bool | None = None) -> dict:
    """Steps 1-5 of the governed sequence; ends BEFORE any truth query.

    Runtime identity (git HEAD, configuration, runner, every pinned module, no tracked modification) is verified
    first; a production run is one-shot (the output directory must hold no governed state). Both refusals happen before
    any metadata or network work.
    """
    offline = offline_fixture_root is not None
    package, freeze_sha = load_freeze(freeze_path, authorisation_path, offline_fixture=offline, repo_root=repo_root, enforce_identity=enforce_identity)
    identity_enforced = (not offline) if enforce_identity is None else enforce_identity
    if rule is not None and not offline:
        raise AuthorisationError("selection rule overrides are only permitted in offline fixture mode")
    rule = rule or SelectionRule()
    out = Path(out)
    assert_fresh_output_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    audit = Audit(out / "audit.jsonl")
    audit.event("start", freeze_sha256=freeze_sha, mode="offline_fixture" if offline else "production", blind_review_requested=blind_review,
                identity_enforced=identity_enforced, code_commit=package["code"]["commit"])
    raw_dir = out / "metadata" / "raw"

    def store(digest, body):
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / f"{digest}.csv").write_bytes(body)

    parsed, log = metadata.fetch_metadata(rule, metadata_transport, store)
    pool = metadata.canonical_pool(parsed.rows)
    pool_sha = metadata.sha256_json(pool)
    write_text(out / "metadata" / "pool.json", canonical(pool))
    write_text(out / "metadata" / "log.json", canonical({"chunks": log, "rejected": parsed.rejected, "duplicates": parsed.duplicates, "pool_sha256": pool_sha}))
    audit.event("metadata_pool", pool_sha256=pool_sha, rows=len(pool))
    selection = select_windows(pool, freeze_sha, rule, excluded_exposure_ids=set(exposure_exclusions["exposure_ids"]),
                               excluded_fields_nights={tuple(x) for x in exposure_exclusions["field_nights"]})
    selection["metadata_pool_sha256"] = pool_sha
    selection["exclusion_manifest_sha256"] = exposure_exclusions["sha256"]
    sel_sha = write_text(out / "selection" / "selection-manifest.json", canonical(selection), readonly=True)
    audit.event("selection_sealed", selection_sha256=sel_sha, status=selection["status"])
    if selection["status"] != "SELECTED":
        receipt = {"status": "SELECTION_SHORTFALL_INCONCLUSIVE", "state": "TERMINAL_SHORTFALL", "freeze_sha256": freeze_sha, "selection_sha256": sel_sha,
                   "stratum_counts_selected": selection["stratum_counts_selected"], "stratum_counts_available": selection["stratum_counts_available"],
                   "pixels_opened": False}
        write_text(out / "EXECUTION-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True), readonly=True)
        return receipt
    return execute_selected_windows(out, selection, sel_sha, audit, offline_fixture_root=offline_fixture_root, python=python,
                                    blind_review=blind_review, receipt_fields={"mode": "offline_fixture" if offline else "production", "freeze_sha256": freeze_sha,
                                    "code_commit": package["code"]["commit"], "metadata_pool_sha256": pool_sha, "selection_sha256": sel_sha,
                                    "identity_enforced": identity_enforced})


def execute_selected_windows(out: Path, selection: dict, sel_sha: str, audit: Audit, *, offline_fixture_root: Path | None, python: str,
                             blind_review: bool, receipt_fields: dict) -> dict:
    """Workers (one process per window) -> arm seals -> seal verification -> blind visual stage -> immutable receipt -> stop before truth."""
    offline = offline_fixture_root is not None
    for w in selection["windows"]:
        cmd = [python, "-m", "indoria.discovery.window_worker", "--out", str(out), "--window-id", w["window_id"]]
        if offline:
            cmd += ["--offline-fixture-root", str(offline_fixture_root)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        audit.event("window_worker", window_id=w["window_id"], returncode=proc.returncode)
        if proc.returncode != 0:  # a crashed worker still gets typed failed seals so the gate stays complete
            exc = RuntimeError(f"worker exit {proc.returncode}: {proc.stderr[-300:]}")
            for arm in ARMS:
                if not (out / "sealed" / f"{w['window_id']}.{arm}.seal.json").exists():
                    seal_arm_output(out / "sealed", arm, w["window_id"], _failed_payload(arm, w["window_id"], FROZEN.sha256(), exc, True), sel_sha)
    sealed_hashes = verify_all_seals(out, selection, audit)
    audit.event("algorithmic_sealing_complete", seals=len(sealed_hashes))
    window_seal_hashes = seal_windows(out, selection, sel_sha, sealed_hashes)
    audit.event("window_seals_complete", windows=len(window_seal_hashes), window_seals_sha256=sha256_text(canonical(window_seal_hashes)))
    window_ids = sorted(w["window_id"] for w in selection["windows"])
    identity = {"freeze_sha256": receipt_fields["freeze_sha256"], "code_commit": receipt_fields["code_commit"], "selection_sha256": sel_sha, "window_ids": window_ids}
    visual_record = run_visual_stage(out, selection, audit, python=python, identity=identity)
    receipt = {"schema": "indoria-execute-receipt-v1", "status": "AWAITING_REVIEW_THEN_FINALIZE", "state": "VISUAL_PRODUCTS_READY", **receipt_fields,
               "blind_review_requested": blind_review, "window_ids": window_ids, "algorithmic_seals_sha256": sha256_text(canonical(sealed_hashes)),
               "window_seals_sha256": sha256_text(canonical(window_seal_hashes)),
               "visual_stage_record_sha256": visual_record["record_sha256"], "visual_spec_sha256": VISUAL.sha256(),
               "audit_prefix": {"events": audit.n, "chain_head": audit.prev}, "truth_queried": False}
    write_text(_receipt_path(out), json.dumps(receipt, indent=1, sort_keys=True), readonly=True)
    audit.event("execute_stopped_before_truth", receipt_sha256=hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest())
    return receipt


def verify_all_seals(out: Path, selection: dict, audit: Audit | None = None) -> dict:
    sealed = Path(out) / "sealed"
    hashes = {}
    for w in selection["windows"]:
        for arm in ARMS:
            seal = ArmSeal(**json.loads((sealed / f"{w['window_id']}.{arm}.seal.json").read_text()))
            verify_seal(sealed, seal)  # raises TruthSeparationError if anything changed
            hashes[f"{w['window_id']}.{arm}"] = seal.payload_sha256
            if audit is not None:
                audit.event("seal_checked_pre_truth", window_id=w["window_id"], arm=arm, payload_sha256=seal.payload_sha256)
    return hashes


def window_seal_digest(seal: dict) -> str:
    body = {k: v for k, v in seal.items() if k != "seal_sha256"}
    return sha256_text(json.dumps(body, indent=1, sort_keys=True))


def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _window_seal_body(out: Path, window_id: str, sel_sha: str, arm_hashes: dict, files: dict) -> dict:
    sealed = Path(out) / "sealed"
    return {"schema": WINDOW_SEAL_SCHEMA, "window_id": window_id, "selection_sha256": sel_sha, "config_sha256": FROZEN.sha256(), "files": files,
            "arm_seals": {arm: {"payload_sha256": arm_hashes[f"{window_id}.{arm}"],
                                "seal_file_sha256": hashlib.sha256((sealed / f"{window_id}.{arm}.seal.json").read_bytes()).hexdigest()} for arm in ARMS}}


def seal_windows(out: Path, selection: dict, sel_sha: str, arm_hashes: dict) -> dict:
    """Write the read-only window execution seal of every window (after its worker finished) and make the bound files read-only."""
    result = {}
    for w in selection["windows"]:
        wid = w["window_id"]
        wdir = Path(out) / "windows" / wid
        for name in WINDOW_BOUND_FILES:
            if (wdir / name).exists():
                (wdir / name).chmod(0o444)
        seal = _window_seal_body(out, wid, sel_sha, arm_hashes, {n: _file_sha(wdir / n) for n in WINDOW_BOUND_FILES})
        seal["seal_sha256"] = window_seal_digest(seal)
        wdir.mkdir(parents=True, exist_ok=True)
        write_text(wdir / WINDOW_SEAL_NAME, json.dumps(seal, indent=1, sort_keys=True), readonly=True)
        result[wid] = seal["seal_sha256"]
    return result


def verify_window_seals(out: Path, selection: dict, sel_sha: str, arm_hashes: dict) -> tuple[dict, dict]:
    """Verify every window seal and every file it binds. Returns (window -> seal self-hash, window -> parsed inputs).
    The inputs (geometry, worker-result) are parsed from the bytes that were hashed, so a later edit cannot slip in."""
    out = Path(out)
    hashes, inputs = {}, {}
    for w in selection["windows"]:
        wid = w["window_id"]
        wdir = out / "windows" / wid
        sp = wdir / WINDOW_SEAL_NAME
        if not sp.exists():
            raise HandoffIntegrityError(f"window {wid} has no execution seal")
        try:
            seal = json.loads(sp.read_text())
        except json.JSONDecodeError:
            raise HandoffIntegrityError(f"window {wid} execution seal is not valid JSON") from None
        if not isinstance(seal, dict) or seal.get("schema") != WINDOW_SEAL_SCHEMA or window_seal_digest(seal) != seal.get("seal_sha256"):
            raise HandoffIntegrityError(f"window {wid} execution seal fails its self-hash")
        raw = {n: (wdir / n).read_bytes() if (wdir / n).exists() else None for n in WINDOW_BOUND_FILES}
        files = {n: (hashlib.sha256(b).hexdigest() if b is not None else None) for n, b in raw.items()}
        expected = _window_seal_body(out, wid, sel_sha, arm_hashes, files)
        expected["seal_sha256"] = seal["seal_sha256"]
        if seal != expected:
            changed = sorted(k for k in set(seal) | set(expected) if seal.get(k) != expected.get(k))
            raise HandoffIntegrityError(f"window {wid} execution seal does not match the window files, arm seals or selection ({changed})")
        hashes[wid] = seal["seal_sha256"]
        inputs[wid] = {"geometry": json.loads(raw["geometry.json"]) if raw["geometry.json"] is not None else None,
                       "worker_result": json.loads(raw["worker-result.json"]) if raw["worker-result.json"] is not None else None}
    return hashes, inputs


def run_visual_stage(out: Path, selection: dict, audit: Audit, *, python: str = sys.executable, identity: dict | None = None) -> dict:
    """Generate blind whole-field products for every window after sealing (one process per window; costs kept apart)."""
    import time

    out = Path(out)
    before = verify_all_seals(out, selection)
    seals_sha = sha256_text(canonical(before))
    audit.event("visual_stage_start", spec_sha256=VISUAL.sha256(), seals_sha256=seals_sha)
    t0 = time.monotonic()
    windows = {}
    for w in selection["windows"]:
        tw = time.monotonic()
        proc = subprocess.run([python, "-m", "indoria.discovery.visual_worker", "--out", str(out), "--window-id", w["window_id"]], capture_output=True, text=True)
        mpath = out / "visual" / w["window_id"] / "visual-manifest.json"
        entry = {"returncode": proc.returncode, "wall_seconds": round(time.monotonic() - tw, 2)}
        if mpath.exists():
            m = json.loads(mpath.read_text())
            entry.update(status=m["status"], manifest_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(), generation_failures=len(m.get("generation_failures", [])),
                         disk_bytes=sum(f.stat().st_size for f in (out / "visual" / w["window_id"]).rglob("*") if f.is_file()))
        else:  # typed visual-stage failure; it never touches sealed records or the benchmark
            entry.update(status="VISUAL_GENERATION_FAILED", stderr_tail=proc.stderr[-400:])
        windows[w["window_id"]] = entry
        audit.event("visual_window", window_id=w["window_id"], status=entry["status"])
    after = verify_all_seals(out, selection)
    if after != before:
        raise TruthSeparationError("sealed algorithmic records changed during the visual stage")
    record = {"spec_sha256": VISUAL.sha256(), "windows": windows, "wall_seconds_total": round(time.monotonic() - t0, 2),
              "disk_bytes_total": sum(v.get("disk_bytes", 0) for v in windows.values()), "seals_unchanged": True,
              "seals_sha256": seals_sha, "accounting_note": "visual cost is reported separately from P4 scientific execution accounting",
              **(identity or {})}
    record["record_sha256"] = visual_record_digest(record)
    write_text(out / "visual" / "VISUAL-STAGE-RECORD.json", json.dumps(record, indent=1, sort_keys=True), readonly=True)
    audit.event("visual_stage_done", record_sha256=record["record_sha256"])
    return record


def verify_execute_handoff(out: Path, package: dict, freeze_sha: str, events: list[dict], *, expected_receipt_sha256: str | None = None) -> dict:
    """Verify, rather than assume, everything execute handed to finalize. Raises HandoffIntegrityError (or TruthSeparationError
    for a broken arm seal). Reads no truth. Returns the verified execute receipt."""
    out = Path(out)

    def fail(msg: str):
        raise HandoffIntegrityError(msg)

    rp = _receipt_path(out)
    if not rp.exists():
        fail("execute has not completed (no EXECUTE-RECEIPT.json)")
    raw = rp.read_bytes()
    receipt_file_sha = hashlib.sha256(raw).hexdigest()
    if expected_receipt_sha256 is not None and receipt_file_sha != expected_receipt_sha256:
        fail("EXECUTE-RECEIPT.json differs from the operator-recorded receipt SHA-256")
    try:
        receipt = json.loads(raw)
    except json.JSONDecodeError:
        fail("EXECUTE-RECEIPT.json is not valid JSON")
    if not isinstance(receipt, dict) or receipt.get("schema") != "indoria-execute-receipt-v1" or receipt.get("state") != "VISUAL_PRODUCTS_READY" or receipt.get("truth_queried") is not False:
        fail("EXECUTE-RECEIPT.json is not a valid execute-stage receipt")
    if not isinstance(receipt.get("blind_review_requested"), bool):
        fail("execute receipt has no boolean blind_review_requested")
    # ---- the receipt is part of the hash chain, and the audit prefix is exactly the one execute produced
    starts = [e for e in events if e["kind"] == "start"]
    stops = [e for e in events if e["kind"] == "execute_stopped_before_truth"]
    if len(starts) != 1 or events[0]["kind"] != "start" or len(stops) != 1:
        fail("audit log does not contain exactly one start and one execute_stopped_before_truth event")
    stop = stops[0]
    if stop["receipt_sha256"] != receipt_file_sha:
        fail("EXECUTE-RECEIPT.json does not match the receipt SHA-256 recorded in the audit chain (replaced or edited)")
    anchor = receipt.get("audit_prefix") or {}
    if anchor.get("events") != stop["seq"] - 1 or anchor.get("chain_head") != events[stop["seq"] - 2]["chain"]:
        fail("execute receipt's audit-prefix anchor does not match the audit chain")
    if any(e["kind"] in TRUTH_EVENT_KINDS for e in events[: stop["seq"] - 1]):
        fail("truth activity appears in the pre-truth audit prefix")
    if any(e["kind"] not in FINALIZE_STAGE_KINDS for e in events[stop["seq"]:]):
        fail("unexpected audit events between execute and finalize")
    if starts[0]["freeze_sha256"] != freeze_sha or receipt.get("freeze_sha256") != freeze_sha:
        fail("the supplied freeze package is not the one this run was executed under")
    if receipt.get("code_commit") != package["code"]["commit"]:
        fail("execute receipt code commit differs from the supplied freeze package")
    if receipt.get("visual_spec_sha256") != VISUAL.sha256():
        fail("visual specification differs from the one execute used")
    # ---- selection, window set, arm seals
    sel_path = out / "selection" / "selection-manifest.json"
    if not sel_path.exists() or hashlib.sha256(sel_path.read_bytes()).hexdigest() != receipt.get("selection_sha256"):
        fail("selection manifest differs from the one execute sealed")
    selection = json.loads(sel_path.read_text())
    window_ids = sorted(w["window_id"] for w in selection["windows"])
    if receipt.get("window_ids") != window_ids:
        fail("expected window set differs from the selection manifest")
    seals = verify_all_seals(out, selection)  # TruthSeparationError if any arm record changed
    seals_sha = sha256_text(canonical(seals))
    if seals_sha != receipt.get("algorithmic_seals_sha256"):
        fail("aggregate algorithmic-seal hash differs from the execute receipt")
    window_hashes, _ = verify_window_seals(out, selection, receipt["selection_sha256"], seals)
    if sha256_text(canonical(window_hashes)) != receipt.get("window_seals_sha256"):
        fail("aggregate window-execution-seal hash differs from the execute receipt")
    # ---- the visual-stage record itself (not merely its existence)
    vp = out / "visual" / "VISUAL-STAGE-RECORD.json"
    if not vp.exists():
        fail("the blind visual stage has not completed")
    try:
        record = json.loads(vp.read_text())
    except json.JSONDecodeError:
        fail("VISUAL-STAGE-RECORD.json is not valid JSON")
    if not isinstance(record, dict) or visual_record_digest(record) != record.get("record_sha256"):
        fail("VISUAL-STAGE-RECORD.json fails its self-hash")
    if record["record_sha256"] != receipt.get("visual_stage_record_sha256"):
        fail("VISUAL-STAGE-RECORD.json differs from the record the execute receipt names")
    expected = {"spec_sha256": VISUAL.sha256(), "seals_sha256": seals_sha, "selection_sha256": receipt["selection_sha256"], "freeze_sha256": freeze_sha,
                "code_commit": package["code"]["commit"], "window_ids": window_ids, "seals_unchanged": True}
    bad = sorted(k for k, v in expected.items() if record.get(k) != v)
    if bad:
        fail(f"visual-stage record disagrees with the execute identity on {bad}")
    if sorted(record.get("windows", {})) != window_ids:
        fail("visual-stage record window set differs from the selection manifest")
    for wid, entry in record["windows"].items():
        if "manifest_sha256" in entry:
            mp = out / "visual" / wid / "visual-manifest.json"
            if not mp.exists() or hashlib.sha256(mp.read_bytes()).hexdigest() != entry["manifest_sha256"]:
                fail(f"visual manifest of window {wid} differs from the visual-stage record")
    return receipt
