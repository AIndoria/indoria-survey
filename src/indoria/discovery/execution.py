"""Pre-truth governed execution of the prospective benchmark (the ``execute`` half of the state machine).

metadata -> canonical pool -> deterministic selection -> selection seal -> per-window worker (product acquisition,
Arm A, Arm B or typed unavailable record, candidate packets, arm seals) -> (revision 11) one deferred pass, after a frozen
cool-down, over exactly the windows whose first acquisition ended ACQUISITION_UNAVAILABLE -> verification that every arm record is sealed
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
  and ``acquired-products.json`` (plus ``acquired-products.first-pass.json`` for a deferred window, revision 11), both arm
  payload hashes and arm seal-file hashes, and carries a self-hash. The receipt holds
  ``window_seals_sha256``, the hash of the map window -> seal self-hash; finalize re-verifies all of it (and parses the
  truth-query context and P4 resources from the very bytes it hashed) at the handoff and again immediately before truth.
* the audit event ``execute_stopped_before_truth`` carries the receipt file SHA-256, so the receipt is part of the hash chain.

Revision-6/7 lifecycle and crash semantics of ``execute`` (revision 7: ONE canonical attempt ledger per freeze, see
``governance.canonical_ledger_path``; the authorisation names the attempt ID and purpose, never its own ledger):

* identity, authorisation and ledger checks, fresh output directory          -> nothing recorded if refused;
* ``attempt_try_started`` (ledger) / ``start`` (audit) -> metadata (frozen TAP retry policy) -> selection seal:
  ``MetadataUnavailable`` -> ``PRE-PIXEL-ATTEMPT.json`` state ``PRE_PIXEL_METADATA_UNAVAILABLE`` and ledger
  ``attempt_pre_pixel_ended``; a crash here leaves the attempt PRE_PIXEL. Either way the SAME attempt ID may execute
  again (fresh output directory, same frozen code and rules) because no benchmark pixel was requested;
* revision 9: ``roster.SelectorFailure`` (the exact selector could not certify an answer) -> ``PRE_PIXEL_SELECTOR_FAILURE``,
  no selection manifest, attempt stays PRE_PIXEL; it is never recorded as a shortfall;
* revision 11 calendar checkpoints: the frozen rule is a schedule of cumulative year ends. The checkpoint of a try is the number of
  ``checkpoint_shortfall`` events in the freeze's ledger (never chosen by the operator); it refuses before its not-before date,
  recording nothing. A certified shortfall at a non-final checkpoint writes ``CHECKPOINT-RECEIPT.json``, records
  ``checkpoint_shortfall`` and leaves the attempt PRE_PIXEL for the next checkpoint; the first checkpoint that fills the roster
  seals it and proceeds to pixels. Only a primary_prospective try advances the schedule;
* selection shortfall at the final checkpoint (or on a fixed domain): certified infeasibility over a certified-complete metadata
  pool -> terminal ``SELECTION_SHORTFALL_INCONCLUSIVE`` (ledger ``attempt_selection_shortfall``);
* ``pixels_opened``: the ledger event ``attempt_pixels_opened`` is durably appended (fsync), then the audit event
  ``pixels_opening``, BEFORE the first window worker starts; the ledger event records every selected window, exposure
  and field-night. From then on the attempt is SPENT and the FREEZE's prospective sample is consumed: a crash before the
  execute receipt exists aborts the attempt (``abort_attempt`` records ``attempt_aborted_spent``); the attempt ID refuses
  every later execute; no further ``primary_prospective`` execute is possible under that freeze (acknowledgement is
  refused); an ``engineering_replay`` (naming the consumed attempts) may re-run the same selection, but its receipt,
  acceptance result and terminal receipt are labelled non-prospective and can never carry a P1-P5 prospective verdict;
  a new primary execution needs a new freeze whose exclusion manifest removes the consumed observations
  (``governance.assert_consumed_observations_excluded``, checked here before any metadata call);
* workers run under the frozen parent timeout; a hung worker is killed and sealed ``WORKER_TIMEOUT``;
* execute receipt -> ledger ``attempt_execute_completed``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

from indoria.discovery import archive_search, metadata
from indoria.discovery.config import FROZEN
from indoria.discovery.exclusions import digest as exclusions_digest
from indoria.discovery.governance import (  # noqa: F401
    TRUTH_EVENT_KINDS,
    AttemptLedger,
    AttemptLedgerError,
    Audit,
    AuditIntegrityError,
    AuthorisationError,
    GovernedRunStateError,
    HandoffIntegrityError,
    ReviewGateError,
    RuntimeIdentityError,
    TerminalStateError,
    TruthStartedError,
    assert_consumed_observations_excluded,
    assert_fresh_output_dir,
    assert_not_terminal,
    assert_pre_truth,
    current_runtime_environment,
    ledger_for_execute,
    load_freeze,
    truth_started,
    verify_audit_file,
    verify_runtime_identity,
)
from indoria.discovery.operations import OPS
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal, TruthSeparationError, seal_arm_output, verify_seal
from indoria.discovery.selection import (
    SelectionRule,
    SelectorFailure,
    at_checkpoint,
    verify_release_record,
    is_scheduled,
    rule_from_freeze,
    require_domain,
    require_schedule,
    select_windows,
)
from indoria.discovery.visual_spec import VISUAL
from indoria.discovery.window_exec import ARMS, FIRST_PASS_RECORD, TYPED_FAILURES, _failed_payload, execute_window, write_text  # noqa: F401

FINALIZE_STAGE_KINDS = ("adjudication_sealed", "finalize_start", "finalize_refused", "review_gate")
# events finalize itself appends during truth collection / evaluation / terminalization (revision 6: truth is resumable)
TRUTH_STAGE_KINDS = (*TRUTH_EVENT_KINDS, "arm_seal_verified", "arm_seal_FAILED", "serendipity_disposition", "finalize_complete",
                     "terminalization_recovery")
POST_EXECUTE_KINDS = (*FINALIZE_STAGE_KINDS, *TRUTH_STAGE_KINDS)
WINDOW_SEAL_NAME = "WINDOW-EXECUTION-SEAL.json"
WINDOW_SEAL_SCHEMA = "indoria-window-execution-seal-v2"
# every non-arm window file that finalize consumes (truth-query context from geometry; P4 resources from worker-result)
# or that the exploratory/visual stages read; a null hash records legitimate absence (e.g. no geometry for a failed window)
WINDOW_BOUND_FILES = ("geometry.json", "worker-result.json", "acquired-products.json", FIRST_PASS_RECORD)


def _receipt_path(out: Path) -> Path:
    return Path(out) / "EXECUTE-RECEIPT.json"


def write_bytes_durably(path: Path, body: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(body)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.chmod(0o444)
    os.replace(tmp, path)


def visual_record_digest(record: dict) -> str:
    """Documented self-hash convention of VISUAL-STAGE-RECORD.json."""
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return sha256_text(json.dumps(body, indent=1, sort_keys=True))


def _pre_pixel_result(out: Path, audit: Audit, ledger, attempt_id, state: str, detail: dict) -> dict:
    result = {"schema": "indoria-pre-pixel-attempt-v1", "state": state, "status": "PRE_PIXEL_RETRYABLE", "pixels_opened": False, "retryable": True,
              "execution_attempt_id": attempt_id, **detail}
    write_text(out / "PRE-PIXEL-ATTEMPT.json", json.dumps(result, indent=1, sort_keys=True), readonly=True)
    audit.event("pre_pixel_attempt_ended", state=state, retryable=True)
    if ledger is not None:
        ledger.append("attempt_pre_pixel_ended", attempt_id, state=state, out=str(Path(out).resolve()))
    return result


def run_execute(out: Path, freeze_path: Path, authorisation_path: Path | None, *, metadata_transport,
                exposure_exclusions: dict, offline_fixture_root: Path | None = None, rule: SelectionRule | None = None,
                python: str = sys.executable, blind_review: bool = True, repo_root: Path | None = None,
                enforce_identity: bool | None = None, attempt: dict | None = None, metadata_sleep=None,
                offline_fault_plan: Path | None = None, worker_timeout_seconds: float | None = None,
                offline_worker_hang_seconds: float = 0.0, offline_cooldown_sleep=None, offline_today: date | None = None,
                release_record: dict | None = None) -> dict:
    """Steps 1-5 of the governed sequence; ends BEFORE any truth query (see the module docstring for crash semantics).

    Runtime identity (git HEAD, configuration, runner, every pinned module, operational policy, runtime environment, no
    tracked modification) is verified first; a production run is one-shot per output directory and per attempt ID. All
    refusals happen before any metadata or network work. ``attempt`` (offline only) supplies ``execution_attempt_id`` and
    ``purpose`` / ``replays_consumed_attempts`` for tests; production reads them from the authorisation record. The
    ledger is always the canonical ledger of the freeze."""
    offline = offline_fixture_root is not None
    package, freeze_sha = load_freeze(freeze_path, authorisation_path, offline_fixture=offline, repo_root=repo_root, enforce_identity=enforce_identity)
    identity_enforced = (not offline) if enforce_identity is None else enforce_identity
    if rule is not None and not offline:
        raise AuthorisationError("selection rule overrides are only permitted in offline fixture mode")
    if (attempt is not None or offline_fault_plan is not None or offline_worker_hang_seconds or offline_cooldown_sleep is not None
            or offline_today is not None) and not offline:
        raise AuthorisationError("attempt overrides and fault injection are only permitted in offline fixture mode")
    auth = json.loads(Path(authorisation_path).read_text()) if (authorisation_path is not None and not offline) else None
    rule = rule or rule_from_freeze(package["selection"]["rule"])
    scheduled = is_scheduled(rule)
    (require_schedule if scheduled else require_domain)(rule)  # refuses before the ledger, the output directory or any metadata work
    out = Path(out)
    archive = package.get("archive_search")
    declared = (auth if auth is not None else attempt or {}).get("purpose", "primary_prospective")
    if (declared == "archive_search") != (archive is not None):
        raise AuthorisationError("the archive_search purpose and the freeze's archive_search block must go together")
    ledger, attempt_id, purpose, replays = ledger_for_execute(auth, attempt, out, freeze_sha)
    if not offline and ledger is None:
        raise AuthorisationError("a production execute requires an execution attempt")
    if not offline and (exclusions_digest(exposure_exclusions) != exposure_exclusions.get("sha256")
                        or exposure_exclusions.get("sha256") != package["selection"]["exclusion_manifest_sha256"]):
        raise AuthorisationError("exclusion manifest does not match the frozen digest")
    prior_state = ledger.check_execute_allowed(attempt_id, purpose, replays) if ledger is not None else None
    if purpose in ("primary_prospective", "archive_search"):
        assert_consumed_observations_excluded(package, freeze_sha, exposure_exclusions)
    checkpoint = None
    if scheduled:
        index = len(ledger.checkpoint_shortfalls()) if ledger is not None else 0
        schedule = rule
        today = offline_today or datetime.now(UTC).date()
        rule = at_checkpoint(schedule, index, today)  # refuses with nothing recorded
        release = verify_release_record(release_record, rule.date_end_utc, schedule.checkpoint_not_before_utc[index], today)  # likewise
        checkpoint = {"index": index + 1, "of": len(schedule.checkpoint_ends_utc), "cumulative_start_utc": rule.date_start_utc,
                      "cumulative_end_utc": rule.date_end_utc, "final": index + 1 == len(schedule.checkpoint_ends_utc),
                      "release_record": release}
    assert_fresh_output_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    try_number = (ledger.tries(attempt_id) + 1) if ledger is not None else 1
    if ledger is not None:
        ledger.append("attempt_try_started", attempt_id, freeze_sha256=freeze_sha, out=str(out.resolve()), try_number=try_number,
                      prior_state=prior_state, code_commit=package["code"]["commit"], mode="offline_fixture" if offline else "production",
                      purpose=purpose, replays_consumed_attempts=replays, calendar_checkpoint=checkpoint)
    audit = Audit(out / "audit.jsonl")
    audit.event("start", freeze_sha256=freeze_sha, mode="offline_fixture" if offline else "production", blind_review_requested=blind_review,
                identity_enforced=identity_enforced, code_commit=package["code"]["commit"], execution_attempt_id=attempt_id, try_number=try_number,
                operations_policy_sha256=OPS.sha256(), purpose=purpose, prospective=purpose == "primary_prospective",
                attempt_ledger_id=ledger.ledger_id if ledger is not None else None, calendar_checkpoint=checkpoint)
    raw_dir = out / "metadata" / "raw"

    def store(digest, body):  # revision 9: every non-empty response, before it is parsed (error and overflow bodies included)
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / f"{digest}.body"
        if not path.exists():  # content-addressed: an identical repeated response is the same file
            write_bytes_durably(path, body)

    excluded_ids = set(exposure_exclusions["exposure_ids"])
    excluded_fns = {tuple(x) for x in exposure_exclusions["field_nights"]}
    if archive is not None:  # retrospective archive search: the pinned retained pools, no archive metadata query
        try:
            pool = archive_search.load_pools(archive["pools"], repo_root or Path(__file__).resolve().parents[3])
        except ValueError as exc:
            audit.event("archive_pool_unavailable", reason=str(exc)[:300])
            return _pre_pixel_result(out, audit, ledger, attempt_id, "PRE_PIXEL_ARCHIVE_POOL_MISMATCH", {"reason": str(exc)[:300], "freeze_sha256": freeze_sha})
        pool_sha = archive["combined_pool_sha256"]
        if hashlib.sha256("|".join(p["sha256"] for p in archive["pools"]).encode()).hexdigest() != pool_sha:
            raise AuthorisationError("archive pool pins do not match the frozen combined digest")
        write_text(out / "metadata" / "archive-pool.json", canonical({"pools": archive["pools"], "combined_pool_sha256": pool_sha, "rows": len(pool),
                                                                      "source": "retained, already-exposed metadata; no archive metadata query"}))
        audit.event("metadata_pool", pool_sha256=pool_sha, rows=len(pool), certified_chunks=0, source="retained_archive_pools")
    else:
        try:
            parsed, log = metadata.fetch_metadata(rule, metadata_transport, store, sleep=metadata_sleep)
        except metadata.MetadataUnavailable as exc:
            write_text(out / "metadata" / "log.json", canonical({"chunks": exc.log, "unavailable": str(exc)}))
            audit.event("metadata_unavailable", reason=str(exc)[:300], chunks_attempted=len(exc.log))
            return _pre_pixel_result(out, audit, ledger, attempt_id, "PRE_PIXEL_METADATA_UNAVAILABLE", {"reason": str(exc)[:300], "freeze_sha256": freeze_sha})
        pool = metadata.canonical_pool(parsed.rows)
        pool_sha = metadata.sha256_json(pool)
        write_text(out / "metadata" / "pool.json", canonical(pool))
        write_text(out / "metadata" / "log.json", canonical({"chunks": log, "rejected": parsed.rejected, "duplicates": parsed.duplicates, "pool_sha256": pool_sha,
                                                              "completeness": {"method": metadata.CERTIFICATION_ID, "certified_chunks": len(log),
                                                                               "certified_rows": sum(c["certified_rows"] for c in log)}}))
        audit.event("metadata_pool", pool_sha256=pool_sha, rows=len(pool), certified_chunks=len(log))
    try:
        if archive is not None:
            selection = archive_search.select_batch(pool, archive.get("campaign_seed") or freeze_sha, int(archive["batch"]), rule, excluded_ids, excluded_fns)
        else:
            selection = select_windows(pool, freeze_sha, rule, excluded_exposure_ids=excluded_ids, excluded_fields_nights=excluded_fns)
    except SelectorFailure as exc:  # the optimiser could not certify an answer: NOT a scientific shortfall, nothing is selected
        audit.event("selector_failure", reason=str(exc)[:300])
        return _pre_pixel_result(out, audit, ledger, attempt_id, "PRE_PIXEL_SELECTOR_FAILURE", {"reason": str(exc)[:300], "freeze_sha256": freeze_sha})
    selection["metadata_pool_sha256"] = pool_sha
    selection["exclusion_manifest_sha256"] = exposure_exclusions["sha256"]
    selection["calendar_checkpoint"] = checkpoint
    sel_sha = write_text(out / "selection" / "selection-manifest.json", canonical(selection), readonly=True)
    audit.event("selection_sealed", selection_sha256=sel_sha, status=selection["status"])
    # a replay never advances the schedule: only a primary try records a checkpoint shortfall
    if selection["status"] != "SELECTED" and checkpoint is not None and purpose == "primary_prospective" and ledger is not None:
        ledger.append("checkpoint_shortfall", attempt_id, selection_sha256=sel_sha, metadata_pool_sha256=pool_sha,
                      certificate=selection["selector"]["infeasibility_certificate"], **checkpoint)
        audit.event("checkpoint_shortfall", selection_sha256=sel_sha, **checkpoint)
        if not checkpoint["final"]:
            receipt = {"schema": "indoria-checkpoint-receipt-v1", "status": "CHECKPOINT_SHORTFALL_AWAITING_NEXT", "state": "AWAITING_CHECKPOINT",
                       "freeze_sha256": freeze_sha, "selection_sha256": sel_sha, "metadata_pool_sha256": pool_sha, "calendar_checkpoint": checkpoint,
                       "next_cumulative_end_utc": schedule.checkpoint_ends_utc[checkpoint["index"]],
                       "next_not_before_utc": schedule.checkpoint_not_before_utc[checkpoint["index"]],
                       "infeasibility_certificate": selection["selector"]["infeasibility_certificate"],
                       "stratum_counts_available": selection["stratum_counts_available"], "pixels_opened": False,
                       "execution_attempt_id": attempt_id, "purpose": purpose}
            write_text(out / "CHECKPOINT-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True), readonly=True)
            return receipt
    if selection["status"] != "SELECTED":
        receipt = {"status": "SELECTION_SHORTFALL_INCONCLUSIVE", "state": "TERMINAL_SHORTFALL", "freeze_sha256": freeze_sha, "selection_sha256": sel_sha,
                   "stratum_counts_selected": selection.get("stratum_counts_selected"), "stratum_counts_available": selection.get("stratum_counts_available"),
                   "pixels_opened": False, "execution_attempt_id": attempt_id, "purpose": purpose, "calendar_checkpoint": checkpoint}
        write_text(out / "EXECUTION-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True), readonly=True)
        if ledger is not None:
            ledger.append("attempt_selection_shortfall", attempt_id, selection_sha256=sel_sha)
        return receipt
    # ---- pixels_opened: durable ledger record first, then the audit event, then (only then) the first product request
    if ledger is not None:
        ledger.append("attempt_pixels_opened", attempt_id, selection_sha256=sel_sha, out=str(out.resolve()), purpose=purpose,
                      window_ids=[w["window_id"] for w in selection["windows"]],
                      exposure_ids=sorted({str(e) for w in selection["windows"] for e in w["exposure_ids"]}),
                      field_nights=sorted({(str(w["field"]), w["night"]) for w in selection["windows"]}), calendar_checkpoint=checkpoint)
    audit.event("pixels_opening", selection_sha256=sel_sha, execution_attempt_id=attempt_id)
    receipt = execute_selected_windows(out, selection, sel_sha, audit, offline_fixture_root=offline_fixture_root, python=python,
                                       blind_review=blind_review, offline_fault_plan=offline_fault_plan, worker_timeout_seconds=worker_timeout_seconds,
                                       offline_worker_hang_seconds=offline_worker_hang_seconds, offline_cooldown_sleep=offline_cooldown_sleep,
                                       receipt_fields={"mode": "offline_fixture" if offline else "production", "freeze_sha256": freeze_sha,
                                                       "code_commit": package["code"]["commit"], "metadata_pool_sha256": pool_sha, "selection_sha256": sel_sha,
                                                       "identity_enforced": identity_enforced, "execution_attempt_id": attempt_id, "try_number": try_number,
                                                       "operations_policy_sha256": OPS.sha256(), "runtime_environment": current_runtime_environment(repo_root),
                                                       "attempt_ledger_head_at_pixels_opened": ledger.head() if ledger is not None else None,
                                                       "attempt_ledger": str(ledger.path) if ledger is not None else None,
                                                       "purpose": purpose, "prospective": purpose == "primary_prospective",
                                                       "replays_consumed_attempts": replays, "calendar_checkpoint": checkpoint})
    if ledger is not None:
        ledger.append("attempt_execute_completed", attempt_id, out=str(out.resolve()),
                      execute_receipt_sha256=hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest())
    return receipt


def abort_attempt(freeze_sha: str, attempt_id: str, *, reason: str, out: Path | None = None) -> dict:
    """Record that a SPENT attempt (pixels opened, no execute receipt) is aborted, in the canonical ledger of its freeze.
    It never makes the attempt re-runnable and never restores the freeze's prospective sample."""
    ledger = AttemptLedger.canonical(freeze_sha)
    state = ledger.state(attempt_id)
    if state != "SPENT":
        raise AttemptLedgerError(f"only a SPENT attempt (pixels opened, no execute receipt) can be aborted; {attempt_id} is {state}")
    if not reason.strip():
        raise AttemptLedgerError("an abort reason is required")
    ledger.append("attempt_aborted_spent", attempt_id, reason=reason, out=str(Path(out).resolve()) if out else None)
    record = {"schema": "indoria-attempt-aborted-v1", "state": "ABORTED_SPENT", "execution_attempt_id": attempt_id, "reason": reason,
              "pixels_opened": True, "rerunnable": False, "freeze_sample_consumed": True, "ledger_head": ledger.head()}
    if out is not None and Path(out).exists() and not (Path(out) / "ATTEMPT-ABORTED.json").exists():
        write_text(Path(out) / "ATTEMPT-ABORTED.json", json.dumps(record, indent=1, sort_keys=True), readonly=True)
        if (Path(out) / "audit.jsonl").exists():
            Audit(Path(out) / "audit.jsonl").event("attempt_aborted_spent", reason=reason[:300])
    return record


def attempt_status(freeze_sha: str, attempt_id: str | None = None) -> dict:
    ledger = AttemptLedger.canonical(freeze_sha)
    ids = sorted({e["attempt_id"] for e in ledger.events()}) if attempt_id is None else [attempt_id]
    consumed = ledger.consumed_attempts()
    return {"ledger": str(ledger.path), "ledger_head": ledger.head(), "prospective_sample_consumed": bool(consumed), "consumed_by": consumed,
            "consumed_observations": ledger.consumed_observations(),
            "checkpoint_shortfalls": [{k: e.get(k) for k in ("index", "cumulative_end_utc", "selection_sha256")} for e in ledger.checkpoint_shortfalls()],
            "attempts": {a: {"state": ledger.state(a), "tries": ledger.tries(a), "purpose": ledger.purpose(a)} for a in ids}}


def external_checkpoint(out: Path) -> dict:
    """Truth-free provenance checkpoint to be committed to the planning repository after execute and before review /
    adjudication: execute-receipt SHA-256, audit-chain head, freeze SHA-256, selection-manifest SHA-256."""
    out = Path(out)
    events = verify_audit_file(out / "audit.jsonl")[2]
    if truth_started(events):
        raise TruthStartedError("the external checkpoint must be recorded before pipeline truth begins")
    stops = [e for e in events if e["kind"] == "execute_stopped_before_truth"]
    if len(stops) != 1 or not _receipt_path(out).exists():
        raise HandoffIntegrityError("execute has not completed (no execute receipt / stop event)")
    receipt = json.loads(_receipt_path(out).read_text())
    return {"schema": "indoria-execute-external-checkpoint-v1", "execute_receipt_sha256": hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest(),
            "audit_chain_head_at_stop": stops[0]["chain"], "audit_events_at_stop": stops[0]["seq"], "freeze_sha256": receipt["freeze_sha256"],
            "selection_sha256": receipt["selection_sha256"], "execution_attempt_id": receipt.get("execution_attempt_id"), "contains_truth": False}


def _seal_missing_arms(out: Path, wid: str, sel_sha: str, exc: Exception, failure_class: str) -> None:
    """A worker that died or was killed still yields typed sealed failures so the truth gate stays complete. A payload that
    was written without its seal file (killed between the two writes) is moved aside as an orphan, never trusted."""
    sealed = out / "sealed"
    for arm in ARMS:
        if (sealed / f"{wid}.{arm}.seal.json").exists():
            continue
        orphan = sealed / f"{wid}.{arm}.sealed.json"
        if orphan.exists():
            orphan.rename(sealed / f"{wid}.{arm}.sealed.json.orphan")
        seal_arm_output(sealed, arm, wid, _failed_payload(arm, wid, FROZEN.sha256(), exc, failure_class == "WORKER_CRASH", failure_class), sel_sha)


def execute_selected_windows(out: Path, selection: dict, sel_sha: str, audit: Audit, *, offline_fixture_root: Path | None, python: str,
                             blind_review: bool, receipt_fields: dict, offline_fault_plan: Path | None = None,
                             worker_timeout_seconds: float | None = None, offline_worker_hang_seconds: float = 0.0,
                             offline_cooldown_sleep=None) -> dict:
    """Workers (one process per window, frozen parent timeout) -> arm seals -> seal verification -> blind visual stage ->
    immutable receipt -> stop before truth."""
    offline = offline_fixture_root is not None
    timeout = OPS.window_worker_timeout_seconds if worker_timeout_seconds is None else worker_timeout_seconds
    if worker_timeout_seconds is not None and not offline:
        raise AuthorisationError("the worker timeout is frozen in production")
    if offline_cooldown_sleep is not None and not offline:
        raise AuthorisationError("the deferred-pass cool-down is frozen in production")
    # offline fixtures never wait in real time; production sleeps the frozen cool-down
    cooldown_sleep = offline_cooldown_sleep or ((lambda seconds: None) if offline else time.sleep)

    def run_worker(window_id: str, acquisition_pass: str) -> None:
        cmd = [python, "-m", "indoria.discovery.window_worker", "--out", str(out), "--window-id", window_id, "--acquisition-pass", acquisition_pass]
        if offline:
            cmd += ["--offline-fixture-root", str(offline_fixture_root)]
            if offline_fault_plan is not None:
                cmd += ["--offline-fault-plan", str(offline_fault_plan)]
            if offline_worker_hang_seconds:
                cmd += ["--offline-hang-seconds", str(offline_worker_hang_seconds)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            returncode, stderr, timed_out = proc.returncode, proc.stderr, False
        except subprocess.TimeoutExpired as exc:  # subprocess.run kills the child before raising
            returncode, timed_out = None, True
            stderr = (exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
        audit.event("window_worker", window_id=window_id, returncode=returncode, timed_out=timed_out, timeout_seconds=timeout,
                    acquisition_pass=acquisition_pass)
        if timed_out:
            _seal_missing_arms(out, window_id, sel_sha, TimeoutError(f"worker exceeded the frozen parent timeout of {timeout} s"), "WORKER_TIMEOUT")
        elif returncode != 0:
            _seal_missing_arms(out, window_id, sel_sha, RuntimeError(f"worker exit {returncode}: {stderr[-300:]}"), "WORKER_CRASH")

    # ---- first sweep over the whole roster, in roster order
    for w in selection["windows"]:
        run_worker(w["window_id"], "first")
    # a deferred window is one with a first-pass record and no sealed arm (a crash or timeout above sealed its arms and is final)
    deferred = [w["window_id"] for w in selection["windows"]
                if (out / "windows" / w["window_id"] / FIRST_PASS_RECORD).exists()
                and not any((out / "sealed" / f"{w['window_id']}.{arm}.seal.json").exists() for arm in ARMS)]
    audit.event("acquisition_first_sweep_complete", windows=len(selection["windows"]), deferred_window_ids=deferred)
    # ---- one deferred pass over exactly those windows: no reselection, no replacement
    if deferred:
        audit.event("deferred_pass_cooldown", seconds=OPS.deferred_pass_cooldown_seconds, waited_in_real_time=not offline)
        cooldown_sleep(OPS.deferred_pass_cooldown_seconds)
        for window_id in deferred:
            run_worker(window_id, "deferred")
    passes = {}
    for window_id in deferred:
        wdir = out / "windows" / window_id
        first = json.loads((wdir / FIRST_PASS_RECORD).read_text())
        second = wdir / "acquired-products.json"
        passes[window_id] = {"first": first["outcome"], "deferred": json.loads(second.read_text())["outcome"] if second.exists() else None}
    receipt_fields = {**receipt_fields, "deferred_acquisition": {"cooldown_seconds": OPS.deferred_pass_cooldown_seconds, "windows": passes}}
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
               "audit_prefix": {"events": audit.n, "chain_head": audit.prev}, "truth_queried": False, "pixels_opened": True}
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
        try:
            proc = subprocess.run([python, "-m", "indoria.discovery.visual_worker", "--out", str(out), "--window-id", w["window_id"]], capture_output=True,
                                  text=True, timeout=OPS.visual_worker_timeout_seconds)
            rc, stderr_tail = proc.returncode, proc.stderr[-400:]
        except subprocess.TimeoutExpired:
            rc, stderr_tail = None, f"visual worker exceeded the frozen timeout of {OPS.visual_worker_timeout_seconds} s"
        mpath = out / "visual" / w["window_id"] / "visual-manifest.json"
        entry = {"returncode": rc, "wall_seconds": round(time.monotonic() - tw, 2)}
        if mpath.exists():
            m = json.loads(mpath.read_text())
            entry.update(status=m["status"], manifest_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(), generation_failures=len(m.get("generation_failures", [])),
                         disk_bytes=sum(f.stat().st_size for f in (out / "visual" / w["window_id"]).rglob("*") if f.is_file()))
        else:  # typed visual-stage failure; it never touches sealed records or the benchmark
            entry.update(status="VISUAL_GENERATION_FAILED", stderr_tail=stderr_tail)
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
    post = events[stop["seq"]:]
    if any(e["kind"] not in POST_EXECUTE_KINDS for e in post):
        fail("unexpected audit events after the execute stop")
    first_truth = next((i for i, e in enumerate(post) if e["kind"] in TRUTH_EVENT_KINDS), None)
    if first_truth is not None:
        before = [e["kind"] for e in post[:first_truth]]
        if post[first_truth]["kind"] != "truth_gate_opening":
            fail("pipeline truth events appear before the truth gate opened")
        if not {"adjudication_sealed", "finalize_start", "review_gate"} <= set(before):
            fail("the truth gate opened without a preceding adjudication seal, finalize start and review gate (planted or out of order)")
        if any(e["kind"] == "adjudication_sealed" for e in post[first_truth:]):
            fail("an adjudication record was sealed after pipeline truth began")
    committed = any(e["kind"] == "acceptance_committed" for e in post)
    if not committed and ((out / "acceptance-result.json").exists()):
        fail("acceptance-result.json exists without an acceptance_committed audit event (planted or uncommitted)")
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
