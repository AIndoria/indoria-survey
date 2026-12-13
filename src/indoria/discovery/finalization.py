"""Truth-opening half of the governed run (``finalize``): the only module that imports truth, provider, scoring,
acceptance, metrics, serendipity or the TruthGate. Never imported by the ``execute`` command path (tested).

Run states (revision 6; derived from the verified audit chain and the run directory, never from flags):

* ``PRE_TRUTH``            execute stopped, review/adjudication may be sealed, no truth event yet;
* ``TRUTH_COLLECTION``     ``truth_gate_opening`` exists, no ``acceptance_committed``: truth collection is RESUMABLE;
* ``ACCEPTANCE_COMMITTED`` ``acceptance_committed`` exists, no terminal receipt: TERMINALIZATION-ONLY recovery;
* ``TERMINAL``             ``EXECUTION-RECEIPT.json`` exists: everything refuses.

Every ``finalize`` invocation in PRE_TRUTH or TRUTH_COLLECTION runs the full gate sequence again (every refusal happens
before any truth-provider invocation and, when the audit chain is intact, is itself recorded as ``finalize_refused``):

1. the whole audit hash chain is recomputed (AuditIntegrityError otherwise) and the run must not be terminal;
2. the supplied freeze package is hashed and the execute handoff is verified (receipt, audit anchor and post-execute
   grammar, selection, window set, arm seals, visual-stage record contents and self-hash);
3. runtime identity (git HEAD, configuration, runner, pinned modules, operational policy, runtime environment, no tracked
   modification) and, for production runs, the authorisation record and its execution-attempt ID;
4. the human-review record (seal or waiver) is verified and bound to this exact execute identity; once truth has begun it
   must equal the state recorded by the first ``review_gate`` event;
5. the sealed adjudication record and the window execution seals are verified; every certified cached truth response is
   re-hashed and re-certified (TruthStoreIntegrityError: refusal, zero new queries);
6. immediately before the truth gate opens (or resumes), identity, every arm and window seal, the adjudication record and
   the audit chain are verified once more.

Truth collection is append-only and keyed by the exact sealed query identity (``truth_provider.query_key``: window,
exposure and every request parameter). Each attempt is an audit event ``truth_query`` (parameters, status, raw SHA-256,
bytes, error); a certified response is stored read-only under ``truth/raw/<sha256>.json`` and then recorded by
``truth_exposure_certified``; an exposure that stays uncertified after the frozen policy gets ``truth_exposure_uncertified``.
A certified exposure is never queried again; on resume only missing/uncertified exposures are queried, and retry
eligibility depends only on certification status. Discovery, selection, review and adjudication are never re-run.

If collection stays incomplete the invocation stops with ``TRUTH_INCOMPLETE_RESUMABLE`` (audit ``truth_collection_incomplete``).
The operator may resume later, or terminalize explicitly (``terminalize_incomplete_truth=True`` with a reason): no further
query is made, ``truth_terminalized_incomplete`` is recorded, windows without certified truth are not scored, P5 is
INCONCLUSIVE and no arm can PASS. Complete truth -> scoring and P1-P5 exactly once: ``acceptance-result.json.pending`` ->
audit ``acceptance_committed{sha256}`` -> rename to the read-only ``acceptance-result.json``. Then the non-gating
serendipity disposition, ``finalize_complete``, chain verification, ``EXECUTION-RECEIPT.json``, ``FILE-HASHES.json``.
A crash after ``acceptance_committed`` is recovered by terminalization only (no truth query, no re-scoring).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

from indoria.discovery import acceptance, adjudication, metrics, scoring
from indoria.discovery import review as review_mod
from indoria.discovery import serendipity
from indoria.discovery.config import FROZEN
from indoria.discovery.execution import (
    ARMS,
    TRUTH_EVENT_KINDS,
    AttemptLedger,
    AttemptLedgerError,
    Audit,
    AuthorisationError,
    HandoffIntegrityError,
    ReviewGateError,
    RuntimeIdentityError,
    TruthSeparationError,
    _receipt_path,
    assert_not_terminal,
    load_freeze,
    verify_all_seals,
    verify_audit_file,
    verify_execute_handoff,
    verify_runtime_identity,
    verify_window_seals,
)
from indoria.discovery.operations import OPS
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal, verify_seal
from indoria.discovery.sealing import TruthGate
from indoria.discovery.truth import WindowTruth
from indoria.discovery.truth_provider import ArtificialObjectProvider, SkybotTruthProvider, certify_response
from indoria.discovery.windows import FootprintCoverageError, footprint_test, verify_cone
from indoria.discovery.window_exec import write_text

RUN_STATES = ("PRE_TRUTH", "TRUTH_COLLECTION", "ACCEPTANCE_COMMITTED", "TERMINAL")
P5_SCOPE = ("P5 proves that the governed pipeline made no recorded truth query before the frozen boundary and that every governed "
            "verdict input was sealed before pipeline truth opened. It does not, and cannot, prove that nobody performed an "
            "out-of-band known-object lookup; the external execute checkpoint is the provenance control for that.")


class TruthStoreIntegrityError(TruthSeparationError):
    """A persisted, certified truth response is missing, altered, or no longer certifies: refuse, query nothing."""


def run_state(out: Path, events: list[dict]) -> str:
    out = Path(out)
    if (out / "EXECUTION-RECEIPT.json").exists():
        return "TERMINAL"
    kinds = {e["kind"] for e in events}
    if "acceptance_committed" in kinds:
        return "ACCEPTANCE_COMMITTED"
    if kinds & set(TRUTH_EVENT_KINDS):
        return "TRUTH_COLLECTION"
    return "PRE_TRUTH"


# --------------------------------------------------------------------------------- evaluation ----
def _wcs(header_string: str) -> WCS:
    return WCS(fits.Header.fromstring(header_string))


def truth_windows_from_geometry(out: Path, window_ids: list[str], geometry_by_window: dict | None = None) -> dict:
    """``geometry_by_window`` carries geometry parsed from window-seal-verified bytes (production); without it the file is read (dev tools).

    Revision 9: each exposure is queried with its own sealed cone, which is re-verified here against that exposure's sealed
    WCS. An exposure whose coverage cannot be demonstrated carries ``cone: None``: it is never queried or certified."""
    windows = {}
    for wid in window_ids:
        g = geometry_by_window[wid] if geometry_by_window is not None else json.loads((Path(out) / "windows" / wid / "geometry.json").read_text())
        exps = []
        for e in g["exposures"]:
            w, shape = _wcs(e["wcs_header"]), tuple(e["shape"])
            try:
                cone, cone_error = verify_cone(e.get("truth_cone") or {}, w, shape), None
            except FootprintCoverageError as exc:
                cone, cone_error = None, str(exc)[:300]
            exps.append({"exposure_id": e["exposure_id"], "midpoint_tai_mjd": e["midpoint_tai_mjd"], "midpoint_utc": e["midpoint_utc"],
                         "footprint_ok": footprint_test(w, shape), "cone": cone, "cone_error": cone_error})
        windows[wid] = {"exposures": exps}
    return windows


class GovernedTruthCollector:
    """Store-backed, audited, resumable per-exposure truth collection (see the module docstring)."""

    def __init__(self, out: Path, audit: Audit, provider: SkybotTruthProvider, geometry: dict, *, network: bool = True):
        self.out, self.audit, self.provider, self.geometry, self.network = Path(out), audit, provider, geometry, network
        self.raw_dir = self.out / "truth" / "raw"
        self._results: dict[str, dict] = {}

    def _certified_events(self) -> dict:
        found = {}
        for e in self.audit.events():
            if e["kind"] == "truth_exposure_certified":
                if e["query_key"] in found:
                    raise TruthStoreIntegrityError(f"exposure query {e['query_key'][:12]} was certified twice")
                found[e["query_key"]] = e
        return found

    def _load_cached(self, req: dict, ev: dict) -> dict:
        if (ev["window_id"], ev["exposure_id"]) != (req["window_id"], req["exposure_id"]):
            raise TruthStoreIntegrityError("a certified truth event does not match its sealed query identity")
        body = b""
        if ev["bytes"]:
            path = self.raw_dir / f"{ev['raw_sha256']}.json"
            if not path.exists():
                raise TruthStoreIntegrityError(f"certified truth response {ev['raw_sha256'][:12]} is missing from the store")
            body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != ev["raw_sha256"] or len(body) != ev["bytes"]:
            raise TruthStoreIntegrityError(f"certified truth response for exposure {req['exposure_id']} was altered after certification")
        cert = certify_response(ev["status"], body)
        if not cert["certified"]:
            raise TruthStoreIntegrityError(f"cached truth response for exposure {req['exposure_id']} no longer certifies")
        return {"status": ev["status"], "sha256": ev["raw_sha256"], "cert": cert, "attempts": [], "cached": True}

    def requests(self) -> list[dict]:
        return [r for wid in sorted(self.geometry) for r in self.provider.exposure_requests(wid)]

    def verify_cache(self) -> dict:
        """Re-hash and re-certify every certified cached response; raises before any new query on any inconsistency."""
        certified = self._certified_events()
        keys = {r["query_key"]: r for r in self.requests()}
        stray = sorted(set(certified) - set(keys))
        if stray:
            raise TruthStoreIntegrityError("certified truth events exist for queries outside the sealed window geometry")
        for k, ev in certified.items():
            self._results[k] = self._load_cached(keys[k], ev)
        return {"certified_cached": len(certified)}

    def query(self, window_id: str) -> WindowTruth:
        if window_id not in self.geometry:
            return WindowTruth(window_id, (), {}, {}, (), False, {"error": "window has no geometry (acquisition unavailable or failed)"})
        results = {}
        for req in self.provider.exposure_requests(window_id):
            k = req["query_key"]
            if k in self._results:
                results[req["exposure_id"]] = self._results[k]
                continue
            if not self.network or not req["within_budget"] or not req["coverage_guaranteed"]:
                continue

            def on_attempt(rec, req=req):
                self.audit.event("truth_query", query_key=req["query_key"], window_id=req["window_id"], exposure_id=req["exposure_id"],
                                 params=req["params"], **rec)

            res = self.provider.fetch_exposure(req, on_attempt=on_attempt)
            if res["cert"]["certified"]:
                self.audit.event("truth_exposure_certified", query_key=k, window_id=req["window_id"], exposure_id=req["exposure_id"],
                                 status=res["status"], raw_sha256=res["sha256"], bytes=len(res["body"]), objects=len(res["cert"]["objects"]))
                self._results[k] = {**res, "body": None}
            else:
                self.audit.event("truth_exposure_uncertified", query_key=k, window_id=req["window_id"], exposure_id=req["exposure_id"],
                                 reason=res["cert"]["reason"], attempts=len(res["attempts"]))
            results[req["exposure_id"]] = res
        return self.provider.assemble(window_id, results)

    def missing(self) -> list[dict]:
        return [{"window_id": r["window_id"], "exposure_id": r["exposure_id"], "query_key": r["query_key"]}
                for r in self.requests() if r["query_key"] not in self._results]


def truth_integrity(events: list[dict], n_seals: int) -> dict:
    """P5 integrity from the audit chain: every pipeline truth query lies inside a gated block (after a truth_gate_opening /
    truth_resume marker that follows a complete set of n_seals arm-seal verifications within the same invocation)."""
    calls_outside, opened_after, ok_block, marker_seen = 0, True, False, False
    verified = 0
    for e in events:
        k = e["kind"]
        if k == "finalize_start":
            verified, ok_block = 0, False
        elif k == "arm_seal_verified":
            verified += 1
        elif k in ("truth_gate_opening", "truth_resume"):
            marker_seen = True
            ok_block = verified >= n_seals
            opened_after = opened_after and ok_block
        elif k == "truth_query" and not ok_block:
            calls_outside += 1
    return {"truth_calls_before_seals": calls_outside, "opened_after_all_seals": bool(marker_seen and opened_after)}


def _commit_acceptance(out: Path, audit: Audit, result: dict, *, readonly: bool) -> str:
    pending = out / "acceptance-result.json.pending"
    text = json.dumps(result, indent=1, sort_keys=True, default=float)
    if pending.exists():
        pending.unlink()  # an uncommitted earlier evaluation (no acceptance_committed event): never trusted
    pending.write_text(text)
    with pending.open("rb") as f:
        os.fsync(f.fileno())
    digest = hashlib.sha256(text.encode()).hexdigest()
    audit.event("acceptance_committed", acceptance_result_sha256=digest)
    _finish_acceptance_rename(out, digest, readonly=readonly)
    return digest


def _finish_acceptance_rename(out: Path, digest: str, *, readonly: bool) -> None:
    final, pending = out / "acceptance-result.json", out / "acceptance-result.json.pending"
    if pending.exists():
        if hashlib.sha256(pending.read_bytes()).hexdigest() != digest:
            raise TruthSeparationError("pending acceptance result differs from the committed SHA-256")
        if final.exists():
            raise TruthSeparationError("both a pending and a final acceptance result exist")
        os.replace(pending, final)
    if not final.exists() or hashlib.sha256(final.read_bytes()).hexdigest() != digest:
        raise TruthSeparationError("acceptance-result.json is missing or differs from the committed SHA-256")
    if readonly:
        final.chmod(0o444)


def evaluate_outputs(out: Path, selection_manifest: dict, skybot_transport, *, adjudications: dict | None = None,
                     artificial: ArtificialObjectProvider | None = None, extra_audit: dict | None = None, on_truth=None,
                     before_truth=None, terminal_readonly: bool = False, window_inputs: dict | None = None,
                     require_complete_truth: bool = False, terminalize_incomplete: str | None = None, truth_sleep=None,
                     before_collection=None, purpose: str = "primary_prospective") -> dict:
    """Seal verification -> truth gate -> store-backed truth collection -> (complete or terminalized) scoring, P1-P5 ->
    committed acceptance-result.json. Returns the result, or ``{"state": "TRUTH_INCOMPLETE_RESUMABLE", ...}`` when
    ``require_complete_truth`` and collection is incomplete without an explicit terminalization reason."""
    import time

    out = Path(out)
    audit = Audit(out / "audit.jsonl")
    sealed = out / "sealed"
    windows = selection_manifest["windows"]
    sel_sha = sha256_text(canonical(selection_manifest))
    payloads, seal_ok = {}, {}
    for w in windows:
        for arm in ARMS:
            seal = ArmSeal(**json.loads((sealed / f"{w['window_id']}.{arm}.seal.json").read_text()))
            try:
                verify_seal(sealed, seal)
                seal_ok[(w["window_id"], arm)] = True
                audit.event("arm_seal_verified", window_id=w["window_id"], arm=arm, payload_sha256=seal.payload_sha256)
            except TruthSeparationError:
                seal_ok[(w["window_id"], arm)] = False
                audit.event("arm_seal_FAILED", window_id=w["window_id"], arm=arm)
            payloads[(w["window_id"], arm)] = json.loads((sealed / seal.path).read_text())
    gate = TruthGate(sealed, selection_manifest)
    if window_inputs is not None:  # production: only window-seal-verified, already-parsed inputs
        has_geometry = [w["window_id"] for w in windows if window_inputs[w["window_id"]]["geometry"] is not None]
        geometry = truth_windows_from_geometry(out, has_geometry, {k: window_inputs[k]["geometry"] for k in has_geometry})
    else:
        geometry = truth_windows_from_geometry(out, [w["window_id"] for w in windows if (out / "windows" / w["window_id"] / "geometry.json").exists()])
    provider = SkybotTruthProvider(geometry, skybot_transport, out / "truth" / "raw", sleep=truth_sleep or time.sleep)
    collector = GovernedTruthCollector(out, audit, provider, geometry, network=terminalize_incomplete is None)
    cache = collector.verify_cache()  # TruthStoreIntegrityError before any new query
    if before_collection is not None:
        before_collection()
    if before_truth is not None:
        before_truth()  # last fail-closed check (runtime identity, seals, adjudication); raising here means no truth was queried
    resumed = any(e["kind"] == "truth_gate_opening" for e in audit.events())
    if resumed:
        audit.event("truth_resume", certified_cached=cache["certified_cached"], terminalize=terminalize_incomplete is not None)
    else:
        audit.event("truth_gate_opening")
    truth_by_window: dict[str, WindowTruth] = {}
    try:
        truth_by_window = gate.open(collector)
    except TruthSeparationError as err:
        audit.event("truth_gate_refused", reason=str(err))
    missing = collector.missing()
    if missing:
        if require_complete_truth and terminalize_incomplete is None:
            audit.event("truth_collection_incomplete", missing_exposures=len(missing), missing=[[m["window_id"], m["exposure_id"]] for m in missing])
            return {"state": "TRUTH_INCOMPLETE_RESUMABLE", "missing": missing, "certified": len(collector._results)}
        if terminalize_incomplete is not None:
            audit.event("truth_terminalized_incomplete", reason=terminalize_incomplete[:500], missing_exposures=len(missing))
    queries = [e for e in audit.events() if e["kind"] == "truth_query"]
    integrity = truth_integrity(audit.events(), len(windows) * len(ARMS))
    # ---- scoring (only windows whose truth is certified complete), acceptance, reporting
    arm_scores = {a: [] for a in ARMS}
    arm_windows = {a: [] for a in ARMS}
    adjudications = adjudications or {}
    for w in windows:
        wid = w["window_id"]
        if window_inputs is not None:
            wr = window_inputs[wid]["worker_result"] or {}
        else:
            wr = json.loads((out / "windows" / wid / "worker-result.json").read_text()) if (out / "windows" / wid / "worker-result.json").exists() else {}
        res = wr.get("resources", {})
        for arm in ARMS:
            payload = payloads[(wid, arm)]
            status = payload.get("status", "EXECUTED")
            failure = payload.get("failure") or {}
            rec = acceptance.WindowRecord(wid, status if status in acceptance.ARM_STATUSES else "FAILED",
                                          failure=failure.get("type"), failure_class=failure.get("class"), seal_verified=seal_ok[(wid, arm)],
                                          wall_seconds=res.get("wall_seconds"), peak_rss_gib=res.get("peak_rss_gib"), scratch_gib=res.get("scratch_gib"),
                                          capacity_error=failure.get("class") in acceptance.CAPACITY_CLASSES,
                                          adjudications={k: v for k, v in adjudications.get(arm, {}).items()},
                                          objective_stationary=acceptance.objective_stationary_ids(payload),
                                          candidate_ids=[c["candidate_id"] for c in payload.get("candidates", [])])
            truth = truth_by_window.get(wid)
            if status == "EXECUTED":
                rec.coverage_complete_tiles = bool(payload["coverage"]["complete_exactly_once"])
                if truth is not None and truth.coverage_complete:
                    score = scoring.score_window(payload, truth)
                    rec.score = score
                    arm_scores[arm].append(score)
            arm_windows[arm].append(rec)
    verdicts, summaries = {}, {}
    for arm in ARMS:
        ev = acceptance.ArmEvidence(arm, arm_windows[arm], len(windows), integrity["opened_after_all_seals"], integrity["truth_calls_before_seals"])
        verdicts[arm] = acceptance.evaluate_arm(ev)
        if purpose != "primary_prospective":  # revision 7: an engineering replay can never carry a prospective verdict
            verdicts[arm] = acceptance.non_prospective(verdicts[arm], purpose)
        summaries[arm] = scoring.summarize(arm_scores[arm]) if arm_scores[arm] else {}
    artificial = artificial or ArtificialObjectProvider()
    unresolved = [{"candidate_id": c} for s in arm_scores["A"] + arm_scores["B"] for c in s["unresolved_candidate_ids"]]
    result = {
        "selection_manifest_sha256": sel_sha, "config_sha256": FROZEN.sha256(), "operations_policy_sha256": OPS.sha256(),
        "purpose": purpose, "prospective": purpose == "primary_prospective",
        "verdicts": verdicts, "scoring_summary": summaries,
        "operational": {a: metrics.operational_summary([p for (wid, arm), p in payloads.items() if arm == a]) for a in ARMS},
        "arm_comparison": metrics.compare_arms(arm_scores["A"], arm_scores["B"]),
        "p1_evidence_concentration": {a: metrics.p1_evidence_concentration(arm_scores[a]) for a in ARMS},
        "adjudication_report": {a: metrics.adjudication_report(arm_scores[a], adjudications.get(a, {}),
                                                               objective={r.window_id: r.objective_stationary for r in arm_windows[a]}) for a in ARMS},
        "stratified_report": {a: metrics.stratified_report(selection_manifest, arm_scores[a]) for a in ARMS},
        "rate_bin_report": {a: metrics.rate_bin_report(arm_scores[a]) for a in ARMS},
        "arm_b_static_veto_report": metrics.static_veto_report(selection_manifest, payloads),
        "availability_report": metrics.availability_report(payloads),
        "artificial_object_dispositions": [vars(x) for x in artificial.check(unresolved)],
        "truth_collection": {"certified_exposures": len(collector._results), "missing_exposures": [[m["window_id"], m["exposure_id"]] for m in missing],
                             "terminalized_incomplete": terminalize_incomplete is not None, "terminalization_reason": terminalize_incomplete,
                             "scored_windows_require_certified_truth": True},
        "truth_audit": {"last_seal_seq": max((e["seq"] for e in audit.events() if e["kind"] == "arm_seal_verified"), default=0),
                        "truth_queries": len(queries), "truth_calls_before_seals": integrity["truth_calls_before_seals"],
                        "opened_after_all_seals": integrity["opened_after_all_seals"], "p5_scope": P5_SCOPE, **(extra_audit or {})},
        "per_window_scores": {f"{s['window_id']}.{a}": s for a in ARMS for s in arm_scores[a]},
    }
    _commit_acceptance(out, audit, result, readonly=terminal_readonly)
    if on_truth is not None:  # post-truth exploratory hook: runs after P1-P5 are committed and cannot change them
        on_truth(truth_by_window, payloads)
    return result


# ------------------------------------------------------------------------------------- finalize ----
_REFUSALS = (AuthorisationError, ReviewGateError, TruthSeparationError, FileNotFoundError, review_mod.ReviewError)


def _verify_review_state(out: Path, receipt: dict, events: list[dict]) -> dict:
    if receipt["blind_review_requested"]:
        try:
            gate = review_mod.verify_review(out)
        except review_mod.ReviewError as exc:
            raise ReviewGateError(str(exc)) from exc
        if gate["state"] == "OPEN":
            raise ReviewGateError("blind visual review was requested: seal the human-review record (or waive it explicitly) before finalize")
    else:
        gate = {"state": "NOT_REQUESTED"}
    governing = _governing_review_gate(events)
    if governing is not None:
        recorded = {k: v for k, v in governing.items() if k not in ("seq", "kind", "chain")}
        if recorded != {k: v for k, v in gate.items() if k != "window_status"}:
            raise ReviewGateError("the human-review record changed after pipeline truth began")
    return gate


def _governing_review_gate(events: list[dict]) -> dict | None:
    """The review_gate event that preceded the first truth_gate_opening (None while no truth has begun)."""
    opening = next((e["seq"] for e in events if e["kind"] == "truth_gate_opening"), None)
    if opening is None:
        return None
    gates = [e for e in events if e["kind"] == "review_gate" and e["seq"] < opening]
    if not gates:
        raise HandoffIntegrityError("pipeline truth opened without a preceding review gate")
    return gates[-1]


def _post_truth(out: Path, marks, window_status, truth_by_window, payloads, status: dict, purpose: str) -> None:
    """Exploratory and non-gating: P1-P5 and the verdict are already committed; a failure here is recorded, never fatal."""
    try:
        d = serendipity.disposition(out, marks, window_status, payloads, truth_by_window, purpose=purpose)
        write_text(out / "serendipity-disposition.json", json.dumps(d, indent=1, sort_keys=True, default=float), readonly=True)
    except Exception as exc:
        status.update(status="FAILED", error_type=type(exc).__name__, error_message=str(exc)[:500])
        try:
            failed = {"status": "SERENDIPITY_DISPOSITION_FAILED", "error_type": type(exc).__name__, "error_message": str(exc)[:500],
                      "gating": False, "p1_p5_unaffected": True}
            write_text(out / "serendipity-disposition.json", json.dumps(failed, indent=1, sort_keys=True), readonly=True)
        except Exception:  # the audit event still records the failure
            pass


def _terminal_receipt(out: Path, receipt: dict, ledger: AttemptLedger | None) -> dict:
    """Terminal receipt built only from committed artifacts and the audit chain (identical on normal and recovery paths)."""
    events = verify_audit_file(out / "audit.jsonl")[2]
    done = [e for e in events if e["kind"] == "finalize_complete"]
    committed = [e for e in events if e["kind"] == "acceptance_committed"]
    if len(done) != 1 or len(committed) != 1:
        raise TruthSeparationError("terminal receipt requires exactly one acceptance_committed and one finalize_complete event")
    result = json.loads((out / "acceptance-result.json").read_text())
    seren = next((e for e in reversed(events) if e["kind"] == "serendipity_disposition"), {"status": "NOT_RUN"})
    adj = next((e for e in events if e["kind"] == "adjudication_sealed"), {})
    gate = _governing_review_gate(events) or {}
    final = {"status": "EXECUTED", "state": "FINALIZED", "mode": receipt["mode"], "freeze_sha256": receipt["freeze_sha256"], "code_commit": receipt["code_commit"],
             "metadata_pool_sha256": receipt["metadata_pool_sha256"], "selection_sha256": receipt["selection_sha256"],
             "execution_attempt_id": receipt.get("execution_attempt_id"),
             "purpose": result.get("purpose", "primary_prospective"), "prospective": result.get("prospective", True),
             "attempt_ledger_id": ledger.ledger_id if ledger is not None else None,
             "execute_receipt_sha256": hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest(), "audit_events": done[0]["seq"], "audit_chain_head": done[0]["chain"],
             "verdicts": {a: result["verdicts"][a]["verdict"] for a in ARMS}, "truth_audit": result["truth_audit"], "truth_collection": result["truth_collection"],
             "review_gate": gate.get("state"), "acceptance_result_sha256": committed[0]["acceptance_result_sha256"],
             "window_seals_sha256": receipt["window_seals_sha256"], "adjudication_record_sha256": adj.get("record_sha256"),
             "operations_policy_sha256": receipt.get("operations_policy_sha256"), "runtime_environment": receipt.get("runtime_environment"),
             "serendipity_disposition_status": seren.get("status"), "serendipity_error": {k: v for k, v in seren.items() if k in ("error_type", "error_message")} or None,
             "serendipity_disposition_sha256": hashlib.sha256((out / "serendipity-disposition.json").read_bytes()).hexdigest() if (out / "serendipity-disposition.json").exists() else None}
    write_text(out / "EXECUTION-RECEIPT.json", json.dumps(final, indent=1, sort_keys=True), readonly=True)
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*"))
              if p.is_file() and not {"products", "packets", "visual"} & set(p.parts) and p.name != "FILE-HASHES.json"}
    write_text(out / "FILE-HASHES.json", json.dumps(hashes, indent=1, sort_keys=True), readonly=True)
    (out / "audit.jsonl").chmod(0o444)
    if ledger is not None:
        ledger.append("attempt_finalized", receipt.get("execution_attempt_id"),
                                                execution_receipt_sha256=hashlib.sha256((out / "EXECUTION-RECEIPT.json").read_bytes()).hexdigest())
    return final


def finalize(out: Path, skybot_transport, *, freeze_path: Path, authorisation_path: Path | None = None,
             artificial: ArtificialObjectProvider | None = None, expected_execute_receipt_sha256: str | None = None,
             repo_root: Path | None = None, require_production: bool = False, terminalize_incomplete_truth: str | None = None,
             truth_sleep=None) -> dict:
    """The only place truth may be opened. See the module docstring for run states and gate order.

    P2 adjudication labels are never an argument: they are read from the sealed ``adjudication/ADJUDICATION-RECORD.json``.
    Returns the terminal receipt, or ``{"state": "TRUTH_INCOMPLETE_RESUMABLE", ...}`` (not terminal; call again to resume,
    or pass ``terminalize_incomplete_truth=<reason>`` to terminalize INCONCLUSIVE without further queries)."""
    out = Path(out)
    audit = Audit(out / "audit.jsonl")  # recomputes the whole chain; AuditIntegrityError -> nothing is appended, no truth
    if audit.n == 0:
        raise HandoffIntegrityError("no audit log: execute has not run in this directory")
    assert_not_terminal(out, audit.events())  # TerminalStateError
    state = run_state(out, audit.events())
    if terminalize_incomplete_truth is not None and not str(terminalize_incomplete_truth).strip():
        raise ReviewGateError("an explicit, non-empty terminalization reason is required")
    ledger = None
    try:
        text = Path(freeze_path).read_text()
        freeze_sha = hashlib.sha256(text.encode()).hexdigest()
        package = json.loads(text)
        receipt = verify_execute_handoff(out, package, freeze_sha, audit.events(), expected_receipt_sha256=expected_execute_receipt_sha256)
        if require_production and (receipt.get("mode") != "production" or receipt.get("identity_enforced") is not True):
            raise RuntimeIdentityError("the production finalize command only accepts a run that was executed in enforced production mode")
        if require_production and expected_execute_receipt_sha256 is None:
            raise HandoffIntegrityError("the production finalize command requires the externally recorded execute-receipt SHA-256")
        offline = receipt.get("mode") != "production"
        enforce = bool(receipt.get("identity_enforced"))
        load_freeze(freeze_path, authorisation_path, offline_fixture=offline, repo_root=repo_root, enforce_identity=enforce)
        if not offline:
            auth = json.loads(Path(authorisation_path).read_text())
            if auth.get("execution_attempt_id") != receipt.get("execution_attempt_id"):
                raise AuthorisationError("the authorisation record names a different execution attempt than this run")
            if auth.get("purpose", "primary_prospective") != receipt.get("purpose", "primary_prospective"):
                raise AuthorisationError("the authorisation record names a different purpose than this run")
        ledger = _verify_attempt_ledger(out, receipt, freeze_sha)
        audit.event("finalize_start", execute_receipt_sha256=hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest(), identity_enforced=enforce,
                    run_state=state)
        gate = _verify_review_state(out, receipt, audit.events())
        selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
        labels, adjudication_sha = adjudication.load_sealed_adjudication(out, receipt, audit.events(), selection)
        arm_hashes = verify_all_seals(out, selection)
        _, window_inputs = verify_window_seals(out, selection, receipt["selection_sha256"], arm_hashes)
    except _REFUSALS as exc:
        audit.event("finalize_refused", reason=f"{type(exc).__name__}: {exc}")
        raise
    marks = review_mod.read_marks(out) if gate["state"] == "SEALED" else []
    window_status = gate.get("window_status") or {w["window_id"]: "NOT_REVIEWED" for w in selection["windows"]}
    if state == "ACCEPTANCE_COMMITTED":
        return _terminalize_only(out, audit, receipt, selection, window_inputs, marks, window_status, ledger)
    gate_seq = audit.event("review_gate", **{k: v for k, v in gate.items() if k != "window_status"}) if state == "PRE_TRUTH" else \
        _governing_review_gate(audit.events())["seq"]
    serendipity_status = {"status": "COMPLETE"}
    purpose = receipt.get("purpose", "primary_prospective")

    def post_truth(truth_by_window, payloads):
        _post_truth(out, marks, window_status, truth_by_window, payloads, serendipity_status, purpose)

    def before_truth():
        if enforce:
            verify_runtime_identity(package, repo_root=repo_root)
        hashes = verify_all_seals(out, selection)
        verify_window_seals(out, selection, receipt["selection_sha256"], hashes)
        events = verify_audit_file(out / "audit.jsonl")[2]
        recheck, _sha = adjudication.load_sealed_adjudication(out, receipt, events, selection)
        if recheck != labels:
            raise ReviewGateError("sealed adjudication labels changed between the gate and the truth opening")

    try:
        result = evaluate_outputs(out, selection, skybot_transport, adjudications=labels, artificial=artificial,
                                  extra_audit={"review_gate": gate["state"], "review_gate_seq": gate_seq, "adjudication_record_sha256": adjudication_sha},
                                  on_truth=post_truth, before_truth=before_truth, terminal_readonly=True, window_inputs=window_inputs,
                                  require_complete_truth=True, terminalize_incomplete=terminalize_incomplete_truth, truth_sleep=truth_sleep,
                                  purpose=receipt.get("purpose", "primary_prospective"))
    except _REFUSALS as exc:
        Audit(out / "audit.jsonl").event("finalize_refused", reason=f"{type(exc).__name__}: {exc}")
        raise
    if result.get("state") == "TRUTH_INCOMPLETE_RESUMABLE":
        return {**result, "resumable": True, "terminal": False}
    audit = Audit(out / "audit.jsonl")
    audit.event("serendipity_disposition", **serendipity_status)
    audit.event("finalize_complete", acceptance_result_sha256=hashlib.sha256((out / "acceptance-result.json").read_bytes()).hexdigest())
    audit.verify()  # completed chain verified again before the terminal receipt exists
    return _terminal_receipt(out, receipt, ledger)


def _verify_attempt_ledger(out: Path, receipt: dict, freeze_sha: str) -> AttemptLedger | None:
    """Revision 7: the run's attempt must be recorded in the CANONICAL ledger of its freeze, executed, bound to this exact
    execute receipt and of the receipt's purpose; a primary prospective run must be the first attempt of the freeze that
    opened pixels. Otherwise the run cannot produce prospective acceptance (refused before any truth query)."""
    aid = receipt.get("execution_attempt_id")
    if aid is None:
        if receipt.get("mode") == "production":
            raise AttemptLedgerError("a production run without an execution attempt cannot be finalized")
        return None  # offline fixture run without an attempt (development / unit tests): no ledger
    ledger = AttemptLedger.canonical(freeze_sha)
    if receipt.get("attempt_ledger") is None or Path(receipt["attempt_ledger"]).resolve() != ledger.path:
        raise AttemptLedgerError("the execute receipt does not name the canonical attempt ledger of this freeze")
    purpose = receipt.get("purpose", "primary_prospective")
    if ledger.state(aid) != "EXECUTED" or ledger.purpose(aid) != purpose:
        raise AttemptLedgerError(f"attempt {aid} is {ledger.state(aid)}/{ledger.purpose(aid)} in the canonical ledger, not EXECUTED/{purpose}")
    done = [e for e in ledger.events(aid) if e["kind"] == "attempt_execute_completed"]
    if len(done) != 1 or done[0].get("execute_receipt_sha256") != hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest():
        raise AttemptLedgerError("the canonical ledger does not bind this execute receipt")
    if purpose == "primary_prospective" and ledger.first_pixels_opened() != aid:
        raise AttemptLedgerError(f"the prospective sample of this freeze was first consumed by attempt {ledger.first_pixels_opened()}: "
                                 "this run cannot produce prospective acceptance")
    return ledger


def _terminalize_only(out: Path, audit: Audit, receipt: dict, selection: dict, window_inputs: dict, marks, window_status, ledger) -> dict:
    """Recovery after acceptance_committed: finish the committed acceptance file, the non-gating disposition (from cached,
    certified truth only; zero network), finalize_complete and the terminal receipt. Never scores or queries again."""
    events = audit.events()
    committed = [e for e in events if e["kind"] == "acceptance_committed"]
    if len(committed) != 1:
        raise TruthSeparationError("exactly one acceptance_committed event is required for terminalization recovery")
    audit.event("terminalization_recovery", acceptance_result_sha256=committed[0]["acceptance_result_sha256"])
    _finish_acceptance_rename(out, committed[0]["acceptance_result_sha256"], readonly=True)
    if not any(e["kind"] == "serendipity_disposition" for e in events):
        status = {"status": "COMPLETE"}
        p = out / "serendipity-disposition.json"
        if p.exists():  # written but never recorded: set aside, regenerate
            os.replace(p, out / "serendipity-disposition.json.uncommitted")
        try:
            has_geometry = [w["window_id"] for w in selection["windows"] if window_inputs[w["window_id"]]["geometry"] is not None]
            geometry = truth_windows_from_geometry(out, has_geometry, {k: window_inputs[k]["geometry"] for k in has_geometry})

            def no_network(url, params):
                raise RuntimeError("terminalization recovery never queries truth")

            provider = SkybotTruthProvider(geometry, no_network, out / "truth" / "raw")
            collector = GovernedTruthCollector(out, audit, provider, geometry, network=False)
            collector.verify_cache()
            truth_by_window = {wid: collector.query(wid) for wid in geometry}
            payloads = {}
            for w in selection["windows"]:
                for arm in ARMS:
                    seal = ArmSeal(**json.loads((out / "sealed" / f"{w['window_id']}.{arm}.seal.json").read_text()))
                    payloads[(w["window_id"], arm)] = json.loads((out / "sealed" / seal.path).read_text())
            _post_truth(out, marks, window_status, truth_by_window, payloads, status, receipt.get("purpose", "primary_prospective"))
        except Exception as exc:
            status.update(status="FAILED", error_type=type(exc).__name__, error_message=str(exc)[:500])
        audit.event("serendipity_disposition", **status)
    if not any(e["kind"] == "finalize_complete" for e in audit.events()):
        audit.event("finalize_complete", acceptance_result_sha256=committed[0]["acceptance_result_sha256"])
    audit.verify()
    return _terminal_receipt(out, receipt, ledger)
