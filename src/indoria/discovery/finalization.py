"""Truth-opening half of the governed run (``finalize``): the only module that imports truth, provider, scoring,
acceptance, metrics, serendipity or the TruthGate. Never imported by the ``execute`` command path (tested).

Gate order inside ``finalize`` (every refusal happens before any truth-provider invocation and, when the audit chain is
intact, is itself recorded as ``finalize_refused``):

1. the whole audit hash chain is recomputed (AuditIntegrityError otherwise) and the run must not already be terminal;
2. the supplied freeze package is hashed and the execute handoff is verified (receipt, audit anchor, selection, window set,
   arm seals, visual-stage record contents and self-hash);
3. runtime identity (git HEAD, configuration, runner, pinned modules, no tracked modification) and, for production runs, the
   authorisation record are verified against that freeze;
4. the human-review record (seal or waiver) is verified and bound to this exact execute identity;
5. immediately before the truth gate opens, identity and every arm seal are verified once more.
   The sealed adjudication record (verified against the audit chain and the execute identity) is the only source of P2 labels, and
   the window execution seals bind the geometry (truth-query context) and worker resources (P4) that finalize reads.
Afterwards the full chain is verified again before the terminal receipt is written; terminal outputs are read-only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

from indoria.discovery import acceptance, adjudication, metrics, scoring
from indoria.discovery import review as review_mod
from indoria.discovery import serendipity
from indoria.discovery.config import FROZEN
from indoria.discovery.execution import (
    ARMS,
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
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal, verify_seal
from indoria.discovery.sealing import TruthGate
from indoria.discovery.truth import WindowTruth
from indoria.discovery.truth_provider import ArtificialObjectProvider, SkybotTruthProvider
from indoria.discovery.window_exec import write_text


# --------------------------------------------------------------------------------- evaluation ----
def _wcs(header_string: str) -> WCS:
    return WCS(fits.Header.fromstring(header_string))


def truth_windows_from_geometry(out: Path, window_ids: list[str], geometry_by_window: dict | None = None) -> dict:
    """``geometry_by_window`` carries geometry parsed from window-seal-verified bytes (production); without it the file is read (dev tools)."""
    windows = {}
    for wid in window_ids:
        g = geometry_by_window[wid] if geometry_by_window is not None else json.loads((Path(out) / "windows" / wid / "geometry.json").read_text())
        exps = []
        for e in g["exposures"]:
            w, (ny, nx) = _wcs(e["wcs_header"]), e["shape"]

            def ok(ra, dec, w=w, ny=ny, nx=nx):
                x, y = w.world_to_pixel_values(ra, dec)
                return bool(20 <= x < nx - 20 and 20 <= y < ny - 20)
            exps.append({"exposure_id": e["exposure_id"], "midpoint_tai_mjd": e["midpoint_tai_mjd"], "midpoint_utc": e["midpoint_utc"], "footprint_ok": ok})
        windows[wid] = {"center": tuple(g["center"]), "radius_deg": g["radius_deg"], "exposures": exps}
    return windows


class _AuditedProvider:
    def __init__(self, inner, audit: Audit):
        self.inner, self.audit = inner, audit

    def query(self, window_id: str):
        self.audit.event("truth_query", window_id=window_id)
        return self.inner.query(window_id)


class _Partial:
    """Wrap the provider so a window without geometry (e.g. a failed window) yields incomplete truth."""

    def __init__(self, provider, geometry):
        self.provider, self.geometry = provider, geometry

    def query(self, window_id):
        if window_id not in self.geometry:
            return WindowTruth(window_id, (), {}, {}, (), False, {"error": "window has no geometry (acquisition failed)"})
        return self.provider.query(window_id)


def evaluate_outputs(out: Path, selection_manifest: dict, skybot_transport, *, adjudications: dict | None = None,
                     artificial: ArtificialObjectProvider | None = None, extra_audit: dict | None = None, on_truth=None,
                     before_truth=None, terminal_readonly: bool = False, window_inputs: dict | None = None) -> dict:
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
    last_seal_seq = audit.n
    gate = TruthGate(sealed, selection_manifest)
    if window_inputs is not None:  # production: only window-seal-verified, already-parsed inputs
        has_geometry = [w["window_id"] for w in windows if window_inputs[w["window_id"]]["geometry"] is not None]
        geometry = truth_windows_from_geometry(out, has_geometry, {k: window_inputs[k]["geometry"] for k in has_geometry})
    else:
        geometry = truth_windows_from_geometry(out, [w["window_id"] for w in windows if (out / "windows" / w["window_id"] / "geometry.json").exists()])
    provider = SkybotTruthProvider(geometry, skybot_transport, out / "truth" / "raw")
    if before_truth is not None:
        before_truth()  # last fail-closed check (runtime identity); raising here means no truth was opened
    audit.event("truth_gate_opening")
    truth_by_window: dict[str, WindowTruth] = {}
    try:
        opened = gate.open(_AuditedProvider(_Partial(provider, geometry), audit))
        truth_by_window = opened
    except TruthSeparationError as err:
        audit.event("truth_gate_refused", reason=str(err))
    queries = [e for e in audit.events() if e["kind"] == "truth_query"]
    truth_calls_before_seals = sum(1 for e in queries if e["seq"] < last_seal_seq)
    opened_after = bool(truth_by_window) and all(e["seq"] > last_seal_seq for e in queries)
    # ---- scoring, acceptance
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
            rec = acceptance.WindowRecord(wid, status if status in ("EXECUTED", "ARM_B_UNAVAILABLE") else "FAILED",
                                          failure=(payload.get("failure") or {}).get("type"), seal_verified=seal_ok[(wid, arm)],
                                          wall_seconds=res.get("wall_seconds"), peak_rss_gib=res.get("peak_rss_gib"), scratch_gib=res.get("scratch_gib"),
                                          adjudications={k: v for k, v in adjudications.get(arm, {}).items()})
            if status == "EXECUTED" and wid in truth_by_window:
                score = scoring.score_window(payload, truth_by_window[wid])
                rec.score = score
                rec.coverage_complete_tiles = bool(payload["coverage"]["complete_exactly_once"])
                arm_scores[arm].append(score)
            elif status == "EXECUTED":
                rec.coverage_complete_tiles = bool(payload["coverage"]["complete_exactly_once"])
            arm_windows[arm].append(rec)
    verdicts, summaries = {}, {}
    for arm in ARMS:
        ev = acceptance.ArmEvidence(arm, arm_windows[arm], len(windows), opened_after, truth_calls_before_seals)
        verdicts[arm] = acceptance.evaluate_arm(ev)
        summaries[arm] = scoring.summarize(arm_scores[arm]) if arm_scores[arm] else {}
    artificial = artificial or ArtificialObjectProvider()
    unresolved = [{"candidate_id": c} for s in arm_scores["A"] + arm_scores["B"] for c in s["unresolved_candidate_ids"]]
    result = {
        "selection_manifest_sha256": sel_sha, "config_sha256": FROZEN.sha256(), "verdicts": verdicts, "scoring_summary": summaries,
        "operational": {a: metrics.operational_summary([p for (wid, arm), p in payloads.items() if arm == a]) for a in ARMS},
        "arm_comparison": metrics.compare_arms(arm_scores["A"], arm_scores["B"]),
        "adjudication_report": {a: metrics.adjudication_report(arm_scores[a], adjudications.get(a, {})) for a in ARMS},
        "artificial_object_dispositions": [vars(x) for x in artificial.check(unresolved)],
        "truth_audit": {"events": len(audit.events()), "last_seal_seq": last_seal_seq, "truth_queries": len(queries),
                        "truth_calls_before_seals": truth_calls_before_seals, "opened_after_all_seals": opened_after, "chain_head": audit.prev,
                        **(extra_audit or {})},
        "per_window_scores": {f"{s['window_id']}.{a}": s for a in ARMS for s in arm_scores[a]},
    }
    write_text(out / "acceptance-result.json", json.dumps(result, indent=1, sort_keys=True, default=float), readonly=terminal_readonly)
    if on_truth is not None:  # post-truth exploratory hook: runs after P1-P5 are written and cannot change them
        on_truth(truth_by_window, payloads)
    return result


# ------------------------------------------------------------------------------------- finalize ----
_REFUSALS = (AuthorisationError, ReviewGateError, TruthSeparationError, FileNotFoundError, review_mod.ReviewError)


def finalize(out: Path, skybot_transport, *, freeze_path: Path, authorisation_path: Path | None = None,
             artificial: ArtificialObjectProvider | None = None, expected_execute_receipt_sha256: str | None = None,
             repo_root: Path | None = None, require_production: bool = False) -> dict:
    """The only place truth may be opened. See the module docstring for the gate order.

    P2 adjudication labels are never an argument: they are read from the sealed ``adjudication/ADJUDICATION-RECORD.json``."""
    out = Path(out)
    audit = Audit(out / "audit.jsonl")  # recomputes the whole chain; AuditIntegrityError -> nothing is appended, no truth
    if audit.n == 0:
        raise HandoffIntegrityError("no audit log: execute has not run in this directory")
    assert_not_terminal(out, audit.events())  # TerminalStateError: finalize is one-shot
    try:
        text = Path(freeze_path).read_text()
        freeze_sha = hashlib.sha256(text.encode()).hexdigest()
        package = json.loads(text)
        receipt = verify_execute_handoff(out, package, freeze_sha, audit.events(), expected_receipt_sha256=expected_execute_receipt_sha256)
        if require_production and (receipt.get("mode") != "production" or receipt.get("identity_enforced") is not True):
            raise RuntimeIdentityError("the production finalize command only accepts a run that was executed in enforced production mode")
        offline = receipt.get("mode") != "production"
        enforce = bool(receipt.get("identity_enforced"))
        load_freeze(freeze_path, authorisation_path, offline_fixture=offline, repo_root=repo_root, enforce_identity=enforce)
        audit.event("finalize_start", execute_receipt_sha256=hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest(), identity_enforced=enforce)
        if receipt["blind_review_requested"]:
            try:
                gate = review_mod.verify_review(out)
            except review_mod.ReviewError as exc:
                raise ReviewGateError(str(exc)) from exc
            if gate["state"] == "OPEN":
                raise ReviewGateError("blind visual review was requested: seal the human-review record (or waive it explicitly) before finalize")
        else:
            gate = {"state": "NOT_REQUESTED"}
        selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
        labels, adjudication_sha = adjudication.load_sealed_adjudication(out, receipt, audit.events(), selection)
        arm_hashes = verify_all_seals(out, selection)
        _, window_inputs = verify_window_seals(out, selection, receipt["selection_sha256"], arm_hashes)
    except _REFUSALS as exc:
        audit.event("finalize_refused", reason=f"{type(exc).__name__}: {exc}")
        raise
    gate_seq = audit.event("review_gate", **{k: v for k, v in gate.items() if k != "window_status"})
    marks = review_mod.read_marks(out) if gate["state"] == "SEALED" else []
    window_status = gate.get("window_status") or {w["window_id"]: "NOT_REVIEWED" for w in selection["windows"]}

    serendipity_status = {"status": "COMPLETE"}

    def post_truth(truth_by_window, payloads):
        """Exploratory and non-gating: P1-P5 and the verdict are already written; a failure here is recorded, never fatal."""
        try:
            d = serendipity.disposition(out, marks, window_status, payloads, truth_by_window)
            write_text(out / "serendipity-disposition.json", json.dumps(d, indent=1, sort_keys=True, default=float), readonly=True)
        except Exception as exc:
            serendipity_status.update(status="FAILED", error_type=type(exc).__name__, error_message=str(exc)[:500])
            try:
                failed = {"status": "SERENDIPITY_DISPOSITION_FAILED", "error_type": type(exc).__name__, "error_message": str(exc)[:500],
                          "gating": False, "p1_p5_unaffected": True}
                write_text(out / "serendipity-disposition.json", json.dumps(failed, indent=1, sort_keys=True), readonly=True)
            except Exception:  # the audit event below still records the failure
                pass

    def before_truth():
        if enforce:
            verify_runtime_identity(package, repo_root=repo_root)
        hashes = verify_all_seals(out, selection)
        verify_window_seals(out, selection, receipt["selection_sha256"], hashes)
        events = verify_audit_file(out / "audit.jsonl")[2]
        recheck, _sha = adjudication.load_sealed_adjudication(out, receipt, events, selection)
        if recheck != labels:
            raise ReviewGateError("sealed adjudication labels changed between the gate and the truth opening")

    result = evaluate_outputs(out, selection, skybot_transport, adjudications=labels, artificial=artificial,
                              extra_audit={"review_gate": gate["state"], "review_gate_seq": gate_seq, "adjudication_record_sha256": adjudication_sha},
                              on_truth=post_truth, before_truth=before_truth, terminal_readonly=True, window_inputs=window_inputs)
    audit = Audit(out / "audit.jsonl")
    audit.event("serendipity_disposition", **serendipity_status)
    audit.event("finalize_complete", acceptance_result_sha256=hashlib.sha256((out / "acceptance-result.json").read_bytes()).hexdigest())
    audit.verify()  # completed chain verified again before the terminal receipt exists
    final = {"status": "EXECUTED", "state": "FINALIZED", "mode": receipt["mode"], "freeze_sha256": receipt["freeze_sha256"], "code_commit": receipt["code_commit"],
             "metadata_pool_sha256": receipt["metadata_pool_sha256"], "selection_sha256": receipt["selection_sha256"],
             "execute_receipt_sha256": hashlib.sha256(_receipt_path(out).read_bytes()).hexdigest(), "audit_events": audit.n, "audit_chain_head": audit.prev,
             "verdicts": {a: result["verdicts"][a]["verdict"] for a in ARMS}, "truth_audit": result["truth_audit"], "review_gate": gate["state"],
             "acceptance_result_sha256": hashlib.sha256((out / "acceptance-result.json").read_bytes()).hexdigest(),
             "window_seals_sha256": receipt["window_seals_sha256"], "adjudication_record_sha256": adjudication_sha,
             "serendipity_disposition_status": serendipity_status["status"], "serendipity_error": {k: v for k, v in serendipity_status.items() if k != "status"} or None,
             "serendipity_disposition_sha256": hashlib.sha256((out / "serendipity-disposition.json").read_bytes()).hexdigest() if (out / "serendipity-disposition.json").exists() else None}
    write_text(out / "EXECUTION-RECEIPT.json", json.dumps(final, indent=1, sort_keys=True), readonly=True)
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*"))
              if p.is_file() and not {"products", "packets", "visual"} & set(p.parts) and p.name != "FILE-HASHES.json"}
    write_text(out / "FILE-HASHES.json", json.dumps(hashes, indent=1, sort_keys=True), readonly=True)
    (out / "audit.jsonl").chmod(0o444)
    return final
