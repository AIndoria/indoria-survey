"""Governed pre-truth adjudication stage (no truth, scoring, acceptance or metrics imports).

The candidate adjudication labels are verdict-relevant: ``stationary_chain`` can fail P2 and ``undecided`` can make it
INCONCLUSIVE. They are therefore a sealed pre-truth input, not a mutable attachment to ``finalize``.

Workflow (all after ``execute`` and before ``finalize``)::

    run_discovery_benchmark.py adjudicate seal --freeze F --authorisation A --out DIR --labels J | --none

Revision 6 protocol (``PROTOCOL``; its SHA-256 is recorded in every record):

* vocabulary ``ADJUDICATION_LABELS`` is truth-neutral: ``stationary_chain``, ``artifact_or_residual``,
  ``plausible_real_mover``, ``undecided``. The revision-5 label ``known_object_unlisted_in_truth`` is removed (it cannot be
  established blind without consulting a known-object source) and is rejected, as is any other label;
* ``labels`` is ``{"A": {candidate_id: entry}, "B": {...}}``; every non-``undecided`` entry is an object with
  ``label``, ``evidence`` (non-empty list of run-relative paths of sealed pre-truth evidence of THAT candidate: its packet
  files under ``windows/<window>/packets/<arm>/<candidate_id>/``, its window's ``visual/<window>/`` products, or its sealed
  arm payload), ``justification`` (>= 20 characters), ``reviewer``, ``timestamp_utc`` (``YYYY-MM-DDTHH:MM:SSZ``) and
  ``attests_no_known_object_lookup: true`` (the reviewer attests ``ATTESTATION``). ``undecided`` may be given as the bare
  string or an object; an absent candidate is ``undecided``;
* the SHA-256 of every evidence file is recorded at sealing and re-verified whenever the record is loaded;
* a candidate whose sealed objective stationary-chain evidence is positive may only be labelled ``stationary_chain`` or
  ``undecided``: a human can never weaken an objective finding (P2 hard-fails on it regardless);
* the record ``adjudication/ADJUDICATION-RECORD.json`` is written read-only with a self-hash and is bound to the execute
  receipt file SHA, freeze, selection, window set, aggregate arm-seal and window-seal hashes and the candidate-ID set;
  it is committed crash-safely (pending file -> audit ``adjudication_sealed`` -> rename);
* the stage refuses once the run is terminal or pipeline truth has begun. Post-truth known-object disposition is a
  separate reporting stage (``acceptance-result.json`` / serendipity) and never alters this record.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from indoria.discovery.execution import (
    ARMS,
    Audit,
    ReviewGateError,
    assert_pre_truth,
    load_freeze,
    verify_execute_handoff,
)
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal

ADJUDICATION_LABELS = ("stationary_chain", "artifact_or_residual", "plausible_real_mover", "undecided")
REMOVED_LABELS = ("known_object_unlisted_in_truth", "plausible_unidentified_mover")
RECORD_PATH = Path("adjudication") / "ADJUDICATION-RECORD.json"
PENDING_PATH = Path("adjudication") / "ADJUDICATION-RECORD.json.pending"
SCHEMA = "indoria-adjudication-record-v2"
ATTESTATION = ("I did not consult MPC, JPL Horizons, IMCCE SkyBoT, ALeRCE, Lasair, Fink or any other known-object, ephemeris or "
               "alert service, catalogue or prior-phase truth for any candidate in this run before sealing this record.")
PROTOCOL = """Indoria Phase-07 pre-truth adjudication protocol v1 (revision 6)
1. Inputs: only the sealed pre-truth evidence of this run (candidate packets, the window's blind visual products, the sealed
   arm payload). No known-object, ephemeris, alert or catalogue service, and no prior-phase truth, may be consulted.
2. Labels (truth-neutral): stationary_chain = the member positions show a static source persisting at fixed sky positions
   (fixed-position raw blink/measurements), i.e. the demonstrated Phase-05 A/B failure class; artifact_or_residual = the
   members are detector artifacts, subtraction residuals, ghosts, satellite/streak fragments or noise, with no consistent
   moving point source; plausible_real_mover = a consistent moving point source in the moving-frame and fixed-position
   evidence, not static; undecided = the evidence does not support a responsible decision.
3. When in doubt between stationary_chain and any other label, label stationary_chain or undecided, never a weaker label.
   A candidate whose sealed objective stationary-chain evidence is positive may only be stationary_chain or undecided.
4. Every non-undecided label carries the evidence files viewed, a justification, the reviewer identity, a UTC timestamp and
   the no-known-object-lookup attestation. Absent candidates are undecided.
5. The record is sealed once, before pipeline truth. Post-truth known-object disposition is reported separately and never
   changes this record."""
PROTOCOL_SHA256 = hashlib.sha256(PROTOCOL.encode()).hexdigest()
ENTRY_FIELDS = ("label", "evidence", "justification", "reviewer", "timestamp_utc", "attests_no_known_object_lookup")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class AdjudicationError(ReviewGateError):
    """The pre-truth adjudication record is missing, invalid, edited, or belongs to a different execution."""


def record_digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return sha256_text(json.dumps(body, indent=1, sort_keys=True))


def _sealed_payloads(out: Path, selection: dict):
    sealed = Path(out) / "sealed"
    for w in selection["windows"]:
        for arm in ARMS:
            seal = ArmSeal(**json.loads((sealed / f"{w['window_id']}.{arm}.seal.json").read_text()))
            text = (sealed / seal.path).read_text()
            if sha256_text(text) != seal.payload_sha256:
                raise AdjudicationError(f"sealed output for arm {arm} changed after sealing")
            yield w["window_id"], arm, seal, json.loads(text)


def candidate_ids(out: Path, selection: dict) -> dict[str, list[str]]:
    """Candidate IDs per arm, read from the sealed arm payloads (each payload is hashed against its seal as it is read)."""
    ids: dict[str, set[str]] = {a: set() for a in ARMS}
    for _wid, arm, _seal, payload in _sealed_payloads(out, selection):
        ids[arm].update(c["candidate_id"] for c in payload.get("candidates", []))
    return {a: sorted(v) for a, v in ids.items()}


def candidate_context(out: Path, selection: dict) -> dict:
    """(arm, candidate_id) -> {"window_id", "seal_path", "objective_stationary"} from the sealed payloads."""
    ctx = {}
    for wid, arm, seal, payload in _sealed_payloads(out, selection):
        ev = (payload.get("stationary_evidence") or {}).get("candidates", {})
        for c in payload.get("candidates", []):
            ctx[(arm, c["candidate_id"])] = {"window_id": wid, "seal_path": f"sealed/{seal.path}",
                                              "objective_stationary": (ev.get(c["candidate_id"]) or {}).get("objective_stationary_chain")}
    return ctx


def _binding(receipt_file_sha: str, receipt: dict, ids: dict) -> dict:
    return {"execute_receipt_sha256": receipt_file_sha, "freeze_sha256": receipt["freeze_sha256"], "selection_sha256": receipt["selection_sha256"],
            "window_ids": receipt["window_ids"], "algorithmic_seals_sha256": receipt["algorithmic_seals_sha256"],
            "window_seals_sha256": receipt["window_seals_sha256"], "candidates_sha256": sha256_text(canonical(ids))}


def _evidence_allowed(rel: str, arm: str, cid: str, ctx: dict) -> bool:
    wid = ctx["window_id"]
    return (rel.startswith(f"windows/{wid}/packets/{arm}/{cid}/") or rel.startswith(f"visual/{wid}/") or rel == ctx["seal_path"])


def _check_evidence(out: Path, paths, arm: str, cid: str, ctx: dict, *, recorded: dict | None = None) -> dict:
    if not isinstance(paths, list) or not paths:
        raise AdjudicationError(f"{arm}/{cid}: a decided label needs at least one evidence file")
    hashes = {}
    root = Path(out).resolve()
    for rel in paths:
        if not isinstance(rel, str) or rel.startswith("/") or ".." in Path(rel).parts:
            raise AdjudicationError(f"{arm}/{cid}: evidence pointer {rel!r} must be a run-relative path")
        if not _evidence_allowed(rel, arm, cid, ctx):
            raise AdjudicationError(f"{arm}/{cid}: evidence {rel!r} is not sealed pre-truth evidence of this candidate")
        p = (root / rel).resolve()
        if root not in p.parents or not p.is_file():
            raise AdjudicationError(f"{arm}/{cid}: evidence file {rel!r} does not exist in this run")
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    if recorded is not None and recorded != hashes:
        raise AdjudicationError(f"{arm}/{cid}: an evidence file changed after the adjudication record was sealed")
    return hashes


def _normalise_entry(arm: str, cid: str, entry, ctx: dict, out: Path, *, recorded: dict | None = None) -> dict:
    if entry == "undecided" or (isinstance(entry, dict) and entry.get("label") == "undecided"):
        return {"label": "undecided"}
    if isinstance(entry, str):
        if entry in REMOVED_LABELS:
            raise AdjudicationError(f"label {entry!r} was removed from the truth-neutral vocabulary {ADJUDICATION_LABELS}")
        if entry not in ADJUDICATION_LABELS:
            raise AdjudicationError(f"labels outside the frozen vocabulary {ADJUDICATION_LABELS}: [{entry!r}]")
        raise AdjudicationError(f"{arm}/{cid}: a decided label must be an object with {ENTRY_FIELDS} (protocol {PROTOCOL_SHA256[:12]})")
    if not isinstance(entry, dict):
        raise AdjudicationError(f"{arm}/{cid}: invalid adjudication entry")
    label = entry.get("label")
    if label in REMOVED_LABELS:
        raise AdjudicationError(f"label {label!r} was removed from the truth-neutral vocabulary {ADJUDICATION_LABELS}")
    if label not in ADJUDICATION_LABELS:
        raise AdjudicationError(f"labels outside the frozen vocabulary {ADJUDICATION_LABELS}: [{label!r}]")
    extra = set(entry) - set(ENTRY_FIELDS) - {"evidence_sha256"}
    if extra:
        raise AdjudicationError(f"{arm}/{cid}: unknown entry fields {sorted(extra)}")
    if ctx.get("objective_stationary") is True and label != "stationary_chain":
        raise AdjudicationError(f"{arm}/{cid}: the sealed objective stationary-chain evidence is positive; a human label cannot weaken it to {label!r}")
    just, reviewer, ts = entry.get("justification"), entry.get("reviewer"), entry.get("timestamp_utc")
    if not isinstance(just, str) or len(just.strip()) < 20:
        raise AdjudicationError(f"{arm}/{cid}: a concise justification (>= 20 characters) is required")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise AdjudicationError(f"{arm}/{cid}: reviewer identity is required")
    if not isinstance(ts, str) or not _TS.match(ts):
        raise AdjudicationError(f"{arm}/{cid}: timestamp_utc must be YYYY-MM-DDTHH:MM:SSZ")
    datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
    if entry.get("attests_no_known_object_lookup") is not True:
        raise AdjudicationError(f"{arm}/{cid}: the no-known-object-lookup attestation is required")
    hashes = _check_evidence(out, entry.get("evidence"), arm, cid, ctx, recorded=recorded)
    return {"label": label, "evidence": list(entry["evidence"]), "evidence_sha256": hashes, "justification": just, "reviewer": reviewer,
            "timestamp_utc": ts, "attests_no_known_object_lookup": True}


def _validate_labels(labels, ids: dict, ctx: dict, out: Path, *, recorded: bool = False) -> dict:
    if not isinstance(labels, dict) or not set(labels) <= set(ARMS):
        raise AdjudicationError(f"labels must be a mapping keyed by arm {ARMS}")
    clean = {}
    for arm in ARMS:
        per = labels.get(arm, {})
        if not isinstance(per, dict):
            raise AdjudicationError(f"labels for arm {arm} must be a mapping candidate_id -> entry")
        unknown = sorted(c for c in per if c not in set(ids[arm]))
        if unknown:
            raise AdjudicationError(f"labels for candidates that no sealed arm-{arm} payload contains: {unknown}")
        clean[arm] = {c: _normalise_entry(arm, c, per[c], ctx[(arm, c)], out,
                                          recorded=(per[c].get("evidence_sha256") if recorded and isinstance(per[c], dict) else None))
                      for c in sorted(per)}
    return clean


def labels_only(entries: dict) -> dict:
    """{arm: {candidate_id: label}} - the only part acceptance consumes."""
    return {arm: {c: e["label"] for c, e in per.items()} for arm, per in entries.items()}


def _recover_pending(out: Path, events: list[dict]) -> None:
    """Finish (event exists) or discard (no event: never committed) a pending record left by a crash."""
    pending, final = Path(out) / PENDING_PATH, Path(out) / RECORD_PATH
    if not pending.exists():
        return
    sealed = [e for e in events if e["kind"] == "adjudication_sealed"]
    if sealed and hashlib.sha256(pending.read_bytes()).hexdigest() == sealed[0]["record_file_sha256"] and not final.exists():
        pending.chmod(0o444)
        os.replace(pending, final)
    elif not sealed:
        pending.chmod(0o644)
        pending.unlink()


def seal_adjudication(out: Path, labels: dict, *, freeze_path: Path, authorisation_path: Path | None = None, repo_root: Path | None = None,
                      expected_execute_receipt_sha256: str | None = None) -> dict:
    """Seal the pre-truth adjudication record. ``labels == {}`` seals an explicit empty record. Reads no truth."""
    out = Path(out)
    audit = Audit(out / "audit.jsonl")
    if audit.n == 0:
        raise AdjudicationError("no audit log: execute has not run in this directory")
    assert_pre_truth(out, audit.events())  # TerminalStateError / TruthStartedError
    _recover_pending(out, audit.events())
    if (out / RECORD_PATH).exists() or any(e["kind"] == "adjudication_sealed" for e in audit.events()):
        raise AdjudicationError("an adjudication record is already sealed for this run")
    text = Path(freeze_path).read_text()
    freeze_sha = hashlib.sha256(text.encode()).hexdigest()
    package = json.loads(text)
    receipt = verify_execute_handoff(out, package, freeze_sha, audit.events(), expected_receipt_sha256=expected_execute_receipt_sha256)
    load_freeze(freeze_path, authorisation_path, offline_fixture=receipt.get("mode") != "production", repo_root=repo_root,
                enforce_identity=bool(receipt.get("identity_enforced")))
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    ids = candidate_ids(out, selection)
    ctx = candidate_context(out, selection)
    clean = _validate_labels(labels, ids, ctx, out)
    record = {"schema": SCHEMA, "labels": clean, "explicit_empty": not any(clean.values()), "label_count": sum(len(v) for v in clean.values()),
              "vocabulary": list(ADJUDICATION_LABELS), "protocol_sha256": PROTOCOL_SHA256, "attestation_text": ATTESTATION,
              "objective_stationary_candidates": sorted(f"{a}/{c}" for (a, c), v in ctx.items() if v["objective_stationary"] is True),
              "binding": _binding(hashlib.sha256((out / "EXECUTE-RECEIPT.json").read_bytes()).hexdigest(), receipt, ids)}
    record["record_sha256"] = record_digest(record)
    pending = out / PENDING_PATH
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps(record, indent=1, sort_keys=True))
    audit.event("adjudication_sealed", record_file_sha256=hashlib.sha256(pending.read_bytes()).hexdigest(), record_sha256=record["record_sha256"],
                label_count=record["label_count"], protocol_sha256=PROTOCOL_SHA256)
    _recover_pending(out, audit.events())
    return record


def load_sealed_adjudication(out: Path, receipt: dict, events: list[dict], selection: dict) -> tuple[dict, str]:
    """Verify the sealed record against the audit chain, the execute identity and its evidence files; return
    ({arm: {candidate_id: label}}, record_sha256). The record is parsed from the very bytes whose hash was checked."""
    out = Path(out)
    _recover_pending(out, events)
    path = out / RECORD_PATH
    if not path.exists():
        raise AdjudicationError("no sealed adjudication record: seal one (an explicit empty record if there is nothing to adjudicate) before finalize")
    sealed_events = [e for e in events if e["kind"] == "adjudication_sealed"]
    stops = [e for e in events if e["kind"] == "execute_stopped_before_truth"]
    if len(sealed_events) != 1 or not stops or sealed_events[0]["seq"] <= stops[0]["seq"]:
        raise AdjudicationError("the audit chain does not show exactly one adjudication seal after the execute stop")
    from indoria.discovery.governance import TRUTH_EVENT_KINDS

    if any(e["kind"] in TRUTH_EVENT_KINDS and e["seq"] < sealed_events[0]["seq"] for e in events):
        raise AdjudicationError("truth activity precedes the adjudication seal")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sealed_events[0]["record_file_sha256"]:
        raise AdjudicationError("adjudication record differs from the file hash recorded in the audit chain (edited or replaced)")
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        raise AdjudicationError("adjudication record is not valid JSON") from None
    if not isinstance(record, dict) or record.get("schema") != SCHEMA or record_digest(record) != record.get("record_sha256") \
            or record["record_sha256"] != sealed_events[0]["record_sha256"]:
        raise AdjudicationError("adjudication record fails its self-hash")
    if record.get("protocol_sha256") != PROTOCOL_SHA256 or record.get("attestation_text") != ATTESTATION:
        raise AdjudicationError("adjudication record was made under a different protocol or attestation")
    ids = candidate_ids(out, selection)
    ctx = candidate_context(out, selection)
    receipt_sha = hashlib.sha256((out / "EXECUTE-RECEIPT.json").read_bytes()).hexdigest()
    if record.get("binding") != _binding(receipt_sha, receipt, ids):
        raise AdjudicationError("adjudication record is not bound to this execution (receipt, seals or candidate set differ)")
    entries = _validate_labels(record["labels"], ids, ctx, out, recorded=True)
    if entries != record["labels"] or record.get("label_count") != sum(len(v) for v in entries.values()):
        raise AdjudicationError("adjudication record labels are not in canonical form")
    return labels_only(entries), record["record_sha256"]
