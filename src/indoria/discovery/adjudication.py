"""Governed pre-truth adjudication stage (no truth, scoring, acceptance or metrics imports).

The candidate adjudication labels are verdict-relevant: ``stationary_chain`` can fail P2 and ``undecided`` can make it
INCONCLUSIVE. They are therefore a sealed pre-truth input, not a mutable attachment to ``finalize``.

Workflow (all after ``execute`` and before ``finalize``)::

    run_discovery_benchmark.py adjudicate seal --freeze F --authorisation A --out DIR --labels J | --none

* ``labels`` is ``{"A": {candidate_id: label}, "B": {...}}``; labels come from the frozen vocabulary; a candidate that is
  absent is ``undecided``; a label for a candidate that no sealed arm payload contains is rejected.
* ``--none`` seals an explicit empty record (never a silent ``{}``).
* The record ``adjudication/ADJUDICATION-RECORD.json`` is written read-only with a self-hash and is bound to the execute
  receipt file SHA, freeze, selection, window set, aggregate arm-seal and window-seal hashes and the candidate-ID set.
* The audit event ``adjudication_sealed`` (record file SHA-256 and self-hash) is appended before ``finalize_start``; finalize
  consumes only the record read from the run directory and verifies it, the audit order and its binding before truth opens.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from indoria.discovery.execution import (
    ARMS,
    Audit,
    ReviewGateError,
    assert_not_terminal,
    load_freeze,
    verify_execute_handoff,
)
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal

ADJUDICATION_LABELS = (
    "stationary_chain", "known_object_unlisted_in_truth", "artifact_or_residual",
    "plausible_unidentified_mover", "undecided",
)
RECORD_PATH = Path("adjudication") / "ADJUDICATION-RECORD.json"
SCHEMA = "indoria-adjudication-record-v1"


class AdjudicationError(ReviewGateError):
    """The pre-truth adjudication record is missing, invalid, edited, or belongs to a different execution."""


def record_digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return sha256_text(json.dumps(body, indent=1, sort_keys=True))


def candidate_ids(out: Path, selection: dict) -> dict[str, list[str]]:
    """Candidate IDs per arm, read from the sealed arm payloads (each payload is hashed against its seal as it is read)."""
    sealed = Path(out) / "sealed"
    ids: dict[str, set[str]] = {a: set() for a in ARMS}
    for w in selection["windows"]:
        for arm in ARMS:
            seal = ArmSeal(**json.loads((sealed / f"{w['window_id']}.{arm}.seal.json").read_text()))
            text = (sealed / seal.path).read_text()
            if sha256_text(text) != seal.payload_sha256:
                raise AdjudicationError(f"sealed output for arm {arm} changed after sealing")
            ids[arm].update(c["candidate_id"] for c in json.loads(text).get("candidates", []))
    return {a: sorted(v) for a, v in ids.items()}


def _binding(receipt_file_sha: str, receipt: dict, ids: dict) -> dict:
    return {"execute_receipt_sha256": receipt_file_sha, "freeze_sha256": receipt["freeze_sha256"], "selection_sha256": receipt["selection_sha256"],
            "window_ids": receipt["window_ids"], "algorithmic_seals_sha256": receipt["algorithmic_seals_sha256"],
            "window_seals_sha256": receipt["window_seals_sha256"], "candidates_sha256": sha256_text(canonical(ids))}


def _validate_labels(labels, ids: dict) -> dict:
    if not isinstance(labels, dict) or not set(labels) <= set(ARMS):
        raise AdjudicationError(f"labels must be a mapping keyed by arm {ARMS}")
    clean = {}
    for arm in ARMS:
        per = labels.get(arm, {})
        if not isinstance(per, dict):
            raise AdjudicationError(f"labels for arm {arm} must be a mapping candidate_id -> label")
        unknown = sorted(c for c in per if c not in set(ids[arm]))
        if unknown:
            raise AdjudicationError(f"labels for candidates that no sealed arm-{arm} payload contains: {unknown}")
        bad = sorted({str(v) for v in per.values() if v not in ADJUDICATION_LABELS})
        if bad:
            raise AdjudicationError(f"labels outside the frozen vocabulary {ADJUDICATION_LABELS}: {bad}")
        clean[arm] = {c: per[c] for c in sorted(per)}
    return clean


def seal_adjudication(out: Path, labels: dict, *, freeze_path: Path, authorisation_path: Path | None = None, repo_root: Path | None = None,
                      expected_execute_receipt_sha256: str | None = None) -> dict:
    """Seal the pre-truth adjudication record. ``labels == {}`` seals an explicit empty record. Reads no truth."""
    out = Path(out)
    audit = Audit(out / "audit.jsonl")
    if audit.n == 0:
        raise AdjudicationError("no audit log: execute has not run in this directory")
    assert_not_terminal(out, audit.events())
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
    clean = _validate_labels(labels, ids)
    record = {"schema": SCHEMA, "labels": clean, "explicit_empty": not any(clean.values()), "label_count": sum(len(v) for v in clean.values()),
              "vocabulary": list(ADJUDICATION_LABELS), "binding": _binding(hashlib.sha256((out / "EXECUTE-RECEIPT.json").read_bytes()).hexdigest(), receipt, ids)}
    record["record_sha256"] = record_digest(record)
    path = out / RECORD_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True))
    path.chmod(0o444)
    audit.event("adjudication_sealed", record_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), record_sha256=record["record_sha256"],
                label_count=record["label_count"])
    return record


def load_sealed_adjudication(out: Path, receipt: dict, events: list[dict], selection: dict) -> tuple[dict, str]:
    """Verify the sealed record against the audit chain and the execute identity; return (labels, record_sha256).
    The record is parsed from the very bytes whose hash was checked."""
    out = Path(out)
    path = out / RECORD_PATH
    if not path.exists():
        raise AdjudicationError("no sealed adjudication record: seal one (an explicit empty record if there is nothing to adjudicate) before finalize")
    sealed_events = [e for e in events if e["kind"] == "adjudication_sealed"]
    stops = [e for e in events if e["kind"] == "execute_stopped_before_truth"]
    if len(sealed_events) != 1 or not stops or sealed_events[0]["seq"] <= stops[0]["seq"]:
        raise AdjudicationError("the audit chain does not show exactly one adjudication seal after the execute stop")
    if any(e["kind"] in ("truth_gate_opening", "truth_query", "truth_gate_refused") and e["seq"] < sealed_events[0]["seq"] for e in events):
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
    ids = candidate_ids(out, selection)
    receipt_sha = hashlib.sha256((out / "EXECUTE-RECEIPT.json").read_bytes()).hexdigest()
    if record.get("binding") != _binding(receipt_sha, receipt, ids):
        raise AdjudicationError("adjudication record is not bound to this execution (receipt, seals or candidate set differ)")
    labels = _validate_labels(record["labels"], ids)
    if labels != record["labels"] or record.get("label_count") != sum(len(v) for v in labels.values()):
        raise AdjudicationError("adjudication record labels are not in canonical form")
    return labels, record["record_sha256"]
