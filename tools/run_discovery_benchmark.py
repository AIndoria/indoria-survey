#!/usr/bin/env python
"""Production entry point for the prospective discovery benchmark (part of the frozen code identity).

It accepts only file paths and the exact freeze SHA-256; every scientific value is frozen in code and in
the freeze package. Refuses to run without an authorisation record naming this exact freeze package.

State machine (a real fresh run):
    execute -> checkpoint (commit to the planning repo) -> [review add ... ; review seal | review waive] -> adjudicate seal
    -> finalize [-> finalize (truth resume) ...] [-> finalize --terminalize-incomplete-truth REASON]

    run_discovery_benchmark.py execute  --freeze F --authorisation A --exclusions E --out DIR [--no-blind-review]
        metadata, selection + seal, acquisition, Arm A/B, arm seals, seal verification, blind visual products; STOPS (no truth).
        Revision 11: the metadata domain is the next predeclared calendar checkpoint (from the ledger and today's UTC date, never an
        argument). A shortfall at a non-final checkpoint ends CHECKPOINT_SHORTFALL_AWAITING_NEXT; run the same attempt again, into a
        fresh --out, once the next checkpoint is due. A checkpoint that is not yet due refuses and records nothing.
        The authorisation names execution_attempt_id and purpose (primary_prospective | engineering_replay); the attempt
        ledger is the canonical ledger of the freeze (never chosen by the authorisation). A pre-pixel metadata outage ends
        PRE_PIXEL_RETRYABLE (re-run the same attempt into a fresh --out); once any attempt opens pixels the freeze's prospective
        sample is consumed: no further primary execute under that freeze; an engineering_replay is labelled non-prospective.
    run_discovery_benchmark.py attempt status --freeze F [--attempt-id ID]
    run_discovery_benchmark.py attempt abort  --freeze F --attempt-id ID --reason T [--out DIR]   (records a SPENT attempt as aborted)
    run_discovery_benchmark.py checkpoint --out DIR
        prints the truth-free external checkpoint (execute-receipt SHA-256, audit head, freeze SHA, selection SHA) to commit
    run_discovery_benchmark.py review add  --out DIR --window W --tile r1c1 --products P... --frames N... --category C --reviewer R [--text T] [--xy X Y]
    run_discovery_benchmark.py review seal --out DIR --reviewer R [--reviewed W ...|--reviewed-all]   (unlisted windows -> NOT_REVIEWED)
    run_discovery_benchmark.py review waive --out DIR --reviewer R --reason T
    run_discovery_benchmark.py adjudicate seal --freeze F --authorisation A --out DIR (--labels J | --none) [--execute-receipt-sha256 H]
        seals the pre-truth P2 adjudication record (explicit empty with --none); finalize reads labels only from that sealed record
    run_discovery_benchmark.py finalize --freeze F --authorisation A --out DIR --execute-receipt-sha256 H [--terminalize-incomplete-truth T]
        the only command that may open truth. It takes the exact freeze package again, re-verifies runtime identity (git HEAD,
        configuration, operational policy, runtime environment, this runner, every pinned module, no tracked modification), the
        execute handoff, the audit hash chain, the review seal/waiver, the sealed adjudication record and every cached certified
        truth response, and refuses (zero truth queries) on any mismatch. Truth collection is resumable: run finalize again to query
        only missing/uncertified exposures; --terminalize-incomplete-truth REASON ends an incomplete collection INCONCLUSIVE with no
        further query. A finalized run is terminal. `execute` also refuses an output directory that already holds governed run state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from indoria.discovery import exclusions, governance
from indoria.discovery import review as review_mod
from indoria.discovery.execution import AuthorisationError, abort_attempt, attempt_status, external_checkpoint, run_execute
from indoria.discovery.visual_spec import PRODUCTS


def tap_transport(url, params):
    import httpx

    with httpx.Client(trust_env=False, follow_redirects=False, timeout=900.0) as client:
        r = client.post(url, data=dict(params))
        return r.status_code, r.content


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("execute")
    ex.add_argument("--freeze", required=True)
    ex.add_argument("--authorisation", required=True)
    ex.add_argument("--exclusions", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--no-blind-review", action="store_true")
    ex.add_argument("--release-record", default=None, help="JSON: official ZTF/IRSA release record establishing archive coverage through the checkpoint's year end (calendar-checkpoint freezes only; a fixed-domain freeze takes none)")
    rv = sub.add_parser("review")
    rsub = rv.add_subparsers(dest="action", required=True)
    ra = rsub.add_parser("add")
    for flag in ("--out", "--window", "--tile", "--category", "--reviewer"):
        ra.add_argument(flag, required=True)
    ra.add_argument("--products", nargs="+", required=True, choices=PRODUCTS)
    ra.add_argument("--frames", nargs="*", type=int, default=[])
    ra.add_argument("--text", default="")
    ra.add_argument("--xy", nargs=2, type=float)
    rs = rsub.add_parser("seal")
    rs.add_argument("--out", required=True)
    rs.add_argument("--reviewer", required=True)
    rs.add_argument("--reviewed", nargs="*", default=[])
    rs.add_argument("--reviewed-all", action="store_true")
    rw = rsub.add_parser("waive")
    for flag in ("--out", "--reviewer", "--reason"):
        rw.add_argument(flag, required=True)
    adj = sub.add_parser("adjudicate")
    asub = adj.add_subparsers(dest="action", required=True)
    aseal = asub.add_parser("seal")
    for flag in ("--freeze", "--authorisation", "--out"):
        aseal.add_argument(flag, required=True)
    group = aseal.add_mutually_exclusive_group(required=True)
    group.add_argument("--labels", help='JSON {"A": {candidate_id: entry}, "B": {...}}; entry per adjudication.PROTOCOL')
    group.add_argument("--none", action="store_true", help="seal an explicit empty adjudication record")
    aseal.add_argument("--execute-receipt-sha256", default=None)
    fin = sub.add_parser("finalize")
    fin.add_argument("--freeze", required=True)
    fin.add_argument("--authorisation", required=True)
    fin.add_argument("--out", required=True)
    fin.add_argument("--execute-receipt-sha256", required=True, help="receipt SHA-256 recorded in the external checkpoint")
    fin.add_argument("--terminalize-incomplete-truth", default=None, metavar="REASON",
                     help="stop retrying: terminalize an incomplete truth collection INCONCLUSIVE (no further truth query)")
    att = sub.add_parser("attempt")
    atsub = att.add_subparsers(dest="action", required=True)
    ast = atsub.add_parser("status")
    ast.add_argument("--freeze", required=True)
    ast.add_argument("--attempt-id", default=None)
    aab = atsub.add_parser("abort")
    for flag in ("--freeze", "--attempt-id", "--reason"):
        aab.add_argument(flag, required=True)
    aab.add_argument("--out", default=None)
    chk = sub.add_parser("checkpoint")
    chk.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.command in ("execute", "finalize", "adjudicate"):
        governance.assert_imported_from_repo()
    if args.command == "execute":
        manifest = json.loads(Path(args.exclusions).read_text())
        package = json.loads(Path(args.freeze).read_text())
        if exclusions.digest(manifest) != manifest["sha256"] or manifest["sha256"] != package["selection"]["exclusion_manifest_sha256"]:
            raise AuthorisationError("exclusion manifest does not match the frozen digest")
        receipt = run_execute(Path(args.out), Path(args.freeze), Path(args.authorisation), metadata_transport=tap_transport,
                              exposure_exclusions=manifest, blind_review=not args.no_blind_review,
                              release_record=json.loads(Path(args.release_record).read_text()) if args.release_record else None)
        execute_receipt = Path(args.out) / "EXECUTE-RECEIPT.json"
        receipt = {**receipt, "execute_receipt_sha256": hashlib.sha256(execute_receipt.read_bytes()).hexdigest() if execute_receipt.exists() else None}
    elif args.command == "attempt":
        freeze_sha = hashlib.sha256(Path(args.freeze).read_bytes()).hexdigest()
        if args.action == "status":
            receipt = attempt_status(freeze_sha, args.attempt_id)
        else:
            receipt = abort_attempt(freeze_sha, args.attempt_id, reason=args.reason, out=Path(args.out) if args.out else None)
    elif args.command == "checkpoint":
        receipt = external_checkpoint(Path(args.out))
    elif args.command == "review":
        out = Path(args.out)
        windows = [w["window_id"] for w in json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"]]
        if args.action == "add":
            receipt = review_mod.add_mark(out, window_id=args.window, tile=args.tile, products=args.products, frames=args.frames, category=args.category,
                                          text=args.text, reviewer=args.reviewer, tile_xy=tuple(args.xy) if args.xy else None)
        elif args.action == "seal":
            receipt = review_mod.seal_review(out, reviewer=args.reviewer, reviewed_windows=windows if args.reviewed_all else args.reviewed, all_windows=windows)
        else:
            receipt = review_mod.waive_review(out, reviewer=args.reviewer, reason=args.reason)
    elif args.command == "adjudicate":
        from indoria.discovery import adjudication

        labels = {} if args.none else json.loads(Path(args.labels).read_text())
        record = adjudication.seal_adjudication(Path(args.out), labels, freeze_path=Path(args.freeze), authorisation_path=Path(args.authorisation),
                                                expected_execute_receipt_sha256=args.execute_receipt_sha256)
        receipt = {"adjudication_record_sha256": record["record_sha256"], "label_count": record["label_count"], "explicit_empty": record["explicit_empty"]}
    else:
        out = Path(args.out)
        from indoria.discovery.finalization import finalize  # truth-side modules are loaded only here
        from indoria.discovery.truth_provider import default_transport

        receipt = finalize(out, default_transport(), freeze_path=Path(args.freeze), authorisation_path=Path(args.authorisation),
                           expected_execute_receipt_sha256=args.execute_receipt_sha256, require_production=True,
                           terminalize_incomplete_truth=args.terminalize_incomplete_truth)
        if receipt.get("state") == "TRUTH_INCOMPLETE_RESUMABLE":
            receipt = {"state": receipt["state"], "missing_exposures": len(receipt["missing"]), "resumable": True}
        else:
            receipt = {"verdicts": receipt["verdicts"], "review_gate": receipt["review_gate"], "audit_chain_head": receipt["audit_chain_head"]}
    print(json.dumps(receipt, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
