#!/usr/bin/env python
"""Development-only demonstration of the execute -> visual -> review -> finalize state machine.

DEVELOPMENT DATA ONLY: windows and archive products are the already-exposed development windows copied from the
earlier regression output; no fresh metadata, pixels or truth are involved. The visual specification is frozen in
code before this tool is run on the known Window-B event; nothing here tunes it.

    discovery_dev_visual_demo.py execute  --out DIR --labels A_false B_false ...
    discovery_dev_visual_demo.py finalize --out DIR            (real SkyBoT on exposed windows; review waived unless sealed)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import hashlib

from indoria.discovery import adjudication, finalization, review
from indoria.discovery.config import FROZEN
from indoria.discovery.execution import Audit, execute_selected_windows, write_text
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.truth_provider import default_transport

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/derived/discovery-dev/regression-v2"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("execute")
    ex.add_argument("--out", required=True)
    ex.add_argument("--labels", nargs="+", required=True)
    fin = sub.add_parser("finalize")
    fin.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if args.command == "execute":
        selection = json.loads((SOURCE / "selection" / "selection-manifest.json").read_text())
        selection["windows"] = [w for w in selection["windows"] if w["label"] in args.labels]
        assert len(selection["windows"]) == len(args.labels)
        selection["kind"] = "development-visual-demo"
        sel_sha = write_text(out / "selection" / "selection-manifest.json", canonical(selection), readonly=True)
        stub = json.dumps({"configuration": {"sha256": FROZEN.sha256()}, "code": {"commit": "dev"}, "note": "development stub, not a freeze package"}, sort_keys=True)
        write_text(out / "dev-freeze-stub.json", stub, readonly=True)
        freeze_sha = hashlib.sha256(stub.encode()).hexdigest()
        audit = Audit(out / "audit.jsonl")
        audit.event("start", mode="development_visual_demo", freeze_sha256=freeze_sha, blind_review_requested=True, identity_enforced=False, code_commit="dev")
        receipt = execute_selected_windows(out, selection, sel_sha, audit, offline_fixture_root=SOURCE / "fixture-root", python=sys.executable,
                                           blind_review=True, receipt_fields={"mode": "development_visual_demo", "freeze_sha256": freeze_sha, "code_commit": "dev",
                                                                              "metadata_pool_sha256": "dev", "selection_sha256": sel_sha, "identity_enforced": False})
        print(json.dumps(receipt, indent=1))
    else:
        if not (review.is_sealed(out) or review.is_waived(out)):
            review.waive_review(out, reviewer="dev-demo", reason="development demonstration without human review")
        if not (out / adjudication.RECORD_PATH).exists():
            adjudication.seal_adjudication(out, {}, freeze_path=out / "dev-freeze-stub.json")  # explicit empty record
        print(json.dumps(finalization.finalize(out, default_transport(), freeze_path=out / "dev-freeze-stub.json"), indent=1))


if __name__ == "__main__":
    main()
