#!/usr/bin/env python
"""Production entry point for the prospective discovery benchmark (part of the frozen code identity).

It accepts only file paths and the exact freeze SHA-256; every scientific value is frozen in code and in
the freeze package. Refuses to run without an authorisation record naming this exact freeze package.

    run_discovery_benchmark.py execute  --freeze F --authorisation A --exclusions E --out DIR
    run_discovery_benchmark.py finalize --out DIR --adjudications J   (re-evaluates; no new science)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indoria.discovery import exclusions
from indoria.discovery.execution import ARMS, AuthorisationError, evaluate_outputs, run_benchmark
from indoria.discovery.truth_provider import default_transport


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
    fin = sub.add_parser("finalize")
    fin.add_argument("--out", required=True)
    fin.add_argument("--adjudications", required=True)
    args = ap.parse_args(argv)
    if args.command == "execute":
        manifest = json.loads(Path(args.exclusions).read_text())
        package = json.loads(Path(args.freeze).read_text())
        if exclusions.digest(manifest) != manifest["sha256"] or manifest["sha256"] != package["selection"]["exclusion_manifest_sha256"]:
            raise AuthorisationError("exclusion manifest does not match the frozen digest")
        receipt = run_benchmark(Path(args.out), Path(args.freeze), Path(args.authorisation), metadata_transport=tap_transport,
                                skybot_transport=default_transport(), exposure_exclusions=manifest)
    else:
        out = Path(args.out)
        selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
        labels = json.loads(Path(args.adjudications).read_text())
        assert set(labels) <= set(ARMS)
        receipt = evaluate_outputs(out, selection, default_transport(), adjudications=labels)
        receipt = {"verdicts": {a: receipt["verdicts"][a]["verdict"] for a in ARMS}}
    print(json.dumps(receipt, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
