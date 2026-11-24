#!/usr/bin/env python
"""Assemble the pre-execution freeze package for the prospective discovery benchmark.

Reads only repository state, the frozen configuration, the committed selection rule and the
development-regression summary. It opens no science pixels, candidates or truth for fresh windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from indoria.discovery import linker
from indoria.discovery.config import FROZEN
from indoria.discovery.selection import SELECTION_RULE_ID, SelectionRule

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ["src/indoria/motion", "src/indoria/experiments", "src/indoria/benchmark", "src/indoria/phase05",
              "src/indoria/phase04", "src/indoria/images", "configs"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regression-summary", required=True)
    ap.add_argument("--test-report", required=True)
    ap.add_argument("--acceptance", required=True)
    ap.add_argument("--plandoc", required=True)
    ap.add_argument("--resources", required=True)
    ap.add_argument("--retrospective", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dirty = git("status", "--porcelain", "--", "src", "tests", "tools", "configs")
    if dirty:
        raise SystemExit(f"working tree has uncommitted code changes:\n{dirty}")
    base = git("merge-base", "HEAD", "main")
    historical_diff = git("diff", "--stat", base, "HEAD", "--", *HISTORICAL)
    package = {
        "schema": "indoria-discovery-preexecution-freeze-v1",
        "code": {"repository": "AIndoria/indoria-survey", "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "commit": git("rev-parse", "HEAD"), "baseline_main_commit": base,
                 "historical_code_modified": bool(historical_diff), "historical_diff_stat": historical_diff},
        "configuration": {"sha256": FROZEN.sha256(), "values": asdict(FROZEN)},
        "linker_defect_fixes": list(linker.DEFECT_FIXES),
        "selection": {"rule_id": SELECTION_RULE_ID, "rule": asdict(SelectionRule()),
                      "seed": "SHA-256 of this freeze package file after review approval (never chosen before)",
                      "inputs": "IRSA ZTF exposure metadata only; no pixels, catalogs, truth or candidate outcomes"},
        "acceptance_thresholds": json.loads(Path(args.acceptance).read_text()),
        "development_regression": {"summary_file_sha256": sha(Path(args.regression_summary)),
                                   "note": "development data only; never prospective validation"},
        "test_report_sha256": sha(Path(args.test_report)),
        "plandoc": {"path": "plans/PHASE-07-DISCOVERY-PIPELINE-REPAIR-BENCHMARK.md", "sha256": sha(Path(args.plandoc))},
        "resource_estimate_sha256": sha(Path(args.resources)),
        "retrospective_comparison_sha256": sha(Path(args.retrospective)),
        "arm_semantics": {
            "arm_a": "indoria.discovery.frontend_a.run_arm_a + differencing.py + extraction.py (V4 values in config)",
            "arm_b": "indoria.discovery.frontend_b.run_arm_b: scimrefdiffimg.fits.fz, STATUS==1, same grid/WCS, NaN bad pixels, no cross-arm substitution",
            "tiling": "indoria.discovery.tiling: cores partition grid exactly once, 128 px halo, half-open ownership, quadrant-level linking",
            "linker": "indoria.discovery.linker (DEFECT_FIXES list), gates identical to configs/phase02/detect-link.toml",
            "candidate_reporting": "indoria.discovery.packet (reporting only, no veto)",
            "truth_separation": "indoria.discovery.sealing.TruthGate + indoria.discovery.truth/scoring (post-seal only)",
        },
        "execution_authorised": False,
    }
    text = json.dumps(package, sort_keys=True, indent=1)
    Path(args.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
