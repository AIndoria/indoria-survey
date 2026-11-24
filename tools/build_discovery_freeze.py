#!/usr/bin/env python
"""Assemble the pre-execution freeze package (revision 3) for the prospective discovery benchmark.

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

from indoria.discovery import linker, metadata
from indoria.discovery.config import FROZEN
from indoria.discovery.selection import SELECTION_RULE_ID, SelectionRule
from indoria.discovery.visual_spec import CATEGORIES, PRODUCTS, VISUAL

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
    ap.add_argument("--plandoc-path", required=True, help="repository-relative path of the PlanDoc file being pinned")
    ap.add_argument("--visual-demo-summary", required=True)
    ap.add_argument("--visual-cost", required=True)
    ap.add_argument("--resources", required=True)
    ap.add_argument("--retrospective", required=True)
    ap.add_argument("--exclusions", required=True)
    ap.add_argument("--provider-validation", required=True)
    ap.add_argument("--supersedes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dirty = git("status", "--porcelain", "--", "src", "tests", "tools", "configs")
    if dirty:
        raise SystemExit(f"working tree has uncommitted code changes:\n{dirty}")
    base = git("merge-base", "HEAD", "main")
    historical_diff = git("diff", "--stat", base, "HEAD", "--", *HISTORICAL)
    package = {
        "schema": "indoria-discovery-preexecution-freeze-v3",
        "supersedes": json.loads(args.supersedes),
        "code": {"repository": "AIndoria/indoria-survey", "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "commit": git("rev-parse", "HEAD"), "baseline_main_commit": base,
                 "historical_code_modified": bool(historical_diff), "historical_diff_stat": historical_diff},
        "configuration": {"sha256": FROZEN.sha256(), "values": asdict(FROZEN)},
        "linker_defect_fixes": list(linker.DEFECT_FIXES),
        "selection": {"rule_id": SELECTION_RULE_ID, "rule": asdict(SelectionRule()),
                      "seed": "SHA-256 of the approved freeze package file (the seed is derived by the runner, never supplied)",
                      "inputs": "IRSA ZTF exposure metadata only; no pixels, catalogs, truth or candidate outcomes",
                      "metadata": {"endpoint": metadata.TAP_URL, "table": metadata.TABLE, "columns": list(metadata.COLUMNS),
                                   "ccds": list(metadata.CENTRAL_CCDS), "qid": 1, "chunk_days": metadata.CHUNK_DAYS,
                                   "dec_prefilter": list(metadata.DEC_BAND),
                                   "adql_template": metadata.build_adql(SelectionRule(), 0.0, 1.0),
                                   "canonicalisation": "numeric columns fixed-decimal, rows sorted by (obsjd, field, ccdid, qid, pid), "
                                                       "malformed rows rejected with reasons, duplicates resolved to the smallest pid"},
                      "exclusion_manifest_sha256": json.loads(Path(args.exclusions).read_text())["sha256"],
                      "shortfall_behaviour": "SELECTION_SHORTFALL_INCONCLUSIVE before any pixel is opened; no cross-stratum backfill"},
        "production_runner": {"entry_point": "tools/run_discovery_benchmark.py", "entry_point_sha256": sha(ROOT / "tools/run_discovery_benchmark.py"),
                              "modules": {p.name: sha(p) for p in sorted((ROOT / "src/indoria/discovery").glob("*.py"))},
                              "authorisation": "requires an authorisation record naming this exact package SHA-256 and the frozen code commit",
                              "per_window_process": True, "offline_fixture_mode_tested": True},
        "truth": {"provider": "indoria.discovery.truth_provider.SkybotTruthProvider",
                  "classes": ["numbered_asteroid", "provisional_asteroid", "comet"],
                  "artificial_objects": "ArtificialObjectProvider: final-candidate-disposition only; ships as NOT_CHECKED; never a gate input",
                  "coverage_rule": "WindowTruth.coverage_complete defaults False; only a fully certified provider run sets it; incomplete truth => INCONCLUSIVE",
                  "validation_against_horizons_inventory_sha256": sha(Path(args.provider_validation))},
        "acceptance_thresholds": json.loads(Path(args.acceptance).read_text()),
        "development_regression": {"summary_file_sha256": sha(Path(args.regression_summary)),
                                   "note": "development data only; never prospective validation"},
        "test_report_sha256": sha(Path(args.test_report)),
        "plandoc": {"path": args.plandoc_path, "sha256": sha(Path(args.plandoc))},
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
        "visual_serendipity_lane": {
            "spec": asdict(VISUAL), "spec_sha256": VISUAL.sha256(), "products": list(PRODUCTS), "review_categories": list(CATEGORIES),
            "modules": ["visual_spec.py", "visual.py", "visual_worker.py", "review.py", "serendipity.py"],
            "state_machine": ["execute: metadata, selection, selection seal, acquisition, Arm A/B, packets, arm seals, seal verification, blind visual products, STOP (no truth)",
                              "review add* then review seal | review waive (optional; windows not declared reviewed are NOT_REVIEWED)",
                              "finalize: verifies seals, visual stage record and (if requested) review seal/waiver; only then truth, scoring, P1-P5, then exploratory disposition"],
            "is_detector_gate_or_p1_p5_input": False, "human_findings_alter_candidates_or_reprocess": False,
            "cost_accounting": "reported separately from P4", "demo_summary_sha256": sha(Path(args.visual_demo_summary)), "cost_estimate_sha256": sha(Path(args.visual_cost)),
        },
        "execution_authorised": False,
    }
    text = json.dumps(package, sort_keys=True, indent=1)
    Path(args.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
