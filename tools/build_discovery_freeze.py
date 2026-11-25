#!/usr/bin/env python
"""Assemble the pre-execution freeze package (revision 4) for the prospective discovery benchmark.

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

from indoria.discovery import governance, linker, metadata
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
        "schema": "indoria-discovery-preexecution-freeze-v5",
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
            "truth_separation": "indoria.discovery.sealing.TruthGate + indoria.discovery.truth/scoring (post-seal only), imported only by indoria.discovery.finalization",
        },
        "visual_serendipity_lane": {
            "spec": asdict(VISUAL), "spec_sha256": VISUAL.sha256(), "products": list(PRODUCTS), "review_categories": list(CATEGORIES),
            "modules": ["visual_spec.py", "visual.py", "visual_worker.py", "review.py", "serendipity.py"],
            "state_machine": ["execute: runtime identity, one-shot output check, metadata, selection, selection seal, acquisition, Arm A/B, packets, arm seals, seal verification, blind visual products, immutable receipt, STOP (no truth)",
                              "review add* then review seal | review waive (optional; windows not declared reviewed are NOT_REVIEWED); seal/waiver bound to the execute receipt and visual-stage record",
                              "finalize: audit chain, freeze, execute handoff, runtime identity, review binding, pre-truth identity re-check; only then truth, scoring, P1-P5, then exploratory disposition; one-shot"],
            "is_detector_gate_or_p1_p5_input": False, "human_findings_alter_candidates_or_reprocess": False,
            "cost_accounting": "reported separately from P4", "demo_summary_sha256": sha(Path(args.visual_demo_summary)), "cost_estimate_sha256": sha(Path(args.visual_cost)),
        },
        "governance_v4": {
            "runtime_identity": {"verifier": "indoria.discovery.governance.verify_runtime_identity", "run_at": ["execute (before any metadata or network work)", "finalize gate", "finalize immediately before the truth gate opens"],
                                 "checks": ["git HEAD == code.commit", "FROZEN.sha256() == configuration.sha256", "tools/run_discovery_benchmark.py SHA-256 == production_runner.entry_point_sha256",
                                            "every production_runner.modules file hashes to its frozen SHA-256 and is tracked by git", "no unlisted *.py in src/indoria/discovery",
                                            "no tracked modification (staged or unstaged) under src, tools, configs"],
                                 "finalize_inputs": "the exact freeze package and the authorisation record are supplied again; identity is never derived from the execute receipt alone"},
            "execute_handoff": {"receipt": "EXECUTE-RECEIPT.json (read-only; SHA-256 recorded in the audit event execute_stopped_before_truth)",
                                "receipt_binds": ["freeze_sha256", "code_commit", "selection_sha256", "algorithmic_seals_sha256", "visual_stage_record_sha256", "visual_spec_sha256", "window_ids", "blind_review_requested", "audit_prefix{events, chain_head}"],
                                "visual_stage_record": "VISUAL-STAGE-RECORD.json (read-only); record_sha256 = SHA-256 of json.dumps(record without record_sha256, indent=1, sort_keys=True); carries seals_sha256, selection_sha256, freeze_sha256, code_commit, spec_sha256, window_ids",
                                "review_binding": "REVIEW-SEAL.json / REVIEW-WAIVER.json carry execute_binding (receipt file SHA, visual-record file SHA and self-hash, freeze, selection, window set) and are re-verified at finalize"},
            "audit_chain": "c_0 = 64 zeros; c_k = SHA-256(c_{k-1} + canonical_json(event_k without chain)); contiguous seq from 1; recomputed on every open; verified before truth, after finalization and before the terminal receipt",
            "one_shot": {"execute": "refuses an output directory that holds any governed run state", "finalize": "refuses once EXECUTION-RECEIPT.json, acceptance-result.json or a truth event exists; terminal outputs are read-only", "replay": "not part of this freeze (would need a separately specified deterministic replay mode)"},
            "import_boundary": "the production execute command path loads no indoria.discovery truth, truth_provider, scoring, acceptance, sealing, metrics, serendipity or finalization module (fresh-interpreter tested)",
            "modules": ["governance.py", "execution.py", "finalization.py"],
        },
        "governance_v5": {
            "window_execution_seal": {"file": "windows/<window_id>/WINDOW-EXECUTION-SEAL.json (read-only, self-hashed; written by execute after the window worker finished)",
                                      "schema": "indoria-window-execution-seal-v1",
                                      "binds": ["window_id", "selection_sha256", "config_sha256", "sha256 or recorded absence of geometry.json, worker-result.json, acquired-products.json",
                                                "per-arm payload_sha256 and seal_file_sha256", "seal_sha256 = SHA-256(json.dumps(seal without seal_sha256, indent=1, sort_keys=True))"],
                                      "receipt_field": "window_seals_sha256 = SHA-256(canonical({window_id: seal_sha256})); audit event window_seals_complete carries the same value",
                                      "verified": ["verify_execute_handoff at finalize", "immediately before the truth gate opens"],
                                      "finalize_inputs": "truth-query context (cone centre, radius, midpoints, WCS) and P4 resources are parsed from the bytes that were hashed against the seal; bound files are chmod 0444"},
            "adjudication": {"record": "adjudication/ADJUDICATION-RECORD.json (read-only, self-hashed)", "command": "run_discovery_benchmark.py adjudicate seal (--labels J | --none)",
                             "binds": ["execute receipt file SHA-256", "freeze", "selection", "window_ids", "algorithmic_seals_sha256", "window_seals_sha256", "candidate-id set"],
                             "vocabulary": "metrics.ADJUDICATION_LABELS (single definition in adjudication.py); absent candidate == undecided; labels for candidates absent from the sealed payloads are rejected",
                             "audit": "adjudication_sealed{record_file_sha256, record_sha256} is appended after execute_stopped_before_truth and before finalize_start; finalize requires exactly one and re-verifies it before truth",
                             "finalize_has_no_adjudication_argument": True, "no_adjudication_means": "an explicit empty sealed record (--none), never a silent {}"},
            "post_truth_serendipity": {"gating": False, "failure": "caught after acceptance-result.json is written; serendipity-disposition.json becomes a typed SERENDIPITY_DISPOSITION_FAILED record, the audit gets serendipity_disposition{status}, finalize_complete and the terminal receipt still complete and record serendipity_disposition_status COMPLETE|FAILED"},
            "modules": ["adjudication.py"],
        },
        "execution_authorised": False,
    }
    governance.verify_runtime_identity(package)  # a freeze built from a clean tree must pass the runtime verifier it pins
    text = json.dumps(package, sort_keys=True, indent=1)
    Path(args.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
