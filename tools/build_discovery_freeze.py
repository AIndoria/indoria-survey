#!/usr/bin/env python
"""Assemble the pre-execution freeze package (revision 11; includes the revision-9 amendment-1 repairs) for the prospective discovery benchmark.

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

from indoria.discovery import (
    adjudication,
    archive_search,
    governance,
    linker,
    metadata,
    roster,
    stationary,
    truth_provider,
    windows,
)
from indoria.discovery.config import FROZEN
from indoria.discovery.operations import FAILURE_CLASSES, OPS, PRODUCT_OUTCOMES
from indoria.discovery.selection import (
    PALOMAR_EAST_LONGITUDE_DEG,
    SELECTION_RULE_ID,
    SelectionRule,
    archive_rule,
    fixed_domain_rule,
    require_domain,
    require_schedule,
)
from indoria.discovery.visual_spec import CATEGORIES, PRODUCTS, VISUAL

ROOT = Path(__file__).resolve().parents[1]
RULE_TARGETS = archive_rule().galactic_targets
HISTORICAL = ["src/indoria/motion", "src/indoria/experiments", "src/indoria/benchmark", "src/indoria/phase05",
              "src/indoria/phase04", "src/indoria/images", "configs"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def consumed_prior_samples(supersedes: dict, manifest: dict) -> tuple[list, list]:
    """Revision 7: read the canonical attempt ledger of every superseded freeze (and any other ledger under the account's
    ledger root); every consumed observation must already be in the exclusion manifest, or the freeze cannot be built."""
    freezes = sorted({v["freeze_sha256"] for v in supersedes.values() if isinstance(v, dict) and v.get("freeze_sha256")})
    checked, consumed = [], []
    root = Path(governance.LEDGER_ROOT)
    others = sorted(p.parent.name for p in root.glob(f"*/{governance.LEDGER_FILE}")) if root.exists() else []
    for f in sorted(set(freezes) | set(others)):
        path = governance.canonical_ledger_path(f)
        exists = path.exists()
        checked.append({"freeze_sha256": f, "ledger_exists": exists})
        if exists:
            obs = governance.AttemptLedger(path, f).consumed_observations()
            if obs["exposure_ids"] or obs["field_nights"]:
                consumed.append({"freeze_sha256": f, **obs})
    governance.assert_consumed_observations_excluded({"consumed_prior_samples": consumed}, "this-freeze-not-yet-hashed", manifest)
    return consumed, checked


ARCHIVE_GOVERNANCE = {
    "status": "RETROSPECTIVE ARCHIVAL SEARCH. NOT a prospective benchmark: the metadata pools were exposed by earlier runs and no prospective claim, "
              "PASS/FAIL verdict or acceptance gate applies. Results are recall and false-positive evidence on archival windows, reported as such.",
    "purpose": "archive_search (verdicts are labelled NOT_PROSPECTIVE_ARCHIVE_SEARCH; scoring summaries are kept)",
    "metadata": "the three retained pool files pinned by SHA-256 (archive_search.pools); no TAP or other archive metadata query",
    "unchanged": ["current Rev-11 stationary diagnostic and acquisition fixes (this code)", "window construction and eligibility filters", "exact 7/7/28 roster selector",
                  "one window per field and per Palomar night within a batch", "per-window process and acquisition policy", "truth is closed until finalize"],
    "exclusions": "the batch exclusion manifest = V8 base (development data, Rev-10 governed exposures, forensic field-283 cutouts) plus every exposure and "
                  "(field, night) of the windows derived for earlier batches",
    "one_execution_per_batch_freeze": True,
}


def archive_block(args) -> dict:
    """The archive_search package block: pinned pools, batch identity and the predeclared A2+ derivation rule (see indoria.discovery.archive_search)."""
    pools = []
    for rel in archive_search.ARCHIVE_POOL_PATHS:
        path = ROOT / rel
        pools.append({"path": rel, "sha256": sha(path), "rows": len(json.loads(path.read_text()))})
    manifest = json.loads(Path(args.exclusions).read_text())
    block = {"campaign_id": archive_search.CAMPAIGN_ID, "batch": args.archive_batch, "campaign_seed": args.campaign_seed,
             "pools": pools, "combined_pool_sha256": hashlib.sha256("|".join(p["sha256"] for p in pools).encode()).hexdigest(),
             "base_exclusion_manifest_sha256": json.loads(Path(args.base_exclusions).read_text())["sha256"] if args.base_exclusions else manifest["sha256"],
             "batch_exclusion_manifest_sha256": manifest["sha256"],
             "batch_seed_rule": "SHA-256('indoria-archive-search-v1|<campaign_seed>|batch|<k>'); campaign_seed = SHA-256 of the batch-1 freeze package file",
             "nominal_targets": list(RULE_TARGETS), "derivation_rule": archive_search.__doc__}
    if args.archive_batch > 1:
        if not args.campaign_seed or not args.schedule:
            raise SystemExit("batch > 1 needs --campaign-seed and --schedule")
        schedule = json.loads(Path(args.schedule).read_text())
        entry = schedule["batches"][args.archive_batch - 1]
        if schedule["campaign_seed"] != args.campaign_seed or entry["batch"] != args.archive_batch:
            raise SystemExit("schedule does not match the campaign seed or batch")
        block["schedule_sha256"] = sha(Path(args.schedule))
    return block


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
    ap.add_argument("--stationary-validation", required=True)
    ap.add_argument("--power", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domain", choices=("calendar", "rev11a-fixed", "archive-search"), default="calendar",
                    help="calendar: revision-11 checkpoint schedule; rev11a-fixed: the single fixed 2026-01-02..2026-10-01 domain; "
                         "archive-search: retrospective batch over the retained 2020-2025 pools (not prospective)")
    ap.add_argument("--archive-batch", type=int, default=1, help="archive-search batch number k (1 = A1)")
    ap.add_argument("--campaign-seed", default=None, help="archive-search batch k>1: SHA-256 of the batch-1 freeze package file")
    ap.add_argument("--schedule", default=None, help="archive-search batch k>1: the committed derived schedule (verified against re-derivation)")
    ap.add_argument("--base-exclusions", default=None, help="archive-search: the base (V8) exclusion manifest the batch manifest was derived from")
    args = ap.parse_args()
    rev11a = args.domain == "rev11a-fixed"
    archive = args.domain == "archive-search"
    fixed = rev11a or archive
    RULE = archive_rule() if archive else fixed_domain_rule() if rev11a else SelectionRule()
    (require_domain if fixed else require_schedule)(RULE)  # no freeze can be built without a well-formed predeclared domain or schedule
    dirty = git("status", "--porcelain", "--", "src", "tests", "tools", "configs", "uv.lock")
    if dirty:
        raise SystemExit(f"working tree has uncommitted code changes:\n{dirty}")
    base = git("merge-base", "HEAD", "main")
    consumed, ledgers_checked = consumed_prior_samples(json.loads(args.supersedes), json.loads(Path(args.exclusions).read_text()))
    historical_diff = git("diff", "--stat", base, "HEAD", "--", *HISTORICAL)
    package = {
        "schema": "indoria-discovery-preexecution-freeze-v11",
        "revision": "11A" if rev11a else f"A{args.archive_batch}" if archive else "11",
        **({"archive_search": archive_block(args)} if archive else {}),
        "consumed_prior_samples": consumed,
        "consumed_prior_samples_check": {"ledger_location_rule": governance.LEDGER_LOCATION_RULE, "ledgers_checked": ledgers_checked,
                                         "rule": "every observation of every attempt that opened pixels under any earlier freeze is in this freeze's exclusion manifest"},
        "supersedes": json.loads(args.supersedes),
        "code": {"repository": "AIndoria/indoria-survey", "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "commit": git("rev-parse", "HEAD"), "baseline_main_commit": base,
                 "historical_code_modified": bool(historical_diff), "historical_diff_stat": historical_diff},
        "configuration": {"sha256": FROZEN.sha256(), "values": asdict(FROZEN)},
        "operations_policy": {"sha256": OPS.sha256(), "values": asdict(OPS),
                              "schedules_seconds": {"irsa_products": OPS.irsa_products.schedule(), "irsa_tap_metadata": OPS.irsa_tap_metadata.schedule(),
                                                    "skybot_truth": OPS.skybot_truth.schedule()},
                              "product_outcomes": list(PRODUCT_OUTCOMES), "failure_classes": FAILURE_CLASSES},
        "runtime_environment": governance.current_runtime_environment(ROOT),
        "linker_defect_fixes": list(linker.DEFECT_FIXES),
        "selection": {"rule_id": SELECTION_RULE_ID, "rule": asdict(RULE),
                      "seed": ("archive search: batch seed = SHA-256('indoria-archive-search-v1|<campaign_seed>|batch|<k>'); campaign_seed = SHA-256 of the batch-1 freeze package file (derived by the runner, never supplied)"
                               if archive else "SHA-256 of the approved freeze package file (the seed is derived by the runner, never supplied)"),
                      "inputs": "IRSA ZTF exposure metadata only; no pixels, catalogs, truth or candidate outcomes",
                      "metadata": {"endpoint": metadata.TAP_URL, "table": metadata.TABLE, "columns": list(metadata.COLUMNS),
                                   "ccds": list(metadata.CENTRAL_CCDS), "qid": 1, "chunk_days": metadata.CHUNK_DAYS,
                                   "dec_prefilter": list(metadata.DEC_BAND),
                                   "adql_template": metadata.build_adql(RULE, 0.0, 1.0),
                                   "response_format": metadata.RESPONSE_FORMAT, "maxrec_per_chunk": metadata.MAXREC,
                                   "completeness_certification": metadata.CERTIFICATION_ID,
                                   "canonicalisation": "numeric columns fixed-decimal, rows sorted by (obsjd, field, ccdid, qid, pid), "
                                                       "malformed rows rejected with reasons, duplicates resolved to the smallest pid"},
                      "exclusion_manifest_sha256": json.loads(Path(args.exclusions).read_text())["sha256"],
                      "observing_night_key": {"rule": "floor(JD_utc + east_longitude/360) rendered as the UTC date of that JD integer (Palomar local mean noon boundary)",
                                              "palomar_east_longitude_deg": PALOMAR_EAST_LONGITUDE_DEG, "replaces": "floor(JD) (12:00 UTC boundary inside winter nights)"},
                      "power_rationale_sha256": sha(Path(args.power)),
                      "selector_method_id": roster.METHOD_ID,
                      "shortfall_behaviour": ("a certified shortfall (exact selector, certified-complete pool of the one fixed domain) is the terminal SELECTION_SHORTFALL_INCONCLUSIVE before any pixel is opened (governance_v11a.fixed_domain_attempt); the interval is never moved or enlarged; no cross-stratum backfill; one window per field and per Palomar night retained" if fixed else "a certified shortfall (exact selector, certified-complete cumulative pool) at a non-final calendar checkpoint waits for the next one (governance_v11.calendar_attempt); at the final checkpoint it is the terminal SELECTION_SHORTFALL_INCONCLUSIVE before any pixel is opened; no cross-stratum backfill; one window per field and per Palomar night retained")},
        "production_runner": {"entry_point": "tools/run_discovery_benchmark.py", "entry_point_sha256": sha(ROOT / "tools/run_discovery_benchmark.py"),
                              "modules": {p.name: sha(p) for p in sorted((ROOT / "src/indoria/discovery").glob("*.py"))},
                              "authorisation": "requires an authorisation record naming this exact package SHA-256 and the frozen code commit",
                              "per_window_process": True, "offline_fixture_mode_tested": True},
        "truth": {"provider": "indoria.discovery.truth_provider.SkybotTruthProvider",
                  "classes": ["numbered_asteroid", "provisional_asteroid", "comet"],
                  "footprint_cone_rule": windows.CONE_RULE_ID, "query_margin_deg": truth_provider.FOOTPRINT_MARGIN_DEG,
                  "max_footprint_radius_deg": windows.MAX_FOOTPRINT_RADIUS_DEG,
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
                              "finalize: audit chain, freeze, execute handoff, runtime identity, review binding, adjudication, cached-truth integrity, pre-truth identity re-check; only then (resumable) truth collection, scoring once, P1-P5, then exploratory disposition; terminal once complete or explicitly terminalized"],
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
            "one_shot": {"execute": "refuses an output directory that holds any governed run state", "finalize": "revision 6: refuses once EXECUTION-RECEIPT.json exists (terminal); truth collection after truth_gate_opening is resumable and recovery after acceptance_committed is terminalization-only (governance_v6); terminal outputs are read-only", "replay": "not part of this freeze (would need a separately specified deterministic replay mode)"},
            "import_boundary": "the production execute command path loads no indoria.discovery truth, truth_provider, scoring, acceptance, sealing, metrics, serendipity or finalization module (fresh-interpreter tested)",
            "modules": ["governance.py", "execution.py", "finalization.py"],
        },
        "governance_v5": {
            "window_execution_seal": {"file": "windows/<window_id>/WINDOW-EXECUTION-SEAL.json (read-only, self-hashed; written by execute after the window worker finished)",
                                      "schema": "indoria-window-execution-seal-v2",
                                      "binds": ["window_id", "selection_sha256", "config_sha256", "sha256 or recorded absence of geometry.json, worker-result.json, acquired-products.json and, for a deferred window, acquired-products.first-pass.json",
                                                "per-arm payload_sha256 and seal_file_sha256", "seal_sha256 = SHA-256(json.dumps(seal without seal_sha256, indent=1, sort_keys=True))"],
                                      "receipt_field": "window_seals_sha256 = SHA-256(canonical({window_id: seal_sha256})); audit event window_seals_complete carries the same value",
                                      "verified": ["verify_execute_handoff at finalize", "immediately before the truth gate opens"],
                                      "finalize_inputs": "truth-query context (per-exposure cones since revision 9, midpoints, WCS) and P4 resources are parsed from the bytes that were hashed against the seal; bound files are chmod 0444"},
            "adjudication": {"record": "adjudication/ADJUDICATION-RECORD.json (read-only, self-hashed)", "command": "run_discovery_benchmark.py adjudicate seal (--labels J | --none)",
                             "binds": ["execute receipt file SHA-256", "freeze", "selection", "window_ids", "algorithmic_seals_sha256", "window_seals_sha256", "candidate-id set"],
                             "vocabulary": "metrics.ADJUDICATION_LABELS (single definition in adjudication.py); absent candidate == undecided; labels for candidates absent from the sealed payloads are rejected",
                             "audit": "adjudication_sealed{record_file_sha256, record_sha256} is appended after execute_stopped_before_truth and before finalize_start; finalize requires exactly one and re-verifies it before truth",
                             "finalize_has_no_adjudication_argument": True, "no_adjudication_means": "an explicit empty sealed record (--none), never a silent {}"},
            "post_truth_serendipity": {"gating": False, "failure": "caught after acceptance-result.json is written; serendipity-disposition.json becomes a typed SERENDIPITY_DISPOSITION_FAILED record, the audit gets serendipity_disposition{status}, finalize_complete and the terminal receipt still complete and record serendipity_disposition_status COMPLETE|FAILED"},
            "modules": ["adjudication.py"],
        },
        "governance_v6": {
            "network_policy": {"irsa_products": "operations.OPS.irsa_products", "irsa_tap_metadata": "operations.OPS.irsa_tap_metadata",
                               "skybot_truth": "operations.OPS.skybot_truth", "jitter": "none (deterministic schedule)",
                               "retryable": "HTTP 408/425/429/500/502/503/504 and transport errors", "absent": "HTTP 404/410 (revision 7: 403 removed)",
                               "access_denied": "HTTP 401/403 (revision 7): retried under the same schedule; persistent -> ARCHIVE_UNAVAILABLE reason access_denied_persistent (science/mask: ACQUISITION_UNAVAILABLE class ACCESS_DENIED, P3 INCONCLUSIVE; difference: that Arm-B exposure only)",
                               "invalid": "any other non-200 status, oversize body, disallowed host",
                               "attempt_provenance": "every attempt (status or transport error, sleep that followed) is recorded in acquired-products.json, metadata/log.json and the audit chain (truth_query)"},
            "availability": {"window_outcomes": {"ACQUIRED": "all science and mask products OK", "ACQUISITION_UNAVAILABLE": "first non-OK science/mask product ARCHIVE_UNAVAILABLE incl. persistent 401/403 (sealed, both arms; P3 INCONCLUSIVE)",
                                                 "FAILED/PRODUCT_ABSENT": "first non-OK science/mask product ABSENT", "FAILED/INVALID_PRODUCT": "INVALID product or preparation failure on acquired products"},
                             "difference_products": "affect only that Arm-B exposure (missing | archive_unavailable | access_denied | invalid_product); <4 usable -> ARM_B_UNAVAILABLE; never Arm A",
                             "acquisition_order": OPS.acquisition_order + " (revision 7; see governance_v7.acquisition)",
                             "acquisition_budget_seconds": OPS.window_acquisition_budget_seconds, "p4_wall": "processing wall after acquisition; acquisition wall recorded separately",
                             "worker_timeout_seconds": OPS.window_worker_timeout_seconds, "visual_worker_timeout_seconds": OPS.visual_worker_timeout_seconds},
            "attempt_identity": {"superseded_by": "governance_v7.attempt_identity (canonical per-freeze ledger; acknowledgement refused)",
                                 "ledger": "governance.AttemptLedger: append-only, hash-chained, fsync per event",
                                 "states": list(governance.ATTEMPT_STATES), "pixels_opened": "true from the durable ledger event attempt_pixels_opened, appended after the selection seal and before the first window worker (no product request precedes it)",
                                 "rules": ["NEW or PRE_PIXEL may execute (fresh output directory each try)", "SPENT (pixels opened, no receipt; or aborted), EXECUTED, SHORTFALL never execute again"]},
            "run_states": ["PRE_TRUTH", "TRUTH_COLLECTION (resumable)", "ACCEPTANCE_COMMITTED (terminalization-only)", "TERMINAL"],
            "truth_collection": {"identity": "truth_provider.query_key(window_id, exposure_id, exact request parameters)", "certification": "truth_provider.certify_response (pure)",
                                 "store": "truth/raw/<sha256>.json read-only + audit truth_query / truth_exposure_certified / truth_exposure_uncertified",
                                 "resume": "certified exposures are never re-queried; only missing/uncertified exposures are queried; every cached response re-hashed and re-certified first (TruthStoreIntegrityError)",
                                 "incomplete": "TRUTH_INCOMPLETE_RESUMABLE (not terminal) or explicit terminalize_incomplete_truth=<reason>: no further query, unscored incomplete windows, P5 INCONCLUSIVE",
                                 "acceptance_commit": "acceptance-result.json.pending -> audit acceptance_committed{sha256} -> rename read-only"},
            "objective_stationary_chain": {"rule_id": stationary.RULE_ID, "rule": asdict(stationary.RULE), "rule_sha256": stationary.RULE.sha256(),
                                           "inputs": "packet summary rows (fixed-position raw aperture persistence and scale-normalised other/own flux), sealed in the arm payload pre-truth",
                                           "p2": "objective OR human stationary_chain on ANY sealed candidate of an executed/scored window hard-fails P2 (revision 7), whatever its truth association; a human label can never weaken an objective finding",
                                           "validation_sha256": sha(Path(args.stationary_validation))},
            "adjudication_protocol": {"vocabulary": list(adjudication.ADJUDICATION_LABELS), "removed": list(adjudication.REMOVED_LABELS),
                                      "protocol_sha256": adjudication.PROTOCOL_SHA256, "protocol": adjudication.PROTOCOL, "attestation": adjudication.ATTESTATION,
                                      "entry_fields": list(adjudication.ENTRY_FIELDS), "record_schema": adjudication.SCHEMA},
            "p5_wording": "P5 proves the governed pipeline made no recorded truth query before the frozen boundary and that all governed verdict inputs were sealed before pipeline truth opened; it does not prove the absence of out-of-band lookups",
            "external_checkpoint": "run_discovery_benchmark.py checkpoint after execute and before review/adjudication: commit execute-receipt SHA-256, audit head, freeze SHA, selection SHA (no truth) to the planning repo; production finalize requires --execute-receipt-sha256",
            "reporting": ["stratified_report (per Galactic stratum: bright Wilson interval, unresolved Garwood upper/window)", "rate_bin_report (bright recovery by rate bin)",
                          "arm_b_static_veto_report (diff_static_dipole counts per exposure beside science seeing; reference seeing unavailable in the archive product)",
                          "availability_report", "truth_collection"],
            "modules": ["operations.py", "stationary.py"],
        },
        "governance_v7": {
            "attempt_identity": {
                "authorisation_fields": ["freeze_sha256", "execution_authorised", "execution_attempt_id",
                                         "purpose (primary_prospective | engineering_replay; default primary_prospective)",
                                         "replays_consumed_attempts (engineering_replay only: exactly the consumed attempts)",
                                         "attempt_ledger (optional; if present must resolve to the canonical ledger)"],
                "refused_fields": ["acknowledges_consumed_attempts (acknowledgement cannot restore prospective blindness)"],
                "canonical_ledger": {"rule_id": governance.LEDGER_RULE_ID, "location_rule": governance.LEDGER_LOCATION_RULE,
                                     "ledger_id": "SHA-256('indoria-attempt-ledger-v1\\n' + freeze_sha256)",
                                     "genesis": "first event ledger_genesis{ledger_rule, ledger_id, freeze_sha256}; every event carries freeze_sha256; a mismatching file refuses",
                                     "not_chosen_by": ["the authorisation record", "the output directory", "the code checkout", "$HOME / environment variables"]},
                "pixels_opened_event": "attempt_pixels_opened{selection_sha256, purpose, window_ids, exposure_ids, field_nights} appended (fsync) before the first worker",
                "consumed_sample": "once ANY attempt of a freeze records attempt_pixels_opened, that freeze's prospective sample is consumed for primary acceptance: no later primary_prospective execute under the same freeze (with or without acknowledgement)",
                "engineering_replay": "permitted only after the sample is consumed and naming exactly the consumed attempts; same deterministic selection; receipt/acceptance/terminal receipt carry purpose=engineering_replay, prospective=false; every arm verdict is NOT_PROSPECTIVE_ENGINEERING_REPLAY with the gates only under engineering_diagnostic",
                "finalize": "the run's attempt must be EXECUTED in the canonical ledger, bound to this execute receipt SHA-256 and of the receipt's purpose; a primary run must be the first attempt of the freeze that opened pixels; else refused with zero truth queries",
                "new_sample": "a new primary prospective execution after a consumed attempt needs a new freeze (new seed) whose exclusion manifest contains every consumed exposure and field-night; execute checks this against consumed_prior_samples and every other canonical ledger under the account's ledger root (governance.assert_consumed_observations_excluded) before any metadata call",
                "residual": "a ledger deleted by hand, or execution under another account/host, is outside software enforcement; the procedural anchors are the committed authorisation record, the committed external checkpoint and the ledger head recorded in the execute receipt"},
            "p2_stationary_gate": {"scope": "every sealed candidate of every executed/scored window (WindowRecord.candidate_ids + sealed stationary evidence)",
                                   "fails_on": "objective_stationary_chain is True OR human label stationary_chain, regardless of any known-object association",
                                   "unchanged": ["unresolved burden: post-truth unresolved set, Garwood count and executed-window denominator", "undecided rule for unresolved candidates (extended by governance_v11.p2_objective_abstention)", "P1 (no candidate is removed from P1)"],
                                   "reporting": ["stationary_unresolved", "stationary_with_known_object_association", "candidates_scanned_for_stationary"]},
            "acquisition": {"order": OPS.acquisition_order, "phase_1": "science+mask of every selected exposure; decides ACQUIRED / ACQUISITION_UNAVAILABLE / FAILED",
                            "phase_2": "Arm-B difference products only if phase 1 ACQUIRED, within the remaining per-window budget; any failure or budget exhaustion here is per-exposure Arm-B unavailability only",
                            "record": "acquired-products.json request_order and required_phase_wall_seconds"},
            "operations_policy_sha256": OPS.sha256(),
        },
        "governance_v8": {
            "arm_isolation": {"arm_a_packets": "build_candidate_packet(..., diff_paths=None): no Arm-B archive product is read while building Arm-A packets",
                              "arm_b_packets": "receive the difference paths; the packet difference blink is Arm-B evidence only",
                              "invariant": "no difference product, whether missing, corrupt, malformed, inaccessible or valid, alters Arm-A packet summary rows, row hashes, stationary evidence or the P2 objective-stationary evaluation"},
            "invalid_difference_product": {"result": "frontend_b.load_difference returns (None, 'invalid_product', {error_type, error, ...}); the exposure is unavailable to Arm B, never a software failure",
                                           "covers": ["any exception while opening/reading/converting the FITS product (OSError, ValueError, TypeError, StopIteration for no 2-D image HDU, other parser and codec errors)",
                                                      "present STATUS that is unparsable, logical, non-integral, non-finite or non-numeric"],
                                           "not_covered": "MemoryError propagates (host condition)",
                                           "distinct_outcomes_unchanged": ["acquisition reason (missing | archive_unavailable | access_denied | invalid_product)", "status_not_1 (including absent STATUS)", "shape_mismatch", "wcs_incompatible"],
                                           "min_usable_products": FROZEN.arm_b.min_usable_products},
            "unchanged": "as of revision 8: Arm-B numerics, packet photometry, stationary thresholds, extraction, linking, scoring, acceptance, selection, acquisition order",
            "residual": "a native-code crash while decompressing a corrupt tile-compressed product cannot be caught in Python; both arms run in one per-window worker process, so such a crash fails the window for both arms (P4 resources are likewise per window)",
        },
        "governance_v9": {
            "design": {"windows": RULE.n_windows, "exposures_per_window": RULE.window_exposures,
                       "galactic_targets": list(RULE.galactic_targets), "metadata_domain": ("one fixed domain, see governance_v11a.fixed_domain_attempt" if fixed else "calendar checkpoints, see governance_v11.calendar_attempt"),
                       "development_only_domains": [["2020-02-02", "2021-12-30"], ["2022-01-01", "2023-12-31"], ["2024-01-01", "2025-12-31"]]},
            "exact_selection": {"method_id": roster.METHOD_ID, "solver": "scipy.optimize.milp (HiGHS), mip_rel_gap 0", "time_limit_seconds_per_solve": roster.SOLVE_TIME_LIMIT_SECONDS,
                                "hard_constraints": ["exact galactic targets", "max one window per field", "max one window per Palomar night", "all frozen eligibility filters and exclusions"],
                                "objective": ["1: maximum number of distinct (galactic, seeing, depth, cadence) cells",
                                              "2: lexicographically smallest ascending list of priority ranks, priority = (SHA-256(seed|window_key), window_key)"],
                                "infeasibility": "exact-quota programme infeasible AND maximum-cardinality programme certifies fewer than n_windows under the quota caps",
                                "failure": "any other solver status, unverifiable witness or contradiction -> SelectorFailure -> PRE_PIXEL_SELECTOR_FAILURE (retryable); never a shortfall"},
            "metadata_completeness": {"certification_id": metadata.CERTIFICATION_ID, "format": metadata.RESPONSE_FORMAT, "maxrec": metadata.MAXREC,
                                      "accept": "well-formed VOTable, one results RESOURCE with one TABLE, exactly one QUERY_STATUS = OK in the document, exact columns, TABLEDATA, complete rows, rows < MAXREC",
                                      "reject": "OVERFLOW (not retried), ERROR, missing/repeated/unknown status, malformed or truncated body",
                                      "persistence": "every non-empty body of any status written to metadata/raw/<sha256>.body before it is examined",
                                      "on_failure": "PRE_PIXEL_METADATA_UNAVAILABLE; no partial pool reaches selection"},
            "truth_footprint": {"rule": windows.CONE_RULE_ID, "geometry": "per exposure: centre of its own footprint, radius to the farthest full-image boundary position of its own sealed WCS",
                                "query_margin_deg": truth_provider.FOOTPRINT_MARGIN_DEG, "sealed": "windows/<id>/geometry.json exposures[].truth_cone (inside the window execution seal)",
                                "verified": "recomputed from the sealed WCS at finalize; without a covering cone the exposure is not queried or certified"},
            "five_exposures": {"linker_min_members": FROZEN.linking.min_members, "arm_b_min_usable_products": FROZEN.arm_b.min_usable_products,
                               "leave_one_out_min_reference_frames": FROZEN.registration.min_reference_frames, "thresholds_changed": False,
                               "truth_requests_minimum": RULE.n_windows * RULE.window_exposures},
            "capacity": "TilingConfig.max_detections_per_exposure is enforced by both arms through extraction.enforce_detection_ceiling (CapacityError -> CAPACITY_FAILURE)",
            "reporting_only": ["arm_comparison.paired_shared_eligibility / eligible_only_in_a / eligible_only_in_b / union_end_to_end_yield", "p1_evidence_concentration"],
            "carried_forward_evidence": {"items": ["development regression summary", "provider validation", "visual demo summary", "retrospective comparison"],
                                         "status": "produced with six-exposure development windows and, for truth, the first-exposure cone; historical context only, not validation of revision 9"},
        },
        "governance_v9_amendment_1": {
            "truth_identity": {"provider_id": "skybot-imcce-allclasses-per-exposure-footprint-cone-v4",
                               "numbered": "Num absent/null/blank -> unnumbered; a present Num must be a positive integer (JSON int or ASCII digits); zero, negative, boolean, fractional or non-digit Num uncertifies the exposure",
                               "name_based": "unnumbered rows and comets need a usable Name (a letter or digit beyond any comet prefix; not none/null/nan/n/a/unknown)",
                               "duplicates": "rows equal in every field count once (exact_duplicate_rows_collapsed); any difference under one identity uncertifies the exposure and contributes no position"},
            "metadata_duplicates": "resolved once after all chunks, ascending NUMERIC pid, independent of input order; non-finite numeric values (NaN, inf) are rejected rows",
        },
        "governance_v10": {
            "window_construction": {
                "rule_id": SELECTION_RULE_ID,
                "unit": "one candidate window per (field, CCD, quadrant, Palomar night) group",
                "eligible_rows": "all frozen row filters (filter, image type, infobits, seeing, maglimit, UTC date domain) and the exposure exclusion manifest are applied FIRST; an excluded exposure leaves its group; a group on an excluded (field, night) is dropped",
                "order": "eligible rows sorted by (obsjd as an exact integer in 1e-7 day, numeric expid)",
                "tuple": "the lexicographically earliest index tuple i1 < ... < i5 (lexicographic in the sorted order, i.e. earliest first exposure, then earliest second, ...) such that every adjacent SELECTED gap is in [2, 40] min and the selected span t[i5]-t[i1] is in [20, 120] min, limits inclusive; the selected rows need not be adjacent in the group",
                "arithmetic": "exact integers (1 unit = 1e-7 s; limits converted exactly); no floating-point comparison decides a boundary",
                "algorithm": "selection.earliest_feasible_tuple: for each start in ascending order a backward pass marks, per tuple position, the indices that can still complete a valid tuple (bisect over sorted feasible times); a forward greedy walk takes the smallest feasible index at each position; exact, no backtracking, no enumeration of combinations; the first feasible start is the earliest first element; verified against the brute-force definition on random groups",
                "one_per_group": "one deterministic cadence opportunity per group; later feasible tuples in a long stare are not enumerated",
                "inputs_not_used": ["truth", "pixels", "detections", "candidate counts", "known-object density", "roster diversity", "downstream outcomes"],
                "window_key": "field:ccdid:qid:first_expid (unchanged form)",
                "window_fields_added": ["group_eligible_exposures", "tuple_positions_in_group"]},
            "roster": "revision-9 roster.select_roster unchanged; its items are now the constructed windows (one per group)",
            "reporting_only": {"selection_manifest_keys": ["composition_of_selected_windows", "composition_of_candidate_windows"],
                               "content": "windows by calendar year, month and survey-phase context (boundary 2020-12-01, a label only), distinct fields and nights, Galactic/seeing/depth/cadence strata, median seeing/maglimit/gap, span range",
                               "p1_evidence_concentration": "unchanged, reporting only",
                               "no_new_thresholds": True},
            "interpretation_limits": ["a prospective PASS supports the already-defined aggregate benchmark claim for the selected roster",
                                      "it does not establish equal performance by Galactic stratum or between ZTF survey phases, a population-wide survey recovery rate, or formal independence of object-window appearances"],
        },
        "governance_v11": {
            **({} if fixed else {
            "calendar_attempt": {
                "cumulative_start_utc": RULE.date_start_utc,
                "checkpoint_ends_utc": list(RULE.checkpoint_ends_utc),
                "checkpoint_not_before_utc": list(RULE.checkpoint_not_before_utc),
                "checkpoint_release_lag_days": RULE.checkpoint_release_lag_days,
                "checkpoint_eligibility": "a checkpoint is eligible no earlier than 550 days after its year ends AND only with an official ZTF/IRSA release record establishing archive coverage through that year end for the single-exposure science images and metadata; the record (source, release identifier, retrieval date, document SHA-256, products, coverage) is required before any query, validated in code and stored in the try's ledger event, receipt and audit. Reaching the date alone never permits a query",
                "release_documentation_vs_metadata": "reading release documentation does not consume prospectivity; querying the candidate metadata pool does",
                "observing_availability": "post-2026 observing is not assumed; a later year that contributes no qualifying ZTF data leaves the cumulative pool unchanged and the final checkpoint may terminate in shortfall",
                "start_basis": "the last exposed query ended before 2026-01-01 UTC; one unqueried night key (2025-12-31) separates the domains",
                "checkpoint_choice": "the number of checkpoint_shortfall events in the freeze's canonical ledger; never an argument; refused (nothing recorded) before its not-before date",
                "non_final_shortfall": "CHECKPOINT-RECEIPT.json, ledger event checkpoint_shortfall with the selector certificate; attempt stays PRE_PIXEL",
                "first_filling_checkpoint": "its deterministic roster is sealed and the run proceeds to pixels; no later checkpoint is queried",
                "final_shortfall": "terminal SELECTION_SHORTFALL_INCONCLUSIVE before pixels",
                "invariant": ["seed (freeze SHA-256)", "quotas", "selector", "exclusions", "start date", "checkpoint dates"],
                "claim": "the result applies to the first qualifying cumulative period",
                "known_limit": "the archive releases proprietary-programme images about 550 days after acquisition (public ones after about 60 days); the 550-day lag and the release-record requirement make each checkpoint see its whole year, so the result does not depend on the day it is queried"}
            }),
            "p2_objective_abstention": {"scope": "every sealed candidate with objective_stationary_chain None, whatever its truth association",
                                        "stationary_chain": "P2 FAIL", "resolved_non_stationary": "no stationary failure from that candidate",
                                        "undecided_or_missing": "P2 INCONCLUSIVE unless another condition already makes it FAIL",
                                        "reporting": ["objective_not_evaluable", "not_evaluable_without_human_disposition"]},
            "deferred_acquisition": {"cooldown_seconds": OPS.deferred_pass_cooldown_seconds,
                                     "rule": "after the whole first sweep, one pass over exactly the ACQUISITION_UNAVAILABLE windows; same window, products and policy; no reselection or replacement"},
        },
        **({"governance_archive_search": ARCHIVE_GOVERNANCE} if archive else {}),
        **({"governance_v11a": {
            "fixed_domain_attempt": {
                "domain_utc": [RULE.date_start_utc, RULE.date_end_utc],
                "checkpoints": "none: the calendar schedule and the release-record requirement of revision 11 do not apply to this freeze; archive completeness validation is unchanged",
                "basis": "chosen from calendar and public-release considerations (public-survey images are released on a 60-day sliding window), not from selector capacity or object yield; no alternative 2026 range was inspected",
                "prospectivity": ["no 2026 metadata was inspected before this freeze", "once queried the interval is consumed as prospective metadata", "it is never moved or enlarged after seeing the result", "overlapping 2026 metadata are not untouched for the unused revision-11 calendar design once this interval is queried"],
                "selection_failure": {"complete_certified_response_cannot_fill_roster": "selector/scientific shortfall: terminal SELECTION_SHORTFALL_INCONCLUSIVE before pixels; no other interval is tried",
                                      "failed_malformed_or_truncated_response": "archive/infrastructure failure: PRE_PIXEL_METADATA_UNAVAILABLE, never a shortfall"},
                "unchanged_from_revision_11": ["42 windows", "Galactic quotas 7/7/28", "one window per field and per Palomar night", "cadence and quality constraints", "deterministic selector", "seed = SHA-256 of this freeze package file", "revision-10 and earlier exclusions", "P1-P5", "stationary diagnostic v2 and NOT_EVALUABLE", "P2 double-abstention semantics", "deferred acquisition retry", "pre-truth review, adjudication and truth separation"],
                "unused_revision_11_design": "the authorised long-horizon calendar design (freeze b8f9196ba223aa3d7438a46ab0e7bf5524fb0adc66d62d243c977071cca0ef38) remains preserved and unused"}}} if rev11a else {}),
        "execution_authorised": False,
    }
    governance.verify_runtime_identity(package)  # a freeze built from a clean tree must pass the runtime verifier it pins
    text = json.dumps(package, sort_keys=True, indent=1)
    Path(args.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
