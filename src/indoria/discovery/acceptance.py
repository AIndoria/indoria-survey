"""Executable acceptance evaluator: gates P1-P5 and the terminal per-arm verdict.

All statistics are exact and frozen:
* P1 uses the Wilson score interval, two-sided 95% (z = 1.959963984540054), lower bound >= 0.50;
  the bright-object denominator must be >= 30. With N = 30 at least 21 recoveries are needed.
* P2 uses the exact one-sided 95% Garwood (Poisson) upper confidence bound on the aggregate count of
  unresolved candidates, divided by the number of executed (scored) windows, <= 2.0 per window; plus a hard gate
  of zero stationary-chain candidates. A candidate is a stationary chain if the OBJECTIVE predicate (``stationary.py``,
  sealed pre-truth in the arm payload) says so OR a human labelled it ``stationary_chain``; a human label can never
  weaken the objective finding. Revision 7: the hard gate scans EVERY sealed candidate of every executed/scored window,
  not only the unresolved ones; a post-truth known-object association can never weaken or erase a pre-truth
  stationary-chain finding (the association is reported next to the stationary evidence). The unresolved burden, its
  count and denominator are unchanged. Revision 11: a candidate whose objective determination is NOT_EVALUABLE, whatever
  its truth association, needs a resolved sealed human disposition; ``undecided`` or none makes P2 INCONCLUSIVE (unless
  already FAIL). The undecided rule for unresolved candidates is unchanged. With 42 executed windows
  (revision 11) the largest passing aggregate unresolved count is 68 (k = 68: upper 1.981/window; k = 69: 2.007/window).
* P3 (revision 6): an archive/network-unavailable window (``ACQUISITION_UNAVAILABLE``, after the frozen retry policy)
  makes P3 INCONCLUSIVE, never FAIL; every FAILED window (absent/invalid product, processing, software, capacity,
  worker timeout or crash) still makes P3 FAIL.
* P4: wall (processing, after acquisition), RSS and scratch bounds per executed window, and every capacity-class failure
  (``CAPACITY_FAILURE``, ``WORKER_TIMEOUT``) is a violation.
* P5: integrity of the governed pipeline (no recorded pipeline truth query before the frozen boundary; every governed
  verdict input sealed before pipeline truth opened) and certified truth coverage. It does not prove the absence of
  out-of-band lookups (see the PlanDoc and the external execute checkpoint).
Outcomes are PASS / FAIL / INCONCLUSIVE; no PASS is possible with incomplete truth coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy.stats import chi2

Z95 = 1.959963984540054
BRIGHT_MIN_DENOMINATOR = 30
P1_LOWER_BOUND = 0.50
P2_MAX_UPPER_PER_WINDOW = 2.0
BENCHMARK_WINDOWS = 42  # revision 11: five exposures each, 7 / 7 / 28 Galactic-latitude strata (24 in revisions 6-10)
ARM_STATUSES = ("EXECUTED", "ARM_B_UNAVAILABLE", "ACQUISITION_UNAVAILABLE", "FAILED")
CAPACITY_CLASSES = ("CAPACITY_FAILURE", "WORKER_TIMEOUT")
LIMITS = {"window_wall_seconds": 3600, "window_peak_rss_gib": 8.0, "window_scratch_disk_gib": 4.0}
PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"


def wilson_lower(k: int, n: int, z: float = Z95) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + z * z / n))


def garwood_upper(k: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper confidence bound on a Poisson mean given k events."""
    return float(chi2.ppf(confidence, 2 * (k + 1)) / 2.0)


def objective_stationary_ids(payload: dict) -> dict:
    """candidate_id -> True / False / None (NOT_EVALUABLE) from the sealed pre-truth stationary evidence."""
    ev = (payload.get("stationary_evidence") or {}).get("candidates", {})
    return {cid: e.get("objective_stationary_chain") for cid, e in ev.items()}


@dataclass
class WindowRecord:
    window_id: str
    arm_status: str  # EXECUTED | ARM_B_UNAVAILABLE | ACQUISITION_UNAVAILABLE | FAILED
    failure: str | None = None
    failure_class: str | None = None
    score: dict | None = None  # scoring.score_window output (arm-specific eligibility already applied)
    coverage_complete_tiles: bool = False
    wall_seconds: float | None = None
    peak_rss_gib: float | None = None
    scratch_gib: float | None = None
    capacity_error: bool = False
    seal_verified: bool = False
    adjudications: dict = field(default_factory=dict)  # candidate_id -> label
    objective_stationary: dict = field(default_factory=dict)  # candidate_id -> True/False/None (sealed pre-truth evidence)
    candidate_ids: list = field(default_factory=list)  # every sealed candidate of this arm/window (revision 7 hard gate)


@dataclass
class ArmEvidence:
    arm: str
    windows: list[WindowRecord]
    selected_windows: int
    truth_opened_after_all_seals: bool
    truth_calls_before_seals: int = 0


def _gate(name, outcome, detail):
    return {"gate": name, "outcome": outcome, "detail": detail}


def p1(ev: ArmEvidence) -> dict:
    rows = [o for w in ev.windows if w.arm_status == "EXECUTED" and w.score for o in w.score["objects"]
            if o["tier"] == "bright" and o["eligible"]]
    n, k = len(rows), sum(1 for o in rows if o["recovered_by_candidate"])
    lower = wilson_lower(k, n)
    if n < BRIGHT_MIN_DENOMINATOR:
        return _gate("P1", INCONCLUSIVE, {"recovered": k, "eligible_bright": n, "wilson_lower": lower, "reason": "bright denominator < 30"})
    return _gate("P1", PASS if lower >= P1_LOWER_BOUND else FAIL, {"recovered": k, "eligible_bright": n, "wilson_lower": lower})


def p2(ev: ArmEvidence) -> dict:
    executed = [w for w in ev.windows if w.arm_status == "EXECUTED" and w.score]
    if not executed:
        return _gate("P2", INCONCLUSIVE, {"reason": "no executed windows"})
    unresolved_ids = [(w.window_id, c) for w in executed for c in w.score["unresolved_candidate_ids"]]
    k = len(unresolved_ids)
    upper = garwood_upper(k) / len(executed)
    by_window = {w.window_id: w for w in executed}
    unresolved_set = set(unresolved_ids)
    # revision 7: the stationary-chain hard gate scans every sealed candidate, whatever its truth association
    all_ids = sorted({(w.window_id, c) for w in executed
                      for c in (*w.candidate_ids, *w.objective_stationary, *w.score["unresolved_candidate_ids"])})
    objective_all = {key: by_window[key[0]].objective_stationary.get(key[1]) for key in all_ids}
    human_all = {key: by_window[key[0]].adjudications.get(key[1]) for key in all_ids}
    objective_keys = {key for key, v in objective_all.items() if v is True}
    human_keys = {key for key, v in human_all.items() if v == "stationary_chain"}
    stationary_keys = objective_keys | human_keys  # one-way: objective OR human, any candidate
    objective_stationary = sorted(f"{w}:{c}" for w, c in objective_keys)
    human_stationary = sorted(f"{w}:{c}" for w, c in human_keys)
    stationary = sorted(f"{w}:{c}" for w, c in stationary_keys)
    labels = {key: human_all.get(key) for key in unresolved_ids}
    not_evaluable = {key for key, v in objective_all.items() if v is None}
    # revision 11: an objective abstention is only settled by a resolved pre-truth human disposition, matched or not
    abstained_twice = {key for key in not_evaluable if human_all[key] in (None, "undecided")} - stationary_keys
    undecided = sorted({key for key, v in labels.items() if v in (None, "undecided") and key not in stationary_keys} | abstained_twice)
    burden = PASS if upper <= P2_MAX_UPPER_PER_WINDOW else FAIL
    if stationary:
        outcome = FAIL
    elif burden == FAIL:
        outcome = FAIL
    elif undecided:
        outcome = INCONCLUSIVE  # absence of stationary chains cannot be demonstrated for unreviewed candidates
    else:
        outcome = PASS
    return _gate("P2", outcome, {"unresolved_candidates": k, "executed_windows": len(executed), "rate_point": k / len(executed),
                                 "garwood_upper_count": garwood_upper(k), "garwood_upper_per_window": upper,
                                 "burden_gate": burden, "stationary_chains": len(stationary), "objective_stationary_chains": len(objective_stationary),
                                 "human_stationary_labels": len(human_stationary), "candidates_scanned_for_stationary": len(all_ids),
                                 "stationary_candidates": stationary,
                                 "stationary_unresolved": sorted(f"{w}:{c}" for w, c in stationary_keys & unresolved_set),
                                 "stationary_with_known_object_association": sorted(f"{w}:{c}" for w, c in stationary_keys - unresolved_set),
                                 "objective_not_evaluable": sorted(f"{w}:{c}" for w, c in not_evaluable),
                                 "not_evaluable_without_human_disposition": sorted(f"{w}:{c}" for w, c in abstained_twice), "undecided": len(undecided)})


def p3(ev: ArmEvidence) -> dict:
    evaluable = [w for w in ev.windows if w.arm_status != "ARM_B_UNAVAILABLE"]
    if ev.arm == "A":
        required = ev.selected_windows
    else:
        required = len(evaluable)
    incomplete = [w.window_id for w in evaluable if w.arm_status == "EXECUTED" and not w.coverage_complete_tiles]
    failed = [w.window_id for w in evaluable if w.arm_status == "FAILED"]
    unavailable = [w.window_id for w in evaluable if w.arm_status == "ACQUISITION_UNAVAILABLE"]
    executed = [w for w in evaluable if w.arm_status == "EXECUTED"]
    missing = required - len(executed) - len(failed) - len(unavailable)  # a selected window with no record at all
    detail = {"required_windows": required, "failed_windows": failed, "failure_classes": {w.window_id: w.failure_class for w in evaluable if w.arm_status == "FAILED"},
              "incomplete_coverage": incomplete, "acquisition_unavailable_windows": unavailable,
              "archive_unavailable_windows": [w.window_id for w in ev.windows if w.arm_status == "ARM_B_UNAVAILABLE"]}
    if failed or incomplete or missing > 0 or required <= 0:
        return _gate("P3", FAIL, detail)
    if unavailable:
        return _gate("P3", INCONCLUSIVE, {**detail, "reason": "archive/network unavailability after the frozen retry policy (infrastructure, not a pipeline failure)"})
    return _gate("P3", PASS, detail)


def p4(ev: ArmEvidence) -> dict:
    ran = [w for w in ev.windows if w.arm_status == "EXECUTED"]
    capacity = [w.window_id for w in ev.windows if w.capacity_error]
    missing = [w.window_id for w in ran if None in (w.wall_seconds, w.peak_rss_gib, w.scratch_gib)]
    if capacity:
        return _gate("P4", FAIL, {"violations": capacity, "capacity_failures": capacity, "limits": LIMITS})
    if missing:
        return _gate("P4", INCONCLUSIVE, {"missing_measurements": missing})
    bad = [w.window_id for w in ran if w.wall_seconds > LIMITS["window_wall_seconds"] or w.peak_rss_gib > LIMITS["window_peak_rss_gib"]
           or w.scratch_gib > LIMITS["window_scratch_disk_gib"]]
    return _gate("P4", FAIL if bad else PASS, {"violations": bad, "limits": LIMITS, "wall_definition": "processing wall after acquisition"})


def p5(ev: ArmEvidence) -> dict:
    executed = [w for w in ev.windows if w.arm_status in ("EXECUTED", "ARM_B_UNAVAILABLE")]
    unsealed = [w.window_id for w in executed if not w.seal_verified]
    integrity_fail = bool(unsealed) or not ev.truth_opened_after_all_seals or ev.truth_calls_before_seals > 0
    incomplete = [w.window_id for w in ev.windows if w.arm_status == "EXECUTED" and not (w.score and w.score.get("truth_coverage_complete"))]
    if integrity_fail:
        return _gate("P5", FAIL, {"unsealed_or_unverified": unsealed, "truth_opened_after_all_seals": ev.truth_opened_after_all_seals,
                                  "truth_calls_before_seals": ev.truth_calls_before_seals})
    if incomplete:
        return _gate("P5", INCONCLUSIVE, {"truth_coverage_incomplete_windows": incomplete})
    return _gate("P5", PASS, {"seals_verified": len(executed), "truth_coverage": "certified complete in every evaluated window",
                              "scope": "governed-pipeline integrity only: no recorded pipeline truth query before the frozen boundary and every governed "
                                       "verdict input sealed before pipeline truth opened; not a proof of the absence of out-of-band lookups"})


NOT_PROSPECTIVE = "NOT_PROSPECTIVE_ENGINEERING_REPLAY"
NOT_PROSPECTIVE_ARCHIVE = "NOT_PROSPECTIVE_ARCHIVE_SEARCH"


def non_prospective(verdict: dict, purpose: str) -> dict:
    """Revision 7: an engineering replay of a consumed sample is not the governed prospective benchmark. Its arm result
    carries no ``verdict`` of PASS/FAIL/INCONCLUSIVE and no ``gates``; the gate evaluation is kept only as a labelled
    engineering diagnostic."""
    label = NOT_PROSPECTIVE_ARCHIVE if purpose == "archive_search" else NOT_PROSPECTIVE
    return {"arm": verdict["arm"], "verdict": label, "prospective": False, "purpose": purpose,
            "engineering_diagnostic": {"not_acceptance": True, "diagnostic_outcome": verdict["verdict"], "diagnostic_gates": verdict["gates"]}}


def evaluate_arm(ev: ArmEvidence) -> dict:
    gates = [p1(ev), p2(ev), p3(ev), p4(ev), p5(ev)]
    outcomes = {g["outcome"] for g in gates}
    verdict = FAIL if FAIL in outcomes else INCONCLUSIVE if INCONCLUSIVE in outcomes else PASS
    return {"arm": ev.arm, "verdict": verdict, "gates": gates}
