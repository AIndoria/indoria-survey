"""Executable acceptance evaluator: gates P1-P5 and the terminal per-arm verdict.

All statistics are exact and frozen:
* P1 uses the Wilson score interval, two-sided 95% (z = 1.959963984540054), lower bound >= 0.50;
  the bright-object denominator must be >= 30. With N = 30 at least 21 recoveries are needed.
* P2 uses the exact one-sided 95% Garwood (Poisson) upper confidence bound on the aggregate count of
  unresolved candidates, divided by the number of executed windows, <= 2.0 per window; plus a hard gate
  of zero demonstrated stationary-chain candidates.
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
BENCHMARK_WINDOWS = 12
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


@dataclass
class WindowRecord:
    window_id: str
    arm_status: str  # EXECUTED | ARM_B_UNAVAILABLE | FAILED
    failure: str | None = None
    score: dict | None = None  # scoring.score_window output (arm-specific eligibility already applied)
    coverage_complete_tiles: bool = False
    wall_seconds: float | None = None
    peak_rss_gib: float | None = None
    scratch_gib: float | None = None
    capacity_error: bool = False
    seal_verified: bool = False
    adjudications: dict = field(default_factory=dict)  # candidate_id -> label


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
    labels = {c: next(w.adjudications.get(c) for w in executed if w.window_id == wid) for wid, c in unresolved_ids}
    stationary = [c for c, v in labels.items() if v == "stationary_chain"]
    undecided = [c for c, v in labels.items() if v in (None, "undecided")]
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
                                 "burden_gate": burden, "stationary_chains": len(stationary), "undecided": len(undecided)})


def p3(ev: ArmEvidence) -> dict:
    evaluable = [w for w in ev.windows if w.arm_status != "ARM_B_UNAVAILABLE"]
    if ev.arm == "A":
        required = ev.selected_windows
        short = required - len([w for w in ev.windows if w.arm_status == "EXECUTED"])
    else:
        required = len(evaluable)
        short = len([w for w in evaluable if w.arm_status == "FAILED"])
    incomplete = [w.window_id for w in evaluable if w.arm_status == "EXECUTED" and not w.coverage_complete_tiles]
    failed = [w.window_id for w in evaluable if w.arm_status == "FAILED"]
    ok = short == 0 and not incomplete and not failed and required > 0
    return _gate("P3", PASS if ok else FAIL, {"required_windows": required, "failed_windows": failed, "incomplete_coverage": incomplete,
                                              "archive_unavailable_windows": [w.window_id for w in ev.windows if w.arm_status == "ARM_B_UNAVAILABLE"]})


def p4(ev: ArmEvidence) -> dict:
    ran = [w for w in ev.windows if w.arm_status == "EXECUTED"]
    missing = [w.window_id for w in ran if None in (w.wall_seconds, w.peak_rss_gib, w.scratch_gib)]
    if missing:
        return _gate("P4", INCONCLUSIVE, {"missing_measurements": missing})
    bad = [w.window_id for w in ran if w.wall_seconds > LIMITS["window_wall_seconds"] or w.peak_rss_gib > LIMITS["window_peak_rss_gib"]
           or w.scratch_gib > LIMITS["window_scratch_disk_gib"] or w.capacity_error]
    return _gate("P4", FAIL if bad else PASS, {"violations": bad, "limits": LIMITS})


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
    return _gate("P5", PASS, {"seals_verified": len(executed), "truth_coverage": "complete in every evaluated window"})


def evaluate_arm(ev: ArmEvidence) -> dict:
    gates = [p1(ev), p2(ev), p3(ev), p4(ev), p5(ev)]
    outcomes = {g["outcome"] for g in gates}
    verdict = FAIL if FAIL in outcomes else INCONCLUSIVE if INCONCLUSIVE in outcomes else PASS
    return {"arm": ev.arm, "verdict": verdict, "gates": gates}
