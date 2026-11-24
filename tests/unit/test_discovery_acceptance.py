"""Exact numerical and truth-table tests for the executable acceptance evaluator."""

import pytest

from indoria.discovery import acceptance as acc


def test_wilson_lower_bound_exact_values_and_the_21_of_30_rule():
    assert acc.wilson_lower(21, 30) == pytest.approx(0.5212, abs=5e-4)
    assert acc.wilson_lower(20, 30) == pytest.approx(0.4878, abs=5e-4)
    assert acc.wilson_lower(21, 30) >= 0.5 > acc.wilson_lower(20, 30)
    assert acc.wilson_lower(30, 30) == pytest.approx(0.8864, abs=5e-4)
    assert acc.wilson_lower(0, 30) == 0.0 and acc.wilson_lower(0, 0) == 0.0
    # no k below 21 reaches 0.5 at n=30
    assert min(k for k in range(31) if acc.wilson_lower(k, 30) >= 0.5) == 21


def test_garwood_upper_bound_matches_published_exact_poisson_values():
    for k, expected in [(0, 2.99573), (1, 4.74386), (2, 6.29579), (5, 10.51303), (10, 16.96222)]:
        assert acc.garwood_upper(k) == pytest.approx(expected, abs=2e-4)
    # at 12 executed windows the burden gate allows at most 15 unresolved candidates
    assert acc.garwood_upper(15) / 12 <= 2.0 < acc.garwood_upper(16) / 12


def _obj(recovered, tier="bright", eligible=True):
    return {"tier": tier, "eligible": eligible, "recovered_by_candidate": "c" if recovered else None}


def _score(objs, unresolved=(), coverage=True):
    return {"objects": objs, "unresolved_candidate_ids": list(unresolved), "truth_coverage_complete": coverage}


def _win(wid, objs=(), unresolved=(), status="EXECUTED", coverage=True, tiles=True, adj=None, **kw):
    base = dict(wall_seconds=100.0, peak_rss_gib=2.0, scratch_gib=1.0, seal_verified=True)
    base.update(kw)
    return acc.WindowRecord(wid, status, score=_score(list(objs), unresolved, coverage), coverage_complete_tiles=tiles,
                            adjudications=adj or {}, **base)


def _ev(windows, arm="A", selected=12, after=True, early=0):
    return acc.ArmEvidence(arm, windows, selected, after, early)


def _good_windows(n=12, per_window_bright=3, recovered=3):
    return [_win(f"w{i}", [_obj(j < recovered) for j in range(per_window_bright)]) for i in range(n)]


def test_clean_arm_passes_all_gates():
    r = acc.evaluate_arm(_ev(_good_windows()))
    assert r["verdict"] == "PASS" and [g["outcome"] for g in r["gates"]] == ["PASS"] * 5


def test_p1_small_sample_is_inconclusive_and_weak_recovery_fails():
    few = acc.evaluate_arm(_ev(_good_windows(per_window_bright=2)))  # 24 bright < 30
    assert few["gates"][0]["outcome"] == "INCONCLUSIVE" and few["verdict"] == "INCONCLUSIVE"
    weak = acc.evaluate_arm(_ev(_good_windows(per_window_bright=3, recovered=2)))  # 24/36
    assert weak["gates"][0]["detail"]["wilson_lower"] == pytest.approx(acc.wilson_lower(24, 36)) and weak["gates"][0]["outcome"] == "PASS"
    bad = acc.evaluate_arm(_ev(_good_windows(per_window_bright=3, recovered=1)))  # 12/36
    assert bad["gates"][0]["outcome"] == "FAIL" and bad["verdict"] == "FAIL"


def test_p2_burden_gate_and_stationary_chain_hard_gate():
    wins = _good_windows()
    wins[0] = _win("w0", [_obj(True)] * 3, unresolved=["c1"], adj={"c1": "stationary_chain"})
    r = acc.evaluate_arm(_ev(wins))
    assert r["gates"][1]["outcome"] == "FAIL" and r["gates"][1]["detail"]["stationary_chains"] == 1 and r["verdict"] == "FAIL"
    many = [_win(f"w{i}", [_obj(True)] * 3, unresolved=[f"c{i}-{j}" for j in range(2)],
                 adj={f"c{i}-{j}": "plausible_unidentified_mover" for j in range(2)}) for i in range(12)]  # 24 unresolved
    r2 = acc.evaluate_arm(_ev(many))
    assert r2["gates"][1]["detail"]["unresolved_candidates"] == 24 and r2["gates"][1]["outcome"] == "FAIL"
    ok = [_win(f"w{i}", [_obj(True)] * 3, unresolved=["u"] if i == 0 else [], adj={"u": "plausible_unidentified_mover"}) for i in range(12)]
    assert acc.evaluate_arm(_ev(ok))["gates"][1]["outcome"] == "PASS"
    undecided = [_win(f"w{i}", [_obj(True)] * 3, unresolved=["u"] if i == 0 else []) for i in range(12)]
    assert acc.evaluate_arm(_ev(undecided))["gates"][1]["outcome"] == "INCONCLUSIVE"


def test_p2_reviewer_opinion_never_removes_a_candidate_from_the_burden():
    wins = [_win(f"w{i}", [_obj(True)] * 3, unresolved=[f"c{i}-{j}" for j in range(2)],
                 adj={f"c{i}-{j}": "artifact_or_residual" for j in range(2)}) for i in range(12)]
    assert acc.evaluate_arm(_ev(wins))["gates"][1]["detail"]["unresolved_candidates"] == 24


def test_p3_arm_a_needs_every_selected_window_arm_b_only_its_evaluable_ones():
    wins = _good_windows()
    wins[3] = acc.WindowRecord("w3", "FAILED", failure="registration_has_fewer_than_20_mutual_matches")
    assert acc.evaluate_arm(_ev(wins))["gates"][2]["outcome"] == "FAIL"
    b = _good_windows()
    b[2] = acc.WindowRecord("w2", "ARM_B_UNAVAILABLE", seal_verified=True)
    b[5] = acc.WindowRecord("w5", "ARM_B_UNAVAILABLE", seal_verified=True)
    res = acc.evaluate_arm(_ev(b, arm="B"))
    assert res["gates"][2]["outcome"] == "PASS" and res["gates"][2]["detail"]["archive_unavailable_windows"] == ["w2", "w5"]
    b[7] = acc.WindowRecord("w7", "FAILED", failure="x")
    assert acc.evaluate_arm(_ev(b, arm="B"))["gates"][2]["outcome"] == "FAIL"
    a_missing_b = acc.evaluate_arm(_ev(b[:10], arm="A", selected=12))  # Arm A with windows absent
    assert a_missing_b["gates"][2]["outcome"] == "FAIL"
    incomplete = _good_windows()
    incomplete[0].coverage_complete_tiles = False
    assert acc.evaluate_arm(_ev(incomplete))["gates"][2]["outcome"] == "FAIL"


def test_arm_b_insufficient_sample_is_inconclusive_not_pass():
    b = _good_windows(n=12, per_window_bright=3)
    for i in range(6):
        b[i] = acc.WindowRecord(f"w{i}", "ARM_B_UNAVAILABLE", seal_verified=True)
    r = acc.evaluate_arm(_ev(b, arm="B"))  # only 18 bright objects in 6 evaluable windows
    assert r["gates"][0]["outcome"] == "INCONCLUSIVE" and r["gates"][2]["outcome"] == "PASS" and r["verdict"] == "INCONCLUSIVE"


def test_p4_resource_limits_are_exact():
    for kw, outcome in [({"wall_seconds": 3600.0}, "PASS"), ({"wall_seconds": 3600.1}, "FAIL"), ({"peak_rss_gib": 8.0}, "PASS"),
                        ({"peak_rss_gib": 8.01}, "FAIL"), ({"scratch_gib": 4.01}, "FAIL"), ({"capacity_error": True}, "FAIL"),
                        ({"wall_seconds": None}, "INCONCLUSIVE")]:
        wins = _good_windows()
        wins[0] = _win("w0", [_obj(True)] * 3, **kw)
        assert acc.evaluate_arm(_ev(wins))["gates"][3]["outcome"] == outcome, kw


def test_p5_separation_failures_fail_and_incomplete_truth_is_inconclusive_never_pass():
    assert acc.evaluate_arm(_ev(_good_windows(), after=False))["gates"][4]["outcome"] == "FAIL"
    assert acc.evaluate_arm(_ev(_good_windows(), early=1))["gates"][4]["outcome"] == "FAIL"
    wins = _good_windows()
    wins[1].seal_verified = False
    assert acc.evaluate_arm(_ev(wins))["gates"][4]["outcome"] == "FAIL"
    wins = _good_windows()
    wins[1] = _win("w1", [_obj(True)] * 3, coverage=False)
    r = acc.evaluate_arm(_ev(wins))
    assert r["gates"][4]["outcome"] == "INCONCLUSIVE" and r["verdict"] == "INCONCLUSIVE"
    both = _good_windows()
    both[1] = _win("w1", [_obj(True)] * 3, coverage=False)
    both[2].seal_verified = False
    assert acc.evaluate_arm(_ev(both))["gates"][4]["outcome"] == "FAIL"  # integrity failure outranks incompleteness


def test_fail_outranks_inconclusive_in_the_terminal_verdict():
    wins = _good_windows(per_window_bright=2)  # P1 inconclusive
    wins[0].wall_seconds = 9999.0  # P4 fail
    assert acc.evaluate_arm(_ev(wins))["verdict"] == "FAIL"
