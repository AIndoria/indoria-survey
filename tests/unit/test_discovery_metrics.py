import pytest

from indoria.discovery import metrics


def _payload(det, inp, cands, secs, rss):
    return {"detection_count": det, "linker_input_count": inp, "candidates": [{}] * cands,
            "link_counts": {"raw_candidate_pairs": det, "exact_admissible_seed_pairs": inp, "visited_hypothesis_nodes": cands},
            "resources": {"timings_seconds": {"total": secs}, "peak_rss_bytes": rss}, "coverage": {"complete_exactly_once": True}}


def test_operational_summary_and_unavailable_arm_is_skipped():
    s = metrics.operational_summary([_payload(1000, 50, 3, 70.0, 2 * 2**30), _payload(3000, 90, 1, 90.0, 3 * 2**30), {"unavailable": {}}])
    assert s["windows"] == 2 and s["detections_per_quadrant"]["max"] == 3000
    assert s["peak_rss_gib_max"] == pytest.approx(3.0) and s["coverage_complete_fraction"] == 1.0


def test_false_rate_keeps_undecided_and_rejects_unknown_labels():
    scores = [{"candidates_total": 4, "unresolved_candidate_ids": ["a", "b", "c"]}, {"candidates_total": 2, "unresolved_candidate_ids": []}]
    r = metrics.adjudication_report(scores, {"a": "stationary_chain", "b": "plausible_real_mover"})
    assert r["false_tracklets"] == 1 and r["undecided"] == 1 and r["false_fraction_of_all_candidates"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        metrics.adjudication_report(scores, {"a": "nonsense"})
    with pytest.raises(ValueError):  # removed truth-dependent label
        metrics.adjudication_report(scores, {"a": "known_object_unlisted_in_truth"})


def _score(wid, rec):
    return {"window_id": wid, "candidates_total": 1, "candidates_unresolved": 0,
            "objects": [{"key": k, "eligible": True, "recovered_by_candidate": v} for k, v in rec.items()]}


def test_arm_comparison_never_substitutes_a_missing_arm():
    a = [_score("w1", {"o1": "t", "o2": None}), _score("w2", {"o3": "t"})]
    b = [_score("w1", {"o1": None, "o2": "t"})]
    c = metrics.compare_arms(a, b)
    assert c["windows_with_both_arms"] == 1 and c["windows_only_a"] == ["w2"]
    u = c["union_end_to_end_yield"]
    assert (u["recovered_only_by_a"], u["recovered_only_by_b"], u["recovered_by_both"]) == (1, 1, 0)
    assert c["paired_shared_eligibility"]["eligible_objects"] == 2 and "not as a recovery failure" in u["definition"]


def _objs(wid, *objs):
    return {"window_id": wid, "candidates_total": 0, "candidates_unresolved": 0,
            "objects": [{"key": k, "eligible": e, "recovered_by_candidate": r, "tier": t} for k, e, r, t in objs]}


def test_arm_ineligibility_is_never_counted_as_a_recovery_failure_in_paired_statistics():
    a = [_objs("w1", ("both", True, "t1", "bright"), ("aonly", True, None, "bright"), ("bonly", False, None, "bright"), ("none", False, None, "bright"))]
    b = [_objs("w1", ("both", True, None, "bright"), ("aonly", False, None, "bright"), ("bonly", True, "u1", "bright"), ("none", False, None, "bright"))]
    c = metrics.compare_arms(a, b)
    assert c["paired_shared_eligibility"] == {"eligible_objects": 1, "recovered_by_both": 0, "recovered_only_by_a": 1, "recovered_only_by_b": 0, "recovered_by_neither": 0}
    assert c["eligible_only_in_a"] == {"eligible_objects": 1, "recovered_by_a": 0}
    assert c["eligible_only_in_b"] == {"eligible_objects": 1, "recovered_by_b": 1}
    assert c["union_end_to_end_yield"]["eligible_objects"] == 3


def test_p1_evidence_concentration_shows_repeated_identities_and_dominant_windows():
    scores = [_objs("w1", ("x", True, "t", "bright"), ("y", True, None, "bright"), ("z", True, "t2", "faint"), ("q", False, None, "bright")),
              _objs("w2", ("x", True, None, "bright")), _objs("w3", ("f", True, None, "faint"))]
    r = metrics.p1_evidence_concentration(scores)
    assert (r["eligible_bright_object_windows"], r["distinct_bright_identities"], r["distinct_bright_identities_recovered"]) == (3, 2, 1)
    assert (r["windows_contributing"], r["scored_windows"], r["largest_single_window_contribution"]) == (2, 3, 2)
    assert r["identities_contributing_in_more_than_one_window"] == 1 and r["largest_single_window_fraction"] == pytest.approx(2 / 3)
    assert r["gate_input"] is False and metrics.p1_evidence_concentration([])["largest_single_window_fraction"] is None
