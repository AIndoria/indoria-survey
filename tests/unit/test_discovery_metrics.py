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
    assert (c["recovered_only_by_a"], c["recovered_only_by_b"], c["recovered_by_both"]) == (1, 1, 0)
