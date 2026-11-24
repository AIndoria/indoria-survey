"""Operational, adjudication and arm-comparison metrics for sealed arm payloads and scores."""

from __future__ import annotations

import statistics

ADJUDICATION_LABELS = (
    "stationary_chain", "known_object_unlisted_in_truth", "artifact_or_residual",
    "plausible_unidentified_mover", "undecided",
)


def operational_summary(payloads: list[dict]) -> dict:
    """Per-arm operating cost, from sealed payloads only (no truth)."""
    rows = [p for p in payloads if p.get("status", "EXECUTED") == "EXECUTED" and "unavailable" not in p]
    if not rows:
        return {"windows": 0}
    link = [p["link_counts"] for p in rows]
    res = [p["resources"] for p in rows]
    cover = [p["coverage"] for p in rows]
    return {
        "windows": len(rows),
        "detections_per_quadrant": {"median": statistics.median(p["detection_count"] for p in rows),
                                    "max": max(p["detection_count"] for p in rows)},
        "linker_inputs_per_quadrant": {"median": statistics.median(p["linker_input_count"] for p in rows),
                                       "max": max(p["linker_input_count"] for p in rows)},
        "raw_candidate_pairs_max": max(c.get("raw_candidate_pairs", 0) for c in link),
        "exact_admissible_seed_pairs_max": max(c.get("exact_admissible_seed_pairs", 0) for c in link),
        "visited_hypothesis_nodes_max": max(c.get("visited_hypothesis_nodes", 0) for c in link),
        "candidates_per_window": {"median": statistics.median(len(p["candidates"]) for p in rows),
                                  "max": max(len(p["candidates"]) for p in rows),
                                  "total": sum(len(p["candidates"]) for p in rows)},
        "wall_seconds_max": max(r["timings_seconds"].get("total", 0.0) for r in res),
        "peak_rss_gib_max": max(r["peak_rss_bytes"] for r in res) / 2**30,
        "coverage_complete_windows": sum(1 for c in cover if c.get("complete_exactly_once")),
        "coverage_complete_fraction": sum(1 for c in cover if c.get("complete_exactly_once")) / len(rows),
    }


def adjudication_report(window_scores: list[dict], adjudications: dict[str, str]) -> dict:
    """Human/pixel adjudication of the unresolved candidates. REPORTED ONLY: it never removes a
    candidate from the quantitative unresolved-candidate burden used by acceptance gate P2.

    ``adjudications`` maps candidate_id -> label from ADJUDICATION_LABELS. Undecided stays in the
    denominator and is reported separately; nothing is dropped.
    """
    unmatched = [c for w in window_scores for c in w["unresolved_candidate_ids"]]
    bad = [a for a in adjudications.values() if a not in ADJUDICATION_LABELS]
    if bad:
        raise ValueError(f"unknown adjudication labels {sorted(set(bad))}")
    labels = {c: adjudications.get(c, "undecided") for c in unmatched}
    counts = {k: sum(1 for v in labels.values() if v == k) for k in ADJUDICATION_LABELS}
    false_labels = ("stationary_chain", "artifact_or_residual")
    n_false = sum(counts[k] for k in false_labels)
    total_candidates = sum(w["candidates_total"] for w in window_scores)
    return {
        "candidates_total": total_candidates, "unresolved_candidates": len(unmatched), "label_counts": counts,
        "false_tracklets": n_false, "false_tracklets_per_window": n_false / max(1, len(window_scores)),
        "false_fraction_of_all_candidates": n_false / total_candidates if total_candidates else None,
        "undecided": counts["undecided"],
    }


def compare_arms(scores_a: list[dict], scores_b: list[dict]) -> dict:
    """Arm-by-arm recovery on windows where BOTH arms exist; arms are never substituted."""
    by_a = {w["window_id"]: w for w in scores_a}
    by_b = {w["window_id"]: w for w in scores_b}
    shared = sorted(set(by_a) & set(by_b))
    rows = []
    for wid in shared:
        a = {o["key"]: bool(o["recovered_by_candidate"]) for o in by_a[wid]["objects"] if o["eligible"]}
        b = {o["key"]: bool(o["recovered_by_candidate"]) for o in by_b[wid]["objects"] if o["eligible"]}
        for key in sorted(set(a) | set(b)):
            rows.append((wid, key, a.get(key, False), b.get(key, False)))
    return {
        "windows_with_both_arms": len(shared), "windows_only_a": sorted(set(by_a) - set(by_b)),
        "windows_only_b": sorted(set(by_b) - set(by_a)), "eligible_objects": len(rows),
        "recovered_by_both": sum(1 for r in rows if r[2] and r[3]),
        "recovered_only_by_a": sum(1 for r in rows if r[2] and not r[3]),
        "recovered_only_by_b": sum(1 for r in rows if r[3] and not r[2]),
        "recovered_by_neither": sum(1 for r in rows if not r[2] and not r[3]),
        "candidates_a": sum(by_a[w]["candidates_total"] for w in shared),
        "candidates_b": sum(by_b[w]["candidates_total"] for w in shared),
        "unresolved_a": sum(by_a[w]["candidates_unresolved"] for w in shared),
        "unresolved_b": sum(by_b[w]["candidates_unresolved"] for w in shared),
    }
