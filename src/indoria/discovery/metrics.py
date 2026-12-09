"""Operational, adjudication and arm-comparison metrics for sealed arm payloads and scores."""

from __future__ import annotations

import statistics

from indoria.discovery.adjudication import ADJUDICATION_LABELS  # noqa: E402  (single frozen vocabulary, defined pre-truth)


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


def adjudication_report(window_scores: list[dict], adjudications: dict[str, str], objective: dict | None = None) -> dict:
    """Human/pixel adjudication of the unresolved candidates. REPORTED ONLY: it never removes a
    candidate from the quantitative unresolved-candidate burden used by acceptance gate P2.

    ``adjudications`` maps candidate_id -> label from ADJUDICATION_LABELS. Undecided stays in the
    denominator and is reported separately; nothing is dropped. ``objective`` (window_id -> {candidate_id:
    True/False/None}) is the sealed objective stationary-chain evidence; it is reported beside the labels.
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
    obj = {}
    for w in window_scores:
        obj.update((objective or {}).get(w.get("window_id"), {}))
    flagged_unresolved = sorted(c for c in unmatched if obj.get(c) is True)
    matched = {o["recovered_by_candidate"] for w in window_scores for o in w.get("objects", []) if o.get("recovered_by_candidate")}
    return {
        "candidates_total": total_candidates, "unresolved_candidates": len(unmatched), "label_counts": counts,
        "false_tracklets": n_false, "false_tracklets_per_window": n_false / max(1, len(window_scores)),
        "false_fraction_of_all_candidates": n_false / total_candidates if total_candidates else None,
        "undecided": counts["undecided"],
        "objective_stationary_unresolved": flagged_unresolved,
        "objective_stationary_on_known_object_matched_candidates": sorted(c for c in matched if obj.get(c) is True),
        "human_stationary_on_known_object_matched_candidates": sorted(c for c in matched if adjudications.get(c) == "stationary_chain"),
        "stationary_on_known_object_matched_fail_p2": True,  # revision 7: an association never weakens the hard gate
        "objective_not_evaluable_unresolved": sorted(c for c in unmatched if c in obj and obj[c] is None),
    }


def _interval(k: int, n: int) -> dict:
    from indoria.discovery.acceptance import wilson_lower

    if n == 0:
        return {"recovered": k, "eligible": n, "fraction": None, "wilson95_lower": None, "wilson95_upper": None}
    upper = 1.0 - wilson_lower(n - k, n)
    return {"recovered": k, "eligible": n, "fraction": k / n, "wilson95_lower": wilson_lower(k, n), "wilson95_upper": upper}


STRATUM_NAMES = {0: "|b|<10", 1: "10<=|b|<25", 2: "|b|>=25"}
RATE_BINS = ((0.3, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 20.0), (20.0, 30.0))


def stratified_report(selection: dict, window_scores: list[dict]) -> dict:
    """Per-Galactic-latitude-stratum bright recovery (Wilson 95%) and unresolved burden (Garwood 95% upper / window).
    Reporting only; the aggregate P1/P2 remain the gates."""
    from indoria.discovery.acceptance import garwood_upper

    stratum = {w["window_id"]: w["strata"]["galactic"] for w in selection["windows"] if "strata" in w}
    out = {}
    for g, name in STRATUM_NAMES.items():
        ws = [s for s in window_scores if stratum.get(s["window_id"]) == g]
        rows = [o for s in ws for o in s["objects"] if o["tier"] == "bright" and o["eligible"]]
        k_unres = sum(len(s["unresolved_candidate_ids"]) for s in ws)
        out[name] = {"scored_windows": len(ws), "selected_windows": sum(1 for v in stratum.values() if v == g),
                     "bright": _interval(sum(1 for o in rows if o["recovered_by_candidate"]), len(rows)),
                     "unresolved_candidates": k_unres,
                     "unresolved_garwood95_upper_per_window": (garwood_upper(k_unres) / len(ws)) if ws else None}
    return out


def rate_bin_report(window_scores: list[dict]) -> dict:
    """Bright eligible recovery by sky-motion rate bin (arcsec/min, half-open [lo, hi), last bin closed). Reporting only."""
    out = {}
    rows = [o for s in window_scores for o in s["objects"] if o["tier"] == "bright" and o["eligible"]]
    for i, (lo, hi) in enumerate(RATE_BINS):
        last = i == len(RATE_BINS) - 1
        sel = [o for o in rows if o.get("rate_arcsec_min") is not None and lo <= o["rate_arcsec_min"] and (o["rate_arcsec_min"] <= hi if last else o["rate_arcsec_min"] < hi)]
        out[f"{lo}-{hi}"] = _interval(sum(1 for o in sel if o["recovered_by_candidate"]), len(sel))
    return out


def static_veto_report(selection: dict, payloads: dict) -> dict:
    """Per exposure: static/reference-proxy (``diff_static_dipole``) veto counts for Arm A and Arm B beside the exposure's
    science seeing. The archive difference product carries no reference-image seeing, so the reference PSF is reported
    as unavailable. Pre-truth sealed data only; reporting only."""
    seeing = {r["expid"]: float(r["seeing"]) for w in selection["windows"] for r in w.get("rows", []) if r.get("seeing") not in (None, "")}
    rows = []
    for (wid, arm), p in sorted(payloads.items()):
        if p.get("status", "EXECUTED") != "EXECUTED":
            continue
        for eid, acct in (p.get("accounting") or {}).items():
            rows.append({"window_id": wid, "arm": arm, "exposure_id": eid, "science_seeing_arcsec": seeing.get(eid),
                         "static_veto_count": (acct.get("reasons") or {}).get("diff_static_dipole", 0), "detections": acct.get("detections"),
                         "eligible": acct.get("eligible")})
    return {"rows": rows, "reference_seeing": "unavailable in the archive difference product (no reference-image PSF keyword)",
            "note": "Arm B uses the background-subtracted science image as the reference-brightness proxy; compare its veto counts with Arm A per exposure and seeing"}


def availability_report(payloads: dict) -> dict:
    """Window/arm availability and failure classes, and Arm-B per-exposure product reasons (pre-truth sealed data)."""
    status = {f"{wid}.{arm}": {"status": p.get("status", "EXECUTED"), "failure_class": (p.get("failure") or {}).get("class")}
              for (wid, arm), p in sorted(payloads.items())}
    reasons: dict[str, int] = {}
    for (wid, arm), p in payloads.items():
        if arm == "B" and p.get("status") == "ARM_B_UNAVAILABLE":
            for r in (p.get("unavailable") or {}).get("products", {}).values():
                reasons[r] = reasons.get(r, 0) + 1
    return {"arm_windows": status, "arm_b_unavailable_product_reasons": reasons}


def _paired(rows: list[tuple]) -> dict:
    """rows: (window_id, object_key, recovered_a, recovered_b)."""
    return {"eligible_objects": len(rows),
            "recovered_by_both": sum(1 for r in rows if r[2] and r[3]),
            "recovered_only_by_a": sum(1 for r in rows if r[2] and not r[3]),
            "recovered_only_by_b": sum(1 for r in rows if r[3] and not r[2]),
            "recovered_by_neither": sum(1 for r in rows if not r[2] and not r[3])}


def compare_arms(scores_a: list[dict], scores_b: list[dict]) -> dict:
    """Arm comparison on windows where BOTH arms were scored; arms are never substituted. Reporting only (P1/P2 are
    arm-specific). Eligibility is arm-specific (each arm's own usable exposures), so revision 9 separates:

    * ``paired_shared_eligibility``: objects eligible in BOTH arms; the only population for paired recovery statistics;
    * ``eligible_only_in_a`` / ``eligible_only_in_b``: eligible in one arm; the other arm is not scored on them;
    * ``union_end_to_end_yield``: objects eligible in either arm, where an arm for which an object is ineligible simply
      did not deliver it. This mixes availability with recovery and is NOT a recovery-failure comparison."""
    by_a = {w["window_id"]: w for w in scores_a}
    by_b = {w["window_id"]: w for w in scores_b}
    shared = sorted(set(by_a) & set(by_b))
    both, only_a, only_b, union = [], [], [], []
    for wid in shared:
        a = {o["key"]: bool(o["recovered_by_candidate"]) for o in by_a[wid]["objects"] if o["eligible"]}
        b = {o["key"]: bool(o["recovered_by_candidate"]) for o in by_b[wid]["objects"] if o["eligible"]}
        both += [(wid, k, a[k], b[k]) for k in sorted(set(a) & set(b))]
        only_a += [a[k] for k in sorted(set(a) - set(b))]
        only_b += [b[k] for k in sorted(set(b) - set(a))]
        union += [(wid, k, a.get(k, False), b.get(k, False)) for k in sorted(set(a) | set(b))]
    return {
        "windows_with_both_arms": len(shared), "windows_only_a": sorted(set(by_a) - set(by_b)),
        "windows_only_b": sorted(set(by_b) - set(by_a)),
        "paired_shared_eligibility": _paired(both),
        "eligible_only_in_a": {"eligible_objects": len(only_a), "recovered_by_a": sum(only_a)},
        "eligible_only_in_b": {"eligible_objects": len(only_b), "recovered_by_b": sum(only_b)},
        "union_end_to_end_yield": {**_paired(union), "definition": "union of arm-eligible objects; ineligibility in an arm counts as not "
                                                                   "delivered by it, not as a recovery failure"},
        "candidates_a": sum(by_a[w]["candidates_total"] for w in shared),
        "candidates_b": sum(by_b[w]["candidates_total"] for w in shared),
        "unresolved_a": sum(by_a[w]["candidates_unresolved"] for w in shared),
        "unresolved_b": sum(by_b[w]["candidates_unresolved"] for w in shared),
    }


def p1_evidence_concentration(window_scores: list[dict]) -> dict:
    """Dependence structure of the P1 evidence (the same eligible bright object-window rows P1 counts). Reporting only:
    P1 treats rows as independent; repeated identities and concentration in few windows weaken that."""
    per_window = {w["window_id"]: [o for o in w["objects"] if o["tier"] == "bright" and o["eligible"]] for w in window_scores}
    rows = [o for v in per_window.values() for o in v]
    windows_by_key: dict[str, int] = {}
    for o in rows:
        windows_by_key[o["key"]] = windows_by_key.get(o["key"], 0) + 1
    counts = {w: len(v) for w, v in per_window.items() if v}
    largest = max(counts.values(), default=0)
    return {"eligible_bright_object_windows": len(rows),
            "distinct_bright_identities": len(windows_by_key),
            "distinct_bright_identities_recovered": len({o["key"] for o in rows if o["recovered_by_candidate"]}),
            "identities_contributing_in_more_than_one_window": sum(1 for v in windows_by_key.values() if v > 1),
            "windows_contributing": len(counts), "scored_windows": len(window_scores),
            "largest_single_window_contribution": largest,
            "largest_single_window_fraction": (largest / len(rows)) if rows else None,
            "gate_input": False}
