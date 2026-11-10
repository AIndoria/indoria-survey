"""Outcome-independent deterministic curation helpers."""

from __future__ import annotations

import hashlib
import json
import math

STRATA = ("bright_clean", "slow", "fast", "faint", "crowded", "incomplete")
PHASE03_PRIORITY = ("slow", "fast", "faint", "crowded", "incomplete", "bright_clean")


def numeric_asteroids(rows: list[dict], limit: int = 20) -> list[dict]:
    selected = []
    for row in rows:
        number = row.get("number")
        if isinstance(number, int) and not isinstance(number, bool) and number > 0:
            selected.append(row)
    return sorted(selected, key=lambda r: r["number"])[:limit]


def neutral_case_id(product_identities: list[str]) -> str:
    payload = json.dumps(
        {"phase": "phase-03", "products": product_identities}, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def assign_strata(case: dict) -> tuple[str, ...]:
    magnitude = case.get("predicted_v")
    if type(magnitude) not in (int, float) or not math.isfinite(magnitude) or magnitude > 21.5:
        # The PlanDoc excludes missing and too-faint predictions from every
        # stratification category, including speed and crowding categories.
        return ()
    tags = []
    speed = case.get("speed_arcsec_min")
    if type(speed) in (int, float) and math.isfinite(speed) and speed < 0.6:
        tags.append("slow")
    if type(speed) in (int, float) and math.isfinite(speed) and speed >= 10:
        tags.append("fast")
    if 19 <= magnitude <= 21.5:
        tags.append("faint")
    if case.get("crowded"):
        tags.append("crowded")
    usable = case.get("usable_frames")
    missed = case.get("missed_frames", 0)
    geometric = case.get("geometric_frames", usable)
    if usable in (4, 5) or (missed in (1, 2) and geometric >= 4):
        tags.append("incomplete")
    if magnitude <= 18.5 and not case.get("crowded"):
        tags.append("bright_clean")
    return tuple(tags)


def ordered_phase03_windows(
    rows: list[dict],
    *,
    excluded_windows: set[tuple[tuple, ...]] = frozenset(),
    max_groups: int = 24,
    windows_per_group: int = 3,
) -> list[list[dict]]:
    """Apply the frozen metadata-only group and window bounds, without image outcomes."""
    from collections import defaultdict

    from indoria.archive.observation_sets import _night, iter_ordered_windows, observation_identity

    groups = defaultdict(list)
    for row in rows:
        key = (
            int(row["field"]),
            int(row["ccdid"]),
            int(row["qid"]),
            row["filtercode"],
            _night(row),
        )
        groups[key].append(row)
    group_keys = sorted(groups, key=lambda k: (min(float(r["obsjd"]) for r in groups[k]), k))[
        :max_groups
    ]
    result = []
    for key in group_keys:
        # Invoke the accepted deterministic subsequence enumerator per exact group so
        # the bounded first-three policy never traverses irrelevant groups.
        included = 0
        for window in iter_ordered_windows(groups[key]):
            identity = tuple(observation_identity(row) for row in window)
            if identity in excluded_windows:
                continue
            result.append(window)
            included += 1
            if included >= windows_per_group:
                break
    return result


def select_stratified(cases: list[dict], *, target_cases: int = 12) -> dict:
    """Select by the frozen labels/order only; callers provide already truth-curated cases."""
    selected = []
    counts = {s: 0 for s in PHASE03_PRIORITY}
    objects = {}
    windows = set()
    ordered = sorted(cases, key=lambda c: (c["window_start_utc"], int(c["object_number"])))
    primary = {
        id(case): next((stratum for stratum in PHASE03_PRIORITY if stratum in case["strata"]), None)
        for case in ordered
    }
    selected_identities = set()
    for stratum in PHASE03_PRIORITY:
        for case in ordered:
            if (
                primary[id(case)] != stratum
                or counts[stratum] >= 2
                or id(case) in selected_identities
            ):
                continue
            if case["window_id"] in windows or objects.get(case["object_number"], 0) >= 2:
                continue
            selected.append(case)
            selected_identities.add(id(case))
            counts[stratum] += 1
            windows.add(case["window_id"])
            objects[case["object_number"]] = objects.get(case["object_number"], 0) + 1
            if len(selected) >= target_cases:
                return {"cases": selected, "stratum_counts": counts}
    return {"cases": selected, "stratum_counts": counts}


def select_object_aware_cases(
    cases: list[dict],
    *,
    target_cases: int = 12,
    minimum_cases: int = 8,
    minimum_objects: int = 6,
    minimum_windows: int = 6,
    minimum_nights: int = 4,
    minimum_strata: int = 3,
    minimum_bright_clean: int = 2,
    max_cases_per_object: int = 2,
    max_cases_per_window: int = 1,
    max_cases_per_night: int = 3,
) -> dict:
    """Apply the frozen object-aware strata and independence quotas without backtracking."""
    priority = PHASE03_PRIORITY
    forbidden_outcome_fields = {
        "detection",
        "detections",
        "candidate",
        "candidates",
        "tracklet",
        "tracklets",
        "recovered",
        "recovery",
        "score",
        "scoring",
        "output",
        "outputs",
        "matched",
        "matches",
        "extraction",
        "linking",
    }

    def reject_outcomes(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).casefold() in forbidden_outcome_fields:
                    raise ValueError("object-aware selection cannot consume detector outcomes")
                reject_outcomes(child)
        elif isinstance(value, list):
            for child in value:
                reject_outcomes(child)

    for case in cases:
        reject_outcomes(case)

    def row_key(case: dict) -> tuple:
        product_tuple = tuple(tuple(str(value) for value in row) for row in case["product_tuple"])
        return (case["window_start_utc"], case["pool_hash_rank"], product_tuple)

    ordered = sorted(cases, key=row_key)
    primary = {
        id(case): next((tag for tag in priority if tag in case.get("strata", [])), None)
        for case in ordered
    }
    selected: list[dict] = []
    selection_reasons = {}
    stratum_counts = {tag: 0 for tag in priority}
    object_counts: dict[int, int] = {}
    object_nights: dict[int, set[str]] = {}
    nights: dict[str, int] = {}
    physical_windows = set()
    selected_exposures: set[tuple] = set()
    exact_groups = set()

    def independence_reason(case: dict) -> str | None:
        number = int(case["object_number"])
        night = str(case["utc_night"])
        physical_window = str(case["physical_window_id"])
        group = tuple(case["detector_filter_night_group"])
        exposure_tuple = {tuple(value) for value in case["exposure_identities"]}
        if object_counts.get(number, 0) >= max_cases_per_object:
            return "object_case_cap"
        if number in object_nights and night in object_nights[number]:
            return "repeated_object_must_use_different_utc_night"
        if physical_window in physical_windows:
            return "physical_window_case_cap"
        if nights.get(night, 0) >= max_cases_per_night:
            return "utc_night_case_cap"
        if group in exact_groups:
            return "detector_filter_night_case_cap"
        if exposure_tuple.intersection(selected_exposures):
            return "overlapping_exposure_identity"
        if max_cases_per_window != 1 and physical_window in physical_windows:
            return "physical_window_case_cap"
        return None

    def add_case(case: dict, stratum: str) -> None:
        selected.append(case)
        stratum_counts[stratum] += 1
        number = int(case["object_number"])
        night = str(case["utc_night"])
        object_counts[number] = object_counts.get(number, 0) + 1
        object_nights.setdefault(number, set()).add(night)
        nights[night] = nights.get(night, 0) + 1
        physical_windows.add(str(case["physical_window_id"]))
        selected_exposures.update(tuple(value) for value in case["exposure_identities"])
        exact_groups.add(tuple(case["detector_filter_night_group"]))
        selection_reasons[id(case)] = "selected"

    # First pass: at most two cases per primary stratum in priority order.
    for tag in priority:
        for case in ordered:
            if primary[id(case)] != tag:
                continue
            if len(selected) >= target_cases or stratum_counts[tag] >= 2:
                continue
            reason = independence_reason(case)
            if reason:
                selection_reasons[id(case)] = reason
                continue
            add_case(case, tag)

    # Second pass: round-robin strata, at most three primary cases per stratum.
    while len(selected) < target_cases:
        progressed = False
        for tag in priority:
            if len(selected) >= target_cases:
                break
            if stratum_counts[tag] >= 3:
                continue
            while stratum_counts[tag] < 3:
                case = next(
                    (
                        item
                        for item in ordered
                        if primary[id(item)] == tag and id(item) not in selection_reasons
                    ),
                    None,
                )
                if case is None:
                    break
                reason = independence_reason(case)
                if reason:
                    selection_reasons[id(case)] = reason
                    continue
                add_case(case, tag)
                progressed = True
                break
        if not progressed:
            break

    unique_objects = {int(case["object_number"]) for case in selected}
    unique_windows = {str(case["physical_window_id"]) for case in selected}
    unique_nights = {str(case["utc_night"]) for case in selected}
    populated_strata = {primary[id(case)] for case in selected}
    bright_count = sum("bright_clean" in case.get("strata", []) for case in selected)
    minimums_met = (
        len(selected) >= minimum_cases
        and len(unique_objects) >= minimum_objects
        and len(unique_windows) >= minimum_windows
        and len(unique_nights) >= minimum_nights
        and len(populated_strata) >= minimum_strata
        and bright_count >= minimum_bright_clean
    )
    for case in ordered:
        if id(case) not in selection_reasons:
            selection_reasons[id(case)] = "quota_not_filled"
    reasons = [
        {
            "case_id": case["case_id"],
            "object_number": int(case["object_number"]),
            "window_id": case["window_id"],
            "reason": selection_reasons[id(case)],
        }
        for case in ordered
    ]
    return {
        "cases": selected,
        "primary_stratum_counts": stratum_counts,
        "populated_primary_strata": sorted(populated_strata),
        "unique_objects": len(unique_objects),
        "unique_windows": len(unique_windows),
        "unique_utc_nights": len(unique_nights),
        "bright_clean_cases": bright_count,
        "minimums_met": minimums_met,
        "quota_reasons": reasons,
    }
