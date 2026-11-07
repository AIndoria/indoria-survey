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
    if case.get("usable_frames") in (4, 5) or case.get("missed_frames", 0) > 0:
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
