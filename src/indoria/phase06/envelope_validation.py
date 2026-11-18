"""Validation of the prediction-envelope semantics (feeds ``complete_approved_path``).

Each required semantic is reported ``implemented`` (the code path exists and ran) and
``validated`` (its synthetic and population checks passed). Nothing is hard-coded true: a failing
check leaves ``validated`` false and the aggregate flag false.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from indoria.phase06 import envelope as env

HOUR = 3600.0


def _rect(ra_deg: float, dec_deg: float, half_deg: float) -> env.BlockEnvelope:
    rectangle, _ = env.bound_caps(
        np.radians([ra_deg]), np.radians([dec_deg]), np.radians([half_deg])
    )
    return env.BlockEnvelope("certified", rectangle, sample_count=1)


def synthetic_semantic_checks() -> dict[str, dict]:
    """Checks that need no propagation: geometry, unions, grid margin, comparisons."""
    results: dict[str, dict] = {}

    wrapped, reason = env.bound_caps(
        np.radians([359.9, 0.1]), np.radians([10.0, 10.0]), np.radians([0.05, 0.05])
    )
    pole, pole_reason = env.bound_caps(np.zeros(1), np.radians([89.99]), np.radians([0.05]))
    span, _span_reason = env.bound_caps(
        np.radians([0.0, 120.0, 240.0]), np.zeros(3), np.radians([0.1] * 3)
    )
    wide = _rect(10.0, 5.0, 1.5)
    wide_block = env.BlockEnvelope(
        "unavailable"
        if wide.rectangle.sky_width_rad > env.MAXIMUM_ENVELOPE_WIDTH_RAD
        else "certified",
        wide.rectangle,
    )
    results["outward_wrap_safe_bounding_and_per_mode_union"] = {
        "wrap_width_degrees": None if wrapped is None else math.degrees(wrapped.ra_width_rad),
        "wrap_ok": wrapped is not None
        and math.degrees(wrapped.ra_width_rad) < 0.5
        and reason is None,
        "pole_uncertifiable": pole is None and pole_reason == "envelope_cap_reaches_pole",
        "half_circle_span_uncertifiable": span is None,
        "over_2_degrees_unavailable": wide_block.status == "unavailable",
    }
    first, second = _rect(10.0, 5.0, 0.1), _rect(10.2, 5.1, 0.1)
    union = env.union_modes([first, second])
    results["outward_wrap_safe_bounding_and_per_mode_union"]["union_outward"] = bool(
        union.status == "certified"
        and union.area_sr >= max(first.area_sr, second.area_sr)
        and union.rectangle.dec_min_rad <= first.rectangle.dec_min_rad
        and union.rectangle.dec_max_rad >= second.rectangle.dec_max_rad
    )

    margin = env.grid_discreteness_margin(np.asarray([1e-5, 2e-5, 6e-5]))
    flagged = env.grid_discreteness_margin(np.asarray([1e-5]), 1, 0)
    inside = env.coarse_fine_comparison(1.0, 1.09)["status"] == "resolved"
    outside = env.coarse_fine_comparison(1.0, 1.2)["status"] == "unresolved"
    mismatch = env.coarse_fine_comparison(0.0, 1.0)["status"] == "unresolved"
    results["grid_discreteness_and_coarse_fine_comparison"] = {
        "margin_at_least_largest_difference": margin.margin_rad >= 6e-5,
        "boundary_unresolved_flagged": flagged.boundary_uncertainty_unresolved,
        "empty_grid_infinite_margin": env.grid_discreteness_margin(np.asarray([])).margin_rad
        == math.inf,
        "ten_percent_rule": inside and outside and mismatch,
    }

    base = [_rect(10.0, 5.0, 0.5)] * 3
    narrowed = env.compare_original_to_stage2(base, [base[0], _rect(10.0, 5.0, 0.4), base[2]])
    equal = env.compare_original_to_stage2(base, base)
    larger = env.compare_original_to_stage2(
        base, [base[0], _rect(10.0, 5.0, 0.4), _rect(10.0, 5.0, 0.6)]
    )
    unresolved = env.compare_original_to_stage2(
        base, [base[0], env.BlockEnvelope("insufficient", None), _rect(10.0, 5.0, 0.4)]
    )
    results["original_versus_stage2_comparison"] = {
        "strict_narrowing_detected": narrowed.narrowed,
        "equal_not_narrowed": not equal.narrowed,
        "larger_block_rejected": not larger.narrowed and not larger.not_larger_everywhere,
        "non_certified_unresolved": not unresolved.narrowed
        and unresolved.unresolved_blocks == (1,),
    }
    for item in results.values():
        item["passed"] = all(value for key, value in item.items() if isinstance(value, bool))
    return results


def _rectangle_contains(outer: env.Rectangle, inner: env.Rectangle) -> bool:
    """Wrap-safe containment of one outward rectangle in another (declination and RA)."""
    shift = float(env._wrap(inner.ra_reference_rad - outer.ra_reference_rad))
    tolerance = 1e-15
    return bool(
        outer.dec_min_rad <= inner.dec_min_rad + tolerance
        and outer.dec_max_rad >= inner.dec_max_rad - tolerance
        and outer.ra_offset_min_rad <= inner.ra_offset_min_rad + shift + tolerance
        and outer.ra_offset_max_rad >= inner.ra_offset_max_rad + shift - tolerance
    )


def population_checks(works: list, gm: np.ndarray, blocks: list[tuple[int, int]]) -> dict:
    """Checks on a population of mode envelopes (measured modes)."""
    per_block_unions = []
    mode_blocks: list[list[env.BlockEnvelope]] = []
    for work in works:
        mode_blocks.append([env.mode_block_envelope(work, gm, HOUR, a, b) for a, b in blocks])
    containment = True
    area_monotone = True
    rectangle_unions = 0  # unions that carry a rectangle (certified or unavailable)
    statuses: dict[str, int] = {}
    for block_index in range(len(blocks)):
        members = [mode_blocks[m][block_index] for m in range(len(works))]
        union = env.union_modes(members)
        per_block_unions.append(union)
        statuses[union.status] = statuses.get(union.status, 0) + 1
        if union.rectangle is not None:
            rectangle_unions += 1
            for member in members:
                containment &= (
                    member.rectangle is not None
                    and _rectangle_contains(union.rectangle, member.rectangle)
                    and union.area_sr >= member.area_sr
                )
                area_monotone &= member.area_sr <= union.area_sr
    sigma_ok = all(
        sample.outward_scale >= 1.0
        and 0.0 <= sample.sigma_point_edge_occupancy <= 1.0
        and sample.sigma_point_failed_count == 0
        for work in works
        for sample in work.samples
    )
    return {
        "modes": len(works),
        "blocks": len(blocks),
        "union_status_counts": statuses,
        "unions_with_rectangle": rectangle_unions,
        "unions_contain_members": bool(containment),
        "union_area_monotone": bool(area_monotone),
        "sigma_outward_scale_edge_occupancy_recorded": bool(sigma_ok),
        "mode_blocks": mode_blocks,
        "unions": per_block_unions,
    }


def fine_sample_containment(mode_work, fine_work, gm: np.ndarray, hourly_offsets: int) -> dict:
    """Every fine (sub-hourly) sample cap must lie inside the certified hourly cap."""
    parts = env.block_caps(mode_work, gm, HOUR, 0, len(mode_work.samples) - 1)
    if parts["reasons"]:
        return {"checked": 0, "contained": False, "reasons": parts["reasons"]}
    worst = 0.0
    contained = True
    for index, fine in enumerate(fine_work.samples):
        position = (index - (len(fine_work.samples) // 2)) / 6.0
        nearest = min(max(round(position) + hourly_offsets, 0), len(mode_work.samples) - 1)
        separation = env.angular_separation(
            fine.center_ra_rad,
            fine.center_dec_rad,
            float(parts["ra"][nearest]),
            float(parts["dec"][nearest]),
        )
        eigen = float(np.linalg.eigvalsh(fine.covariance_east_north_rad2)[-1])
        needed = separation + 3.0 * math.sqrt(max(eigen, 0.0))
        cap = float(parts["caps"][nearest])
        contained &= needed <= cap
        worst = max(worst, needed / cap)
    return {"checked": len(fine_work.samples), "contained": bool(contained), "worst_ratio": worst}


def uncertifiable_cases(work, gm: np.ndarray) -> dict:
    """Close-body, missing-data and non-finite blocks must be insufficient, never guessed."""
    last = len(work.samples) - 1
    close = dataclasses.replace(
        work.samples[1], trajectory_body_distance_km=np.full((13, 10), 10.0)
    )
    close_work = dataclasses.replace(work, samples=(work.samples[0], close, *work.samples[2:]))
    missing = dataclasses.replace(work.samples[1], trajectory_body_distance_km=None)
    missing_work = dataclasses.replace(work, samples=(work.samples[0], missing, *work.samples[2:]))
    nan_sample = dataclasses.replace(
        work.samples[1], covariance_east_north_rad2=np.full((2, 2), np.nan)
    )
    nan_work = dataclasses.replace(work, samples=(work.samples[0], nan_sample, *work.samples[2:]))
    return {
        "close_body_insufficient": env.mode_block_envelope(close_work, gm, HOUR, 0, last).status
        == "insufficient",
        "missing_data_insufficient": env.mode_block_envelope(missing_work, gm, HOUR, 0, last).status
        == "insufficient",
        "nonfinite_insufficient": env.mode_block_envelope(nan_work, gm, HOUR, 0, last).status
        == "insufficient",
    }


def certifiable_mode_flags(population: dict) -> list[bool]:
    """A mode is certifiable when none of its blocks is insufficient."""
    return [
        all(block.status != "insufficient" for block in blocks)
        for blocks in population["mode_blocks"]
    ]


def assemble_semantics(
    synthetic: dict,
    population: dict,
    containment: list[dict],
    cases: dict,
    certifiable_population: dict | None = None,
) -> dict:
    """Combine check results into per-semantic implemented/validated flags."""
    between = bool(
        containment
        and all(item["contained"] and item["checked"] > 0 for item in containment)
        and all(cases.values())
    )
    wrap = synthetic["outward_wrap_safe_bounding_and_per_mode_union"]["passed"]
    grid = synthetic["grid_discreteness_and_coarse_fine_comparison"]["passed"]
    compare = synthetic["original_versus_stage2_comparison"]["passed"]
    # Union geometry is validated on the certifiable modes (an uncertifiable member keeps the
    # union insufficient, which the full-population statuses and the uncertifiable cases show).
    cross_source = certifiable_population if certifiable_population is not None else population
    cross = bool(
        cross_source["modes"] > 0
        and cross_source["unions_with_rectangle"] > 0
        and cross_source["unions_contain_members"]
        and cross_source["union_area_monotone"]
    )
    sigma = bool(population["sigma_outward_scale_edge_occupancy_recorded"])
    return {
        "certified_between_sample_containment": {"implemented": True, "validated": between},
        "grid_discreteness_and_coarse_fine_comparison": {
            "implemented": True,
            "validated": bool(grid),
        },
        "outward_wrap_safe_bounding_and_per_mode_union": {
            "implemented": True,
            "validated": bool(wrap),
        },
        "cross_mode_union": {"implemented": True, "validated": cross},
        "original_versus_stage2_comparison": {"implemented": True, "validated": bool(compare)},
        "nonlinear_sigma_containment_and_edge_occupancy": {"implemented": True, "validated": sigma},
    }


NAMED_CLOSE_HIGH_CURVATURE_REGIME = "near_0p0102_au_extreme_rate"


def supported_close_high_curvature_rows(rows: list[dict], close_regimes: tuple[str, ...]) -> list:
    """Envelope rows that may satisfy the "supported close/high-curvature mode" requirement.

    A row counts only when its source Stage-I fit status is ``supported`` and it is not a
    cost-measurement-only mode. Excluded finite-covariance modes are retained for cost
    measurement elsewhere but never count here.
    """
    return [
        row
        for row in rows
        if row.get("regime") in close_regimes
        and row.get("mode_fit_status") == "supported"
        and row.get("cost_measurement_mode_unsupported") is False
    ]


def completeness_checklist(
    *,
    semantics: dict,
    measured_mode_count: int,
    required_mode_count: int,
    scaling_population_complete: bool,
    close_rows: list[dict],
    fixture: dict,
) -> tuple[list[dict], bool]:
    """Structured completeness conditions, each with evidence; the flag is their conjunction."""
    items: list[dict] = []

    def add(condition: str, satisfied: bool, evidence) -> None:
        items.append({"condition": condition, "satisfied": bool(satisfied), "evidence": evidence})

    for name, item in semantics.items():
        add(
            f"semantic_implemented:{name}",
            bool(item.get("implemented")),
            {"implemented": bool(item.get("implemented"))},
        )
        add(
            f"semantic_validated:{name}",
            bool(item.get("validated")),
            {"validated": bool(item.get("validated"))},
        )
    add(
        "representative_mode_population",
        measured_mode_count >= required_mode_count,
        {"measured": measured_mode_count, "required": required_mode_count},
    )
    add("scaling_population_complete", scaling_population_complete, None)
    add(
        "supported_close_high_curvature_mode_present",
        len(close_rows) >= 1,
        {"ordinals": [row.get("ordinal") for row in close_rows], "count": len(close_rows)},
    )
    add(
        "close_mode_stage1_supported_full_rank_finite_covariance",
        bool(fixture.get("stage1_supported_full_rank_finite_covariance")),
        fixture.get("stage1_evidence"),
    )
    add(
        "close_mode_production_envelope_path_exercised",
        bool(fixture.get("production_path_exercised")),
        fixture.get("path_evidence"),
    )
    add(
        "close_mode_between_sample_containment_checked",
        bool(fixture.get("between_sample_checked") and fixture.get("between_sample_contained")),
        fixture.get("between_sample_evidence"),
    )
    add(
        "close_mode_qualifies_objectively",
        bool(fixture.get("qualifies")),
        fixture.get("qualification_evidence"),
    )
    return items, all(item["satisfied"] for item in items)
