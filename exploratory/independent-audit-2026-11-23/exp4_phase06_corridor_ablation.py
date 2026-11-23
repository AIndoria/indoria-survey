#!/usr/bin/env python3
"""Experiment 4: Exact Phase-06 Package-0 Multi-Corridor, Margin-Inflation, and Chronology Ablation
on the Sealed Nov 23 Proposal-1 East Physical Family (14,097 modes, 256-grid).

Strictly read-only on all historical files and code. Does NOT touch Candidate A or modify tracked branches.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import indoria.phase06.acceptance_truth as at
import indoria.phase06.mosaic_fixture as mf
from indoria.phase06.corridor_set import (
    SkyOffsetChart,
    _certify_leaf,
    _slot_grid,
    family_geometry_from_prediction,
    plan_split,
)
from indoria.phase06.initial_modes import propagate_initial_modes
from indoria.phase06.null_feasibility_truth import ORIGINAL_MINUTES, TruthCell, generate_truth
from indoria.phase06.physical_ensemble import screen_original
from indoria.phase06.physical_truth import physical_epoch
import indoria.phase06.physical_truth as pt

ROOT = Path("/home/aindoria/Projects/indoria-survey")
PLANS = Path("/home/aindoria/Projects/indoria-survey-plans")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"


def certify_partition(
    geometry, chart: SkyOffsetChart, grids, cell_by_index, owner_of: np.ndarray, prefix: str
) -> dict[str, Any]:
    unique_owners = sorted(int(o) for o in np.unique(owner_of))
    leaf_ids = tuple(f"{prefix}:L{o}" for o in unique_owners)
    leaves = []
    for ordinal, o in enumerate(unique_owners):
        owned = owner_of == o
        leaf = _certify_leaf(
            geometry, owned, owner_of, leaf_ids[ordinal], ordinal, ("ablation",),
            grids, cell_by_index, chart, leaf_ids
        )
        max_diam = None
        if leaf.status == "certified":
            radii = [s["radius_arcsec"] for s in leaf.slots if s["radius_arcsec"] is not None]
            max_diam = round(2.0 * max(radii), 2) if radii else None
        else:
            lbs = [s["minimum_diameter_lower_bound_arcsec"] for s in leaf.slots if s.get("minimum_diameter_lower_bound_arcsec") is not None]
            max_diam = round(max(lbs), 2) if lbs else None
        rect_area = leaf.area_certificate.get("metadata_rectangle_area_deg2")
        leaves.append(
            {
                "leaf_id": leaf.leaf_id,
                "status": leaf.status,
                "reasons": list(leaf.reasons),
                "mode_count": len(leaf.owned_mode_ids),
                "max_diameter_or_lb_arcsec": max_diam,
                "metadata_rectangle_area_deg2": round(float(rect_area), 4) if rect_area is not None else None,
            }
        )
    all_cert = all(lv["status"] == "certified" for lv in leaves)
    tot_rect = sum(lv["metadata_rectangle_area_deg2"] or 0.0 for lv in leaves) if all_cert else None
    return {
        "n_leaves": len(leaves),
        "all_certified": all_cert,
        "total_rectangle_area_deg2": round(tot_rect, 4) if tot_rect is not None else None,
        "leaves": leaves,
    }


def recursive_split_partition(
    geometry, chart: SkyOffsetChart, grids, cell_by_index, *, max_leaves: int, force_first_axis: str | None = None
) -> dict[str, Any]:
    """Deterministically split any over_cap leaf until all certified or leaf count == max_leaves."""
    count = len(geometry.mode_ids)
    # List of index arrays (positions into geometry.mode_ids)
    groups: list[np.ndarray] = [np.arange(count, dtype=int)]
    split_history = []

    def eval_groups(grps: list[np.ndarray]):
        owner = np.zeros(count, dtype=np.int64)
        for gid, idxs in enumerate(grps):
            owner[idxs] = gid
        leaf_ids = tuple(f"{geometry.block_id}:L{gid}" for gid in range(len(grps)))
        certs = []
        for gid, idxs in enumerate(grps):
            owned = owner == gid
            certs.append(
                _certify_leaf(
                    geometry, owned, owner, leaf_ids[gid], gid, ("ablation",),
                    grids, cell_by_index, chart, leaf_ids
                )
            )
        return owner, certs

    step = 0
    while True:
        owner, certs = eval_groups(groups)
        over_indices = [i for i, c in enumerate(certs) if c.status == "over_cap"]
        if not over_indices or len(groups) >= max_leaves:
            break
        # Split the first over_cap leaf
        target_gid = over_indices[0]
        target_pos = groups[target_gid]
        sub_grid = [geometry.grid_indices[p] for p in target_pos]
        if step == 0 and force_first_axis in ("range", "rate"):
            vals = [g[0] if force_first_axis == "range" else g[1] for g in sub_grid]
            cut = (min(vals) + max(vals)) // 2
            low = [i for i, v in enumerate(vals) if v <= cut]
            high = [i for i, v in enumerate(vals) if v > cut]
            axis = force_first_axis
        else:
            plan = plan_split(sub_grid)
            low = plan["lower_positions"]
            high = plan["upper_positions"]
            axis = plan["axis"]
            cut = plan["cut"]
        if not low or not high:
            break
        g_low = target_pos[np.asarray(low, dtype=int)]
        g_high = target_pos[np.asarray(high, dtype=int)]
        split_history.append(
            {"step": step, "split_leaf_ordinal": target_gid, "axis": axis, "cut": int(cut),
             "lower_count": int(len(g_low)), "upper_count": int(len(g_high))}
        )
        groups = groups[:target_gid] + [g_low, g_high] + groups[target_gid + 1 :]
        step += 1

    owner, _ = eval_groups(groups)
    res = certify_partition(geometry, chart, grids, cell_by_index, owner, geometry.block_id)
    res["split_history"] = split_history
    return res


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Part A: Exact 256-grid sealed report audit (zero recomputation, exact Nov 23 evidence)
    rep = json.loads(
        (PLANS / "reports/evidence/phase06/package0-amended-multi-corridor-execution-2026-11-23/execution/report.json").read_text()
    )
    margin_audit = {}
    for dt in ("2026-09-14", "2026-09-16"):
        cs = rep["corridor_evidence"]["corridor_sets"][dt]
        leaf_audits = []
        for lv in cs["leaves"]:
            slot_audits = []
            for sl in lv["slots"]:
                gm = float(sl["grid_discreteness_margin_arcsec"])
                bm = float(sl["boundary_uncertainty_margin_arcsec"])
                mp = float(sl["measurement_padding_arcsec"])
                diam = float(2.0 * sl["radius_arcsec"]) if sl["radius_arcsec"] is not None else float(sl["minimum_diameter_lower_bound_arcsec"])
                margin_diam = 2.0 * (gm + bm + mp)
                slot_audits.append(
                    {
                        "slot_index": sl["slot_index"],
                        "status": sl["status"],
                        "diameter_or_lb_arcsec": round(diam, 2),
                        "grid_margin_arcsec": round(gm, 2),
                        "boundary_margin_arcsec": round(bm, 2),
                        "combined_2x_margins_arcsec": round(margin_diam, 2),
                        "margins_share_of_diameter_pct": round(100.0 * margin_diam / max(diam, 1e-9), 2),
                    }
                )
            leaf_audits.append(
                {
                    "leaf_id": lv["leaf_id"],
                    "status": lv["status"],
                    "mode_count": len(lv["owned_mode_ids"]),
                    "slots": slot_audits,
                }
            )
        margin_audit[dt] = {
            "set_status": cs["status"],
            "leaves": leaf_audits,
        }

    chronology_audit = {
        "frozen_rule": "first_qualifying_night (selects 2026-09-14 by lexicographic tie-break over 2026-09-16 at equal +-1d offset)",
        "selected_date_frozen": rep["stage1_selected_date"],
        "frozen_disposition": rep["status"],
        "frozen_reason": rep["reason"],
        "complete_dates_in_same_run": rep["stage1_coverage"]["complete_dates"],
        "2026-09-16_already_computed_metrics": {
            "status": rep["corridor_evidence"]["corridor_sets"]["2026-09-16"]["status"],
            "mode_count": rep["corridor_evidence"]["corridor_sets"]["2026-09-16"]["retained_mode_count"],
            "max_disk_diameter_arcsec": round(
                rep["corridor_evidence"]["corridor_sets"]["2026-09-16"]["root"]["local_cap_evidence"]["max_disk_diameter_arcsec"], 2
            ),
            "metadata_rectangle_area_deg2": round(
                rep["corridor_evidence"]["corridor_sets"]["2026-09-16"]["root"]["area_certificate"]["metadata_rectangle_area_deg2"], 4
            ),
            "links_found": rep["stage1_coverage"]["searched_dates"]["2026-09-16"]["links"],
            "global_hypotheses_evaluated": rep["stage1_coverage"]["searched_dates"]["2026-09-16"]["global_hypotheses_evaluated"],
            "ibe_requests_used": 1,
        },
        "counterfactual_first_complete_qualified_opportunity": (
            "PASSES Stage-I completeness immediately on 2026-09-16 (100% of 14,097 modes, 2,368.19\" max diameter <= 7,200\" cap, 1/14 IBE requests, 1 qualifying link from 26 hypotheses)"
        ),
    }

    # Part B: Live 256-grid code ablation on the EXACT sealed proposal-1 east physical family!
    print("Rehydrating sealed proposal-1 east inputs and running screen_original (256-grid)...", flush=True)
    OLD = PLANS / "reports/evidence/phase06/package0-full-product-acceptance-2026-11-21"
    OLD_APPROVAL = "7a0b0979b68425cdbb787c17a684519e1edfd21c2ecc2cbef13a3bb0e090be29"
    rec = json.loads((OLD / "SEALED-ACCEPTANCE-INPUT.json").read_text())
    mrec = json.loads((OLD / "SEALED-MEASUREMENT-REALIZATION.json").read_text())
    assets = mf.open_package0_assets()
    params = rec["selection"]["parameters"]
    cell = TruthCell("A01", repr(params["distance_au"]), repr(params["rate_deg_day"]), "east", params["radial_class"])
    truth = generate_truth(cell, assets)
    layout = at.scene_layout("east", assets)
    renderer = pt.SealedStateTruth(truth.state, layout.boresight_ra_dec_deg, at.ACCEPTANCE_ORIGIN_TIME, assets)
    matrix = at.measurement_noise_matrix(at.ACCEPTANCE_AMENDMENT_SHA256, reviewer_approval_sha256=OLD_APPROVAL)
    meas = at.build_original_measurement_realization(
        at.ACCEPTANCE_AMENDMENT_SHA256, rec["truth_state_sha256"],
        renderer.offsets_arcsec(tuple(ORIGINAL_MINUTES)), matrix
    )
    assert meas.table_sha256 == mrec["measurement_table_sha256"], "measurement table digest mismatch"

    # Extract measured (east, north, sigma) for the 4 original members (indices 0, 1, 4, 5)
    origin = layout.boresight_ra_dec_deg
    origin_time = at.ACCEPTANCE_ORIGIN_TIME

    def tangent_chart(ra_rad: float, dec_rad: float) -> tuple[float, float]:
        return mf._offset_from_origin(origin, math.degrees(ra_rad), math.degrees(dec_rad))

    sky_chart = SkyOffsetChart(origin)
    times_min = np.asarray(meas.minutes, dtype=float)
    oe = np.asarray(meas.east_arcsec, dtype=float)
    on = np.asarray(meas.north_arcsec, dtype=float)
    osig = np.full(len(times_min), float(meas.sigma_arcsec), dtype=float)

    original_batch = mf._astrometry_batch(
        origin=origin, origin_time=origin_time, times_min=times_min,
        east_arcsec=oe, north_arcsec=on, sigma_arcsec=osig,
        original_count=4, label="original",
    )
    t_scr = time.monotonic()
    original_ensemble = screen_original(original_batch, assets)
    n_retained = len(original_ensemble.fine.retained)
    print(f"screen_original complete in {time.monotonic() - t_scr:.1f}s: retained={n_retained} (expected 14097)", flush=True)

    # Propagate to 2026-09-14 (day_offset = -1) using exact mosaic_fixture slot times
    local_min = tuple(7.5 + 15.0 * index for index in range(6))
    times_abs_14 = tuple(-1 * 1440.0 + value - 37.5 for value in local_min)
    stage_epochs_14 = tuple(physical_epoch(origin_time, value) for value in times_abs_14)
    t_prop = time.monotonic()
    pred_14 = propagate_initial_modes(
        original_ensemble.fine.retained, original_ensemble.attributable, stage_epochs_14, assets, tangent_chart
    )
    geom_14 = family_geometry_from_prediction(original_ensemble, pred_14, "stage1:2026-09-14")
    cell_by_index = {index: i for i, index in enumerate(geom_14.grid_indices)}
    grids_14 = [_slot_grid(geom_14, slot, cell_by_index) for slot in range(geom_14.slot_count)]
    print(f"Propagated 2026-09-14 ({len(geom_14.mode_ids)} modes) in {time.monotonic() - t_prop:.1f}s. Running split ablations...", flush=True)

    ablations = {
        "A1_frozen_Nmax2_rate_first": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=2),
        "A2_Nmax2_range_first": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=2, force_first_axis="range"),
        "A3_recursive_Nmax3_default_axis": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=3),
        "A4_recursive_Nmax4_Opus_rec": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=4),
        "A5_recursive_Nmax4_range_first": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=4, force_first_axis="range"),
        "A6_recursive_Nmax6_default_axis": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=6),
    }

    out = {
        "experiment": "exp4_phase06_corridor_ablation",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "sealed_retained_modes_256": n_retained,
        "sealed_256_margin_audit": margin_audit,
        "chronology_rule_audit": chronology_audit,
        "live_256_split_ablations_on_2026_09_14": ablations,
    }
    (OUT_DIR / "exp4_phase06_corridor_ablation.json").write_text(json.dumps(out, indent=2))

    print("\n=== EXP 4 SUMMARY ===")
    print(f"Elapsed: {out['elapsed_seconds']}s | retained modes (256-grid): {n_retained}")
    print("\n--- Margin Inflation on 2026-09-14:L1 (Sealed Nov 23 Run) ---")
    for sl in margin_audit["2026-09-14"]["leaves"][1]["slots"]:
        print(f"  slot {sl['slot_index']}: status={sl['status']:9} diam/lb={sl['diameter_or_lb_arcsec']:7.2f}\" "
              f"2*(grid+bnd+pad)={sl['combined_2x_margins_arcsec']:7.2f}\" ({sl['margins_share_of_diameter_pct']:5.1f}%)")
    print("\n--- Live 256-Grid Splitting Ablations on 2026-09-14 (7,200\" local cap) ---")
    for name, res in ablations.items():
        diams = [lv["max_diameter_or_lb_arcsec"] for lv in res["leaves"]]
        statuses = [lv["status"] for lv in res["leaves"]]
        print(f"  {name:34} leaves={res['n_leaves']} all_cert={str(res['all_certified']):5} "
              f"tot_rect_deg2={res['total_rectangle_area_deg2']} statuses={statuses} diams={diams}")


if __name__ == "__main__":
    main()
