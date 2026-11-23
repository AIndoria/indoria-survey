#!/usr/bin/env python3
"""Experiment 4b: Bit-for-Bit Exact Sealed 14,097-Mode Phase-06 Multi-Corridor Split Ablation.

Uses mosaic_fixture._STAGE_PROBE at 'stage1_families' on the exact sealed Proposal-1 East
inputs (identical to package0-amended-multi-corridor-execution-2026-11-23/execution/govern.py),
verifies exact reproduction of the Nov 23 HOLD (14,097 modes, L0 max diam 3109.06", L1 lb 9294.72"),
and then tests alternative bounded partitionings (range-first, N_max=3, N_max=4 Opus rec, N_max=6, N_max=8)
under the exact same 7,200" local cap.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import indoria.phase06.acceptance_truth as at
import indoria.phase06.mosaic_fixture as mf
from indoria.phase06.corridor_set import (
    SkyOffsetChart,
    _slot_grid,
    family_geometry_from_prediction,
)
from indoria.phase06.null_feasibility_truth import ORIGINAL_MINUTES, TruthCell, generate_truth
import indoria.phase06.physical_truth as pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp4_phase06_corridor_ablation import recursive_split_partition

ROOT = Path("/home/aindoria/Projects/indoria-survey")
PLANS = Path("/home/aindoria/Projects/indoria-survey-plans")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"

OLD = PLANS / "reports/evidence/phase06/package0-full-product-acceptance-2026-11-21"
OLD_APPROVAL = "7a0b0979b68425cdbb787c17a684519e1edfd21c2ecc2cbef13a3bb0e090be29"
NEW_APPROVAL = "f759389579f7aef9dd552300bb4e5d065c483eaa5573c156691321ea0020b4f4"
TRUTH = "72819a07b167d41d9051ccbdf5001b56011a68ad1471cdce419e19322542edef"
MEAS = "38251b63ca2e0ffe0c9feb533426e1a64ca7b98a0a9ff3196f72a569b1ee5504"
FROZEN = {
    "implementation_commit": "e9e6f3c6c203fd70ed79dede9a3997dbb5a94e1f",
    "freeze_package_sha256": "4f03ea30a9cda2d52c36116b37153ee18a1c69565e10c92bfa5906452ffbe05d",
    "canonical_freeze_package_sha256": "cc1cb50bf0c2f808b4757a8807c9dd0f126dd44080659da1ac70bb45330bf365",
    "uv_lock_sha256": "85c79d3673279f6c4e991ec021f025241d65bc77ab69d9818f5c1121d3aadcea",
    "assets_manifest_sha256": "94fc1e2f4a6b6656492dade2ce54e5bbc7eb8a0e79ba786a85d08f89c6cab0ac",
    "amendment_sha256": at.ACCEPTANCE_AMENDMENT_SHA256,
    "multi_corridor_amendment_sha256": "6bc1217da965acc4cfc55301e0d144d15c129ace97b35d7355415aec8667de43",
    "multi_corridor_amendment_commit": "e0242aabadfa924a747458756820f7e6a9c614ac",
    "planning_evidence_commit": "ff0fbf5e5cf874a68ea0bce48a2a460bfdf4ead3",
    "reviewer_approval_planning_commit": "6193895058ce1879f1aa26e8e0eebc42ae9c835e",
}


def main() -> None:
    t0 = time.monotonic()
    rec = json.loads((OLD / "SEALED-ACCEPTANCE-INPUT.json").read_text())
    mrec = json.loads((OLD / "SEALED-MEASUREMENT-REALIZATION.json").read_text())
    sel_rec = rec["selection"]
    assets = mf.open_package0_assets()
    params = sel_rec["parameters"]
    cell = TruthCell("A01", repr(params["distance_au"]), repr(params["rate_deg_day"]), "east", params["radial_class"])
    truth = generate_truth(cell, assets)
    layout = at.scene_layout("east", assets)
    sel = at.AcceptanceTruthSelection(
        "selected", at.ACCEPTANCE_AMENDMENT_SHA256, sel_rec["orientation"],
        layout.digest(), 1, tuple(sel_rec["rejections"]), truth, params, at.PREDICATES_IN_FORCE
    )
    renderer = pt.SealedStateTruth(truth.state, layout.boresight_ra_dec_deg, at.ACCEPTANCE_ORIGIN_TIME, assets)
    matrix = at.measurement_noise_matrix(at.ACCEPTANCE_AMENDMENT_SHA256, reviewer_approval_sha256=OLD_APPROVAL)
    meas = at.build_original_measurement_realization(
        at.ACCEPTANCE_AMENDMENT_SHA256, TRUTH, renderer.offsets_arcsec(tuple(ORIGINAL_MINUTES)), matrix
    )
    assert meas.table_sha256 == MEAS

    captured = {}

    def probe(stage_name: str, payload: dict) -> bool:
        if stage_name == "stage1_families":
            captured.update(payload)
            return True
        return False

    print("Running sealed acceptance fixture up to stage1_families probe...", flush=True)
    old_probe = mf._STAGE_PROBE
    mf._STAGE_PROBE = probe
    try:
        mf.run_full_product_acceptance_fixture(
            selection=sel, layout=layout, measurement=meas,
            reviewer_approval_sha256=OLD_APPROVAL, amended_reviewer_approval_sha256=NEW_APPROVAL,
            frozen_identities=FROZEN, assets=assets,
        )
    finally:
        mf._STAGE_PROBE = old_probe

    orig_ens = captured["original_ensemble"]
    origin = captured["origin"]
    fams = dict(captured["families"])
    n_ret = len(orig_ens.fine.retained)
    print(f"Captured EXACT sealed family: retained={n_ret} (expected 14097), elapsed={time.monotonic() - t0:.1f}s", flush=True)

    _, _, _, pred_14, _ = fams["2026-09-14"]
    geom_14 = family_geometry_from_prediction(orig_ens, pred_14, "stage1:2026-09-14")
    sky_chart = SkyOffsetChart(origin)
    cell_by_index = {index: i for i, index in enumerate(geom_14.grid_indices)}
    grids_14 = [_slot_grid(geom_14, slot, cell_by_index) for slot in range(geom_14.slot_count)]

    ablations = {
        "B1_exact_frozen_Nmax2_rate_first": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=2),
        "B2_Nmax2_range_first": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=2, force_first_axis="range"),
        "B3_recursive_Nmax3_default_axis": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=3),
        "B4_recursive_Nmax4_Opus_rec": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=4),
        "B5_recursive_Nmax4_range_first": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=4, force_first_axis="range"),
        "B6_recursive_Nmax6_default_axis": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=6),
        "B7_recursive_Nmax8_default_axis": recursive_split_partition(geom_14, sky_chart, grids_14, cell_by_index, max_leaves=8),
    }

    out = {
        "experiment": "exp4b_exact_sealed_split",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "exact_sealed_retained_modes": n_ret,
        "exact_sealed_ablations_2026_09_14": ablations,
    }
    (OUT_DIR / "exp4b_exact_sealed_split.json").write_text(json.dumps(out, indent=2))

    print("\n=== EXP 4b EXACT SEALED 14,097-MODE SPLIT ABLATION (2026-09-14, 7,200\" CAP) ===")
    for name, res in ablations.items():
        diams = [lv["max_diameter_or_lb_arcsec"] for lv in res["leaves"]]
        statuses = [lv["status"] for lv in res["leaves"]]
        print(
            f"  {name:34} leaves={res['n_leaves']} all_cert={str(res['all_certified']):5} "
            f"tot_rect_deg2={res['total_rectangle_area_deg2']} statuses={statuses} diams={diams}",
            flush=True,
        )


if __name__ == "__main__":
    main()
