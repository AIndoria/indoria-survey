"""Engineering harness for end-to-end multi-corridor runs (never the sealed acceptance family).

The real sequential core runs on the retired historical diagnostic scene under an
``ENGINEERING-NONACCEPTANCE:`` family identity. The corridor-cap constants are lowered *for the
engineering run only* (module attributes restored by the caller's ``monkeypatch``) so the real
certifier, not a stand-in, performs the one split. The cap is derived from the engineering
geometry at run time by the real certification: no value is read from, tuned on, or tested
against the sealed acceptance family.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from indoria.phase06 import corridor_set as cs_mod
from indoria.phase06 import mosaic_fixture as mf
from indoria.phase06 import physical_ensemble as pe_mod
from indoria.phase06.corridor_set import (
    SkyOffsetChart,
    build_corridor_set,
    engineering_identity,
    family_geometry_from_prediction,
)

ENGINEERING_NAME = "historical-diagnostic-two-leaf-integration"


def engineering_scene(assets, name: str = ENGINEERING_NAME):
    """The retired diagnostic scene with an unmistakably non-acceptance corridor identity."""
    scene = mf._historical_diagnostic_scene(assets)
    context = mf.CorridorContext(engineering_identity(name), None)
    assert context.identity.label.startswith("ENGINEERING-NONACCEPTANCE:")
    assert not context.identity.is_sealed_acceptance_family()
    return dataclasses.replace(scene, corridor_context=context)


def split_cap_window(geometry, chart, identity) -> tuple[float, float] | None:
    """(smallest cap with both children certified, root diameter) by real certification."""
    saved = cs_mod.CORRIDOR_DISK_CAP_ARCSEC
    try:
        cs_mod.CORRIDOR_DISK_CAP_ARCSEC = 1.0e9
        root = build_corridor_set(geometry, chart, identity=identity)
        root_diameter = max(
            2.0 * slot["radius_arcsec"]
            for slot in root.leaves[0].slots
            if slot["radius_arcsec"] is not None
        )

        def both_certified(cap: float) -> bool:
            cs_mod.CORRIDOR_DISK_CAP_ARCSEC = cap
            built = build_corridor_set(geometry, chart, identity=identity)
            return len(built.leaves) == 2 and all(leaf.certified for leaf in built.leaves)

        low, high = 0.0, root_diameter * (1.0 - 1.0e-9)
        if not both_certified(high):
            return None
        for _ in range(14):
            middle = 0.5 * (low + high)
            if both_certified(middle):
                high = middle
            else:
                low = middle
        return high, root_diameter
    finally:
        cs_mod.CORRIDOR_DISK_CAP_ARCSEC = saved


class EngineeringHook:
    """Diagnostic hook: derives the engineering caps from the engineering geometry at run time.

    ``stage1``: ``"both_children"`` (cap between the smallest cap certifying both children and the
    root diameter) or ``"lower_child_only"`` (cap below the larger child: one certified leaf, one
    unavailable leaf). ``stage2``: force the Stage-II prediction through the corridor-set route.
    """

    def __init__(self, *, stage1: str, stage2: bool) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.events: list[str] = []
        self.windows: dict[str, Any] = {}
        self.true_cap = cs_mod.CORRIDOR_DISK_CAP_ARCSEC

    def __call__(self, name: str, payload: dict[str, Any]) -> bool:
        self.events.append(name)
        if name == "stage1_families":
            date, family = payload["families"][0]
            geometry = family_geometry_from_prediction(
                payload["original_ensemble"], family[3], f"engineering:{date}"
            )
            window = split_cap_window(
                geometry,
                SkyOffsetChart(payload["origin"]),
                engineering_identity(ENGINEERING_NAME),
            )
            self.windows["stage1"] = window
            if window is not None:
                cap_min, root = window
                cs_mod.CORRIDOR_DISK_CAP_ARCSEC = (
                    0.5 * (cap_min + root) if self.stage1 == "both_children" else 0.9 * cap_min
                )
            self.windows["stage1_cap_arcsec"] = cs_mod.CORRIDOR_DISK_CAP_ARCSEC
        elif name == "stage2_narrowing_before_set":
            # The lowered cap only forces the engineering split of the Stage-II family; the
            # "before" family is certified under the true cap so the comparison is resolvable.
            cs_mod.CORRIDOR_DISK_CAP_ARCSEC = self.true_cap
        elif name == "stage2_before_seal" and self.stage2:
            pe_mod.CORRIDOR_LIMIT_ARCSEC = 1.0
        elif name == "stage2_corridor_geometry":
            window = split_cap_window(payload["geometry"], payload["chart"], payload["identity"])
            self.windows["stage2"] = window
            if window is not None:
                cs_mod.CORRIDOR_DISK_CAP_ARCSEC = 0.5 * (window[0] + window[1])
            self.windows["stage2_cap_arcsec"] = cs_mod.CORRIDOR_DISK_CAP_ARCSEC
        return False


def run_engineering(
    assets,
    monkeypatch,
    *,
    stage1: str,
    stage2: bool,
    name: str = ENGINEERING_NAME,
    force_permutation_effective: bool = False,
):
    """One complete engineering execution; typed HOLDs are returned as records, never raised."""
    monkeypatch.setattr(cs_mod, "CORRIDOR_DISK_CAP_ARCSEC", cs_mod.CORRIDOR_DISK_CAP_ARCSEC)
    monkeypatch.setattr(pe_mod, "CORRIDOR_LIMIT_ARCSEC", pe_mod.CORRIDOR_LIMIT_ARCSEC)
    if force_permutation_effective:
        # Engineering-only: the universal per-mode effectiveness predicate is unit-tested on its
        # own; physical families are structurally ineffective, so this forces the replay loop
        # (whole-set permuted search, screen, selection) to run end to end. Never an acceptance rule.
        from indoria.phase06 import geometry as geometry_module

        monkeypatch.setattr(geometry_module, "ensemble_permutation_effective", lambda *a, **k: True)
    hook = EngineeringHook(stage1=stage1, stage2=stage2)
    monkeypatch.setattr(mf, "_STAGE_PROBE", hook)
    scene = engineering_scene(assets, name)
    try:
        report = mf._run_full_sequential_feasibility(assets, scene)
    except mf.PhysicalRefitHold as hold:
        report = {"status": "HOLD", "reason": hold.reason, **hold.evidence}
    return report, hook


def write_receipt(label: str, report: dict[str, Any], hook: EngineeringHook) -> None:
    """Persist a compact engineering receipt when ``ENGINEERING_EVIDENCE_DIR`` is set."""
    directory = os.environ.get("ENGINEERING_EVIDENCE_DIR")
    if not directory:
        return
    corridor = report.get("multi_corridor") or {}
    summary = {
        "label": label,
        "status": report.get("status"),
        "reason": report.get("reason"),
        "review_disposition": report.get("review_disposition"),
        "windows": hook.windows,
        "events": hook.events,
        "stage1_completeness": (corridor.get("stage1") or {}).get("completeness")
        or report.get("stage1_completeness"),
        "stage1_selection": (corridor.get("stage1") or {}).get("selection"),
        "stage2": {
            k: v
            for k, v in (corridor.get("stage2") or {}).items()
            if k not in {"corridor_evidence", "product_ownership"}
        },
        "positive": {
            key: (report.get("positive") or {}).get(key)
            for key in (
                "first_qualifying_date",
                "stage1_selected_k_count",
                "stage1_k_state",
                "stage1_null_mode",
                "translated_control_count",
                "valid_time_permutation_trials",
                "comparable_null_links",
                "stage2_search_links",
                "stage2_controls_valid",
                "stage2_control_false_links",
                "stage2_physical_common_mode_count",
            )
        },
        "caps": {"stage1": hook.windows.get("stage1_cap_arcsec")},
        "stage1_control_decision": {
            k: v
            for k, v in (
                (report.get("approved_seeded_physical_refit") or {}).get("stage1_control_decision")
                or {}
            ).items()
            if k
            in {
                "mode",
                "translated_feasible_count",
                "valid_permutation_count",
                "stop_reason",
                "controls_feasible",
                "decision_sha256",
            }
        },
        "whole_set_null_decision": (corridor.get("stage1") or {}).get("whole_set_null_decision"),
        "translated_control_end_to_end": (report.get("negative_variants") or {}).get(
            "translated_control_end_to_end"
        ),
        "time_permutation_trials": {
            k: (report.get("positive") or {}).get(k)
            for k in (
                "valid_time_permutation_trials",
                "completed_time_permutation_trials",
                "time_permutation_null_hypotheses",
            )
        },
        "gaia_all_passed": ((report.get("positive") or {}).get("gaia_calibration") or {}).get(
            "all_passed"
        ),
    }
    Path(directory).mkdir(parents=True, exist_ok=True)
    Path(directory, f"{label}.json").write_text(json.dumps(summary, indent=2, default=str))
