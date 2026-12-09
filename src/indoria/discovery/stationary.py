"""Objective stationary-chain predicate (revision 6): deterministic, pre-truth, one-way.

The demonstrated Phase-05 failure class (candidates A and B) is a *stationary chain*: a linked candidate whose member
positions are occupied by static sky sources, so that at each member's fixed sky position the same source is present in
the other exposures. The predicate reads only the candidate packet's fixed-sky persistence measurements (computed in the
window worker, before sealing, from the same aperture photometry at every member position in every exposure; no
catalogue, no truth):

per member row r (one fixed sky position, measured in every exposure)
    n_other   = other_epochs_measured                (exposures other than the row's own member exposure)
    k_persist = other_epochs_raw_snr_ge_3            (other exposures with raw aperture S/N >= 3 at that position)
    ratio     = median_other_epoch_scaled_raw_flux / own_epoch_scaled_raw_flux
                (raw aperture fluxes divided by each exposure's frozen window photometric scale)
    row is STATIC  iff  n_other >= RULE.min_other_epochs
                   and  k_persist >= n_other - RULE.max_non_persistent_other_epochs
                   and  own_epoch_scaled_raw_flux > 0 and ratio >= RULE.min_other_to_own_scaled_flux_ratio

candidate is an OBJECTIVE STATIONARY CHAIN iff
    measured rows m >= RULE.min_measured_rows  and  static rows s >= max(RULE.min_static_rows, ceil(RULE.min_static_fraction * m))

A real mover's own-epoch light is absent from its fixed position in the other exposures (ratio well below 1, and/or no
persistence); a static source gives ratio ~ 1 and persistence in every exposure. Requiring a large fraction of the member
rows to be static keeps a genuine mover that passes over one or two field stars from being classified stationary.

Revision 11 (rule v2): *cleared comparison epochs*. A slow real mover observed in closely spaced exposures is still inside the
measurement aperture/PSF of its earlier and later positions, so its own light persists at a member's fixed position without
being a static source. A comparison epoch therefore counts (``n_other``, ``k_persist``, ``ratio`` all use only these epochs) iff a
source on the candidate's least-squares fitted track has moved at least ``AP_R + clearance_seeing_fwhm_multiplier * seeing_FWHM_px``
(the packet's fixed aperture radius plus that exposure's seeing FWHM) from the row's own-epoch position:
``track_speed_px_min * |t_epoch - t_own| >= clearance``. A static source never moves, so genuine chains (whose fitted track
passes between *different* static sources) are unaffected whenever the fitted track is fast enough for the epochs to clear.
Packets without the ``cleared_*`` fields are read with the v1 rule. If fewer rows than ``static_rows_required`` have at least ``min_other_epochs`` cleared
epochs (a slow fitted track), the predicate can never return True, so the result is ``NOT_EVALUABLE`` / ``insufficient_cleared_epochs``, not a definite False.

One-way semantics (acceptance P2): an objective stationary chain among the unresolved candidates hard-fails P2 whatever
any human label says; a human ``stationary_chain`` label adds a hard failure; a human label can never weaken the
objective finding. A candidate whose packet could not be built is ``NOT_EVALUABLE`` (never silently "not stationary").
The thresholds were fixed on already-exposed development data only (``STATIONARY-PREDICATE-VALIDATION.json``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

RULE_ID = "indoria-objective-stationary-chain-v2"


@dataclass(frozen=True)
class StationaryRule:
    min_other_epochs: int = 3
    max_non_persistent_other_epochs: int = 1
    persistence_snr: float = 3.0  # the packet's frozen other_epochs_raw_snr_ge_3 threshold (documentation; not re-applied)
    min_other_to_own_scaled_flux_ratio: float = 0.6
    min_measured_rows: int = 3
    min_static_rows: int = 3
    min_static_fraction: float = 0.75
    # v2: a comparison epoch counts only where a source following the candidate's fitted track has cleared the row position by at
    # least (measurement aperture radius + clearance_seeing_fwhm_multiplier * that exposure's seeing FWHM), i.e. where its own
    # PSF/aperture light can no longer explain the measured signal. Rows without these fields (older packets) use the v1 reading.
    clearance_seeing_fwhm_multiplier: float = 1.0

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps({"rule_id": RULE_ID, **asdict(self)}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


RULE = StationaryRule()


def fit_track_speed(xy: list, times_min: list) -> float:
    """Speed (same length unit as ``xy``, per minute) of the least-squares straight track through the member positions."""
    t = np.asarray(times_min, dtype=float)
    if len(t) < 2 or np.ptp(t) <= 0:
        return 0.0
    tc = t - t.mean()
    den = float((tc * tc).sum())
    p = np.asarray(xy, dtype=float)
    return float(math.hypot(float((tc * (p[:, 0] - p[:, 0].mean())).sum()) / den, float((tc * (p[:, 1] - p[:, 1].mean())).sum()) / den))


def clearance_fields(others: list, own_time_min: float, times_min: dict, speed_px_min: float, clearance_px: dict) -> dict:
    """Summarise the comparison epochs at which a source on the fitted track has cleared this row's position.

    ``others``: the row's measurements at the exposures other than its own member exposure (each with ``exposure``, ``raw_snr``,
    ``raw_flux``, ``photometric_scale``). An epoch is *cleared* iff speed * |t_epoch - t_own| >= clearance_px[exposure].
    """
    cleared = [x for x in others if x["raw_snr"] is not None and speed_px_min * abs(times_min[x["exposure"]] - own_time_min) >= clearance_px[x["exposure"]]]
    scaled = [x["raw_flux"] / x["photometric_scale"] for x in cleared if x["raw_flux"] is not None and x["photometric_scale"] > 0]
    return {"cleared_epochs_measured": len(cleared), "cleared_epochs_raw_snr_ge_3": sum(1 for x in cleared if x["raw_snr"] >= 3.0),
            "median_cleared_epoch_scaled_raw_flux": float(np.median(scaled)) if scaled else None, "track_speed_px_min": float(speed_px_min)}


def row_is_static(row: dict, rule: StationaryRule = RULE) -> tuple[bool, str]:
    if "cleared_epochs_measured" in row:  # v2 reading: only epochs the fitted-track source has cleared are comparison epochs
        n_other = row.get("cleared_epochs_measured") or 0
        k = row.get("cleared_epochs_raw_snr_ge_3") or 0
        other = row.get("median_cleared_epoch_scaled_raw_flux")
        few = "too_few_cleared_epochs"
    else:
        n_other = row.get("other_epochs_measured") or 0
        k = row.get("other_epochs_raw_snr_ge_3") or 0
        other = row.get("median_other_epoch_scaled_raw_flux")
        few = "too_few_other_epochs"
    own = row.get("own_epoch_scaled_raw_flux")
    if n_other < rule.min_other_epochs:
        return False, few
    if k < n_other - rule.max_non_persistent_other_epochs:
        return False, "not_persistent"
    if own is None or other is None or not math.isfinite(own) or not math.isfinite(other) or own <= 0:
        return False, "no_positive_own_epoch_flux"
    if other / own < rule.min_other_to_own_scaled_flux_ratio:
        return False, "own_epoch_excess"
    return True, "static"


def evaluate(summary_rows: list[dict], rule: StationaryRule = RULE) -> dict:
    """Objective stationary-chain evidence for one candidate from its packet summary rows."""
    measured = [r for r in summary_rows if (r.get("other_epochs_measured") or 0) > 0]  # rows with no cleared epochs are measured, not static
    verdicts = [(r["row"], *row_is_static(r, rule)) for r in measured]
    m, s = len(measured), sum(1 for _, ok, _ in verdicts if ok)
    needed = max(rule.min_static_rows, math.ceil(rule.min_static_fraction * m)) if m else None
    v2 = any("cleared_epochs_measured" in r for r in measured)
    decidable = sum(1 for r in measured if (r.get("cleared_epochs_measured") or 0) >= rule.min_other_epochs) if v2 else None
    rows = [{"row": r, "static": ok, "reason": why} for r, ok, why in verdicts]
    if v2 and m >= rule.min_measured_rows and decidable < needed:  # the predicate can never establish stationarity: not evidence of "not stationary"
        return {"status": "NOT_EVALUABLE", "objective_stationary_chain": None, "reason": "insufficient_cleared_epochs", "measured_rows": m,
                "decidable_rows": decidable, "static_rows": s, "static_rows_required": needed, "rows": rows}
    flagged = bool(m >= rule.min_measured_rows and s >= needed)
    return {"status": "EVALUATED", "objective_stationary_chain": flagged, "measured_rows": m, "decidable_rows": decidable, "static_rows": s,
            "static_rows_required": needed, "rows": rows}


def not_evaluable(reason: str) -> dict:
    return {"status": "NOT_EVALUABLE", "objective_stationary_chain": None, "reason": reason[:300]}
