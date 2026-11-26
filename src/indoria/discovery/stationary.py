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

RULE_ID = "indoria-objective-stationary-chain-v1"


@dataclass(frozen=True)
class StationaryRule:
    min_other_epochs: int = 3
    max_non_persistent_other_epochs: int = 1
    persistence_snr: float = 3.0  # the packet's frozen other_epochs_raw_snr_ge_3 threshold (documentation; not re-applied)
    min_other_to_own_scaled_flux_ratio: float = 0.6
    min_measured_rows: int = 3
    min_static_rows: int = 3
    min_static_fraction: float = 0.75

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps({"rule_id": RULE_ID, **asdict(self)}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


RULE = StationaryRule()


def row_is_static(row: dict, rule: StationaryRule = RULE) -> tuple[bool, str]:
    n_other = row.get("other_epochs_measured") or 0
    k = row.get("other_epochs_raw_snr_ge_3") or 0
    own = row.get("own_epoch_scaled_raw_flux")
    other = row.get("median_other_epoch_scaled_raw_flux")
    if n_other < rule.min_other_epochs:
        return False, "too_few_other_epochs"
    if k < n_other - rule.max_non_persistent_other_epochs:
        return False, "not_persistent"
    if own is None or other is None or not math.isfinite(own) or not math.isfinite(other) or own <= 0:
        return False, "no_positive_own_epoch_flux"
    if other / own < rule.min_other_to_own_scaled_flux_ratio:
        return False, "own_epoch_excess"
    return True, "static"


def evaluate(summary_rows: list[dict], rule: StationaryRule = RULE) -> dict:
    """Objective stationary-chain evidence for one candidate from its packet summary rows."""
    measured = [r for r in summary_rows if (r.get("other_epochs_measured") or 0) > 0]
    verdicts = [(r["row"], *row_is_static(r, rule)) for r in measured]
    m, s = len(measured), sum(1 for _, ok, _ in verdicts if ok)
    needed = max(rule.min_static_rows, math.ceil(rule.min_static_fraction * m)) if m else None
    flagged = bool(m >= rule.min_measured_rows and s >= needed)
    return {"status": "EVALUATED", "objective_stationary_chain": flagged, "measured_rows": m, "static_rows": s, "static_rows_required": needed,
            "rows": [{"row": r, "static": ok, "reason": why} for r, ok, why in verdicts]}


def not_evaluable(reason: str) -> dict:
    return {"status": "NOT_EVALUABLE", "objective_stationary_chain": None, "reason": reason[:300]}
