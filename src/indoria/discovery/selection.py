"""Deterministic fresh-window selection from metadata only.

Inputs are IRSA ZTF exposure-metadata rows (no pixels, no catalogs, no truth, no candidate outcomes).
The seed is supplied by the caller and, in the benchmark, is the SHA-256 of the sealed pre-execution
freeze package, so the windows cannot be known or tuned before the freeze exists.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from indoria.discovery.roster import METHOD_ID, Item, SelectorFailure, select_roster

SELECTION_RULE_ID = "indoria-fresh-window-selection-v4"
# Palomar (ZTF, MPC I41) geodetic east longitude. The observing-night key is the local-mean-solar-time calendar date of
# the evening on which a night starts: key = floor(JD_utc + PALOMAR_EAST_LONGITUDE_DEG / 360), rendered as the UTC
# calendar date of that JD integer (JD n is 12:00 UTC of that date). The key changes at local mean noon
# (about 19:47 UTC), which never falls inside a Palomar night; floor(JD) (v2) changed at 12:00 UTC = about 04:13 local
# mean time, inside winter nights.
PALOMAR_EAST_LONGITUDE_DEG = -116.8650


@dataclass(frozen=True)
class SelectionRule:
    filtercode: str = "zr"
    # revision 9: the prospective metadata domain. 2022-2023 availability was observed by revision 8 and is development-only.
    date_start_utc: str = "2024-01-01"
    date_end_utc: str = "2025-12-31"
    require_infobits_zero: bool = True
    seeing_arcsec_min: float = 1.5
    seeing_arcsec_max: float = 4.0
    maglimit_min: float = 19.5
    max_abs_ecliptic_latitude_deg: float = 15.0  # needs enough main-belt movers to be informative
    window_exposures: int = 5  # revision 9
    gap_minutes_min: float = 2.0
    gap_minutes_max: float = 40.0
    span_minutes_min: float = 20.0
    span_minutes_max: float = 120.0
    n_windows: int = 24  # revision 6 count, retained by revision 9 (not re-validated by a five-exposure power calculation)
    galactic_bins_deg: tuple = (10.0, 25.0)  # |b| < 10 crowded, 10-25 intermediate, >= 25 uncrowded
    galactic_targets: tuple = (4, 4, 16)  # revision 9
    seeing_split_arcsec: float = 2.4
    maglimit_split: float = 20.3
    cadence_split_min: float = 8.0
    max_windows_per_field: int = 1
    max_windows_per_night: int = 1


def palomar_night_key(obsjd: float) -> str:
    """Deterministic Palomar observing-night key (local evening date, YYYY-MM-DD); see PALOMAR_EAST_LONGITUDE_DEG."""
    n = math.floor(float(obsjd) + PALOMAR_EAST_LONGITUDE_DEG / 360.0)
    return Time(float(n), format="jd", scale="utc").iso[:10]


def _hash_rank(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def galactic_b_deg(ra: float, dec: float) -> float:
    return float(SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg)


def ecliptic_beta_deg(ra: float, dec: float) -> float:
    return float(SkyCoord(ra * u.deg, dec * u.deg).barycentrictrueecliptic.lat.deg)


def build_candidate_windows(rows: list[dict], rule: SelectionRule, excluded_exposure_ids: set[str],
                            excluded_fields_nights: set[tuple[str, str]]) -> list[dict]:
    """Group metadata rows into windows of ``window_exposures`` consecutive exposures."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["filtercode"] != rule.filtercode or r["imgtypecode"] != "o":
            continue
        if rule.require_infobits_zero and int(r["infobits"]) != 0:
            continue
        if not rule.seeing_arcsec_min <= float(r["seeing"]) <= rule.seeing_arcsec_max:
            continue
        if float(r["maglimit"]) < rule.maglimit_min:
            continue
        date = r.get("obsdate", "")[:10] or Time(float(r["obsjd"]), format="jd", scale="utc").iso[:10]
        if not rule.date_start_utc <= date <= rule.date_end_utc:
            continue
        night = palomar_night_key(float(r["obsjd"]))  # Palomar local-noon boundary (v3); never splits one night
        groups.setdefault((r["field"], r["ccdid"], r["qid"], night), []).append(r)
    windows = []
    for (field, ccd, qid, night), items in sorted(groups.items()):
        if (field, night) in excluded_fields_nights:
            continue
        items.sort(key=lambda r: (float(r["obsjd"]), r["expid"]))
        for start in range(0, len(items) - rule.window_exposures + 1):
            chunk = items[start : start + rule.window_exposures]
            if any(c["expid"] in excluded_exposure_ids for c in chunk):
                continue
            jd = [float(c["obsjd"]) for c in chunk]
            gaps = [(b - a) * 1440 for a, b in zip(jd, jd[1:], strict=False)]
            span = (jd[-1] - jd[0]) * 1440
            if not (all(rule.gap_minutes_min <= g <= rule.gap_minutes_max for g in gaps)
                    and rule.span_minutes_min <= span <= rule.span_minutes_max):
                continue
            ra, dec = float(chunk[0]["ra"]), float(chunk[0]["dec"])
            beta = ecliptic_beta_deg(ra, dec)
            if abs(beta) > rule.max_abs_ecliptic_latitude_deg:
                continue
            b = galactic_b_deg(ra, dec)
            seeing = float(np.median([float(c["seeing"]) for c in chunk]))
            maglim = float(np.median([float(c["maglimit"]) for c in chunk]))
            cadence = float(np.median(gaps))
            bin_index = sum(abs(b) >= edge for edge in rule.galactic_bins_deg)
            windows.append({
                "window_key": f"{field}:{ccd}:{qid}:{chunk[0]['expid']}", "field": field, "ccdid": ccd, "qid": qid, "rows": chunk,
                "night": night, "exposure_ids": [c["expid"] for c in chunk], "filefracday": [c["filefracday"] for c in chunk],
                "abs_galactic_latitude_deg": round(abs(b), 3), "ecliptic_latitude_deg": round(beta, 3),
                "median_seeing_arcsec": round(seeing, 3), "median_maglimit": round(maglim, 3),
                "median_gap_minutes": round(cadence, 3), "span_minutes": round(span, 3),
                "strata": {"galactic": bin_index, "seeing": int(seeing > rule.seeing_split_arcsec),
                           "depth": int(maglim >= rule.maglimit_split), "cadence": int(cadence > rule.cadence_split_min)},
            })
    return windows


def secondary_cell(window: dict) -> tuple[int, int, int]:
    s = window["strata"]
    return (s["seeing"], s["depth"], s["cadence"])


def select_windows(rows: list[dict], seed: str, rule: SelectionRule = SelectionRule(), *,
                   excluded_exposure_ids: set[str] = frozenset(), excluded_fields_nights: set = frozenset()) -> dict:
    """Revision 9: exact deterministic selection (``roster.select_roster``).

    Hard constraints: the exact Galactic-stratum targets, ``max_windows_per_field`` and ``max_windows_per_night``, over
    the eligible candidate windows. Among all rosters satisfying them: maximise the number of distinct (Galactic stratum,
    seeing, depth, cadence) cells, then take the roster whose ascending list of seeded priority ranks
    ``(SHA-256(seed|window_key), window_key)`` is lexicographically smallest. ``roster.SelectorFailure`` (the optimiser
    could not certify an answer) propagates: it is never reported as a shortfall."""
    candidates = build_candidate_windows(rows, rule, set(excluded_exposure_ids), set(excluded_fields_nights))
    ranked = sorted(candidates, key=lambda w: (_hash_rank(seed, w["window_key"]), w["window_key"]))
    if len({w["window_key"] for w in ranked}) != len(ranked):
        raise SelectorFailure("candidate window keys are not unique: the priority order is undefined")
    if len(rule.galactic_targets) != len(rule.galactic_bins_deg) + 1 or sum(rule.galactic_targets) != rule.n_windows:
        raise ValueError("galactic targets must cover the bins and sum to n_windows")
    items = [Item(w["field"], w["night"], w["strata"]["galactic"], secondary_cell(w)) for w in ranked]
    solved = select_roster(items, tuple(rule.galactic_targets), field_cap=rule.max_windows_per_field, night_cap=rule.max_windows_per_night)
    strata = range(len(rule.galactic_targets))
    chosen = sorted((ranked[i] for i in solved["chosen"]), key=lambda w: w["strata"]["galactic"])  # stable: priority order within a stratum
    shortfall = 0 if solved["feasible"] else rule.n_windows - solved["max_selectable"]
    # No silent backfill from another stratum: a shortfall stops the benchmark before any pixel is opened.
    status = "SELECTED" if solved["feasible"] else "SELECTION_SHORTFALL_INCONCLUSIVE"
    selector = {"method_id": METHOD_ID, "hard_constraints": ["exact galactic targets", "max_windows_per_field", "max_windows_per_night"],
                "objective": ["maximise distinct (galactic, seeing, depth, cadence) cells",
                              "lexicographically smallest ascending priority-rank list"],
                "priority": "(SHA-256(seed|window_key), window_key), window_key = field:ccdid:qid:first_expid"}
    if solved["feasible"]:
        selector["diversity_cells_covered"] = solved["cells_covered"]
    else:  # unique optima only: no particular partial roster is meaningful
        selector["infeasibility_certificate"] = {"max_windows_under_quota_caps": solved["max_selectable"],
                                                 "max_windows_per_stratum_alone": {str(g): v for g, v in enumerate(solved["max_per_stratum_alone"])}}
    return {
        "status": status,
        "rule_id": SELECTION_RULE_ID, "rule": {k: (list(v) if isinstance(v, tuple) else v) for k, v in rule.__dict__.items()},
        "seed": seed, "candidate_windows": len(candidates), "shortfall": shortfall, "selector": selector,
        "stratum_counts_selected": {str(g): sum(1 for w in chosen if w["strata"]["galactic"] == g) for g in strata},
        "stratum_counts_available": {str(g): sum(1 for w in candidates if w["strata"]["galactic"] == g) for g in strata},
        "windows": [{**w, "window_id": hashlib.sha256(("|".join(w["exposure_ids"]) + f"|{w['field']}|{w['ccdid']}|{w['qid']}").encode()).hexdigest()}
                    for w in chosen],
        "uses_pixels": False, "uses_catalogs_or_truth": False,
    }


__all__ = ["SelectionRule", "SelectorFailure", "select_windows", "build_candidate_windows", "secondary_cell", "math"]
