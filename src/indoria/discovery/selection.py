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

SELECTION_RULE_ID = "indoria-fresh-window-selection-v3"
# Palomar (ZTF, MPC I41) geodetic east longitude. The observing-night key is the local-mean-solar-time calendar date of
# the evening on which a night starts: key = floor(JD_utc + PALOMAR_EAST_LONGITUDE_DEG / 360), rendered as the UTC
# calendar date of that JD integer (JD n is 12:00 UTC of that date). The key changes at local mean noon
# (about 19:47 UTC), which never falls inside a Palomar night; floor(JD) (v2) changed at 12:00 UTC = about 04:13 local
# mean time, inside winter nights.
PALOMAR_EAST_LONGITUDE_DEG = -116.8650


@dataclass(frozen=True)
class SelectionRule:
    filtercode: str = "zr"
    date_start_utc: str = "2022-01-01"
    date_end_utc: str = "2023-12-31"
    require_infobits_zero: bool = True
    seeing_arcsec_min: float = 1.5
    seeing_arcsec_max: float = 4.0
    maglimit_min: float = 19.5
    max_abs_ecliptic_latitude_deg: float = 15.0  # needs enough main-belt movers to be informative
    window_exposures: int = 6
    gap_minutes_min: float = 2.0
    gap_minutes_max: float = 40.0
    span_minutes_min: float = 20.0
    span_minutes_max: float = 120.0
    n_windows: int = 24  # revision 6: 24 windows (conservative P1 power protection; see the PlanDoc)
    galactic_bins_deg: tuple = (10.0, 25.0)  # |b| < 10 crowded, 10-25 intermediate, >= 25 uncrowded
    galactic_targets: tuple = (8, 8, 8)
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


def select_windows(rows: list[dict], seed: str, rule: SelectionRule = SelectionRule(), *,
                   excluded_exposure_ids: set[str] = frozenset(), excluded_fields_nights: set = frozenset()) -> dict:
    candidates = build_candidate_windows(rows, rule, set(excluded_exposure_ids), set(excluded_fields_nights))
    ranked = sorted(candidates, key=lambda w: _hash_rank(seed, w["window_key"]))
    if len(rule.galactic_targets) != len(rule.galactic_bins_deg) + 1 or sum(rule.galactic_targets) != rule.n_windows:
        raise ValueError("galactic targets must cover the bins and sum to n_windows")
    chosen: list[dict] = []
    used_fields: dict[str, int] = {}
    used_nights: dict[str, int] = {}
    seen_cells: set[tuple] = set()
    for gal, target in enumerate(rule.galactic_targets):
        pool = [w for w in ranked if w["strata"]["galactic"] == gal]
        picked = 0
        while picked < target:
            def ok(w):
                return (used_fields.get(w["field"], 0) < rule.max_windows_per_field
                        and used_nights.get(w["night"], 0) < rule.max_windows_per_night and w not in chosen)
            avail = [w for w in pool if ok(w)]
            if not avail:
                break
            def cell(w):
                s = w["strata"]
                return (s["seeing"], s["depth"], s["cadence"])
            new = [w for w in avail if (gal, *cell(w)) not in seen_cells]
            pick = (new or avail)[0]  # lowest hash rank; prefers an unrepresented seeing/depth/cadence cell
            chosen.append(pick)
            seen_cells.add((gal, *cell(pick)))
            used_fields[pick["field"]] = used_fields.get(pick["field"], 0) + 1
            used_nights[pick["night"]] = used_nights.get(pick["night"], 0) + 1
            picked += 1
    shortfall = rule.n_windows - len(chosen)
    # No silent backfill from another stratum: a shortfall stops the benchmark before any pixel is opened.
    status = "SELECTED" if shortfall == 0 else "SELECTION_SHORTFALL_INCONCLUSIVE"
    return {
        "status": status,
        "rule_id": SELECTION_RULE_ID, "rule": {k: (list(v) if isinstance(v, tuple) else v) for k, v in rule.__dict__.items()},
        "seed": seed, "candidate_windows": len(candidates), "shortfall": shortfall,
        "stratum_counts_selected": {str(g): sum(1 for w in chosen if w["strata"]["galactic"] == g) for g in range(len(rule.galactic_targets))},
        "stratum_counts_available": {str(g): sum(1 for w in candidates if w["strata"]["galactic"] == g) for g in range(len(rule.galactic_targets))},
        "windows": [] if shortfall else [{**w, "window_id": hashlib.sha256(("|".join(w["exposure_ids"]) + f"|{w['field']}|{w['ccdid']}|{w['qid']}").encode()).hexdigest()}
                    for w in chosen],
        "uses_pixels": False, "uses_catalogs_or_truth": False,
    }


__all__ = ["SelectionRule", "select_windows", "build_candidate_windows", "math"]
