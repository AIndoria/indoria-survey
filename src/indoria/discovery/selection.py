"""Deterministic fresh-window selection from metadata only.

Inputs are IRSA ZTF exposure-metadata rows (no pixels, no catalogs, no truth, no candidate outcomes).
The seed is supplied by the caller and, in the benchmark, is the SHA-256 of the sealed pre-execution
freeze package, so the windows cannot be known or tuned before the freeze exists.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from indoria.discovery.roster import METHOD_ID, Item, SelectorFailure, select_roster

SELECTION_RULE_ID = "indoria-fresh-window-selection-v5"
# Reporting context only (never a selection input): the ZTF-I to ZTF-II transition is "around December 2020".
REPORTING_PHASE_BOUNDARY = "2020-12-01"
# Palomar (ZTF, MPC I41) geodetic east longitude. The observing-night key is the local-mean-solar-time calendar date of
# the evening on which a night starts: key = floor(JD_utc + PALOMAR_EAST_LONGITUDE_DEG / 360), rendered as the UTC
# calendar date of that JD integer (JD n is 12:00 UTC of that date). The key changes at local mean noon
# (about 19:47 UTC), which never falls inside a Palomar night; floor(JD) (v2) changed at 12:00 UTC = about 04:13 local
# mean time, inside winter nights.
PALOMAR_EAST_LONGITUDE_DEG = -116.8650


@dataclass(frozen=True)
class SelectionRule:
    filtercode: str = "zr"
    # revision 11: one cumulative calendar attempt. The pool starts after the exposed 2025 data (one unqueried night key, 2025-12-31,
    # lies between) and ends at the end of a completed calendar year, taken in the frozen order below; ``at_checkpoint`` fills
    # ``date_end_utc``. 2020-02-02 .. 2021-12-30 (revision 10, consumed), 2022-2023 and 2024-2025 are exposed and development-only.
    date_start_utc: str = "2026-01-02"
    date_end_utc: str = ""  # empty: set per checkpoint. A non-empty value is a single fixed domain (development and offline fixtures)
    checkpoint_ends_utc: tuple = ("2026-12-31", "2027-12-31", "2028-12-31", "2029-12-31")
    # first UTC day a checkpoint may be queried: its year end + checkpoint_release_lag_days (the archive's 550-day proprietary release
    # lag). Reaching the date is necessary, not sufficient: an official release record establishing coverage through the year end is
    # also required (``verify_release_record``). Post-2026 observing is not assumed; a year without qualifying data adds nothing.
    checkpoint_not_before_utc: tuple = ("2028-07-03", "2029-07-03", "2030-07-04", "2031-07-04")
    checkpoint_release_lag_days: int = 550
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
    n_windows: int = 42  # revision 11: sized from the consumed revision-10 bright yield (development evidence)
    galactic_bins_deg: tuple = (10.0, 25.0)  # |b| < 10 crowded, 10-25 intermediate, >= 25 uncrowded
    galactic_targets: tuple = (7, 7, 28)  # revision 11: same 1:1:4 mixture as revisions 9-10
    seeing_split_arcsec: float = 2.4
    maglimit_split: float = 20.3
    cadence_split_min: float = 8.0
    max_windows_per_field: int = 1
    max_windows_per_night: int = 1


# Revision 11A: one fixed, predeclared observing interval instead of the calendar schedule. The interval was chosen from calendar and
# public-release considerations (public-survey images are released on a 60-day sliding window), not from selector capacity or object
# yield, and no 2026 metadata had been queried when it was frozen. Once queried it is consumed; it is never moved or enlarged.
REV11A_FIXED_DOMAIN_UTC = ("2026-01-02", "2026-10-01")


def fixed_domain_rule() -> SelectionRule:
    """The revision-11A rule: every selection constraint of revision 11, a single fixed domain, no checkpoint schedule."""
    return replace(SelectionRule(), date_start_utc=REV11A_FIXED_DOMAIN_UTC[0], date_end_utc=REV11A_FIXED_DOMAIN_UTC[1],
                   checkpoint_ends_utc=(), checkpoint_not_before_utc=())


# Archive Search (retrospective, not prospective): the three retained, already-exposed metadata pools, 2020-02-02 .. 2025-12-31.
ARCHIVE_DOMAIN_UTC = ("2020-02-02", "2025-12-31")


def archive_rule() -> SelectionRule:
    return replace(SelectionRule(), date_start_utc=ARCHIVE_DOMAIN_UTC[0], date_end_utc=ARCHIVE_DOMAIN_UTC[1],
                   checkpoint_ends_utc=(), checkpoint_not_before_utc=())


def rule_from_freeze(frozen: dict) -> SelectionRule:
    """The production rule is read from the frozen package, and only the three code-defined rules are accepted: the revision-11
    calendar schedule, the revision-11A fixed domain or the retrospective archive-search domain. Any other frozen rule is
    refused before the ledger or any metadata work."""
    for known in (SelectionRule(), fixed_domain_rule(), archive_rule()):
        if json.loads(json.dumps(asdict(known))) == frozen:
            return known
    raise SelectionDomainUnset("the frozen selection rule is not one of the rules this code defines")


class SelectionDomainUnset(ValueError):
    """The prospective metadata domain has not been declared (or is malformed): nothing may be queried or selected."""


class CheckpointNotAvailable(ValueError):
    """The next predeclared checkpoint is not yet due, or the schedule is exhausted: nothing may be queried or selected."""


def require_domain(rule: SelectionRule) -> None:
    try:
        start, end = date.fromisoformat(rule.date_start_utc), date.fromisoformat(rule.date_end_utc)
    except ValueError:
        raise SelectionDomainUnset(f"metadata domain is not declared: {rule.date_start_utc!r} .. {rule.date_end_utc!r}") from None
    if start > end:
        raise SelectionDomainUnset(f"metadata domain is empty: {rule.date_start_utc} .. {rule.date_end_utc}")


def require_schedule(rule: SelectionRule) -> None:
    """The frozen checkpoint schedule is well formed: increasing year ends after the start, each queried only after it has ended."""
    ends, not_before = rule.checkpoint_ends_utc, rule.checkpoint_not_before_utc
    if not ends or len(ends) != len(not_before):
        raise SelectionDomainUnset("no checkpoint schedule is declared")
    for end, first_day in zip(ends, not_before, strict=True):
        require_domain(replace(rule, date_end_utc=end))
        earliest = date.fromisoformat(end) + timedelta(days=rule.checkpoint_release_lag_days)
        if not date.fromisoformat(first_day) > date.fromisoformat(end) or date.fromisoformat(first_day) < earliest:
            raise SelectionDomainUnset(f"checkpoint {end} may be queried on {first_day}, before it has ended and "
                                       f"{rule.checkpoint_release_lag_days} days have passed (earliest {earliest.isoformat()})")
    if list(ends) != sorted(set(ends)):
        raise SelectionDomainUnset(f"checkpoint ends are not strictly increasing: {ends}")


def is_scheduled(rule: SelectionRule) -> bool:
    return bool(rule.checkpoint_ends_utc) and not rule.date_end_utc


def at_checkpoint(rule: SelectionRule, index: int, today: date) -> SelectionRule:
    """The fixed-domain rule of checkpoint ``index`` (0-based); refuses an exhausted schedule or a checkpoint that is not yet due."""
    require_schedule(rule)
    if not 0 <= index < len(rule.checkpoint_ends_utc):
        raise CheckpointNotAvailable("every predeclared checkpoint has been used: the calendar attempt is over")
    if today < date.fromisoformat(rule.checkpoint_not_before_utc[index]):
        raise CheckpointNotAvailable(f"checkpoint {rule.checkpoint_ends_utc[index]} may not be queried before "
                                     f"{rule.checkpoint_not_before_utc[index]} UTC (today {today.isoformat()})")
    return replace(rule, date_end_utc=rule.checkpoint_ends_utc[index])


RELEASE_RECORD_FIELDS = ("source_url", "release_identifier", "retrieved_utc", "document_sha256", "products", "coverage_through_utc")
RELEASE_PRODUCTS = ("single_exposure_science_images", "single_exposure_metadata")


def verify_release_record(record, cumulative_end_utc: str, not_before_utc: str, today: date) -> dict:
    """An official ZTF/IRSA release record, supplied by the operator for one checkpoint, establishes archive coverage through the
    checkpoint's year end for the single-exposure products. Reading release documentation is not a metadata query. The record is
    checked for form (an https source, a retrieval date between the not-before date and today, a document digest, both products,
    coverage on or after the year end) and is stored with the try; its authenticity is the operator's attestation and is auditable
    from the digest. Returns the normalised record; raises ``CheckpointNotAvailable`` otherwise."""
    if not isinstance(record, dict) or any(k not in record for k in RELEASE_RECORD_FIELDS):
        raise CheckpointNotAvailable(f"an official release record with {RELEASE_RECORD_FIELDS} is required before this checkpoint may be queried")
    try:
        retrieved, coverage = date.fromisoformat(record["retrieved_utc"]), date.fromisoformat(record["coverage_through_utc"])
    except (TypeError, ValueError):
        raise CheckpointNotAvailable("release record dates must be ISO calendar dates") from None
    url, digest = str(record["source_url"]), str(record["document_sha256"])
    host = url.split("/")[2].lower() if url.startswith("https://") and len(url.split("/")) > 2 else ""
    if not (host == "ztf.caltech.edu" or host.endswith(".ztf.caltech.edu") or host == "irsa.ipac.caltech.edu"):
        raise CheckpointNotAvailable(f"release record source must be an https ztf.caltech.edu or irsa.ipac.caltech.edu page, not {url!r}")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise CheckpointNotAvailable("release record document_sha256 must be a lowercase SHA-256 hex digest")
    if not str(record["release_identifier"]).strip():
        raise CheckpointNotAvailable("release record needs a release identifier")
    if not set(RELEASE_PRODUCTS) <= set(record["products"]):
        raise CheckpointNotAvailable(f"release record must cover {RELEASE_PRODUCTS}")
    if not date.fromisoformat(not_before_utc) <= retrieved <= today:
        raise CheckpointNotAvailable(f"release record must be retrieved between {not_before_utc} and today ({today.isoformat()})")
    if coverage < date.fromisoformat(cumulative_end_utc):
        raise CheckpointNotAvailable(f"release record covers only through {coverage.isoformat()}, before {cumulative_end_utc}")
    return {k: record[k] for k in RELEASE_RECORD_FIELDS} | {"products": sorted(record["products"])}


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


TICKS_PER_DAY = 10 ** 7  # canonical pool ``obsjd`` has exactly seven decimals
SECONDS_PER_DAY = 86400
# Cadence arithmetic is exact: a time is an integer number of 1e-7 day, scaled by 86400 so that one unit is 1e-7 s
# and every frozen limit (minutes) is an integer in that unit. No floating-point comparison decides a boundary.
UNITS_PER_MINUTE = 60 * TICKS_PER_DAY


def jd_units(obsjd) -> int:
    """Exact integer time (1e-7 s) of a decimal ``obsjd`` string; more than seven decimals are rounded half-even once."""
    ticks = int(Decimal(str(obsjd)).scaleb(7).quantize(Decimal(1), rounding=ROUND_HALF_EVEN))
    return ticks * SECONDS_PER_DAY


def _limit(minutes: float) -> int:
    return int((Decimal(str(minutes)) * UNITS_PER_MINUTE).to_integral_value(rounding=ROUND_HALF_EVEN))


def earliest_feasible_tuple(units: list[int], k: int, gap_min: int, gap_max: int, span_min: int, span_max: int) -> list[int] | None:
    """Revision 10: the lexicographically earliest index tuple ``i1 < ... < ik`` over times sorted ascending, such that every
    adjacent SELECTED gap is in ``[gap_min, gap_max]`` and the selected span ``t[ik] - t[i1]`` is in ``[span_min, span_max]``
    (all integers in one unit; limits inclusive). Lexicographic order is the order of the index vector, which is the order of
    ``(obsjd, expid)`` because the rows are sorted by it. ``None`` if no tuple exists.

    Exact and polynomial, no enumeration of combinations. For each start ``s`` in ascending order (the first feasible start is
    the lexicographically smallest first element) a backward pass marks, for each position ``c`` in the tuple, the indices that
    can occupy it and still complete a valid tuple (``F[k]``: indices whose span from ``s`` is in range; ``F[c]``: indices having
    a successor in ``F[c+1]`` within the gap limits); then a forward greedy walk takes, at every step, the smallest feasible
    index. The sets are exact, so the greedy walk never backtracks."""
    from bisect import bisect_left, bisect_right

    n = len(units)
    if k < 2 or any(units[i] > units[i + 1] for i in range(n - 1)):
        raise ValueError("units must be ascending and k >= 2")
    for s in range(n - k + 1):
        if units[-1] - units[s] < span_min:
            return None  # later starts only shrink the available span
        stop = bisect_right(units, units[s] + span_max)
        top = [j for j in range(s + 1, stop) if units[j] - units[s] >= span_min]
        sets = {k: top}
        for c in range(k - 1, 1, -1):
            nxt = [units[m] for m in sets[c + 1]]
            cur = []
            for j in range(s + 1, stop):
                pos = bisect_left(nxt, units[j] + gap_min)
                if pos < len(nxt) and nxt[pos] <= units[j] + gap_max:
                    cur.append(j)
            sets[c] = cur
        chain, prev, ok = [s], s, True
        for c in range(2, k + 1):
            pick = next((j for j in sets[c] if j > prev and gap_min <= units[j] - units[prev] <= gap_max), None)
            if pick is None:
                ok = False
                break
            chain.append(pick)
            prev = pick
        if ok:
            return chain
    return None


def _month_phase(night: str) -> tuple[str, str, str]:
    """Reporting-only labels for a Palomar night key: calendar year, year-month, survey-phase context (never a selection input)."""
    return night[:4], night[:7], ("before_" if night < REPORTING_PHASE_BOUNDARY else "from_") + REPORTING_PHASE_BOUNDARY


def build_candidate_windows(rows: list[dict], rule: SelectionRule, excluded_exposure_ids: set[str],
                            excluded_fields_nights: set[tuple[str, str]]) -> list[dict]:
    """Revision 10: one candidate window per (field, CCD, quadrant, Palomar night) group.

    Row eligibility (filter, image type, infobits, seeing, maglimit, UTC date domain) and the exposure exclusions are applied
    first: an excluded exposure is removed from its group (it can no longer be selected) and a group on an excluded
    (field, night) is dropped. The eligible rows are sorted by ``(obsjd, expid)`` and ``earliest_feasible_tuple`` picks the
    group's single window: the lexicographically earliest ``window_exposures`` rows whose adjacent selected gaps and selected
    span meet the frozen limits. The selected rows need not be adjacent in the group. Metadata only; the choice never depends
    on pixels, catalogs, truth, detections, other windows or the roster."""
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
        if r["expid"] in excluded_exposure_ids:
            continue
        night = palomar_night_key(float(r["obsjd"]))  # Palomar local-noon boundary (v3); never splits one night
        groups.setdefault((r["field"], r["ccdid"], r["qid"], night), []).append(r)
    gap_lo, gap_hi, span_lo, span_hi = (_limit(rule.gap_minutes_min), _limit(rule.gap_minutes_max),
                                        _limit(rule.span_minutes_min), _limit(rule.span_minutes_max))
    windows = []
    for (field, ccd, qid, night), items in sorted(groups.items()):
        if (field, night) in excluded_fields_nights or len(items) < rule.window_exposures:
            continue
        items.sort(key=lambda r: (jd_units(r["obsjd"]), int(r["expid"])))
        units = [jd_units(r["obsjd"]) for r in items]
        picked = earliest_feasible_tuple(units, rule.window_exposures, gap_lo, gap_hi, span_lo, span_hi)
        if picked is None:
            continue
        chunk = [items[i] for i in picked]
        gaps = [(units[b] - units[a]) / UNITS_PER_MINUTE for a, b in zip(picked, picked[1:], strict=False)]
        span = (units[picked[-1]] - units[picked[0]]) / UNITS_PER_MINUTE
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
            "group_eligible_exposures": len(items), "tuple_positions_in_group": picked,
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


def _tally(values) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def composition(windows: list[dict]) -> dict:
    """Revision 10 reporting only (no gate, no selection input): where in time and in the metadata strata the windows lie."""
    years, months, phases = zip(*(_month_phase(w["night"]) for w in windows)) if windows else ((), (), ())
    return {
        "reporting_only": True, "survey_phase_boundary": REPORTING_PHASE_BOUNDARY, "windows": len(windows),
        "by_calendar_year": _tally(years), "by_month": _tally(months), "by_survey_phase_context": _tally(phases),
        "distinct_fields": len({w["field"] for w in windows}), "distinct_nights": len({w["night"] for w in windows}),
        "by_galactic_stratum": _tally(w["strata"]["galactic"] for w in windows),
        "by_seeing_stratum": _tally(w["strata"]["seeing"] for w in windows),
        "by_depth_stratum": _tally(w["strata"]["depth"] for w in windows),
        "by_cadence_stratum": _tally(w["strata"]["cadence"] for w in windows),
        "median_seeing_arcsec": round(float(np.median([w["median_seeing_arcsec"] for w in windows])), 3) if windows else None,
        "median_maglimit": round(float(np.median([w["median_maglimit"] for w in windows])), 3) if windows else None,
        "median_gap_minutes": round(float(np.median([w["median_gap_minutes"] for w in windows])), 3) if windows else None,
        "span_minutes_range": [min(w["span_minutes"] for w in windows), max(w["span_minutes"] for w in windows)] if windows else None,
    }


def select_windows(rows: list[dict], seed: str, rule: SelectionRule = SelectionRule(), *,
                   excluded_exposure_ids: set[str] = frozenset(), excluded_fields_nights: set = frozenset()) -> dict:
    """Revision 10 (roster architecture unchanged from revision 9): exact deterministic selection (``roster.select_roster``) over one candidate window per group.

    Hard constraints: the exact Galactic-stratum targets, ``max_windows_per_field`` and ``max_windows_per_night``, over
    the eligible candidate windows. Among all rosters satisfying them: maximise the number of distinct (Galactic stratum,
    seeing, depth, cadence) cells, then take the roster whose ascending list of seeded priority ranks
    ``(SHA-256(seed|window_key), window_key)`` is lexicographically smallest. ``roster.SelectorFailure`` (the optimiser
    could not certify an answer) propagates: it is never reported as a shortfall."""
    require_domain(rule)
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
        "composition_of_selected_windows": composition(chosen),
        "composition_of_candidate_windows": composition(candidates),
        "uses_pixels": False, "uses_catalogs_or_truth": False,
    }


__all__ = ["ARCHIVE_DOMAIN_UTC", "archive_rule", "SelectionRule", "REV11A_FIXED_DOMAIN_UTC", "fixed_domain_rule", "rule_from_freeze", "SelectionDomainUnset", "CheckpointNotAvailable", "require_domain", "require_schedule", "is_scheduled", "at_checkpoint", "verify_release_record", "RELEASE_RECORD_FIELDS", "RELEASE_PRODUCTS", "SelectorFailure", "select_windows", "build_candidate_windows", "earliest_feasible_tuple", "jd_units", "composition",
           "secondary_cell", "math"]
