"""Revision 10: non-consecutive earliest-feasible five-tuple, exact cadence boundaries, the new metadata domain.

Synthetic data only: no network, no 2020-2021 metadata, pixels, catalogs or truth."""

import itertools
import random

import pytest
from astropy.time import Time

from indoria.discovery import metadata
from indoria.discovery.selection import (
    REPORTING_PHASE_BOUNDARY,
    UNITS_PER_MINUTE,
    SelectionRule,
    build_candidate_windows,
    earliest_feasible_tuple,
    jd_units,
    palomar_night_key,
    select_windows,
)

MIN = UNITS_PER_MINUTE
GAP_LO, GAP_HI, SPAN_LO, SPAN_HI = 2 * MIN, 40 * MIN, 20 * MIN, 120 * MIN


def tup(minutes, k=5):
    return earliest_feasible_tuple([int(round(m * MIN)) for m in minutes], k, GAP_LO, GAP_HI, SPAN_LO, SPAN_HI)


def brute(units, k, gap_lo, gap_hi, span_lo, span_hi):
    """The definition: the first index combination, in lexicographic order, meeting every selected-gap and span limit."""
    for c in itertools.combinations(range(len(units)), k):
        gaps = [units[b] - units[a] for a, b in zip(c, c[1:], strict=False)]
        if all(gap_lo <= g <= gap_hi for g in gaps) and span_lo <= units[c[-1]] - units[c[0]] <= span_hi:
            return list(c)
    return None


def test_dense_stare_with_failing_consecutive_blocks_yields_the_earliest_nonconsecutive_tuple():
    minutes = list(range(25))  # one exposure a minute: every consecutive block has gaps of 1 min and spans 4 min
    assert not any(minutes[i + 4] - minutes[i] >= 20 or minutes[i + 1] - minutes[i] >= 2 for i in range(len(minutes) - 4))
    assert tup(minutes) == [0, 2, 4, 6, 20]  # times 0, 2, 4, 6, 20 min; earliest index at each step, last one forced by span >= 20


def test_tuple_is_the_lexicographically_earliest_feasible_one_and_deterministic():
    minutes = [0, 1, 3, 5, 30, 32, 34, 36, 70]
    first = tup(minutes)
    assert first == [0, 2, 3, 4, 5] and first == tup(minutes) == tup(list(minutes))  # 0,3,5,30,32: gaps 3,2,25,2; span 32
    assert tup(minutes[:5]) is None  # 0,1,3,5,30 needs the 1-minute gap


def test_no_feasible_tuple_returns_none():
    assert tup([0, 1, 2, 3, 4]) is None  # gaps too small
    assert tup([0, 50, 100, 150, 200]) is None  # gaps too large
    assert tup([0, 3, 6, 9, 12]) is None  # span 12 < 20
    assert tup([0, 3, 6]) is None  # fewer than five
    assert tup([0, 30, 60, 90, 130, 170]) is None  # every five-chain spans more than 120 min
    assert tup([0, 30, 60, 90, 120]) == [0, 1, 2, 3, 4]  # span exactly 120 passes


def test_search_equals_the_definition_on_random_dense_and_sparse_groups():
    rng = random.Random(10)
    for trial in range(400):
        n = rng.randint(3, 11)
        times = sorted(rng.choice([rng.uniform(0, 30), rng.uniform(0, 200)]) for _ in range(n))
        units = [int(round(t * MIN)) for t in times]
        assert earliest_feasible_tuple(units, 5, GAP_LO, GAP_HI, SPAN_LO, SPAN_HI) == brute(units, 5, GAP_LO, GAP_HI, SPAN_LO, SPAN_HI), trial
    for trial in range(200):  # integer minutes force exact boundary hits: gaps of exactly 2 and 40, spans of exactly 20 and 120
        times = sorted(rng.sample(range(0, 160), rng.randint(5, 12)))
        units = [t * MIN for t in times]
        assert earliest_feasible_tuple(units, 5, GAP_LO, GAP_HI, SPAN_LO, SPAN_HI) == brute(units, 5, GAP_LO, GAP_HI, SPAN_LO, SPAN_HI), trial


def test_cadence_limits_are_inclusive_and_exact_in_integer_units():
    assert tup([0, 2, 4, 6, 20]) == [0, 1, 2, 3, 4]  # gaps 2, 2, 2, 14 and span exactly 20: all four boundary values
    assert tup([0, 40, 80, 120, 160]) is None and tup([0, 40, 80, 120]) is None
    assert tup([0, 40, 80, 120, 120 + 1 / 6000]) is None  # span beyond 120 min by 0.01 s
    assert tup([0, 2, 4, 6, 20 - 1 / 6000]) is None  # span short of 20 min by 0.01 s
    assert tup([0, 2 - 1 / 6000, 4, 6, 20]) is None  # a gap short of 2 min by 0.01 s
    assert earliest_feasible_tuple([0, GAP_LO - 1, 2 * GAP_LO, 3 * GAP_LO, 4 * GAP_LO + 10 * MIN], 5, GAP_LO, GAP_HI, SPAN_LO, SPAN_HI) is None


def test_decimal_obsjd_strings_are_converted_exactly():
    a = jd_units("2459000.0000000")
    assert (jd_units("2459000.0013889") - a) >= GAP_LO > (jd_units("2459000.0013888") - a)  # 120.00096 s passes, 119.99232 s fails
    assert (jd_units("2459000.0277777") - a) <= GAP_HI < (jd_units("2459000.0277778") - a)  # 2399.9933 s passes, 2400.00192 s fails


def _row(expid, field, minute, base=2458900.0, ccd="3", qid="1", seeing="2.0", maglimit="20.5", infobits="0", ra=150.0, dec=5.0):
    jd = base + minute / 1440.0
    return {"expid": str(expid), "field": str(field), "ccdid": ccd, "qid": qid, "filtercode": "zr", "imgtypecode": "o", "infobits": infobits,
            "seeing": seeing, "maglimit": maglimit, "obsjd": f"{jd:.7f}", "obsdate": Time(jd, format="jd").iso[:10], "ra": f"{ra:.5f}",
            "dec": f"{dec:.5f}", "filefracday": f"{20200301:08d}{int(expid) % 1000000:06d}"}


RULE = SelectionRule(date_start_utc="2020-01-01", date_end_utc="2020-12-31", max_abs_ecliptic_latitude_deg=90.0)


def test_candidate_window_is_one_nonconsecutive_tuple_per_group_and_exclusions_remove_exposures():
    rows = [_row(100 + m, 1, m) for m in range(25)] + [_row(300 + k, 2, 60 * k) for k in range(3)]  # field 2: only three exposures
    wins = build_candidate_windows(rows, RULE, set(), set())
    assert len(wins) == 1 and wins[0]["field"] == "1"
    w = wins[0]
    assert w["exposure_ids"] == ["100", "102", "104", "106", "120"] and w["tuple_positions_in_group"] == [0, 2, 4, 6, 20]
    assert [r["expid"] for r in w["rows"]] == w["exposure_ids"] and w["group_eligible_exposures"] == 25 and w["span_minutes"] == pytest.approx(20.0, abs=1e-3)
    assert w["window_key"] == "1:3:1:100" and w["median_gap_minutes"] == pytest.approx(2.0, abs=1e-3)
    again = build_candidate_windows(list(reversed(rows)), RULE, set(), set())
    assert again[0]["exposure_ids"] == w["exposure_ids"]  # input order never matters
    moved = build_candidate_windows(rows, RULE, {"102"}, set())[0]  # an excluded exposure leaves the group; the tuple is recomputed
    assert moved["exposure_ids"] == ["100", "103", "105", "107", "120"] and moved["group_eligible_exposures"] == 24
    assert build_candidate_windows(rows, RULE, set(), {("1", palomar_night_key(2458900.0 + 0.1))}) == []  # an excluded field-night drops the group


def test_roster_consumes_one_constructed_window_per_group_and_reports_composition_without_using_it():
    rows, exp = [], 1000
    for f in range(120):
        ra, dec = (f * 37) % 360, ((f * 11) % 80) - 20
        for m in range(25):  # a dense stare: no consecutive block is feasible; every group still yields one tuple
            exp += 1
            rows.append(_row(exp, f, m, base=2458900.0 + f, ra=ra, dec=dec, seeing=f"{1.6 + (f % 7) * 0.3:.2f}", maglimit=f"{19.6 + (f % 6) * 0.2:.2f}"))
    out = select_windows(rows, "seed", RULE)
    assert out["candidate_windows"] == 120 and out["status"] == "SELECTED" and out["stratum_counts_selected"] == {"0": 4, "1": 4, "2": 16}
    assert len({w["field"] for w in out["windows"]}) == len({w["night"] for w in out["windows"]}) == 24
    assert all(w["tuple_positions_in_group"] == [0, 2, 4, 6, 20] for w in out["windows"])
    comp = out["composition_of_selected_windows"]
    assert comp["reporting_only"] is True and comp["windows"] == 24 and sum(comp["by_calendar_year"].values()) == 24
    assert sum(comp["by_survey_phase_context"].values()) == 24 and set(comp["by_survey_phase_context"]) <= {"before_" + REPORTING_PHASE_BOUNDARY, "from_" + REPORTING_PHASE_BOUNDARY}
    shifted = select_windows(rows, "seed", RULE.__class__(**{**RULE.__dict__, "date_end_utc": "2020-12-30"}))
    assert [w["window_id"] for w in shifted["windows"]] == [w["window_id"] for w in out["windows"]]  # reporting labels are not a selection input


def test_new_metadata_domain_leaves_one_unqueried_night_on_each_side_of_the_exposed_domains():
    rule = SelectionRule()
    assert (rule.date_start_utc, rule.date_end_utc) == ("2020-02-02", "2021-12-30")

    def keys(start, end_exclusive):  # night keys of every possible observing hour (02:00-14:00 UTC) in [start, end_exclusive)
        t0, t1 = Time(start + "T00:00:00", scale="utc").jd, Time(end_exclusive + "T00:00:00", scale="utc").jd
        return {palomar_night_key(t0 + d + h / 24.0) for d in range(int(t1 - t0)) for h in range(2, 15)}

    new = keys("2020-02-02", "2021-12-31")  # the UTC dates the selection admits
    phase5 = keys("2019-02-01", "2020-02-01")  # Phase-05 population, UTC < 2020-02-01
    development = keys("2022-01-01", "2026-01-01")  # 2022-2023 and 2024-2025 development pools
    assert not new & phase5 and not new & development
    assert (min(new) > max(phase5)) and (max(new) < min(development))
    gap_start = (Time(min(new) + "T12:00:00").jd - Time(max(phase5) + "T12:00:00").jd)
    gap_end = (Time(min(development) + "T12:00:00").jd - Time(max(new) + "T12:00:00").jd)
    assert gap_start == 2 and gap_end == 2  # exactly one whole unqueried night key between each pair


def test_metadata_chunks_cover_exactly_the_new_domain():
    chunks = metadata.jd_chunks(SelectionRule())
    assert chunks[0][0] == pytest.approx(Time("2020-02-02T00:00:00").jd) and chunks[-1][1] == pytest.approx(Time("2021-12-31T00:00:00").jd)
    assert len(chunks) == 24 and all(a[1] == b[0] for a, b in zip(chunks, chunks[1:], strict=False))
