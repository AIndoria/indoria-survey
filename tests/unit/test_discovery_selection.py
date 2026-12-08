import numpy as np

from indoria.discovery.selection import SelectionRule, select_windows


def _meta(seed=0, fields=400):
    rng = np.random.default_rng(seed)
    rows, exp = [], 100000
    for f in range(fields):
        ra, dec = rng.uniform(0, 360), rng.uniform(-30, 60)
        night = f"2022-{1 + f % 12:02d}-{1 + (f * 7) % 27:02d}"
        base = 2459800.0 + f * 0.9
        for k in range(5):
            exp += 1
            rows.append({"expid": str(exp), "field": str(f), "ccdid": "3", "qid": "2", "filtercode": "zr", "imgtypecode": "o",
                         "infobits": "0", "seeing": f"{rng.uniform(1.7, 3.5):.3f}", "maglimit": f"{rng.uniform(19.8, 20.8):.3f}",
                         "obsjd": f"{base + k * 0.0055:.6f}", "obsdate": night, "ra": f"{ra:.5f}", "dec": f"{dec:.5f}",
                         "filefracday": f"2022{f:010d}{k}"})
    return rows


DEV_DOMAIN = {"date_start_utc": "2022-01-01", "date_end_utc": "2023-12-31"}  # synthetic rows are dated in the development domain


def _loose(**kw):
    return SelectionRule(**{**DEV_DOMAIN, "max_abs_ecliptic_latitude_deg": 90.0, **kw})


def test_selection_is_deterministic_and_seed_dependent():
    rows = _meta()
    a = select_windows(rows, "seed-1", _loose())
    b = select_windows(list(reversed(rows)), "seed-1", _loose())
    c = select_windows(rows, "seed-2", _loose())
    assert [w["window_id"] for w in a["windows"]] == [w["window_id"] for w in b["windows"]]
    assert [w["window_id"] for w in a["windows"]] != [w["window_id"] for w in c["windows"]]
    assert len(a["windows"]) == 24 and a["shortfall"] == 0 and a["status"] == "SELECTED"


def test_selection_covers_diversity_and_respects_exclusions_and_limits():
    rows = _meta(seed=3, fields=600)
    out = select_windows(rows, "s", _loose())
    gal = [w["strata"]["galactic"] for w in out["windows"]]
    assert sorted(gal) == [0] * 4 + [1] * 4 + [2] * 16  # revision 9: exactly 4 / 4 / 16
    assert len({w["field"] for w in out["windows"]}) == 24 and len({w["night"] for w in out["windows"]}) == 24
    assert len({tuple(sorted(w["strata"].items())) for w in out["windows"]}) >= 4
    banned = {e for w in out["windows"][:5] for e in w["exposure_ids"]}
    again = select_windows(rows, "s", _loose(), excluded_exposure_ids=banned)
    assert not banned & {e for w in again["windows"] for e in w["exposure_ids"]}


def test_selection_filters_use_metadata_only_and_ecliptic_constraint_binds():
    rows = _meta(seed=5, fields=300)
    strict = select_windows(rows, "s", _loose(max_abs_ecliptic_latitude_deg=10.0, n_windows=12, galactic_targets=(4, 4, 4)))
    assert all(abs(w["ecliptic_latitude_deg"]) <= 10.0 for w in strict["windows"])
    assert strict["uses_pixels"] is False and strict["uses_catalogs_or_truth"] is False
    bad = [dict(r, infobits="1") for r in rows]
    assert select_windows(bad, "s", _loose())["windows"] == []


def test_shortfall_stops_inconclusive_without_backfilling_another_stratum():
    rows = _meta(seed=9, fields=40)
    out = select_windows(rows, "s", _loose())
    if out["status"] == "SELECTED":  # make the shortfall certain: forbid every low-latitude window
        rows = [r for r in rows if abs(__import__("indoria.discovery.selection", fromlist=["x"]).galactic_b_deg(float(r["ra"]), float(r["dec"]))) >= 10.0]
        out = select_windows(rows, "s", _loose())
    assert out["status"] == "SELECTION_SHORTFALL_INCONCLUSIVE" and out["windows"] == [] and out["shortfall"] > 0
    assert out["selector"]["infeasibility_certificate"]["max_windows_per_stratum_alone"]["0"] == 0


def test_frozen_rule_is_24_windows_of_five_4_4_16_and_any_shortfall_fails_before_pixels():
    rule = SelectionRule()
    assert rule.n_windows == 24 and rule.window_exposures == 5 and rule.galactic_targets == (4, 4, 16) and\
        (rule.date_start_utc, rule.date_end_utc) == ("2020-02-02", "2021-12-30") and rule.max_abs_ecliptic_latitude_deg == 15.0 and rule.max_windows_per_field == 1 and rule.max_windows_per_night == 1
    rows = _meta(seed=3, fields=600)
    full = select_windows(rows, "s", _loose())
    assert full["status"] == "SELECTED" and full["stratum_counts_selected"] == {"0": 4, "1": 4, "2": 16}
    # remove enough intermediate-latitude windows that only 3 remain: no backfill, no windows, INCONCLUSIVE before pixels
    from indoria.discovery.selection import galactic_b_deg

    mid = sorted({r["field"] for r in rows if 10.0 <= abs(galactic_b_deg(float(r["ra"]), float(r["dec"]))) < 25.0}, key=int)
    keep = set(mid[:3])
    rows2 = [r for r in rows if not (10.0 <= abs(galactic_b_deg(float(r["ra"]), float(r["dec"]))) < 25.0) or r["field"] in keep]
    short = select_windows(rows2, "s", _loose())
    assert short["status"] == "SELECTION_SHORTFALL_INCONCLUSIVE" and short["windows"] == [] and short["shortfall"] == 1 and short["selector"]["infeasibility_certificate"]["max_windows_per_stratum_alone"]["1"] == 3
    assert short["uses_pixels"] is False


def test_palomar_night_key_never_splits_a_night_at_the_jd_integer_rollover():
    from astropy.time import Time

    from indoria.discovery.selection import palomar_night_key

    # a winter Palomar night: evening 2022-12-20 02:00 UTC (18:00 PST) to dawn 13:40 UTC (05:40 PST); JD rolls at 12:00 UTC
    times = ["2022-12-21T02:00:00", "2022-12-21T08:00:00", "2022-12-21T11:59:30", "2022-12-21T12:00:30", "2022-12-21T13:40:00"]
    jds = [Time(t, scale="utc").jd for t in times]
    import math

    assert len({math.floor(j) for j in jds}) == 2  # the revision-5 key split this night in two
    assert {palomar_night_key(j) for j in jds} == {"2022-12-20"}
    assert palomar_night_key(Time("2022-12-21T20:00:00", scale="utc").jd) == "2022-12-21"  # boundary only near local noon
    # one-per-night: a window on each side of 12:00 UTC on the same Palomar night share one night key
    rows = []
    for k, start in enumerate(("2022-12-21T09:00:00", "2022-12-21T12:05:00")):
        for i in range(5):
            t = Time(Time(start, scale="utc").jd + i * 8.0 / 1440.0, format="jd", scale="utc")
            rows.append({"expid": f"{k}{i}", "field": str(500 + k), "ccdid": "3", "qid": "2", "filtercode": "zr", "imgtypecode": "o", "infobits": "0",
                         "seeing": "2.0", "maglimit": "20.5", "obsjd": f"{t.jd:.6f}", "obsdate": t.iso[:19], "ra": "10.0", "dec": "5.0",
                         "filefracday": f"20221221{k}{i:05d}"})
    from indoria.discovery.selection import build_candidate_windows

    wins = build_candidate_windows(rows, _loose(), set(), set())
    assert len(wins) == 2 and {w["night"] for w in wins} == {"2022-12-20"}
    picked = select_windows(rows, "s", _loose(n_windows=1, galactic_targets=(0, 0, 1)))
    assert picked["status"] == "SELECTED" and len(picked["windows"]) == 1
    two = select_windows(rows, "s", _loose(n_windows=2, galactic_targets=(0, 0, 2)))
    assert two["status"] == "SELECTION_SHORTFALL_INCONCLUSIVE"  # same Palomar night: only one window allowed
