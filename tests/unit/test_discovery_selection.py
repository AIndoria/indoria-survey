import numpy as np

from indoria.discovery.selection import SelectionRule, select_windows


def _meta(seed=0, fields=400):
    rng = np.random.default_rng(seed)
    rows, exp = [], 100000
    for f in range(fields):
        ra, dec = rng.uniform(0, 360), rng.uniform(-30, 60)
        night = f"2022-{1 + f % 12:02d}-{1 + (f * 7) % 27:02d}"
        base = 2459800.0 + f * 0.9
        for k in range(6):
            exp += 1
            rows.append({"expid": str(exp), "field": str(f), "ccdid": "3", "qid": "2", "filtercode": "zr", "imgtypecode": "o",
                         "infobits": "0", "seeing": f"{rng.uniform(1.7, 3.5):.3f}", "maglimit": f"{rng.uniform(19.8, 20.8):.3f}",
                         "obsjd": f"{base + k * 0.0055:.6f}", "obsdate": night, "ra": f"{ra:.5f}", "dec": f"{dec:.5f}",
                         "filefracday": f"2022{f:010d}{k}"})
    return rows


def _loose():
    return SelectionRule(max_abs_ecliptic_latitude_deg=90.0)


def test_selection_is_deterministic_and_seed_dependent():
    rows = _meta()
    a = select_windows(rows, "seed-1", _loose())
    b = select_windows(list(reversed(rows)), "seed-1", _loose())
    c = select_windows(rows, "seed-2", _loose())
    assert [w["window_id"] for w in a["windows"]] == [w["window_id"] for w in b["windows"]]
    assert [w["window_id"] for w in a["windows"]] != [w["window_id"] for w in c["windows"]]
    assert len(a["windows"]) == 12 and a["shortfall"] == 0 and a["status"] == "SELECTED"


def test_selection_covers_diversity_and_respects_exclusions_and_limits():
    rows = _meta(seed=3, fields=600)
    out = select_windows(rows, "s", _loose())
    gal = [w["strata"]["galactic"] for w in out["windows"]]
    assert sorted(gal) == [0] * 4 + [1] * 4 + [2] * 4
    assert len({w["field"] for w in out["windows"]}) == 12 and len({w["night"] for w in out["windows"]}) == 12
    assert len({tuple(sorted(w["strata"].items())) for w in out["windows"]}) >= 4
    banned = {e for w in out["windows"][:5] for e in w["exposure_ids"]}
    again = select_windows(rows, "s", _loose(), excluded_exposure_ids=banned)
    assert not banned & {e for w in again["windows"] for e in w["exposure_ids"]}


def test_selection_filters_use_metadata_only_and_ecliptic_constraint_binds():
    rows = _meta(seed=5, fields=300)
    strict = select_windows(rows, "s", SelectionRule(max_abs_ecliptic_latitude_deg=10.0, n_windows=12))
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
    assert out["stratum_counts_selected"]["0"] < 4
