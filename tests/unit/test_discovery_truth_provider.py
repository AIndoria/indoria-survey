"""Comprehensive truth provider: all classes, no truncation, provenance, honest coverage."""

import hashlib
import json

import pytest

from indoria.discovery.truth_provider import (
    ArtificialObjectProvider,
    SkybotTruthProvider,
    certify_response,
    classify,
    skybot_all_classes_params,
)

EXPOSURES = [{"exposure_id": f"e{k}", "midpoint_tai_mjd": 61000.0 + k * 0.006, "midpoint_utc": f"2022-03-0{1}T0{k}:00:00.000",
              "footprint_ok": (lambda ra, dec: True), "cone": {"center": (150.0, 20.0), "radius_deg": 0.61}} for k in range(6)]
GEOM = {"w": {"exposures": EXPOSURES}}


def row(name, num, ra, dec, cls="MB>Inner", v=19.0, err=0.2, **kw):
    r = {"Num": num, "Name": name, "RA (deg)": ra, "DEC (deg)": dec, "Class": cls, "VMag (mag)": v, "Err (arcsec)": err}
    r.update(kw)
    return r


def make_transport(rows_by_epoch, calls):
    def transport(url, params):
        p = dict(params)
        calls.append(p)
        epoch = p["TIME"][:-1]
        k = next(i for i, e in enumerate(EXPOSURES) if e["midpoint_utc"][:13] == epoch[:13])
        payload = rows_by_epoch(k)
        if payload is None:
            return 204, b""
        if isinstance(payload, tuple):
            return payload
        return 200, json.dumps(payload).encode()
    return transport


def provider(tmp_path, rows_by_epoch):
    calls = []
    return SkybotTruthProvider(GEOM, make_transport(rows_by_epoch, calls), tmp_path, sleep=lambda s: None), calls


def test_request_params_ask_for_every_object_class_at_the_footprint_covering_cone():
    from astropy.time import Time
    p = dict(skybot_all_classes_params(Time("2022-03-01T01:00:00", scale="utc"), 150.0, 20.0, 0.66))
    assert p["-objFilter"] == "111" and p["-observer"] == "I41" and p["-output"] == "all" and p["RESPONSEFORMAT"] == "json"


def test_all_classes_without_the_old_20_object_truncation(tmp_path):
    rows = lambda k: ([row(f"2020 A{i}", 1000 + i, 150.0 + 0.001 * i + 0.0001 * k, 20.0) for i in range(60)]
                      + [row(f"2021 B{i}", "", 150.1 + 0.001 * i, 20.1) for i in range(10)]
                      + [row("C/2020 F3 (NEOWISE)", "", 150.3, 20.3, cls="Comet", v=12.0)])
    prov, calls = provider(tmp_path, rows)
    truth = prov.query("w")
    kinds = {k: sum(1 for o in truth.objects if o.kind == k) for k in ("numbered_asteroid", "provisional_asteroid", "comet")}
    assert kinds == {"numbered_asteroid": 60, "provisional_asteroid": 10, "comet": 1} and len(calls) == 6
    assert truth.coverage_complete is True and truth.coverage_certificate["coverage_complete"] is True
    num = next(o for o in truth.objects if o.key == "num:1005")
    assert set(num.positions) == {e["exposure_id"] for e in EXPOSURES} and num.uncertainty_arcsec == 0.2


def test_raw_responses_are_hashed_and_stored_by_hash(tmp_path):
    prov, _ = provider(tmp_path, lambda k: [row("2020 A1", 1, 150.0, 20.0)])
    truth = prov.query("w")
    for r in truth.coverage_certificate["requests"]:
        data = (tmp_path / f"{r['sha256']}.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["sha256"] and r["status"] == 200


def test_a_failed_epoch_query_is_retained_and_coverage_is_not_complete(tmp_path):
    def rows(k):
        return (503, b"busy") if k == 3 else [row("2020 A1", 1, 150.0, 20.0)]
    prov, calls = provider(tmp_path, rows)
    truth = prov.query("w")
    assert truth.coverage_complete is False
    assert truth.coverage_certificate["failures"] and len(calls) > 6  # retried
    assert "e3" not in next(o for o in truth.objects).positions


def test_unparsable_response_and_unusable_row_make_coverage_incomplete(tmp_path):
    prov, _ = provider(tmp_path, lambda k: (200, b"<html>not json</html>") if k == 0 else [row("2020 A1", 1, 150.0, 20.0)])
    assert prov.query("w").coverage_complete is False
    prov, _ = provider(tmp_path / "b", lambda k: [row("bad", 2, "x", "y"), row("ok", 1, 150.0, 20.0)])
    t = prov.query("w")
    assert t.coverage_complete is False and any("unusable_row" in f["error"] for f in t.coverage_certificate["failures"])
    assert [o.key for o in t.objects] == ["num:1"]


def test_empty_cone_is_a_complete_empty_result_not_a_failure(tmp_path):
    prov, _ = provider(tmp_path, lambda k: None)
    truth = prov.query("w")
    assert truth.coverage_complete is True and truth.objects == ()


def test_classification_and_planets_are_not_movers(tmp_path):
    assert classify(row("2020 A1", 5, 1, 1))[:2] == ("numbered_asteroid", "num:5")
    assert classify(row("2020 A1", "", 1, 1))[:2] == ("provisional_asteroid", "prov:2020 A1")
    assert classify(row("P/2010 H2", "", 1, 1, cls="Comet"))[0] == "comet"
    prov, _ = provider(tmp_path, lambda k: [row("Mars", "", 150.0, 20.0, cls="Planet"), row("2020 A1", 1, 150.0, 20.0)])
    t = prov.query("w")
    assert [o.key for o in t.objects] == ["num:1"] and t.coverage_certificate["planets_or_other_excluded"]


def test_large_position_errors_are_reported_not_hidden(tmp_path):
    prov, _ = provider(tmp_path, lambda k: [row("2020 A1", "", 150.0, 20.0, err=5.0)])
    assert prov.query("w").coverage_certificate["positional_error_arcsec_gt_2"] == ["prov:2020 A1"]


def test_artificial_object_role_fails_to_not_checked_never_clear():
    out = ArtificialObjectProvider().check([{"candidate_id": "c1"}])
    assert out[0].status == "NOT_CHECKED" and out[0].status != "CLEAR"


def test_provider_module_never_imports_discovery_front_end_code():
    import ast
    from pathlib import Path
    import indoria.discovery.truth_provider as tp
    tree = ast.parse(Path(tp.__file__).read_text())
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {m for m in names if m.startswith("indoria.discovery") and m not in ("indoria.discovery.truth", "indoria.discovery.operations")}


# ------------------------------------------------------------------ identity must be unambiguous ----
def _incomplete_truth(tmp_path, rows):
    """Full path (fetch -> certify -> assemble) with ``rows`` returned for the first exposure only."""
    prov, _ = provider(tmp_path, lambda k: rows if k == 0 else None)
    truth = prov.query("w")
    assert truth.coverage_complete is False and truth.coverage_certificate["coverage_complete"] is False
    return truth


@pytest.mark.parametrize("number", [0, -3, "0", "-1", "abc", "5.0", 1.5, True])
def test_an_invalid_object_number_never_becomes_an_identity(tmp_path, number):
    truth = _incomplete_truth(tmp_path, [row("2020 A1", number, 150.0, 20.0), row("2020 B2", number, 150.2, 20.1)])
    assert truth.objects == ()


@pytest.mark.parametrize("name", ["", "   ", None, "-", "None", 7])
def test_rows_without_a_usable_designation_cannot_collapse_into_one_object(tmp_path, name):
    truth = _incomplete_truth(tmp_path, [row(name, None, 150.0, 20.0), row(name, "", 150.2, 20.1)])
    assert truth.objects == ()
    absent = row("x", None, 150.0, 20.0)
    del absent["Name"]
    for bad in (absent, row("C/", None, 150.0, 20.0, cls="Comet"), row(name, None, 150.0, 20.0, cls="Comet")):
        assert not certify_response(200, json.dumps([bad]).encode())["certified"]


@pytest.mark.parametrize("first, second", [
    (row("2020 A1", 5, 150.0, 20.0), row("2020 A1", 5, 150.2, 20.1)),
    (row("2020 A1", 5, 150.0, 20.0), row("other", "5", 150.0, 20.0)),
    (row("2020 C3", None, 150.0, 20.0), row("2020 C3 ", None, 150.0, 20.0, v=18.0)),
    (row("121P", None, 150.0, 20.0, cls="Comet"), row("121P", None, 150.3, 20.0, cls="Comet")),
])
def test_differing_rows_for_one_identity_leave_the_exposure_uncertified_and_choose_neither(tmp_path, first, second):
    truth = _incomplete_truth(tmp_path, [first, second, row("2021 Z9", None, 150.1, 20.0)])
    assert [o.key for o in truth.objects] == ["prov:2021 Z9"]
    assert any("conflicting_rows_for_identity" in f.get("error", "") for f in truth.coverage_certificate["failures"])


def test_rows_identical_in_every_field_are_one_object_and_are_counted(tmp_path):
    same = row("2020 A1", 5, 150.0, 20.0)
    prov, _ = provider(tmp_path, lambda k: [same, dict(same)])
    truth = prov.query("w")
    assert truth.coverage_complete is True and [o.key for o in truth.objects] == ["num:5"]
    assert len(truth.objects[0].positions) == len(EXPOSURES) and truth.coverage_certificate["exact_duplicate_rows_collapsed"] == len(EXPOSURES)
