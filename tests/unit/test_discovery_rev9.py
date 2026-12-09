"""Revision 9: exact selection, per-exposure truth cones, five-exposure semantics, shared capacity bound.

Synthetic data only: no network, no 2024-2025 metadata, pixels or truth."""

import itertools
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from astropy.wcs import WCS
from discovery_synthetic import make_wcs, make_window, votable
from test_discovery_execution import _execute, _fixture
from test_discovery_selection import _loose, _meta

from indoria.discovery import (
    acceptance,
    acquisition,
    execution,
    finalization,
    frontend_a,
    frontend_b,
    roster,
    scoring,
    window_exec,
    windows,
)
from indoria.discovery.config import FROZEN
from indoria.discovery.roster import Item, SelectorFailure, select_roster
from indoria.discovery.selection import select_windows
from indoria.discovery.truth import KnownObject, WindowTruth
from indoria.discovery.truth_provider import FOOTPRINT_MARGIN_DEG, SkybotTruthProvider
from indoria.errors import CapacityError


# ===================================================================================== A. exact selection ====
def _brute(items, quotas, field_cap=1, night_cap=1):
    """Reference definition: over every subset, (max distinct cells, lexicographically smallest rank list)."""
    best = None
    for combo in itertools.combinations(range(len(items)), sum(quotas)):  # lexicographic order
        its = [items[i] for i in combo]
        if any(sum(i.stratum == g for i in its) != q for g, q in enumerate(quotas)):
            continue
        if max(Counter(i.field for i in its).values(), default=0) > field_cap or max(Counter(i.night for i in its).values(), default=0) > night_cap:
            continue
        d = len({(i.stratum, i.cell) for i in its})
        if best is None or d > best[0]:
            best = (d, list(combo))
    return best


@pytest.mark.parametrize("caps", [(1, 1), (2, 1)])
def test_selector_equals_the_brute_force_definition_on_random_small_instances(caps):
    rng = np.random.default_rng(90 + caps[0])
    feasible = infeasible = 0
    for _ in range(150):
        n = int(rng.integers(3, 13))
        items = [Item(str(rng.integers(0, 6)), str(rng.integers(0, 6)), int(rng.integers(0, 3)), (int(rng.integers(0, 2)), int(rng.integers(0, 2))))
                 for _ in range(n)]
        quotas = tuple(int(x) for x in rng.integers(0, 3, 3))
        if sum(quotas) == 0:
            continue
        want = _brute(items, quotas, *caps)
        got = select_roster(items, quotas, field_cap=caps[0], night_cap=caps[1])
        if want is None:
            infeasible += 1
            assert got["feasible"] is False and got["chosen"] == []
            sizes = [len(c) for k in range(sum(quotas) + 1) for c in itertools.combinations(range(n), k)
                     if all(sum(items[i].stratum == g for i in c) <= q for g, q in enumerate(quotas))
                     and max(Counter(items[i].field for i in c).values(), default=0) <= caps[0]
                     and max(Counter(items[i].night for i in c).values(), default=0) <= caps[1]]
            assert got["max_selectable"] == max(sizes) < sum(quotas)
        else:
            feasible += 1
            assert got["feasible"] and (got["cells_covered"], got["chosen"]) == want
    assert feasible > 20 and infeasible > 20


def test_a_feasible_allocation_that_greedy_selection_misses_is_found_and_quota_outranks_diversity():
    # greedy takes item 0 (best rank, a new cell) and strands stratum 1; the only feasible roster skips it
    items = [Item("f1", "n1", 0, (1, 1)), Item("f2", "n2", 0, (0, 0)), Item("f1", "n3", 1, (0, 0))]
    got = select_roster(items, (1, 1))
    assert got["feasible"] and got["chosen"] == [1, 2] and got["cells_covered"] == 2
    # diversity outranks rank order but never feasibility
    items = [Item("a", "a", 0, (0, 0)), Item("b", "b", 0, (0, 0)), Item("c", "c", 0, (1, 0))]
    assert select_roster(items, (2,))["chosen"] == [0, 2]


def test_roster_does_not_depend_on_row_order_and_is_a_function_of_the_seed():
    rows = _meta(seed=11, fields=500)
    a = select_windows(rows, "seed-9", _loose())
    shuffled = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))]
    assert select_windows(shuffled, "seed-9", _loose()) == a and a["status"] == "SELECTED"
    assert a["selector"]["method_id"] == roster.METHOD_ID and a["selector"]["diversity_cells_covered"] >= 12
    assert all(len(w["exposure_ids"]) == 5 for w in a["windows"])


@pytest.mark.parametrize("status", [1, 3, 4])  # limit reached / unbounded / other: never "infeasible"
def test_an_uncertified_solver_status_is_a_selector_failure_not_a_shortfall(monkeypatch, status):
    class Result:
        def __init__(self):
            self.status, self.x, self.message = status, None, "synthetic"

    monkeypatch.setattr(roster, "milp", lambda *a, **k: Result())
    with pytest.raises(SelectorFailure):
        select_windows(_meta(fields=60), "s", _loose())


def test_a_lying_infeasible_status_or_invalid_witness_is_caught(monkeypatch):
    real = roster.milp

    class Infeasible:
        status, x, message = 2, None, "synthetic"

    calls = []
    monkeypatch.setattr(roster, "milp", lambda *a, **k: Infeasible() if not calls.append(1) and len(calls) == 1 else real(*a, **k))
    with pytest.raises(SelectorFailure, match="contradiction"):
        select_roster([Item("a", "a", 0, (0,)), Item("b", "b", 0, (0,))], (2,))

    class Everything:
        status, message = 0, "synthetic"

        def __init__(self, n):
            self.x = np.ones(n)

    monkeypatch.setattr(roster, "milp", lambda objective, **k: Everything(len(objective)))
    with pytest.raises(SelectorFailure, match="witness"):
        select_roster([Item("a", "a", 0, (0,)), Item("a", "b", 0, (1,))], (1,))


def test_selector_failure_in_execute_is_a_retryable_pre_pixel_state_without_a_selection(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)

    def boom(*a, **k):
        raise SelectorFailure("synthetic solver failure")

    monkeypatch.setattr(execution, "select_windows", boom)
    receipt = _execute(tmp_path, body, products)
    out = tmp_path / "out"
    assert receipt["state"] == "PRE_PIXEL_SELECTOR_FAILURE" and receipt["status"] == "PRE_PIXEL_RETRYABLE" and receipt["retryable"] is True
    assert not (out / "selection").exists() and not (out / "windows").exists() and not (out / "EXECUTION-RECEIPT.json").exists()
    assert "SHORTFALL" not in (out / "audit.jsonl").read_text()


def test_an_overflowed_metadata_response_never_reaches_selection(tmp_path, monkeypatch):
    exposures, products, _ = _fixture(tmp_path)
    body = votable([], statuses=("OVERFLOW",))
    monkeypatch.setattr(execution, "select_windows", lambda *a, **k: pytest.fail("selection ran on uncertified metadata"))
    receipt = _execute(tmp_path, body, products)
    out = tmp_path / "out"
    assert receipt["state"] == "PRE_PIXEL_METADATA_UNAVAILABLE" and not (out / "selection").exists()
    assert [p.read_bytes() for p in (out / "metadata" / "raw").iterdir()] == [body]


# ================================================================================ D. truth footprint cones ====
def _header(shape, offset_arcsec):
    return make_wcs(shape, offset_arcsec=offset_arcsec).to_header_string(relax=True)


class _Exposure:
    def __init__(self, eid, mjd, shape, offset):
        self.exposure_id, self.midpoint_tai_mjd = eid, mjd
        self.image, self.wcs = np.zeros(shape), make_wcs(shape, offset_arcsec=offset)


def _separation(a, b):
    return scoring.sep_arcsec(a[0], a[1], b[0], b[1]) / 3600.0


def test_every_eligible_position_of_a_shifted_exposure_lies_inside_its_own_query_cone(tmp_path):
    shape = (3080, 3072)
    prepared = [_Exposure("e0", 61000.0, shape, (0.0, 0.0)), _Exposure("e1", 61000.006, shape, (900.0, -700.0))]  # a large pointing shift
    geometry = {"w": json.loads(json.dumps(window_exec._geometry_json(
        [type("P", (), {"exposure_id": e.exposure_id, "midpoint_tai_mjd": e.midpoint_tai_mjd, "image": e.image, "wcs": e.wcs})() for e in prepared])))}
    truth_windows = finalization.truth_windows_from_geometry(tmp_path, ["w"], geometry)
    provider = SkybotTruthProvider(truth_windows, lambda u, p: (204, b""), tmp_path / "raw")
    requests = provider.exposure_requests("w")
    old = truth_windows["w"]["exposures"][0]["cone"]  # revision 8 reused the first exposure's cone for every exposure
    missed_by_old_rule = 0
    for e, req in zip(prepared, requests, strict=True):
        params = dict((k, v) for k, v in req["params"])
        centre, radius = (float(params["RA"]), float(params["DEC"])), float(params["SR"])
        xs, ys = np.meshgrid(np.linspace(20, shape[1] - 20.001, 25), np.linspace(20, shape[0] - 20.001, 25))
        ra, dec = e.wcs.pixel_to_world_values(xs.ravel(), ys.ravel())
        ok = truth_windows["w"]["exposures"][int(e.exposure_id[1])]["footprint_ok"]
        for r, d in zip(ra, dec, strict=True):
            if not ok(r, d):
                continue
            assert _separation(centre, (r, d)) <= radius - FOOTPRINT_MARGIN_DEG + 1e-6
            missed_by_old_rule += _separation(old["center"], (r, d)) > old["radius_deg"] + FOOTPRINT_MARGIN_DEG
    assert missed_by_old_rule > 0


@pytest.mark.parametrize("damage", [lambda c: None, lambda c: {**c, "radius_deg": c["radius_deg"] * 0.9},
                                    lambda c: {**c, "center": [c["center"][0] + 0.1, c["center"][1]]}, lambda c: {"error": "no cone"},
                                    lambda c: {**c, "radius_deg": float("nan")}, lambda c: {**c, "radius_deg": 5.0}])
def test_an_exposure_without_a_demonstrably_covering_cone_is_never_queried_or_certified(tmp_path, damage):
    shape = (600, 700)
    exps = []
    for k in range(2):
        header = _header(shape, (30.0 * k, 0.0))
        cone = windows.sealed_exposure_geometry(header, shape)
        exps.append({"exposure_id": f"e{k}", "midpoint_tai_mjd": 61000.0 + k * 0.006, "midpoint_utc": f"2022-03-01T0{k}:00:00.000",
                     "shape": list(shape), "wcs_header": header, "truth_cone": cone if k == 0 else damage(cone)})
    calls = []
    provider = SkybotTruthProvider(finalization.truth_windows_from_geometry(tmp_path, ["w"], {"w": {"exposures": exps}}),
                                   lambda u, p: calls.append(1) or (200, b"[]"), tmp_path / "raw", sleep=lambda s: None)
    truth = provider.query("w")
    assert truth.coverage_complete is False and len(calls) <= 1
    assert any("footprint_coverage_not_guaranteed" in f["error"] and f["label"] == "e1" for f in truth.coverage_certificate["failures"])


def test_a_wcs_that_cannot_be_evaluated_has_no_cone():
    broken = WCS(naxis=2)
    broken.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    broken.wcs.crval, broken.wcs.crpix, broken.wcs.cdelt = [150.0, 20.0], [1.0, 1.0], [1.0, 1.0]  # a degree per pixel
    with pytest.raises(windows.FootprintCoverageError):
        windows.footprint_cone(broken, (600, 700))


# ================================================================================ B. five-exposure semantics ====
def _known(positions):
    return KnownObject("k", "numbered_asteroid", "1", positions, 18.0, 0.1)


def _five(present):
    ids = [f"e{k}" for k in range(5)]
    truth = WindowTruth("w", (), {e: 61000.0 + k * 8 / 1440 for k, e in enumerate(ids)}, {"k": {e: i in present for i, e in enumerate(ids)}})
    return truth, _known({e: (150.0 + 0.001 * k, 20.0) for k, e in enumerate(ids)}), ids


def test_five_exposure_eligibility_tolerates_one_miss_only_while_the_span_survives():
    assert FROZEN.linking.min_members == 4
    for missing in range(5):  # at an 8-minute cadence any single miss keeps >= 4 appearances and >= 20 minutes
        truth, obj, _ = _five(set(range(5)) - {missing})
        assert scoring.object_eligibility(obj, truth).reason_ineligible is None
    truth, obj, _ = _five({0, 1, 2})
    assert scoring.object_eligibility(obj, truth).reason_ineligible == "fewer_than_4_footprint_appearances"
    truth, obj, ids = _five(set(range(5)))
    assert scoring.object_eligibility(obj, truth, set(ids[:3])).reason_ineligible == "fewer_than_4_footprint_appearances"


def test_default_synthetic_window_and_leave_one_out_use_five_frames():
    exposures, _ = make_window(n_stars=5, shape=(200, 200))
    assert len(exposures) == 5 and FROZEN.registration.min_reference_frames == 3  # four other frames: one may be bad per pixel


# ================================================================================ F. shared detection ceiling ====
LOW = replace(FROZEN, tiling=replace(FROZEN.tiling, max_detections_per_exposure=0))


def test_both_arms_raise_the_typed_capacity_error_and_p4_reports_it(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)
    paths = {e.exposure_id: p for e, p in zip(exposures, sorted(products.glob("*scimrefdiffimg*")), strict=True)}
    with pytest.raises(CapacityError, match="per_exposure"):
        frontend_a.run_arm_a(exposures, LOW, link=False)
    with pytest.raises(CapacityError, match="per_exposure"):
        frontend_b.run_arm_b(exposures, paths, LOW, link=False)
    monkeypatch.setattr(window_exec, "run_arm_a", lambda prepared: frontend_a.run_arm_a(prepared, LOW))
    monkeypatch.setattr(window_exec, "run_arm_b", lambda prepared, d, **kw: frontend_b.run_arm_b(prepared, d, LOW, **kw))
    from test_discovery_rev6 import _window

    window = _window(body)
    out = tmp_path / "run"
    window_exec.execute_window(window, "s" * 64, out, acquisition.fixture_fetcher(products))
    for arm in "AB":
        payload = json.loads((out / "sealed" / f"{window['window_id']}.{arm}.sealed.json").read_text())
        assert payload["status"] == "FAILED" and payload["failure"]["class"] == "CAPACITY_FAILURE"
        cls = payload["failure"]["class"]
        record = acceptance.WindowRecord(window["window_id"], "FAILED", failure_class=cls, capacity_error=cls in acceptance.CAPACITY_CLASSES)
        gate = acceptance.p4(acceptance.ArmEvidence(arm, [record], 1, True))
        assert gate["outcome"] == acceptance.FAIL and gate["detail"]["capacity_failures"] == [window["window_id"]]
