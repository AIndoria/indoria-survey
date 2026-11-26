"""Truth/candidate separation, scoring semantics and legacy-defect regression tests."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from indoria.discovery import frontend_a, frontend_b, scoring
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.sealing import TruthGate, TruthSeparationError, seal_arm_output
from indoria.discovery.truth import KnownObject, WindowTruth

SRC = Path(__file__).resolve().parents[2] / "src" / "indoria"
DISCOVERY_SIDE = ["config", "extraction", "differencing", "frontend_a", "frontend_b", "linker", "tiling", "windows", "records",
                  "registration", "seal_io", "window_exec", "window_worker", "packet"]
FORBIDDEN = {"httpx", "socket", "requests", "urllib", "indoria.discovery.truth", "indoria.discovery.scoring",
             "indoria.discovery.sealing", "indoria.benchmark", "indoria.phase05", "indoria.phase04"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{a.name}" for a in node.names)
    return found


@pytest.mark.parametrize("module", DISCOVERY_SIDE)
def test_discovery_modules_import_no_truth_network_or_scoring_code(module):
    imported = _imports(SRC / "discovery" / f"{module}.py")
    bad = {i for i in imported for f in FORBIDDEN if i == f or i.startswith(f + ".")}
    assert not bad, bad


def test_discovery_entry_point_accepts_no_truth_like_parameter():
    names = set(inspect.signature(frontend_a.run_arm_a).parameters)
    assert names == {"prepared", "cfg", "link"}


def test_arm_b_entry_point_accepts_only_products_not_truth():
    assert set(inspect.signature(frontend_b.run_arm_b).parameters) == {"prepared", "diff_paths", "cfg", "link", "diff_reasons"}


def test_acquisition_may_reach_only_the_irsa_archive_host():
    from indoria.discovery import acquisition
    assert acquisition.ALLOWED_HOST == "irsa.ipac.caltech.edu"
    rec = acquisition.http_fetcher()("https://ssp.imcce.fr/anything", Path("/tmp/x"), "science")
    assert rec["outcome"] == "INVALID" and rec["reason"] == "host_not_allowed" and rec["attempts"] == []


def test_importing_the_discovery_path_never_loads_truth_modules():
    code = (
        "import sys, indoria.discovery.window_worker, indoria.discovery.frontend_a, indoria.discovery.frontend_b, indoria.discovery.windows;"
        "bad=[m for m in sys.modules if m.startswith(('indoria.discovery.truth','indoria.discovery.scoring',"
        "'indoria.discovery.sealing','indoria.discovery.execution','indoria.discovery.acceptance','indoria.discovery.truth_provider','indoria.benchmark','indoria.phase05'))];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]", out


def _payload(arm="A", window="w1"):
    return {"arm": arm, "window_id": window, "config_sha256": "c" * 64, "detections": [], "candidates": []}


class _Provider:
    def __init__(self):
        self.calls = []

    def query(self, window_id):
        self.calls.append(window_id)
        return {"window": window_id}


def _manifest():
    return {"windows": [{"window_id": "w1"}, {"window_id": "w2"}]}


def test_truth_stays_closed_until_every_arm_of_every_window_is_sealed(tmp_path):
    manifest = _manifest()
    sel = sha256_text(canonical(manifest))
    gate, provider = TruthGate(tmp_path, manifest), _Provider()
    seal_arm_output(tmp_path, "A", "w1", _payload("A", "w1"), sel)
    with pytest.raises(TruthSeparationError):
        gate.open(provider)
    seal_arm_output(tmp_path, "B", "w1", _payload("B", "w1"), sel)
    seal_arm_output(tmp_path, "A", "w2", _payload("A", "w2"), sel)
    with pytest.raises(TruthSeparationError):
        gate.open(provider)
    assert provider.calls == []
    seal_arm_output(tmp_path, "B", "w2", _payload("B", "w2"), sel)
    assert gate.open(provider) == {"w1": {"window": "w1"}, "w2": {"window": "w2"}}
    assert provider.calls == ["w1", "w2"]


def test_tampering_with_a_sealed_arm_closes_the_gate(tmp_path):
    manifest = {"windows": [{"window_id": "w1"}]}
    sel = sha256_text(canonical(manifest))
    for arm in "AB":
        seal_arm_output(tmp_path, arm, "w1", _payload(arm), sel)
    sealed = tmp_path / "w1.A.sealed.json"
    sealed.chmod(0o644)
    sealed.write_text(canonical({**_payload("A"), "candidates": [{"candidate_id": "x"}]}))
    provider = _Provider()
    with pytest.raises(TruthSeparationError):
        TruthGate(tmp_path, manifest).open(provider)
    assert provider.calls == []


def test_seals_from_another_selection_are_refused_and_overwrite_is_blocked(tmp_path):
    manifest = {"windows": [{"window_id": "w1"}]}
    for arm in "AB":
        seal_arm_output(tmp_path, arm, "w1", _payload(arm), "0" * 64)
    with pytest.raises(TruthSeparationError):
        TruthGate(tmp_path, manifest).open(_Provider())
    with pytest.raises(TruthSeparationError):
        seal_arm_output(tmp_path, "A", "w1", _payload("A"), "0" * 64)


# ---------------------------------------------------------------- scoring semantics ----------
def _det(i, exp, ra, dec, *, eligible=True):
    return {"detection_id": i, "exposure_id": exp, "ra_deg": ra, "dec_deg": dec, "eligible": eligible}


def _window(n_exp=5):
    exposures = {f"e{k}": 61000.0 + 10 * k / 1440.0 for k in range(n_exp)}
    return exposures


def _track_payload(window, positions, *, ids_prefix="t", flag_ineligible=()):
    dets, members, times = [], [], []
    for k, (e, (ra, dec)) in enumerate(positions.items()):
        did = f"{ids_prefix}{k}"
        dets.append(_det(did, e, ra, dec, eligible=k not in flag_ineligible))
        members.append(did)
        times.append(window[e])
    cand = {"candidate_id": f"c-{ids_prefix}", "member_detection_ids": members, "member_times_tai_mjd": times}
    return dets, cand


def _truth(window_id, exposures, objects):
    inside = {o.key: {e: True for e in exposures} for o in objects}
    return WindowTruth(window_id, tuple(objects), exposures, inside, ("test",), True, {"certified": True})


def _obj(key, kind, v, start, step, exposures):
    pos = {e: (150.0 + start + step * k, 20.0) for k, e in enumerate(exposures)}
    return KnownObject(key, kind, key, pos, v, "test", 1.0)


def test_known_object_kinds_are_validated_and_recovered():
    ex = _window()
    objs = [_obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex),
            _obj("prov:2", "provisional_asteroid", 19.5, 0.1, 1e-3, ex),
            _obj("comet:3", "comet", 18.0, 0.2, 1e-3, ex)]
    with pytest.raises(ValueError):
        KnownObject("x", "ufo", "x", {})
    dets, cands = [], []
    for o in objs[:2]:
        d, c = _track_payload(ex, o.positions, ids_prefix=o.key)
        dets += d
        cands.append(c)
    payload = {"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": dets, "candidates": cands}
    score = scoring.score_window(payload, _truth("w", ex, objs))
    rec = {o["key"]: o["recovered_by_candidate"] for o in score["objects"]}
    assert rec["num:1"] and rec["prov:2"] and rec["comet:3"] is None
    tiers = {o["key"]: o["tier"] for o in score["objects"]}
    assert tiers == {"num:1": "bright", "prov:2": "intermediate", "comet:3": "bright"}
    summary = scoring.summarize([score])
    assert summary["bright_eligible_objects"] == 2 and summary["bright_recovered"] == 1
    assert summary["by_kind_eligible"] == {"comet": 1, "numbered_asteroid": 1, "provisional_asteroid": 1}


def test_unmatched_candidates_are_counted_in_every_window_not_only_one():
    """Phase-03 scorer defect: a leaked loop variable zeroed unmatched counts in all but one window."""
    ex = _window()
    scores = []
    for w in ("w-a", "w-b", "w-c"):
        obj = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex)
        d, c = _track_payload(ex, obj.positions, ids_prefix="k")
        far = {e: (151.0 + 1e-3 * k, 21.0) for k, e in enumerate(ex)}  # nowhere near any known object
        d2, c2 = _track_payload(ex, far, ids_prefix="u")
        scores.append(scoring.score_window({"arm": "A", "window_id": w, "usable_exposure_ids": list(ex), "detections": d + d2, "candidates": [c, c2]},
                                           _truth(w, ex, [obj])))
    assert [s["candidates_unresolved"] for s in scores] == [1, 1, 1]
    assert scoring.summarize(scores)["candidates_unresolved"] == 3


def test_legacy_phase03_scorer_defect_is_still_present_for_reproducibility():
    text = (SRC / "benchmark" / "score.py").read_text()
    assert "if cases and case is cases[0]" in text, "historical code must stay byte-reproducible"
    new_text = (SRC / "discovery" / "scoring.py").read_text()
    assert "cases[0]" not in new_text.replace('"""', "").split("def score_window")[1]


def test_raw_and_eligible_metrics_are_distinct_and_named_for_what_they_count():
    ex = _window()
    obj = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex)
    d, c = _track_payload(ex, obj.positions, ids_prefix="k", flag_ineligible=(0, 1))
    score = scoring.score_window({"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": d, "candidates": [c]},
                                 _truth("w", ex, [obj]))
    row = score["objects"][0]
    assert row["raw_extraction_appearances"] == 5
    assert row["eligible_unsuppressed_detection_appearances"] == 3
    summary = scoring.summarize([score])
    assert summary["raw_extraction_appearance_fraction"] == 1.0
    assert summary["eligible_unsuppressed_detection_appearance_fraction"] == pytest.approx(0.6)
    assert not any("completeness_raw" in key for key in summary)
    legacy = (SRC / "experiments" / "tier_a.py").read_text()
    assert 'd["eligible"]' in legacy and "detection_completeness_raw" in legacy  # reproducible legacy


def test_ineligible_objects_are_reported_not_dropped():
    ex = _window()
    short = _obj("num:9", "numbered_asteroid", 17.0, 0.0, 1e-3, {k: v for k, v in list(ex.items())[:3]})
    truth = WindowTruth("w", (short,), ex, {"num:9": {e: True for e in ex}}, ("test",), True, {"certified": True})
    score = scoring.score_window({"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": [], "candidates": []}, truth)
    assert score["objects"][0]["eligible"] is False
    assert score["objects"][0]["ineligible_reason"] == "fewer_than_4_footprint_appearances"
    assert scoring.summarize([score])["known_objects_ineligible"] == 1


def test_tracklet_must_meet_purity_and_span_to_count_as_a_recovery():
    ex = _window()
    obj = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex)
    # four members but only two near the object: purity 0.5 -> not a recovery
    d, c = _track_payload(ex, obj.positions, ids_prefix="k")
    for k in (2, 3, 4):
        d[k]["ra_deg"] += 0.05
    score = scoring.score_window({"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": d, "candidates": [c]}, _truth("w", ex, [obj]))
    assert score["objects"][0]["recovered_by_candidate"] is None
    assert json.dumps(score)  # JSON-serialisable


# ---------------------------------------------------------------- amended semantics -------------
def test_truth_coverage_never_defaults_to_complete():
    assert WindowTruth("w", ()).coverage_complete is False


def test_false_four_member_tracklet_with_one_accidental_overlap_stays_unresolved():
    ex = _window()
    obj = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex)
    far = {e: (151.0 + 1e-3 * k, 21.0) for k, e in enumerate(ex)}
    d, c = _track_payload(ex, far, ids_prefix="u")
    # exactly one member lands within 2 arcsec of the known object at its epoch
    first = next(iter(ex))
    d[0]["ra_deg"], d[0]["dec_deg"] = obj.positions[first][0] + 0.0002, obj.positions[first][1]
    score = scoring.score_window({"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": d, "candidates": [c]},
                                 _truth("w", ex, [obj]))
    assert score["candidates_matched_known"] == 0 and score["candidates_unresolved"] == 1
    assert score["partial_overlap_candidate_ids"] == [c["candidate_id"]]
    assert score["unresolved_breakdown"]["partial_known_object_overlap"] == 1
    assert scoring.summarize([score])["candidates_partial_overlap"] == 1


def test_duplicate_conflicting_candidates_around_one_object_leave_one_unresolved():
    ex = _window()
    obj = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex)
    d1, c1 = _track_payload(ex, obj.positions, ids_prefix="a")
    d2, c2 = _track_payload(ex, obj.positions, ids_prefix="b")
    score = scoring.score_window({"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": d1 + d2, "candidates": [c1, c2]},
                                 _truth("w", ex, [obj]))
    assert score["candidates_matched_known"] == 1 and score["candidates_unresolved"] == 1
    assert score["unresolved_breakdown"]["qualifying_but_unassigned_conflict"] == 1
    assert len(score["qualifying_unassigned_candidate_ids"]) == 1




def test_object_eligibility_is_projected_onto_the_arms_usable_exposures():
    ex = {f"e{k}": 61000.0 + 10 * k / 1440.0 for k in range(6)}
    obj = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-3, ex)
    truth = _truth("w", ex, [obj])
    keys = list(ex)
    for usable, eligible in (((0, 1, 2, 3, 4, 5), True), ((0, 1, 2, 3, 4), True), ((0, 1, 2, 3), True), ((0, 1, 2), False)):
        score = scoring.score_window({"arm": "B", "window_id": "w", "usable_exposure_ids": [keys[i] for i in usable],
                                      "detections": [], "candidates": []}, truth)
        row = score["objects"][0]
        assert row["eligible"] is eligible and row["footprint_appearances"] == len(usable)
    # four usable exposures spanning under 20 minutes are ineligible even though the full window is not
    short = {f"s{k}": 61000.0 + 4 * k / 1440.0 for k in range(6)}
    o2 = _obj("num:2", "numbered_asteroid", 17.0, 0.0, 1e-3, short)
    t2 = _truth("w2", short, [o2])
    s2 = scoring.score_window({"arm": "B", "window_id": "w2", "usable_exposure_ids": list(short)[:4], "detections": [], "candidates": []}, t2)
    assert s2["objects"][0]["ineligible_reason"] == "span_below_20_min"


def test_rate_gate_uses_usable_exposures_only():
    ex = {f"e{k}": 61000.0 + 10 * k / 1440.0 for k in range(6)}
    slow = _obj("num:1", "numbered_asteroid", 17.0, 0.0, 1e-6, ex)  # essentially stationary
    truth = _truth("w", ex, [slow])
    s = scoring.score_window({"arm": "A", "window_id": "w", "usable_exposure_ids": list(ex), "detections": [], "candidates": []}, truth)
    assert s["objects"][0]["ineligible_reason"] == "rate_outside_0.3_30_arcsec_min"
