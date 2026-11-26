"""Complete governed execution path exercised offline on a synthetic window (fixture mode)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from discovery_synthetic import make_window, seal_empty_adjudication, write_fits_products

from indoria.discovery import execution, finalization, metadata, review
from indoria.discovery.config import FROZEN
from indoria.discovery.selection import SelectionRule

MOVER = (500.0, 400.0, 7.0, 3.0, 9000.0)


def _freeze(tmp_path):
    package = {"configuration": {"sha256": FROZEN.sha256()}, "code": {"commit": "x"}, "selection": {"exclusion_manifest_sha256": "e"}}
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(package))
    return path


def _fixture(tmp_path, *, with_diff=True):
    exposures, _ = make_window(n_stars=150, seed=3, movers=[MOVER])
    products = tmp_path / "products"
    rows = write_fits_products(products, exposures)
    if not with_diff:
        for p in products.glob("*scimrefdiffimg*"):
            p.unlink()
    header = ",".join(metadata.COLUMNS)
    body = (header + "\n" + "\n".join(",".join(r[c] for c in metadata.COLUMNS) for r in rows)).encode()
    return exposures, products, body


def _skybot(exposures):
    def transport(url, params):
        p = dict(params)
        k = next(i for i, e in enumerate(exposures) if e.midpoint_tai_mjd and abs(
            __import__("astropy.time", fromlist=["Time"]).Time(p["TIME"][:-1], scale="utc").tai.mjd - e.midpoint_tai_mjd) < 1e-5)
        t = k * 8.0
        e = exposures[k]
        shift = (0.15 * k, -0.1 * k)
        x, y = MOVER[0] + MOVER[2] * t - shift[0] / 1.012 * -1.0, MOVER[1] + MOVER[3] * t - shift[1] / 1.012
        ra, dec = e.wcs.pixel_to_world_values(x, y)
        rows = [{"Num": 424242, "Name": "2001 XY", "RA (deg)": float(ra), "DEC (deg)": float(dec), "Class": "MB>Inner",
                 "VMag (mag)": 18.0, "Err (arcsec)": 0.1}]
        return 200, json.dumps(rows).encode()
    return transport


RULE = SelectionRule(date_start_utc="2025-11-01", date_end_utc="2025-11-30", n_windows=1, galactic_targets=(0, 0, 1),
                     max_abs_ecliptic_latitude_deg=90.0)
NO_EXCLUSIONS = {"exposure_ids": [], "field_nights": [], "sha256": "e"}


def _execute(tmp_path, body, products, *, freeze=None, auth=None, rule=RULE, offline=True, blind_review=True):
    return execution.run_execute(
        tmp_path / "out", freeze or _freeze(tmp_path), auth, metadata_transport=lambda u, p: (200, body),
        exposure_exclusions=NO_EXCLUSIONS, offline_fixture_root=products if offline else None, rule=rule, blind_review=blind_review)


def _run(tmp_path, body, products, exposures, *, freeze=None, auth=None, rule=RULE, offline=True):
    """execute -> (explicit review waiver) -> finalize."""
    receipt = _execute(tmp_path, body, products, freeze=freeze, auth=auth, rule=rule, offline=offline)
    if receipt.get("state") == "TERMINAL_SHORTFALL":
        return receipt
    review.waive_review(tmp_path / "out", reviewer="test", reason="unit test")
    seal_empty_adjudication(tmp_path / "out", freeze or _freeze(tmp_path))
    return finalization.finalize(tmp_path / "out", _skybot(exposures), freeze_path=freeze or _freeze(tmp_path))


@pytest.fixture(scope="module")
def executed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("exec")
    exposures, products, body = _fixture(tmp)
    receipt = _run(tmp, body, products, exposures)
    return tmp / "out", receipt, exposures


def test_complete_chain_runs_offline_and_every_stage_leaves_evidence(executed):
    out, receipt, _ = executed
    assert receipt["status"] == "EXECUTED" and receipt["mode"] == "offline_fixture"
    for rel in ("metadata/pool.json", "metadata/log.json", "selection/selection-manifest.json", "audit.jsonl", "acceptance-result.json",
                "EXECUTION-RECEIPT.json", "FILE-HASHES.json"):
        assert (out / rel).exists(), rel
    assert len(list((out / "metadata" / "raw").glob("*.csv"))) == 1
    sealed = sorted(p.name for p in (out / "sealed").iterdir())
    assert len([n for n in sealed if n.endswith(".sealed.json")]) == 2 and len([n for n in sealed if n.endswith(".seal.json")]) == 2


def test_truth_opens_only_after_every_arm_is_sealed_and_is_audited(executed):
    out, receipt, _ = executed
    audit = json.loads((out / "acceptance-result.json").read_text())["truth_audit"]
    assert audit["truth_calls_before_seals"] == 0 and audit["opened_after_all_seals"] is True and audit["truth_queries"] == 6  # one per exposure (rev 6)
    events = [json.loads(x) for x in (out / "audit.jsonl").read_text().splitlines()]
    kinds = [e["kind"] for e in events]
    assert kinds.index("truth_gate_opening") > max(i for i, k in enumerate(kinds) if k == "arm_seal_verified")
    assert kinds.index("selection_sealed") < kinds.index("window_worker") < kinds.index("truth_gate_opening")
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_both_arms_recover_the_known_mover_and_a_terminal_verdict_is_issued(executed):
    out, receipt, _ = executed
    result = json.loads((out / "acceptance-result.json").read_text())
    for arm in "AB":
        score = result["per_window_scores"][next(k for k in result["per_window_scores"] if k.endswith("." + arm))]
        assert score["candidates_matched_known"] == 1 and score["candidates_unresolved"] == 0
        assert result["verdicts"][arm]["verdict"] in ("INCONCLUSIVE", "PASS", "FAIL")
    # one window cannot satisfy the frozen 30-object P1 denominator: honest INCONCLUSIVE, not PASS
    assert result["verdicts"]["A"]["gates"][0]["outcome"] == "INCONCLUSIVE" and receipt["verdicts"]["A"] != "PASS"
    assert result["truth_audit"]["opened_after_all_seals"]


def test_registration_and_provenance_are_recorded_in_sealed_payloads(executed):
    out, _, _ = executed
    p = json.loads(next((out / "sealed").glob("*.A.sealed.json")).read_text())
    assert p["status"] == "EXECUTED" and p["registration"]["effective_arcsec"] >= 0.2 and p["products"]
    assert all(v["science"]["sha256"] for v in p["products"].values())
    assert p["usable_exposure_ids"] == p["exposures"] and len(p["packets"]) == len(p["candidates"])


def test_missing_difference_products_give_a_sealed_arm_b_unavailable_record_and_arm_a_continues(tmp_path):
    exposures, products, body = _fixture(tmp_path, with_diff=False)
    receipt = _run(tmp_path, body, products, exposures)
    out = tmp_path / "out"
    b = json.loads(next((out / "sealed").glob("*.B.sealed.json")).read_text())
    a = json.loads(next((out / "sealed").glob("*.A.sealed.json")).read_text())
    assert b["status"] == "ARM_B_UNAVAILABLE" and a["status"] == "EXECUTED" and a["candidates"]
    assert len(list((out / "sealed").glob("*.B.seal.json"))) == 1
    result = json.loads((out / "acceptance-result.json").read_text())
    assert result["verdicts"]["B"]["gates"][2]["detail"]["archive_unavailable_windows"]
    assert not any(k.endswith(".B") for k in result["per_window_scores"])  # no cross-arm substitution


def test_selection_shortfall_stops_inconclusive_before_any_pixel_is_opened(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    rule = SelectionRule(date_start_utc="2025-11-01", date_end_utc="2025-11-30", n_windows=2, galactic_targets=(0, 0, 2),
                         max_abs_ecliptic_latitude_deg=90.0)
    receipt = _run(tmp_path, body, products, exposures, rule=rule)
    assert receipt["status"] == "SELECTION_SHORTFALL_INCONCLUSIVE" and receipt["pixels_opened"] is False
    assert not (tmp_path / "out" / "windows").exists() and not (tmp_path / "out" / "sealed").exists()


def test_production_mode_refuses_without_authorisation_and_forbids_rule_overrides(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    with pytest.raises(execution.AuthorisationError):
        _run(tmp_path, body, products, exposures, offline=False, rule=None)
    freeze = _freeze(tmp_path)
    sha = __import__("hashlib").sha256(freeze.read_bytes()).hexdigest()
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"freeze_sha256": "0" * 64, "execution_authorised": True}))
    with pytest.raises(execution.AuthorisationError):
        execution.load_freeze(freeze, auth, offline_fixture=False)
    auth.write_text(json.dumps({"freeze_sha256": sha, "execution_authorised": False}))
    with pytest.raises(execution.AuthorisationError):
        execution.load_freeze(freeze, auth, offline_fixture=False)
    auth.write_text(json.dumps({"freeze_sha256": sha, "execution_authorised": True}))
    with pytest.raises(execution.AuthorisationError):  # frozen commit "x" is not the checked-out commit
        execution.load_freeze(freeze, auth, offline_fixture=False)


def test_a_window_failure_is_typed_sealed_and_counts_against_arm_a(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    for p in list(products.glob("*mskimg*"))[:1]:
        p.unlink()  # science/mask product unavailable -> typed acquisition failure
    receipt = _run(tmp_path, body, products, exposures)
    out = tmp_path / "out"
    a = json.loads(next((out / "sealed").glob("*.A.sealed.json")).read_text())
    assert a["status"] == "FAILED" and a["failure"]["type"] == "AcquisitionError" and a["failure"]["software_error"] is False
    assert a["failure"]["class"] == "PRODUCT_ABSENT"  # a 404 for a metadata-listed product is deterministic: FAILED, not unavailable
    result = json.loads((out / "acceptance-result.json").read_text())
    assert result["verdicts"]["A"]["gates"][2]["outcome"] == "FAIL" and result["verdicts"]["A"]["verdict"] == "FAIL"
