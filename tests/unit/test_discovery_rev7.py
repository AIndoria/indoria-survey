"""Revision-7 amendments: a consumed prospective sample cannot become fresh again (canonical per-freeze attempt ledger,
engineering replay is never prospective, a new freeze must exclude consumed observations); the P2 stationary-chain hard
gate scans every sealed candidate whatever its truth association; required science/mask products are acquired before
any optional Arm-B difference product; HTTP 401/403 is access unavailability, never absence.
Synthetic data only; no network."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
from discovery_synthetic import make_window, seal_empty_adjudication, votable, write_fits_products
from test_discovery_execution import MOVER, NO_EXCLUSIONS, RULE, _fixture, _freeze, _skybot
from test_discovery_rev6 import (  # noqa: F401
    Counting,
    _candidates,
    _clone,
    _entry,
    _payloads,
    _rec,
    _window,
    pre_truth,
)

from indoria.discovery import (
    acceptance,
    acquisition,
    adjudication,
    execution,
    finalization,
    governance,
    operations,
    review,
    window_exec,
)
from indoria.discovery.governance import AttemptLedger, AttemptLedgerError

OPS = operations.OPS


# ------------------------------------------------------------------------------------ helpers ----
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _execute(tmp_path, body, products, out_name, *, freeze, exclusions=NO_EXCLUSIONS, transport=None, **kw):
    return execution.run_execute(tmp_path / out_name, freeze, None, metadata_transport=transport or (lambda u, p: (200, body)),
                                 exposure_exclusions=exclusions, offline_fixture_root=products, rule=kw.pop("rule", RULE),
                                 metadata_sleep=lambda s: None, **kw)


def _crash_after_pixels(monkeypatch, tmp_path, body, products, out_name, *, freeze, attempt, **kw):
    """An execute that opens pixels and then dies before the execute receipt (the prospective sample is consumed)."""
    def crash(*a, **k):
        raise RuntimeError("simulated host failure after pixels were opened")

    with monkeypatch.context() as m:
        m.setattr(execution, "execute_selected_windows", crash)
        with pytest.raises(RuntimeError, match="simulated host failure"):
            _execute(tmp_path, body, products, out_name, freeze=freeze, attempt=attempt, **kw)


def _two_window_fixture(tmp_path):
    """Two disjoint candidate windows (different field, exposures and Palomar night) in one metadata pool."""
    exposures, _ = make_window(n_stars=150, seed=3, movers=[MOVER])
    later = [dataclasses.replace(e, exposure_id=f"{2000 + k}", midpoint_tai_mjd=e.midpoint_tai_mjd + 1.0) for k, e in enumerate(exposures)]
    products = tmp_path / "products"
    second = [{**r, "pid": str(200000 + i)} for i, r in enumerate(write_fits_products(products, later, field=200))]  # distinct pids
    rows = write_fits_products(products, exposures, field=100) + second
    body = votable(rows)
    return exposures, later, products, body


def _freeze_with(tmp_path, name, **fields) -> Path:
    from indoria.discovery.config import FROZEN

    package = {"configuration": {"sha256": FROZEN.sha256()}, "code": {"commit": "x"}, "selection": {"exclusion_manifest_sha256": "e"}, **fields}
    path = tmp_path / name
    path.write_text(json.dumps(package, sort_keys=True))
    return path


# ===================================================== 1. a consumed prospective sample stays consumed ====
def test_after_a_post_pixel_crash_no_primary_execute_under_the_same_freeze_even_with_acknowledgement(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)
    freeze = _freeze(tmp_path)
    _crash_after_pixels(monkeypatch, tmp_path, body, products, "attempt-a", freeze=freeze, attempt={"execution_attempt_id": "rev7-attempt-aaaa"})
    ledger = AttemptLedger.canonical(_sha(freeze))
    assert ledger.consumed_attempts() == ["rev7-attempt-aaaa"] and ledger.path.parent.name == _sha(freeze)
    opened = next(e for e in ledger.events() if e["kind"] == "attempt_pixels_opened")
    assert sorted(opened["exposure_ids"]) == sorted(e.exposure_id for e in exposures) and opened["field_nights"] and opened["window_ids"]
    calls = []
    transport = lambda u, p: calls.append(1) or (200, body)  # noqa: E731
    with pytest.raises(AttemptLedgerError, match="consumed"):  # a fresh attempt ID, no acknowledgement
        _execute(tmp_path, body, products, "attempt-b", freeze=freeze, transport=transport, attempt={"execution_attempt_id": "rev7-attempt-bbbb"})
    with pytest.raises(execution.AuthorisationError, match="acknowledge"):  # acknowledgement is refused outright
        _execute(tmp_path, body, products, "attempt-b2", freeze=freeze, transport=transport,
                 attempt={"execution_attempt_id": "rev7-attempt-bbbb", "acknowledges_consumed_attempts": ["rev7-attempt-aaaa"]})
    execution.abort_attempt(_sha(freeze), "rev7-attempt-aaaa", reason="host lost power", out=tmp_path / "attempt-a")
    with pytest.raises(AttemptLedgerError, match="consumed"):  # aborting never restores the sample
        _execute(tmp_path, body, products, "attempt-b3", freeze=freeze, transport=transport, attempt={"execution_attempt_id": "rev7-attempt-cccc"})
    assert calls == [] and not any((tmp_path / n).exists() for n in ("attempt-b", "attempt-b2", "attempt-b3"))
    assert AttemptLedger.canonical(_sha(freeze)).state("rev7-attempt-bbbb") == "NEW"


def test_pointing_the_authorisation_at_a_fresh_ledger_cannot_forget_the_consumed_attempt(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)
    freeze = _freeze(tmp_path)
    _crash_after_pixels(monkeypatch, tmp_path, body, products, "attempt-a", freeze=freeze, attempt={"execution_attempt_id": "rev7-attempt-aaaa"})
    fresh = tmp_path / "elsewhere" / "empty-ledger.jsonl"
    calls = []
    with pytest.raises(AttemptLedgerError, match="canonical"):
        _execute(tmp_path, body, products, "attempt-b", freeze=freeze, transport=lambda u, p: calls.append(1) or (200, body),
                 attempt={"execution_attempt_id": "rev7-attempt-bbbb", "attempt_ledger": str(fresh)})
    assert calls == [] and not fresh.exists()
    # production authorisation path: the same refusal before any metadata call
    auth = {"freeze_sha256": _sha(freeze), "execution_authorised": True, "execution_attempt_id": "rev7-attempt-bbbb", "attempt_ledger": str(fresh)}
    governance.validate_authorisation_attempt(auth)  # well-formed ...
    with pytest.raises(AttemptLedgerError, match="canonical"):  # ... but it cannot choose its own attempt history
        governance.ledger_for_execute(auth, None, tmp_path / "out", _sha(freeze))
    named = {**auth, "attempt_ledger": str(governance.canonical_ledger_path(_sha(freeze)))}  # naming the canonical ledger is fine
    ledger, aid, purpose, _ = governance.ledger_for_execute(named, None, tmp_path / "out", _sha(freeze))
    with pytest.raises(AttemptLedgerError, match="consumed"):
        ledger.check_execute_allowed(aid, purpose, [])


def test_a_ledger_file_of_another_freeze_cannot_stand_in_for_the_canonical_ledger(tmp_path):
    freeze_a, freeze_b = _freeze_with(tmp_path, "a.json", tag="a"), _freeze_with(tmp_path, "b.json", tag="b")
    AttemptLedger.canonical(_sha(freeze_b)).append("attempt_try_started", "rev7-attempt-xxxx")
    target = governance.canonical_ledger_path(_sha(freeze_a))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(governance.canonical_ledger_path(_sha(freeze_b)).read_bytes())  # a substituted, unrelated history
    with pytest.raises(AttemptLedgerError, match="not the canonical attempt ledger"):
        AttemptLedger.canonical(_sha(freeze_a))
    assert governance.ledger_id(_sha(freeze_a)) != governance.ledger_id(_sha(freeze_b))


def test_an_engineering_replay_runs_the_consumed_selection_but_can_never_produce_prospective_acceptance(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)
    freeze = _freeze(tmp_path)
    with pytest.raises(AttemptLedgerError, match="only permitted once"):  # a replay may not consume an unseen sample
        _execute(tmp_path, body, products, "early-replay", freeze=freeze,
                 attempt={"execution_attempt_id": "rev7-replay-0000", "purpose": "engineering_replay", "replays_consumed_attempts": ["rev7-attempt-aaaa"]})
    _crash_after_pixels(monkeypatch, tmp_path, body, products, "attempt-a", freeze=freeze, attempt={"execution_attempt_id": "rev7-attempt-aaaa"})
    with pytest.raises(AttemptLedgerError, match="exactly the consumed"):
        _execute(tmp_path, body, products, "bad-replay", freeze=freeze,
                 attempt={"execution_attempt_id": "rev7-replay-0001", "purpose": "engineering_replay", "replays_consumed_attempts": ["rev7-attempt-zzzz"]})
    replay = {"execution_attempt_id": "rev7-replay-0002", "purpose": "engineering_replay", "replays_consumed_attempts": ["rev7-attempt-aaaa"]}
    receipt = _execute(tmp_path, body, products, "replay", freeze=freeze, attempt=replay)
    assert receipt["purpose"] == "engineering_replay" and receipt["prospective"] is False
    first = AttemptLedger.canonical(_sha(freeze)).events("rev7-attempt-aaaa")
    again = AttemptLedger.canonical(_sha(freeze)).events("rev7-replay-0002")
    sel = lambda evs: next(e["selection_sha256"] for e in evs if e["kind"] == "attempt_pixels_opened")  # noqa: E731
    assert sel(first) == sel(again)  # the same deterministic (already consumed) selection
    out = tmp_path / "replay"
    review.waive_review(out, reviewer="t", reason="rev7 test")
    seal_empty_adjudication(out, freeze)
    final = finalization.finalize(out, _skybot(exposures), freeze_path=freeze)
    result = json.loads((out / "acceptance-result.json").read_text())
    assert final["prospective"] is False and final["purpose"] == "engineering_replay"
    assert result["prospective"] is False and result["purpose"] == "engineering_replay"
    for arm in "AB":
        v = result["verdicts"][arm]
        assert v["verdict"] == acceptance.NOT_PROSPECTIVE and final["verdicts"][arm] == acceptance.NOT_PROSPECTIVE
        assert "gates" not in v and v["engineering_diagnostic"]["not_acceptance"] is True
    assert acceptance.PASS not in final["verdicts"].values() and acceptance.PASS not in {v["verdict"] for v in result["verdicts"].values()}
    ledger = AttemptLedger.canonical(_sha(freeze))
    assert ledger.first_pixels_opened() == "rev7-attempt-aaaa" and ledger.state("rev7-replay-0002") == "EXECUTED"


def test_finalize_refuses_prospective_acceptance_unless_the_run_first_consumed_the_freeze(tmp_path):
    freeze = _freeze(tmp_path)
    sha = _sha(freeze)
    out = tmp_path / "out"
    out.mkdir()
    (out / "EXECUTE-RECEIPT.json").write_text("{}")
    receipt_sha = _sha(out / "EXECUTE-RECEIPT.json")
    ledger = AttemptLedger.canonical(sha)  # an earlier attempt consumed the sample; a later "primary" run claims acceptance
    ledger.append("attempt_try_started", "rev7-attempt-aaaa", purpose="primary_prospective")
    ledger.append("attempt_pixels_opened", "rev7-attempt-aaaa", purpose="primary_prospective", exposure_ids=["1"], field_nights=[["1", "n"]])
    for kind, extra in (("attempt_try_started", {"purpose": "primary_prospective"}), ("attempt_pixels_opened", {"purpose": "primary_prospective"}),
                        ("attempt_execute_completed", {"execute_receipt_sha256": receipt_sha})):
        ledger.append(kind, "rev7-attempt-bbbb", **extra)
    receipt = {"execution_attempt_id": "rev7-attempt-bbbb", "attempt_ledger": str(ledger.path), "purpose": "primary_prospective", "mode": "offline_fixture"}
    with pytest.raises(AttemptLedgerError, match="first consumed by attempt rev7-attempt-aaaa"):
        finalization._verify_attempt_ledger(out, receipt, sha)
    with pytest.raises(AttemptLedgerError, match="canonical"):
        finalization._verify_attempt_ledger(out, {**receipt, "attempt_ledger": str(tmp_path / "other.jsonl")}, sha)
    with pytest.raises(AttemptLedgerError, match="production run without an execution attempt"):
        finalization._verify_attempt_ledger(out, {"mode": "production"}, sha)


def test_a_new_freeze_that_excludes_the_consumed_observations_defines_a_genuinely_new_prospective_sample(tmp_path, monkeypatch):
    first, later, products, body = _two_window_fixture(tmp_path)
    freeze1 = _freeze_with(tmp_path, "freeze-v1.json", tag="v1")
    _crash_after_pixels(monkeypatch, tmp_path, body, products, "v1-attempt", freeze=freeze1, attempt={"execution_attempt_id": "rev7-attempt-v1-01"})
    consumed = AttemptLedger.canonical(_sha(freeze1)).consumed_observations()
    assert len(consumed["window_ids"]) == 1 and len(consumed["exposure_ids"]) == 5
    freeze2 = _freeze_with(tmp_path, "freeze-v2.json", tag="v2", supersedes={"v1": {"freeze_sha256": _sha(freeze1)}},
                           consumed_prior_samples=[{"freeze_sha256": _sha(freeze1), **consumed}])
    calls = []
    with pytest.raises(AttemptLedgerError, match="not excluded"):  # the new freeze must exclude what was consumed
        _execute(tmp_path, body, products, "v2-unexcluded", freeze=freeze2, transport=lambda u, p: calls.append(1) or (200, body),
                 attempt={"execution_attempt_id": "rev7-attempt-v2-00"})
    bare = _freeze_with(tmp_path, "freeze-v2-bare.json", tag="v2-bare")  # records nothing, but the other canonical ledger is still found
    with pytest.raises(AttemptLedgerError, match="not excluded"):
        _execute(tmp_path, body, products, "v2-bare", freeze=bare, transport=lambda u, p: calls.append(1) or (200, body),
                 attempt={"execution_attempt_id": "rev7-attempt-v2-00"})
    assert calls == []
    exclusions = {"exposure_ids": consumed["exposure_ids"], "field_nights": consumed["field_nights"], "sha256": "e"}
    _crash_after_pixels(monkeypatch, tmp_path, body, products, "v2-attempt", freeze=freeze2, exclusions=exclusions,
                        attempt={"execution_attempt_id": "rev7-attempt-v2-01"})
    fresh = AttemptLedger.canonical(_sha(freeze2)).consumed_observations()
    assert fresh["exposure_ids"] and not set(fresh["exposure_ids"]) & set(consumed["exposure_ids"])
    assert not {tuple(x) for x in fresh["field_nights"]} & {tuple(x) for x in consumed["field_nights"]}
    assert set(fresh["window_ids"]).isdisjoint(consumed["window_ids"])


# ====================================== 2. the stationary-chain hard gate covers every sealed candidate ====
def _matched(wid, cid, *, objective=None, label=None, unresolved=(), labels=None):
    rec = _rec(wid, unresolved=unresolved, labels={**(labels or {}), **({cid: label} if label else {})}, objective={cid: objective} if objective is not None else {})
    rec.candidate_ids = [cid, *unresolved]
    return rec


def test_an_objectively_stationary_candidate_with_a_known_object_association_still_fails_p2():
    ws = [_matched("w1", "k1", objective=True)] + [_rec(f"w{i}") for i in range(2, 25)]
    g = acceptance.p2(acceptance.ArmEvidence("A", ws, 24, True))
    assert g["outcome"] == "FAIL" and g["detail"]["unresolved_candidates"] == 0
    assert g["detail"]["stationary_with_known_object_association"] == ["w1:k1"] and g["detail"]["stationary_unresolved"] == []
    assert g["detail"]["objective_stationary_chains"] == 1 and g["detail"]["burden_gate"] == "PASS"


def test_a_human_stationary_label_on_a_matched_candidate_still_fails_p2():
    ws = [_matched("w1", "k1", objective=False, label="stationary_chain")] + [_rec(f"w{i}") for i in range(2, 25)]
    g = acceptance.p2(acceptance.ArmEvidence("A", ws, 24, True))
    assert g["outcome"] == "FAIL" and g["detail"]["human_stationary_labels"] == 1
    assert g["detail"]["stationary_with_known_object_association"] == ["w1:k1"]


def test_non_stationary_matched_candidates_and_the_unresolved_burden_are_unchanged():
    def windows(extra_matched: bool):
        ws = []
        for i in range(24):
            unresolved = [f"u{i}-{j}" for j in range(1 + (i < 12))]  # 36 unresolved over 24 windows
            labels = {c: "artifact_or_residual" for c in unresolved}
            rec = _rec(f"w{i}", unresolved=unresolved, labels=labels, objective={c: False for c in unresolved})
            if extra_matched:  # matched, non-stationary candidates (objective False, labelled or not)
                rec.candidate_ids = [*unresolved, f"k{i}-a", f"k{i}-b"]
                rec.objective_stationary.update({f"k{i}-a": False, f"k{i}-b": None})
                rec.adjudications[f"k{i}-a"] = "plausible_real_mover"
                rec.adjudications[f"k{i}-b"] = "artifact_or_residual"  # revision 11: an objective abstention needs a resolved disposition
            ws.append(rec)
        return ws
    before = acceptance.p2(acceptance.ArmEvidence("A", windows(False), 24, True))
    after = acceptance.p2(acceptance.ArmEvidence("A", windows(True), 24, True))
    assert before["outcome"] == after["outcome"] == "PASS"
    for key in ("unresolved_candidates", "executed_windows", "rate_point", "garwood_upper_count", "garwood_upper_per_window", "burden_gate", "undecided"):
        assert before["detail"][key] == after["detail"][key], key
    assert after["detail"]["unresolved_candidates"] == 36 and after["detail"]["executed_windows"] == 24
    assert after["detail"]["candidates_scanned_for_stationary"] == 36 + 48 and after["detail"]["stationary_chains"] == 0
    assert after["detail"]["objective_not_evaluable"] == sorted(f"w{i}:k{i}-b" for i in range(24))  # revision 11: matched ones are reported
    assert after["detail"]["not_evaluable_without_human_disposition"] == []


def test_end_to_end_a_human_stationary_label_on_the_truth_matched_mover_fails_p2(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    arm, cid = _candidates(out)[0]
    adjudication.seal_adjudication(out, {arm: {cid: _entry(out, arm, cid, "stationary_chain", justification="fixed-position rows persist in every exposure")}},
                                   freeze_path=pre_truth["freeze"])
    finalization.finalize(out, _skybot(pre_truth["exposures"]), freeze_path=pre_truth["freeze"])
    result = json.loads((out / "acceptance-result.json").read_text())
    score = next(s for k, s in result["per_window_scores"].items() if k.endswith(f".{arm}"))
    assert cid not in score["unresolved_candidate_ids"]  # the synthetic mover is associated with the known object
    p2 = result["verdicts"][arm]["gates"][1]
    assert p2["outcome"] == "FAIL" and p2["detail"]["stationary_with_known_object_association"] == [f"{score['window_id']}:{cid}"]
    assert p2["detail"]["candidates_scanned_for_stationary"] == len(_payloads(out)[arm]["candidates"])
    assert result["adjudication_report"][arm]["human_stationary_on_known_object_matched_candidates"] == [cid]
    p1 = result["verdicts"][arm]["gates"][0]["detail"]
    assert p1["recovered"] >= 1  # the matched candidate is not removed from P1


# ================================================ 3. required products first, optional Arm-B second ====
def test_slow_retrying_early_difference_products_cannot_consume_required_acquisition_capacity(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    rows = _window(body)["rows"]
    clock = acquisition.VirtualClock()
    diff = sorted(p.name for p in products.glob("*scimrefdiffimg*"))
    slow = [{"status": 503, "elapsed_seconds": OPS.irsa_products.request_timeout_seconds}] * OPS.irsa_products.max_attempts
    fetch = acquisition.fixture_fetcher(products, faults={diff[0]: list(slow), diff[1]: list(slow)}, sleep=clock.sleep, clock=clock)
    acq = acquisition.acquire_window(rows, tmp_path / "p", fetch, clock=clock)
    assert acq["outcome"] == "ACQUIRED" and acq["failure_class"] is None
    assert all(v[k]["outcome"] == "OK" for v in acq["products"].values() for k in ("science", "mask"))
    kinds = [k for _, k in acq["request_order"]]
    assert kinds[:10] == ["science", "mask"] * 5 and set(kinds[10:]) == {"difference"}
    assert acq["required_phase_wall_seconds"] == 0.0
    reasons = acquisition.difference_availability(acq)[1]
    assert len(reasons) >= 2 and set(reasons.values()) == {"archive_unavailable"}
    late = [v["difference"].get("reason") for v in acq["products"].values() if v["difference"]["outcome"] != "OK"]
    assert "budget_exhausted" in late  # the optional phase ran out of budget, not the required one
    # the revision-6 ordering (exposure by exposure) would have starved a later required product under the same faults
    clock_old = acquisition.VirtualClock()
    fetch_old = acquisition.fixture_fetcher(products, faults={diff[0]: list(slow), diff[1]: list(slow)}, sleep=clock_old.sleep, clock=clock_old)
    deadline = OPS.window_acquisition_budget_seconds
    starved = []
    for row in rows:
        for kind, url in acquisition.product_urls(row).items():
            rec = fetch_old(url, tmp_path / "old" / url.rsplit("/", 1)[-1], kind, deadline)
            if kind in acquisition.REQUIRED_KINDS and rec["outcome"] != "OK":
                starved.append(rec.get("reason"))
    assert "budget_exhausted" in starved


def test_end_to_end_slow_difference_products_leave_arm_a_executing_normally(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    diff = sorted(p.name for p in products.glob("*scimrefdiffimg*"))
    slow = [{"status": 503, "elapsed_seconds": OPS.irsa_products.request_timeout_seconds}] * OPS.irsa_products.max_attempts
    plan = tmp_path / "faults.json"
    plan.write_text(json.dumps({acquisition.VIRTUAL_CLOCK_KEY: True, diff[0]: slow, diff[1]: slow}))
    _execute(tmp_path, body, products, "out", freeze=_freeze(tmp_path), offline_fault_plan=plan)
    p = _payloads(tmp_path / "out")
    assert p["A"]["status"] == "EXECUTED" and p["A"]["candidates"]
    assert p["B"]["status"] == "ARM_B_UNAVAILABLE"
    assert set(p["B"]["unavailable"]["products"].values()) == {"archive_unavailable"}
    wid = next(iter(json.loads((tmp_path / "out" / "selection" / "selection-manifest.json").read_text())["windows"]))["window_id"]
    acq = json.loads((tmp_path / "out" / "windows" / wid / "acquired-products.json").read_text())
    assert acq["outcome"] == "ACQUIRED" and [k for _, k in acq["request_order"]][:10] == ["science", "mask"] * 5


def test_http_403_is_access_unavailability_never_absence():
    def seq(*answers):
        it = iter(answers)
        return lambda: (lambda a: (a, b"x" if a == 200 else b""))(next(it))
    assert operations.ABSENT_STATUSES == (404, 410) and 403 not in operations.ABSENT_STATUSES
    denied = operations.run_with_policy(seq(*[403] * 6), OPS.irsa_products, sleep=lambda s: None)
    assert denied["outcome"] == "ARCHIVE_UNAVAILABLE" and denied["reason"] == "access_denied_persistent" and len(denied["attempts"]) == 6
    assert operations.run_with_policy(seq(403, 200), OPS.irsa_products, sleep=lambda s: None)["outcome"] == "OK"  # transient denial recovers
    assert operations.run_with_policy(seq(401, 401, 401, 401, 401, 401), OPS.irsa_products, sleep=lambda s: None)["reason"] == "access_denied_persistent"
    for status in (404, 410):
        assert operations.run_with_policy(seq(status), OPS.irsa_products, sleep=lambda s: None)["outcome"] == "ABSENT"
    assert "ACCESS_DENIED" in operations.FAILURE_CLASSES


def test_persistent_403_on_a_required_product_is_p3_inconclusive_not_product_absent(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    mask = sorted(p.name for p in products.glob("*mskimg*"))[1]
    plan = tmp_path / "faults.json"
    plan.write_text(json.dumps({mask: [403] * 6}))
    freeze = _freeze(tmp_path)
    _execute(tmp_path, body, products, "out", freeze=freeze, offline_fault_plan=plan)
    out = tmp_path / "out"
    p = _payloads(out)
    for arm in "AB":
        assert p[arm]["status"] == "ACQUISITION_UNAVAILABLE" and p[arm]["failure"]["class"] == "ACCESS_DENIED"
    review.waive_review(out, reviewer="t", reason="rev7 test")
    seal_empty_adjudication(out, freeze)
    counter = Counting(_skybot(exposures))
    final = finalization.finalize(out, counter, freeze_path=freeze)
    result = json.loads((out / "acceptance-result.json").read_text())
    p3 = result["verdicts"]["A"]["gates"][2]
    assert p3["outcome"] == "INCONCLUSIVE" and not p3["detail"]["failed_windows"]
    assert final["verdicts"]["A"] == final["verdicts"]["B"] == "INCONCLUSIVE" and counter.calls == 0


def test_a_403_difference_product_affects_only_that_arm_b_exposure(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    diff = sorted(p.name for p in products.glob("*scimrefdiffimg*"))
    window_exec.execute_window(_window(body), "sel", tmp_path / "out", acquisition.fixture_fetcher(products, faults={diff[2]: [403] * 6}))
    p = _payloads(tmp_path / "out")
    assert p["A"]["status"] == "EXECUTED" and p["B"]["status"] == "EXECUTED" and len(p["B"]["usable_exposure_ids"]) == 4
    acq = json.loads((tmp_path / "out" / "windows" / "w-synthetic" / "acquired-products.json").read_text())
    assert acq["outcome"] == "ACQUIRED"
    assert acquisition.difference_availability(acq)[1] == {next(e for e, v in acq["products"].items() if v["difference"]["url"].endswith(diff[2])): "access_denied"}
