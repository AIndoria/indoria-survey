"""Revision-6 amendments: archive availability taxonomy, attempt identity / crash semantics, resumable truth collection,
objective stationary-chain floor, truth-neutral adjudication protocol, 24-window acceptance arithmetic, worker timeout.
Synthetic data only; no network."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from discovery_synthetic import seal_empty_adjudication
from test_discovery_execution import NO_EXCLUSIONS, RULE, _fixture, _freeze, _skybot

from indoria.discovery import acceptance, acquisition, adjudication, execution, finalization, governance, metadata, operations, review, stationary
from indoria.discovery import window_exec
from indoria.discovery.governance import AttemptLedger, AttemptLedgerError, TruthStartedError

OPS = operations.OPS


# ------------------------------------------------------------------------------------ helpers ----
def _window(body: bytes) -> dict:
    rows = sorted(metadata.parse_metadata(body).rows, key=lambda r: float(r["obsjd"]))
    return {"window_id": "w-synthetic", "rows": rows}


def _payloads(out: Path) -> dict:
    return {p.name.split(".")[1]: json.loads(p.read_text()) for p in (out / "sealed").glob("*.sealed.json")}


def _kinds(out: Path) -> list[str]:
    return [json.loads(x)["kind"] for x in (out / "audit.jsonl").read_text().splitlines()]


def _events(out: Path, kind: str) -> list[dict]:
    return [e for e in (json.loads(x) for x in (out / "audit.jsonl").read_text().splitlines()) if e["kind"] == kind]


class Counting:
    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def __call__(self, url, params):
        self.calls += 1
        return self.inner(url, params)


def _exposure_index(exposures, params) -> int:
    from astropy.time import Time

    t = Time(dict(params)["TIME"][:-1], scale="utc").tai.mjd
    return next(i for i, e in enumerate(exposures) if abs(t - e.midpoint_tai_mjd) < 1e-5)


def _flaky(exposures, failing: set[int], status=503):
    good = _skybot(exposures)

    def transport(url, params):
        if _exposure_index(exposures, params) in failing:
            return status, b""
        return good(url, params)
    return transport


def _attempt(tmp_path: Path, aid: str = "rev6-test-attempt-0001", **extra) -> dict:
    return {"execution_attempt_id": aid, **extra}  # revision 7: the ledger is always the canonical ledger of the freeze


def _ledger(tmp_path: Path) -> AttemptLedger:
    return AttemptLedger.canonical(hashlib.sha256(_freeze(tmp_path).read_bytes()).hexdigest())


def _execute(tmp_path, body, products, out_name="out", **kw):
    return execution.run_execute(tmp_path / out_name, kw.pop("freeze", None) or _freeze(tmp_path), None, metadata_transport=kw.pop("transport", lambda u, p: (200, body)),
                                 exposure_exclusions=NO_EXCLUSIONS, offline_fixture_root=products, rule=kw.pop("rule", RULE), metadata_sleep=lambda s: None, **kw)


def _ready(tmp_path, body, products, out_name="out", **kw) -> Path:
    """execute -> waive review -> seal empty adjudication: a run in PRE_TRUTH."""
    _execute(tmp_path, body, products, out_name, **kw)
    out = tmp_path / out_name
    review.waive_review(out, reviewer="t", reason="rev6 test")
    seal_empty_adjudication(out, _freeze(tmp_path))
    return out


@pytest.fixture(scope="module")
def pre_truth(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rev6")
    exposures, products, body = _fixture(tmp)
    _execute(tmp, body, products, "base")
    review.waive_review(tmp / "base", reviewer="t", reason="rev6 test")
    return {"tmp": tmp, "exposures": exposures, "products": products, "body": body, "base": tmp / "base", "freeze": _freeze(tmp)}


def _cheap_copy(src, dst):
    """Real copies of every text/JSON file (tamper targets); hard links for binary products (disk)."""
    import os

    if not str(src).endswith((".fits", ".fz", ".png", ".gif", ".zip")):
        return shutil.copy2(src, dst)
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def _clone(world, tmp_path, name="run") -> Path:
    dst = tmp_path / name
    shutil.copytree(world["base"], dst, symlinks=True, copy_function=_cheap_copy)
    return dst


def _entry(out, arm, cid, label, **over):
    ev = next(str(p.relative_to(out)) for p in (out / "windows").glob(f"*/packets/{arm}/{cid}/packet-summary.json"))
    e = {"label": label, "evidence": [ev], "justification": "moving-frame blink shows one consistent point source",
         "reviewer": "rev6-test", "timestamp_utc": "2026-11-25T12:00:00Z", "attests_no_known_object_lookup": True}
    e.update(over)
    return {k: v for k, v in e.items() if v is not None}


def _candidates(out) -> list[tuple[str, str]]:
    return [(arm, c["candidate_id"]) for arm, p in sorted(_payloads(out).items()) for c in p.get("candidates", [])]


# ================================================================= 1. archive availability taxonomy ====
def test_frozen_backoff_schedules_are_deterministic_exponential_without_jitter():
    assert OPS.irsa_products.schedule() == [5.0, 10.0, 20.0, 40.0, 80.0] and OPS.irsa_products.jitter == "none"
    assert OPS.irsa_tap_metadata.schedule() == [10.0, 20.0, 40.0, 80.0, 160.0]
    assert OPS.skybot_truth.schedule() == [5.0, 15.0, 45.0]
    assert OPS.window_worker_timeout_seconds > OPS.window_acquisition_budget_seconds + acceptance.LIMITS["window_wall_seconds"]
    assert len(OPS.sha256()) == 64 and OPS.sha256() == operations.OperationsPolicy().sha256()


def test_run_with_policy_classifies_ok_absent_unavailable_invalid_and_records_every_attempt():
    def seq(*answers):
        it = iter(answers)

        def request():
            a = next(it)
            if a == "transport":
                raise operations.TransportFailure("reset")
            return a, b"x" if a == 200 else b""
        return request

    sleeps = []
    ok = operations.run_with_policy(seq(503, "transport", 200), OPS.irsa_products, sleep=sleeps.append)
    assert ok["outcome"] == "OK" and [a["status"] for a in ok["attempts"]] == [503, None, 200] and sleeps == [5.0, 10.0]
    assert operations.run_with_policy(seq(404), OPS.irsa_products, sleep=sleeps.append)["outcome"] == "ABSENT"
    assert operations.run_with_policy(seq(400), OPS.irsa_products, sleep=sleeps.append)["outcome"] == "INVALID"
    down = operations.run_with_policy(seq(*[503] * 6), OPS.irsa_products, sleep=lambda s: None)
    assert down["outcome"] == "ARCHIVE_UNAVAILABLE" and len(down["attempts"]) == 6 and down["reason"] == "retries_exhausted"
    clock = iter([0.0, 10.0, 99999.0])
    budget = operations.run_with_policy(seq(503, 503, 503), OPS.irsa_products, sleep=lambda s: None, clock=lambda: next(clock), deadline=100.0)
    assert budget["outcome"] == "ARCHIVE_UNAVAILABLE" and budget["reason"] == "budget_exhausted" and len(budget["attempts"]) == 2


def test_transient_difference_failure_affects_only_that_arm_b_exposure_and_never_arm_a(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    diff = sorted(p.name for p in products.glob("*scimrefdiffimg*"))
    sleeps = []
    fetch = acquisition.fixture_fetcher(products, faults={diff[0]: [503] * 6}, sleep=sleeps.append)
    window_exec.execute_window(_window(body), "sel", tmp_path / "out", fetch)
    p = _payloads(tmp_path / "out")
    assert p["A"]["status"] == "EXECUTED" and p["A"]["candidates"]
    assert p["B"]["status"] == "EXECUTED" and len(p["B"]["usable_exposure_ids"]) == 4
    acq = json.loads((tmp_path / "out" / "windows" / "w-synthetic" / "acquired-products.json").read_text())
    assert acq["outcome"] == "ACQUIRED"
    d = next(v["difference"] for v in acq["products"].values() if v["difference"]["url"].endswith(diff[0]))
    assert d["outcome"] == "ARCHIVE_UNAVAILABLE" and len(d["attempts"]) == 6 and sleeps == OPS.irsa_products.schedule()


def test_fewer_than_four_usable_difference_products_is_arm_b_unavailable_with_typed_reasons(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    diff = sorted(p.name for p in products.glob("*scimrefdiffimg*"))
    faults = {diff[0]: [503] * 6, diff[1]: ["transport"] * 6, diff[2]: [500] * 6}
    window_exec.execute_window(_window(body), "sel", tmp_path / "out", acquisition.fixture_fetcher(products, faults=faults))
    p = _payloads(tmp_path / "out")
    assert p["A"]["status"] == "EXECUTED" and p["B"]["status"] == "ARM_B_UNAVAILABLE"
    assert sorted(p["B"]["unavailable"]["products"].values()).count("archive_unavailable") == 3


def test_science_or_mask_archive_unavailability_is_infrastructure_inconclusive_not_fail(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    mask = sorted(p.name for p in products.glob("*mskimg*"))[2]
    plan = tmp_path / "faults.json"
    plan.write_text(json.dumps({mask: [503, "transport", 502, 504, 429, 503]}))
    out = _ready(tmp_path, body, products, offline_fault_plan=plan)
    p = _payloads(out)
    for arm in "AB":
        assert p[arm]["status"] == "ACQUISITION_UNAVAILABLE" and p[arm]["failure"]["class"] == "ARCHIVE_UNAVAILABLE"
    counter = Counting(_skybot(exposures))
    final = finalization.finalize(out, counter, freeze_path=_freeze(tmp_path))
    result = json.loads((out / "acceptance-result.json").read_text())
    p3 = result["verdicts"]["A"]["gates"][2]
    assert p3["outcome"] == "INCONCLUSIVE" and p3["detail"]["acquisition_unavailable_windows"] and not p3["detail"]["failed_windows"]
    assert final["verdicts"]["A"] == "INCONCLUSIVE" and final["verdicts"]["B"] == "INCONCLUSIVE"
    assert counter.calls == 0  # no geometry -> no truth needed for that window
    assert result["availability_report"]["arm_windows"]


@pytest.mark.parametrize("mode", ["malformed_science", "non_retryable_status"])
def test_deterministic_product_or_processing_failures_remain_scientific_fail(tmp_path, mode):
    exposures, products, body = _fixture(tmp_path)
    plan = None
    if mode == "malformed_science":
        sci = sorted(products.glob("*sciimg.fits"))[1]
        sci.write_bytes(b"SIMPLE  =                    T / not really FITS" + b"\0" * 100)
    else:
        plan = tmp_path / "faults.json"
        plan.write_text(json.dumps({sorted(p.name for p in products.glob("*mskimg*"))[0]: [400]}))
    out = _ready(tmp_path, body, products, offline_fault_plan=plan)
    a = _payloads(out)["A"]
    assert a["status"] == "FAILED" and a["failure"]["class"] == "INVALID_PRODUCT"
    finalization.finalize(out, Counting(_skybot(exposures)), freeze_path=_freeze(tmp_path))
    result = json.loads((out / "acceptance-result.json").read_text())
    assert result["verdicts"]["A"]["gates"][2]["outcome"] == "FAIL" and result["verdicts"]["A"]["verdict"] == "FAIL"


def test_parent_worker_timeout_is_a_typed_governed_capacity_failure(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    out = _ready(tmp_path, body, products, worker_timeout_seconds=3.0, offline_worker_hang_seconds=60.0)
    ev = _events(out, "window_worker")[0]
    assert ev["timed_out"] is True and ev["returncode"] is None
    for arm, p in _payloads(out).items():
        assert p["status"] == "FAILED" and p["failure"]["class"] == "WORKER_TIMEOUT", arm
    finalization.finalize(out, Counting(_skybot(exposures)), freeze_path=_freeze(tmp_path))
    gates = {g["gate"]: g for g in json.loads((out / "acceptance-result.json").read_text())["verdicts"]["A"]["gates"]}
    assert gates["P3"]["outcome"] == "FAIL" and gates["P4"]["outcome"] == "FAIL" and gates["P4"]["detail"]["capacity_failures"]


def test_worker_timeout_is_frozen_in_production():
    with pytest.raises(execution.AuthorisationError):
        execution.execute_selected_windows(Path("/nonexistent"), {"windows": []}, "s", None, offline_fixture_root=None, python="python",
                                           blind_review=False, receipt_fields={}, worker_timeout_seconds=1.0)


# =========================================================== 2. attempt identity and crash semantics ====
def test_metadata_outage_is_a_retryable_pre_pixel_attempt_under_the_same_attempt_id(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    attempt = _attempt(tmp_path)
    first = _execute(tmp_path, body, products, "try1", attempt=attempt, transport=lambda u, p: (503, b""))
    assert first["state"] == "PRE_PIXEL_METADATA_UNAVAILABLE" and first["pixels_opened"] is False and first["retryable"] is True
    assert not (tmp_path / "try1" / "windows").exists() and not (tmp_path / "try1" / "sealed").exists()
    assert "pixels_opening" not in _kinds(tmp_path / "try1") and "metadata_unavailable" in _kinds(tmp_path / "try1")
    ledger = _ledger(tmp_path)
    assert ledger.state(attempt["execution_attempt_id"]) == "PRE_PIXEL"
    second = _execute(tmp_path, body, products, "try2", attempt=attempt)
    assert second["state"] == "VISUAL_PRODUCTS_READY" and second["execution_attempt_id"] == attempt["execution_attempt_id"] and second["try_number"] == 2
    ledger = _ledger(tmp_path)
    assert ledger.state(attempt["execution_attempt_id"]) == "EXECUTED"
    kinds = [e["kind"] for e in ledger.events()]
    assert kinds == ["attempt_try_started", "attempt_pre_pixel_ended", "attempt_try_started", "attempt_pixels_opened", "attempt_execute_completed"]
    with pytest.raises(AttemptLedgerError):  # an executed attempt never runs again
        _execute(tmp_path, body, products, "try3", attempt=attempt)


def test_pixels_opened_is_durably_recorded_before_the_first_product_request(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)
    attempt = _attempt(tmp_path)
    seen = []
    real = execution.subprocess.run

    def spy(cmd, *a, **k):
        if "indoria.discovery.window_worker" in cmd:
            seen.append((_ledger(tmp_path).state(attempt["execution_attempt_id"]), "pixels_opening" in _kinds(tmp_path / "out"),
                         (tmp_path / "out" / "windows").exists()))
        return real(cmd, *a, **k)

    monkeypatch.setattr(execution.subprocess, "run", spy)
    _execute(tmp_path, body, products, attempt=attempt)
    assert seen and seen[0] == ("SPENT", True, False)  # spent, audited, and not a single product requested yet
    assert json.loads((tmp_path / "out" / "EXECUTE-RECEIPT.json").read_text())["pixels_opened"] is True


def test_a_post_pixel_execute_crash_is_spent_and_cannot_be_silently_restarted(tmp_path, monkeypatch):
    exposures, products, body = _fixture(tmp_path)
    attempt = _attempt(tmp_path)

    def crash(*a, **k):
        raise RuntimeError("simulated crash after pixels were opened")

    with monkeypatch.context() as m:
        m.setattr(execution, "execute_selected_windows", crash)
        with pytest.raises(RuntimeError):
            _execute(tmp_path, body, products, "crashed", attempt=attempt)
    freeze_sha = hashlib.sha256(_freeze(tmp_path).read_bytes()).hexdigest()
    assert _ledger(tmp_path).state(attempt["execution_attempt_id"]) == "SPENT"
    calls = []
    with pytest.raises(AttemptLedgerError, match="SPENT"):  # same attempt ID, brand-new output directory
        _execute(tmp_path, body, products, "fresh", attempt=attempt, transport=lambda u, p: calls.append(1) or (200, body))
    with pytest.raises(AttemptLedgerError, match="consumed"):  # a new attempt ID: the freeze's prospective sample is consumed
        _execute(tmp_path, body, products, "fresh2", attempt=_attempt(tmp_path, "rev6-test-attempt-0002"), transport=lambda u, p: calls.append(1) or (200, body))
    assert calls == [] and not (tmp_path / "fresh").exists() and not (tmp_path / "fresh2").exists()
    record = execution.abort_attempt(freeze_sha, attempt["execution_attempt_id"], reason="host lost power during workers", out=tmp_path / "crashed")
    assert record["rerunnable"] is False and record["freeze_sample_consumed"] is True and (tmp_path / "crashed" / "ATTEMPT-ABORTED.json").exists()
    with pytest.raises(AttemptLedgerError):
        _execute(tmp_path, body, products, "fresh3", attempt=attempt)
    ack = {**_attempt(tmp_path, "rev6-test-attempt-0003"), "acknowledges_consumed_attempts": [attempt["execution_attempt_id"]]}
    with pytest.raises(execution.AuthorisationError, match="acknowledge"):  # revision 7: acknowledgement never restores the sample
        _execute(tmp_path, body, products, "acknowledged", attempt=ack, transport=lambda u, p: calls.append(1) or (200, body))
    assert calls == [] and not (tmp_path / "acknowledged").exists()
    status = execution.attempt_status(freeze_sha)
    assert status["attempts"]["rev6-test-attempt-0001"]["state"] == "SPENT" and status["prospective_sample_consumed"] is True
    assert "rev6-test-attempt-0003" not in status["attempts"]


def test_production_authorisation_must_name_an_attempt_id_and_an_external_ledger(tmp_path):
    freeze = _freeze(tmp_path)
    sha = hashlib.sha256(freeze.read_bytes()).hexdigest()
    auth = tmp_path / "auth.json"
    for bad in ({}, {"execution_attempt_id": "short"}, {"execution_attempt_id": "phase07-rev6-attempt-01", "attempt_ledger": "relative/ledger.jsonl"},
                {"execution_attempt_id": "phase07-rev6-attempt-01", "acknowledges_consumed_attempts": ["phase07-rev6-attempt-00"]},
                {"execution_attempt_id": "phase07-rev6-attempt-01", "purpose": "salvage"},
                {"execution_attempt_id": "phase07-rev6-attempt-01", "purpose": "engineering_replay"}):
        auth.write_text(json.dumps({"freeze_sha256": sha, "execution_authorised": True, **bad}))
        with pytest.raises(execution.AuthorisationError):
            execution.load_freeze(freeze, auth, offline_fixture=False)
    with pytest.raises(AttemptLedgerError, match="outside"):
        governance.ledger_for_execute(None, {"execution_attempt_id": "phase07-rev6-attempt-01"}, governance.LEDGER_ROOT, sha)


def test_external_checkpoint_is_truth_free_and_refused_after_truth_begins(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    cp = execution.external_checkpoint(out)
    assert cp["contains_truth"] is False and cp["execute_receipt_sha256"] == hashlib.sha256((out / "EXECUTE-RECEIPT.json").read_bytes()).hexdigest()
    assert set(cp) >= {"audit_chain_head_at_stop", "freeze_sha256", "selection_sha256"}
    seal_empty_adjudication(out, pre_truth["freeze"])
    finalization.finalize(out, _flaky(pre_truth["exposures"], {0}), freeze_path=pre_truth["freeze"], truth_sleep=lambda s: None)
    with pytest.raises(TruthStartedError):
        execution.external_checkpoint(out)


# =============================================================== 3. resumable truth collection ====
def _incomplete(pre_truth, tmp_path, failing=frozenset({2, 3, 4}), name="run"):
    out = _clone(pre_truth, tmp_path, name)
    seal_empty_adjudication(out, pre_truth["freeze"])
    sleeps = []
    res = finalization.finalize(out, _flaky(pre_truth["exposures"], set(failing)), freeze_path=pre_truth["freeze"], truth_sleep=sleeps.append)
    return out, res, sleeps


def test_incomplete_truth_is_resumable_not_terminal_and_successful_responses_are_never_requeried(pre_truth, tmp_path):
    out, res, sleeps = _incomplete(pre_truth, tmp_path)
    assert res["state"] == "TRUTH_INCOMPLETE_RESUMABLE" and res["terminal"] is False and len(res["missing"]) == 3
    assert sleeps == OPS.skybot_truth.schedule() * 3  # frozen per-exposure backoff for each uncertified exposure
    assert not (out / "acceptance-result.json").exists() and not (out / "EXECUTION-RECEIPT.json").exists()
    assert len(_events(out, "truth_exposure_certified")) == 2 and len(_events(out, "truth_exposure_uncertified")) == 3
    first = {e["query_key"] for e in _events(out, "truth_exposure_certified")}
    counter = Counting(_skybot(pre_truth["exposures"]))
    final = finalization.finalize(out, counter, freeze_path=pre_truth["freeze"], truth_sleep=lambda s: None)
    assert final["state"] == "FINALIZED" and counter.calls == 3  # only the three uncertified exposures
    keys = [e["query_key"] for e in _events(out, "truth_exposure_certified")]
    assert len(keys) == len(set(keys)) == 5 and first <= set(keys)
    resumed_queries = [e for e in _events(out, "truth_query") if e["seq"] > _events(out, "truth_resume")[0]["seq"]]
    assert {e["query_key"] for e in resumed_queries}.isdisjoint(first)
    assert "truth_resume" in _kinds(out) and _kinds(out).count("truth_gate_opening") == 1
    result = json.loads((out / "acceptance-result.json").read_text())
    assert result["truth_audit"]["truth_calls_before_seals"] == 0 and result["truth_audit"]["opened_after_all_seals"] is True
    assert result["truth_collection"]["missing_exposures"] == [] and "p5_scope" in result["truth_audit"]


def test_partial_truth_survives_a_process_crash_mid_collection(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    seal_empty_adjudication(out, pre_truth["freeze"])
    good, n = _skybot(pre_truth["exposures"]), {"calls": 0}

    def dies(url, params):
        n["calls"] += 1
        if n["calls"] == 3:
            raise KeyboardInterrupt  # the process is killed while querying the third exposure
        return good(url, params)

    with pytest.raises(KeyboardInterrupt):
        finalization.finalize(out, dies, freeze_path=pre_truth["freeze"], truth_sleep=lambda s: None)
    assert len(_events(out, "truth_exposure_certified")) == 2 and finalization.run_state(out, governance.verify_audit_file(out / "audit.jsonl")[2]) == "TRUTH_COLLECTION"
    counter = Counting(good)
    final = finalization.finalize(out, counter, freeze_path=pre_truth["freeze"])
    assert final["state"] == "FINALIZED" and counter.calls == 3


@pytest.mark.parametrize("tamper", ["edit", "delete"])
def test_tampered_cached_truth_response_refuses_with_zero_new_queries(pre_truth, tmp_path, tamper):
    out, res, _ = _incomplete(pre_truth, tmp_path)
    ev = _events(out, "truth_exposure_certified")[0]
    raw = out / "truth" / "raw" / f"{ev['raw_sha256']}.json"
    raw.chmod(0o644)
    if tamper == "edit":
        raw.write_bytes(raw.read_bytes().replace(b"424242", b"424243"))
    else:
        raw.unlink()
    counter = Counting(_skybot(pre_truth["exposures"]))
    with pytest.raises(finalization.TruthStoreIntegrityError):
        finalization.finalize(out, counter, freeze_path=pre_truth["freeze"])
    assert counter.calls == 0 and _kinds(out)[-1] == "finalize_refused" and not (out / "acceptance-result.json").exists()


def test_explicit_terminalization_with_incomplete_truth_is_inconclusive_and_queries_nothing(pre_truth, tmp_path):
    out, res, _ = _incomplete(pre_truth, tmp_path)
    counter = Counting(_skybot(pre_truth["exposures"]))
    with pytest.raises(execution.ReviewGateError):
        finalization.finalize(out, counter, freeze_path=pre_truth["freeze"], terminalize_incomplete_truth="  ")
    final = finalization.finalize(out, counter, freeze_path=pre_truth["freeze"], terminalize_incomplete_truth="operator stops: SkyBoT outage beyond 72 h")
    assert counter.calls == 0 and final["state"] == "FINALIZED" and final["truth_collection"]["terminalized_incomplete"] is True
    assert all(v != "PASS" for v in final["verdicts"].values())
    result = json.loads((out / "acceptance-result.json").read_text())
    p5 = result["verdicts"]["A"]["gates"][4]
    assert p5["outcome"] == "INCONCLUSIVE" and result["per_window_scores"] == {}  # incomplete windows are never scored
    assert "truth_terminalized_incomplete" in _kinds(out)
    with pytest.raises(governance.TerminalStateError):
        finalization.finalize(out, counter, freeze_path=pre_truth["freeze"])


def test_review_and_adjudication_are_closed_once_truth_has_begun(pre_truth, tmp_path):
    out, res, _ = _incomplete(pre_truth, tmp_path)
    with pytest.raises(review.ReviewError):
        review.waive_review(out, reviewer="late", reason="after truth")
    with pytest.raises(TruthStartedError):
        adjudication.seal_adjudication(out, {}, freeze_path=pre_truth["freeze"])


def test_a_crash_after_acceptance_is_recovered_by_terminalization_only(pre_truth, tmp_path, monkeypatch):
    out = _clone(pre_truth, tmp_path)
    seal_empty_adjudication(out, pre_truth["freeze"])

    def killed(*a, **k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(finalization, "_post_truth", killed)
        with pytest.raises(KeyboardInterrupt):
            finalization.finalize(out, _skybot(pre_truth["exposures"]), freeze_path=pre_truth["freeze"])
    events = governance.verify_audit_file(out / "audit.jsonl")[2]
    assert finalization.run_state(out, events) == "ACCEPTANCE_COMMITTED"
    committed = _events(out, "acceptance_committed")[0]["acceptance_result_sha256"]
    counter = Counting(_skybot(pre_truth["exposures"]))
    final = finalization.finalize(out, counter, freeze_path=pre_truth["freeze"])
    assert counter.calls == 0 and final["state"] == "FINALIZED" and final["acceptance_result_sha256"] == committed
    assert hashlib.sha256((out / "acceptance-result.json").read_bytes()).hexdigest() == committed
    assert _kinds(out).count("acceptance_committed") == 1 and "terminalization_recovery" in _kinds(out) and _kinds(out).count("serendipity_disposition") == 1


def test_a_crash_before_the_terminal_receipt_is_recovered_without_rescoring(pre_truth, tmp_path, monkeypatch):
    out = _clone(pre_truth, tmp_path)
    seal_empty_adjudication(out, pre_truth["freeze"])
    real = finalization._terminal_receipt

    def killed(*a, **k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(finalization, "_terminal_receipt", killed)
        with pytest.raises(KeyboardInterrupt):
            finalization.finalize(out, _skybot(pre_truth["exposures"]), freeze_path=pre_truth["freeze"])
    assert finalization._terminal_receipt is real and "finalize_complete" in _kinds(out) and not (out / "EXECUTION-RECEIPT.json").exists()
    counter = Counting(_skybot(pre_truth["exposures"]))
    final = finalization.finalize(out, counter, freeze_path=pre_truth["freeze"])
    assert counter.calls == 0 and final["state"] == "FINALIZED" and _kinds(out).count("finalize_complete") == 1


# ======================================================= 4. acceptance arithmetic and objective P2 ====
def _rec(wid, unresolved=(), status="EXECUTED", labels=None, objective=None, bright=0, recovered=0, failure_class=None):
    objs = [{"tier": "bright", "eligible": True, "recovered_by_candidate": ("c" if i < recovered else None)} for i in range(bright)]
    score = {"objects": objs, "unresolved_candidate_ids": list(unresolved), "truth_coverage_complete": True} if status == "EXECUTED" else None
    return acceptance.WindowRecord(wid, status, score=score, coverage_complete_tiles=True, wall_seconds=10, peak_rss_gib=1, scratch_gib=1,
                                   seal_verified=True, adjudications=labels or {}, objective_stationary=objective or {}, failure_class=failure_class,
                                   capacity_error=failure_class in acceptance.CAPACITY_CLASSES)


def _labelled(windows, label="artifact_or_residual"):
    return [acceptance.WindowRecord(**{**vars(w), "adjudications": {c: label for c in (w.score or {}).get("unresolved_candidate_ids", [])}}) for w in windows]


def test_p2_garwood_uses_the_actual_executed_window_count_with_24_windows():
    assert acceptance.BENCHMARK_WINDOWS == 42  # revision 11 count; the cases below exercise the rate rule at other counts
    def p2(k, executed, unavailable=0):
        ws = [_rec(f"w{i}", unresolved=[f"c{i}-{j}" for j in range(k // executed + (1 if i < k % executed else 0))]) for i in range(executed)]
        ws += [_rec(f"u{i}", status="ACQUISITION_UNAVAILABLE") for i in range(unavailable)]
        return acceptance.p2(acceptance.ArmEvidence("A", _labelled(ws), executed + unavailable, True))
    assert p2(36, 24)["outcome"] == "PASS" and p2(37, 24)["outcome"] == "FAIL"
    assert p2(36, 24)["detail"]["garwood_upper_per_window"] == pytest.approx(1.9809, abs=1e-4)
    assert p2(37, 24)["detail"]["garwood_upper_per_window"] == pytest.approx(2.0281, abs=1e-4)
    four_down = p2(36, 20, unavailable=4)  # 4 windows archive-unavailable: the denominator is the 20 executed windows
    assert four_down["detail"]["executed_windows"] == 20 and four_down["outcome"] == "FAIL"
    assert p2(29, 20, unavailable=4)["outcome"] == "PASS" and p2(30, 20, unavailable=4)["outcome"] == "FAIL"


def test_objective_stationary_evidence_cannot_be_overridden_and_human_stationary_adds_a_failure():
    ws = [_rec("w1", unresolved=["s1"], labels={"s1": "artifact_or_residual"}, objective={"s1": True})]
    g = acceptance.p2(acceptance.ArmEvidence("A", ws, 1, True))
    assert g["outcome"] == "FAIL" and g["detail"]["objective_stationary_chains"] == 1
    ws = [_rec("w1", unresolved=["s1"], labels={"s1": "plausible_real_mover"}, objective={"s1": True})]
    assert acceptance.p2(acceptance.ArmEvidence("A", ws, 1, True))["outcome"] == "FAIL"
    ws = [_rec("w1", unresolved=["h1"], labels={"h1": "stationary_chain"}, objective={"h1": False})]
    g = acceptance.p2(acceptance.ArmEvidence("A", ws, 1, True))
    assert g["outcome"] == "FAIL" and g["detail"]["human_stationary_labels"] == 1 and g["detail"]["objective_stationary_chains"] == 0
    ws = [_rec("w1", unresolved=["n1"], labels={}, objective={"n1": None})] + [_rec(f"w{i}") for i in range(2, 25)]
    g = acceptance.p2(acceptance.ArmEvidence("A", ws, 24, True))  # not evaluable and undecided -> INCONCLUSIVE, never PASS
    assert g["outcome"] == "INCONCLUSIVE" and g["detail"]["objective_not_evaluable"] == ["w1:n1"]
    ws = [_rec("w1", unresolved=["m1"], labels={"m1": "plausible_real_mover"}, objective={"m1": False})] + [_rec(f"w{i}") for i in range(2, 25)]
    assert acceptance.p2(acceptance.ArmEvidence("A", ws, 24, True))["outcome"] == "PASS"


def test_p3_archive_unavailability_is_inconclusive_but_any_failed_window_fails():
    ok = [_rec(f"w{i}") for i in range(3)]
    assert acceptance.p3(acceptance.ArmEvidence("A", ok, 3, True))["outcome"] == "PASS"
    down = ok + [_rec("u", status="ACQUISITION_UNAVAILABLE", failure_class="ARCHIVE_UNAVAILABLE")]
    assert acceptance.p3(acceptance.ArmEvidence("A", down, 4, True))["outcome"] == "INCONCLUSIVE"
    assert acceptance.p3(acceptance.ArmEvidence("B", down, 4, True))["outcome"] == "INCONCLUSIVE"
    for cls in ("PRODUCT_ABSENT", "INVALID_PRODUCT", "PROCESSING_FAILURE", "SOFTWARE_ERROR", "CAPACITY_FAILURE", "WORKER_TIMEOUT", "WORKER_CRASH"):
        bad = down + [_rec("f", status="FAILED", failure_class=cls)]
        assert acceptance.p3(acceptance.ArmEvidence("A", bad, 5, True))["outcome"] == "FAIL", cls
    cap = ok + [_rec("t", status="FAILED", failure_class="WORKER_TIMEOUT")]
    assert acceptance.p4(acceptance.ArmEvidence("A", cap, 4, True))["outcome"] == "FAIL"


def test_stationary_predicate_rule_flags_static_chains_and_not_movers_or_isolated_star_crossings():
    def row(r, k, n, own, other):
        return {"row": r, "other_epochs_raw_snr_ge_3": k, "other_epochs_measured": n, "own_epoch_scaled_raw_flux": own, "median_other_epoch_scaled_raw_flux": other}

    static = [row(r, 5, 5, 100.0, 95.0) for r in range(1, 5)]
    assert stationary.evaluate(static)["objective_stationary_chain"] is True
    assert stationary.evaluate([row(1, 4, 5, 100.0, 70.0)] + static[1:])["objective_stationary_chain"] is True  # one missing epoch tolerated
    mover = [row(r, 0, 5, 100.0, 1.0) for r in range(1, 7)]
    assert stationary.evaluate(mover)["objective_stationary_chain"] is False
    on_star = [row(r, 5, 5, 100.0, 40.0) for r in range(1, 7)]  # a mover over field stars: persistent, but own-epoch excess
    assert stationary.evaluate(on_star)["objective_stationary_chain"] is False
    crossings = [row(1, 5, 5, 100.0, 95.0), row(2, 5, 5, 100.0, 95.0)] + mover[2:]  # two of six rows on static stars
    assert stationary.evaluate(crossings)["objective_stationary_chain"] is False
    assert stationary.evaluate([row(1, 5, 5, 10, 10), row(2, 5, 5, 10, 10)])["objective_stationary_chain"] is False  # too few rows
    ne = stationary.not_evaluable("packet failed")
    assert ne["status"] == "NOT_EVALUABLE" and ne["objective_stationary_chain"] is None
    assert len(stationary.RULE.sha256()) == 64


def test_visual_stage_reads_the_revision_6_acquisition_record(pre_truth, tmp_path):
    rec = json.loads((pre_truth["base"] / "visual" / "VISUAL-STAGE-RECORD.json").read_text())
    assert rec["windows"] and all(w["status"] != "VISUAL_GENERATION_FAILED" for w in rec["windows"].values()), rec["windows"]
    exposures, products, body = _fixture(tmp_path)
    mask = sorted(p.name for p in products.glob("*mskimg*"))[0]
    plan = tmp_path / "faults.json"
    plan.write_text(json.dumps({mask: [503] * 6}))
    _execute(tmp_path, body, products, offline_fault_plan=plan)
    down = json.loads((tmp_path / "out" / "visual" / "VISUAL-STAGE-RECORD.json").read_text())["windows"]
    assert all(w["status"] == "WINDOW_NO_PIXELS" for w in down.values()), down


def test_sealed_payloads_carry_the_objective_stationary_evidence(pre_truth):
    for arm, p in _payloads(pre_truth["base"]).items():
        if p["status"] != "EXECUTED":
            continue
        ev = p["stationary_evidence"]
        assert ev["rule"] == stationary.RULE_ID and ev["rule_sha256"] == stationary.RULE.sha256()
        assert set(ev["candidates"]) == {c["candidate_id"] for c in p["candidates"]}
        assert all(e["status"] == "EVALUATED" and e["objective_stationary_chain"] is False for e in ev["candidates"].values())  # a real synthetic mover


# =============================================================== 5. adjudication protocol ====
def test_removed_truth_dependent_labels_are_rejected(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    arm, cid = _candidates(out)[0]
    for bad in ("known_object_unlisted_in_truth", _entry(out, arm, cid, "known_object_unlisted_in_truth"), _entry(out, arm, cid, "plausible_unidentified_mover")):
        with pytest.raises(adjudication.AdjudicationError, match="removed"):
            adjudication.seal_adjudication(out, {arm: {cid: bad}}, freeze_path=pre_truth["freeze"])
    assert adjudication.ADJUDICATION_LABELS == ("stationary_chain", "artifact_or_residual", "plausible_real_mover", "undecided")
    assert not (out / adjudication.RECORD_PATH).exists()


def test_decided_labels_require_evidence_justification_reviewer_timestamp_and_attestation(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    arm, cid = _candidates(out)[0]
    other = "B" if arm == "A" else "A"
    bad = [
        ("plausible_real_mover", {"attests_no_known_object_lookup": None}, "attestation"),
        ("plausible_real_mover", {"attests_no_known_object_lookup": False}, "attestation"),
        ("plausible_real_mover", {"justification": "looks ok"}, "justification"),
        ("plausible_real_mover", {"reviewer": " "}, "reviewer"),
        ("plausible_real_mover", {"timestamp_utc": "25/11/2026"}, "timestamp"),
        ("plausible_real_mover", {"evidence": []}, "evidence"),
        ("plausible_real_mover", {"evidence": ["../outside.json"]}, "run-relative"),
        ("plausible_real_mover", {"evidence": ["EXECUTE-RECEIPT.json"]}, "not sealed pre-truth evidence"),
        ("plausible_real_mover", {"evidence": [f"windows/x/packets/{arm}/{cid}/nope.json"]}, "not sealed pre-truth evidence"),
    ]
    for label, over, match in bad:
        with pytest.raises(adjudication.AdjudicationError, match=match):
            adjudication.seal_adjudication(out, {arm: {cid: _entry(out, arm, cid, label, **over)}}, freeze_path=pre_truth["freeze"])
    other_cids = [c for a, c in _candidates(out) if a == other]
    if other_cids:  # evidence of a different candidate is refused
        foreign = _entry(out, other, other_cids[0], "plausible_real_mover")["evidence"]
        with pytest.raises(adjudication.AdjudicationError, match="not sealed pre-truth evidence"):
            adjudication.seal_adjudication(out, {arm: {cid: _entry(out, arm, cid, "plausible_real_mover", evidence=foreign)}}, freeze_path=pre_truth["freeze"])
    with pytest.raises(adjudication.AdjudicationError, match="must be an object"):
        adjudication.seal_adjudication(out, {arm: {cid: "plausible_real_mover"}}, freeze_path=pre_truth["freeze"])
    assert not (out / adjudication.RECORD_PATH).exists() and "adjudication_sealed" not in _kinds(out)


def test_evidence_pointers_and_attestation_are_sealed_and_reverified_before_truth(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    arm, cid = _candidates(out)[0]
    record = adjudication.seal_adjudication(out, {arm: {cid: _entry(out, arm, cid, "plausible_real_mover")}}, freeze_path=pre_truth["freeze"])
    e = record["labels"][arm][cid]
    assert e["evidence_sha256"] and e["attests_no_known_object_lookup"] is True and record["protocol_sha256"] == adjudication.PROTOCOL_SHA256
    assert record["attestation_text"] == adjudication.ATTESTATION and _events(out, "adjudication_sealed")[0]["protocol_sha256"] == adjudication.PROTOCOL_SHA256
    clean = tmp_path / "clean"
    shutil.copytree(out, clean, symlinks=True, copy_function=_cheap_copy)
    final = finalization.finalize(clean, _skybot(pre_truth["exposures"]), freeze_path=pre_truth["freeze"])
    assert final["state"] == "FINALIZED"
    report = json.loads((clean / "acceptance-result.json").read_text())["adjudication_report"]
    assert "objective_stationary_unresolved" in report[arm]
    evidence = out / e["evidence"][0]
    evidence.write_text(evidence.read_text().replace("candidate_id", "candidate-id"))
    counter = Counting(_skybot(pre_truth["exposures"]))
    with pytest.raises(adjudication.AdjudicationError, match="evidence file changed"):
        finalization.finalize(out, counter, freeze_path=pre_truth["freeze"])
    assert counter.calls == 0


def test_objective_positive_candidate_cannot_be_labelled_weaker_than_stationary(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    arm, cid = _candidates(out)[0]
    ctx = adjudication.candidate_context(out, json.loads((out / "selection" / "selection-manifest.json").read_text()))[(arm, cid)]
    positive = {**ctx, "objective_stationary": True}
    for label in ("artifact_or_residual", "plausible_real_mover"):
        with pytest.raises(adjudication.AdjudicationError, match="cannot weaken"):
            adjudication._normalise_entry(arm, cid, _entry(out, arm, cid, label), positive, out)
    assert adjudication._normalise_entry(arm, cid, _entry(out, arm, cid, "stationary_chain"), positive, out)["label"] == "stationary_chain"
    assert adjudication._normalise_entry(arm, cid, "undecided", positive, out) == {"label": "undecided"}


def test_a_crash_while_sealing_adjudication_never_strands_the_run(pre_truth, tmp_path):
    out = _clone(pre_truth, tmp_path)
    pending = out / adjudication.PENDING_PATH
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text("{}")  # left by a crash before the audit event: never committed
    record = adjudication.seal_adjudication(out, {}, freeze_path=pre_truth["freeze"])
    assert not pending.exists() and (out / adjudication.RECORD_PATH).exists() and record["explicit_empty"] is True
    final = finalization.finalize(out, _skybot(pre_truth["exposures"]), freeze_path=pre_truth["freeze"])
    assert final["adjudication_record_sha256"] == record["record_sha256"]
