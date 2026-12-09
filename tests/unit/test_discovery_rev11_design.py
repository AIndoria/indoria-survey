"""Revision 11: 42 windows 7 / 7 / 28, calendar checkpoints, objective-abstention P2 rule, one deferred acquisition pass.

Synthetic data only: no network, no metadata query, no pixels, catalogs or truth."""

import hashlib
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_discovery_execution import NO_EXCLUSIONS, RULE, _fixture, _freeze
from test_discovery_rev7 import _rec
from test_discovery_selection import _loose, _meta

from indoria.discovery import acceptance, execution, governance, metadata
from indoria.discovery.operations import OPS
from indoria.discovery.selection import (
    CheckpointNotAvailable,
    SelectionDomainUnset,
    SelectionRule,
    at_checkpoint,
    require_schedule,
    select_windows,
)


def test_design_is_42_windows_7_7_28_with_strict_field_and_night_uniqueness():
    rule = SelectionRule()
    assert (rule.n_windows, rule.galactic_targets, rule.max_windows_per_field, rule.max_windows_per_night) == (42, (7, 7, 28), 1, 1)
    assert acceptance.BENCHMARK_WINDOWS == 42 and acceptance.BRIGHT_MIN_DENOMINATOR == 30 and acceptance.P1_LOWER_BOUND == 0.50
    out = select_windows(_meta(seed=3, fields=900), "s", _loose())
    assert out["status"] == "SELECTED" and out["stratum_counts_selected"] == {"0": 7, "1": 7, "2": 28}
    assert len({w["field"] for w in out["windows"]}) == len({w["night"] for w in out["windows"]}) == 42


def test_frozen_calendar_schedule():
    rule = SelectionRule()
    assert (rule.date_start_utc, rule.date_end_utc) == ("2026-01-02", "")
    assert rule.checkpoint_ends_utc == ("2026-12-31", "2027-12-31", "2028-12-31", "2029-12-31")
    assert rule.checkpoint_not_before_utc == ("2028-07-03", "2029-07-03", "2030-07-04", "2031-07-04")
    require_schedule(rule)
    for k, end in enumerate(rule.checkpoint_ends_utc):  # cumulative: the start never moves
        due = date.fromisoformat(rule.checkpoint_not_before_utc[k])
        effective = at_checkpoint(rule, k, due)
        assert (effective.date_start_utc, effective.date_end_utc) == ("2026-01-02", end)
        with pytest.raises(CheckpointNotAvailable):
            at_checkpoint(rule, k, due - timedelta(days=1))
    with pytest.raises(CheckpointNotAvailable):
        at_checkpoint(rule, 4, date(2040, 1, 1))
    for bad in ({"checkpoint_ends_utc": ()}, {"checkpoint_not_before_utc": ("2026-12-31",) * 4},
                {"checkpoint_ends_utc": ("2027-12-31", "2026-12-31", "2028-12-31", "2029-12-31")}):
        with pytest.raises(SelectionDomainUnset):
            require_schedule(replace(rule, **bad))


def test_a_schedule_without_a_fixed_end_cannot_be_queried_or_selected_directly(tmp_path):
    for call in (lambda: metadata.jd_chunks(SelectionRule()), lambda: select_windows([], "s")):
        with pytest.raises(SelectionDomainUnset):
            call()


# synthetic schedule: the fixture window lies after the first end and inside the second
SCHEDULE = replace(RULE, date_end_utc="", checkpoint_ends_utc=("2025-11-10", "2025-11-30", "2025-12-31"),
                   checkpoint_not_before_utc=("2025-11-11", "2025-12-01", "2026-01-01"), checkpoint_release_lag_days=0)
RELEASE = {"source_url": "https://www.ztf.caltech.edu/ztf-public-releases.html", "release_identifier": "DR-synthetic", "retrieved_utc": "2025-11-11",
           "document_sha256": "ab" * 32, "products": ["single_exposure_science_images", "single_exposure_metadata"], "coverage_through_utc": "2026-01-31"}
ATTEMPT = {"execution_attempt_id": "rev11-checkpoint-attempt-01"}


def _checkpoint_try(tmp_path, name, today, *, rule=SCHEDULE, attempt=ATTEMPT, release=None):
    _, products, body = _fixture(tmp_path)
    queries = []

    def transport(url, params):
        queries.append(dict(params)["QUERY"])
        return 200, body

    receipt = execution.run_execute(tmp_path / name, _freeze(tmp_path), None, metadata_transport=transport, exposure_exclusions=NO_EXCLUSIONS,
                                    offline_fixture_root=products, rule=rule, attempt=attempt, offline_today=today,
                                    release_record=RELEASE | {"retrieved_utc": today.isoformat()} if release is None else (release or None))
    return receipt, queries


def _ledger(tmp_path):
    return governance.AttemptLedger.canonical(hashlib.sha256(_freeze(tmp_path).read_bytes()).hexdigest())


def test_a_checkpoint_that_is_not_due_refuses_with_nothing_recorded(tmp_path):
    with pytest.raises(CheckpointNotAvailable):
        _checkpoint_try(tmp_path, "early", date(2025, 11, 10))
    assert not (tmp_path / "early").exists() and not list(Path(governance.LEDGER_ROOT).rglob("*.jsonl"))


def test_shortfall_waits_for_the_next_checkpoint_and_the_first_filling_one_opens_pixels(tmp_path):
    first, q1 = _checkpoint_try(tmp_path, "c1", date(2025, 11, 11))
    assert first["state"] == "AWAITING_CHECKPOINT" and first["pixels_opened"] is False and first["next_cumulative_end_utc"] == "2025-11-30"
    assert first["infeasibility_certificate"]["max_windows_under_quota_caps"] == 0
    assert (tmp_path / "c1" / "CHECKPOINT-RECEIPT.json").exists() and not (tmp_path / "c1" / "EXECUTION-RECEIPT.json").exists()
    ledger = _ledger(tmp_path)
    assert ledger.state(ATTEMPT["execution_attempt_id"]) == "PRE_PIXEL" and len(ledger.checkpoint_shortfalls()) == 1
    with pytest.raises(CheckpointNotAvailable):  # the schedule has advanced: the second checkpoint is not due yet
        _checkpoint_try(tmp_path, "c2-early", date(2025, 11, 20))
    second, q2 = _checkpoint_try(tmp_path, "c2", date(2025, 12, 1))
    assert second["status"] == "AWAITING_REVIEW_THEN_FINALIZE" and second["calendar_checkpoint"]["index"] == 2
    assert second["calendar_checkpoint"]["cumulative_end_utc"] == "2025-11-30" and len(q2) >= len(q1)
    manifest = json.loads((tmp_path / "c2" / "selection" / "selection-manifest.json").read_text())
    assert manifest["rule"]["date_start_utc"] == "2025-11-01" and manifest["rule"]["date_end_utc"] == "2025-11-30"
    assert manifest["seed"] == hashlib.sha256(_freeze(tmp_path).read_bytes()).hexdigest()
    opened = [e for e in _ledger(tmp_path).events() if e["kind"] == "attempt_pixels_opened"]
    assert [e["calendar_checkpoint"]["index"] for e in opened] == [2]


def test_shortfall_at_the_final_checkpoint_is_terminal_before_pixels(tmp_path):
    impossible = replace(SCHEDULE, n_windows=2, galactic_targets=(0, 0, 2))
    states = [_checkpoint_try(tmp_path, f"c{k}", day, rule=impossible)[0]["state"]
              for k, day in enumerate((date(2025, 11, 11), date(2025, 12, 1), date(2026, 1, 1)))]
    assert states == ["AWAITING_CHECKPOINT", "AWAITING_CHECKPOINT", "TERMINAL_SHORTFALL"]
    ledger = _ledger(tmp_path)
    assert ledger.state(ATTEMPT["execution_attempt_id"]) == "SHORTFALL" and ledger.consumed_attempts() == []
    with pytest.raises(governance.AttemptLedgerError):
        _checkpoint_try(tmp_path, "again", date(2027, 1, 1), rule=impossible)
    with pytest.raises(CheckpointNotAvailable):  # a new attempt ID cannot restart the schedule
        _checkpoint_try(tmp_path, "other", date(2027, 1, 1), rule=impossible, attempt={"execution_attempt_id": "rev11-checkpoint-attempt-02"})
    assert not list(tmp_path.glob("*/windows"))


def test_objective_and_human_abstention_on_a_truth_matched_candidate_is_inconclusive():
    def evidence(label):
        matched = _rec("w1", objective={"k1": None}, labels={} if label is None else {"k1": label})
        matched.candidate_ids = ["k1"]  # truth-matched: not in the unresolved list
        return acceptance.ArmEvidence("A", [matched] + [_rec(f"w{i}") for i in range(2, 43)], 42, True)

    for label in ("undecided", None):
        g = acceptance.p2(evidence(label))
        assert g["outcome"] == "INCONCLUSIVE" and g["detail"]["unresolved_candidates"] == 0 and g["detail"]["undecided"] == 1
        assert g["detail"]["objective_not_evaluable"] == g["detail"]["not_evaluable_without_human_disposition"] == ["w1:k1"]
    for label in ("plausible_real_mover", "artifact_or_residual"):
        g = acceptance.p2(evidence(label))
        assert g["outcome"] == "PASS" and g["detail"]["objective_not_evaluable"] == ["w1:k1"]
    assert acceptance.p2(evidence("stationary_chain"))["outcome"] == "FAIL"
    failing = evidence("undecided")
    failing.windows[1].objective_stationary = {"s1": True}  # another condition already fails P2
    assert acceptance.p2(failing)["outcome"] == "FAIL"


def _execute(tmp_path, first_faults, deferred_faults=None, **kw):
    _, products, body = _fixture(tmp_path)
    mask = sorted(p.name for p in products.glob("*mskimg*"))[2]
    plan = {mask: first_faults}
    if deferred_faults is not None:
        plan["__deferred_pass__"] = {mask: deferred_faults}
    (tmp_path / "faults.json").write_text(json.dumps(plan))
    slept = []
    out = tmp_path / "out"

    def sleep(seconds):  # the cool-down must come after the whole first sweep and before any retry
        kinds = [json.loads(x)["kind"] for x in (out / "audit.jsonl").read_text().splitlines()]
        slept.append((seconds, kinds.count("window_worker"), "acquisition_first_sweep_complete" in kinds))

    receipt = execution.run_execute(out, _freeze(tmp_path), None, metadata_transport=lambda u, p: (200, body), exposure_exclusions=NO_EXCLUSIONS,
                                    offline_fixture_root=products, rule=RULE, offline_fault_plan=tmp_path / "faults.json",
                                    offline_cooldown_sleep=sleep, **kw)
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    (wid,) = [w["window_id"] for w in selection["windows"]]
    events = [json.loads(x) for x in (out / "audit.jsonl").read_text().splitlines()]
    return out / "windows" / wid, out, receipt, wid, slept, [e for e in events if e["kind"] == "window_worker"]


def _json(path):
    return json.loads(path.read_text())


def _urls(record):
    return {(e, k): p["url"] for e, prods in record["products"].items() for k, p in prods.items()}


def _statuses(out):
    return {p.name.split(".")[1]: _json(p)["status"] for p in (out / "sealed").glob("*.sealed.json")}


@pytest.mark.parametrize("recovers", [True, False])
def test_deferred_pass_retries_the_same_window_once_after_the_cooldown(tmp_path, recovers):
    fail = [503] * OPS.irsa_products.max_attempts
    wdir, out, receipt, wid, slept, workers = _execute(tmp_path, fail, [] if recovers else fail)
    assert slept == [(OPS.deferred_pass_cooldown_seconds, 1, True)] and OPS.deferred_pass_cooldown_seconds == 3600.0
    assert [(e["window_id"], e["acquisition_pass"]) for e in workers] == [(wid, "first"), (wid, "deferred")]
    first, second = _json(wdir / "acquired-products.first-pass.json"), _json(wdir / "acquired-products.json")
    assert _urls(first) == _urls(second) and receipt["window_ids"] == [wid]  # same window, same products, no replacement
    assert first["outcome"] == "ACQUISITION_UNAVAILABLE" and first["policy_sha256"] == second["policy_sha256"]
    outcomes = [p[k]["outcome"] for p in first["products"].values() for k in ("science", "mask")]
    assert outcomes.count("ARCHIVE_UNAVAILABLE") == 1 and "NOT_ATTEMPTED" in outcomes
    passes = _json(wdir / "worker-result.json")["acquisition_passes"]
    expected = "ACQUIRED" if recovers else "ACQUISITION_UNAVAILABLE"
    assert (passes["first"]["outcome"], passes["deferred"]["outcome"]) == ("ACQUISITION_UNAVAILABLE", expected)
    assert receipt["deferred_acquisition"]["windows"] == {wid: {"first": "ACQUISITION_UNAVAILABLE", "deferred": expected}}
    assert _statuses(out) == dict.fromkeys("AB", "EXECUTED" if recovers else "ACQUISITION_UNAVAILABLE")
    assert _json(wdir / execution.WINDOW_SEAL_NAME)["files"]["acquired-products.first-pass.json"]


@pytest.mark.parametrize("faults, status", [([], "EXECUTED"), ([404], "FAILED")])
def test_only_acquisition_unavailable_windows_are_deferred(tmp_path, faults, status):
    wdir, out, receipt, _, slept, workers = _execute(tmp_path, faults)
    assert slept == [] and [e["acquisition_pass"] for e in workers] == ["first"]
    assert not (wdir / "acquired-products.first-pass.json").exists() and receipt["deferred_acquisition"]["windows"] == {}
    assert _statuses(out) == dict.fromkeys("AB", status)


def test_cooldown_is_frozen_in_production():
    with pytest.raises(execution.AuthorisationError):
        execution.execute_selected_windows(Path("/nonexistent"), {"windows": []}, "s", None, offline_fixture_root=None, python="python",
                                           blind_review=False, receipt_fields={}, offline_cooldown_sleep=lambda s: None)


def test_frozen_not_before_dates_are_550_days_after_each_year_end():
    rule = SelectionRule()
    assert rule.checkpoint_release_lag_days == 550
    for end, first in zip(rule.checkpoint_ends_utc, rule.checkpoint_not_before_utc, strict=True):
        assert date.fromisoformat(first) == date.fromisoformat(end) + timedelta(days=550)
    assert rule.checkpoint_not_before_utc[0] == "2028-07-03"
    with pytest.raises(SelectionDomainUnset):  # a date earlier than the lag cannot be frozen
        require_schedule(replace(rule, checkpoint_not_before_utc=("2028-07-02",) + rule.checkpoint_not_before_utc[1:]))


def test_reaching_the_date_without_an_official_release_record_queries_nothing(tmp_path):
    good = RELEASE | {"retrieved_utc": "2025-11-11"}
    bad_records = [None, {}, good | {"coverage_through_utc": "2025-11-09"}, good | {"source_url": "https://example.org/ztf"},
                   good | {"source_url": "http://www.ztf.caltech.edu/x"}, good | {"retrieved_utc": "2025-11-10"},
                   good | {"retrieved_utc": "2025-11-12"}, good | {"document_sha256": "xyz"}, good | {"products": ["single_exposure_metadata"]},
                   good | {"release_identifier": " "}]
    for k, record in enumerate(bad_records):
        with pytest.raises(CheckpointNotAvailable):
            _checkpoint_try(tmp_path, f"bad{k}", date(2025, 11, 11), release=record if record is not None else False)
        assert not (tmp_path / f"bad{k}").exists()
    assert not list(Path(governance.LEDGER_ROOT).rglob("*.jsonl"))
    receipt, queries = _checkpoint_try(tmp_path, "ok", date(2025, 11, 11), release=good)
    assert queries and receipt["calendar_checkpoint"]["release_record"]["release_identifier"] == "DR-synthetic"
    tries = [e for e in _ledger(tmp_path).events() if e["kind"] == "attempt_try_started"]
    assert tries[0]["calendar_checkpoint"]["release_record"]["document_sha256"] == "ab" * 32
