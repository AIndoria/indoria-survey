"""Revision 11: 42 windows 7 / 7 / 28, undeclared prospective domain, one deferred acquisition pass.

Synthetic data only: no network, no metadata query, no pixels, catalogs or truth."""

import json
from pathlib import Path

import pytest
from test_discovery_execution import NO_EXCLUSIONS, RULE, _fixture, _freeze
from test_discovery_selection import _loose, _meta

from indoria.discovery import acceptance, execution, governance, metadata
from indoria.discovery.operations import OPS
from indoria.discovery.selection import SelectionDomainUnset, SelectionRule, select_windows


def test_design_is_42_windows_7_7_28_with_strict_field_and_night_uniqueness():
    rule = SelectionRule()
    assert (rule.n_windows, rule.galactic_targets, rule.max_windows_per_field, rule.max_windows_per_night) == (42, (7, 7, 28), 1, 1)
    assert acceptance.BENCHMARK_WINDOWS == 42 and acceptance.BRIGHT_MIN_DENOMINATOR == 30 and acceptance.P1_LOWER_BOUND == 0.50
    out = select_windows(_meta(seed=3, fields=900), "s", _loose())
    assert out["status"] == "SELECTED" and out["stratum_counts_selected"] == {"0": 7, "1": 7, "2": 28}
    assert len({w["field"] for w in out["windows"]}) == len({w["night"] for w in out["windows"]}) == 42


def test_undeclared_domain_refuses_every_query_and_selection_path_before_any_work(tmp_path):
    _, products, body = _fixture(tmp_path)
    calls = []

    def transport(url, params):
        calls.append(url)
        return 200, body

    assert (SelectionRule().date_start_utc, SelectionRule().date_end_utc) == ("", "")
    with pytest.raises(SelectionDomainUnset):
        metadata.jd_chunks(SelectionRule())
    with pytest.raises(SelectionDomainUnset):
        metadata.fetch_metadata(SelectionRule(), transport, lambda d, b: None)
    with pytest.raises(SelectionDomainUnset):
        select_windows([], "s")
    with pytest.raises(SelectionDomainUnset):
        execution.run_execute(tmp_path / "out", _freeze(tmp_path), None, metadata_transport=transport, exposure_exclusions=NO_EXCLUSIONS,
                              offline_fixture_root=products, attempt={"execution_attempt_id": "rev11-test-attempt-0001"})
    assert calls == [] and not (tmp_path / "out").exists() and not list(Path(governance.LEDGER_ROOT).rglob("*.jsonl"))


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
