"""Revision 11A: one fixed, predeclared observing interval instead of the calendar schedule.

Synthetic data only: no network, no metadata query, no pixels, catalogs or truth."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_discovery_execution import NO_EXCLUSIONS, _fixture, _freeze
from test_discovery_rev11_design import RELEASE, SCHEDULE

from indoria.discovery import execution, governance
from indoria.discovery.selection import (
    REV11A_FIXED_DOMAIN_UTC,
    SelectionDomainUnset,
    SelectionRule,
    fixed_domain_rule,
    is_scheduled,
    require_domain,
    rule_from_freeze,
    select_windows,
)


def test_the_frozen_fixed_domain_is_the_declared_interval_and_nothing_else_changes():
    fixed, calendar = fixed_domain_rule(), SelectionRule()
    assert REV11A_FIXED_DOMAIN_UTC == ("2026-01-02", "2026-10-01")
    assert (fixed.date_start_utc, fixed.date_end_utc) == REV11A_FIXED_DOMAIN_UTC
    assert fixed.checkpoint_ends_utc == () and fixed.checkpoint_not_before_utc == () and not is_scheduled(fixed)
    require_domain(fixed)
    changed = {k for k, v in asdict(fixed).items() if v != asdict(calendar)[k]}
    assert changed == {"date_end_utc", "checkpoint_ends_utc", "checkpoint_not_before_utc"}
    assert (fixed.n_windows, fixed.galactic_targets, fixed.max_windows_per_field, fixed.max_windows_per_night) == (42, (7, 7, 28), 1, 1)


def test_the_production_rule_comes_from_the_freeze_and_only_the_two_known_rules_are_accepted():
    for known in (SelectionRule(), fixed_domain_rule()):
        assert rule_from_freeze(json.loads(json.dumps(asdict(known)))) == known
    forged = json.loads(json.dumps(asdict(fixed_domain_rule())))
    for key, value in (("date_end_utc", "2026-10-02"), ("date_start_utc", "2026-01-01"), ("n_windows", 41), ("galactic_targets", [7, 7, 27])):
        with pytest.raises(SelectionDomainUnset):
            rule_from_freeze(forged | {key: value})


def test_the_seed_rule_is_unchanged_so_a_new_freeze_gives_a_new_seed():
    rows = [{"obsjd": 2461000.5 + i * 0.02, "expid": 1000 + i, "field": 500 + i // 5, "ccdid": 1, "qid": 1, "seeing": 2.0, "maglimit": 20.5,
             "ra": 10.0, "dec": 0.0, "filtercode": "zr", "pid": 1000 + i} for i in range(0)]
    assert select_windows(rows, "seed-a", fixed_domain_rule())["seed"] == "seed-a"
    assert "SHA-256(seed|window_key)" in select_windows(rows, "seed-b", fixed_domain_rule())["selector"]["priority"]


def _fixed_try(tmp_path, name, *, rule, release=None):
    _, products, body = _fixture(tmp_path)
    queries = []

    def transport(url, params):
        queries.append(dict(params)["QUERY"])
        return 200, body

    receipt = execution.run_execute(tmp_path / name, _freeze(tmp_path), None, metadata_transport=transport, exposure_exclusions=NO_EXCLUSIONS,
                                    offline_fixture_root=products, rule=rule, attempt={"execution_attempt_id": "rev11a-fixed-01"}, release_record=release)
    return receipt, queries


def test_a_fixed_domain_needs_no_release_record_and_a_shortfall_is_terminal_before_pixels(tmp_path):
    impossible = replace(SCHEDULE, date_start_utc="2025-11-01", date_end_utc="2025-11-30", checkpoint_ends_utc=(), checkpoint_not_before_utc=(),
                         n_windows=2, galactic_targets=(0, 0, 2))
    receipt, queries = _fixed_try(tmp_path, "fixed", rule=impossible)
    assert receipt["state"] == "TERMINAL_SHORTFALL" and receipt["pixels_opened"] is False and receipt["calendar_checkpoint"] is None
    assert queries and not list((tmp_path / "fixed").glob("windows*"))
    assert (tmp_path / "fixed" / "EXECUTION-RECEIPT.json").exists() and not (tmp_path / "fixed" / "CHECKPOINT-RECEIPT.json").exists()
    ledger = governance.AttemptLedger.canonical(__import__("hashlib").sha256(_freeze(tmp_path).read_bytes()).hexdigest())
    assert ledger.state("rev11a-fixed-01") == "SHORTFALL" and ledger.checkpoint_shortfalls() == []
    with pytest.raises(governance.AttemptLedgerError):  # terminal: the same attempt cannot be retried, and no other interval is tried
        _fixed_try(tmp_path, "again", rule=impossible)


def test_a_failed_metadata_response_is_an_infrastructure_failure_not_a_shortfall(tmp_path):
    rule = replace(SCHEDULE, date_start_utc="2025-11-01", date_end_utc="2025-11-30", checkpoint_ends_utc=(), checkpoint_not_before_utc=())
    _, products, _ = _fixture(tmp_path)
    receipt = execution.run_execute(tmp_path / "bad", _freeze(tmp_path), None, metadata_transport=lambda u, p: (200, b"<truncated"),
                                    exposure_exclusions=NO_EXCLUSIONS, offline_fixture_root=products, rule=rule,
                                    attempt={"execution_attempt_id": "rev11a-fixed-02"}, metadata_sleep=lambda s: None)
    assert receipt["state"] != "TERMINAL_SHORTFALL" and "METADATA_UNAVAILABLE" in json.dumps(receipt)
