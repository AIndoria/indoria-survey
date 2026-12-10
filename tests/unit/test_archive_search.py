"""Retrospective archive search: mechanical batch derivation, exclusions, fallback and governance. Synthetic data only: no network,
no pixels, no truth."""

import json
from dataclasses import asdict, replace

import pytest
from test_discovery_execution import NO_EXCLUSIONS, _fixture, _freeze

from indoria.discovery import acceptance, archive_search, execution, governance, metadata
from indoria.discovery.selection import (
    SelectionDomainUnset,
    SelectionRule,
    archive_rule,
    ecliptic_beta_deg,
    galactic_b_deg,
    rule_from_freeze,
)

SMALL = replace(archive_rule(), galactic_targets=(1, 1, 3), n_windows=5, max_abs_ecliptic_latitude_deg=90.0)
JD0 = 2460000.5  # 2023-02-25


def _coord(lo, hi):
    for ra in range(0, 360, 3):
        for dec in range(-60, 61, 3):
            if lo <= abs(galactic_b_deg(ra, dec)) < hi and abs(ecliptic_beta_deg(ra, dec)) < 80:
                return float(ra), float(dec)
    raise AssertionError("no coordinate")


COORDS = (_coord(0, 8), _coord(12, 22), _coord(40, 80))


def _rows(per_stratum):
    """One feasible five-exposure window per (field, night): windows i of stratum g are on distinct fields and distinct nights."""
    rows, n = [], 0
    for g, count in enumerate(per_stratum):
        ra, dec = COORDS[g]
        for _ in range(count):
            n += 1
            for j in range(5):
                rows.append({"filtercode": "zr", "imgtypecode": "o", "infobits": 0, "seeing": 2.0, "maglimit": 20.5, "obsjd": JD0 + n + j * 0.01,
                             "expid": str(10000 + n * 10 + j), "field": str(100 + n), "ccdid": "1", "qid": "1", "ra": ra, "dec": dec,
                             "filefracday": f"{n:04d}{j}", "obsdate": ""})
    return rows


def test_batch_seed_is_a_pure_function_of_campaign_seed_and_batch_number():
    assert archive_search.batch_seed("c", 1) == archive_search.batch_seed("c", 1)
    assert len({archive_search.batch_seed("c", k) for k in (1, 2, 3)} | {archive_search.batch_seed("d", 1)}) == 4


def test_schedule_is_mechanical_disjoint_and_independent_of_any_execution():
    rows = _rows((3, 4, 14))
    schedule = archive_search.derive_schedule(rows, "seed", SMALL, set(), set())
    again = archive_search.derive_schedule(rows, "seed", SMALL, set(), set())
    assert schedule == again
    live = [b for b in schedule if b["status"] == "SELECTED"]
    assert schedule[-1]["status"] == "EXHAUSTED" and sum(b["windows"] for b in live) == 21
    seen_ids, seen_fns = set(), set()
    for b in live:
        assert not (set(b["exposure_ids"]) & seen_ids) and not ({tuple(x) for x in b["field_nights"]} & seen_fns)
        seen_ids |= set(b["exposure_ids"])
        seen_fns |= {tuple(x) for x in b["field_nights"]}
    # a later batch can be derived directly from the schedule's earlier windows (what a later freeze does) and gives the same roster
    ids, fns = archive_search.exclusions_before_batch(schedule, 3, set(), set())
    direct = archive_search.select_batch(rows, "seed", 3, SMALL, ids, fns)
    assert [w["window_key"] for w in direct["windows"]] == schedule[2]["window_keys"]


def test_exact_targets_while_possible_then_predeclared_fallback_then_exhaustion_without_stopping_the_campaign():
    schedule = archive_search.derive_schedule(_rows((2, 3, 12)), "seed", SMALL, set(), set())
    targets = [tuple(b["applied_targets"]) for b in schedule]
    assert targets[0] == (1, 1, 3) and schedule[0]["fallback_applied"] is False
    assert targets[1] == (1, 1, 3)  # low stratum has 2: still exact
    assert targets[2] == (0, 1, 3) and schedule[2]["fallback_applied"] and schedule[2]["fallback_steps"]  # low exhausted, mid and high continue
    assert targets[3] == (0, 0, 3)  # mid exhausted, high continues
    assert schedule[-1]["status"] == "EXHAUSTED" and sum(b["windows"] for b in schedule) == 17
    for b in schedule:  # never borrows a window from another stratum
        assert b["windows"] == sum(b["applied_targets"])


def test_base_exclusions_are_never_selected():
    rows = _rows((1, 1, 3))
    first = archive_search.select_batch(rows, "seed", 1, SMALL, set(), set())
    taken = {str(e) for w in first["windows"] for e in w["exposure_ids"]}
    second = archive_search.select_batch(rows, "seed", 1, SMALL, taken, set())
    assert second["status"] == "EXHAUSTED"
    by_night = archive_search.select_batch(rows, "seed", 1, SMALL, set(), {(str(w["field"]), w["night"]) for w in first["windows"]})
    assert by_night["status"] == "EXHAUSTED"


def test_pool_pins_are_verified(tmp_path):
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps(_rows((0, 0, 1))))
    pin = {"path": str(pool), "sha256": archive_search.sha256_file(pool), "rows": 5}
    assert len(archive_search.load_pools([pin], tmp_path)) == 5
    with pytest.raises(ValueError):
        archive_search.load_pools([{**pin, "sha256": "0" * 64}], tmp_path)
    with pytest.raises(ValueError):
        archive_search.load_pools([{**pin, "rows": 4}], tmp_path)


def test_archive_rule_is_the_frozen_domain_and_only_three_rules_are_accepted():
    rule = archive_rule()
    assert (rule.date_start_utc, rule.date_end_utc) == ("2020-02-02", "2025-12-31")
    assert (rule.n_windows, rule.galactic_targets, rule.max_windows_per_field, rule.max_windows_per_night) == (42, (7, 7, 28), 1, 1)
    assert rule_from_freeze(json.loads(json.dumps(asdict(rule)))) == rule
    assert rule_from_freeze(json.loads(json.dumps(asdict(SelectionRule())))) == SelectionRule()
    with pytest.raises(SelectionDomainUnset):
        rule_from_freeze(json.loads(json.dumps(asdict(rule))) | {"date_end_utc": "2026-01-01"})


def test_archive_purpose_is_non_prospective_single_execution_and_has_no_replays():
    assert "archive_search" in governance.PURPOSES
    base = {"execution_attempt_id": "arch-a1-01", "purpose": "archive_search"}
    governance.validate_authorisation_attempt(base)
    with pytest.raises(governance.AuthorisationError):
        governance.validate_authorisation_attempt({**base, "replays_consumed_attempts": ["other"]})
    verdict = acceptance.non_prospective({"arm": "A", "verdict": "PASS", "gates": []}, "archive_search")
    assert verdict["verdict"] == acceptance.NOT_PROSPECTIVE_ARCHIVE and verdict["prospective"] is False


def _archive_freeze(tmp_path, pool_rows, batch=1):
    pool = tmp_path / "archive-pool.json"
    pool.write_text(json.dumps(pool_rows))
    pin = {"path": str(pool), "sha256": archive_search.sha256_file(pool), "rows": len(pool_rows)}
    import hashlib
    block = {"campaign_id": archive_search.CAMPAIGN_ID, "batch": batch, "campaign_seed": None, "pools": [pin],
             "combined_pool_sha256": hashlib.sha256(pin["sha256"].encode()).hexdigest()}
    package = json.loads(_freeze(tmp_path).read_text()) | {"archive_search": block}
    path = tmp_path / "archive-freeze.json"
    path.write_text(json.dumps(package))
    return path


def _pool_from_fixture(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    parsed, _ = metadata.fetch_metadata(replace(SelectionRule(), date_start_utc="2025-11-01", date_end_utc="2025-11-30", checkpoint_ends_utc=(),
                                                checkpoint_not_before_utc=()), lambda u, p: (200, body), lambda d, b: None)
    return metadata.canonical_pool(parsed.rows), products


def test_archive_execute_uses_only_the_pinned_pool_and_never_queries_the_archive(tmp_path):
    pool, products = _pool_from_fixture(tmp_path)
    rule = SelectionRule(date_start_utc="2025-11-01", date_end_utc="2025-11-30", n_windows=1, galactic_targets=(0, 0, 1),
                         max_abs_ecliptic_latitude_deg=90.0, checkpoint_ends_utc=(), checkpoint_not_before_utc=())
    freeze = _archive_freeze(tmp_path, pool)

    def no_network(url, params):
        raise AssertionError("an archive-search execute must not query archive metadata")

    receipt = execution.run_execute(tmp_path / "out", freeze, None, metadata_transport=no_network, exposure_exclusions=NO_EXCLUSIONS,
                                    offline_fixture_root=products, rule=rule, attempt={"execution_attempt_id": "arch-a1-01", "purpose": "archive_search"})
    assert receipt["purpose"] == "archive_search" and receipt["prospective"] is False
    selection = json.loads((tmp_path / "out" / "selection" / "selection-manifest.json").read_text())
    assert selection["status"] == "SELECTED" and selection["archive_search"]["batch"] == 1 and selection["archive_search"]["fallback_applied"] is False
    with pytest.raises(governance.AttemptLedgerError):  # one execution per batch freeze
        execution.run_execute(tmp_path / "out2", freeze, None, metadata_transport=no_network, exposure_exclusions=NO_EXCLUSIONS,
                              offline_fixture_root=products, rule=rule, attempt={"execution_attempt_id": "arch-a1-02", "purpose": "archive_search"})


def test_purpose_and_the_freeze_archive_block_must_go_together(tmp_path):
    pool, products = _pool_from_fixture(tmp_path)
    rule = SelectionRule(date_start_utc="2025-11-01", date_end_utc="2025-11-30", n_windows=1, galactic_targets=(0, 0, 1),
                         max_abs_ecliptic_latitude_deg=90.0, checkpoint_ends_utc=(), checkpoint_not_before_utc=())
    with pytest.raises(governance.AuthorisationError):  # archive freeze, primary purpose
        execution.run_execute(tmp_path / "a", _archive_freeze(tmp_path, pool), None, metadata_transport=lambda u, p: (200, b""),
                              exposure_exclusions=NO_EXCLUSIONS, offline_fixture_root=products, rule=rule, attempt={"execution_attempt_id": "x-01"})
    with pytest.raises(governance.AuthorisationError):  # ordinary freeze, archive purpose
        execution.run_execute(tmp_path / "b", _freeze(tmp_path), None, metadata_transport=lambda u, p: (200, b""), exposure_exclusions=NO_EXCLUSIONS,
                              offline_fixture_root=products, rule=rule, attempt={"execution_attempt_id": "x-02", "purpose": "archive_search"})
