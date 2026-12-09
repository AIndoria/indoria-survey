"""The public results summary is self-consistent and agrees with docs/results.md (it substantiates the README without the planning repository)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = json.loads((ROOT / "docs/results.json").read_text())
HEX40, HEX64 = re.compile(r"^[0-9a-f]{40}$"), re.compile(r"^[0-9a-f]{64}$")


def _experiment(name):
    return next(e for e in RESULTS["experiments"] if e["id"] == name)


def test_results_file_matches_its_recorded_hash():
    recorded = (ROOT / "docs/results.sha256").read_text().split()
    assert recorded[1] == "results.json"
    assert hashlib.sha256((ROOT / "docs/results.json").read_bytes()).hexdigest() == recorded[0]


def test_every_identity_is_a_full_hash_and_every_tag_is_research_scoped():
    def walk(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from walk(v, k)
        elif isinstance(value, str) and (key.endswith("commit") or key.endswith("_sha256") or key in {"audit_chain_head", "sha256"}):
            yield key, value
    for key, value in walk(RESULTS):
        pattern = HEX40 if key.endswith("commit") else HEX64
        assert pattern.match(value), (key, value)
    assert all(e["tag"].startswith("research/") for e in RESULTS["experiments"])


def test_revision_10_counts_are_consistent_and_the_verdict_is_fail():
    rev10 = _experiment("phase07-rev10")
    a, b = (set(rev10["arms"][arm]["recovered_numbered_asteroids"]) for arm in "AB")
    assert (len(a & b), len(a - b), len(b - a)) == (rev10["recovered_by_both"], rev10["recovered_only_by_a"], rev10["recovered_only_by_b"])
    assert len(a | b) == rev10["distinct_numbered_asteroids_recovered"] == len(rev10["distinct_numbered_asteroids"]) == 30
    assert sorted(a | b) == rev10["distinct_numbered_asteroids"]
    assert rev10["verdicts"] == {"A": "FAIL", "B": "FAIL"}
    assert all(rev10["gate_outcomes"][arm] == {"P1": "INCONCLUSIVE", "P2": "FAIL", "P3": "INCONCLUSIVE", "P4": "PASS", "P5": "PASS"} for arm in "AB")
    assert rev10["executed_windows"] + rev10["acquisition_unavailable_windows"] == rev10["selected_windows"]
    assert all(rev10["arms"][arm]["bright_eligible"] == 15 for arm in "AB")  # below the frozen denominator of 30


def test_revision_11_has_no_result_and_phase_06_is_a_hold():
    rev11 = _experiment("phase07-rev11")
    assert rev11["result"] is None and rev11["status"] == "FROZEN_AUTHORIZED_NO_RESULT"
    assert rev11["design"]["first_checkpoint_not_before"] == "2028-07-03"
    assert _experiment("phase06-package0")["status"] == "HOLD"
    assert _experiment("phase05")["recovered_known_object_windows"] == 2


def test_results_page_states_the_same_headline_numbers():
    page = (ROOT / "docs/results.md").read_text()
    for needle in ("30 distinct numbered asteroids", "2 of 11", "HOLD", "No result yet", "2028-07-03", "0b18272", "a760852", "cc606ea"):
        assert needle in page, needle
