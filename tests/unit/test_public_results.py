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
        elif isinstance(value, str) and (
            key.endswith(("commit", "_sha256")) or key in {"audit_chain_head", "sha256"}
        ):
            yield key, value
    for key, value in walk(RESULTS):
        pattern = HEX40 if key.endswith("commit") else HEX64
        assert pattern.match(value), (key, value)
    assert all(e["tag"].startswith("research/") for e in RESULTS["experiments"] if e["tag"] is not None)
    assert [e["id"] for e in RESULTS["experiments"] if e["tag"] is None] == ["phase07-rev11a"]  # a branch-identified attempt, never a headline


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


def test_revision_11a_is_a_terminal_pre_pixel_shortfall_and_not_a_result():
    r = _experiment("phase07-rev11a")
    assert r["outcome"] == "SELECTION_SHORTFALL_INCONCLUSIVE" and r["result"] is None
    assert r["design"]["observing_interval_utc"] == ["2026-01-02", "2026-10-01"]
    assert r["selection"]["accepted_metadata_rows"] == 73042 and r["selection"]["qualifying_five_exposure_candidate_windows"] == 0
    assert r["pixels_opened"] is False and r["candidates_generated"] is False and r["truth_or_catalog_query_performed"] is False
    page, readme = (ROOT / "docs/results.md").read_text(), (ROOT / "README.md").read_text()
    for identity in (r["code_commit"], r["plandoc_sha256"], r["freeze_sha256"], r["selection"]["selection_manifest_sha256"], r["selection"]["execution_receipt_sha256"]):
        assert identity in page, identity
    assert "73,042" in page and "Rev-11A" in readme
    lead = readme.split("\n## ", 1)[0]
    assert not re.search(r"rev(?:ision)?[- ]11a\b", lead, re.IGNORECASE)


def test_results_page_states_the_same_headline_numbers():
    page = (ROOT / "docs/results.md").read_text()
    for needle in ("30 distinct numbered asteroids", "2 of 11", "HOLD", "No result yet", "2028-07-03", "0b18272", "a760852", "cc606ea"):
        assert needle in page, needle


def test_readme_leads_with_the_rev10_result_and_never_claims_discovery():
    readme = (ROOT / "README.md").read_text()
    assert readme.startswith("# Indoria Survey\n")
    lead = readme.split("\n## ", 1)[0].replace("**", "")
    rev10 = _experiment("phase07-rev10")
    count = rev10["distinct_numbered_asteroids_recovered"]
    assert "Rev-10" in lead and f"independently recovered {count} known asteroids" in lead
    assert "Both search methods failed" in lead and "stationary chains" in lead
    assert "every reported track later matched a known object" in lead
    assert re.search(r"\bRev-11\b", readme)
    assert "discovered 30" not in readme.lower()
    assert "docs/results.md" in readme and "THIRD_PARTY_NOTICES.md" in readme


def test_citation_metadata_matches_the_package():
    cff = (ROOT / "CITATION.cff").read_text()
    pyproject = (ROOT / "pyproject.toml").read_text()
    version = re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE).group(1)
    assert 'cff-version: 1.2.0' in cff and f'version: "{version}"' in cff
    assert "license: GPL-3.0-or-later" in cff and 'license = "GPL-3.0-or-later"' in pyproject
    assert "https://github.com/AIndoria/indoria-survey" in cff
    assert "orcid" not in cff.lower() and "affiliation" not in cff.lower()


def test_iers_bulletin_b_is_marked_pending_and_not_licensed():
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()
    row = next(line for line in notices.splitlines() if line.startswith("| `bulb.dat`"))
    assert "pending direct confirmation from IERS" in row and "a3f778764ebff369035a98f20c99f293f9da83ce3eb27617582e25bf87787341" in row
    assert "Distribution Statement A" in notices and "permitted as long as they have not been modified" in notices
    assert "are considered public domain" in notices and "CC0" in notices


def test_tags_and_historical_commits_are_named_in_the_results_page():
    page = (ROOT / "docs/results.md").read_text()
    rev10, rev11 = _experiment("phase07-rev10"), _experiment("phase07-rev11")
    assert rev10["code_commit"] == "0b18272ac9e70468cfe786fc11161298a035531b" and rev10["code_commit"][:7] in page
    assert rev11["code_commit"] == "a7608528235fa84405f375ff4a7d1d9605e9ef26" and rev11["code_commit"] in page
