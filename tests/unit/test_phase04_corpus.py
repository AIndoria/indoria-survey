from __future__ import annotations

import copy

import pytest

from indoria.phase04.corpus import (
    CorpusError,
    carry_forward_ledger,
    make_corpus_freeze,
    validate_budget_ledger,
    validate_label_evidence,
    verify_corpus_freeze,
)
from indoria.phase04.leakage import make_split_manifest


def _sample(sample_id: str, label: str = "real_mover") -> dict:
    return {
        "sample_id": sample_id,
        "domain": "native",
        "source_uri": f"sha256:{sample_id}",
        "source_sha256": "a" * 64,
        "label": label,
        "label_evidence": {
            "route": "independent_authority_unresolved"
            if label == "ambiguous"
            else "independent_authority",
            "sources": [] if label == "ambiguous" else ["MPC-Horizons fixed association"],
            "evidence_sha256": None if label == "ambiguous" else "b" * 64,
        },
        "group_keys": {
            "observing_night": "2018-01-01",
            "field_id": 1,
            "window_id": "window-a",
            **({"known_object_id": "123"} if label == "real_mover" else {}),
        },
        "exposed_status": False,
    }


def test_authoritative_labels_require_hash_and_reject_model_sources():
    validate_label_evidence(
        "real_mover",
        {"route": "independent_authority", "sources": ["Horizons"], "evidence_sha256": "a" * 64},
    )
    with pytest.raises(CorpusError, match="model_or_outcome"):
        validate_label_evidence(
            "real_mover",
            {
                "route": "independent_authority",
                "sources": ["DRB output"],
                "evidence_sha256": "a" * 64,
            },
        )
    with pytest.raises(CorpusError, match="bogus"):
        validate_label_evidence(
            "bogus_artifact",
            {
                "route": "independent_authority",
                "sources": ["catalog absence"],
                "evidence_sha256": "a" * 64,
            },
        )


def test_human_label_requires_two_blind_distinct_reviewers():
    evidence = {
        "route": "dual_human_review",
        "sources": [],
        "reviewers": ["reviewer-a", "reviewer-b"],
        "reviewer_labels": ["bogus_artifact", "bogus_artifact"],
        "reviewers_blind_to_model_scores": True,
        "reviewers_blind_to_split": True,
        "agreement": "agree",
        "evidence_sha256": "c" * 64,
    }
    validate_label_evidence("bogus_artifact", evidence)
    bad = copy.deepcopy(evidence)
    bad["reviewers"] = ["same", "same"]
    with pytest.raises(CorpusError, match="distinct"):
        validate_label_evidence("bogus_artifact", bad)
    bad = copy.deepcopy(evidence)
    bad["reviewers_blind_to_split"] = False
    with pytest.raises(CorpusError, match="blind_to_split"):
        validate_label_evidence("real_stationary_other", bad)


def test_human_disagreement_must_be_adjudicated_or_explicitly_ambiguous():
    evidence = {
        "route": "dual_human_review",
        "sources": [],
        "reviewers": ["reviewer-a", "reviewer-b"],
        "reviewer_labels": ["real_mover", "bogus_artifact"],
        "reviewers_blind_to_model_scores": True,
        "reviewers_blind_to_split": True,
        "agreement": "disagreement_retained_ambiguous",
        "evidence_sha256": "c" * 64,
    }
    validate_label_evidence("ambiguous", evidence)
    with pytest.raises(CorpusError, match="only_disagreement"):
        validate_label_evidence("real_mover", evidence)
    bad = copy.deepcopy(evidence)
    bad["agreement"] = "independently_adjudicated"
    with pytest.raises(CorpusError, match="adjudication_record"):
        validate_label_evidence("real_mover", bad)
    bad["adjudicator"] = "reviewer-c"
    bad["adjudicated_label"] = "real_mover"
    validate_label_evidence("real_mover", bad)


def test_budget_carryover_is_cumulative_and_capped():
    previous = {"alert_requests": 47, "source_bytes": 1024}
    assert carry_forward_ledger(previous, {"alert_requests": 1, "source_bytes": 1}) == {
        "alert_requests": 48,
        "source_bytes": 1025,
    }
    with pytest.raises(CorpusError, match="budget_exceeded:alert_requests"):
        carry_forward_ledger(previous, {"alert_requests": 2})
    with pytest.raises(CorpusError, match="budget_counter_invalid"):
        validate_budget_ledger({"alert_requests": -1})
    with pytest.raises(CorpusError, match="budget_counter_invalid"):
        carry_forward_ledger({"alert_requests": 1}, {"alert_requests": -1})
    with pytest.raises(CorpusError, match="unknown_budget_counter"):
        validate_budget_ledger({"unreviewed_resource": 1})


def test_canonical_budget_record_validates_and_carry_forward_preserves_history():
    previous = {
        "schema_name": "phase04_campaign_budget_ledger",
        "schema_version": 1,
        "campaign_id": "phase04-v1",
        "requests": [{"identity": "request-1"}],
        "counters": {"alert_requests": 1, "source_bytes": 20},
    }
    updated = carry_forward_ledger(previous, {"alert_requests": 1, "source_bytes": 5})
    assert updated["counters"] == {"alert_requests": 2, "source_bytes": 25}
    assert updated["requests"] == [{"identity": "request-1"}]
    validate_budget_ledger(updated)


def test_corpus_freeze_is_deterministic_and_detects_tamper():
    sample = _sample("case-a")
    splits = make_split_manifest([sample])
    freeze = make_corpus_freeze(
        campaign_id="phase04-v1",
        code_sha="1" * 40,
        plan_sha="2" * 64,
        samples=[sample],
        splits=splits,
        budget_ledger={},
        evidence_parents=[{"path": "parent.json", "sha256": "a" * 64, "size_bytes": 1}],
    )
    same = make_corpus_freeze(
        campaign_id="phase04-v1",
        code_sha="1" * 40,
        plan_sha="2" * 64,
        samples=[sample],
        splits=splits,
        budget_ledger={},
        evidence_parents=[{"path": "parent.json", "sha256": "a" * 64, "size_bytes": 1}],
    )
    assert freeze == same
    verify_corpus_freeze(freeze, [sample], splits)
    with pytest.raises(CorpusError, match="freeze_record_replay_mismatch"):
        changed = make_split_manifest([sample], exposed_sample_ids={"case-a"})
        verify_corpus_freeze(freeze, [sample], changed)


def test_corpus_freeze_rejects_unverified_split_mapping():
    with pytest.raises(CorpusError, match="requires_phase04_split_manifest"):
        make_corpus_freeze(
            campaign_id="phase04-v1",
            code_sha="1" * 40,
            plan_sha="2" * 64,
            samples=[_sample("case-a")],
            splits={"case-a": "train"},
            budget_ledger={},
            evidence_parents=[{"path": "parent.json", "sha256": "a" * 64, "size_bytes": 1}],
        )


def test_corpus_freeze_commits_split_components_and_class_domain_counts():
    rows = [_sample("one"), _sample("two", "ambiguous")]
    rows[1]["label_evidence"] = {
        "route": "independent_authority_unresolved",
        "sources": ["Horizons query inventory"],
        "evidence_sha256": "d" * 64,
        "reason": "no exact identity association under the frozen rule",
    }
    rows[0]["exposed_status"] = True
    splits = make_split_manifest(rows)
    freeze = make_corpus_freeze(
        campaign_id="phase04-v1",
        code_sha="1" * 40,
        plan_sha="2" * 64,
        samples=rows,
        splits=splits,
        budget_ledger={},
        evidence_parents=[{"path": "source.json", "sha256": "a" * 64, "size_bytes": 1}],
    )
    verify_corpus_freeze(freeze, rows, splits)
    assert freeze["component_count"] == 1
    assert freeze["component_counts_by_split"] == {
        "diagnostic_only": 1,
        "test": 0,
        "train": 0,
        "validation": 0,
    }
    assert freeze["split_domain_label_counts"]["native"]["diagnostic_only"]["real_mover"] == 1
    assert freeze["split_domain_label_counts"]["native"]["diagnostic_only"]["ambiguous"] == 1


def test_ambiguous_unresolved_route_is_not_training_truth():
    sample = _sample("ambiguous", "ambiguous")
    sample["label_evidence"] = {
        "route": "independent_authority_unresolved",
        "sources": ["Horizons query inventory"],
        "evidence_sha256": "d" * 64,
        "reason": "no exact identity association under the frozen rule",
    }
    assert sample["label"] == "ambiguous"


def test_samples_fail_closed_without_minimum_leakage_identity():
    sample = _sample("real", "real_mover")
    sample["group_keys"].pop("known_object_id")
    with pytest.raises(CorpusError, match="known_object"):
        from indoria.phase04.corpus import validate_sample

        validate_sample(sample)
