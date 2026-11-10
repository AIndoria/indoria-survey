"""Validate the retained cadence-first Phase 03 campaign without acquisition."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

import pytest

from indoria.benchmark.replay import replay_benchmark
from indoria.benchmark.schemas import canonical_sha256, validate_record, verify_artifact

PROJECT = Path(__file__).resolve().parents[2]
CAMPAIGN = "data/derived/phase03-cadence-first-v1"
SCORE = "runs/phase03/scores/38ce2b5fa4e526eb282605ca951de82aaf8ea5d72bfc37f9ddd6dc885060d0c0.json"
EXPECTED = {
    "code_head": "88aa67d8d0a08b8adc2b8bafec2c96a0fa73c0d6",
    "scorer_code_head": "30f9db165129076cb0f983ba03c94287511f7532",
    "freeze_b_sha256": "d46fa6a5f4ee26cc62fde10f55309131daaa255177066a525f7ce1050d8ee76b",
    "freeze_c_sha256": "a510faa9c11bb42532b1eb6648dc84eb78e09a29ea77886921367ce6ef4d2621",
    "score_sha256": "155a3281f25f2d9eafd04405a465f757d302b87191c3e9d579a3888a82f2b8d2",
    "score_record_id": "sha256:38ce2b5fa4e526eb282605ca951de82aaf8ea5d72bfc37f9ddd6dc885060d0c0",
    "attestation_sha256": "43841e73c05d27d2f4bb241c7b0798d2f5f4aa1b7f61fc3e899821fd59cb00c7",
    "correction_freeze_sha256": "89016d5db436a0f21abfa196070efae5a75a0d6dd71ddf8c244e6be83b0cedb3",
    "case_order": [
        "1a4e02ca3f673c0f8971e28a",
        "ffd9068e7106b4eb6c0ba7b7",
        "533ef0ef5f29b7781d5350d0",
        "a370541b15016a876114fdd9",
        "50eb277f38aeb8dd542d1cb5",
        "99894b3040c7c93c7365deb0",
        "36b416888b93d4db4c3e4a57",
        "6589e20c2d30af60589516ba",
    ],
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _retained_root() -> Path:
    value = os.environ.get("INDORIA_PHASE03_RETAINED_ROOT", str(PROJECT))
    root = Path(value).expanduser().resolve(strict=True)
    if not root.is_dir():
        pytest.fail(f"enabled Phase 03 integration retained root is not a directory: {root}")
    return root


def _governance_root() -> Path:
    value = os.environ.get("INDORIA_PHASE03_GOVERNANCE_ROOT", str(PROJECT))
    root = Path(value).expanduser().resolve(strict=True)
    if not root.is_dir():
        pytest.fail(f"enabled Phase 03 integration governance root is not a directory: {root}")
    return root


@pytest.mark.integration
def test_phase03_public_frozen_campaign(monkeypatch):
    if os.environ.get("INDORIA_RUN_PHASE03") != "1":
        pytest.skip("set INDORIA_RUN_PHASE03=1 to validate the retained Phase 03 campaign")

    # This integration only reads immutable campaign artifacts and runs the
    # offline score replay. Fail immediately if any code path tries networking.
    def deny_network(*_args, **_kwargs):
        raise AssertionError("frozen Phase 03 integration attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)

    root = _retained_root()
    governance = _governance_root()
    campaign = root / CAMPAIGN
    freeze_b_path = campaign / "freeze-b.json"
    freeze_c_path = campaign / "freeze-c-distinct-preparation.json"
    attestation_path = campaign / "output-commitment-attestation.json"
    score_path = root / SCORE
    correction_freeze_path = (
        governance / "reports/evidence/phase03/scorer-correction-freeze-2026-11-10.json"
    )
    budget_paths = [
        campaign / "campaign-budget.json",
        campaign / "execution-budget.json",
    ]
    for artifact in (
        freeze_b_path,
        freeze_c_path,
        attestation_path,
        score_path,
        correction_freeze_path,
        *budget_paths,
    ):
        if not artifact.is_file():
            pytest.fail(f"enabled frozen Phase 03 integration lacks required artifact: {artifact}")

    immutable_hashes_before = {
        "freeze_b": _sha256(freeze_b_path),
        "freeze_c": _sha256(freeze_c_path),
        "attestation": _sha256(attestation_path),
        "score": _sha256(score_path),
        "correction_freeze": _sha256(correction_freeze_path),
        "campaign_budget": _sha256(budget_paths[0]),
        "execution_budget": _sha256(budget_paths[1]),
    }
    assert immutable_hashes_before["freeze_b"] == EXPECTED["freeze_b_sha256"]
    assert immutable_hashes_before["freeze_c"] == EXPECTED["freeze_c_sha256"]
    assert immutable_hashes_before["score"] == EXPECTED["score_sha256"]
    assert immutable_hashes_before["attestation"] == EXPECTED["attestation_sha256"]
    assert immutable_hashes_before["correction_freeze"] == EXPECTED["correction_freeze_sha256"]

    freeze_b = validate_record(json.loads(freeze_b_path.read_text("utf-8")), "benchmark_freeze")
    freeze_c = validate_record(
        json.loads(freeze_c_path.read_text("utf-8")), "candidate_output_freeze"
    )
    attestation = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "phase03_output_commitment_attestation"
    )
    score = validate_record(json.loads(score_path.read_text("utf-8")), "benchmark_scores")
    correction = json.loads(correction_freeze_path.read_text("utf-8"))

    assert freeze_b["minimums_met"] is True
    assert correction["benchmark_config_sha256"] == _sha256(
        PROJECT / "configs/phase03/benchmark.toml"
    )
    assert correction["cadence_config_sha256"] == _sha256(
        PROJECT / "configs/phase03/cadence-first.toml"
    )
    assert freeze_b["config_sha256"] == correction["cadence_config_sha256"]
    assert freeze_b["engine_config_sha256"] == _sha256(PROJECT / "configs/phase02/detect-link.toml")
    assert freeze_b["code_head"] == EXPECTED["code_head"]
    assert freeze_b["selection_counts"] == {
        "cases": 8,
        "objects": 7,
        "windows": 8,
        "nights": 6,
        "primary_strata": ["bright_clean", "faint", "slow"],
        "primary_stratum_counts": {
            "bright_clean": 1,
            "crowded": 0,
            "faint": 1,
            "fast": 0,
            "incomplete": 0,
            "slow": 6,
        },
        "bright_clean_cases": 3,
    }
    expected_order = EXPECTED["case_order"]
    assert [item["case_id"] for item in freeze_b["cases"]] == expected_order
    assert freeze_c["case_order"] == expected_order
    assert freeze_c["input_freeze_sha256"] == canonical_sha256(freeze_b)
    assert freeze_c["code_head"] == EXPECTED["code_head"]
    assert len(freeze_c["cases"]) == 8
    assert all(
        item["status"] == "success" and item["failure_code"] is None for item in freeze_c["cases"]
    )

    for descriptor in freeze_c["outputs"]:
        verify_artifact(root, descriptor)
    assert len(freeze_c["outputs"]) == 80

    assert attestation["status"] == "coordinator_verified"
    assert attestation["code_head"] == freeze_b["code_head"] == freeze_c["code_head"]
    assert attestation["input_freeze_record_sha256"] == canonical_sha256(freeze_b)
    assert attestation["output_freeze_record_sha256"] == canonical_sha256(freeze_c)
    assert attestation["output_freeze_file_sha256"] == EXPECTED["freeze_c_sha256"]
    assert attestation["case_order_sha256"] == canonical_sha256(expected_order)
    assert attestation["planning_ref"] == "refs/heads/main"
    assert correction["schema_name"] == "phase03_scorer_correction_freeze"
    assert correction["status"] == "coordinator_reviewed_frozen_before_real_pair_access"
    assert correction["original_blind_code"] == EXPECTED["code_head"]
    assert correction["corrected_code"] == EXPECTED["scorer_code_head"]
    scorer_path = PROJECT / "src/indoria/benchmark/score.py"
    assert correction["scorer_sha256"] == _sha256(scorer_path)
    assert correction["freeze_b_file_sha256"] == EXPECTED["freeze_b_sha256"]
    assert correction["freeze_c_file_sha256"] == EXPECTED["freeze_c_sha256"]
    assert correction["blind_cases_rerun"] is False
    assert correction["real_truth_or_outputs_accessed_during_repair"] is False

    assert score["record_id"] == EXPECTED["score_record_id"]
    assert score["input_freeze_artifact"]["sha256"] == EXPECTED["freeze_b_sha256"]
    assert score["output_freeze_artifact"]["sha256"] == EXPECTED["freeze_c_sha256"]
    assert (
        score["output_commitment_attestation_artifact"]["sha256"] == EXPECTED["attestation_sha256"]
    )
    assert score["input_freeze_sha256"] == canonical_sha256(freeze_b)
    assert score["output_freeze_sha256"] == canonical_sha256(freeze_c)
    assert score["denominators"]["frozen_cases"] == 8
    assert score["denominators"]["recovered_object_windows"] == 1
    assert score["metrics"]["unconditional_object_window_recovery"] == pytest.approx(1 / 8)
    assert score["metrics_by_stratum"]["bright_clean"]["object_windows"] == 3
    assert score["metrics_by_stratum"]["bright_clean"]["recovered_object_windows"] == 0
    assert score["metrics_by_stratum"]["bright_clean"]["raw_detected_appearances"] == 17
    assert (
        score["metrics_by_stratum"]["bright_clean"]["post_stationarity_detected_appearances"] == 7
    )

    replay = replay_benchmark(
        root,
        score_path.relative_to(root),
        source=PROJECT,
        python=str(PROJECT / ".venv/bin/python"),
        offline=True,
    )
    assert replay["status"] == "success"
    assert replay["integrity"] == "passed"
    assert replay["scoring_recomputed"] is True
    assert replay["record_id"] == EXPECTED["score_record_id"]

    immutable_hashes_after = {
        "freeze_b": _sha256(freeze_b_path),
        "freeze_c": _sha256(freeze_c_path),
        "attestation": _sha256(attestation_path),
        "score": _sha256(score_path),
        "correction_freeze": _sha256(correction_freeze_path),
        "campaign_budget": _sha256(budget_paths[0]),
        "execution_budget": _sha256(budget_paths[1]),
    }
    assert immutable_hashes_after == immutable_hashes_before
