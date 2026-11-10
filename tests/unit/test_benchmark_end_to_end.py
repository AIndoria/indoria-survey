import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from indoria.benchmark.bundle import export_bundle, freeze_outputs
from indoria.benchmark.runner import case_freeze_record, run_case
from indoria.benchmark.schemas import canonical_sha256, seal_record
from indoria.benchmark.score import score_benchmark
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

PROJECT = Path(__file__).resolve().parents[2]


def _artifact(root: Path, path: Path, kind: str, media_type: str) -> dict:
    digest, size = sha256_file(path)
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": kind,
        "media_type": media_type,
    }


def _attestation(
    root: Path, input_freeze: dict, output_freeze: dict, output_path: Path
) -> tuple[dict, Path]:
    proof_path = root / "runs/phase03/commitments/coordinator-verified.json"
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    proof = seal_record(
        {
            "schema_name": "phase03_output_commitment_attestation",
            "schema_version": 1,
            "status": "coordinator_verified",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "verified_by": "synthetic_coordinator_test_fixture",
            "plan_id": input_freeze["plan_id"],
            "plan_sha256": input_freeze["plan_sha256"],
            "planning_ref": "refs/heads/main",
            "planning_commit_sha": "d" * 40,
            "planning_relative_path": "reports/evidence/phase03/candidate-output-freeze.json",
            "planning_file_sha256": sha256_file(output_path)[0],
            "input_freeze_record_sha256": canonical_sha256(input_freeze),
            "output_freeze_record_sha256": canonical_sha256(output_freeze),
            "output_freeze_file_sha256": sha256_file(output_path)[0],
            "code_head": output_freeze["code_head"],
            "case_order_sha256": canonical_sha256(output_freeze["case_order"]),
        }
    )
    atomic_json(proof_path, proof)
    return proof, proof_path


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap unavailable")
def test_synthetic_bundle_blind_run_freeze_then_score(monkeypatch, tmp_path):
    """Exercise the accepted Phase 02 CLI behind the real no-network sandbox."""
    from indoria.benchmark import runner

    code_head = "a" * 40
    monkeypatch.setattr(
        runner,
        "source_identity",
        lambda _source: {"git_dirty": False, "git_head": code_head},
    )
    observation = json.loads(
        (PROJECT / "data/fixtures/phase02/observation-set.json").read_text("utf-8")
    )
    bundle_dir = tmp_path / "bundle"
    bundle = export_bundle(
        PROJECT,
        bundle_dir,
        observation,
        PROJECT / "configs/phase02/detect-link.toml",
        engine_head=code_head,
        engine_plan_sha256=observation["plan_sha256"],
    )
    atomic_json(bundle_dir / "bundle.json", bundle)
    bundle_artifact = _artifact(
        tmp_path, bundle_dir / "bundle.json", "blind_bundle", "application/json"
    )
    vault_sentinel = tmp_path / "vault/truth/sentinel.json"
    vault_sentinel.parent.mkdir(parents=True)
    vault_sentinel.write_text('{"object_number":1,"positions":[[1,2]]}\n')
    before_blind_hash = sha256_file(vault_sentinel)[0]

    fixture_truth = json.loads((PROJECT / "data/fixtures/phase02/truth.json").read_text("utf-8"))
    truth_path = tmp_path / "truth/case.json"
    truth_path.parent.mkdir(parents=True)
    truth_value = seal_record(
        {
            "schema_name": "benchmark_truth",
            "schema_version": 1,
            "case_id": bundle["case_id"],
            "window_id": "synthetic-window",
            "object_number": 1,
            "observer": "I41",
            "observer_metadata": {"synthetic": True},
            "coordinate_frame": "ICRF",
            "time_scale": "UTC",
            "exposures": [
                {
                    "exposure_id": item["exposure_id"],
                    "midpoint_prediction": {
                        "ra_deg": fixture_truth["truth"][i]["ra_deg"],
                        "dec_deg": fixture_truth["truth"][i]["dec_deg"],
                        "ellipse_major_3sigma_arcsec": 0.6,
                        "ellipse_minor_3sigma_arcsec": 0.3,
                        "ellipse_theta_deg": 25.0,
                    },
                }
                for i, item in enumerate(observation["exposures"])
            ],
            "sources": [
                {
                    "kind": "synthetic_phase02_fixture",
                    "truth_file_sha256": sha256_file(PROJECT / "data/fixtures/phase02/truth.json")[
                        0
                    ],
                }
            ],
            "eligibility": {
                "geometrically_usable": [True] * 6,
                "usable_span_minutes": 50.0,
            },
            "strata": ["synthetic_engineering_only"],
        }
    )
    atomic_json(truth_path, truth_value)
    truth_artifact = _artifact(tmp_path, truth_path, "benchmark_truth", "application/json")

    input_freeze = seal_record(
        {
            "schema_name": "benchmark_freeze",
            "schema_version": 1,
            "status": "success",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "plan_id": "phase-03",
            "plan_sha256": "b" * 64,
            "code_head": code_head,
            "code_dirty": False,
            "source_inventory": {"synthetic": "fixture"},
            "environment": {"synthetic": True},
            "config_sha256": "c" * 64,
            "engine_config_sha256": observation["original_config"]["sha256"],
            "cases": [
                {
                    "case_id": bundle["case_id"],
                    "window_id": "synthetic-window",
                    "bundle": bundle_artifact,
                    "truth": truth_artifact,
                    "object_number": 1,
                    "strata": ["synthetic_engineering_only"],
                }
            ],
            "truth_sha256": canonical_sha256([truth_artifact["sha256"]]),
            "input_sha256": canonical_sha256([bundle_artifact["sha256"]]),
            "minimums_met": True,
            "selection_counts": {"cases": 1, "objects": 1, "windows": 1},
        }
    )
    result = run_case(
        tmp_path,
        {"case_id": bundle["case_id"], "bundle": bundle_artifact},
        source=PROJECT,
        python=str(PROJECT / ".venv/bin/python"),
        timeout=240,
        result_dir=tmp_path / "blind-results",
    )
    assert result["status"] == "success", result["process"]
    result_path = tmp_path / result["result_path"]
    atomic_json(result_path, result)
    case_record = case_freeze_record(tmp_path, result)
    output_freeze = freeze_outputs(
        tmp_path,
        [case_record],
        input_freeze_sha256=canonical_sha256(input_freeze),
        code_head=code_head,
    )
    output_freeze_path = tmp_path / "candidate-output-freeze.json"
    atomic_json(output_freeze_path, output_freeze)
    input_freeze_path = tmp_path / "input-freeze.json"
    atomic_json(input_freeze_path, input_freeze)
    assert sha256_file(output_freeze_path)[0]
    proof, proof_path = _attestation(tmp_path, input_freeze, output_freeze, output_freeze_path)
    proof_artifact = _artifact(
        tmp_path, proof_path, "phase03_output_commitment_attestation", "application/json"
    )

    with pytest.raises(ValueError, match="coordinator-verified output commitment"):
        score_benchmark(
            tmp_path,
            input_freeze,
            output_freeze,
            tmp_path,
            input_freeze_artifact=_artifact(
                tmp_path, input_freeze_path, "benchmark_freeze", "application/json"
            ),
            output_freeze_artifact=_artifact(
                tmp_path, output_freeze_path, "candidate_output_freeze", "application/json"
            ),
        )

    mismatched_proof = dict(proof)
    mismatched_proof["output_freeze_record_sha256"] = "e" * 64
    mismatched_proof = seal_record(
        {key: value for key, value in mismatched_proof.items() if key != "record_id"}
    )
    mismatched_proof_path = tmp_path / "runs/phase03/commitments/mismatched.json"
    atomic_json(mismatched_proof_path, mismatched_proof)
    with pytest.raises(ValueError, match="does not attest"):
        score_benchmark(
            tmp_path,
            input_freeze,
            output_freeze,
            tmp_path,
            input_freeze_artifact=_artifact(
                tmp_path, input_freeze_path, "benchmark_freeze", "application/json"
            ),
            output_freeze_artifact=_artifact(
                tmp_path, output_freeze_path, "candidate_output_freeze", "application/json"
            ),
            output_commitment_attestation=mismatched_proof,
            output_commitment_attestation_artifact=_artifact(
                tmp_path,
                mismatched_proof_path,
                "phase03_output_commitment_attestation",
                "application/json",
            ),
        )

    scores = score_benchmark(
        tmp_path,
        input_freeze,
        output_freeze,
        tmp_path,
        input_freeze_artifact=_artifact(
            tmp_path,
            input_freeze_path,
            "benchmark_freeze",
            "application/json",
        ),
        output_freeze_artifact=_artifact(
            tmp_path,
            output_freeze_path,
            "candidate_output_freeze",
            "application/json",
        ),
        output_commitment_attestation=proof,
        output_commitment_attestation_artifact=proof_artifact,
    )
    assert scores["denominators"]["frozen_cases"] == 1
    assert scores["denominators"]["executed_cases"] == 1
    assert scores["case_scores"][0]["truth_appearances"] == 6
    assert scores["case_scores"][0]["recovered"] is True
    assert scores["case_scores"][0]["strata"] == ["synthetic_engineering_only"]
    velocity_vectors = [
        row["velocity_residual_east_north_arcsec_min"]
        for row in scores["case_scores"][0]["tracklets"]
        if row["velocity_residual_east_north_arcsec_min"] is not None
    ]
    assert velocity_vectors
    expected_velocity_rms = (
        sum(east**2 + north**2 for east, north in velocity_vectors) / len(velocity_vectors)
    ) ** 0.5
    assert scores["metrics"]["velocity_residual_rms_arcsec_min"] == pytest.approx(
        expected_velocity_rms
    )
    assert scores["metrics"]["normalized_squared_astrometric_residual_median"] is not None
    score_path = tmp_path / "scores/phase03.json"
    score_path.parent.mkdir(parents=True)
    atomic_json(score_path, scores)

    relocated = tmp_path / "relocated-workspace"
    bundle_parent = (tmp_path / bundle_artifact["path"]).parent
    shutil.copytree(bundle_parent, relocated / bundle_parent.relative_to(tmp_path))
    artifacts = [
        *output_freeze["outputs"],
        *(case["bundle"] for case in output_freeze["cases"]),
        *(case["truth"] for case in input_freeze["cases"]),
    ]
    for artifact in artifacts:
        source = tmp_path / artifact["path"]
        target = relocated / artifact["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    relocated_freeze = relocated / "candidate-output-freeze.json"
    relocated_input = relocated / "input-freeze.json"
    relocated_proof = relocated / proof_path.relative_to(tmp_path)
    relocated_freeze.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output_freeze_path, relocated_freeze)
    shutil.copyfile(input_freeze_path, relocated_input)
    relocated_proof.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(proof_path, relocated_proof)
    vault_sentinel.write_text('{"object_number":999999,"positions":[[90,-40]]}\n')
    assert sha256_file(vault_sentinel)[0] != before_blind_hash

    from indoria.benchmark import replay

    monkeypatch.setattr(
        replay,
        "source_identity",
        lambda _source: {"git_dirty": False, "git_head": code_head},
    )
    replayed = replay.replay_benchmark(
        relocated,
        relocated_freeze,
        source=PROJECT,
        python=str(PROJECT / ".venv/bin/python"),
        offline=True,
    )
    assert replayed["status"] == "success"
    assert replayed["cases"] == [{"case_id": bundle["case_id"], "status": "identical_science"}]
    score_replay = replay.replay_benchmark(
        tmp_path,
        score_path,
        source=PROJECT,
        python=str(PROJECT / ".venv/bin/python"),
        offline=True,
    )
    assert score_replay["scoring_recomputed"] is True
    relocated_scores = score_benchmark(
        relocated,
        input_freeze,
        output_freeze,
        relocated,
        input_freeze_artifact=_artifact(
            relocated,
            relocated_input,
            "benchmark_freeze",
            "application/json",
        ),
        output_freeze_artifact=_artifact(
            relocated,
            relocated_freeze,
            "candidate_output_freeze",
            "application/json",
        ),
        output_commitment_attestation=proof,
        output_commitment_attestation_artifact=_artifact(
            relocated,
            relocated_proof,
            "phase03_output_commitment_attestation",
            "application/json",
        ),
    )
    assert relocated_scores["metrics"] == scores["metrics"]
    relocated_score_path = relocated / "scores/phase03.json"
    relocated_score_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(score_path, relocated_score_path)
    relocated_score_replay = replay.replay_benchmark(
        relocated,
        relocated_score_path,
        source=PROJECT,
        python=str(PROJECT / ".venv/bin/python"),
        offline=True,
    )
    assert relocated_score_replay["scoring_recomputed"] is True


def test_bundle_exports_archive_query_artifact_relative_path(tmp_path):
    """Cadence-first Phase 02 metadata parents retain the archive schema path key."""
    observation = json.loads(
        (PROJECT / "data/fixtures/phase02/observation-set.json").read_text("utf-8")
    )
    metadata_path = PROJECT / "data/fixtures/ztf-science/metadata.csv"
    metadata_sha, metadata_size = sha256_file(metadata_path)
    query_artifact = {
        "kind": "metadata_csv",
        "relative_path": metadata_path.relative_to(PROJECT).as_posix(),
        "sha256": metadata_sha,
        "size_bytes": metadata_size,
    }
    observation["query_artifacts"] = [query_artifact]
    bundle_dir = tmp_path / "relative-query-artifact-bundle"
    bundle = export_bundle(
        PROJECT,
        bundle_dir,
        observation,
        PROJECT / "configs/phase02/detect-link.toml",
        engine_head="a" * 40,
        engine_plan_sha256=observation["plan_sha256"],
    )
    exported = json.loads((bundle_dir / bundle["observation_set"]).read_text("utf-8"))
    assert exported["query_artifacts"] == [query_artifact]
    assert any(item["path"] == query_artifact["relative_path"] for item in bundle["inputs"])
