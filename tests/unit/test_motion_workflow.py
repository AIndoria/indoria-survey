import hashlib
import json
import shutil
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from indoria.cli.motion import run_motion
from indoria.errors import CapacityError, FitsError
from indoria.experiments import workflow
from indoria.experiments.config import load_phase02_config
from indoria.experiments.provenance import environment_identity
from indoria.experiments.schemas import seal_record
from indoria.experiments.tier_a import evaluate_tier_a, run_tier_a_grid
from indoria.experiments.workflow import replay_motion_run, run_detect_link


def _workspace(root: Path) -> Path:
    root.mkdir(parents=True)
    fixture = Path(__file__).parents[2] / "data/fixtures/phase02"
    shutil.copytree(fixture, root / "data/fixtures/phase02")
    shutil.copytree(Path(__file__).parents[2] / "configs/phase02", root / "configs/phase02")
    return root


def test_mocked_full_detect_link_replay_after_workspace_relocation_and_no_cache(tmp_path):
    original = _workspace(tmp_path / "first")
    source_marker = original / "src/indoria/replay-provenance-marker.py"
    source_marker.parent.mkdir(parents=True)
    source_marker.write_text("marker = 'original source identity'\n")
    config = load_phase02_config(original / "configs/phase02/detect-link.toml", original)
    result = run_detect_link(
        original, "workflow-first", config, Path("data/fixtures/phase02/observation-set.json")
    )
    manifest_path = original / result["run_path"] / "manifest.json"
    replay = replay_motion_run(original, manifest_path)
    assert replay["status"] == "success"
    assert result["exposure_count"] == 6
    assert result["candidate_count"] > 0
    candidate_record = json.loads((original / result["run_path"] / "candidates.json").read_text())
    candidate_record.pop("record_id")
    candidate_record["detections"][0]["sep_second_moment_errors"] = [None, 0.1, None]
    from indoria.experiments.schemas import seal_record

    assert seal_record(candidate_record)["schema_name"] == "candidate_table"

    relocated = _workspace(tmp_path / "elsewhere" / "copied")
    relocated_marker = relocated / "src/indoria/replay-provenance-marker.py"
    relocated_marker.parent.mkdir(parents=True)
    relocated_marker.write_text("marker = 'different relocated source inventory'\n")
    shutil.copytree(original / "runs", relocated / "runs")
    (relocated / "data/cache").mkdir(parents=True)
    replayed = replay_motion_run(relocated, relocated / result["run_path"] / "manifest.json")
    assert replayed["status"] == "success"
    assert replayed["source_run"] == result["run_path"]
    assert replayed["source_identity_differences"]["source_inventory_matches"] is False
    assert replayed["source_identity_differences"]["current_code_head"] is None
    for path in relocated.joinpath("runs/phase02/workflow-first").glob("*.json"):
        text = path.read_text()
        assert str(original) not in text
        assert "../" not in text


def test_phase02_fixture_schema_and_product_hashes_are_valid():
    root = Path(__file__).parents[2]
    manifest = json.loads((root / "data/fixtures/phase02/observation-set.json").read_text())
    assert manifest["schema_name"] == "observation_set"
    assert len(manifest["exposures"]) == 6
    for exposure in manifest["exposures"]:
        assert exposure["mask"]["sha256"]
        assert exposure["science"]["sha256"]


def test_acquisition_manifest_replay_survives_workspace_relocation(tmp_path, monkeypatch):
    root = _workspace(tmp_path / "acquisition-source")
    run_dir = root / "runs/phase02/acquisition-run"
    run_dir.mkdir(parents=True)
    config = load_phase02_config(root / "configs/phase02/acquire.toml", root)

    retained_path = root / "runs/phase02/acquisition/amended-census.json"
    retained_path.parent.mkdir(parents=True)
    retained_path.write_text('{"retained":true}\n')
    retained_sha = hashlib.sha256(retained_path.read_bytes()).hexdigest()
    selected_identity = ["20180811252708", "540", "10", "1", "zr"]
    selected_rows = [selected_identity]
    quality = {"registration_scatter_arcsec": 0.07, "registration": []}
    product_records = []
    for kind in ("science", "mask"):
        path = root / f"data/raw/{kind}.fits"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((kind + " product").encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        product_records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": digest,
                "size_bytes": path.stat().st_size,
            }
        )
    exposure = {
        "exposure_id": "exp-1",
        "row": {"pid": "p1"},
        "science": product_records[0],
        "mask": product_records[1],
        "inspection": {"shape": [16, 16]},
        "mask_evidence": {"masked": 0},
        "quality": {"source_time_keyword": "OBSJD"},
        "start_utc": "2018-08-11T06:04:01.004Z",
        "start_tai_mjd": 58341.253,
        "midpoint_tai_mjd": 58341.258,
        "exposure_seconds": 30.0,
        "seeing_fwhm_px": 2.8,
    }
    observation = {
        "schema_name": "observation_set",
        "schema_version": 1,
        "record_id": "sha256:" + "0" * 64,
        "plan_id": "phase-02",
        "plan_sha256": config.values["plan"]["sha256"],
        "config_sha256": config.normalized_sha256,
        "temporal_selection": {
            "candidate_index": 1,
            "selected_identities": selected_rows,
            "skipped_intervening": [],
            "source_census_path": retained_path.relative_to(root).as_posix(),
            "source_census_sha256": retained_sha,
        },
        "set_quality": quality,
        "exposures": [exposure],
    }
    observation_path = run_dir / "observation-set.json"
    observation_path.write_text('{"fixture":"test"}\n')
    (run_dir / "census.json").write_text(
        json.dumps(
            {
                "status": "success",
                "metadata_query_count": 0,
                "source_census_sha256": retained_sha,
                "selected": {
                    "record_id": observation["record_id"],
                    "path": observation_path.relative_to(root).as_posix(),
                },
            }
        )
        + "\n"
    )
    attempts_path = run_dir / "candidate-attempts.jsonl"
    attempts_path.write_text(
        json.dumps(
            {
                "accepted": True,
                "candidate_index": 1,
                "selected_identities": selected_rows,
                "skipped_intervening": [],
            }
        )
        + "\n"
    )
    census_record = json.loads((run_dir / "census.json").read_text())
    census_record["candidate_attempts_artifact"] = {
        "path": attempts_path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(attempts_path.read_bytes()).hexdigest(),
        "size_bytes": attempts_path.stat().st_size,
    }
    (run_dir / "census.json").write_text(json.dumps(census_record) + "\n")
    monkeypatch.setattr(workflow, "_observation_value", lambda path, workspace: observation)
    monkeypatch.setattr(
        workflow,
        "prepare_exposure",
        lambda science, mask, row, *, exposure_id: SimpleNamespace(
            science_sha256=product_records[0]["sha256"],
            mask_sha256=product_records[1]["sha256"],
            inspection=exposure["inspection"],
            mask_evidence=exposure["mask_evidence"],
            quality=exposure["quality"],
            start_utc=exposure["start_utc"],
            start_tai_mjd=exposure["start_tai_mjd"],
            midpoint_tai_mjd=exposure["midpoint_tai_mjd"],
            exposure_seconds=exposure["exposure_seconds"],
            seeing_fwhm_px=exposure["seeing_fwhm_px"],
        ),
    )
    from indoria.archive import observation_sets

    monkeypatch.setattr(observation_sets, "_validate_window", lambda prepared: quality)

    def artifact(path: Path, kind: str, media_type: str) -> dict:
        return {
            "path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
            "media_type": media_type,
            "kind": kind,
        }

    config_artifact = artifact(config.source_path, "config", "application/toml")
    manifest = seal_record(
        {
            "schema_name": "motion_run",
            "schema_version": 1,
            "created_at_utc": "2026-11-05T00:00:00Z",
            "status": "success",
            "parents": [],
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_head": None,
            "code_dirty": None,
            "source_inventory": {},
            "config_sha256": config.normalized_sha256,
            "original_config": config_artifact,
            "command": "acquire",
            "environment": environment_identity(root),
            "inputs": [],
            "outputs": [
                artifact(run_dir / "census.json", "census_evidence", "application/json"),
                artifact(
                    run_dir / "candidate-attempts.jsonl",
                    "candidate_window_evidence",
                    "application/json",
                ),
                artifact(observation_path, "observation_set", "application/json"),
            ],
            "error": None,
        }
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    original = replay_motion_run(root, manifest_path)
    assert original["status"] == "success"
    assert original["replay_kind"] == "acquisition"

    relocated = _workspace(tmp_path / "different-parent" / "workspace")
    shutil.copytree(
        root / "runs/phase02/acquisition-run", relocated / "runs/phase02/acquisition-run"
    )
    (relocated / retained_path.relative_to(root)).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(retained_path, relocated / retained_path.relative_to(root))
    for record in product_records:
        source = root / record["path"]
        target = relocated / record["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (relocated / "data/cache").mkdir(parents=True)
    relocated_result = replay_motion_run(
        relocated, relocated / "runs/phase02/acquisition-run/manifest.json"
    )
    assert relocated_result["status"] == "success"
    assert relocated_result["observation_set_record_id"] == original["observation_set_record_id"]
    assert str(root) not in json.dumps(manifest)


def test_linker_capacity_failure_preserves_candidate_and_preparation_evidence(
    tmp_path, monkeypatch
):
    root = _workspace(tmp_path / "capacity")

    def fail_linking(*args, **kwargs):
        raise CapacityError("linking_capacity_exceeded:active_hypotheses")

    monkeypatch.setattr(workflow, "bounded_link_result", fail_linking)
    args = Namespace(
        motion_command="detect-link",
        config=Path("configs/phase02/detect-link.toml"),
        run_id="workflow-capacity",
        observations=Path("data/fixtures/phase02/observation-set.json"),
    )
    with pytest.raises(CapacityError, match="active_hypotheses"):
        run_motion(root, args)

    run_dir = root / "runs/phase02/workflow-capacity"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    output_paths = {item["path"] for item in manifest["outputs"]}
    assert "runs/phase02/workflow-capacity/preparation.json" in output_paths
    assert "runs/phase02/workflow-capacity/candidates.json" in output_paths
    assert any(path.endswith(".npz") for path in output_paths)


def test_prepared_override_preserves_phase02_candidate_and_tracklet_results(tmp_path, monkeypatch):
    root = _workspace(tmp_path / "prepared-override")
    config = load_phase02_config(root / "configs/phase02/detect-link.toml", root)
    original_prepare = workflow.prepare_exposure
    prepared = []

    def capture_prepare(*args, **kwargs):
        item = original_prepare(*args, **kwargs)
        prepared.append(item)
        return item

    monkeypatch.setattr(workflow, "prepare_exposure", capture_prepare)
    observations = Path("data/fixtures/phase02/observation-set.json")
    baseline = run_detect_link(root, "prepared-override-baseline", config, observations)
    assert len(prepared) == 6

    def forbid_reprepare(*_args, **_kwargs):
        raise AssertionError("prepared override must reuse the validated Phase 02 inputs")

    monkeypatch.setattr(workflow, "prepare_exposure", forbid_reprepare)
    reused = run_detect_link(
        root,
        "prepared-override-reused",
        config,
        observations,
        prepared_override=prepared,
    )

    def table(run, name):
        return json.loads((root / run["run_path"] / name).read_text("utf-8"))

    baseline_candidates = table(baseline, "candidates.json")
    reused_candidates = table(reused, "candidates.json")
    assert baseline_candidates["detections"] == reused_candidates["detections"]
    assert baseline_candidates["stationary_groups"] == reused_candidates["stationary_groups"]
    assert (
        baseline_candidates["stationary_detection_ids"]
        == reused_candidates["stationary_detection_ids"]
    )
    baseline_links = table(baseline, "tracklets.json")
    reused_links = table(reused, "tracklets.json")
    assert baseline_links["tracklets"] == reused_links["tracklets"]
    baseline_counts = dict(baseline_links["counts"])
    reused_counts = dict(reused_links["counts"])
    for nondeterministic in ("linker_elapsed_seconds", "peak_rss_bytes"):
        baseline_counts.pop(nondeterministic)
        reused_counts.pop(nondeterministic)
    assert baseline_counts == reused_counts

    wrong = list(prepared)
    wrong[0] = SimpleNamespace(**{**vars(wrong[0]), "exposure_id": "wrong-exposure"})
    with pytest.raises(FitsError, match="prepared_override_does_not_match_frozen_observation"):
        run_detect_link(
            root,
            "prepared-override-mismatch",
            config,
            observations,
            prepared_override=wrong,
        )


def test_small_deterministic_tier_a_run_and_streamed_post_output_evaluation(tmp_path, monkeypatch):
    root = tmp_path / "tier-a"
    root.mkdir()
    config_dir = root / "configs/phase02"
    config_dir.mkdir(parents=True)
    source_config = Path(__file__).parents[2] / "configs/phase02/inject-grid.toml"
    config_path = config_dir / "inject-grid.toml"
    config_path.write_text(
        source_config.read_text().replace("tier_a_size_px = 1024", "tier_a_size_px = 512")
    )
    config = load_phase02_config(config_path, root)
    run = run_tier_a_grid(root, "tier-a-smoke", config, full=False)
    assert run["complete"] and run["scenario_count"] == 16
    manifest_path = root / run["run_path"] / "manifest.json"

    read_text = Path.read_text

    def forbid_reading_full_scenario_file(path, *args, **kwargs):
        if path.name == "scenarios.jsonl":
            raise AssertionError("scenario results must be streamed")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", forbid_reading_full_scenario_file)
    metrics = evaluate_tier_a(root, manifest_path)
    assert metrics["scenario_count"] == 16
    assert metrics["denominators"]["visible_appearances"] > 0
    assert "velocity_error_median_arcsec_min" in metrics["metrics"]
    assert metrics["target_scenario_count"] == 512
    assert metrics["timing"]["scenario_timings_count"] == 16
    assert metrics["timing"]["peak_rss_kib"] > 0
