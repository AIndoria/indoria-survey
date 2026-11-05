import json
import shutil
from argparse import Namespace
from pathlib import Path

import pytest

from indoria.cli.motion import run_motion
from indoria.errors import CapacityError
from indoria.experiments import workflow
from indoria.experiments.config import load_phase02_config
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
