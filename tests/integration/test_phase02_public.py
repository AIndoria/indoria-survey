from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.skipif(
    os.getenv("INDORIA_RUN_PHASE02") != "1",
    reason="set INDORIA_RUN_PHASE02=1 to run bounded public ZTF cadence integration",
)
def test_retained_public_observation_set_passes_live_product_preparation_and_replay(tmp_path):
    from argparse import Namespace

    from indoria.cli.motion import run_motion
    from indoria.experiments.workflow import replay_motion_run

    source = Path(__file__).parents[2]
    retained_path = source / "runs/phase02/acquisition/amended-census.json"
    assert retained_path.is_file(), "enabled integration requires retained metadata census evidence"
    args = Namespace(
        motion_command="acquire",
        config=Path("configs/phase02/acquire.toml"),
        run_id="public-integration-retained",
        offline=False,
        refresh=False,
    )
    result = run_motion(source, args)
    run_dir = source / "runs/phase02/public-integration-retained"
    census_path = run_dir / "census.json"
    assert census_path.is_file(), "enabled live acquisition must preserve metadata evidence"
    acquisition = result["acquisition"]
    assert acquisition["metadata_query_count"] == 0
    assert acquisition["product_pairs"] <= 24
    assert acquisition["product_bytes"] <= 6 * 1024**3
    assert acquisition["status"] == "success"
    assert acquisition["candidate_windows_seen"] == 1
    assert acquisition["full_preparation_attempts"] == 1
    assert acquisition["product_pairs"] == 6
    assert acquisition["remote_unavailable_products"] == []
    observation_set = source / result["observation_set_path"]
    assert observation_set.is_file()
    assert run_dir.exists()
    observation = json.loads(observation_set.read_text("utf-8"))

    manifest_path = run_dir / "manifest.json"
    replay = replay_motion_run(source, manifest_path)
    assert replay["status"] == "success"
    assert replay["replay_kind"] == "acquisition"
    assert replay["observation_set_record_id"] == observation["record_id"]

    # Relocate the complete fetched run and only its immutable inputs. Disposable
    # indexes are intentionally absent; replay must use the persisted paths/hashes.
    relocated = tmp_path / "relocated-workspace"
    for relative in (
        "configs/phase02/acquire.toml",
        "runs/phase02/public-integration-retained",
        observation["temporal_selection"]["source_census_path"],
    ):
        source_path = source / relative
        target_path = relocated / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if source_path.is_dir():
            shutil.copytree(source_path, target_path, dirs_exist_ok=True)
        else:
            shutil.copy2(source_path, target_path)
    artifact_paths = [artifact["relative_path"] for artifact in observation["query_artifacts"]]
    artifact_paths.extend(
        exposure[kind]["path"]
        for exposure in observation["exposures"]
        for kind in ("science", "mask")
    )
    for relative in artifact_paths:
        source_path = source / relative
        target_path = relocated / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
    (relocated / "data/cache").mkdir(parents=True)
    relocated_manifest = relocated / "runs/phase02/public-integration-retained/manifest.json"
    relocated_replay = replay_motion_run(relocated, relocated_manifest)
    assert relocated_replay["status"] == "success"
    assert relocated_replay["observation_set_record_id"] == replay["observation_set_record_id"]
    for persisted in (relocated / "runs/phase02/public-integration-retained").rglob("*"):
        if persisted.is_file() and persisted.suffix in {".json", ".jsonl"}:
            assert str(source) not in persisted.read_text("utf-8")
