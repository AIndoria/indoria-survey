from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.skipif(
    os.getenv("INDORIA_RUN_PHASE02") != "1",
    reason="set INDORIA_RUN_PHASE02=1 to run bounded public ZTF cadence integration",
)
def test_public_bounded_census_and_frozen_real_observation_workflow(tmp_path):
    import asyncio

    from indoria.archive.observation_sets import _acquire
    from indoria.experiments.config import load_phase02_config
    from indoria.experiments.workflow import replay_motion_run, run_detect_link

    source = Path(__file__).parents[2]
    evidence = source / "runs" / "phase02" / ("public-integration-" + uuid.uuid4().hex)
    workspace = evidence / "workspace"
    shutil.copytree(source / "configs", workspace / "configs")
    config = load_phase02_config(workspace / "configs/phase02/acquire.toml", workspace)
    result = asyncio.run(_acquire(config, workspace, evidence / "acquisition"))
    census_path = evidence / "acquisition/census.json"
    assert census_path.is_file(), "enabled live acquisition must preserve metadata evidence"
    assert (
        result["logical_queries"] <= 18
        and result["product_pairs"] <= 24
        and result["product_bytes"] <= 6 * 1024**3
    )
    assert result.get("selected"), f"no acceptable public observation set; evidence: {census_path}"

    observations = evidence / "acquisition/observation-set.json"
    detect_config = load_phase02_config(workspace / "configs/phase02/detect-link.toml", workspace)
    detected = run_detect_link(
        workspace, "public-detect-link", detect_config, observations.relative_to(workspace)
    )
    manifest = workspace / detected["run_path"] / "manifest.json"
    shutil.rmtree(workspace / "data/cache", ignore_errors=True)
    replayed = replay_motion_run(workspace, manifest)
    assert replayed["status"] == "success"
    assert evidence.exists()
