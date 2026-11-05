from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.skipif(
    os.getenv("INDORIA_RUN_PHASE02") != "1",
    reason="set INDORIA_RUN_PHASE02=1 to run bounded public ZTF cadence integration",
)
def test_retained_public_observation_set_passes_live_product_preparation():
    from indoria.archive.observation_sets import _acquire
    from indoria.experiments.config import load_phase02_config

    source = Path(__file__).parents[2]
    retained_path = source / "runs/phase02/acquisition/amended-census.json"
    assert retained_path.is_file(), "enabled integration requires retained metadata census evidence"
    config = load_phase02_config(source / "configs/phase02/acquire.toml", source)
    run_dir = source / "runs/phase02/public-integration-retained"
    census_path = run_dir / "census.json"
    result = asyncio.run(_acquire(config, source, run_dir))
    assert census_path.is_file(), "enabled live acquisition must preserve metadata evidence"
    assert (
        result["metadata_query_count"] == 0
        and result["product_pairs"] <= 24
        and result["product_bytes"] <= 6 * 1024**3
    )
    assert result.get("selected"), f"no preparation-valid retained window: {census_path}"
    assert result["status"] == "success"
    assert result["candidate_windows_seen"] == 1
    assert result["full_preparation_attempts"] == 1
    assert result["product_pairs"] == 6
    assert result["metadata_query_count"] == 0
    assert result["remote_unavailable_products"] == []
    observation_set = source / result["selected"]["path"]
    assert observation_set.is_file()
    assert run_dir.exists()
