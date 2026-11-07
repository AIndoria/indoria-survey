"""Explicit bounded public truth-curation integration for Phase 03."""

import json
import os
import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_phase03_public_truth_curation():
    if os.environ.get("INDORIA_RUN_PHASE03") != "1":
        pytest.skip("set INDORIA_RUN_PHASE03=1 to run the public Phase 03 integration")
    census_value = os.environ.get("INDORIA_PHASE03_CENSUS", "runs/phase02/acquisition/census.json")
    census = Path(census_value)
    if not census.is_absolute():
        census = PROJECT / census
    if not census.is_file():
        pytest.fail(f"enabled Phase 03 integration lacks retained census: {census}")
    carryover_value = os.environ.get(
        "INDORIA_PHASE03_BUDGET_CARRYOVER",
        "runs/phase03/attempts/product-record-serialization-failure/budget-carryover.json",
    )
    carryover = Path(carryover_value)
    if not carryover.is_absolute():
        carryover = PROJECT / carryover
    if not carryover.is_file():
        pytest.fail(f"enabled Phase 03 integration lacks budget carryover: {carryover}")
    command = [
        str(PROJECT / ".venv/bin/indoria"),
        "--workspace",
        str(PROJECT),
        "benchmark",
        "curate",
        "--config",
        "configs/phase03/benchmark.toml",
        "--census",
        str(census),
        "--budget-carryover",
        str(carryover),
    ]
    process = subprocess.run(
        command,
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=12 * 60 * 60,
        check=False,
    )
    if process.returncode != 0:
        pytest.fail(
            f"enabled Phase 03 curation failed ({process.returncode}): "
            f"stdout={process.stdout[-2000:]} stderr={process.stderr[-4000:]}"
        )
    try:
        response = json.loads(process.stdout)
        result = response["result"]
        if result["freeze"] is None:
            inventory_path = PROJECT / result["inventory"]["path"]
            inventory = json.loads(inventory_path.read_text("utf-8"))
            pytest.fail(
                "public curation did not meet the fixed minimum/diversity gate: "
                f"minimums_met={result['minimums_met']}, "
                f"selected_cases={result['selected_cases']}, "
                f"selected_objects={result['selected_objects']}, "
                f"selected_windows={result['selected_windows']}, "
                f"strata={result['strata']}, inventory_status={inventory['status']}"
            )
        freeze_path = PROJECT / result["freeze"]["path"]
        freeze = json.loads(freeze_path.read_text("utf-8"))
    except (KeyError, OSError, json.JSONDecodeError) as error:
        pytest.fail(f"enabled Phase 03 curation did not produce a readable freeze: {error}")
    assert freeze["minimums_met"] is True, response
    assert freeze["selection_counts"]["cases"] >= 8
    assert freeze["selection_counts"]["objects"] >= 4
    assert freeze["selection_counts"]["windows"] >= 4
