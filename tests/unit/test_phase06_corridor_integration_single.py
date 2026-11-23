"""The amendment must not alter the single-corridor path when no split is needed.

The retired diagnostic scene runs twice through the real sequential core: through the unchanged
legacy entry (no corridor context) and under an amended engineering context at the true caps, where
every block certifies as one leaf. Apart from the additive audit record, the reports are identical.
"""

from __future__ import annotations

import json

import pytest
from corridor_integration_helpers import engineering_scene

from indoria.phase06 import mosaic_fixture as mf
from indoria.phase06.contracts import canonical_sha256

VOLATILE = ("cpu_seconds", "elapsed")


def _scrub(value):
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if not any(token in k for token in VOLATILE)}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


def _run(assets, scene):
    try:
        return mf._run_full_sequential_feasibility(assets, scene)
    except mf.PhysicalRefitHold as hold:
        return {"status": "HOLD", "reason": hold.reason, **hold.evidence}


@pytest.fixture(scope="module")
def assets():
    return mf.open_package0_assets()


@pytest.fixture(scope="module")
def runs(assets):
    legacy = _run(assets, mf._historical_diagnostic_scene(assets))
    amended = _run(assets, engineering_scene(assets, "single-corridor-regression"))
    return legacy, amended


def test_every_block_is_a_single_complete_leaf_at_the_true_caps(runs):
    _, amended = runs
    evidence = amended["multi_corridor"]["stage1"]["corridor_evidence"]
    assert evidence["searchable_blocks"] == evidence["complete_blocks"]
    for record in evidence["corridor_sets"].values():
        assert len(record["leaves"]) == 1
        assert record["partition"]["split_attempted"] is False
    assert amended["multi_corridor"]["stage2"]["representation"] == "single_corridor"


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{path}/{key}: present in only one report")
            else:
                out.extend(_diff(a[key], b[key], f"{path}/{key}"))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in _diff(x, y, f"{path}[{i}]")
        ]
    return [] if a == b else [f"{path}: {str(a)[:80]} != {str(b)[:80]}"]


def test_amended_single_corridor_report_equals_the_legacy_report(runs):
    legacy, amended = runs
    # The additive audit record and the stage-ledger hash (its first event now commits the sealed
    # corridor-set and request-plan digests, by design) are the only permitted differences.
    assert amended["multi_corridor"]["commitments"]["stage1_corridor_commitment_sha256"]
    assert (
        amended["positive"]["full_stage_ledger_sha256"]
        != legacy["positive"]["full_stage_ledger_sha256"]
    )
    reduced = {k: v for k, v in amended.items() if k != "multi_corridor"}
    reduced["positive"] = {
        k: v for k, v in reduced["positive"].items() if k != "full_stage_ledger_sha256"
    }
    legacy = {**legacy, "positive": {
        k: v for k, v in legacy["positive"].items() if k != "full_stage_ledger_sha256"
    }}  # fmt: skip
    left = json.loads(json.dumps(_scrub(reduced), default=str))
    right = json.loads(json.dumps(_scrub(legacy), default=str))
    differences = _diff(left, right)
    assert not differences, differences[:20]
    assert canonical_sha256(left) == canonical_sha256(right)
