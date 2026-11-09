from __future__ import annotations

import json
from pathlib import Path

import pytest

from indoria.benchmark.cadence_binding import (
    CadenceBindingError,
    _request_param_map,
    validate_private_population_commitment,
)
from indoria.provenance.hashing import sha256_file


def test_request_param_map_rejects_duplicate_keys():
    with pytest.raises(CadenceBindingError, match="params_duplicate"):
        _request_param_map({"request_params": [["WHERE", "a"], ["WHERE", "b"]]})


def test_truth_gate_requires_exact_private_remote_population_commitment(tmp_path: Path):
    root = tmp_path
    freeze_path = root / "data/derived/phase03-cadence-first-v1/cadence-population-freeze.json"
    commitment_path = root / "data/derived/phase03-cadence-first-v1/population-commitment.json"
    freeze_path.parent.mkdir(parents=True)
    freeze = {
        "schema_name": "phase03_cadence_first_population_freeze",
        "schema_version": 1,
        "campaign_id": "phase03-cadence-first-v1",
        "code_head": "a" * 40,
    }
    freeze_path.write_text(json.dumps(freeze))
    freeze_sha = sha256_file(freeze_path)[0]
    commitment = {
        "schema_name": "phase03_cadence_first_population_commitment",
        "schema_version": 1,
        "campaign_id": "phase03-cadence-first-v1",
        "plan_sha256": "df91db7ec85fd465d7f32df3d99380fe1072d68e771c09b050f3671854c75fae",
        "plan_containing_commit": "7b59f58ecc4261945bf396952a18f73105ea8266",
        "code_head": "a" * 40,
        "freeze_sha256": freeze_sha,
        "private_remote_verified": False,
        "commitment_commit": "b" * 40,
        "remote_head": "b" * 40,
    }
    commitment_path.write_text(json.dumps(commitment))
    with pytest.raises(CadenceBindingError, match="verified_private_commitment"):
        validate_private_population_commitment(
            root, current_code_head="a" * 40, freeze_sha256=freeze_sha
        )

    commitment["private_remote_verified"] = True
    commitment_path.write_text(json.dumps(commitment))
    result = validate_private_population_commitment(
        root, current_code_head="a" * 40, freeze_sha256=freeze_sha
    )
    assert result["commitment_commit"] == "b" * 40
    assert result["artifact"]["sha256"] == sha256_file(commitment_path)[0]
