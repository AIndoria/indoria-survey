import copy
import json
from pathlib import Path

from indoria.benchmark.curate import _descriptor, _phase02_product_record
from indoria.experiments.schemas import seal_record, validate_record

PROJECT = Path(__file__).resolve().parents[2]


def test_truth_response_descriptor_accepts_cached_path_evidence():
    descriptor = _descriptor(
        {"path": "data/derived/phase03/truth/response", "sha256": "a" * 64, "size_bytes": 4},
        kind="skybot_response",
        media_type="application/json",
    )

    assert descriptor["path"] == "data/derived/phase03/truth/response"
    assert descriptor["sha256"] == "a" * 64


def test_live_product_artifact_adapter_matches_phase02_observation_schema():
    observation = json.loads(
        (PROJECT / "data/fixtures/phase02/observation-set.json").read_text("utf-8")
    )
    candidate = copy.deepcopy(observation)
    candidate.pop("record_id")
    for exposure in candidate["exposures"]:
        for kind in ("science", "mask"):
            fixture_record = exposure[kind]
            artifact_record = {key: value for key, value in fixture_record.items() if key != "path"}
            artifact_record["relative_path"] = fixture_record["path"]
            exposure[kind] = _phase02_product_record(artifact_record)

    adapted = seal_record(candidate)
    validate_record(adapted, require_success=True)
    assert all(
        "relative_path" not in exposure[kind] and "path" in exposure[kind]
        for exposure in adapted["exposures"]
        for kind in ("science", "mask")
    )
