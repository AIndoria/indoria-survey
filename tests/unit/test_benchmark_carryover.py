import json
from pathlib import Path

import pytest

from indoria.benchmark.config import load_config
from indoria.benchmark.curate import _load_budget_carryover
from indoria.provenance.hashing import sha256_file

PROJECT = Path(__file__).resolve().parents[2]


def _document(root: Path) -> dict:
    attempt = root / "runs/attempts/aborted.json"
    attempt.parent.mkdir(parents=True, exist_ok=True)
    attempt.write_text('{"status":"aborted_before_freeze"}\n')
    return {
        "schema_name": "phase03_budget_carryover",
        "schema_version": 1,
        "status": "conservative",
        "source_attempt_path": "runs/attempts/aborted.json",
        "source_attempt_sha256": sha256_file(attempt)[0],
        "truth_requests_consumed": 1,
        "truth_elapsed_seconds_consumed": 4.5,
        "acquisition_elapsed_seconds_consumed": 4.5,
        "unique_product_pairs_consumed": 1,
        "product_bytes_consumed": 30,
        "product_pairs": [
            {
                "row_identity": ["20180811268472", "540", "10", "1", "zr"],
                "science": {"filename": "science.fits", "sha256": "a" * 64, "size_bytes": 10},
                "mask": {"filename": "mask.fits", "sha256": "b" * 64, "size_bytes": 20},
                "attribution": "test-only evidence",
            }
        ],
        "previous_cache_reused_products": [],
        "truth_response_blobs": [
            {
                "sha256": "c" * 64,
                "size_bytes": 1,
                "attribution": "test-only conservative count",
            }
        ],
        "limitations": ["synthetic test evidence"],
    }


def test_budget_carryover_is_hash_linked_and_preserves_prior_consumption(tmp_path):
    document = _document(tmp_path)
    path = tmp_path / "runs/phase03/carryover.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document) + "\n")
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)

    value, artifact = _load_budget_carryover(tmp_path, path, config)

    assert value["truth_requests_consumed"] == 1
    assert value["product_bytes_consumed"] == 30
    assert artifact["sha256"] == sha256_file(path)[0]


def test_budget_carryover_rejects_symlinked_source_file(tmp_path):
    document = _document(tmp_path)
    actual_path = tmp_path / "runs/phase03/carryover-actual.json"
    alias_path = tmp_path / "runs/phase03/carryover.json"
    actual_path.parent.mkdir(parents=True)
    actual_path.write_text(json.dumps(document) + "\n")
    alias_path.symlink_to(actual_path.name)
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)

    with pytest.raises(ValueError, match="symlink"):
        _load_budget_carryover(tmp_path, alias_path, config)


def test_budget_carryover_rejects_symlinked_prior_attempt(tmp_path):
    document = _document(tmp_path)
    attempt = tmp_path / document["source_attempt_path"]
    actual_attempt = attempt.with_name("aborted-actual.json")
    attempt.rename(actual_attempt)
    attempt.symlink_to(actual_attempt.name)
    path = tmp_path / "runs/phase03/carryover.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document) + "\n")
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)

    with pytest.raises(ValueError, match="symlink"):
        _load_budget_carryover(tmp_path, path, config)


def test_interrupted_budget_carryover_accepts_explicit_request_upper_bound(tmp_path):
    document = _document(tmp_path)
    document.update(
        {
            "schema_version": 2,
            "truth_requests_consumed": 8,
            "truth_requests_lower_bound": 5,
            "truth_requests_exact": False,
            "truth_request_accounting": {
                "prepared_windows": 3,
                "skybot_calls_lower_bound": 3,
                "horizons_error_responses_lower_bound": 2,
                "interrupted_horizons_call_possible": True,
                "additional_logical_requests_upper_bound": 6,
                "method": "charged the per-window maximum after interruption",
            },
            "elapsed_charge_is_upper_bound": True,
            "truth_response_blobs": document["truth_response_blobs"][:1],
        }
    )
    path = tmp_path / "runs/phase03/carryover-v2.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document) + "\n")
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)

    value, _ = _load_budget_carryover(tmp_path, path, config)

    assert value["truth_requests_consumed"] == 8
    assert value["truth_requests_lower_bound"] == 5
    assert value["truth_requests_exact"] is False


def test_interrupted_budget_carryover_rejects_invalid_request_bounds(tmp_path):
    document = _document(tmp_path)
    document.update(
        {
            "schema_version": 2,
            "truth_requests_consumed": 4,
            "truth_requests_lower_bound": 5,
            "truth_requests_exact": False,
            "truth_request_accounting": {
                "prepared_windows": 3,
                "skybot_calls_lower_bound": 3,
                "horizons_error_responses_lower_bound": 2,
                "interrupted_horizons_call_possible": True,
                "additional_logical_requests_upper_bound": 6,
                "method": "charged the per-window maximum after interruption",
            },
            "elapsed_charge_is_upper_bound": True,
            "truth_response_blobs": document["truth_response_blobs"][:1],
        }
    )
    path = tmp_path / "runs/phase03/carryover-v2-invalid.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document) + "\n")
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)

    with pytest.raises(ValueError, match="uncertainty_invalid"):
        _load_budget_carryover(tmp_path, path, config)


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    [
        ("source_attempt_sha256", "0" * 64, "source_attempt_digest_mismatch"),
        ("truth_requests_consumed", 0, "counts_mismatch"),
        ("product_bytes_consumed", 20_000_000_000, "product_bytes_consumed_invalid"),
        ("unique_product_pairs_consumed", 73, "unique_product_pairs_consumed_invalid"),
    ],
)
def test_budget_carryover_rejects_malformed_or_over_limit_evidence(
    tmp_path, field, replacement, error
):
    document = _document(tmp_path)
    document[field] = replacement
    path = tmp_path / "runs/phase03/carryover.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document) + "\n")
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)

    with pytest.raises(ValueError, match=error):
        _load_budget_carryover(tmp_path, path, config)
