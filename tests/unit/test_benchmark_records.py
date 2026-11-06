import hashlib
from datetime import UTC, datetime

import pytest

from indoria.benchmark.bundle import freeze_outputs, verify_blind_payload
from indoria.benchmark.schemas import (
    canonical_sha256,
    seal_record,
    validate_record,
    verify_artifact,
)


def test_phase03_schema_rejects_missing_and_unknown_fields():
    base = seal_record(
        {
            "schema_name": "benchmark_scores",
            "schema_version": 1,
            "status": "success",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "input_freeze_artifact": {
                "path": "input.json",
                "sha256": "c" * 64,
                "size_bytes": 1,
                "kind": "benchmark_freeze",
                "media_type": "application/json",
            },
            "output_freeze_artifact": {
                "path": "output.json",
                "sha256": "d" * 64,
                "size_bytes": 1,
                "kind": "candidate_output_freeze",
                "media_type": "application/json",
            },
            "output_commitment_attestation_artifact": {
                "path": "commitment.json",
                "sha256": "e" * 64,
                "size_bytes": 1,
                "kind": "phase03_output_commitment_attestation",
                "media_type": "application/json",
            },
            "input_freeze_sha256": "a" * 64,
            "output_freeze_sha256": "b" * 64,
            "denominators": {},
            "metrics": {},
            "metrics_by_stratum": {},
            "metrics_by_object": {},
            "failures": [],
            "case_scores": [],
            "limitations": [],
        }
    )
    assert validate_record(base)["schema_name"] == "benchmark_scores"
    with pytest.raises(ValueError):
        validate_record({**base, "oops": 1})
    with pytest.raises(ValueError):
        validate_record({k: v for k, v in base.items() if k != "failures"})


def test_artifact_hash_size_and_containment(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{}")
    d = {
        "path": "x.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
        "size_bytes": 2,
        "kind": "test",
        "media_type": "application/json",
    }
    assert verify_artifact(tmp_path, d) == p
    with pytest.raises(ValueError):
        verify_artifact(tmp_path, {**d, "path": "../x.json"})


def test_truth_fields_denied_and_output_freeze_sealed(tmp_path):
    with pytest.raises(ValueError):
        verify_blind_payload({"case_id": "abc", "object_number": 12})
    artifacts = {}
    for name in ("bundle.json", "result.json", "candidates.json", "tracklets.json"):
        path = tmp_path / name
        path.write_text("{}\n")
        artifacts[name] = path
    record = freeze_outputs(
        tmp_path,
        [
            {
                "case_id": "neutral-1",
                "status": "success",
                "failure_code": None,
                "elapsed_seconds": 1.0,
                "bundle_path": "bundle.json",
                "result_path": "result.json",
                "scientific_outputs": [
                    {"path": "candidates.json", "kind": "candidates"},
                    {"path": "tracklets.json", "kind": "tracklets"},
                ],
            }
        ],
        input_freeze_sha256="a" * 64,
        code_head="b" * 40,
    )
    assert record["aggregate_sha256"] == canonical_sha256(
        {"cases": record["cases"], "outputs": record["outputs"]}
    )


def test_target_identifying_fits_header_is_rejected(tmp_path):
    from astropy.io import fits

    from indoria.benchmark.bundle import verify_blind_fits_headers

    path = tmp_path / "target.fits"
    hdu = fits.PrimaryHDU(data=[[1.0]])
    hdu.header["TARGETID"] = "12345"
    hdu.writeto(path)
    with pytest.raises(ValueError, match="target-identifying"):
        verify_blind_fits_headers(path)
