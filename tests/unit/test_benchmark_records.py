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


def test_inventory_schema_preserves_uncertain_budget_carryover_accounting():
    artifact = {
        "path": "carryover.json",
        "sha256": "a" * 64,
        "size_bytes": 1,
        "kind": "phase03_budget_carryover",
        "media_type": "application/json",
    }
    record = seal_record(
        {
            "schema_name": "benchmark_inventory",
            "schema_version": 1,
            "plan_id": "phase-03",
            "plan_sha256": "b" * 64,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "status": "incomplete",
            "census": {**artifact, "kind": "phase02_census"},
            "selection_policy": {},
            "groups_examined": 0,
            "windows": [],
            "truth_requests": [],
            "budget_carryover": {
                "artifact": artifact,
                "truth_requests_consumed": 3,
                "truth_requests_lower_bound": 2,
                "truth_requests_exact": False,
                "truth_request_accounting": {
                    "prepared_windows": 1,
                    "skybot_calls_lower_bound": 1,
                    "horizons_error_responses_lower_bound": 1,
                    "interrupted_horizons_call_possible": True,
                    "additional_logical_requests_upper_bound": 3,
                    "method": "test accounting",
                },
                "truth_elapsed_seconds_consumed": 4.0,
                "elapsed_charge_is_upper_bound": True,
                "acquisition_elapsed_seconds_consumed": 4.0,
                "unique_product_pairs_consumed": 0,
                "product_bytes_consumed": 0,
                "product_pairs": [],
                "previous_cache_reused_products": [],
                "truth_response_blobs": [],
                "limitations": ["synthetic test evidence"],
            },
            "exclusions": [],
            "resource_summary": {},
        }
    )

    assert validate_record(record)["budget_carryover"]["truth_requests_lower_bound"] == 2

    invalid = {**record, "budget_carryover": {**record["budget_carryover"]}}
    invalid["budget_carryover"]["truth_request_accounting"] = {
        **invalid["budget_carryover"]["truth_request_accounting"],
        "additional_logical_requests_upper_bound": 4,
    }
    with pytest.raises(ValueError, match="request accounting"):
        seal_record(invalid)


def test_truth_schema_accepts_and_checks_prediction_timestamps():
    stamp = "2018-08-03T07:37:25.000Z"
    record = {
        "schema_name": "benchmark_truth",
        "schema_version": 1,
        "case_id": "case-1",
        "window_id": "window-1",
        "object_number": 12345,
        "observer": "I41",
        "observer_metadata": {"synthetic": True},
        "coordinate_frame": "ICRF",
        "time_scale": "UTC",
        "exposures": [
            {
                "exposure_id": f"exposure-{index}",
                "midpoint_utc": stamp,
                "midpoint_prediction": {
                    "time_utc": stamp,
                    "ra_deg": 12.0,
                    "dec_deg": -3.0,
                },
            }
            for index in range(4)
        ],
        "sources": [{"source": "synthetic test evidence"}],
        "eligibility": {},
        "strata": [],
    }

    assert seal_record(record)["schema_name"] == "benchmark_truth"

    missing_observer_evidence = {**record, "observer_metadata": {}}
    with pytest.raises(ValueError, match="I41 authoritative observer evidence"):
        seal_record(missing_observer_evidence)

    mismatched = {**record, "exposures": [dict(exposure) for exposure in record["exposures"]]}
    mismatched["exposures"][0]["midpoint_prediction"] = {
        **mismatched["exposures"][0]["midpoint_prediction"],
        "time_utc": "2018-08-03T07:37:25.010Z",
    }
    with pytest.raises(ValueError, match="prediction timestamp"):
        seal_record(mismatched)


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


def test_artifact_verifier_rejects_symlink_even_when_target_is_inside_root(tmp_path):
    target = tmp_path / "real.json"
    target.write_text("{}")
    link = tmp_path / "alias.json"
    link.symlink_to(target)
    artifact = {
        "path": "alias.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
        "size_bytes": 2,
        "kind": "test",
        "media_type": "application/json",
    }

    with pytest.raises(ValueError, match="symlinked"):
        verify_artifact(tmp_path, artifact)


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
