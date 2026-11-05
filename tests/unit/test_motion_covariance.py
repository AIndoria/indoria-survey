from indoria.experiments.covariance import validate_centroid_covariance, validate_frozen_covariance
from indoria.experiments.schemas import seal_record, validate_record
from indoria.motion.extract import low_snr_covariance_factor


def test_fixed_centroid_covariance_has_seeded_monte_carlo_evidence():
    result = validate_centroid_covariance(seed=77, repetitions=2, size=96)
    assert result["schema_name"] == "centroid_covariance_monte_carlo"
    assert len(result["cells"]) == 24
    assert all(cell["attempts"] == 2 for cell in result["cells"].values())
    assert result["matching"].startswith("nearest production-eligible")
    assert all(
        cell["eligible_matched"] + cell["missed_or_ineligible"] == 2
        for cell in result["cells"].values()
    )
    assert all(d["eligible"] and not d["quality_reasons"] for d in result["observations"])
    assert all("covariance_pixel_xy" in d for d in result["observations"])
    assert all(cell["losses_by_reason"] is not None for cell in result["cells"].values())


def test_pre_authorized_low_snr_covariance_factor_is_fixed_and_continuous():
    assert low_snr_covariance_factor(4.99) == 1.0
    assert low_snr_covariance_factor(5.0) == 2.0
    assert low_snr_covariance_factor(10.0) == 1.25
    assert low_snr_covariance_factor(100.0) == 1.0025


def _scoring_fixture(*, low_snr_tail=False):
    cells = {}
    observations = []
    phases = ((0.15, 0.35), (0.65, 0.85))
    for snr in (5.0, 10.0, 20.0):
        for phase in phases:
            for seeing in (2.3, 3.4):
                for crowded in (False, True):
                    key = f"snr{int(snr)}-phase{phase[0]:.2f}-{phase[1]:.2f}-fwhm{seeing:.1f}-crowded{int(crowded)}"
                    qs = [8.0] * 18 + [1.0] * 82 if low_snr_tail and snr == 5 else [1.0] * 100
                    cells[key] = {
                        "snr_target": snr,
                        "seeing_fwhm_px": seeing,
                        "eligible_matched": 100,
                        "attempts": 100,
                        "missed_or_ineligible": 0,
                        "losses_by_reason": {},
                        "bias_pixel_xy": [0.0, 0.0],
                        "empirical_covariance_pixel2": [[1.0, 0.0], [0.0, 1.0]],
                        "mean_model_covariance_pixel2": [[1.0, 0.0], [0.0, 1.0]],
                    }
                    observations.extend(
                        {
                            "cell": key,
                            "q": q,
                            "neighbor_fwhm": None,
                            "delta_pixel_xy": [0.1, -0.1],
                            "covariance_pixel_xy": [[1.0, 0.0], [0.0, 1.0]],
                            "snr_aperture": snr,
                            "seeing_fwhm_px": seeing,
                        }
                        for q in qs
                    )
    return {
        "seed": 20261105,
        "repetitions_per_cell": 100,
        "cells": cells,
        "observations": observations,
    }


def test_covariance_validation_uses_correct_eligibility_and_bounded_fallback_gates():
    passing = validate_frozen_covariance(_scoring_fixture(), scale=1.0)
    assert passing["passed"]
    assert passing["valid_matches"] == 2400
    assert not passing["low_snr_fallback_authorized"]

    low_snr = validate_frozen_covariance(_scoring_fixture(low_snr_tail=True), scale=1.0)
    assert not low_snr["passed"]
    assert low_snr["low_snr_fallback_authorized"]
    assert "stratum_undercoverage:snr:5.0" in low_snr["failures"]
    assert not any("seeing" in item for item in low_snr["failures"])

    too_few = _scoring_fixture()
    cell = next(iter(too_few["cells"]))
    too_few["cells"][cell]["eligible_matched"] = 79
    cell_observations = [x for x in too_few["observations"] if x["cell"] == cell]
    too_few["observations"] = [
        x for x in too_few["observations"] if x["cell"] != cell
    ] + cell_observations[:79]
    too_few["cells"][cell]["missed_or_ineligible"] = 21
    low_count = validate_frozen_covariance(too_few, scale=1.0)
    assert f"minimum_valid_matches:{cell}" not in low_count["failures"]
    assert low_count["passed"]
    assert low_count["cells"][cell]["n"] == 79


def test_covariance_validation_run_has_a_strict_versioned_record():
    raw = _scoring_fixture()
    raw.update(
        {
            "schema_name": "centroid_covariance_monte_carlo",
            "schema_version": 1,
            "losses": [],
            "low_snr_inflation": False,
            "covariance_scale": 1.0,
            "matching": "nearest production-eligible detection within 2 seeing FWHM; ineligible and unmatched are losses",
        }
    )
    score = validate_frozen_covariance(raw, scale=1.0)
    record = seal_record(
        {
            "schema_name": "phase02_covariance_validation_run",
            "schema_version": 1,
            "status": "success",
            "plan_id": "phase-02",
            "plan_sha256": "7b039c8e297c866748815d8badeeaa0b2f461bb4bed470fd66749084f393b5f9",
            "code_identity": {"git_head": "a" * 40, "git_dirty": False, "source_inventory": {}},
            "environment": {
                "python": "3.12",
                "platform": "test",
                "indoria_version": "0.1.0",
                "dependencies": {},
                "uv_lock_sha256": "b" * 64,
                "machine": "test",
            },
            "config": {
                "path": "configs/phase02/detect-link.toml",
                "sha256": "c" * 64,
                "normalized_sha256": "d" * 64,
                "size_bytes": 1,
            },
            "covariance_model": {
                "global_scale": 1.0,
                "low_snr_inflation": False,
                "formula": "g*C0",
            },
            "command": "uv run --locked python -m tools.phase02_covariance_validate --seed 20261105",
            "seed": 20261105,
            "repetitions_per_cell": 100,
            "raw_validation": raw,
            "score": score,
        }
    )
    assert validate_record(record)["status"] == "success"
    altered = dict(record)
    altered["score"] = {**record["score"], "passed": False}
    import pytest

    with pytest.raises(ValueError, match="identity mismatch"):
        validate_record(altered)
