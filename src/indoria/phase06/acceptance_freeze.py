"""Freeze-package builder for the single Package-0 acceptance fixture.

The package records exact identities (code, lock, assets, recipes, rules, limits, schemas) so a
reviewer can approve one frozen fixture. It never evaluates the committed acceptance seed: the seed
identity appears only as bytes/hash, and nothing here imports a function that would derive an
orientation, a proposal or a measurement from it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

from indoria.phase06 import (
    acceptance_truth,
    chronology,
    feasibility,
    full_product,
    geometry,
    mosaic_fixture,
    null_feasibility_truth,
    physical_truth,
)
from indoria.phase06.contracts import canonical_sha256

PACKAGE_SCHEMA = "phase06-package0-full-product-acceptance-freeze-package-v1"
RESOURCE_LIMITS = {
    "scientific_workers": 1,
    "aggregate_process_tree_rss_bytes": 4 * 1024**3,
    "cgroup_backstop_bytes": 4 * 1024**3,
    "swap_bytes": 0,
    "rss_sampling_interval_seconds_max": 0.1,
    "incremental_disk_bytes": 16 * 1024**3,
    "cpu_hours": 12,
    "elapsed_hours": 12,
    "per_image_or_grid_job_minutes": 20,
    "original_grid_states": 245_760,
    "stage1_seeded_refits": 131_072,
    "numerical_threads": 1,
}
OUTPUT_EVIDENCE_SCHEMA = (
    "phase06-package0-sequential-fixture-evidence-v1: detector_geometry (native shape, registered "
    "grid, per-date qualified_support evidence), positive, negative variants, stage1_control_decision, "
    "approved_seeded_physical_refit, post_seal_truth_firewall, chronology ledger, resource accounting"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_sha256(*objects: Any) -> str:
    return hashlib.sha256(
        "\n".join(inspect.getsource(item) for item in objects).encode()
    ).hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def build_freeze_package(
    repo: Path,
    *,
    amendment_sha256: str,
    closure_record_sha256: str,
    planning_commit: str,
    assets_manifest_path: Path | None = None,
    scheduler_commit: str | None = None,
) -> dict[str, Any]:
    repo = Path(repo)
    mf = mosaic_fixture
    detector_wcs_header = str(mf._make_detector_wcs((180.0, 5.0)).to_header(relax=True))
    package: dict[str, Any] = {
        "schema": PACKAGE_SCHEMA,
        "status": "prepared_for_reviewer_approval_not_evaluated",
        "implementation": {
            "commit": _git(repo, "rev-parse", "HEAD"),
            "tree_clean": not _git(repo, "status", "--porcelain"),
            "base_corrected_science_commit": "70c1f50d83ca1ca09f2ca09717b8054426e044e8",
            "scheduler_commit": scheduler_commit,
        },
        "governing_records": {
            "fixture_amendment_sha256": amendment_sha256,
            "corrected_replay_closure_sha256": closure_record_sha256,
            "planning_commit": planning_commit,
        },
        "dependency_lock_sha256": _sha256_file(repo / "uv.lock"),
        "assets": {
            "manifest_sha256": _sha256_file(assets_manifest_path) if assets_manifest_path else None,
            "observer": "pinned September 2026 I41 assets",
        },
        "cadence": {
            "original_minutes_around_2026-09-15T12:00Z": list(acceptance_truth.ORIGINAL_MINUTES),
            "original_measurement_sigma_arcsec": 0.25,
            "stage1_shutters": list(acceptance_truth.LOCAL_TIMES_MIN),
            "stage1_day_offsets": list(acceptance_truth.STAGE1_DAY_OFFSETS),
            "stage2_candidate_offset_hours": list(acceptance_truth.STAGE2_OFFSET_HOURS),
        },
        "product_representation": {
            "mode": "monolithic",
            "tiling": None,
            "native_shape_yx": list(full_product.DETECTOR_SHAPE_YX),
            "native_scale_arcsec_per_pixel": full_product.DETECTOR_SCALE_ARCSEC,
            "registered_search_grid_shape_yx": list(full_product.DETECTOR_SHAPE_YX),
            "detector_wcs_reference_header_sha256": hashlib.sha256(
                detector_wcs_header.encode()
            ).hexdigest(),
            "roster_rule_sha256": _source_sha256(mf._fixture_footprint_alternatives),
            "selected_product_algorithm_sha256": _source_sha256(
                geometry.select_joint_product_set, geometry.find_joint_four_shutter_core
            ),
            "full_product_generator_sha256": _source_sha256(
                mf._make_full_product,
                mf._full_reference_rows,
                mf._full_reference_grid,
                mf._full_static_offsets,
                full_product.native_noise_image,
                full_product.plant_gaussian,
            ),
            "constants": {
                "reference_lattice": list(mf.FULL_REFERENCE_LATTICE),
                "reference_spacing_arcsec": mf.FULL_REFERENCE_SPACING_ARCSEC,
                "reference_jitter_arcsec": mf.FULL_REFERENCE_JITTER_ARCSEC,
                "static_lattice": list(mf.FULL_STATIC_LATTICE),
                "static_spacing_arcsec": mf.FULL_STATIC_SPACING_ARCSEC,
                "edge_erosion_arcsec": full_product.EDGE_EROSION_ARCSEC,
                "edge_erosion_px": full_product.EDGE_EROSION_PX,
                "knot_px": full_product.KNOT_PX,
                "band_rows": full_product.BAND_ROWS,
                "template_halo_px": full_product.TEMPLATE_HALO_PX,
            },
        },
        "calibration": {
            "rule_sha256": _source_sha256(mf.fit_gaia_affine),
            "features": "SIP-corrected focal coordinates (affine residual calibration)",
        },
        "support_derivation": {
            "module_sha256": _sha256_file(Path(full_product.__file__)),
            "registration_sha256": _source_sha256(
                full_product.register_to_common_grid, mf._registered_full_night
            ),
            "qualified_pixels": "own mask AND >= 3 other usable same-date frames AND finite "
            "background AND complete 7x7 peak-template neighbourhood; edge erosion 30 arcsec and "
            "both reference hulls folded into the registered mask",
            "rectangle": "largest all-qualified axis-aligned rectangle (8-px cells), inscribed in "
            "the chart, verified pixel-by-pixel against the support including internal holes",
            "target_null_parity": "identical per-slot search_support object consumed by target "
            "search, controls and translated lattice",
        },
        "truth_generator": {
            "acceptance_truth_module_sha256": _sha256_file(Path(acceptance_truth.__file__)),
            "frozen_generator_module_sha256": _sha256_file(Path(null_feasibility_truth.__file__)),
            "sealed_domain": {
                "distance_au": list(acceptance_truth.DISTANCE_AU_RANGE),
                "rate_deg_day": list(acceptance_truth.RATE_DEG_DAY_RANGE),
                "radial_classes": list(acceptance_truth.RADIAL_CLASSES),
                "proposal_count": acceptance_truth.PROPOSAL_COUNT,
                "permitted_rejection_predicates": list(acceptance_truth.PREDICATES_IN_FORCE),
            },
            "orientation_rule": {
                "order": list(acceptance_truth.ORIENTATIONS),
                "template_rotation_deg": acceptance_truth.ROTATION_DEG,
                "decoding": "first digest byte below 255, modulo three",
                "input": f"{acceptance_truth.RECIPE_ID}/<amendment-sha256>/orientation/<counter>",
            },
            "scene_layout_rule": {
                "nominal_rate_deg_day": acceptance_truth.LAYOUT_NOMINAL_RATE_DEG_DAY,
                "edge_erosion_arcsec": acceptance_truth.EDGE_EROSION_ARCSEC,
                "required_epochs_minutes": {
                    key: list(value)
                    for key, value in acceptance_truth.required_epochs_minutes().items()
                },
            },
            "seed_commitment": {
                "identity": amendment_sha256,
                "identity_sha256_of_utf8": hashlib.sha256(amendment_sha256.encode()).hexdigest(),
                "evaluated": False,
                "orientation_derived": False,
                "proposals_derived": False,
            },
            "stream_tags": [
                f"{acceptance_truth.RECIPE_ID}/<sha>/stream/{n}"
                for n in ("image", "measurement", "mask", "reference")
            ],
            "measurement_noise_rule": "integer noise matrix from the measurement stream tag "
            "(null_feasibility_truth.derive_noise_integer_matrix), sigma 0.25 arcsec",
        },
        "chronology": {"module_sha256": _sha256_file(Path(chronology.__file__))},
        "target_search_rules": {
            "feasibility_module_sha256": _sha256_file(Path(feasibility.__file__)),
            "constants": {
                "noise_sigma": feasibility.NOISE_SIGMA,
                "template_cap": feasibility.TEMPLATE_CAP,
                "maxima_cap": feasibility.MAXIMA_CAP,
                "hypothesis_cap": feasibility.HYPOTHESIS_CAP,
                "psf_sigma_px": feasibility.PSF_SIGMA_PX,
            },
        },
        "null_rules": {
            "geometry_module_sha256": _sha256_file(Path(geometry.__file__)),
            "mapping_level_support": "a null mapping is valid only where the destination exposure "
            "supports the same complete search opportunity as the target",
        },
        "acceptance_and_hold_rules": {
            "runner_sha256": _source_sha256(mf._run_full_sequential_feasibility),
            "acceptance_entrypoint": {
                "function": "run_full_product_acceptance_fixture",
                "source_sha256": _source_sha256(mf.run_full_product_acceptance_fixture),
                "scene_builder_sha256": _source_sha256(mf.build_acceptance_scene),
                "scene_dataclass_sha256": _source_sha256(mf._SequentialScene),
                "sequential_core_sha256": _source_sha256(mf._run_full_sequential_feasibility),
                "required_sealed_inputs": [
                    "AcceptanceTruthSelection",
                    "SceneLayout",
                    "SealedOriginalMeasurements",
                    "reviewer_approval_sha256",
                    "frozen_identities",
                ],
                "required_frozen_identities": list(mf.REQUIRED_FROZEN_IDENTITIES),
                "truth_renderer": "SealedStateTruth(selected TruthGeneration.state)",
                "historical_mover_fallback": False,
                "scene_origin": "SceneLayout.boresight_ra_dec_deg",
                "origin_time_utc": mf.ACCEPTANCE_ORIGIN_TIME.isoformat(),
                "origin_time_rule": "fixture physical zero (origin + 37.5 min) is the recipe "
                "reference noon, so fixture minute m is REFERENCE_UTC + m minutes",
                "original_measurements": "build_original_measurement_realization: sealed truth "
                "offsets at [-30,-15,+30,+45] + frozen integer noise matrix x 0.25 arcsec; "
                "non-member original shutters interpolate the measured table in time",
                "stream_consumption": "image and reference stream seeds salt the product noise "
                "image and reference lattice; no stochastic mask generator exists",
                "diagnostic_runner_role": "run_full_sequential_feasibility is an engineering "
                "regression guard only (historical scene, seed 6005)",
                "physical_truth_module_sha256": _sha256_file(Path(physical_truth.__file__)),
            },
            "minimum_stage1_fallback_completions": 10,
            "disposition": "PASS only if all positive and negative gates and the held-back Stage-II "
            "result pass within the cap and resource limits; otherwise HOLD",
        },
        "resource_limits": RESOURCE_LIMITS,
        "output_evidence_schema": OUTPUT_EVIDENCE_SCHEMA,
        "negative_variants": [
            "translated_control_success",
            "fewer_than_ten_both_modes_stop",
            "no_common_support",
            "static_contaminant",
            "k_overflow",
            "heldback_decoy",
            "reference_starvation",
            "mask_hole",
            "premature_heldback_access",
        ],
        "confirmations": {
            "acceptance_seed_evaluated": False,
            "orientation_derived": False,
            "proposals_derived": False,
            "candidate_a_accessed": False,
            "final_fixture_executed": False,
        },
    }
    package["package_sha256"] = canonical_sha256(package)
    return package


def write_freeze_package(path: Path, package: dict[str, Any]) -> str:
    payload = json.dumps(package, indent=1, sort_keys=True).encode()
    Path(path).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()
