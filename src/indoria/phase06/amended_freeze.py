"""Pre-execution freeze package for the amended (multi-corridor) Package-0 execution.

The package pins the implementation, the approved amendment and every rule the later single
re-execution applies. It deliberately contains no leaf membership, certificate, request plan, area
result or disposition for the sealed acceptance family: those must not exist before approval.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

from indoria.phase06 import (
    acceptance_freeze,
    corridor_search,
    corridor_set,
    envelope,
    geometry,
    mosaic_fixture,
    physical_ensemble,
)
from indoria.phase06.contracts import canonical_sha256

PACKAGE_SCHEMA = "phase06-package0-amended-multi-corridor-freeze-package-v2-integrated"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_sha256(*objects: Any) -> str:
    return hashlib.sha256("\n".join(inspect.getsource(o) for o in objects).encode()).hexdigest()


def build_amended_freeze_package(
    repo: Path,
    *,
    implementation_commit: str,
    tree_clean: bool,
    amendment_commit: str,
    amendment_sha256: str,
    prior_freeze_file_sha256: str,
    prior_freeze_canonical_sha256: str,
    prior_acceptance_receipt_sha256: str,
    assets_manifest_sha256: str,
    uv_lock_sha256: str,
    engineering_evidence: dict[str, Any],
    partial_checkpoint: dict[str, Any] | None = None,
    integration_test_file_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    cs = corridor_set
    package: dict[str, Any] = {
        "schema": PACKAGE_SCHEMA,
        "status": "prepared_for_reviewer_approval_not_executed",
        "implementation": {
            "commit": implementation_commit,
            "tree_clean": tree_clean,
            "base_accepted_science_commit": "05ac5bae814b7449ed0ffeac6c698de1b9b794c5",
        },
        "governing_records": {
            "amendment_commit": amendment_commit,
            "amendment_path": "plans/PHASE-06-PACKAGE-0-MULTI-CORRIDOR-AMENDMENT.md",
            "amendment_sha256": amendment_sha256,
            "prior_freeze_package_file_sha256": prior_freeze_file_sha256,
            "prior_freeze_package_canonical_sha256": prior_freeze_canonical_sha256,
            "prior_acceptance_execution": {
                "disposition": "HOLD_PACKAGE_0_FEASIBILITY",
                "blocker": "original_family_envelope_exceeds_two_degree_corridor",
                "execution_receipt_sha256": prior_acceptance_receipt_sha256,
                "preserved_unmodified": True,
            },
        },
        "dependency_lock_sha256": uv_lock_sha256,
        "assets": {"manifest_sha256": assets_manifest_sha256},
        "sealed_identities_to_reuse_exactly": {
            "orientation": cs.SEALED_ACCEPTANCE_ORIENTATION,
            "accepted_proposal": cs.SEALED_ACCEPTANCE_PROPOSAL,
            "truth_state_sha256": cs.SEALED_TRUTH_STATE_SHA256,
            "measurement_table_sha256": cs.SEALED_MEASUREMENT_TABLE_SHA256,
            "new_truth_selection_authorized": False,
            "new_seed_evaluation_authorized": False,
            "measurement_redraw_authorized": False,
        },
        "corridor_algorithm": {
            "module_sha256": _sha256_file(Path(cs.__file__)),
            "partition_source_sha256": _source_sha256(cs.plan_split, cs.build_corridor_set),
            "leaf_certification_source_sha256": _source_sha256(
                cs._certify_slot, cs._certify_leaf, cs._slot_grid, cs._growth_factor
            ),
            "rule": "root certified under existing outward-envelope semantics; if over the local "
            "cap and otherwise certifiable split once along the longer occupied-index axis "
            "(tie: range) at floor((min+max)/2), midpoint to the lower child, lower leaf first; "
            "children certified; no second split, no alternate axis or cut; uncertifiable roots "
            "are never split; empty child never creates another cut",
            "max_leaves_per_block": cs.MAX_LEAVES_PER_BLOCK,
            "no_sky_clustering": True,
            "unavailable_leaves_retained_with_membership": True,
        },
        "grid_neighbour_and_cross_cut_semantics": {
            "allowances_computed_from": "unpartitioned original retained grid",
            "line_rule": "per touched line and axis: largest incident displacement x growth "
            "factor of the FULL original ordered line (approved grid_discreteness_margin rule)",
            "cross_cut_pairs": "charged to the leaves of both endpoints",
            "mixed_axis_cells": "every incident range and rate edge of an owned mode is charged",
        },
        "boundary_semantics": {
            "boundary_source": "original retained-family and physical-domain (index 0 / N-1) edges",
            "artificial_cut_is_a_boundary": False,
            "one_sided_full_adjacent_displacement": True,
            "unresolved_edges": "fail closed (leaf uncertifiable)",
        },
        "local_certification_rules": {
            "disk_diameter_cap_arcsec": cs.CORRIDOR_DISK_CAP_ARCSEC,
            "rectangle_cap_deg": {"width_sky": 2.0, "height": 2.0},
            "both_tests_apply": True,
            "disk_replaced_by_rectangle": False,
            "metadata_rectangle": "wrap-safe outward cap bound over all required slots (time-block "
            "enclosure), then outward rounding to 1e-4 degree",
            "rounding_quantum_deg": cs.RECT_ROUNDING_DEG,
            "measurement_padding_arcsec": cs.MEASUREMENT_PADDING_ARCSEC,
            "per_mode_covariance_nonlinear_augmentation_between_sample": "unchanged: carried per "
            "mode in propagate_initial_modes outward covariance",
            "shutter_time_checks_repartition": False,
            "no_clipping_or_reshaping": True,
        },
        "area_rules": {
            "units": "square degrees",
            "search_area_cap_deg2": cs.SEARCH_AREA_CAP_DEG2,
            "search_area_algorithm": "exact deduplicated union of chart discs (arc integration), "
            "RA-wrap shortest-branch; planar chart area upper-bounds spherical area (cos<=1)",
            "block_metadata_union_cap_deg2": cs.BLOCK_METADATA_AREA_CAP_DEG2,
            "metadata_area_algorithm": "exact union of outward-rounded rectangles in (RA, sin dec)",
            "relative_tolerance": cs._AREA_RELATIVE_TOLERANCE,
            "overlap_counted_once": True,
            "overflow": "block unavailable, membership retained",
            "area_source_sha256": _source_sha256(
                cs.union_of_discs_area_arcsec2,
                cs.rectangle_area_deg2,
                cs.search_area_certificate,
                cs.block_metadata_area_certificate,
            ),
        },
        "request_plan": {
            "stage1_ibe_reserve": cs.STAGE_I_IBE_RESERVE,
            "stage2_ibe_reserve": cs.STAGE_II_IBE_RESERVE,
            "logical_request_limit": cs.LOGICAL_REQUEST_LIMIT,
            "attempt_limit": cs.ATTEMPT_LIMIT,
            "algorithm": "every certified leaf of every block in sealed block order, lower before "
            "upper; identical canonical (rounded rectangle, time window, filters) requests "
            "share one slot; complete plan sealed before any metadata request",
            "budget_exceeded": "typed budget_limited coverage; no subset selected or searched",
            "unavailable_blocks_reserve": 0,
            "source_sha256": _source_sha256(cs.plan_stage_requests),
        },
        "overlap_ownership_and_dedup": {
            "canonical_pixels_processed_once": True,
            "shared_work_owner": "first sealed leaf (lower before upper)",
            "eligibility_retained_for_every_applicable_mode": True,
            "product_selection": "existing joint selection applied once per date to the complete "
            "qualified geometry; supports of a multi-leaf date are tuples; area is the "
            "deduplicated union",
            "geometry_module_sha256": _sha256_file(Path(geometry.__file__)),
            "selection_source_sha256": _source_sha256(geometry.select_joint_product_set),
        },
        "global_search_semantics": {
            "module_sha256": _sha256_file(Path(corridor_search.__file__)),
            "maxima_per_exposure": "peaks reconciled by canonical identity BEFORE the 64 cap",
            "hypotheses_per_stage": "100,000 charged once for the whole set (not per leaf)",
            "hypothesis_identity": "existing scientific identity without corridor labels",
            "links": "deduplicated by member identities; one common physical mode required",
            "k": "global K=2; first-qualifying-night selection global",
            "source_sha256": _source_sha256(
                corridor_search.run_corridor_set_search,
                corridor_search.reconcile_peaks,
                corridor_search.deduplicate_links,
                corridor_search.join_link_fragments,
            ),
        },
        "whole_set_null_semantics": {
            "translated": "one shift of the complete leaf set; every shifted leaf must be supported "
            "in every exposure and disjoint from every target leaf; one failure disqualifies",
            "time_permutation": "whole shutter prediction bundles containing every leaf and mode; "
            "every leaf must satisfy the support rule; effectiveness universal over all modes",
            "control_cap": 20,
            "minimum_valid": 10,
            "source_sha256": _source_sha256(
                corridor_search.translated_offsets_for_set,
                corridor_search.select_whole_set_null_mode,
                corridor_search.permutation_supported_for_set,
            ),
        },
        "stage2_semantics": {
            "single_corridor_path_kept_when_certified": True,
            "partition_same_one_split_rule": True,
            "requires_verified_grid_provenance": True,
            "narrowing": "complete certified union before vs after on the same governed block "
            "domain; partial or uncertifiable unions cannot establish narrowing",
            "source_sha256": _source_sha256(
                corridor_search.stage2_representation,
                corridor_search.compare_complete_unions,
            ),
        },
        "package0_completeness_gate": {
            "rule": "every leaf required to represent the complete retained family at the selected "
            "Stage-I opportunity (and Stage-II) must be certified, in the sealed request plan and "
            "searched, else PASS_PACKAGE_0_FEASIBILITY is impossible (typed coverage reason)",
            "other_domain_blocks_may_be_unavailable": True,
            "source_sha256": _source_sha256(cs.positive_fixture_completeness),
        },
        "acceptance_case_arming_rule": {
            "guard_source_sha256": _source_sha256(
                cs.guard_corridor_computation, cs.FamilyIdentity.is_sealed_acceptance_family
            ),
            "rule": "any corridor computation for the sealed acceptance family (matching truth "
            "SHA, measurement SHA, east/proposal-1, any non-engineering identity or any label not "
            "prefixed " + cs.ENGINEERING_IDENTITY_PREFIX + ") requires the NEW reviewer approval "
            "record SHA-256 (64 hex, not a sealed/amendment identity, not all zero)",
            "enforced_in": ["build_corridor_set", "build_acceptance_scene (before any pixel)"],
            "acceptance_entrypoint_sha256": _source_sha256(
                mosaic_fixture.build_acceptance_scene,
                mosaic_fixture.run_full_product_acceptance_fixture,
            ),
        },
        "fixture_wiring": {
            "stage1_corridor_evaluation_sha256": _source_sha256(
                mosaic_fixture._evaluate_stage1_corridor_sets
            ),
            "sequential_core_sha256": _source_sha256(
                mosaic_fixture._run_full_sequential_feasibility
            ),
            "physical_ensemble_module_sha256": _sha256_file(Path(physical_ensemble.__file__)),
            "envelope_module_sha256": _sha256_file(Path(envelope.__file__)),
            "wiring_source_sha256": {
                name: _source_sha256(getattr(mosaic_fixture, name))
                for name in (
                    "_seal_stage_corridors",
                    "_DateSearchPlan",
                    "_transform_predictions",
                    "_run_date_search",
                    "_leaf_square_rect",
                    "_leaf_slot_predictions",
                    "_enclosing_slot_predictions",
                    "_leaf_bundle",
                    "_measure_link_members",
                    "_stage1_coverage_record",
                    "_stage2_slot_geometry",
                    "_stage2_translated_nulls_set",
                    "_dense_member_measurements",
                    "_product_ownership",
                    "_multi_corridor_evidence",
                    "_make_full_night_products",
                    "_apply_common_mode_screen",
                    "_evaluate_translated_controls",
                    "_make_complete_stage_ledger",
                )
            }
            | {
                "family_geometry_from_link_prediction": _source_sha256(
                    cs.family_geometry_from_link_prediction
                )
            },
            "integration_status": {
                "stage1_whole_set_target_search": "wired: every certified leaf of a block is "
                "searched as one logical operation (run_corridor_set_search) in the sequential core",
                "joint_product_selection": "wired: per-shutter tuple of leaf rectangles, "
                "deduplicated intersection area, applied once per date; single-corridor blocks "
                "keep the unchanged fixed box",
                "whole_set_controls": "wired: translated (one shift of every leaf, every shifted "
                "leaf supported) and time-permutation (whole shutter bundles, every leaf "
                "supported, universal effectiveness) through the same search entry as the target",
                "global_accounting": "wired: peaks reconciled before the 64 cap; one hypothesis "
                "ledger per whole execution; links deduplicated by members; one common mode; K=2 "
                "global; first-qualifying-night selection over searched blocks",
                "stage2_partition_search_narrowing": "wired: legacy single-corridor route kept when "
                "certified; otherwise deterministic corridor set, sealed 4-IBE plan, joint "
                "selection, whole-set held-back search and translated controls, complete-union "
                "narrowing recorded (evidence; the legacy fixture has no narrowing gate)",
                "required_leaf_completeness_gate": "wired at the selected Stage-I opportunity "
                "(after frozen first-qualifying-night selection) and at Stage II; failure is a typed "
                "HOLD and PASS is impossible",
                "unavailable_blocks": "searched over certified leaves only; area-overflow blocks "
                "reserve nothing and are not searched; over-budget plan or nothing searchable is "
                "a typed coverage HOLD",
                "typed_dispositions_replacing_the_infrastructure_stop": [
                    "stage1_corridor_set_coverage_incomplete",
                    "stage1_no_common_support_for_corridor_set",
                    "stage1_no_qualifying_opportunity_under_corridor_set_coverage",
                    "selected_stage1_opportunity_incomplete_physical_family_coverage",
                    "stage2_corridor_set_coverage_incomplete",
                    "stage2_incomplete_physical_family_coverage",
                    "stage2_no_common_support_for_corridor_set",
                ],
                "multi_corridor_search_not_wired_exception_exists": False,
                "ledger_commitment": "stage1_metadata_sealed input commits the corridor-set digest "
                "and request-plan digest; the sealed Stage-II prediction digest commits the "
                "Stage-II corridor-set digest, request-plan digest and leaf discs, before pixels",
            },
        },
        "superseded_partial_checkpoint": partial_checkpoint,
        "integration_test_file_sha256": integration_test_file_sha256,
        "resource_limits": acceptance_freeze.RESOURCE_LIMITS,
        "engineering_evidence": engineering_evidence,
        "evidence_schema": "phase06-package0-amended-evidence-v1: corridor-set record per block "
        "(root, partition and lineage, leaves with membership, cross-cut contributions, local "
        "cap evidence, rectangle, temporal containment, area certificates, assignment evidence), "
        "request-plan record, completeness-gate record, plus the unchanged sequential evidence",
        "confirmations": {
            "sealed_acceptance_leaves_computed": False,
            "sealed_acceptance_request_plan_computed": False,
            "sealed_acceptance_area_result_computed": False,
            "amended_acceptance_execution_started": False,
            "candidate_a_accessed": False,
            "sealed_truth_reevaluated": False,
        },
    }
    package["package_sha256"] = canonical_sha256(package)
    return package


def write_amended_freeze_package(path: Path, package: dict[str, Any]) -> str:
    payload = json.dumps(package, indent=1, sort_keys=True).encode()
    Path(path).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()
