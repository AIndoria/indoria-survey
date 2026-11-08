"""Create and verify the one-time Phase 03 MOST parser execution binding."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.config import load_config
from indoria.benchmark.discovery import DiscoveryContractError
from indoria.benchmark.most_corpus import (
    EXPECTED_CANONICAL_MANIFEST_SHA256,
    EXPECTED_COMMITMENT_SHA256,
)
from indoria.benchmark.schemas import seal_record, validate_record, verify_artifact
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

FREEZE_A_SHA256 = "a9b896e30f5a292ae7c0e603955eac1703e2675b8f7e9199f8a2de922ab21ba1"
POOL_SHA256 = "2ce7bc059ec7ed1b1cc0c658a329d0a882069cc11a361a12bf65000af512d785"
POOL_COMMITMENT_SHA256 = "c1b51cb16c2b9c72cce7b4060f0c5566b2753c9d8ea3dc75f80bf44d39e2b3c8"
POOL_COMMITMENT_LOCAL_SHA256 = "d6cbe8e009c76d92fe64f083cc9ef38cf3e66cadda87460b04a8139e42f1faf0"
POOL_COMMITMENT_COMMIT = "4077dd31fb20315f3a5f83ac4b2686c3081335a2"
FREEZE_A_BINDING_SHA256 = "6eee6c1b1482009e73c7a961055c17438f2a8499ecd6690b0718e9476371e403"
FREEZE_A_BINDING_COMMIT = "82a27626079ee60addccee5071973517440a7f7d"
FREEZE_A_ATTESTATION_SHA256 = "68fd3f6ed1bec93dbc5c05cc95a9224dcffe6be02035b3787b210feb0fa1a230"
FREEZE_A_ATTESTATION_COMMIT = "0c2a75af0e71fba3f9bb59198b541f93578336fa"
POOL_COMMITMENT_PLANNING_PATH = "reports/evidence/phase03/object-pool-freeze.json"
FREEZE_A_BINDING_PLANNING_PATH = "reports/evidence/phase03/freeze-a-execution-binding.json"
FREEZE_A_ATTESTATION_PLANNING_PATH = "reports/evidence/phase03/freeze-a-execution-attestation.json"
SOURCE_CORPUS_PLANNING_PATH = "reports/evidence/phase03/most-response-corpus-commitment.json"
SBDB_INFO_SHA256 = "45a5013ecf3337424fa925c5b07842f35be1eab9a929b89f17f8eb27d8b336f4"
SBDB_SNAPSHOT_SHA256 = "d4ec3d496a135b76842425d2174ff0dc6e5a6efdc7793c9faca3d5bb137b1ae0"
SOURCE_CORPUS_COMMIT = "4aab89dbf2d8040f42e3aaa6dccbce107c607f16"
POOL_SCIENTIFIC_SHA256 = "130268cbef067d0862fc9a21e7c42ec186b2bfd2a3d718566579c50d0fc129ea"
ORIGINAL_PLAN_SHA256 = "754439cb5fb184223b6f46d81883c63f0e591d8d7ed0d22840951d3765436869"
ORIGINAL_PLAN_COMMIT = "ebc0c1476c34451e4fb7464f9797bdaedb43a7ac"
AMENDED_PLAN_SHA256 = "0b3dca123a21634e75553e3fe9463451a7e00bd8e5125bcb2d182c4c83a5f8a2"
AMENDED_PLAN_COMMIT = "fae11ff91bf3622e02ab004cb7975fc512ba7bc9"
ORIGINAL_CONFIG_SHA256 = "85e5dd7093f5adb2f22d211016dd20b0306bceb570f35cf142b6afa54aebce86"
HISTORICAL_DISCOVERY_SHA256 = "598bb250b6dcb581d60065901884fc3c7c7b0a881b70f685dd1a24f01a407f4d"
CORRECTED_DISCOVERY_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/corrected-most-parsed-discovery.json"
)
BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-binding.json"
)
ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-attestation.json"
)
POOL_FREEZE_PATH = Path("data/derived/phase03-object-aware-v1/pool/object-pool-freeze.json")
POOL_RECORD_PATH = Path("data/derived/phase03-object-aware-v1/pool/benchmark-object-pool.json")
POOL_COMMITMENT_PATH = Path("data/derived/phase03-object-aware-v1/object-pool-commitment.json")
FREEZE_A_BINDING_PATH = Path("runs/phase03/object-aware-v1/freeze-a-execution-binding.json")
FREEZE_A_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/freeze-a-execution-binding-attestation.json"
)
BUDGET_PATH = Path("data/derived/phase03-object-aware-v1/campaign-budget.json")


def _artifact(root: Path, path: Path, kind: str) -> dict:
    full_path = (root / path).resolve(strict=True)
    full_path.relative_to(root)
    digest, size = sha256_file(full_path)
    return {
        "path": path.as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": kind,
        "media_type": "application/json",
    }


def create_most_corpus_binding(root: Path, *, output_path: Path | None = None) -> dict:
    root = root.resolve()
    output_path = output_path or root / BINDING_PATH
    output_path = output_path.resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("most_corpus_binding_requires_clean_code_head")
    # The binding applies to the exact amended PlanDoc and the already-accepted
    # object-aware configuration. This is identity metadata only; it does not
    # import private planning content into software runtime behavior.
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("most_corpus_binding_config_identity_mismatch")
    freeze = validate_record(
        json.loads((root / POOL_FREEZE_PATH).read_text("utf-8")), "object_pool_freeze"
    )
    pool = validate_record(
        json.loads((root / POOL_RECORD_PATH).read_text("utf-8")), "benchmark_object_pool"
    )
    pool_commitment = validate_record(
        json.loads((root / POOL_COMMITMENT_PATH).read_text("utf-8")), "phase03_commitment"
    )
    old_binding = validate_record(
        json.loads((root / FREEZE_A_BINDING_PATH).read_text("utf-8")),
        "freeze_a_execution_binding",
    )
    old_attestation = validate_record(
        json.loads((root / FREEZE_A_ATTESTATION_PATH).read_text("utf-8")),
        "freeze_a_execution_attestation",
    )
    freeze_sha = sha256_file(root / POOL_FREEZE_PATH)[0]
    pool_sha = sha256_file(root / POOL_RECORD_PATH)[0]
    if (
        freeze_sha != FREEZE_A_SHA256
        or pool_sha != POOL_SHA256
        or sha256_file(root / POOL_COMMITMENT_PATH)[0] != POOL_COMMITMENT_LOCAL_SHA256
        or pool_commitment["planning_file_sha256"] != POOL_COMMITMENT_SHA256
        or pool_commitment["planning_commit_sha"] != POOL_COMMITMENT_COMMIT
        or old_binding["predecessor_planning_commit_sha"] != POOL_COMMITMENT_COMMIT
        or old_binding["sbdb_info_sha256"] != SBDB_INFO_SHA256
        or old_binding["sbdb_snapshot_sha256"] != SBDB_SNAPSHOT_SHA256
        or freeze["pool_record_sha256"] != pool_sha
        or freeze["selected_object_count"] != 64
        or freeze["selected_neo_count"] != 28
        or len(pool["objects"]) != 64
        or old_binding["predecessor_freeze_sha256"] != freeze_sha
        or old_binding["predecessor_pool_sha256"] != pool_sha
        or old_binding["predecessor_commitment_sha256"] != POOL_COMMITMENT_LOCAL_SHA256
        or old_binding["authorized_code_head"] != "dc5a1d5fe57156882138db8339df0d7249c123a2"
        or sha256_file(root / FREEZE_A_BINDING_PATH)[0] != FREEZE_A_BINDING_SHA256
        or sha256_file(root / FREEZE_A_ATTESTATION_PATH)[0] != FREEZE_A_ATTESTATION_SHA256
        or old_attestation["binding_sha256"] != FREEZE_A_BINDING_SHA256
        or old_attestation["binding_commit"] != FREEZE_A_BINDING_COMMIT
        or old_attestation["remote_head"] != FREEZE_A_BINDING_COMMIT
        or old_attestation["plan_sha256"] != old_binding["amended_plan_sha256"]
        or old_binding["scientific_pool_sha256"] != POOL_SCIENTIFIC_SHA256
    ):
        raise DiscoveryContractError("most_corpus_binding_predecessor_identity_mismatch")
    if (
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                old_binding["authorized_code_head"],
                source["git_head"],
            ],
            cwd=root,
            check=False,
            capture_output=True,
        ).returncode
        != 0
    ):
        raise DiscoveryContractError("most_corpus_binding_code_not_descended_from_predecessor")
    corrected_path = root / CORRECTED_DISCOVERY_PATH
    corrected = json.loads(corrected_path.read_text("utf-8"))
    if (
        sha256_file(corrected_path)[0]
        != "7835fbf340f8d37cbd5d5df3937530fb11a3b44af0c308be2ea72a97b18cae95"
        or corrected["source_corpus_file_sha256"] != EXPECTED_COMMITMENT_SHA256
        or corrected["source_corpus_manifest_sha256"] != EXPECTED_CANONICAL_MANIFEST_SHA256
        or corrected["historical_discovery_sha256"] != HISTORICAL_DISCOVERY_SHA256
        or corrected["pool_freeze_sha256"] != freeze_sha
        or corrected["execution_binding_sha256"] != FREEZE_A_BINDING_SHA256
        or corrected["pool_scientific_sha256"] != POOL_SCIENTIFIC_SHA256
        or corrected["requests_repeated"] != 0
        or corrected["http_200_count"] != 126
        or corrected["http_400_unavailable_count"] != 2
        or corrected["parse_status_counts"]
        != {"complete_nonempty": 103, "complete_empty": 23, "unavailable_ambiguous_400": 2}
        or corrected["parsed_row_count"] != 7254
    ):
        raise DiscoveryContractError("most_corpus_binding_corrected_parse_identity_mismatch")
    if not (root / POOL_COMMITMENT_PATH).is_file():
        raise DiscoveryContractError("most_corpus_binding_pool_commitment_missing")
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    if (
        budget["logical_requests"]
        != {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 0, "horizons": 0}
        or budget["attempts_charged"] != 130
        or budget["response_bytes_charged"] != 12263577
        or budget["active_seconds_charged"] < 1639.807637793012
        or budget["archive_product_bytes_charged"] != 0
    ):
        raise DiscoveryContractError("most_corpus_binding_cumulative_budget_mismatch")
    record = seal_record(
        {
            "schema_name": "most_corpus_execution_binding",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "success",
            "predecessor_freeze_sha256": freeze_sha,
            "predecessor_pool_sha256": pool_sha,
            "predecessor_pool_commitment_sha256": POOL_COMMITMENT_SHA256,
            "predecessor_pool_commitment_commit": POOL_COMMITMENT_COMMIT,
            "predecessor_pool_commitment_path": POOL_COMMITMENT_PLANNING_PATH,
            "predecessor_freeze_a_binding_sha256": FREEZE_A_BINDING_SHA256,
            "predecessor_freeze_a_binding_commit": FREEZE_A_BINDING_COMMIT,
            "predecessor_freeze_a_binding_path": FREEZE_A_BINDING_PLANNING_PATH,
            "predecessor_freeze_a_attestation_sha256": FREEZE_A_ATTESTATION_SHA256,
            "predecessor_freeze_a_attestation_commit": FREEZE_A_ATTESTATION_COMMIT,
            "predecessor_freeze_a_attestation_path": FREEZE_A_ATTESTATION_PLANNING_PATH,
            "scientific_pool_sha256": POOL_SCIENTIFIC_SHA256,
            "source_corpus_commitment_sha256": EXPECTED_COMMITMENT_SHA256,
            "source_corpus_commitment_commit": SOURCE_CORPUS_COMMIT,
            "source_corpus_commitment_path": SOURCE_CORPUS_PLANNING_PATH,
            "source_corpus_manifest_sha256": EXPECTED_CANONICAL_MANIFEST_SHA256,
            "sbdb_info_sha256": SBDB_INFO_SHA256,
            "sbdb_snapshot_sha256": SBDB_SNAPSHOT_SHA256,
            "historical_discovery_sha256": HISTORICAL_DISCOVERY_SHA256,
            "corrected_discovery_artifact": _artifact(
                root, CORRECTED_DISCOVERY_PATH, "phase03_corrected_most_discovery"
            ),
            "original_plan_sha256": ORIGINAL_PLAN_SHA256,
            "original_plan_commit": ORIGINAL_PLAN_COMMIT,
            "amended_plan_sha256": AMENDED_PLAN_SHA256,
            "amended_plan_commit": AMENDED_PLAN_COMMIT,
            "original_config_sha256": ORIGINAL_CONFIG_SHA256,
            "target_code_repository": "AIndoria/indoria-survey",
            "authorized_code_head": source["git_head"],
            "source_requests_unchanged": True,
            "pool_membership_order_unchanged": True,
            "cumulative_source_ledger": {
                "sbdb_requests": 2,
                "most_requests": 128,
                "total_logical_requests": 130,
                "attempts": 130,
                "response_bytes": 12263577,
                "active_seconds": budget["active_seconds_charged"],
                "ibe_requests_before_binding": 0,
                "horizons_requests_before_binding": 0,
                "archive_products_before_binding": 0,
            },
            "reason": "authorized_pre_freeze_b_immutable_most_parser_correction",
        }
    )
    if (
        output_path.exists()
        and output_path.read_bytes()
        != (
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
    ):
        raise DiscoveryContractError("most_corpus_execution_binding_immutable_conflict")
    if not output_path.exists():
        atomic_json(output_path, record)
    return record


def verify_most_corpus_binding(
    root: Path,
    binding_path: Path,
    attestation_path: Path,
    *,
    config_sha256: str,
    code_head: str,
    allow_descendant_code: bool = False,
) -> tuple[dict, dict, dict]:
    root = root.resolve()
    binding_path = binding_path.resolve(strict=True)
    attestation_path = attestation_path.resolve(strict=True)
    binding_path.relative_to(root)
    attestation_path.relative_to(root)
    binding = validate_record(
        json.loads(binding_path.read_text("utf-8")), "most_corpus_execution_binding"
    )
    attestation = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "most_corpus_execution_attestation"
    )
    binding_sha = sha256_file(binding_path)[0]
    source = source_identity(root)
    artifact = binding["corrected_discovery_artifact"]
    artifact_path = verify_artifact(root, artifact)
    code_identity_matches = (
        binding["authorized_code_head"] == code_head and attestation["code_head"] == code_head
    )
    if allow_descendant_code:
        code_identity_matches = (
            source["git_dirty"] is False
            and source["git_head"] == code_head
            and attestation["code_head"] == binding["authorized_code_head"]
            and subprocess.run(
                [
                    "git",
                    "merge-base",
                    "--is-ancestor",
                    binding["authorized_code_head"],
                    code_head,
                ],
                cwd=root,
                check=False,
                capture_output=True,
            ).returncode
            == 0
        )
    if (
        source["git_dirty"] is not False
        or source["git_head"] != code_head
        or not code_identity_matches
        or binding["original_config_sha256"] != config_sha256
        or binding["target_code_repository"] != "AIndoria/indoria-survey"
        or binding["predecessor_freeze_sha256"] != FREEZE_A_SHA256
        or binding["predecessor_pool_sha256"] != POOL_SHA256
        or binding["predecessor_pool_commitment_sha256"] != POOL_COMMITMENT_SHA256
        or binding["predecessor_pool_commitment_commit"] != POOL_COMMITMENT_COMMIT
        or binding["predecessor_pool_commitment_path"] != POOL_COMMITMENT_PLANNING_PATH
        or binding["predecessor_freeze_a_binding_sha256"] != FREEZE_A_BINDING_SHA256
        or binding["predecessor_freeze_a_binding_commit"] != FREEZE_A_BINDING_COMMIT
        or binding["predecessor_freeze_a_binding_path"] != FREEZE_A_BINDING_PLANNING_PATH
        or binding["predecessor_freeze_a_attestation_sha256"] != FREEZE_A_ATTESTATION_SHA256
        or binding["predecessor_freeze_a_attestation_commit"] != FREEZE_A_ATTESTATION_COMMIT
        or binding["predecessor_freeze_a_attestation_path"] != FREEZE_A_ATTESTATION_PLANNING_PATH
        or binding["scientific_pool_sha256"] != POOL_SCIENTIFIC_SHA256
        or binding["source_corpus_commitment_sha256"] != EXPECTED_COMMITMENT_SHA256
        or binding["source_corpus_commitment_commit"] != SOURCE_CORPUS_COMMIT
        or binding["source_corpus_commitment_path"] != SOURCE_CORPUS_PLANNING_PATH
        or binding["source_corpus_manifest_sha256"] != EXPECTED_CANONICAL_MANIFEST_SHA256
        or binding["sbdb_info_sha256"] != SBDB_INFO_SHA256
        or binding["sbdb_snapshot_sha256"] != SBDB_SNAPSHOT_SHA256
        or binding["historical_discovery_sha256"] != HISTORICAL_DISCOVERY_SHA256
        or binding["amended_plan_sha256"] != AMENDED_PLAN_SHA256
        or binding["amended_plan_commit"] != AMENDED_PLAN_COMMIT
        or attestation["binding_sha256"] != binding_sha
        or attestation["code_head"] != binding["authorized_code_head"]
        or attestation["plan_sha256"] != binding["amended_plan_sha256"]
        or attestation["binding_path"]
        != "reports/evidence/phase03/most-corpus-execution-binding.json"
        or artifact["sha256"] != sha256_file(artifact_path)[0]
    ):
        raise DiscoveryContractError("most_corpus_execution_binding_verification_failed")
    parsed = json.loads(artifact_path.read_text("utf-8"))
    if (
        parsed["source_corpus_file_sha256"] != binding["source_corpus_commitment_sha256"]
        or parsed["source_corpus_manifest_sha256"] != binding["source_corpus_manifest_sha256"]
        or parsed["historical_discovery_sha256"] != binding["historical_discovery_sha256"]
        or parsed["requests_repeated"] != 0
    ):
        raise DiscoveryContractError("most_corpus_execution_binding_artifact_mismatch")
    return binding, attestation, parsed
