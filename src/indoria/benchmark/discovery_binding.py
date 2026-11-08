"""Create and verify the post-reparse Phase 03 discovery execution binding."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.config import load_config
from indoria.benchmark.corpus_binding import (
    AMENDED_PLAN_COMMIT,
    AMENDED_PLAN_SHA256,
    FREEZE_A_BINDING_SHA256,
    ORIGINAL_CONFIG_SHA256,
    ORIGINAL_PLAN_COMMIT,
    ORIGINAL_PLAN_SHA256,
    POOL_SCIENTIFIC_SHA256,
    SOURCE_CORPUS_COMMIT,
    SOURCE_CORPUS_PLANNING_PATH,
    verify_most_corpus_binding,
)
from indoria.benchmark.discovery import DiscoveryContractError
from indoria.benchmark.ibe_corpus import (
    ATTESTATION_PATH as IBE_ATTESTATION_PATH,
)
from indoria.benchmark.ibe_corpus import (
    ATTESTATION_PLAN_COMMIT,
    verify_ibe_response_corpus,
)
from indoria.benchmark.ibe_corpus import (
    COMMITMENT_PATH as IBE_COMMITMENT_PATH,
)
from indoria.benchmark.ibe_corpus import (
    COMMITMENT_PLAN_COMMIT as IBE_COMMITMENT_PLAN_COMMIT,
)
from indoria.benchmark.ibe_corpus import (
    MANIFEST_SHA256 as IBE_MANIFEST_SHA256,
)
from indoria.benchmark.schemas import canonical_sha256, seal_record, validate_record
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

FAILED_DISCOVERY_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/benchmark-discovery-corrected.json"
)
CORRECTED_DISCOVERY_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/benchmark-discovery-corrected-offline-reparse-cli.json"
)
POOL_FREEZE_PATH = Path("data/derived/phase03-object-aware-v1/pool/object-pool-freeze.json")
POOL_RECORD_PATH = Path("data/derived/phase03-object-aware-v1/pool/benchmark-object-pool.json")
POOL_COMMITMENT_PATH = Path("data/derived/phase03-object-aware-v1/object-pool-commitment.json")
MOST_BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-binding.json"
)
MOST_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-attestation.json"
)
DISCOVERY_BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v6.json"
)
DISCOVERY_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v6.json"
)
BUDGET_PATH = Path("data/derived/phase03-object-aware-v1/campaign-budget.json")
PREDECESSOR_DISCOVERY_BINDING_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding-v5.json"
)
PREDECESSOR_DISCOVERY_ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/discovery-execution-attestation-v5.json"
)
PLANNING_DISCOVERY_BINDING_PATH = "reports/evidence/phase03/discovery-execution-binding-v6.json"
HORIZONS_FAILURE_CORPUS_FILE_SHA256 = (
    "0b77018429b60615a26c84e297aa62982e42fb6c2a82f61311eaf1ff75362061"
)
HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256 = (
    "b2211ead82a1c4615c83dba598f4cfbc5ed6fa74e3590563bfa5d6b00d00eee9"
)
HORIZONS_FAILURE_CORPUS_COMMIT = "63a483e69cf3ee25f1ce973a323f0dffa805493f"
HORIZONS_FAILURE_CORPUS_PATH = (
    "reports/evidence/phase03/horizons-endpoint-failure-corpus-commitment.json"
)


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


def create_discovery_execution_binding(
    root: Path,
    *,
    horizons_failure_corpus_path: Path,
    output_path: Path | None = None,
) -> dict:
    root = root.resolve()
    output_path = output_path or root / DISCOVERY_BINDING_PATH
    output_path = output_path.resolve()
    output_path.relative_to(root)
    source = source_identity(root)
    if source["git_dirty"] is not False or source["git_head"] is None:
        raise DiscoveryContractError("discovery_binding_requires_clean_code_head")
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    if config.sha256 != ORIGINAL_CONFIG_SHA256:
        raise DiscoveryContractError("discovery_binding_config_identity_mismatch")
    discovery_path = root / CORRECTED_DISCOVERY_PATH
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    predecessor_binding_path = root / PREDECESSOR_DISCOVERY_BINDING_PATH
    predecessor_attestation_path = root / PREDECESSOR_DISCOVERY_ATTESTATION_PATH
    predecessor_binding = validate_record(
        json.loads(predecessor_binding_path.read_text("utf-8")),
        "discovery_execution_binding",
    )
    predecessor_attestation = validate_record(
        json.loads(predecessor_attestation_path.read_text("utf-8")),
        "discovery_execution_attestation",
    )
    horizons_failure_path = horizons_failure_corpus_path.resolve(strict=True)
    horizons_failure_corpus = json.loads(horizons_failure_path.read_text("utf-8"))
    canonical_manifest_sha256 = horizons_failure_corpus.pop("canonical_manifest_sha256", None)
    failure_ledger = horizons_failure_corpus.get("cumulative_source_ledger")
    if (
        sha256_file(horizons_failure_path)[0] != HORIZONS_FAILURE_CORPUS_FILE_SHA256
        or canonical_sha256(horizons_failure_corpus) != canonical_manifest_sha256
        or canonical_manifest_sha256 != HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256
        or horizons_failure_corpus.get("plan_sha256") != AMENDED_PLAN_SHA256
        or horizons_failure_corpus.get("plan_commit") != AMENDED_PLAN_COMMIT
        or horizons_failure_corpus.get("code_head") != "26344ffc4e892e759216c430558932f3b06ebf1c"
        or horizons_failure_corpus.get("failure_class") != "wrong_horizons_endpoint_domain_http_404"
        or horizons_failure_corpus.get("configured_endpoint")
        != "https://ssd-api.jpl.nasa.gov/api/horizons.api"
        or horizons_failure_corpus.get("plan_authorized_endpoint")
        != "https://ssd.jpl.nasa.gov/api/horizons.api"
        or len(horizons_failure_corpus.get("requests", [])) != 5
        or any(
            item.get("response_status") != 404
            or item.get("request_url") != "https://ssd-api.jpl.nasa.gov/api/horizons.api"
            or item.get("attempts_charged") != 1
            for item in horizons_failure_corpus.get("requests", [])
        )
    ):
        raise DiscoveryContractError("horizons_failure_corpus_identity_mismatch")
    if (
        discovery.get("schema_version") != 3
        or discovery["status"] != "success"
        or discovery["inventory_complete"] is not True
        or len(discovery["requests"]) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
        or discovery["resources"]["logical_requests"]
        != {"horizons": 0, "ibe": 128, "most": 128, "most_table": 0, "sbdb": 2}
        or discovery["resources"]["attempts_charged"] != 258
        or discovery["resources"]["source_response_bytes"] != 12295879
        or predecessor_binding["schema_version"] != 2
        or sha256_file(predecessor_binding_path)[0]
        != "c111b03997b97bc61c4a985cd8c8bc3ab051851fab26123f9ac9134a384fb6d1"
        or sha256_file(predecessor_attestation_path)[0]
        != "7bd16a4e2dbd2dcdcb7c61711ca778125eebd1833066032c8f683d199973864e"
        or predecessor_binding["authorized_code_head"] != "26344ffc4e892e759216c430558932f3b06ebf1c"
        or predecessor_attestation["binding_commit"] != "cf5ba79d4c80559303885df7cc1e84f21807d880"
        or predecessor_binding["corrected_discovery_artifact"]["sha256"]
        != sha256_file(discovery_path)[0]
    ):
        raise DiscoveryContractError("discovery_binding_corrected_artifact_identity_mismatch")
    if (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", discovery["code_head"], source["git_head"]],
            cwd=root,
            check=False,
            capture_output=True,
        ).returncode
        != 0
    ):
        raise DiscoveryContractError("discovery_binding_artifact_code_not_ancestor")
    freeze_path = root / POOL_FREEZE_PATH
    freeze = validate_record(json.loads(freeze_path.read_text("utf-8")), "object_pool_freeze")
    pool_path = root / POOL_RECORD_PATH
    pool = validate_record(json.loads(pool_path.read_text("utf-8")), "benchmark_object_pool")
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    actual_ledger = {
        "sbdb_requests": budget["logical_requests"]["sbdb"],
        "most_requests": budget["logical_requests"]["most"],
        "most_table_requests": budget["logical_requests"]["most_table"],
        "ibe_requests": budget["logical_requests"]["ibe"],
        "horizons_requests": budget["logical_requests"]["horizons"],
        "total_logical_requests": sum(budget["logical_requests"].values()),
        "attempts": budget["attempts_charged"],
        "response_bytes": budget["response_bytes_charged"],
        "active_seconds": budget["active_seconds_charged"],
        "archive_products": len(budget["archive_product_pairs"]),
        "archive_product_bytes": budget["archive_product_bytes_charged"],
    }
    if failure_ledger != actual_ledger or len(horizons_failure_corpus["requests"]) != 5:
        raise DiscoveryContractError("horizons_failure_corpus_ledger_mismatch")
    for sealed_request in horizons_failure_corpus["requests"]:
        request_id = sealed_request.get("request_evidence_id")
        observed = budget["requests"].get(request_id)
        if (
            not isinstance(request_id, str)
            or not isinstance(observed, dict)
            or observed.get("service") != "horizons"
            or observed.get("request_url") != sealed_request.get("request_url")
            or observed.get("request_params") != sealed_request.get("request_params")
            or observed.get("status") != "failed"
            or observed.get("failure_code") != sealed_request.get("failure_code")
            or observed.get("response_status") != 404
            or observed.get("attempts_charged") != 1
            or observed.get("attempts") != sealed_request.get("attempts")
            or observed.get("response_artifacts") != sealed_request.get("response_artifacts")
        ):
            raise DiscoveryContractError("horizons_failure_corpus_request_lineage_mismatch")
        for artifact in sealed_request.get("response_artifacts", []):
            artifact_path = (root / artifact["path"]).resolve(strict=True)
            artifact_path.relative_to(root)
            digest, size = sha256_file(artifact_path)
            if digest != artifact["sha256"] or size != artifact["size_bytes"]:
                raise DiscoveryContractError("horizons_failure_corpus_response_digest_mismatch")
    ibe_corpus, _ibe_attestation = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=failure_ledger,
    )
    sealed_ibe_requests = {item["request_key"]: item for item in ibe_corpus["requests"]}
    if set(sealed_ibe_requests) != {item.get("request_key") for item in discovery["requests"]}:
        raise DiscoveryContractError("discovery_binding_ibe_request_set_mismatch")
    for request in discovery["requests"]:
        sealed = sealed_ibe_requests[request["request_key"]]
        if (
            request.get("status") != "cache_hit"
            or request.get("response_status") != sealed["response_status"]
            or request.get("response_sha256") != sealed["response_sha256"]
            or request.get("response_size_bytes") != sealed["response_size_bytes"]
            or request.get("request_url") != sealed["request_url"]
            or request.get("request_params") != sealed["request_params"]
        ):
            raise DiscoveryContractError("discovery_binding_ibe_response_lineage_mismatch")
    most_binding, _most_attestation, most_source = verify_most_corpus_binding(
        root,
        root / MOST_BINDING_PATH,
        root / MOST_ATTESTATION_PATH,
        config_sha256=config.sha256,
        code_head=source["git_head"],
        allow_descendant_code=True,
    )
    if (
        sha256_file(freeze_path)[0]
        != "a9b896e30f5a292ae7c0e603955eac1703e2675b8f7e9199f8a2de922ab21ba1"
        or sha256_file(pool_path)[0]
        != "2ce7bc059ec7ed1b1cc0c658a329d0a882069cc11a361a12bf65000af512d785"
        or freeze["selected_object_count"] != 64
        or freeze["selected_neo_count"] != 28
        or len(pool["objects"]) != 64
        or most_binding["source_corpus_manifest_sha256"]
        != most_source["source_corpus_manifest_sha256"]
        or most_binding["source_corpus_commitment_commit"] != SOURCE_CORPUS_COMMIT
        or most_binding["source_corpus_commitment_path"] != SOURCE_CORPUS_PLANNING_PATH
        or most_binding["predecessor_freeze_a_binding_sha256"] != FREEZE_A_BINDING_SHA256
        or discovery["most_source_corpus"]["sha256"]
        != most_binding["corrected_discovery_artifact"]["sha256"]
        or discovery["execution_binding"]["sha256"] != sha256_file(root / MOST_BINDING_PATH)[0]
        or discovery["execution_attestation"]["sha256"]
        != sha256_file(root / MOST_ATTESTATION_PATH)[0]
        or discovery["ibe_source_corpus"]["sha256"] != sha256_file(root / IBE_COMMITMENT_PATH)[0]
        or discovery["ibe_source_corpus_attestation"]["sha256"]
        != sha256_file(root / IBE_ATTESTATION_PATH)[0]
        or discovery["ibe_source_corpus"]["sha256"] != sha256_file(root / IBE_COMMITMENT_PATH)[0]
    ):
        raise DiscoveryContractError("discovery_binding_parent_identity_mismatch")
    if not (root / POOL_COMMITMENT_PATH).is_file():
        raise DiscoveryContractError("discovery_binding_pool_commitment_missing")
    failure_hash, failure_size = sha256_file(root / FAILED_DISCOVERY_PATH)
    if failure_hash != "8282f80704099217665098c0ac320d6e1b2a871268d3406b632279d9b2bb6f5b":
        raise DiscoveryContractError("discovery_binding_failed_artifact_digest_mismatch")
    expected_ledger = {
        "sbdb_requests": budget["logical_requests"]["sbdb"],
        "most_requests": budget["logical_requests"]["most"],
        "most_table_requests": budget["logical_requests"]["most_table"],
        "ibe_requests": budget["logical_requests"]["ibe"],
        "horizons_requests": budget["logical_requests"]["horizons"],
        "total_logical_requests": sum(budget["logical_requests"].values()),
        "attempts": budget["attempts_charged"],
        "response_bytes": budget["response_bytes_charged"],
        "active_seconds": budget["active_seconds_charged"],
        "archive_products": len(budget["archive_product_pairs"]),
        "archive_product_bytes": budget["archive_product_bytes_charged"],
    }
    if (
        expected_ledger
        != {
            "sbdb_requests": 2,
            "most_requests": 128,
            "most_table_requests": 0,
            "ibe_requests": 128,
            "horizons_requests": 5,
            "total_logical_requests": 263,
            "attempts": 263,
            "response_bytes": 12296609,
            "active_seconds": budget["active_seconds_charged"],
            "archive_products": 0,
            "archive_product_bytes": 0,
        }
        or expected_ledger["active_seconds"] < 3387.0
        or failure_ledger != expected_ledger
    ):
        raise DiscoveryContractError("discovery_binding_cumulative_ledger_mismatch")
    record = seal_record(
        {
            "schema_name": "discovery_execution_binding",
            "schema_version": 3,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "success",
            "target_code_repository": "AIndoria/indoria-survey",
            "predecessor_freeze_sha256": sha256_file(freeze_path)[0],
            "predecessor_freeze_a_binding_sha256": FREEZE_A_BINDING_SHA256,
            "predecessor_most_corpus_binding_sha256": sha256_file(root / MOST_BINDING_PATH)[0],
            "predecessor_most_corpus_attestation_sha256": sha256_file(root / MOST_ATTESTATION_PATH)[
                0
            ],
            "most_corpus_commitment_sha256": most_binding["source_corpus_commitment_sha256"],
            "most_corpus_manifest_sha256": most_binding["source_corpus_manifest_sha256"],
            "ibe_corpus_commitment_sha256": sha256_file(root / IBE_COMMITMENT_PATH)[0],
            "ibe_corpus_manifest_sha256": IBE_MANIFEST_SHA256,
            "ibe_corpus_commitment_commit": IBE_COMMITMENT_PLAN_COMMIT,
            "ibe_corpus_attestation_sha256": sha256_file(root / IBE_ATTESTATION_PATH)[0],
            "ibe_corpus_attestation_commit": ATTESTATION_PLAN_COMMIT,
            "failed_discovery_artifact": {
                "path": FAILED_DISCOVERY_PATH.as_posix(),
                "sha256": failure_hash,
                "size_bytes": failure_size,
                "kind": "benchmark_discovery",
                "media_type": "application/json",
            },
            "corrected_discovery_artifact": _artifact(
                root, CORRECTED_DISCOVERY_PATH, "benchmark_discovery"
            ),
            "pool_scientific_sha256": POOL_SCIENTIFIC_SHA256,
            "config_sha256": config.sha256,
            "original_plan_sha256": ORIGINAL_PLAN_SHA256,
            "original_plan_commit": ORIGINAL_PLAN_COMMIT,
            "plan_sha256": AMENDED_PLAN_SHA256,
            "plan_commit": AMENDED_PLAN_COMMIT,
            "discovery_code_head": discovery["code_head"],
            "authorized_code_head": source["git_head"],
            "source_requests_unchanged": True,
            "offline_reparse_only": True,
            "predecessor_discovery_binding_sha256": sha256_file(predecessor_binding_path)[0],
            "predecessor_discovery_attestation_sha256": sha256_file(predecessor_attestation_path)[
                0
            ],
            "predecessor_discovery_binding_commit": predecessor_attestation["binding_commit"],
            "predecessor_discovery_code_head": predecessor_binding["authorized_code_head"],
            "horizons_failure_corpus_path": HORIZONS_FAILURE_CORPUS_PATH,
            "horizons_failure_corpus_file_sha256": HORIZONS_FAILURE_CORPUS_FILE_SHA256,
            "horizons_failure_corpus_manifest_sha256": HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256,
            "horizons_failure_corpus_commit": HORIZONS_FAILURE_CORPUS_COMMIT,
            "horizons_failure_request_count": 5,
            "cumulative_source_ledger": expected_ledger,
            "reason": "horizons_endpoint_corrected_after_sealed_http_404_corpus",
        }
    )
    if (
        output_path.exists()
        and output_path.read_bytes()
        != (
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
    ):
        raise DiscoveryContractError("discovery_execution_binding_immutable_conflict")
    if not output_path.exists():
        atomic_json(output_path, record)
    return record


def verify_discovery_execution_binding(
    root: Path,
    discovery_path: Path,
    binding_path: Path,
    attestation_path: Path,
    *,
    config_sha256: str,
    code_head: str,
) -> tuple[dict, dict]:
    root = root.resolve()
    discovery_path = discovery_path.resolve(strict=True)
    binding_path = binding_path.resolve(strict=True)
    attestation_path = attestation_path.resolve(strict=True)
    binding_preview = json.loads(binding_path.read_text("utf-8"))
    if binding_preview.get("schema_version") == 8:
        from indoria.benchmark.curation_execution_binding_v8 import (
            verify_discovery_execution_binding_v8,
        )

        return verify_discovery_execution_binding_v8(
            root,
            discovery_path,
            binding_path,
            attestation_path,
            config_sha256=config_sha256,
            code_head=code_head,
        )
    if binding_preview.get("schema_version") == 7:
        from indoria.benchmark.curation_execution_binding_v7 import (
            verify_discovery_execution_binding_v7,
        )

        return verify_discovery_execution_binding_v7(
            root,
            discovery_path,
            binding_path,
            attestation_path,
            config_sha256=config_sha256,
            code_head=code_head,
        )
    if binding_preview.get("schema_version") == 6:
        from indoria.benchmark.curation_execution_binding_v6 import (
            verify_discovery_execution_binding_v6,
        )

        return verify_discovery_execution_binding_v6(
            root,
            discovery_path,
            binding_path,
            attestation_path,
            config_sha256=config_sha256,
            code_head=code_head,
        )
    if binding_preview.get("schema_version") == 5:
        from indoria.benchmark.curation_execution_binding import (
            verify_discovery_execution_binding_v5,
        )

        return verify_discovery_execution_binding_v5(
            root,
            discovery_path,
            binding_path,
            attestation_path,
            config_sha256=config_sha256,
            code_head=code_head,
        )
    if binding_preview.get("schema_version") == 4:
        from indoria.benchmark.curation_execution_binding import (
            verify_discovery_execution_binding_v4,
        )

        return verify_discovery_execution_binding_v4(
            root,
            discovery_path,
            binding_path,
            attestation_path,
            config_sha256=config_sha256,
            code_head=code_head,
        )
    for path in (discovery_path, binding_path, attestation_path):
        path.relative_to(root)
    source = source_identity(root)
    binding = validate_record(
        json.loads(binding_path.read_text("utf-8")), "discovery_execution_binding"
    )
    attestation = validate_record(
        json.loads(attestation_path.read_text("utf-8")), "discovery_execution_attestation"
    )
    discovery = validate_record(
        json.loads(discovery_path.read_text("utf-8")), "benchmark_discovery"
    )
    budget = json.loads((root / BUDGET_PATH).read_text("utf-8"))
    most_binding, _most_attestation, most_source = verify_most_corpus_binding(
        root,
        root / MOST_BINDING_PATH,
        root / MOST_ATTESTATION_PATH,
        config_sha256=config_sha256,
        code_head=code_head,
        allow_descendant_code=True,
    )
    ibe_corpus, _ibe_attestation = verify_ibe_response_corpus(
        root,
        root / IBE_COMMITMENT_PATH,
        root / IBE_ATTESTATION_PATH,
        budget_state=budget,
        later_campaign_ledger=binding["cumulative_source_ledger"],
    )
    sealed_ibe_requests = {item["request_key"]: item for item in ibe_corpus["requests"]}
    if set(sealed_ibe_requests) != {item.get("request_key") for item in discovery["requests"]}:
        raise DiscoveryContractError("discovery_binding_ibe_request_set_mismatch")
    for request in discovery["requests"]:
        sealed = sealed_ibe_requests[request["request_key"]]
        if (
            request.get("status") != "cache_hit"
            or request.get("response_status") != sealed["response_status"]
            or request.get("response_sha256") != sealed["response_sha256"]
            or request.get("response_size_bytes") != sealed["response_size_bytes"]
            or request.get("request_url") != sealed["request_url"]
            or request.get("request_params") != sealed["request_params"]
        ):
            raise DiscoveryContractError("discovery_binding_ibe_response_lineage_mismatch")
    source_ledger = binding["cumulative_source_ledger"]
    if (
        source["git_dirty"] is not False
        or source["git_head"] != code_head
        or binding["authorized_code_head"] != code_head
        or binding["config_sha256"] != config_sha256
        or binding["original_plan_sha256"] != ORIGINAL_PLAN_SHA256
        or binding["original_plan_commit"] != ORIGINAL_PLAN_COMMIT
        or binding["schema_version"] != 3
        or binding["plan_sha256"] != AMENDED_PLAN_SHA256
        or binding["plan_commit"] != AMENDED_PLAN_COMMIT
        or discovery.get("schema_version") != 3
        or binding["corrected_discovery_artifact"]["sha256"] != sha256_file(discovery_path)[0]
        or binding["predecessor_discovery_binding_sha256"]
        != sha256_file(root / PREDECESSOR_DISCOVERY_BINDING_PATH)[0]
        or binding["predecessor_discovery_attestation_sha256"]
        != sha256_file(root / PREDECESSOR_DISCOVERY_ATTESTATION_PATH)[0]
        or binding["predecessor_discovery_binding_commit"]
        != "cf5ba79d4c80559303885df7cc1e84f21807d880"
        or binding["predecessor_discovery_code_head"] != "26344ffc4e892e759216c430558932f3b06ebf1c"
        or binding["horizons_failure_corpus_path"] != HORIZONS_FAILURE_CORPUS_PATH
        or binding["horizons_failure_corpus_file_sha256"] != HORIZONS_FAILURE_CORPUS_FILE_SHA256
        or binding["horizons_failure_corpus_manifest_sha256"]
        != HORIZONS_FAILURE_CORPUS_MANIFEST_SHA256
        or binding["horizons_failure_corpus_commit"] != HORIZONS_FAILURE_CORPUS_COMMIT
        or binding["horizons_failure_request_count"] != 5
        or binding["predecessor_freeze_sha256"] != discovery["pool_freeze"]["sha256"]
        or discovery["code_head"] != binding["discovery_code_head"]
        or len(discovery["requests"]) != 128
        or any(item.get("status") != "cache_hit" for item in discovery["requests"])
        or attestation["binding_sha256"] != sha256_file(binding_path)[0]
        or attestation["code_head"] != code_head
        or attestation["plan_sha256"] != AMENDED_PLAN_SHA256
        or attestation["binding_path"] != f"reports/evidence/phase03/{binding_path.name}"
        or attestation["remote_ref"] != "refs/heads/main"
        or source_ledger["sbdb_requests"] != budget["logical_requests"]["sbdb"]
        or source_ledger["most_requests"] != budget["logical_requests"]["most"]
        or source_ledger["ibe_requests"] != budget["logical_requests"]["ibe"]
        or source_ledger["horizons_requests"] != budget["logical_requests"]["horizons"]
        or source_ledger["response_bytes"] != budget["response_bytes_charged"]
        or source_ledger["attempts"] != budget["attempts_charged"]
        or source_ledger["active_seconds"] != budget["active_seconds_charged"]
        or source_ledger["archive_products"] != len(budget["archive_product_pairs"])
        or source_ledger["archive_product_bytes"] != budget["archive_product_bytes_charged"]
        or discovery["execution_binding"]["sha256"] != sha256_file(root / MOST_BINDING_PATH)[0]
        or discovery["most_source_corpus"]["sha256"]
        != most_binding["corrected_discovery_artifact"]["sha256"]
        or most_source["source_corpus_manifest_sha256"] != binding["most_corpus_manifest_sha256"]
        or discovery["ibe_source_corpus"]["sha256"] != sha256_file(root / IBE_COMMITMENT_PATH)[0]
        or discovery["ibe_source_corpus"]["sha256"] != binding["ibe_corpus_commitment_sha256"]
        or discovery["ibe_source_corpus_attestation"]["sha256"]
        != binding["ibe_corpus_attestation_sha256"]
        or ibe_corpus["canonical_manifest_sha256"] != binding["ibe_corpus_manifest_sha256"]
    ):
        raise DiscoveryContractError("discovery_execution_binding_verification_failed")
    return binding, attestation
