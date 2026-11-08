"""Verify the sealed IBE responses used for an offline Phase 03 reparse."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from indoria.benchmark.discovery import DiscoveryContractError
from indoria.provenance.hashing import sha256_file

COMMITMENT_SHA256 = "8b28627229b7e7a73789a82860efd9abc73a6416404f787bbb2a5e5a6e8240b6"
MANIFEST_SHA256 = "afd3cfca447feacc39f46bdfd87dd98f02dbec70ac961bf04c662f6cc364a3fb"
COMMITMENT_PLAN_COMMIT = "e9d701a8334f4754362a1fceb4e19267416a4cfe"
ATTESTATION_SHA256 = "689df8bee5a00122ef2bd10cae5515f47e0093386566caab157cd828fa549c79"
ATTESTATION_PLAN_COMMIT = "d6e6fe436fe3a8d2ebe11867c9ccb3f0ffe4ccc6"
FAILED_DISCOVERY_SHA256 = "8282f80704099217665098c0ac320d6e1b2a871268d3406b632279d9b2bb6f5b"
PREVIOUS_CODE_HEAD = "ef22ea1ca93b1f47bd1add07f41924e07b1c352c"
CURRENT_PLAN_SHA256 = "0b3dca123a21634e75553e3fe9463451a7e00bd8e5125bcb2d182c4c83a5f8a2"
CURRENT_PLAN_COMMIT = "fae11ff91bf3622e02ab004cb7975fc512ba7bc9"
COMMITMENT_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/ibe-response-corpus-commitment.json"
)
ATTESTATION_PATH = Path(
    "data/derived/phase03-object-aware-v1/discovery/ibe-response-corpus-attestation.json"
)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _within(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise DiscoveryContractError("ibe_corpus_path_invalid")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise DiscoveryContractError("ibe_corpus_symlink_rejected")
    resolved = current.resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _validate_campaign_budget(
    budget_state: dict,
    *,
    later_campaign_ledger: dict | None,
) -> None:
    """Validate the IBE snapshot's campaign prefix or a sealed later suffix.

    The IBE corpus was sealed before the later Horizons and archive activity.
    That suffix is acceptable only when its separately sealed source-execution
    corpus is supplied by the caller. The discovery-binding verifier checks
    every request/product identity and the complete ledger against that corpus.
    """
    baseline_requests = {"sbdb": 2, "most": 128, "most_table": 0, "ibe": 128}
    logical = budget_state.get("logical_requests")
    if not isinstance(logical, dict) or any(
        logical.get(service) != count for service, count in baseline_requests.items()
    ):
        raise DiscoveryContractError("ibe_corpus_campaign_budget_mismatch")

    if later_campaign_ledger is None:
        valid = (
            logical.get("horizons") == 0
            and budget_state.get("attempts_charged") == 258
            and budget_state.get("response_bytes_charged") == 12295879
            and budget_state.get("active_seconds_charged", 0) >= 3382.0567272200715
            and budget_state.get("archive_product_bytes_charged") == 0
        )
    else:
        later_horizons = later_campaign_ledger.get("horizons_requests")
        expected_logical = {
            **baseline_requests,
            "horizons": later_horizons,
        }
        valid = (
            type(later_horizons) is int
            and later_horizons > 0
            and logical == expected_logical
            and later_campaign_ledger.get("sbdb_requests") == 2
            and later_campaign_ledger.get("most_requests") == 128
            and later_campaign_ledger.get("most_table_requests") == 0
            and later_campaign_ledger.get("ibe_requests") == 128
            and later_campaign_ledger.get("total_logical_requests")
            == sum(expected_logical.values())
            and later_campaign_ledger.get("attempts") == 258 + later_horizons
            and later_campaign_ledger.get("response_bytes", 0) >= 12295879
            and later_campaign_ledger.get("active_seconds", 0) >= 3382.0567272200715
            and budget_state.get("attempts_charged") == later_campaign_ledger.get("attempts")
            and budget_state.get("response_bytes_charged")
            == later_campaign_ledger.get("response_bytes")
            and budget_state.get("active_seconds_charged")
            == later_campaign_ledger.get("active_seconds")
            and budget_state.get("archive_product_bytes_charged")
            == later_campaign_ledger.get("archive_product_bytes")
            and type(later_campaign_ledger.get("archive_products")) is int
            and later_campaign_ledger.get("archive_products") >= 0
            and type(later_campaign_ledger.get("archive_product_bytes")) is int
            and later_campaign_ledger.get("archive_product_bytes") >= 0
        )
    if not valid:
        raise DiscoveryContractError("ibe_corpus_campaign_budget_mismatch")


def verify_ibe_response_corpus(
    root: Path,
    commitment_path: Path,
    attestation_path: Path,
    *,
    budget_state: dict,
    later_campaign_ledger: dict | None = None,
) -> tuple[dict, dict]:
    """Verify every response body and bind the sealed evidence to campaign state."""
    root = root.resolve()
    commitment_path = commitment_path.resolve(strict=True)
    attestation_path = attestation_path.resolve(strict=True)
    commitment_path.relative_to(root)
    attestation_path.relative_to(root)
    if sha256_file(commitment_path)[0] != COMMITMENT_SHA256:
        raise DiscoveryContractError("ibe_corpus_commitment_digest_mismatch")
    if sha256_file(attestation_path)[0] != ATTESTATION_SHA256:
        raise DiscoveryContractError("ibe_corpus_attestation_digest_mismatch")
    corpus = json.loads(commitment_path.read_text("utf-8"))
    attestation = json.loads(attestation_path.read_text("utf-8"))
    manifest = dict(corpus)
    manifest_digest = manifest.pop("canonical_manifest_sha256", None)
    if (
        manifest_digest != MANIFEST_SHA256
        or _canonical_sha256(manifest) != MANIFEST_SHA256
        or corpus.get("schema_name") != "phase03_ibe_response_corpus_commitment"
        or corpus.get("schema_version") != 1
        or corpus.get("status") != "sealed_before_parser_correction"
        or corpus.get("campaign_id") != "phase03-object-aware-v1"
        or corpus.get("code_head") != PREVIOUS_CODE_HEAD
        or corpus.get("plan_sha256") != CURRENT_PLAN_SHA256
        or corpus.get("plan_commit") != CURRENT_PLAN_COMMIT
        or corpus.get("request_count") != 128
        or corpus.get("attempt_count") != 128
        or corpus.get("status_counts") != {"http_200": 128}
        or corpus.get("response_body_bytes") != 32302
        or corpus.get("no_horizons_or_archive_requests") is not True
        or corpus.get("no_proposals_accepted_from_failed_parser_run") is not True
        or corpus.get("failure_discovery_artifact", {}).get("sha256") != FAILED_DISCOVERY_SHA256
    ):
        raise DiscoveryContractError("ibe_corpus_commitment_identity_invalid")
    attestation_body = dict(attestation)
    attestation_digest = attestation_body.pop("attestation_sha256", None)
    if (
        attestation_digest != _canonical_sha256(attestation_body)
        or attestation.get("schema_name") != "phase03_source_corpus_push_attestation"
        or attestation.get("schema_version") != 1
        or attestation.get("status") != "verified_pushed"
        or attestation.get("planning_path")
        != "reports/evidence/phase03/ibe-response-corpus-commitment.json"
        or attestation.get("planning_file_sha256") != COMMITMENT_SHA256
        or attestation.get("canonical_manifest_sha256") != MANIFEST_SHA256
        or attestation.get("planning_commit") != COMMITMENT_PLAN_COMMIT
        or attestation.get("remote_ref") != "refs/heads/main"
        or attestation.get("remote_head") != COMMITMENT_PLAN_COMMIT
        or attestation.get("repository_private") is not True
        or attestation.get("commit_precedes_parser_correction") is not True
    ):
        raise DiscoveryContractError("ibe_corpus_push_attestation_invalid")
    failure_path = _within(root, corpus["failure_discovery_artifact"]["path"])
    if sha256_file(failure_path) != (
        corpus["failure_discovery_artifact"]["sha256"],
        corpus["failure_discovery_artifact"]["size_bytes"],
    ):
        raise DiscoveryContractError("ibe_corpus_failure_artifact_mismatch")
    requests = corpus.get("requests")
    if not isinstance(requests, list) or len(requests) != 128:
        raise DiscoveryContractError("ibe_corpus_request_inventory_invalid")
    seen = set()
    response_bytes = 0
    for item in requests:
        if (
            not isinstance(item, dict)
            or item.get("service") != "ibe"
            or item.get("status") != "success"
            or item.get("response_status") != 200
            or type(item.get("logical_request_index")) is not int
            or not 1 <= item["logical_request_index"] <= 128
            or item["logical_request_index"] in seen
            or not isinstance(item.get("request_key"), str)
            or len(item["request_key"]) != 64
            or not isinstance(item.get("attempts"), list)
            or len(item["attempts"]) != 1
        ):
            raise DiscoveryContractError("ibe_corpus_request_record_invalid")
        seen.add(item["logical_request_index"])
        attempts = item["attempts"]
        artifact = attempts[0].get("artifact")
        if (
            not isinstance(artifact, dict)
            or artifact.get("sha256") != item.get("response_sha256")
            or artifact.get("size_bytes") != item.get("response_size_bytes")
        ):
            raise DiscoveryContractError("ibe_corpus_response_artifact_mismatch")
        body_path = _within(root, artifact["path"])
        if sha256_file(body_path) != (artifact["sha256"], artifact["size_bytes"]):
            raise DiscoveryContractError("ibe_corpus_response_body_integrity_error")
        response_bytes += artifact["size_bytes"]
    if response_bytes != 32302 or len(seen) != 128:
        raise DiscoveryContractError("ibe_corpus_response_totals_mismatch")
    _validate_campaign_budget(
        budget_state,
        later_campaign_ledger=later_campaign_ledger,
    )
    return corpus, attestation
