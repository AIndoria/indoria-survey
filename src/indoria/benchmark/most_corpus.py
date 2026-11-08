"""Offline, hash-verified reparsing of the sealed MOST response corpus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from indoria.benchmark.discovery import DiscoveryContractError, parse_most_response
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

EXPECTED_COMMITMENT_SHA256 = "39459c9d931151e8506e5e1366cc794bda5b084a21e1f873039c2dd35a976170"
EXPECTED_CANONICAL_MANIFEST_SHA256 = (
    "e356f3cf3f88634dfca799b4269bc46b77d6644fd7b420606574d7e7d52b62af"
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _load_corpus(root: Path, commitment_path: Path) -> tuple[dict, dict]:
    root = root.resolve()
    path = commitment_path if commitment_path.is_absolute() else root / commitment_path
    path = path.resolve(strict=True)
    # The committed compact corpus record lives in the private planning repo;
    # its exact pinned digest is the authority, so no sibling checkout path is
    # recorded in generated code-side artifacts.
    if sha256_file(path)[0] != EXPECTED_COMMITMENT_SHA256:
        raise DiscoveryContractError("most_corpus_commitment_hash_mismatch")
    envelope = json.loads(path.read_text("utf-8"))
    manifest = envelope["manifest"]
    digest = hashlib.sha256(_canonical(manifest)).hexdigest()
    if (
        envelope.get("canonical_manifest_sha256") != digest
        or digest != EXPECTED_CANONICAL_MANIFEST_SHA256
        or len(manifest.get("requests", [])) != 128
        or manifest.get("pool_freeze_sha256")
        != "a9b896e30f5a292ae7c0e603955eac1703e2675b8f7e9199f8a2de922ab21ba1"
        or manifest.get("execution_binding_sha256")
        != "6eee6c1b1482009e73c7a961055c17438f2a8499ecd6690b0718e9476371e403"
    ):
        raise DiscoveryContractError("most_corpus_manifest_identity_invalid")
    historical_path = (
        root / "data/derived/phase03-object-aware-v1/discovery/benchmark-discovery.json"
    )
    if sha256_file(historical_path)[0] != manifest.get("historical_discovery_sha256"):
        raise DiscoveryContractError("most_historical_discovery_hash_mismatch")
    historical = json.loads(historical_path.read_text("utf-8"))
    if len(historical.get("requests", [])) != 128:
        raise DiscoveryContractError("most_historical_request_count_mismatch")
    if [item.get("ordinal") for item in manifest["requests"]] != list(range(1, 129)):
        raise DiscoveryContractError("most_corpus_ordinals_not_canonical")
    if [item.get("logical_request_index") for item in historical["requests"]] != list(
        range(1, 129)
    ):
        raise DiscoveryContractError("most_historical_ordinals_not_canonical")
    return envelope, historical


def build_corrected_most_artifact(root: Path, commitment_path: Path) -> dict:
    """Reparse all retained 200 bodies once and return deterministic results."""
    root = root.resolve()
    envelope, historical = _load_corpus(root, commitment_path)
    manifest = envelope["manifest"]
    corrected = []
    status_counts = {"complete_nonempty": 0, "complete_empty": 0, "unavailable_ambiguous_400": 0}
    parsed_rows = 0
    for entry, old in zip(manifest["requests"], historical["requests"], strict=True):
        if entry["ordinal"] != old["logical_request_index"]:
            raise DiscoveryContractError("most_corpus_request_ordinal_mismatch")
        request_digest = hashlib.sha256(_canonical(old)).hexdigest()
        if request_digest != entry["request_evidence_canonical_sha256"]:
            raise DiscoveryContractError("most_corpus_request_evidence_mismatch")
        params = dict(old["request_params"])
        attempt_count = len(old.get("attempts", []))
        body_artifact = old["attempts"][0]["artifact"]
        if (
            entry["object_number"] != int(params.get("obj_name", "0"))
            or entry["parameters"] != old["request_params"]
            or entry["request_key"] != old["request_key"]
            or entry["request_url"] != old["request_url"]
            or entry["http_status"] != old["response_status"]
            or entry["attempt_count"] != attempt_count
            or entry["response_sha256"] != body_artifact["sha256"]
            or entry["response_size_bytes"] != body_artifact["size_bytes"]
        ):
            raise DiscoveryContractError("most_corpus_request_identity_mismatch")
        status = entry["http_status"]
        body_path = (root / body_artifact["path"]).resolve(strict=True)
        body_path.relative_to(root)
        body_sha, body_size = sha256_file(body_path)
        if body_sha != entry["response_sha256"] or body_size != entry["response_size_bytes"]:
            raise DiscoveryContractError("most_corpus_body_integrity_mismatch")
        if status == 400:
            if entry["object_number"] != 2015:
                raise DiscoveryContractError("unexpected_most_http_400_identity")
            item = {
                "ordinal": entry["ordinal"],
                "object_number": 2015,
                "pool_rank": entry["pool_rank"],
                "date_block": entry["date_block"],
                "request_sha256": request_digest,
                "http_status": 400,
                "response_sha256": body_sha,
                "response_size_bytes": body_size,
                "status": "unavailable_ambiguous_400",
                "rows": None,
                "column_metadata": None,
            }
            status_counts["unavailable_ambiguous_400"] += 1
        elif status == 200:
            parsed = parse_most_response(body_path.read_bytes(), max_rows=100000)
            if parsed["status"] == "metadata_table_advertised":
                raise DiscoveryContractError("most_corpus_requires_unapproved_auxiliary_fetch")
            rows = parsed["rows"]
            item = {
                "ordinal": entry["ordinal"],
                "object_number": entry["object_number"],
                "pool_rank": entry["pool_rank"],
                "date_block": entry["date_block"],
                "request_sha256": request_digest,
                "http_status": 200,
                "response_sha256": body_sha,
                "response_size_bytes": body_size,
                "status": parsed["status"],
                "rows": rows,
                "column_metadata": parsed.get("column_metadata"),
            }
            status_counts[parsed["status"]] += 1
            parsed_rows += len(rows)
        else:
            raise DiscoveryContractError("unexpected_most_corpus_http_status")
        corrected.append(item)
    if (
        status_counts
        != {
            "complete_nonempty": 103,
            "complete_empty": 23,
            "unavailable_ambiguous_400": 2,
        }
        or parsed_rows != 7254
    ):
        raise DiscoveryContractError("most_corpus_corrected_counts_unexpected")
    return {
        "schema_name": "phase03_corrected_most_discovery",
        "schema_version": 1,
        "campaign_id": "phase03-object-aware-v1",
        "source_corpus_file_sha256": EXPECTED_COMMITMENT_SHA256,
        "source_corpus_manifest_sha256": EXPECTED_CANONICAL_MANIFEST_SHA256,
        "historical_discovery_sha256": manifest["historical_discovery_sha256"],
        "historical_discovery_modified": False,
        "pool_freeze_sha256": manifest["pool_freeze_sha256"],
        "execution_binding_sha256": manifest["execution_binding_sha256"],
        "pool_scientific_sha256": manifest["pool_scientific_sha256"],
        "requests_repeated": 0,
        "http_200_count": 126,
        "http_400_unavailable_count": 2,
        "parse_status_counts": status_counts,
        "parsed_row_count": parsed_rows,
        "requests": corrected,
    }


def reparse_most_corpus(root: Path, commitment_path: Path, output_path: Path) -> dict:
    """Deterministically generate, double-check, and immutably publish the parse."""
    root = root.resolve()
    first = build_corrected_most_artifact(root, commitment_path)
    second = build_corrected_most_artifact(root, commitment_path)
    first_bytes = _canonical(first) + b"\n"
    if first_bytes != _canonical(second) + b"\n":
        raise DiscoveryContractError("most_corpus_reparse_not_deterministic")
    destination = output_path if output_path.is_absolute() else root / output_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != first_bytes:
            raise DiscoveryContractError("most_corrected_artifact_immutable_conflict")
    else:
        atomic_json(destination, first)
    digest, size = sha256_file(destination)
    return {
        "path": destination.relative_to(root).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        **first,
    }
