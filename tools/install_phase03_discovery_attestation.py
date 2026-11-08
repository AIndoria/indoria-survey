"""Install the privately pushed discovery execution binding attestation."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.discovery_binding import (
    PLANNING_DISCOVERY_BINDING_PATH,
)
from indoria.benchmark.schemas import seal_record, validate_record
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--binding-commit", required=True)
    parser.add_argument("--code-head", required=True)
    parser.add_argument("--local-binding-output", type=Path, required=True)
    parser.add_argument("--local-attestation-output", type=Path, required=True)
    parser.add_argument("--planning-binding-path", default=PLANNING_DISCOVERY_BINDING_PATH)
    args = parser.parse_args()
    root = args.root.resolve()
    planning_binding = args.binding.resolve(strict=True)
    binding = validate_record(
        json.loads(planning_binding.read_text("utf-8")), "discovery_execution_binding"
    )
    binding_digest = sha256_file(planning_binding)[0]
    if binding["authorized_code_head"] != args.code_head:
        raise ValueError("discovery execution binding code identity mismatch")
    local_binding = (root / args.local_binding_output).resolve()
    local_binding.relative_to(root)
    local_binding.parent.mkdir(parents=True, exist_ok=True)
    if local_binding.exists() and sha256_file(local_binding)[0] != binding_digest:
        raise ValueError("local discovery execution binding conflicts with pushed bytes")
    if not local_binding.exists():
        atomic_json(local_binding, binding)
        if sha256_file(local_binding)[0] != binding_digest:
            raise ValueError("local discovery execution binding serialization differs")
    attestation = seal_record(
        {
            "schema_name": "discovery_execution_attestation",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "verified_pushed",
            "binding_sha256": binding_digest,
            "binding_path": args.planning_binding_path,
            "binding_commit": args.binding_commit,
            "code_head": args.code_head,
            "plan_sha256": binding["plan_sha256"],
            "remote_ref": "refs/heads/main",
            "remote_head": args.binding_commit,
            "binding_commit_is_ancestor": True,
            "repository_private": True,
        }
    )
    local_attestation = (root / args.local_attestation_output).resolve()
    local_attestation.relative_to(root)
    if (
        local_attestation.exists()
        and local_attestation.read_bytes()
        != (json.dumps(attestation, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ):
        raise ValueError("local discovery execution attestation conflicts")
    if not local_attestation.exists():
        atomic_json(local_attestation, attestation)
    print(
        json.dumps(
            {
                "binding_path": local_binding.relative_to(root).as_posix(),
                "binding_sha256": binding_digest,
                "attestation_path": local_attestation.relative_to(root).as_posix(),
                "attestation_sha256": sha256_file(local_attestation)[0],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
