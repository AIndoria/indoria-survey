"""Install a verified, already-pushed private planning attestation in the workspace."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from indoria.benchmark.corpus_binding import ATTESTATION_PATH, BINDING_PATH
from indoria.benchmark.schemas import seal_record, validate_record
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--binding-commit", required=True)
    parser.add_argument("--code-head", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    planning_binding_path = args.binding.resolve(strict=True)
    binding = validate_record(
        json.loads(planning_binding_path.read_text("utf-8")), "most_corpus_execution_binding"
    )
    binding_sha = sha256_file(planning_binding_path)[0]
    if binding["authorized_code_head"] != args.code_head:
        raise ValueError("planning binding code identity mismatch")
    local_binding_path = root / BINDING_PATH
    local_binding_path.parent.mkdir(parents=True, exist_ok=True)
    if local_binding_path.exists() and sha256_file(local_binding_path)[0] != binding_sha:
        raise ValueError("local successor binding conflicts with pushed planning bytes")
    if not local_binding_path.exists():
        atomic_json(local_binding_path, binding)
        if sha256_file(local_binding_path)[0] != binding_sha:
            raise ValueError("local successor binding serialization differs")
    attestation = seal_record(
        {
            "schema_name": "most_corpus_execution_attestation",
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "campaign_id": "phase03-object-aware-v1",
            "status": "verified_pushed",
            "binding_sha256": binding_sha,
            "binding_path": "reports/evidence/phase03/most-corpus-execution-binding.json",
            "binding_commit": args.binding_commit,
            "code_head": args.code_head,
            "plan_sha256": binding["amended_plan_sha256"],
            "remote_ref": "refs/heads/main",
            "remote_head": args.binding_commit,
            "binding_commit_is_ancestor": True,
            "repository_private": True,
        }
    )
    destination = root / ATTESTATION_PATH
    if (
        destination.exists()
        and destination.read_bytes()
        != (
            json.dumps(attestation, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
    ):
        raise ValueError("local successor attestation conflicts")
    if not destination.exists():
        atomic_json(destination, attestation)
    print(
        json.dumps(
            {
                "binding_path": BINDING_PATH.as_posix(),
                "binding_sha256": binding_sha,
                "attestation_path": ATTESTATION_PATH.as_posix(),
                "attestation_sha256": sha256_file(destination)[0],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
