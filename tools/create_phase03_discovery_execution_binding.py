from __future__ import annotations

import json
from pathlib import Path

from indoria.benchmark.discovery_binding import create_discovery_execution_binding
from indoria.provenance.hashing import sha256_file

root = Path(__file__).resolve().parents[1]
record = create_discovery_execution_binding(root)
path = root / "data/derived/phase03-object-aware-v1/discovery/discovery-execution-binding.json"
print(
    json.dumps(
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path)[0],
            "authorized_code_head": record["authorized_code_head"],
            "discovery_artifact_sha256": record["corrected_discovery_artifact"]["sha256"],
            "ledger": record["cumulative_source_ledger"],
        },
        sort_keys=True,
    )
)
