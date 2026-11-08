from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.benchmark.discovery_binding import (
    DISCOVERY_BINDING_PATH,
    create_discovery_execution_binding,
)
from indoria.provenance.hashing import sha256_file

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--horizons-failure-corpus", type=Path, required=True)
args = parser.parse_args()
record = create_discovery_execution_binding(
    root, horizons_failure_corpus_path=args.horizons_failure_corpus
)
path = root / DISCOVERY_BINDING_PATH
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
