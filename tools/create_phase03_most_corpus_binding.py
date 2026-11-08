"""Create the successor binding after the corrected parser code is committed."""

from __future__ import annotations

import json
from pathlib import Path

from indoria.benchmark.corpus_binding import create_most_corpus_binding

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    record = create_most_corpus_binding(root)
    print(
        json.dumps(
            {
                "path": "data/derived/phase03-object-aware-v1/discovery/most-corpus-execution-binding.json",
                "sha256": record["record_id"].removeprefix("sha256:"),
                "authorized_code_head": record["authorized_code_head"],
                "corrected_discovery_sha256": record["corrected_discovery_artifact"]["sha256"],
            },
            sort_keys=True,
        )
    )
