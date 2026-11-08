from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.benchmark.curation_execution_binding import (
    BINDING_PATH,
    create_curation_execution_binding,
)
from indoria.provenance.hashing import sha256_file

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--source-execution-corpus", type=Path, required=True)
args = parser.parse_args()
record = create_curation_execution_binding(
    root,
    source_execution_corpus_path=args.source_execution_corpus,
)
path = root / BINDING_PATH
print(
    json.dumps(
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path)[0],
            "authorized_code_head": record["authorized_code_head"],
            "source_corpus_sha256": record["source_execution_corpus_file_sha256"],
            "cumulative_source_ledger": record["cumulative_source_ledger"],
        },
        sort_keys=True,
    )
)
