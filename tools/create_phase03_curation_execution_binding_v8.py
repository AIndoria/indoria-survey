"""Create the exact post-serialization-fix Phase 03 execution binding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.benchmark.curation_execution_binding import (
    ATTEMPT_CORPUS_LOCAL_PATH,
    BINDING_V8_PATH,
    create_curation_execution_binding_v5,
)
from indoria.provenance.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--curation-attempt-corpus", type=Path, required=True)
args = parser.parse_args()
record = create_curation_execution_binding_v5(
    ROOT,
    curation_attempt_corpus_path=args.curation_attempt_corpus,
)
path = ROOT / BINDING_V8_PATH
print(
    json.dumps(
        {
            "path": ATTEMPT_CORPUS_LOCAL_PATH.as_posix(),
            "binding_path": path.relative_to(ROOT).as_posix(),
            "binding_sha256": sha256_file(path)[0],
            "authorized_code_head": record["authorized_code_head"],
            "attempt_corpus_sha256": record["curation_attempt_corpus_file_sha256"],
            "cumulative_source_ledger": record["cumulative_source_ledger"],
        },
        sort_keys=True,
    )
)
