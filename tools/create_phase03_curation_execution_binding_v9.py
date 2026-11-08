"""Create the exact post-metadata-parent-correction Phase 03 binding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.benchmark.curation_execution_binding_v6 import (
    ATTEMPT2_LOCAL_PATH,
    BINDING_V9_PATH,
    create_curation_execution_binding_v6,
)
from indoria.provenance.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--curation-attempt-corpus", type=Path, required=True)
args = parser.parse_args()
record = create_curation_execution_binding_v6(
    ROOT,
    curation_attempt_corpus_path=args.curation_attempt_corpus,
)
path = ROOT / BINDING_V9_PATH
print(
    json.dumps(
        {
            "corpus_path": ATTEMPT2_LOCAL_PATH.as_posix(),
            "binding_path": path.relative_to(ROOT).as_posix(),
            "binding_sha256": sha256_file(path)[0],
            "authorized_code_head": record["authorized_code_head"],
            "corpus_sha256": record["curation_attempt_r3_v8_corpus_file_sha256"],
            "cumulative_source_ledger": record["cumulative_source_ledger"],
        },
        sort_keys=True,
    )
)
