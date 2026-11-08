"""Create the successor binding for the sealed Phase 03 r5 attempt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.benchmark.curation_execution_binding_v8 import (
    BINDING_V11_PATH,
    create_curation_execution_binding_v8,
)
from indoria.provenance.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curation-attempt-corpus", type=Path, required=True)
    args = parser.parse_args()
    record = create_curation_execution_binding_v8(
        ROOT,
        curation_attempt_corpus_path=args.curation_attempt_corpus,
    )
    path = ROOT / BINDING_V11_PATH
    print(
        json.dumps(
            {
                "binding_path": path.relative_to(ROOT).as_posix(),
                "binding_sha256": sha256_file(path)[0],
                "authorized_code_head": record["authorized_code_head"],
                "curation_attempt_r5_v10_corpus_file_sha256": record[
                    "curation_attempt_r5_v10_corpus_file_sha256"
                ],
                "cumulative_source_ledger": record["cumulative_source_ledger"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
