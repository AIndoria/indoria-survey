"""Reparse the already-sealed Phase 03 MOST corpus without network access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indoria.benchmark.most_corpus import reparse_most_corpus


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--commitment", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/derived/phase03-object-aware-v1/discovery/corrected-most-parsed-discovery.json"
        ),
    )
    args = parser.parse_args()
    result = reparse_most_corpus(args.root, args.commitment, args.output)
    print(
        json.dumps(
            {
                "path": result["path"],
                "sha256": result["sha256"],
                "size_bytes": result["size_bytes"],
                "http_200_count": result["http_200_count"],
                "http_400_unavailable_count": result["http_400_unavailable_count"],
                "parse_status_counts": result["parse_status_counts"],
                "parsed_row_count": result["parsed_row_count"],
                "requests_repeated": result["requests_repeated"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
