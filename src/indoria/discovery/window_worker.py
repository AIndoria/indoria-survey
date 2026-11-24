"""One-process-per-window worker (invoked by the orchestrator; takes no scientific parameters)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indoria.discovery.acquisition import fixture_fetch, http_fetch
from indoria.discovery.window_exec import execute_window
from indoria.discovery.records import canonical, sha256_text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-id", required=True)
    ap.add_argument("--offline-fixture-root")
    args = ap.parse_args(argv)
    out = Path(args.out)
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    window = next(w for w in selection["windows"] if w["window_id"] == args.window_id)
    fetch = fixture_fetch(Path(args.offline_fixture_root)) if args.offline_fixture_root else http_fetch
    execute_window(window, sha256_text(canonical(selection)), out, fetch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
