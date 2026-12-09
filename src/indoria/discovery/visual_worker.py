"""One-process-per-window visual generator (post-seal, pre-truth). Takes no scientific parameters."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indoria.discovery.visual import generate_window


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-id", required=True)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    window = next(w for w in selection["windows"] if w["window_id"] == args.window_id)
    generate_window(out, window, make_zip=not args.no_zip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
