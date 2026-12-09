"""One-process-per-window worker (invoked by the orchestrator; takes no scientific parameters).

Production fetches go through ``acquisition.http_fetcher`` (frozen IRSA retry/backoff policy). Offline fixture mode
copies local files; ``--offline-fault-plan`` (offline only) injects archive statuses for availability tests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indoria.discovery.acquisition import VIRTUAL_CLOCK_KEY, VirtualClock, fixture_fetcher, http_fetcher, load_fault_plan
from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.window_exec import execute_window

DEFERRED_FAULTS_KEY = "__deferred_pass__"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-id", required=True)
    ap.add_argument("--offline-fixture-root")
    ap.add_argument("--offline-fault-plan")
    ap.add_argument("--offline-hang-seconds", type=float, default=0.0)
    ap.add_argument("--acquisition-pass", choices=("first", "deferred"))
    args = ap.parse_args(argv)
    if (args.offline_fault_plan or args.offline_hang_seconds) and not args.offline_fixture_root:
        raise SystemExit("fault injection is only available in offline fixture mode")
    out = Path(args.out)
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    window = next(w for w in selection["windows"] if w["window_id"] == args.window_id)
    if args.offline_hang_seconds:  # offline test hook for the parent-side worker timeout
        import time

        time.sleep(args.offline_hang_seconds)
    clock = None
    if args.offline_fixture_root:
        plan = load_fault_plan(args.offline_fault_plan) or {}
        deferred_plan = plan.pop(DEFERRED_FAULTS_KEY, None)  # offline test hook: different archive behaviour in the deferred pass
        if args.acquisition_pass == "deferred" and deferred_plan is not None:
            plan = deferred_plan
        if plan.pop(VIRTUAL_CLOCK_KEY, False):  # offline test hook: backoff sleeps and injected request time advance a virtual clock
            clock = VirtualClock()
            fetch = fixture_fetcher(Path(args.offline_fixture_root), faults=plan, sleep=clock.sleep, clock=clock)
        else:
            fetch = fixture_fetcher(Path(args.offline_fixture_root), faults=plan)
    else:
        fetch = http_fetcher()
    execute_window(window, sha256_text(canonical(selection)), out, fetch, acquisition_clock=clock, acquisition_pass=args.acquisition_pass)
    return 0


if __name__ == "__main__":
    sys.exit(main())
