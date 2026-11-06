#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 WORKSPACE BUNDLE_JSON OUTPUT_DIR TIMEOUT_SECONDS" >&2
  exit 2
fi

workspace="$1"
bundle="$2"
output="$3"
timeout_seconds="$4"

if ! command -v bwrap >/dev/null 2>&1; then
  echo "bubblewrap is required for Phase 03 blind execution" >&2
  exit 2
fi
if [[ ! -x "$workspace/.venv/bin/indoria" ]]; then
  echo "workspace .venv is not installed" >&2
  exit 2
fi

exec "$workspace/.venv/bin/indoria" \
  --workspace "$workspace" \
  benchmark run \
  --bundle "$bundle" \
  --output "$output" \
  --timeout "$timeout_seconds"
