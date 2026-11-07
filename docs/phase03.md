# Phase 03 known-object benchmark

Phase 03 evaluates the accepted classical Phase 02 detector and linker against a
frozen set of public ZTF fields containing numbered asteroids. The catalog is
not a completeness oracle. An unmatched tracklet is unresolved, never a
discovery or a measured false positive. No known-object position, identity,
ephemeris, or benchmark stratum enters image preparation, extraction,
stationary-source suppression, candidate formation, or linking.

## Data and freeze order

The curator imports the explicitly named retained Phase 02 metadata census,
acquires bounded public ZTF calibrated science and matching-mask products, and
uses SkyBoT only to enumerate numbered asteroid identities. Horizons resolves
topocentric ICRF predictions from the exact I41 observer at the selected
exposure times. Before any archive or truth request, the curator requires a
locally saved MPC Observatory Codes API JSON response at
`data/reference/mpc-observatory-codes.json` and its evidence sidecar at
`data/reference/mpc-observatory-codes.evidence.json`. The bounded source lookup
uses the MPC-documented single-code API request and retains its method, body,
source documentation URI, response URL/status/headers, retrieval time, SHA-256
and byte count. It validates the I41 record; derives WGS84 coordinates from
the published longitude and `rho` constants; and compares those coordinates
with Horizons' exact site echo and recorded tolerances. Missing evidence blocks
curation. The response snapshot and sidecar are ignored local evidence, not
committed source files. Curated
identity/ephemeris records stay under the ignored
`runs/phase03/vault/` tree. No external ephemerides or FITS products are checked
into the code repository.

Truth requests are cached by the exact allowlisted endpoint and ordered query
parameters. The cache sidecar binds that request key to the response path and
content hash. Horizons `TLIST` values quote each UTC calendar instant
individually. An interrupted attempt with missing request logs carries a
conservative request and elapsed-time upper bound into the next curation run;
its inventory keeps the measured minimum and the reason for the bound.

The input freeze records the candidate inventory and sanitized bundles. Commit
that input freeze in the private planning repository before running any blind
case. Execute cases in frozen neutral-ID order. The bubblewrap runner gives the
candidate process only the read-only sanitized input bundle, read-only code and
runtime, an empty home, no network, and a separate writable output mount. It
does not mount the planning repository or truth vault. Commit the durable
candidate-output freeze to the private planning repository before running the
scorer. The coordinator must verify that remote planning ref and committed file
bytes, then provide a coordinator-verified commitment attestation binding the
planning commit/ref/path to the exact output-freeze digest. Scoring rejects a
missing or mismatched attestation. The attestation contains no private URL and
is retained as a local artifact for offline replay. Do not reveal truth between
cases.

## Commands

Run all commands from a clean committed code checkout. Replace each path with an
explicit path within the workspace.

```sh
uv run --locked indoria --workspace . benchmark curate \
  --config configs/phase03/benchmark.toml \
  --census runs/phase02/acquisition/amended-census.json \
  --budget-carryover runs/phase03/attempts/interrupted-third-pass-budget-carryover.json
uv run --locked indoria --workspace . benchmark run-all \
  --input-freeze runs/phase03/vault/freeze.json \
  --output runs/phase03/blind-results
uv run --locked indoria --workspace . benchmark freeze-outputs \
  --input-freeze runs/phase03/vault/freeze.json \
  --outputs runs/phase03/blind-results \
  --output runs/phase03/candidate-output-freeze.json
uv run --locked indoria --workspace . benchmark score \
  --input-freeze runs/phase03/vault/freeze.json \
  --output-freeze runs/phase03/candidate-output-freeze.json \
  --commitment-attestation runs/phase03/commitments/coordinator-verified.json \
  --truth .
uv run --locked indoria --workspace . benchmark replay \
  --manifest runs/phase03/candidate-output-freeze.json --offline
uv run --locked indoria --workspace . benchmark replay \
  --manifest runs/phase03/scores/SCORE_RECORD_ID.json --offline
```

For one bundle use `tools/run_phase03_blind.sh WORKSPACE BUNDLE_JSON OUTPUT_DIR
TIMEOUT_SECONDS`; the script requires bubblewrap and delegates to the sandboxed
CLI. A case may not be run directly without the sandbox.

## Interpretation

The scorer matches detections one-to-one per exposure, then assigns emitted
tracklets globally one-to-one to truth cases within a window. Tracklet recovery
requires four distinct members, at least 80% purity, and a 20-minute matched
span. Competing truth edges remain in the score record; ambiguous recovery is
excluded from strict recovery and retained in the upper-bound diagnostic.
Truth-velocity references are generalized least-squares fits at the exact
matched detection times and the emitted tracklet tangent origin. Curvature of
the Horizons path is reported separately from astrometric residuals.

All frozen cases remain in the denominator, including acquisition, truth,
execution, and resource failures. Report selected-object recovery separately
from field-wide completeness. Predicted visual magnitude is not a calibrated
ZTF flux or signal-to-noise measurement. Real unmatched outputs remain
unclassified because the selected truth list is incomplete.
