# Phase 03 known-object benchmark

Phase 03 evaluates the accepted classical Phase 02 detector and linker against a
frozen set of public ZTF fields containing numbered asteroids. The catalog is
not a completeness oracle. An unmatched tracklet is unresolved, never a
discovery or a measured false positive. No known-object position, identity,
ephemeris, or benchmark stratum enters image preparation, extraction,
stationary-source suppression, candidate formation, or linking.

## Known issue: unmatched-tracklet metric

`unmatched_tracklets` / `unmatched_tracklets_by_window` from `src/indoria/benchmark/score.py` is defective: a loop
variable left over from an earlier loop means only the last window (in sorted order) can receive a count, and all other
windows report zero. Do not use it, including the recorded zero in the governed Phase-03 score, as a baseline. The code
and evidence are deliberately left unchanged so the historical run stays reproducible. Details: planning repository,
`records/KNOWN-ISSUE-PHASE-03-UNMATCHED-TRACKLET-METRIC.md`.

## Object-aware campaign

The authorized curation mode is `object_aware_v1` under plan digest
`754439cb5fb184223b6f46d81883c63f0e591d8d7ed0d22840951d3765436869`.
It freezes a bounded numbered-asteroid sample from JPL SBDB, then proposes
existing ZTF exposures through IRSA MOST and verifies exact science-product
identities against IRSA IBE. MOST coordinates are proposals only; the scorer's
only ephemeris source remains Horizons at the verified Palomar I41 observer.
No new SkyBoT requests are made. The sample is intentionally stratified and
observable-object biased; it does not estimate survey-wide completeness.

Run from a clean, pushed code revision. The pool step makes only the two fixed
SBDB requests. Before starting discovery, publish the resulting compact pool
freeze hash in the private planning repository and write the verified
`phase03_commitment` record to the ignored campaign directory. Discovery
refuses to proceed without that pushed commitment.

```sh
uv run --locked indoria --workspace . benchmark pool \
  --config configs/phase03/object-aware.toml
uv run --locked indoria --workspace . benchmark discover \
  --config configs/phase03/object-aware.toml \
  --pool-freeze data/derived/phase03-object-aware-v1/pool/object-pool-freeze.json \
  --pool-commitment data/derived/phase03-object-aware-v1/object-pool-commitment.json
uv run --locked indoria --workspace . benchmark curate \
  --config configs/phase03/object-aware.toml \
  --discovery data/derived/phase03-object-aware-v1/discovery/benchmark-discovery.json
```

Discovery and curation share the persisted request, byte, deadline and product
budgets under `data/derived/phase03-object-aware-v1/`. A restart reuses exact
responses and conservatively charges interrupted work. It cannot reset the
caps or refresh a frozen source response. If the minimum inventory gate fails,
retain the full attempted inventory and report the availability blocker; do
not export or run an underfilled real benchmark.

The reviewed single IBE continuation is limited to physical-group queue indices
128–383. After the implementation commit is clean, create
`ibe-tranche2-execution-binding.json`, copy that exact file to the private
planning repository at `reports/evidence/phase03/`, and push/verify its remote
bytes before using `attest-ibe-tranche2`. Then run only the dedicated command
below; it does not issue new SBDB/MOST requests, revisit indices 0–127, or
continue at index 384. It writes a new cumulative discovery record and leaves
the earlier r6 inventory immutable.

```sh
uv run --locked indoria --workspace . benchmark bind-ibe-tranche2
uv run --locked indoria --workspace . benchmark attest-ibe-tranche2 \
  --planning-binding /path/to/indoria-survey-plans/reports/evidence/phase03/ibe-tranche2-execution-binding.json \
  --binding-commit PLANNING_COMMIT_SHA
uv run --locked indoria --workspace . benchmark discover-ibe-tranche2
uv run --locked indoria --workspace . benchmark curate \
  --config configs/phase03/object-aware.toml \
  --discovery data/derived/phase03-object-aware-v1/discovery/benchmark-discovery-ibe-tranche2.json \
  --discovery-execution-binding data/derived/phase03-object-aware-v1/ibe-tranche2-execution-binding.json \
  --discovery-execution-attestation data/derived/phase03-object-aware-v1/ibe-tranche2-execution-attestation.json \
  --output runs/phase03/object-aware-v1/inventory-ibe-tranche2.json
```

The resulting inventory identifies tranche-1 and tranche-2 provenance and
parents the immutable r6 artifact. The 384-query ceiling is campaign-wide; the
other resource caps and the existing case-diversity minimums are unchanged.

The curate command writes a private inventory and, only if all minimums pass,
sanitized blind bundles plus Freeze B. Publish the Freeze B commitment to the
private planning repository and verify the exact remote bytes before exporting
or running any case. Run all frozen cases in neutral-ID order using the
existing bubblewrap `run-all` workflow. Commit and verify Freeze C before
enabling the scorer. Do not reveal truth between cases. The coordinator must
confirm the Freeze C commitment and return its exact attestation before scoring.

## Historical retained-domain route

The original retained-census/SkyBoT route and its prior command artifacts are
preserved for reproduction of historical evidence. They do not start the new
object-aware campaign and cannot be used as an automatic fallback.

```sh
uv run --locked indoria --workspace . benchmark curate \
  --config configs/phase03/benchmark.toml \
  --census runs/phase02/acquisition/amended-census.json \
  --budget-carryover runs/phase03/attempts/interrupted-third-pass-budget-carryover.json
```

## Truth isolation and freeze order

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

## Cadence-first-v1 source preflight

The reviewed campaign `phase03-cadence-first-v1` starts with the complete 123
date/field rows transcribed from Kupfer et al. Tables A1–A3, including the
continuation. The paper's aggregate summary says 64 fields while the appendix
rows contain 65 distinct IDs; the operational roster preserves all 123 rows
and both counts. Its normalized roster and source-schema observation are
hash-pinned under `data/reference/`.

Before any IBE, SkyBoT, Horizons, or archive request, run:

```sh
uv run --locked indoria --workspace . benchmark cadence-first-preflight \
  --config configs/phase03/cadence-first.toml
```

The reviewed source contract uses the exact published appendix field/date
roster and archive-confirmed `zr` products. The current IRSA science metadata
schema does not expose exposure-level `programid`, so the IBE query, requested
columns, row validation, and preflight do not require or infer it. Do not
substitute `ipac_gid`, queue fields, filenames, release dates, or another
proxy. The published high-cadence survey is described as partnership-share
work, but individual exposure program attribution is not claimed without
authoritative exposure-specific evidence. Preflight validates the recorded
schema observation for all other scheduler fields, with zero network
requests. Historical object-aware-v1 evidence remains separate and is not
part of this cadence population.

After clean source/config verification, run the metadata-only first stage with:

```sh
uv run --locked indoria --workspace . benchmark cadence-first-metadata \
  --config configs/phase03/cadence-first.toml
```

It queries the exact roster in UTC-date/field order, persists every request,
response and cumulative charge under the ignored
`data/derived/phase03-cadence-first-v1/` root, and builds the deterministic
truth-free cadence population. Re-running resumes the same campaign ledger
without repeating a completed key. Do not issue any SkyBoT or Horizons
request until the cadence population commitment is pushed and verified in the
private planning repository.

Once the pushed cadence freeze names the current clean implementation commit,
run the bounded truth enumeration and eligibility inventory with:

```sh
uv run --locked indoria --workspace . benchmark cadence-first-curate \
  --config configs/phase03/cadence-first.toml
```

This command requires that exact freeze and its remotely verified planning
commitment. It then visits each frozen field/night schedule in order, screens
the deterministic SkyBoT shortlist through Horizons/I41, constructs the
complete preparation queue before downloading products, and processes only
the first 32 distinct CCD/quadrant preparations. It never invokes extraction,
stationary suppression, linking, or scoring. The ignored execution ledger
continues the same 123-query IBE, truth, archive-product, byte, and active-time
accounting across interruptions. If the unchanged case-diversity minimums are
not met, the command records the bounded availability result; it does not
export or run an underfilled benchmark. If the gate passes, it writes neutral
bundles and a fresh Freeze B. Push and verify the Freeze B commitment before
running those bundles through `benchmark run-all`; after `benchmark freeze-outputs`,
push Freeze C and wait for coordinator verification before revealing truth or
invoking the scorer.
# Final cadence-first retained-campaign verification

The enabled public Phase 03 integration validates the completed cadence-first-v1 retained artifacts and performs deterministic offline score replay. It never starts curation, discovery, downloads, selection, blind execution or new scoring. Missing frozen artifacts fail the test.

Set `INDORIA_RUN_PHASE03=1` to enable it. `INDORIA_PHASE03_RETAINED_ROOT` points at the campaign workspace containing `data/derived/phase03-cadence-first-v1/` and `runs/phase03/scores/`; `INDORIA_PHASE03_GOVERNANCE_ROOT` points at a governance evidence root containing the scorer correction freeze under `reports/evidence/phase03/`. Both paths may point to a copied workspace and have no compiled-in machine-specific default beyond the current project checkout. The test blocks socket connections itself; also run with pytest's socket blocking:

```sh
INDORIA_RUN_PHASE03=1 \
INDORIA_PHASE03_RETAINED_ROOT=/path/to/retained-workspace \
INDORIA_PHASE03_GOVERNANCE_ROOT=/path/to/governance-evidence \
uv run --locked pytest -q --disable-socket -m integration tests/integration/test_phase03_public.py
```

The fixture verifies Freeze B/C, coordinator and scorer-correction provenance, all frozen output hashes, the sealed score and unchanged campaign budgets, then replays the sealed score from retained truth without network. Run once against the original retained workspace and once against a relocated copy of the required artifacts. This integration does not rerun the blind engine or produce an alternate score.

