# Phase 05 Package 1 — retained-metadata roster shortfall

**Disposition:** bounded fresh-domain availability blocker; Package 1 stops for reviewer disposition.

## Authority and evidence

- Phase 05 PlanDoc SHA-256: `eee09eaf07409e06e5bd5ae486f5bcaa19797cd56d09abab142e3ba7cd6eb53b` at planning commit `736b9872d47730da80b4e486b7866969f0dba325`.
- Reviewer amendment SHA-256: `72946eebe0e7f69c5ff9d3e4df1c2d4bc96fa08271034803f67f18f0f39cc5b9`.
- Starting accepted code: `ebce5393695eac6d9c78c1b44791d4eb44af4bf9`.
- Roster implementation and tests: code commit `cb589b106e06e3ba6661eaef5ed6275251e81ed4`.
- Retained-metadata roster record: `reports/evidence/phase05/retained-metadata-roster-2026-11-10.json`, SHA-256 `7965200d6b4f12c5d946fea6d0b9e7f41a2c245e58ddef1fd8cddb8430eed119`.

## Freshness reconstruction

The roster builder consumed only the already-retained 123-key Phase 03 IBE metadata corpus and compact provenance parents. It made no IBE, SkyBoT, Horizons, archive, or other network request. It did not use object identities, truth positions, candidate outputs, detector results, linker results, or recovery outcomes in ranking.

The 123 metadata field/night groups were reduced to 25 after prior image/candidate-exposed field/night exclusions, then to 18 after applying successful truth-exposure exclusions. The provenance projections bind the 1,306 prior Phase 02/03 product identities, the accepted Phase 03 Freeze B/C and eight case product identities, the Phase 04 32-window native roster, and the two prior Tier-B background source identities. The manifest records image-exposed fields/nights separately from truth-positive field/nights and retains the source hashes.

Historical Phase 03 truth accounting was preserved without treating failed or empty responses as positive exposure:

- cadence-first Stage-A rows: 59 `complete_nonempty`, 2 `complete_empty_http_200`, and 61 `failed` statuses;
- historical SkyBoT logical requests: 61 complete and 55 failed; six Stage-A rows had no corresponding SkyBoT request;
- historical Horizons requests: 146 complete;
- positive object-aware-v1 field/night groups: 99.

The status counts and positive field/night projections are provenance only. Failed and unqueried requests, and valid empty results, did not enter the successful-truth exclusion set. Phase 03 and object-aware positive counts overlap and must not be added together.

## Deterministic roster result

The unchanged truth-free scheduler found 34 legal schedules after the exclusions: 17 short and 17 long. The prescribed hash-ranked alternating global selector selected nine windows: five short and four long, spanning nine fields and nine UTC nights. The selected roster satisfies the per-stratum, field and night counts but fails the hard minimum of 16 total windows. The complete frozen roster record includes every source parent, exclusion group, candidate/rejection count, selected tuple and budget counter.

No blind products were acquired, no Freeze A or Freeze B was made, and no blind window was executed. All new Phase 05 counters remain zero.

## Tier B and deferred work

Tier B was not executed because the predeclared fresh-roster gate failed. There are zero new injection scenarios and zero controls. The historical 34/512 prefix remains unchanged and is not treated as representative; the omitted gain still leaves calibrated source-SNR behavior unvalidated. `P02-TIER-B-FULL-CHARACTERIZATION` and `P02-TIER-B-THROUGHPUT` remain open. No Tier-B results were inspected to build or rank the roster.

## Verification

- Phase 05 roster tests: 6 passed.
- Full default suite: 410 passed, 6 deselected.
- Full socket-disabled suite: 410 passed, 6 deselected.
- Ruff check and format check: passed.
- No source, truth, archive, blind, or training budget was consumed.

## Reviewer boundary

The bounded retained-metadata domain does not meet the approved Phase 05 minimum. This result does not establish that ZTF lacks a suitable fresh domain. Do not widen the date range, filter, source survey, relax provenance exclusions, or substitute windows without a new reviewer decision. Package 1 stops before Tier B execution, Freeze A, acquisition, truth reveal, or blind execution.
