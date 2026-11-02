# Indoria Survey

Phase 02 classical candidate extraction, short-baseline linking, and controlled injection workflows are documented in [docs/phase02.md](docs/phase02.md).

Phase 00 software for public ZTF archive access through IRSA. It provides a typed metadata query, full science FITS retrieval, SHA-256 content storage, basic FITS/WCS inspection and offline replay. No credentials are read or required.

## Install and verify

```bash
uv sync --locked
uv run indoria --help
uv run pytest
uv run pytest -m 'not integration' --disable-socket
```

## Public archive smoke test

The bounded public query is configured in `configs/phase00.toml`. Run once with fresh run IDs:

```bash
uv run indoria --run-id live-query query
uv run indoria --run-id live-fetch fetch --query-run runs/live-query --row 0
uv run indoria --run-id live-replay replay --manifest runs/live-fetch/manifest.json
```

Replay a retained fetched run without network access, or replay the checked-in fixture: `uv run indoria --run-id replay-one replay --manifest runs/live-fetch/manifest.json` and `uv run indoria --run-id fixture-replay replay --manifest data/fixtures/ztf-science/manifest.json`. The integration test requires explicit opt-in:

```bash
INDORIA_RUN_INTEGRATION=1 uv run pytest -m integration -o addopts='' -v
```

Downloaded science FITS products and all runs/caches are ignored by Git. Only small fixtures with confirmed redistribution terms and full provenance may be committed. Runtime provenance includes `plan_id` and `plan_sha256`; building, testing and fixture replay do not require the private planning repository.

Phase 00 does not perform source detection, moving-object search, candidate linking, catalog identification or discovery assessment. FITS WCS inspection checks the supplied header and does not establish astrometric accuracy.

Phase 01 documents isolated reproductions of published classifiers in [the baseline guide](docs/baselines.md); historical TensorFlow/Keras stacks are never core dependencies.
