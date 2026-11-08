"""Offline scientific equivalence proof for the one-time Freeze A execution binding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from indoria.benchmark.object_pool import (
    parse_sbdb_field_response,
    parse_sbdb_snapshot,
    select_object_pool,
)
from indoria.benchmark.schemas import validate_record
from indoria.provenance.hashing import sha256_file

EXPECTED_FIELD = "45a5013ecf3337424fa925c5b07842f35be1eab9a929b89f17f8eb27d8b336f4"
EXPECTED_SNAPSHOT = "d4ec3d496a135b76842425d2174ff0dc6e5a6efdc7793c9faca3d5bb137b1ae0"
EXPECTED_FREEZE = "a9b896e30f5a292ae7c0e603955eac1703e2675b8f7e9199f8a2de922ab21ba1"
EXPECTED_POOL = "2ce7bc059ec7ed1b1cc0c658a329d0a882069cc11a361a12bf65000af512d785"


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def prove_pool_equivalence(root: Path, config) -> dict:
    """Reparse only retained, hash-pinned source bytes; compare all scientific fields."""
    root = root.resolve()
    freeze_path = root / "data/derived/phase03-object-aware-v1/pool/object-pool-freeze.json"
    pool_path = root / "data/derived/phase03-object-aware-v1/pool/benchmark-object-pool.json"
    old_freeze = validate_record(json.loads(freeze_path.read_text()), "object_pool_freeze")
    old_pool = validate_record(json.loads(pool_path.read_text()), "benchmark_object_pool")
    if sha256_file(freeze_path)[0] != EXPECTED_FREEZE or sha256_file(pool_path)[0] != EXPECTED_POOL:
        raise ValueError("original_freeze_a_identity_mismatch")
    field = root / old_pool["source"]["field_artifact"]["path"]
    snapshot_path = root / old_pool["source"]["snapshot_artifact"]["path"]
    if (
        sha256_file(field)[0] != EXPECTED_FIELD
        or sha256_file(snapshot_path)[0] != EXPECTED_SNAPSHOT
    ):
        raise ValueError("retained_sbdb_source_identity_mismatch")
    info = parse_sbdb_field_response(field.read_bytes())
    snapshot = parse_sbdb_snapshot(snapshot_path.read_bytes(), max_rows=100000)
    selected = select_object_pool(snapshot, config)
    new_pool = selected["objects"]
    # Ignore only provenance wrapper fields; object rows and all selection-derived
    # values are compared exactly, including hash ranks and selection roles.
    old_science = {"objects": old_pool["objects"], "population": old_pool["sampling"]["population"]}
    new_science = {"objects": new_pool, "population": selected["population"]}
    old_digest = hashlib.sha256(_canonical(old_science)).hexdigest()
    new_digest = hashlib.sha256(_canonical(new_science)).hexdigest()
    if old_science != new_science:
        raise ValueError("retained_source_scientific_pool_mismatch")
    if old_freeze["selected_objects"] != old_pool["objects"]:
        raise ValueError("freeze_a_selected_rows_differ_from_pool")
    if old_freeze["population"] != selected["population"]:
        raise ValueError("freeze_a_population_differs_from_recomputed_pool")
    return {
        "schema_name": "phase03_pool_equivalence_proof",
        "schema_version": 1,
        "predecessor_freeze_sha256": EXPECTED_FREEZE,
        "predecessor_pool_sha256": EXPECTED_POOL,
        "sbdb_info_sha256": EXPECTED_FIELD,
        "sbdb_snapshot_sha256": EXPECTED_SNAPSHOT,
        "info_fields": info["fields"],
        "info_documentation_gaps": info["documented_fields_missing_from_info"],
        "source_row_count": snapshot["rows_returned"],
        "reported_population_count": snapshot["reported_total_count"],
        "eligibility_and_exclusion_counts": selected["population"]["exclusion_counts"],
        "eligible_rows": selected["population"]["eligible_rows"],
        "excluded_rows": selected["population"]["excluded_rows"],
        "selected_count": len(new_pool),
        "neo_count": selected["population"]["neo_selected_count"],
        "h_bin_counts": selected["population"]["h_bin_selected_counts"],
        "pool_scientific_sha256_original": old_digest,
        "pool_scientific_sha256_recomputed": new_digest,
        "scientific_pool_equal": True,
        "comparison": "exact objects list and selection-derived population mapping equality; no wrapper fields included",
    }
