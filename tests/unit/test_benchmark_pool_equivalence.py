from __future__ import annotations

import json

import pytest

from indoria.benchmark.pool_equivalence import _canonical, prove_pool_equivalence


def test_pool_equivalence_proof_recomputes_retained_scientific_payload():
    from pathlib import Path

    from indoria.benchmark.config import load_config

    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs/phase03/object-aware.toml", root)
    proof = prove_pool_equivalence(root, config)
    assert proof["scientific_pool_equal"] is True
    assert proof["source_row_count"] == 100000
    assert proof["eligible_rows"] == 99964
    assert proof["excluded_rows"] == 36
    assert proof["selected_count"] == 64
    assert proof["neo_count"] == 28
    assert set(proof["h_bin_counts"].values()) == {12}
    assert proof["pool_scientific_sha256_original"] == proof["pool_scientific_sha256_recomputed"]


def test_canonical_pool_digest_is_order_sensitive_and_stable():
    left = {"objects": [{"number": 1}, {"number": 2}]}
    right = {"objects": [{"number": 2}, {"number": 1}]}
    assert _canonical(left) == json.dumps(left, sort_keys=True, separators=(",", ":")).encode()
    assert _canonical(left) != _canonical(right)
    with pytest.raises(ValueError):
        _canonical({"invalid": float("nan")})
