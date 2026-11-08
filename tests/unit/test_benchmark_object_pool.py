import hashlib
import json
from pathlib import Path

import pytest

from indoria.benchmark.config import load_config
from indoria.benchmark.object_pool import (
    SBDB_FIELDS,
    ObjectPoolError,
    parse_sbdb_field_response,
    parse_sbdb_snapshot,
    select_object_pool,
)

PROJECT = Path(__file__).resolve().parents[2]
CONFIG = load_config(PROJECT / "configs/phase03/object-aware.toml", PROJECT)


def _sig():
    return {"source": "JPL Small-Body Database (SBDB)", "version": "1"}


def _row(number, magnitude, *, neo="Y", spkid=None):
    return [str(spkid or number + 10000), str(number), "an", neo, magnitude, "0", "MBA"]


def test_sbdb_fields_require_exact_unitless_field_contract():
    body = {
        "signature": _sig(),
        "info": {
            "field": {
                "object": {
                    "field_label": "Object Fields",
                    "list": [{"name": name, "units": None} for name in SBDB_FIELDS],
                }
            }
        },
    }
    parsed = parse_sbdb_field_response(json.dumps(body).encode())
    assert set(parsed["fields"]) == set(SBDB_FIELDS)

    body["info"]["field"]["object"]["list"][0]["units"] = "km"
    with pytest.raises(ObjectPoolError, match="unexpected_required_field_units"):
        parse_sbdb_field_response(json.dumps(body).encode())


def test_sbdb_snapshot_rejects_truncation_duplicates_and_field_drift():
    payload = {
        "signature": _sig(),
        "fields": list(SBDB_FIELDS),
        "count": 2,
        "data": [_row(1, 9), _row(2, 10)],
    }
    assert parse_sbdb_snapshot(json.dumps(payload).encode(), max_rows=10)["rows_returned"] == 2

    payload["data"].pop()
    with pytest.raises(ObjectPoolError, match="truncated_or_incomplete"):
        parse_sbdb_snapshot(json.dumps(payload).encode(), max_rows=10)

    payload["data"] = [_row(1, 9), _row(1, 9)]
    with pytest.raises(ObjectPoolError, match="duplicate_spkid"):
        parse_sbdb_snapshot(json.dumps(payload).encode(), max_rows=10)

    payload["fields"] = list(reversed(SBDB_FIELDS))
    with pytest.raises(ObjectPoolError, match="fields_drift"):
        parse_sbdb_snapshot(json.dumps(payload).encode(), max_rows=10)


def test_sampling_uses_fixed_hash_rank_bins_and_neo_additions_without_substitution():
    rows = []
    number = 1
    magnitudes = [9.0, 10.0, 14.0, 18.0, 22.0]
    for magnitude in magnitudes:
        for index in range(20):
            rows.append(_row(number, magnitude, neo="Y" if index < 12 else "N"))
            number += 1
    snapshot = {
        "reported_total_count": len(rows),
        "row_limit": 100000,
        "rows_returned": len(rows),
        "rows": [dict(zip(SBDB_FIELDS, row, strict=True)) for row in rows],
    }
    selected = select_object_pool(snapshot, CONFIG)
    pool = selected["objects"]
    assert [
        len([row for row in pool if role in row["sampling_roles"]])
        for role in ("H_lt_10", "H_10_14", "H_14_18", "H_18_22")
    ] == [12, 12, 12, 12]
    assert len(pool) >= 48
    assert selected["population"]["minimums_met"]
    assert all(
        row["hash_rank"]
        == hashlib.sha256(
            f"indoria-phase03-object-aware-v1|{row['number']}".encode("ascii")
        ).hexdigest()
        for row in pool
    )
    assert [(row["hash_rank"], row["number"]) for row in pool] == sorted(
        (row["hash_rank"], row["number"]) for row in pool
    )

    # Removing all objects from one H bin preserves that shortfall; other bins
    # and the NEO tail cannot backfill it.
    missing_bin = [row for row in snapshot["rows"] if float(row["H"]) >= 14]
    short = select_object_pool({**snapshot, "rows": missing_bin}, CONFIG)
    assert short["population"]["h_bin_shortfalls"]["H_lt_10"] == 12
