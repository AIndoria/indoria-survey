from __future__ import annotations

import csv
import io
import tempfile
from datetime import UTC, datetime, timedelta
from itertools import combinations, pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
from astropy.time import Time

from indoria.benchmark.cadence_first import (
    CAMPAIGN_ID,
    METADATA_COLUMNS,
    CadenceFirstError,
    CadenceGroupKey,
    _detector_schedule,
    assert_live_metadata_source_ready,
    build_cadence_population,
    load_campaign_config,
    load_exclusions,
    load_roster,
    load_schema_evidence,
    metadata_query_params,
    parse_metadata_csv,
    roster_keys,
    validate_metadata_schema,
)
from indoria.cli.benchmark import run_benchmark

ROOT = Path(__file__).resolve().parents[2]


def test_verified_appendix_roster_counts_and_double_transcription():
    roster, artifact = load_roster(ROOT)
    assert artifact["sha256"] == "1b7eb4871bc03fc17d5465f2b755df8697f376016a0c07e752e2d628f6f425d3"
    assert roster["counts"]["table_rows"] == {"A1": 42, "A2": 26, "A3": 55}
    assert roster["counts"]["total_rows"] == 123
    assert roster["counts"]["distinct_field_ids"] == 65
    assert roster["counts"]["transcriptions_identical"] is True
    assert roster["source"]["aggregate_discrepancy"]["paper_summary_field_count"] == 64
    row = next(row for row in roster["roster"] if row["field_id"] == 513)
    assert row["row_locator"] == "A3:32"
    assert row["galactic_latitude_deg"] == pytest.approx(3.0889)
    assert "3.0889." in row["source_line"]
    keys = roster_keys(roster)
    assert len(keys) == 123 and len(set(keys)) == 123
    assert list(keys) == sorted(keys, key=lambda key: (key.utc_date, key.field_id))


def test_cadence_config_pins_plan_roster_and_resource_caps():
    config, digest = load_campaign_config(ROOT, Path("configs/phase03/cadence-first.toml"))
    assert config["campaign"]["id"] == CAMPAIGN_ID
    assert len(digest) == 64
    assert config["network"]["max_ibe_logical_requests"] == 123
    assert config["preparation"]["max_windows"] == 32
    assert config["selection"]["minimum_bright_clean"] == 2


def test_cadence_config_rejects_scientific_or_resource_drift():
    source = ROOT / "configs/phase03/cadence-first.toml"
    text = source.read_text()
    changed = text.replace("max_skybot_requests = 123", "max_skybot_requests = 124")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="cadence-config-") as temporary:
        path = Path(temporary) / "changed.toml"
        path.write_text(changed)
        with pytest.raises(CadenceFirstError, match="config_or_resource_bounds_mismatch"):
            load_campaign_config(ROOT, path)


def test_cadence_config_rejects_any_program_id_proxy():
    source = ROOT / "configs/phase03/cadence-first.toml"
    text = source.read_text().replace(
        'require_filter = "zr"', 'require_filter = "zr"\nprogramid_proxy = "ipac_gid"'
    )
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="cadence-proxy-config-") as temporary:
        path = Path(temporary) / "changed.toml"
        path.write_text(text)
        with pytest.raises(CadenceFirstError, match="config_or_resource_bounds_mismatch"):
            load_campaign_config(ROOT, path)


def test_official_schema_exposes_all_required_fields_without_programid():
    schema, artifact = load_schema_evidence(ROOT)
    assert artifact["sha256"] == "f978ea61db36883441858d8403194896733f887b31241e2b307e72d8a8b0da83"
    assert schema["programid_exposed"] is False
    assert "programid" not in schema["columns"]
    assert_live_metadata_source_ready(schema)
    with pytest.raises(CadenceFirstError, match="required_columns_missing"):
        validate_metadata_schema(set(schema["columns"]) - {"expid"})


def test_cli_preflight_accepts_documented_schema_without_programid_or_network():
    def forbidden_transport(*args, **kwargs):
        raise AssertionError("transport must not be reached at schema preflight")

    result = run_benchmark(
        ROOT,
        SimpleNamespace(
            benchmark_command="cadence-first-preflight",
            config=Path("configs/phase03/cadence-first.toml"),
        ),
        archive_transport=forbidden_transport,
        truth_transport=forbidden_transport,
    )
    assert result["status"] == "metadata_schema_ready"
    assert "blocker" not in result
    assert result["ibe_requests"] == 0
    assert result["truth_requests"] == 0


def test_metadata_query_is_exact_field_day_zr_without_program_filter():
    key = CadenceGroupKey("2018-06-16", 284)
    params = metadata_query_params(key, (279.8366, -24.25))
    where = params["WHERE"]
    assert "field=284" in where
    assert "filtercode='zr'" in where
    assert "programid" not in where.lower()
    assert where.startswith("obsjd>=") and " AND obsjd<" in where
    assert "expid" in params["COLUMNS"] and "programid" not in params["COLUMNS"]
    assert params["ct"] == "csv"


def _metadata_row(
    expid: int, second: int, ccdid: int, qid: int, *, field: int = 284, day: str = "2018-06-16"
) -> dict[str, str]:
    start = datetime.fromisoformat(day + "T00:00:00+00:00") + timedelta(seconds=second)
    obsjd = Time(start, scale="utc").jd
    frac = round(second / 86400 * 1_000_000)
    ymd = day.replace("-", "")
    return {
        "pid": str(100000 + expid * 4 + ccdid * 2 + qid),
        "filefracday": f"{ymd}{frac:06d}",
        "field": str(field),
        "ccdid": str(ccdid),
        "qid": str(qid),
        "filtercode": "zr",
        "imgtypecode": "o",
        "obsdate": start.isoformat().replace("+00:00", "Z"),
        "obsjd": f"{obsjd:.12f}",
        "exptime": "30.0",
        "ra": "279.8366",
        "dec": "-24.2500",
        "expid": str(expid),
        "infobits": "0",
        "seeing": "2.0",
        "maglimit": "20.0",
        "crpix1": "1536.0",
        "crpix2": "1540.0",
        "crval1": "279.8366",
        "crval2": "-24.25",
        "cd11": "-0.00028",
        "cd12": "0.0",
        "cd21": "0.0",
        "cd22": "0.00028",
        "ra1": "279.8",
        "dec1": "-24.2",
        "ra2": "279.9",
        "dec2": "-24.2",
        "ra3": "279.9",
        "dec3": "-24.3",
        "ra4": "279.8",
        "dec4": "-24.3",
    }


def _csv_body(rows: list[dict[str, str]], *, include_programid=False) -> bytes:
    columns = METADATA_COLUMNS.split(",")
    if include_programid:
        columns.append("programid")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows([{key: value for key, value in row.items() if key in columns} for row in rows])
    return stream.getvalue().encode()


def test_metadata_parser_does_not_require_or_gate_on_optional_programid():
    key = CadenceGroupKey("2018-06-16", 284)
    row = _metadata_row(1, 0, 10, 1)
    parsed = parse_metadata_csv(_csv_body([row]), key)
    assert len(parsed) == 1 and "programid" not in parsed[0]
    # If the server or an independently obtained artifact supplies an extra
    # value, the campaign parser ignores it rather than using it as a gate.
    with_value = {**row, "programid": "3"}
    parsed_optional = parse_metadata_csv(_csv_body([with_value], include_programid=True), key)
    assert len(parsed_optional) == 1 and "programid" not in parsed_optional[0]
    wrong_date = {**row, "filefracday": "20180617000000"}
    with pytest.raises(CadenceFirstError, match="ibe_metadata_response_invalid"):
        parse_metadata_csv(_csv_body([wrong_date]), key)


def _dense_metadata_rows(exposure_count=75, *, field=284, day="2018-06-16", expid_start=700000):
    rows = []
    for index in range(exposure_count):
        second = index * 40
        expid = expid_start + index
        for qid in (1, 2):
            rows.append(_metadata_row(expid, second, 10, qid, field=field, day=day))
    return rows


def _request_statuses(roster: dict, *, populated_keys=(("2018-06-16", 284),)):
    populated = set(populated_keys)
    return [
        {
            "utc_date": key.utc_date,
            "field_id": key.field_id,
            "status": "complete_nonempty"
            if (key.utc_date, key.field_id) in populated
            else "complete_empty",
            "request_key": f"fixture-{key.utc_date}-{key.field_id}",
        }
        for key in roster_keys(roster)
    ]


def test_truth_free_schedule_selects_one_six_exposure_window_with_all_detector_alternatives():
    roster, _ = load_roster(ROOT)
    exclusions, _ = load_exclusions(ROOT)
    rows = _dense_metadata_rows()
    statuses = _request_statuses(roster)
    first = build_cadence_population(rows, roster, exclusions, statuses)
    second = build_cadence_population(list(reversed(rows)), roster, exclusions, statuses)
    assert first == second
    assert first["truth_free"] is True
    assert first["detector_outputs_consulted"] is False
    assert first["roster_key_count"] == 123
    assert first["frozen_window_count"] == 1
    window = first["frozen_windows"][0]
    assert len(window["ordered_exposure_ids"]) == 6
    assert len(window["alternatives"]) == 2
    assert all(len(item["product_identities"]) == 6 for item in window["alternatives"])
    assert first["metadata_request_status_counts"] == {
        "complete_nonempty": 1,
        "complete_empty": 122,
        "failed": 0,
        "not_attempted": 0,
    }


def test_historical_exposure_exclusions_remove_detector_alternatives_not_object_candidates():
    roster, _ = load_roster(ROOT)
    rows = _dense_metadata_rows()
    all_identities = {
        (row["filefracday"], int(row["field"]), 10, int(row["qid"]), row["filtercode"])
        for row in rows
    }
    one_detector = {identity for identity in all_identities if identity[3] == 1}
    inventory = build_cadence_population(rows, roster, one_detector, _request_statuses(roster))
    window = inventory["frozen_windows"][0]
    assert len(window["alternatives"]) == 2
    assert {item["status"] for item in window["alternatives"]} == {
        "eligible",
        "excluded_historical_product",
    }


def test_dynamic_program_matches_exhaustive_six_of_eight_reference():
    base = Time(datetime(2018, 6, 16, tzinfo=UTC), scale="utc").jd
    slab = []
    for index in range(8):
        row = _metadata_row(900 + index, index * 300, 10, 1)
        row["obsjd"] = f"{base + index * 300 / 86400:.12f}"
        slab.append({"expid": 900 + index, "obsjd": float(row["obsjd"]), "rows": [row]})
    actual = _detector_schedule(slab, 10, 1)
    feasible = []
    for tail_indices in combinations(range(1, len(slab)), 5):
        indices = (0, *tail_indices)
        times = [slab[index]["obsjd"] for index in indices]
        gaps = [(right - left) * 1440 for left, right in pairwise(times)]
        span = (times[-1] - times[0]) * 1440
        if any(gap < 2 or gap > 40 for gap in gaps) or span < 20 or span > 120:
            continue
        offsets = [0, 10, 20, 30, 40, 50]
        cost = sum((((times[i] - times[0]) * 1440) - offsets[i]) ** 2 for i in range(6))
        ids = tuple(slab[index]["expid"] for index in indices)
        feasible.append((cost, ids))
    assert feasible
    expected = min(feasible)
    assert actual is not None
    assert actual[1] == expected[1]
    assert actual[0] == pytest.approx(expected[0], rel=1e-10, abs=1e-10)


def test_exposure_overlap_is_rejected_in_deterministic_roster_order():
    roster, _ = load_roster(ROOT)
    exclusions, _ = load_exclusions(ROOT)
    rows = _dense_metadata_rows()
    # Reuse the exact focal-plane exposure IDs in a second published group to
    # exercise the global order-based overlap rejection.
    rows.extend(_dense_metadata_rows(field=330, day="2018-06-20"))
    statuses = _request_statuses(roster, populated_keys=(("2018-06-16", 284), ("2018-06-20", 330)))
    inventory = build_cadence_population(rows, roster, exclusions, statuses)
    assert inventory["frozen_window_count"] == 1
    assert len(inventory["overlap_rejections"]) == 1
    assert inventory["overlap_rejections"][0]["reason"] == "overlapping_focal_plane_exposure_ids"


def test_exposure_slot_cap_counts_all_distinct_ids_including_inconsistent_slots():
    roster, _ = load_roster(ROOT)
    exclusions, _ = load_exclusions(ROOT)
    rows = _dense_metadata_rows(513)
    # Make the two quadrant rows disagree for one slot. The 512-slot cap is
    # over raw exposure identities, not only the subsequently usable slots.
    rows[-1] = {**rows[-1], "obsjd": f"{float(rows[-1]['obsjd']) + 1 / 86400:.12f}"}
    statuses = _request_statuses(roster)
    inventory = build_cadence_population(rows, roster, exclusions, statuses)
    group = next(item for item in inventory["groups"] if item["group"] == ["2018-06-16", 284, "zr"])
    assert group["status"] == "unavailable_exposure_slot_cap"
    assert group["distinct_exposure_slots"] == 513
    assert group["usable_exposure_slots"] == 512
