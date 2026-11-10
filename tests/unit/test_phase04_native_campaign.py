from __future__ import annotations

from indoria.phase04 import native_campaign


def _row(index: int) -> dict[str, str]:
    day = 20180601000000 + index
    return {
        "filefracday": f"{day:014d}",
        "field": str(100 + index // 6),
        "ccdid": "1",
        "qid": "1",
        "filtercode": "zr",
        "imgtypecode": "o",
        "pid": str(1_000_000 + index),
        "expid": str(1_000_000 + index),
    }


def test_native_product_queue_joins_exact_retained_rows_in_frozen_order(monkeypatch, tmp_path):
    rows = [_row(index) for index in range(32 * 6)]
    rows_by_product = {
        tuple(row[key] for key in ("filefracday", "field", "ccdid", "qid", "filtercode")): row
        for row in rows
    }
    monkeypatch.setattr(
        native_campaign,
        "_load_source_population",
        lambda _root: (
            {
                "corpus": {
                    "campaign_id": "phase03-cadence-first-v1",
                    "inventory_complete": True,
                    "budget": {"ibe_logical_requests_charged": 123},
                }
            },
            [],
            rows_by_product,
        ),
    )
    windows = []
    for ordinal in range(32):
        selected = rows[ordinal * 6 : (ordinal + 1) * 6]
        windows.append(
            {
                "window_id": f"window-{ordinal:02d}",
                "retained_phase03_metadata_exposure": True,
                "field_id": int(selected[0]["field"]),
                "utc_night": "2018-06-01",
                "window_exposure_ids": [row["pid"] for row in selected],
                "product_identities": [
                    [row["filefracday"], int(row["field"]), 1, 1, "zr"] for row in selected
                ],
            }
        )
    queue, joined, windows_by_id = native_campaign.native_product_queue(
        tmp_path, {"windows": windows}
    )

    assert len(queue) == 384
    assert len(joined) == 192
    assert len(windows_by_id) == 32
    assert [(item["window_id"], item["product_kind"]) for item in queue[:4]] == [
        ("window-00", "science"),
        ("window-00", "mask"),
        ("window-00", "science"),
        ("window-00", "mask"),
    ]
    assert queue[0]["product_identity"] == ["20180601000000", 100, 1, 1, "zr"]
    assert queue[-1]["window_id"] == "window-31"
    assert queue[-1]["product_kind"] == "mask"


def test_native_product_queue_fails_closed_on_missing_exact_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(
        native_campaign,
        "_load_source_population",
        lambda _root: (
            {
                "corpus": {
                    "campaign_id": "phase03-cadence-first-v1",
                    "inventory_complete": True,
                    "budget": {"ibe_logical_requests_charged": 123},
                }
            },
            [],
            {},
        ),
    )
    identities = [[f"2018060100000{index}", 100, 1, 1, "zr"] for index in range(6)]
    window = {
        "window_id": "window-00",
        "retained_phase03_metadata_exposure": True,
        "field_id": 100,
        "utc_night": "2018-06-01",
        "window_exposure_ids": [str(1_000_000 + index) for index in range(6)],
        "product_identities": identities,
    }
    try:
        native_campaign.native_product_queue(tmp_path, {"windows": [window] * 32})
    except native_campaign.NativeCampaignError as error:
        assert str(error) == "native_roster_product_missing_from_retained_metadata"
    else:
        raise AssertionError("missing retained row was accepted")


def test_product_window_state_preserves_complete_and_failed_window_identity():
    rows = []
    for window_id in ("w0", "w1"):
        for exposure in range(6):
            for kind in ("science", "mask"):
                rows.append(
                    {
                        "window_id": window_id,
                        "product_kind": kind,
                        "status": "downloaded",
                    }
                )
    rows[-1]["status"] = "unavailable"
    value = native_campaign._product_window_state({"products": rows})

    assert value["w0"]["complete"] is True
    assert len(value["w0"]["products"]) == 12
    assert value["w1"]["complete"] is False
    assert len(value["w1"]["products"]) == 12


def test_native_preparation_caps_initialize_cache_reuse_evidence(monkeypatch, tmp_path):
    source = tmp_path / "population.json"
    source.write_text("{}\n")
    monkeypatch.setattr(
        native_campaign,
        "_load_source_population",
        lambda _root: ({"population_path": source}, {}, {}),
    )

    caps = native_campaign._native_prep_caps(tmp_path, {"population_path": source})

    assert caps["product_cache_reused"] == []
    assert caps["max_unique_pairs"] == 192
    assert caps["max_products"] == 384
