import json

import httpx
import pytest

from indoria.cli.phase04 import run_phase04
from indoria.phase04.sources import (
    MAX_ALERT_PREFIX_BYTES,
    fetch_alert_prefix,
    hash_rank_alert_nights,
    parse_alert_listing,
)


def test_alert_listing_is_exactly_month_bounded_and_hash_ranked():
    body = b"""
    <a href='ztf_public_20240831.tar.gz'>old</a>
    <a href='ztf_public_20240901.tar.gz'>first</a>
    <a href='ztf_public_20240902.tar.gz'>second</a>
    <a href='ztf_public_20241001.tar.gz'>outside</a>
    """
    rows = parse_alert_listing(body)
    assert [row["utc_night"] for row in rows] == ["2024-09-01", "2024-09-02"]
    ranked = hash_rank_alert_nights(rows, limit=2)
    assert ranked == hash_rank_alert_nights(rows, limit=2)
    assert all(row["rank_sha256"] for row in ranked)


def test_alert_prefix_requires_exact_bounded_range_response():
    body = b"\x1f\x8b\x08x"

    def good(request):
        assert request.headers["range"] == f"bytes=0-{MAX_ALERT_PREFIX_BYTES - 1}"
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(
            206,
            headers={
                "Content-Range": f"bytes 0-{len(body) - 1}/{len(body)}",
                "Content-Length": str(len(body)),
            },
            stream=httpx.ByteStream(body),
        )

    evidence, content = fetch_alert_prefix(
        "ztf_public_20240922.tar.gz", transport=httpx.MockTransport(good)
    )
    assert content == body
    assert evidence["contract_valid"] is True
    assert evidence["content_range_total_bytes"] == len(body)
    assert evidence["attempt_count"] == 1

    bad, _ = fetch_alert_prefix(
        "ztf_public_20240922.tar.gz",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=httpx.ByteStream(body))
        ),
    )
    assert bad["contract_valid"] is False
    assert bad["http_status"] == 200


def test_prefix_refuses_listing_without_retained_raw_parent_before_network(tmp_path):
    entries = [
        {
            "identifier": f"ztf_public_202409{day:02d}.tar.gz",
            "uri": f"https://ztf.uw.edu/alerts/public/ztf_public_202409{day:02d}.tar.gz",
            "utc_night": f"2024-09-{day:02d}",
            "rank_sha256": f"{day:064x}",
        }
        for day in range(1, 13)
    ]
    entries.sort(key=lambda row: (row["rank_sha256"], row["identifier"]))
    (tmp_path / "listing.json").write_text(
        json.dumps(
            {
                "schema_name": "phase04_alert_listing_evidence",
                "source_service": "official_ztf_uw_public_alert_archive",
                "listing_uri": "https://ztf.uw.edu/alerts/public/",
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )
    args = type(
        "Args",
        (),
        {
            "phase04_command": "alert-prefix",
            "listing": tmp_path / "listing.json",
            "output": tmp_path / "prefix-evidence.json",
            "raw_output": tmp_path / "prefix.bin",
            "budget_ledger": tmp_path / "budget.json",
        },
    )()
    with pytest.raises(ValueError, match="listing_raw_body_parent_missing"):
        run_phase04(tmp_path, args)
    assert not (tmp_path / "budget.json").exists()
    assert not (tmp_path / "prefix.bin").exists()
