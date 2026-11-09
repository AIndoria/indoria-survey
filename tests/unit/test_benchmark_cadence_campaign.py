from __future__ import annotations

import pytest

from indoria.benchmark.cadence_campaign import CadenceCampaignError, CadenceLedger


def test_campaign_budget_persists_logical_requests_and_bytes_without_reset(tmp_path):
    ledger = CadenceLedger(
        tmp_path, config_sha256="a" * 64, roster_sha256="b" * 64, code_head="d" * 40
    )
    try:
        ledger.reserve_request(
            "c" * 64,
            {
                "utc_date": "2018-06-16",
                "field_id": 284,
                "request_url": "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
                "request_params": [],
            },
        )
        ledger.finish_request(
            "c" * 64,
            {
                "status": "complete_empty",
                "attempts_charged": 1,
                "attempts": [{"attempt": 1, "status": 200}],
            },
            17,
        )
    finally:
        ledger.close()

    resumed = CadenceLedger(
        tmp_path, config_sha256="a" * 64, roster_sha256="b" * 64, code_head="d" * 40
    )
    try:
        assert resumed.state["ibe_logical_requests_charged"] == 1
        assert resumed.state["source_response_bytes_charged"] == 17
        assert resumed.state["requests"]["c" * 64]["status"] == "complete_empty"
        resumed.state["ibe_logical_requests_charged"] = 123
        resumed.save()
        with pytest.raises(CadenceCampaignError, match="ibe_request_cap_exhausted"):
            resumed.reserve_request("d" * 64, {})
    finally:
        resumed.close()
