"""The serendipity artifact must not call a retrospective or waived-review campaign a prospective measurement."""

from __future__ import annotations

import inspect

import pytest

from indoria.discovery import finalization, serendipity

PAYLOADS = {("w1", "A"): {"candidates": [{"candidate_id": "c1", "member_sky_icrs_deg": [[10.0, 5.0]]}]},
            ("w1", "B"): {"candidates": []}}


def _dispo(tmp_path, purpose, window_status=None):
    return serendipity.disposition(tmp_path, [], window_status or {"w1": "NOT_REVIEWED"}, PAYLOADS, {}, purpose=purpose)


def test_status_label_is_purpose_dependent():
    assert serendipity.measurement_status("primary_prospective") == "EXPLORATORY_PROSPECTIVE_MEASUREMENT"
    assert serendipity.measurement_status("archive_search") == "EXPLORATORY_RETROSPECTIVE_ARCHIVE_MEASUREMENT"
    for other in ("engineering_replay", "", "anything_else"):
        assert serendipity.measurement_status(other) not in (serendipity.PROSPECTIVE_STATUS, serendipity.ARCHIVE_STATUS)
        assert serendipity.measurement_status(other) == serendipity.NON_PROSPECTIVE_STATUS


@pytest.mark.parametrize("purpose", ["archive_search", "engineering_replay"])
def test_retrospective_waived_review_never_gets_the_prospective_status(tmp_path, purpose):
    d = _dispo(tmp_path, purpose)                      # review waived: every window NOT_REVIEWED
    assert d["status"] != "EXPLORATORY_PROSPECTIVE_MEASUREMENT"
    assert d["purpose"] == purpose and d["affects_p1_p5_or_verdict"] is False
    assert d["windows_not_reviewed"] == ["w1"] and d["counts"]["neither_or_unreviewed"] == 1


def test_archive_search_carries_the_archive_label_and_prospective_run_keeps_its_own(tmp_path):
    assert _dispo(tmp_path, "archive_search")["status"] == "EXPLORATORY_RETROSPECTIVE_ARCHIVE_MEASUREMENT"
    assert _dispo(tmp_path, "primary_prospective")["status"] == "EXPLORATORY_PROSPECTIVE_MEASUREMENT"


def test_purpose_is_required_so_omission_cannot_default_to_prospective(tmp_path):
    with pytest.raises(TypeError):
        serendipity.disposition(tmp_path, [], {"w1": "NOT_REVIEWED"}, PAYLOADS, {})
    assert inspect.signature(serendipity.disposition).parameters["purpose"].default is inspect.Parameter.empty
    src = inspect.getsource(serendipity.disposition)
    assert "EXPLORATORY_PROSPECTIVE_MEASUREMENT" not in src      # no hard-coded status inside the function


@pytest.mark.parametrize("purpose", ["archive_search", "primary_prospective"])
def test_finalization_passes_the_run_purpose_to_the_disposition(tmp_path, monkeypatch, purpose):
    seen = {}

    def fake(out, marks, ws, payloads, truth, **kw):
        seen.update(kw)
        return {"status": serendipity.measurement_status(kw["purpose"]), "affects_p1_p5_or_verdict": False}

    monkeypatch.setattr(finalization.serendipity, "disposition", fake)
    status = {"status": "COMPLETE"}
    finalization._post_truth(tmp_path, [], {}, {}, {}, status, purpose)
    assert seen == {"purpose": purpose} and status == {"status": "COMPLETE"}
    import json
    written = json.loads((tmp_path / "serendipity-disposition.json").read_text())
    assert (written["status"] == "EXPLORATORY_PROSPECTIVE_MEASUREMENT") == (purpose == "primary_prospective")
