import json

from astropy import units as u
from astropy.time import Time

from indoria.archive.http import request_key
from indoria.benchmark import curate_object_aware as curation
from indoria.benchmark.curate import (
    _phase02_archive_request_evidence,
    _phase02_query_artifact,
)
from indoria.provenance.manifests import artifact_record, validate_artifact_record


class _IdentityWcs:
    @staticmethod
    def pixel_to_world_values(x, y):
        return x, y

    @staticmethod
    def world_to_pixel_values(ra, dec):
        return ra, dec


def test_anchor_screen_emits_json_boolean_for_astropy_time_span(monkeypatch, tmp_path):
    monkeypatch.setattr(
        curation,
        "_anchor_wcs",
        lambda _path: ({"synthetic": True}, _IdentityWcs(), (3072, 3080)),
    )
    base = Time("2018-01-01T00:00:00", scale="utc")
    times = [base + offset * u.min for offset in (0, 10, 20, 30)]
    center_x, center_y = (3080 - 1) / 2, (3072 - 1) / 2
    rows = [{"ra_deg": center_x, "dec_deg": center_y} for _ in times]

    result = curation._anchor_screen(tmp_path / "unused.fits", rows, times)

    assert result["inside_position_count"] == 4
    assert result["inside_span_minutes"] >= 20
    assert result["screen_passed"] is True
    assert type(result["screen_passed"]) is bool
    json.dumps(result, allow_nan=False)


def test_cached_ibe_parent_projects_to_valid_phase02_query_artifact():
    params = {"WHERE": "field=1", "COLUMNS": "pid", "ct": "csv"}
    url = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
    original_attempt = {
        "attempt": 1,
        "status": 200,
        "bytes": 12,
        "elapsed_seconds": 0.1,
        "url": url,
    }
    record = {
        "artifact_id": "sha256:" + "a" * 64,
        "sha256": "a" * 64,
        "size_bytes": 12,
        "relative_path": "data/derived/metadata.csv",
        "kind": "metadata_csv",
        "media_type": "text/csv",
        "source_service": "irsa_ztf",
        "request_url": url,
        "request_params": params,
        "retrieved_at_utc": "2026-11-08T00:00:00Z",
        "request_evidence": {
            "request_url": url,
            "canonical_params": params,
            "request_key": request_key(url, params),
            "cache_hit": True,
            "source_service": "irsa_ztf",
            "response_url": url + "?WHERE=field%3D1&COLUMNS=pid&ct=csv",
            "status": 200,
            "response_headers": {"content-type": "text/csv"},
            "retrieved_at_utc": "2026-11-08T00:00:00Z",
            "attempts": [original_attempt],
        },
        "selected_row_identity": None,
        "parent_artifact_ids": [],
    }

    projected = _phase02_query_artifact(record)

    assert projected["request_evidence"]["attempts"] == []
    assert projected["request_evidence"]["request_key"] == request_key(url, params)
    assert record["request_evidence"]["attempts"] == [original_attempt]
    assert validate_artifact_record(projected) == projected


def test_rich_product_attempts_project_without_losing_phase03_evidence(tmp_path):
    url = (
        "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/2018/1127/550185/"
        "ztf_20181127550185_000425_zr_c04_o_q1_sciimg.fits"
    )
    rich = {
        "request_url": url,
        "canonical_params": None,
        "request_key": request_key(url, None),
        "cache_hit": False,
        "source_service": "irsa_ztf",
        "url": url,
        "status": 200,
        "response_headers": {
            "content-type": "application/octet-stream",
            "content-length": "37872000",
        },
        "retrieved_at_utc": "2026-11-08T06:41:10.521181Z",
        "attempts": [
            {
                "attempt": 1,
                "error": "HTTPStatusError",
                "status": 503,
                "bytes": 190,
                "response_headers": {"content-type": "text/html", "content-length": "190"},
            },
            {"attempt": 2, "status": 200},
        ],
        "bytes_received": 37872190,
    }

    projected = _phase02_archive_request_evidence(rich)
    artifact_path = tmp_path / "data/raw/product.fits"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_bytes(b"FITS")
    artifact = artifact_record(
        artifact_path,
        tmp_path,
        kind="science_full",
        media_type="application/fits",
        source_service="irsa_ztf",
        request_url=url,
        request_params=None,
        retrieved_at_utc=rich["retrieved_at_utc"],
        request_evidence=projected,
    )

    assert projected["attempts"] == [
        {"attempt": 1, "error": "HTTPStatusError:503"},
        {"attempt": 2, "status": 200},
    ]
    assert projected["url"] == url
    assert artifact["request_evidence"]["response_url"] == url
    assert rich["attempts"][0]["bytes"] == 190
    assert validate_artifact_record(artifact) == artifact
