from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from indoria.benchmark.retained_diagnostic import (
    DIAGNOSTIC_DIRECTORY,
    MAX_MOTION_ARCSEC_PER_MIN,
    MAX_TRANSFER_BYTES,
    MAX_UNIQUE_SCIENCE_PRODUCTS,
    MIN_REQUEST_INTERVAL_SECONDS,
    PREFLIGHT_CORRECTION_DIRECTORY,
    RETRY_GROUPS,
    RETRY_MAX_ACTIVE_SECONDS,
    RETRY_MAX_ARCHIVE_BYTES,
    RETRY_MAX_HORIZONS_REQUESTS,
    RETRY_MAX_NEW_PRODUCTS,
    RETRY_MAX_SKYBOT_REQUESTS,
    ROI_MARGIN_PIXELS,
    ROI_PIXELS,
    DiagnosticResourceError,
    ScienceGeometry,
    _DiagnosticRun,
    _roi_geometry,
    _select_diagnostic_run_directory,
    assess_horizons_geometry,
    diagnostic_disposition,
    first_twenty_prospects,
    screen_skybot_rows,
    select_authorized_groups,
    skybot_cone,
)


def _row(rank: int, index: int, *, field: int | None = None, day: str | None = None) -> dict:
    field = field or 100 + rank
    day = day or (datetime(2018, 1, 1, tzinfo=UTC) + timedelta(days=rank)).strftime("%Y-%m-%d")
    base = datetime.fromisoformat(day).replace(tzinfo=UTC)
    obs = base + timedelta(minutes=5 * index)
    return {
        "pid": str(rank * 100 + index),
        "filefracday": obs.strftime("%Y%m%d") + f"{index:06d}",
        "field": str(field),
        "ccdid": "10",
        "qid": "2",
        "filtercode": "zr",
        "obsjd": f"{Time(obs, scale='utc').jd:.9f}",
        "obsdate": obs.isoformat().replace("+00:00", "+00"),
        "exptime": "30.000",
        "imgtypecode": "o",
    }


def _wcs(*, ra_deg: float = 359.99, dec_deg: float = 10.0, dx: float = -1 / 3600) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.crpix = [1536.5, 1540.5]
    wcs.wcs.crval = [ra_deg, dec_deg]
    wcs.wcs.cdelt = [dx, 1 / 3600]
    return wcs


def test_selection_uses_exact_ranks_and_only_first_window_per_group():
    rows = [_row(1, index) for index in range(6)] + [_row(2, index) for index in range(6)]
    selected = select_authorized_groups(
        rows,
        expected_groups=(
            (1, (101, 10, 2, "zr", "2018-01-02")),
            (2, (102, 10, 2, "zr", "2018-01-03")),
        ),
    )
    assert [item["rank"] for item in selected] == [1, 2]
    assert [len(item["rows"]) for item in selected] == [6, 6]
    assert selected[0]["rows"][0]["filefracday"] == rows[0]["filefracday"]


def test_rank_identity_mismatch_fails_before_any_truth_or_archive_work():
    rows = [_row(1, index) for index in range(6)]
    try:
        select_authorized_groups(rows, expected_groups=((1, (999, 10, 2, "zr", "2018-01-02")),))
    except ValueError as error:
        assert "rank_identity_mismatch" in str(error)
    else:
        raise AssertionError("rank mismatch was accepted")


def test_roi_geometry_and_skybot_cone_handle_ra_wrap_and_frozen_motion_bound():
    wcs = _wcs(ra_deg=359.999)
    geometry = _roi_geometry(wcs, (3080, 3072))
    center = SkyCoord(*geometry["roi_center_icrs_deg"], unit=u.deg, frame="icrs")
    corner = SkyCoord(*geometry["roi_corner_icrs_deg"][0], unit=u.deg, frame="icrs")
    assert center.separation(corner).arcsec < 800
    rows = [_row(1, index) for index in range(6)]
    cone = skybot_cone(wcs, (3080, 3072), rows)
    assert cone["radius_arcsec"] == (
        cone["roi_corner_radius_arcsec"]
        + MAX_MOTION_ARCSEC_PER_MIN * cone["max_abs_selected_epoch_delta_minutes"]
        + 20
    )
    assert cone["radius_deg"] <= 2
    assert cone["epoch_source"] == "median_selected_irsa_obsjd_plus_exptime_2_metadata_midpoint"


def test_skybot_screen_sorts_numeric_ids_and_retains_unknown_uncertainty():
    cone = {
        "center_icrs_deg": [359.999, 10.0],
        "roi_corner_radius_arcsec": 10.0,
        "frozen_motion_envelope_arcsec": 30.0,
    }
    rows = [
        {"number": 40, "ra_deg": 10.0, "dec_deg": 10.0, "raw": {"Err (arcsec)": "n.a."}},
        {"number": 2, "ra_deg": 0.001, "dec_deg": 10.0, "raw": {"Err (arcsec)": 1.0}},
        {"number": 3, "ra_deg": 5.0, "dec_deg": 10.0, "raw": {"Err (arcsec)": 0.1}},
    ]
    prospects = screen_skybot_rows(rows, cone)
    assert [item["number"] for item in prospects] == [2, 40]
    assert prospects[0]["reported_error_arcsec"] == 1.0
    assert prospects[1]["reported_error_arcsec"] is None
    assert "retained_conservatively" in prospects[1]["uncertainty_policy"]


def _science_geometry(row: dict, index: int, wcs: WCS) -> ScienceGeometry:
    midpoint = Time(float(row["obsjd"]), format="jd", scale="utc") + 15 * u.s
    return ScienceGeometry(
        row=row,
        path=Path(f"science-{index}.fits"),
        digest=f"{index:064x}",
        size_bytes=100,
        hdu_index=0,
        width=3072,
        height=3080,
        wcs=wcs,
        crop_x0=1024,
        crop_y0=1028,
        midpoint_utc=midpoint.utc,
        midpoint_tai=midpoint.tai,
        timestamp_evidence={},
        exptime_seconds=30.0,
    )


def test_horizons_geometry_uses_fixed_roi_member_span_speed_and_uncertainty_gates():
    rows = [_row(1, index) for index in range(6)]
    wcs = _wcs(ra_deg=359.999)
    geometries = [_science_geometry(row, index, wcs) for index, row in enumerate(rows)]
    anchor_center = wcs.pixel_to_world_values(1535.5, 1539.5)
    truth = []
    for index, geometry in enumerate(geometries):
        crop = wcs.slice((slice(1028, 2052), slice(1024, 2048)), numpy_order=True)
        ra, dec = crop.pixel_to_world_values(250.0 + index * 7.0, 500.0)
        truth.append(
            {
                "ra_deg": float(ra),
                "dec_deg": float(dec),
                "ellipse_major_3sigma_arcsec": 0.5,
            }
        )
    result = assess_horizons_geometry(truth, geometries, anchor_center)
    assert result["verified_retained_domain_opportunity"] is True
    assert result["geometrically_inside_frames"] == 6
    assert result["central_roi_truth_span_minutes"] >= 20
    assert 0.3 <= result["truth_speed_arcsec_min"] <= 30
    assert (
        ROI_MARGIN_PIXELS
        <= result["projected_positions"][0]["x_crop"]
        <= ROI_PIXELS - 1 - ROI_MARGIN_PIXELS
    )

    outside_ra, outside_dec = crop.pixel_to_world_values(1500.0, 500.0)
    three_inside = [
        dict(row, ra_deg=float(outside_ra), dec_deg=float(outside_dec)) if index < 3 else row
        for index, row in enumerate(truth)
    ]
    too_few = assess_horizons_geometry(three_inside, geometries, anchor_center)
    assert too_few["geometrically_inside_frames"] == 3
    assert too_few["verified_retained_domain_opportunity"] is False
    assert "fewer_than_four_central_roi_frames" in too_few["eligibility_reasons"]
    no_uncertainty = [dict(row, ellipse_major_3sigma_arcsec=None) for row in truth]
    failed_uncertainty = assess_horizons_geometry(no_uncertainty, geometries, anchor_center)
    assert failed_uncertainty["verified_retained_domain_opportunity"] is False
    assert (
        "fewer_than_four_roi_frames_with_required_truth_uncertainty_or_span"
        in failed_uncertainty["eligibility_reasons"]
    )

    # Uncertainty on off-ROI frames cannot substitute for uncertain positions
    # on the four or more frames that establish an opportunity.
    outside_ra, outside_dec = crop.pixel_to_world_values(1500.0, 500.0)
    missing_inside_uncertainty = []
    for index, row in enumerate(truth):
        value = dict(row)
        if index in (2, 3):
            value.update(ra_deg=float(outside_ra), dec_deg=float(outside_dec))
        if index not in (2, 3):
            value["ellipse_major_3sigma_arcsec"] = None
        missing_inside_uncertainty.append(value)
    insufficient_qualified_frames = assess_horizons_geometry(
        missing_inside_uncertainty, geometries, anchor_center
    )
    assert insufficient_qualified_frames["geometrically_inside_frames"] == 4
    assert insufficient_qualified_frames["central_roi_truth_span_minutes"] >= 20
    assert insufficient_qualified_frames["truth_uncertainty_qualified_roi_frames"] == 0
    assert insufficient_qualified_frames["verified_retained_domain_opportunity"] is False


def test_diagnostic_resource_caps_are_fixed_and_exclude_mask_or_detector_paths():
    from indoria.benchmark import retained_diagnostic

    assert retained_diagnostic.MAX_SKYBOT_REQUESTS == 8
    assert retained_diagnostic.MAX_HORIZONS_REQUESTS == 20
    assert retained_diagnostic.MAX_UNIQUE_SCIENCE_PRODUCTS == 24
    assert retained_diagnostic.MAX_TRANSFER_BYTES == 1024**3
    assert retained_diagnostic.MAX_ACTIVE_SECONDS == 3600
    assert MIN_REQUEST_INTERVAL_SECONDS == 1
    source = Path(retained_diagnostic.__file__).read_text("utf-8")
    assert 'product_url_for("mask")' not in source
    assert "run_detect_link" not in source


def test_skybot_204_retry_scope_and_fresh_resource_bounds_are_exact(tmp_path):
    assert RETRY_GROUPS == (
        (25, (685, 10, 2, "zr", "2018-08-15")),
        (45, (729, 10, 2, "zr", "2018-11-15")),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    retry = _DiagnosticRun(tmp_path, run_dir, tmp_path / "census.json", mode="retry")
    assert retry.max_skybot_requests == RETRY_MAX_SKYBOT_REQUESTS == 2
    assert retry.max_horizons_requests == RETRY_MAX_HORIZONS_REQUESTS == 20
    assert retry.max_transfer_bytes == RETRY_MAX_ARCHIVE_BYTES == 128 * 1024**2
    assert retry.max_active_seconds == RETRY_MAX_ACTIVE_SECONDS == 20 * 60
    assert (
        retry.record["resources"]["limits"]["newly_transferred_science_products"]
        == RETRY_MAX_NEW_PRODUCTS
        == 2
    )


def test_ordered_prospect_cap_and_disposition_rules_are_explicit():
    prospects = [
        {"group_rank": rank, "object_number": number}
        for rank, number in ((2, 7), (1, 8), (1, 2), (3, 1))
    ]
    selected, unexamined = first_twenty_prospects(prospects)
    assert [(item["group_rank"], item["object_number"]) for item in selected] == [
        (1, 2),
        (1, 8),
        (2, 7),
        (3, 1),
    ]
    assert unexamined == 0
    assert (
        diagnostic_disposition(
            [{"status": "diagnostic_negative_within_returned_response"}],
            [{"status": "checked_not_eligible"}],
        )
        == "D2"
    )
    assert (
        diagnostic_disposition(
            [{"status": "inconclusive"}],
            [],
        )
        == "D3"
    )
    assert (
        diagnostic_disposition(
            [],
            [{"status": "verified_opportunity"}],
        )
        == "D1"
    )


def test_resource_guards_stop_without_network_or_expanding_caps(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run = _DiagnosticRun(tmp_path, run_dir, tmp_path / "census.json")
    run.products = {("product", index): {} for index in range(MAX_UNIQUE_SCIENCE_PRODUCTS)}
    try:
        run._archive(None, _row(1, 0))
    except DiagnosticResourceError as error:
        assert str(error) == "unique_science_product_cap_exhausted"
    else:
        raise AssertionError("unique science product cap was not enforced")

    time_limited = _DiagnosticRun(tmp_path, run_dir, tmp_path / "census.json")
    time_limited.started_monotonic -= 3601
    try:
        time_limited._deadline_check()
    except DiagnosticResourceError as error:
        assert str(error) == "combined_active_time_cap_exhausted"
    else:
        raise AssertionError("combined active-time cap was not enforced")

    byte_limited = _DiagnosticRun(tmp_path, run_dir, tmp_path / "census.json")
    byte_limited.transferred_bytes = byte_limited.record["resources"]["limits"]["new_archive_bytes"]
    try:
        byte_limited._archive(None, _row(1, 0))
    except DiagnosticResourceError as error:
        assert str(error) == "archive_time_or_byte_cap_exhausted"
    else:
        raise AssertionError("archive byte cap was not enforced")


def test_only_exact_zero_resource_preflight_failure_allows_one_correction_run(tmp_path):
    primary = tmp_path / DIAGNOSTIC_DIRECTORY
    primary.mkdir(parents=True)
    prior = {
        "schema_name": "phase03_retained_domain_diagnostic",
        "schema_version": 1,
        "plan_sha256": "1da52f3c9d27a988face36817ee20c1e8d270082a6b36773b0d7f4599ee65123",
        "plan_containing_commit": "5d332b2a7415742b02969c872784aceacd8f5f69",
        "accepted_code_base": "4351ee96557b9425eeaf9e98a8ff5dda2d04d4e5",
        "status": "D3",
        "disposition": "D3",
        "disposition_reason": "'central_roi_margin_px'",
        "source_census": None,
        "selected_groups": [],
        "stage_a": [],
        "ordered_prospects": [],
        "stage_b": [],
        "products": [],
        "truth_requests": [],
        "no_detector_or_linker_executed": True,
        "masks_or_difference_products_used": False,
        "blind_benchmark_or_scoring_performed": False,
        "failures": [
            {
                "stage": "diagnostic",
                "error_code": "KeyError",
                "message": "'central_roi_margin_px'",
            }
        ],
        "resources": {
            "logical_skybot_requests": 0,
            "logical_horizons_requests": 0,
            "unique_science_products": 0,
            "new_archive_bytes": 0,
            "truth_transport_attempts": 0,
            "new_archive_bytes_exact": True,
        },
    }
    (primary / "diagnostic.json").write_text(json.dumps(prior), "utf-8")
    (primary / "events.jsonl").write_text(
        json.dumps({"event": "diagnostic_finished", "disposition": "D3"}) + "\n",
        "utf-8",
    )
    run_dir, linked_prior = _select_diagnostic_run_directory(tmp_path)
    assert run_dir == tmp_path / PREFLIGHT_CORRECTION_DIRECTORY
    assert linked_prior["zero_requests_products_and_bytes_verified"] is True
    assert linked_prior["path"] == DIAGNOSTIC_DIRECTORY.joinpath("diagnostic.json").as_posix()

    run_dir.mkdir()
    try:
        _select_diagnostic_run_directory(tmp_path)
    except FileExistsError as error:
        assert "correction_already_exists" in str(error)
    else:
        raise AssertionError("a second diagnostic correction was allowed")


def test_preflight_retry_is_denied_after_any_resource_was_used(tmp_path):
    primary = tmp_path / DIAGNOSTIC_DIRECTORY
    primary.mkdir(parents=True)
    prior = {
        "schema_name": "phase03_retained_domain_diagnostic",
        "schema_version": 1,
        "plan_sha256": "1da52f3c9d27a988face36817ee20c1e8d270082a6b36773b0d7f4599ee65123",
        "plan_containing_commit": "5d332b2a7415742b02969c872784aceacd8f5f69",
        "accepted_code_base": "4351ee96557b9425eeaf9e98a8ff5dda2d04d4e5",
        "status": "D3",
        "disposition": "D3",
        "disposition_reason": "'central_roi_margin_px'",
        "source_census": None,
        "selected_groups": [],
        "stage_a": [],
        "ordered_prospects": [],
        "stage_b": [],
        "products": [],
        "truth_requests": [],
        "no_detector_or_linker_executed": True,
        "masks_or_difference_products_used": False,
        "blind_benchmark_or_scoring_performed": False,
        "failures": [
            {
                "stage": "diagnostic",
                "error_code": "KeyError",
                "message": "'central_roi_margin_px'",
            }
        ],
        "resources": {
            "logical_skybot_requests": 1,
            "logical_horizons_requests": 0,
            "unique_science_products": 0,
            "new_archive_bytes": 0,
            "truth_transport_attempts": 1,
            "new_archive_bytes_exact": True,
        },
    }
    (primary / "diagnostic.json").write_text(json.dumps(prior), "utf-8")
    try:
        _select_diagnostic_run_directory(tmp_path)
    except FileExistsError as error:
        assert "resources_or_nonpreflight_failure" in str(error)
    else:
        raise AssertionError("resource-consuming prior run was allowed to repeat")


def _fake_archive_run(tmp_path, monkeypatch, payload, evidence, *, geometry_loader, get_error=None):
    from indoria.benchmark import retained_diagnostic

    product_path = tmp_path / "transferred-science.fits"
    product_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    class FakeArchiveClient:
        def __init__(self, *args, **kwargs):
            self.last_evidence = {}
            self.timeout = kwargs["timeout"]

        async def get(self, *args, **kwargs):
            self.last_evidence = evidence.copy()
            if get_error is not None:
                raise get_error
            return product_path, digest, len(payload)

    monkeypatch.setattr(retained_diagnostic, "ArchiveClient", FakeArchiveClient)
    monkeypatch.setattr(retained_diagnostic, "_load_science_geometry", geometry_loader)
    run_dir = tmp_path / "diagnostic-run"
    run_dir.mkdir()
    run = _DiagnosticRun(tmp_path, run_dir, tmp_path / "census.json")
    phase00 = SimpleNamespace(
        raw=tmp_path / "raw",
        cache=tmp_path / "cache",
        network={"product_timeout_seconds": 60, "max_product_bytes": 1024**3},
    )
    return run, phase00, product_path, digest


def test_successful_transfer_then_geometry_failure_charges_bytes_once_and_keeps_evidence(
    tmp_path, monkeypatch
):
    payload = b"bounded science product"
    evidence = {
        "bytes_received": len(payload),
        "cache_hit": False,
        "attempts": [{"attempt": 1, "status": 200, "bytes": len(payload)}],
    }

    def broken_geometry(*args):
        raise ValueError("fixture_wcs_failure")

    run, phase00, _path, _digest = _fake_archive_run(
        tmp_path, monkeypatch, payload, evidence, geometry_loader=broken_geometry
    )
    run.transferred_bytes = MAX_TRANSFER_BYTES - len(payload)

    with pytest.raises(ValueError, match="fixture_wcs_failure"):
        run._archive(phase00, _row(1, 0))

    assert run.transferred_bytes == MAX_TRANSFER_BYTES
    product = next(iter(run.products.values()))
    assert product["status"] == "failed"
    assert product["newly_transferred_bytes"] == len(payload)
    assert product["request_evidence"] == evidence
    assert product["byte_cap_exceeded"] is False
    assert run.record["resources"]["new_archive_bytes"] == MAX_TRANSFER_BYTES


def test_transfer_failure_charges_reported_partial_bytes_once(tmp_path, monkeypatch):
    evidence = {
        "bytes_received": 7,
        "cache_hit": False,
        "attempts": [{"attempt": 1, "status": 503, "bytes": 7, "error": "temporary failure"}],
    }
    run, phase00, _path, _digest = _fake_archive_run(
        tmp_path,
        monkeypatch,
        b"partial",
        evidence,
        geometry_loader=lambda *args: None,
        get_error=RuntimeError("archive_transfer_failure"),
    )
    run.transferred_bytes = 11

    with pytest.raises(RuntimeError, match="archive_transfer_failure"):
        run._archive(phase00, _row(1, 0))

    assert run.transferred_bytes == 18
    product = next(iter(run.products.values()))
    assert product["status"] == "failed"
    assert product["newly_transferred_bytes"] == 7
    assert product["request_evidence"] == evidence
    assert product["byte_cap_exceeded"] is False


def test_successful_transfer_and_geometry_charge_bytes_once(tmp_path, monkeypatch):

    payload = b"valid synthetic product"
    evidence = {
        "bytes_received": len(payload),
        "cache_hit": False,
        "attempts": [{"attempt": 1, "status": 200, "bytes": len(payload)}],
    }
    geometry = SimpleNamespace(
        hdu_index=0,
        height=3080,
        width=3072,
        midpoint_utc=Time("2018-01-01T00:00:00", scale="utc"),
        exptime_seconds=30.0,
        timestamp_evidence={"source_keyword": "OBSJD"},
    )
    run, phase00, path, digest = _fake_archive_run(
        tmp_path,
        monkeypatch,
        payload,
        evidence,
        geometry_loader=lambda *args: geometry,
    )
    run.transferred_bytes = 11

    actual_path, product = run._archive(phase00, _row(1, 0))

    assert actual_path == path
    assert product["status"] == "success"
    assert product["sha256"] == digest
    assert product["size_bytes"] == len(payload)
    assert product["newly_transferred_bytes"] == len(payload)
    assert product["request_evidence"] == evidence
    assert product["fits_geometry"]["selected_image_hdu"] == 0
    assert run.transferred_bytes == 11 + len(payload)


def test_cache_hit_success_does_not_charge_new_archive_bytes(tmp_path, monkeypatch):
    payload = b"cached science product"
    evidence = {"bytes_received": 0, "cache_hit": True, "attempts": []}
    geometry = SimpleNamespace(
        hdu_index=0,
        height=3080,
        width=3072,
        midpoint_utc=Time("2018-01-01T00:00:00", scale="utc"),
        exptime_seconds=30.0,
        timestamp_evidence={"source_keyword": "OBSJD"},
    )
    run, phase00, path, _digest = _fake_archive_run(
        tmp_path,
        monkeypatch,
        payload,
        evidence,
        geometry_loader=lambda *args: geometry,
    )
    run.transferred_bytes = 19

    actual_path, product = run._archive(phase00, _row(1, 0))

    assert actual_path == path
    assert product["status"] == "success"
    assert product["request_evidence"]["cache_hit"] is True
    assert product["newly_transferred_bytes"] == 0
    assert run.transferred_bytes == 19
