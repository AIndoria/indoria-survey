from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from indoria.benchmark.retained_diagnostic import (
    MAX_MOTION_ARCSEC_PER_MIN,
    MAX_UNIQUE_SCIENCE_PRODUCTS,
    MIN_REQUEST_INTERVAL_SECONDS,
    ROI_MARGIN_PIXELS,
    ROI_PIXELS,
    DiagnosticResourceError,
    ScienceGeometry,
    _DiagnosticRun,
    _roi_geometry,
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
        "truth_uncertainty_missing_or_above_one_arcsec" in failed_uncertainty["eligibility_reasons"]
    )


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
