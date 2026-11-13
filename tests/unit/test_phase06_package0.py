from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from astropy.io import fits

from indoria.phase06.chronology import EVENT_ORDER, Phase06StageLedger, verify_stage_ledger
from indoria.phase06.contracts import (
    EvidenceStatus,
    EvidenceValue,
    IsolationError,
    ProvenanceError,
    SchemaError,
    StageOrderError,
    angular_delta_deg,
    canonical_sha256,
    safe_file,
    spherical_separation_arcsec,
    validate_member,
    verify_record_digest,
)
from indoria.phase06.feasibility import (
    SyntheticNight,
    _make_images,
    _prediction_corridor,
    _prediction_pixel,
    _slot_predictions,
    _stage2_translated_nulls,
    _synthetic_wcs,
    _wcs_footprint,
    run_package0_feasibility_suite,
)
from indoria.phase06.geometry import (
    FootprintAlternative,
    NullMode,
    Rect,
    SlotPrediction,
    build_time_permutation_trials,
    find_joint_four_shutter_core,
    lattice_offsets,
    select_stage1_null_mode,
    translated_feasible_offsets,
)
from indoria.phase06.horizons import (
    HorizonsContract,
    ResponseState,
    retry_delay_seconds,
    validate_horizons_response,
)
from indoria.phase06.loader import load_product_header, validate_no_links_or_escapes, verify_pair
from indoria.phase06.resources import PHASE06_MEMORY_MAX_BYTES, run_bounded_process_tree
from indoria.provenance.hashing import sha256_file


def _horizons_body(number: int = 1) -> bytes:
    result = (
        f"Target body name: {number} Synthetic\n"
        "$$SOE\n"
        "2020-Jan-01 00:00:00 10.0 20.0 15.0 1.0 0.1 0.2 0.3 0.1 0 0\n"
        "$$EOE"
    )
    return json.dumps({"result": result}, separators=(",", ":")).encode()


def _response_evidence(body: bytes, *, status: str = "complete", **changes) -> dict:
    record = {
        "http_status": 200,
        "request_sha256": "a" * 64,
        "response_sha256": hashlib.sha256(body).hexdigest(),
        "response_size_bytes": len(body),
        "content_length": str(len(body)),
        "media_type": "application/json",
        "status": status,
        "observer": "I41@399",
        "frame": "ICRF",
        "time_scale": "UTC",
        "attempts": [{"status": 200}],
        "overflow": False,
        "truncated": False,
    }
    record.update(changes)
    return record


def _contract() -> HorizonsContract:
    return HorizonsContract(
        object_number=1,
        observer="I41@399",
        frame="ICRF",
        time_scale="UTC",
        requested_times_utc=(datetime(2020, 1, 1, tzinfo=UTC),),
    )


def _ledger_prefix() -> Phase06StageLedger:
    ledger = Phase06StageLedger("fixture", "1" * 64, "2" * 40)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    for ordinal, event_name in enumerate(EVENT_ORDER[:12]):
        digest = canonical_sha256([ordinal, event_name])
        ledger.append(
            event_name,
            timestamp_utc=(start + timedelta(seconds=ordinal + 1))
            .isoformat()
            .replace("+00:00", "Z"),
            input_sha256=digest,
            output_sha256=canonical_sha256([digest, "out"]),
            target_pixels_accessed=event_name == "stage1_search_pixels_opened",
        )
    return ledger


def test_evidence_absence_is_typed_and_malformed_values_fail_closed():
    absent = EvidenceValue(EvidenceStatus.UNAVAILABLE, reason="service_overflow")
    with pytest.raises(ProvenanceError):
        absent.require("Horizons response")
    assert (
        EvidenceValue(EvidenceStatus.COMPLETE_EMPTY, reason="documented empty result").status
        is EvidenceStatus.COMPLETE_EMPTY
    )
    with pytest.raises(SchemaError):
        EvidenceValue(EvidenceStatus.UNAVAILABLE, value=[], reason="missing")
    with pytest.raises(SchemaError):
        EvidenceValue(EvidenceStatus.PRESENT, value=None)


def test_member_schema_covariance_and_coordinate_validation():
    row = {
        "detection_id": "d1",
        "exposure_id": "e1",
        "time_tai_mjd": 59000.0,
        "position_icrs_deg": [359.999, 10.0],
        "covariance_east_north_arcsec2": [[0.2, 0.01], [0.01, 0.3]],
    }
    assert validate_member(row)["position_icrs_deg"] == [359.999, 10.0]
    for change in (
        {"extra": 1},
        {"position_icrs_deg": [360.0, 0.0]},
        {"time_tai_mjd": float("nan")},
        {"covariance_east_north_arcsec2": [[1.0, 2.0], [0.0, 1.0]]},
        {"covariance_east_north_arcsec2": [[1.0, 0.0], [0.0, 0.0]]},
    ):
        with pytest.raises(SchemaError):
            validate_member(row | change)


def test_digest_confinement_hardlink_and_symlink_checks(tmp_path):
    payload = {"schema": 1, "value": "frozen"}
    record = {**payload, "record_sha256": canonical_sha256(payload)}
    assert verify_record_digest(record) == record["record_sha256"]
    with pytest.raises(ProvenanceError):
        verify_record_digest(record, "0" * 64)

    root = tmp_path / "root"
    root.mkdir()
    (root / "ok.txt").write_text("ok")
    assert safe_file(root, "ok.txt").read_text() == "ok"
    with pytest.raises(IsolationError):
        safe_file(root, "../outside")
    (root / "link.txt").symlink_to(root / "ok.txt")
    with pytest.raises(IsolationError):
        safe_file(root, "link.txt")
    (root / "link.txt").unlink()
    os.link(root / "ok.txt", root / "alias.txt")
    with pytest.raises(IsolationError):
        validate_no_links_or_escapes(root, writable=False)


def test_ra_wrap_and_spherical_separation_are_wrap_aware():
    assert angular_delta_deg(0.1, 359.9) == pytest.approx(0.2)
    assert angular_delta_deg(359.9, 0.1) == pytest.approx(-0.2)
    assert spherical_separation_arcsec((359.9, 0.0), (0.1, 0.0)) == pytest.approx(720.0)


def test_product_loader_reads_exact_header_identity_time_and_wcs(tmp_path):
    root = tmp_path / "products"
    root.mkdir()
    identity = ["20200101000000", 1, 1, 1, "zr"]
    products = []
    for kind, suffix in (("science", "sciimg"), ("mask", "mskimg")):
        path = root / f"ztf_20200101000000_000001_zr_c01_o_q1_{suffix}.fits"
        header = fits.Header()
        header["EXPTIME"] = 30.0
        header["OBSJD"] = 2458850.5
        header["OBSMJD"] = 58850.0
        header["FILTER"] = "ZTF_r"
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = 4.5
        header["CRPIX2"] = 4.5
        header["CRVAL1"] = 359.9999
        header["CRVAL2"] = 5.0
        header["CD1_1"] = 30.0 / (3600.0 * np.cos(np.deg2rad(5.0)))
        header["CD1_2"] = 0.0
        header["CD2_1"] = 0.0
        header["CD2_2"] = 30.0 / 3600.0
        header["RADESYS"] = "ICRS"
        if kind == "science":
            header["CCDID"] = 1
            header["QID"] = 1
            data = np.zeros((8, 8), dtype=np.float32)
        else:
            data = np.zeros((8, 8), dtype=np.uint8)
        fits.PrimaryHDU(data=data, header=header).writeto(path)
        digest, size = sha256_file(path)
        products.append(
            load_product_header(
                root,
                {
                    "path": path.name,
                    "sha256": digest,
                    "size_bytes": size,
                    "product_identity": identity,
                    "product_kind": kind,
                    "exposure_id": "e1",
                    "window_id": "w1",
                    "window_ordinal": 0,
                    "exposure_ordinal": 0,
                    "status": "downloaded",
                },
            )
        )
    verify_pair(*products)
    assert products[0].wcs_fingerprint[0] == ("RA---TAN", "DEC--TAN")
    assert len(products[0].wcs_fingerprint[4]) == 4
    assert products[0].midpoint_tai_mjd > products[0].start_tai_mjd
    broken = products[0]
    with pytest.raises(ProvenanceError):
        verify_pair(broken, products[0])


def test_geometry_lattice_deduplication_and_null_mode_choice():
    assert len(lattice_offsets()) == 58_081
    corridor = Rect(-1.0, 1.0, -1.0, 1.0)
    support = Rect(-3.7, 3.7, -3.1, 3.1)
    slots = tuple(
        SlotPrediction(
            slot_id=f"2020-01-01-{i:02d}",
            utc_minutes=i * 10,
            x_arcsec=8 * i * 10 + 0.04 * (i * 10) ** 2,
            y_arcsec=2 * i * 10 - 0.02 * (i * 10) ** 2,
            sigma_arcsec=30,
            search_support=support,
        )
        for i in range(6)
    )
    decision = select_stage1_null_mode(
        target_corridor=corridor,
        support_by_exposure={slot.slot_id: support for slot in slots},
        slots_by_date={"2020-01-01": slots},
        queue_digest="a" * 64,
        psf_fwhm_arcsec=2.5,
    )
    assert decision.mode is NullMode.TIME_PERMUTATION
    assert decision.translated_feasible_count < 10
    assert len(decision.permutation_trials) >= 10
    assert len({trial.trial_id for trial in decision.permutation_trials}) == len(
        decision.permutation_trials
    )
    narrow = Rect(-0.025, 0.025, -0.025, 0.025)
    translated = translated_feasible_offsets(narrow, {slot.slot_id: support for slot in slots})
    assert len(translated) == 20
    assert len(set(translated)) == 20
    assert all(
        not narrow.overlaps(narrow.translated(dx / 3600, dy / 3600)) for dx, dy in translated
    )
    translated_corridors = [narrow.translated(dx / 3600, dy / 3600) for dx, dy in translated]
    assert all(
        not left.overlaps(right)
        for index, left in enumerate(translated_corridors)
        for right in translated_corridors[index + 1 :]
    )
    with pytest.raises(ProvenanceError):
        build_time_permutation_trials(
            {"2020-01-01": (slots[0], slots[0], *slots[2:])},
            queue_digest="a" * 64,
            psf_fwhm_arcsec=2.5,
        )


def test_joint_footprint_core_rejects_duplicate_products_and_requires_quadrants():
    items = (
        FootprintAlternative("a", "p1", 0, 1, 1, Rect(-2, 2, -2, 2)),
        FootprintAlternative("b", "p2", 10, 2, 2, Rect(-2, 2, -2, 2)),
        FootprintAlternative("c", "p3", 20, 3, 3, Rect(-2, 2, -2, 2)),
        FootprintAlternative("d", "p4", 30, 4, 4, Rect(-2, 2, -2, 2)),
    )
    core = find_joint_four_shutter_core(items, Rect(-1, 1, -1, 1))
    assert core is not None and len({item.quadrant for item in core}) == 4
    duplicate = (*items[:3], FootprintAlternative("d", "p3", 30, 4, 4, Rect(-2, 2, -2, 2)))
    with pytest.raises(ProvenanceError):
        find_joint_four_shutter_core(duplicate, Rect(-1, 1, -1, 1))


def test_horizons_raw_response_contract_and_retry_failure_states():
    body = _horizons_body()
    result = validate_horizons_response(body, _response_evidence(body), _contract())
    assert result.status is EvidenceStatus.PRESENT
    assert result.value[0]["coordinate_frame"] == "ICRF"

    overflow = _response_evidence(body, status=ResponseState.OVERFLOW.value, overflow=True)
    assert (
        validate_horizons_response(body, overflow, _contract()).status is EvidenceStatus.UNAVAILABLE
    )
    truncated = _response_evidence(body, status=ResponseState.TRUNCATED.value, truncated=True)
    assert (
        validate_horizons_response(body, truncated, _contract()).status
        is EvidenceStatus.UNAVAILABLE
    )
    failure = _response_evidence(
        body,
        status=ResponseState.SERVICE_FAILURE.value,
        http_status=503,
        attempts=[{"status": 503}],
    )
    assert (
        validate_horizons_response(body, failure, _contract()).status is EvidenceStatus.UNAVAILABLE
    )
    retried = _response_evidence(body, attempts=[{"status": 503}, {"status": 200}])
    assert validate_horizons_response(body, retried, _contract()).status is EvidenceStatus.PRESENT
    with pytest.raises(ProvenanceError):
        validate_horizons_response(body, _response_evidence(body, observer="500@399"), _contract())
    with pytest.raises(ProvenanceError):
        validate_horizons_response(body, _response_evidence(body, frame="J2000"), _contract())
    with pytest.raises(SchemaError):
        validate_horizons_response(
            body, _response_evidence(body, attempts=[{"status": True}]), _contract()
        )
    assert retry_delay_seconds(503, "2.5", attempt=1) == 2.5
    assert retry_delay_seconds(429, "121", attempt=1) is None
    assert retry_delay_seconds(404, "2", attempt=1) is None
    assert retry_delay_seconds(503, "2", attempt=2) is None


def test_stage_ledger_verifies_chronology_and_denies_early_heldback_open():
    ledger = _ledger_prefix()
    digest = canonical_sha256(["stage2-search"])
    start = datetime(2020, 1, 1, tzinfo=UTC)
    ledger.append(
        "stage2_search_pixels_opened",
        timestamp_utc=(start + timedelta(seconds=13)).isoformat().replace("+00:00", "Z"),
        input_sha256=digest,
        output_sha256=canonical_sha256([digest, "search"]),
        target_pixels_accessed=True,
    )
    ledger.append(
        "heldback_pixels_opened",
        timestamp_utc=(start + timedelta(seconds=14)).isoformat().replace("+00:00", "Z"),
        input_sha256=digest,
        output_sha256=canonical_sha256([digest, "heldback"]),
        target_pixels_accessed=True,
        heldback_pixels_accessed=True,
    )
    ledger.append(
        "package0_fixture_complete",
        timestamp_utc=(start + timedelta(seconds=15)).isoformat().replace("+00:00", "Z"),
        input_sha256=digest,
        output_sha256=canonical_sha256([digest, "complete"]),
    )
    assert verify_stage_ledger(ledger.seal())["record_sha256"]
    with pytest.raises(StageOrderError):
        _ledger_prefix().append(
            "heldback_pixels_opened",
            timestamp_utc="2020-01-01T00:00:20Z",
            input_sha256=digest,
            output_sha256=digest,
            target_pixels_accessed=True,
            heldback_pixels_accessed=True,
        )


def test_incomplete_phase06_feasibility_fails_closed_with_review_hold():
    suite = run_package0_feasibility_suite()
    assert suite["status"] == "HOLD"
    assert suite["full_approved_gate_demonstrated"] is False
    assert suite["review_disposition"] == "HOLD_PACKAGE_0_FEASIBILITY"
    fixtures = suite["fixture_variants"]
    wide = fixtures["two_degree_corridor"]
    assert wide["status"] == "blocked_before_acquisition"
    assert wide["product_acquisitions"] == 0
    assert wide["reference_queries"] == 0
    assert wide["declared_corridor"] != wide["actual_image_support"]
    assert fixtures["geometry_common_support_failure"]["product_acquisitions"] == 0
    assert fixtures["geometry_common_support_failure"]["reference_queries"] == 0
    assert fixtures["geometry_common_support_failure"]["status"] == "blocked_before_acquisition"
    assert fixtures["geometry_common_support_failure"][
        "representative_quadrant_width_deg"
    ] == pytest.approx(0.897)
    assert fixtures["geometry_common_support_failure"][
        "representative_quadrant_height_deg"
    ] == pytest.approx(0.899)
    assert fixtures["premature_heldback_access"]["status"] == "heldback_denied_by_ledger"
    assert fixtures["translated_control_geometry_probe"]["status"] == "geometry_only_not_end_to_end"
    assert (
        len(fixtures["translated_control_geometry_probe"]["selected_pairwise_disjoint_placements"])
        >= 10
    )
    assert len(suite["not_demonstrated"]) >= 8


def test_stage2_translated_trials_use_actual_wcs_and_mask_support_without_replacement():
    wcs = _synthetic_wcs()
    times = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)
    support = _wcs_footprint(wcs, (64, 64))
    predictions = _slot_predictions(times, support=support, sigma_arcsec=3.0, slot_prefix="night")
    corridor = _prediction_corridor(predictions)
    offsets = translated_feasible_offsets(
        corridor,
        {slot.slot_id: support for slot in predictions},
        retain=20,
    )
    assert offsets
    images, masks, static_positions, movers = _make_images(
        "2020-01-03", times, wcs, mover_offsets=None
    )
    dx, dy = offsets[0]
    for index, slot in enumerate(predictions):
        px, py = _prediction_pixel(wcs, slot.x_arcsec + dx, slot.y_arcsec + dy)
        masks[index, round(py), round(px)] = True
    night = SyntheticNight(
        date="2020-01-03",
        fields=(101,) * len(times),
        quadrants=(1,) * len(times),
        times_minutes=times,
        predictions=predictions,
        wcs=wcs,
        images=images,
        masks=masks,
        static_positions_xy=static_positions,
        mover_count=movers,
    )
    results, valid_count, censored_count = _stage2_translated_nulls(night)
    assert len(results) == len(offsets)
    assert results[0]["censored"] is True
    assert results[0]["valid_completion"] is False
    assert censored_count >= 1
    assert valid_count < len(results)


def test_process_tree_rss_cgroup_memory_and_fork_allocation_are_measured():
    child = (
        "import os,time\n"
        "pid=os.fork()\n"
        "if pid==0:\n"
        " data=bytearray(64*1024*1024)\n"
        " data[::4096]=b'x'*(len(data)//4096)\n"
        " time.sleep(.35)\n"
        " os._exit(0)\n"
        "os.waitpid(pid,0)\n"
    )
    measurement = run_bounded_process_tree(
        [sys.executable, "-c", child], sample_interval_ms=100, timeout_seconds=10
    )
    assert measurement.exit_code == 0
    assert measurement.enforcement_event is None
    assert measurement.cgroup_memory_max_bytes == PHASE06_MEMORY_MAX_BYTES
    assert measurement.cgroup_memory_swap_max_bytes == 0
    assert measurement.sampled_process_tree_rss_peak_bytes > 64 * 1024**2
    assert measurement.cgroup_memory_peak_bytes > 0
    assert 0 < measurement.sample_interval_ms <= 100
    assert "high-water mark" in measurement.rss_measurement_semantics
    assert "memory.peak" in measurement.cgroup_peak_semantics
    assert "cpu.stat" in measurement.cpu_measurement_semantics
    assert measurement.cpu_seconds > 0
    assert measurement.wall_seconds > 0
    assert "recursively enumerated /proc" in measurement.descendant_inclusion


def test_process_tree_rss_cap_terminates_the_scope():
    child = (
        "import os,time; pid=os.fork(); "
        "data=bytearray(80*1024*1024); data[::4096]=b'x'*(len(data)//4096); "
        "time.sleep(2)"
    )
    measurement = run_bounded_process_tree(
        [sys.executable, "-c", child],
        sample_interval_ms=100,
        sampled_rss_limit_bytes=128 * 1024**2,
        timeout_seconds=10,
    )
    assert measurement.enforcement_event == "sampled_process_tree_rss_cap_exceeded"
    assert measurement.sampled_process_tree_rss_peak_bytes > 128 * 1024**2
    assert measurement.exit_code != 0
    assert measurement.cgroup_memory_max_bytes == PHASE06_MEMORY_MAX_BYTES
    assert measurement.cgroup_memory_swap_max_bytes == 0
