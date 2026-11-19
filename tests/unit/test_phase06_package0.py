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
    SearchResult,
    SyntheticNight,
    _make_images,
    _prediction_corridor,
    _prediction_pixel,
    _slot_predictions,
    _stage2_translated_nulls,
    _synthetic_wcs,
    _wcs_footprint,
    run_package0_feasibility_suite,
    select_first_qualifying_stage1_night,
)
from indoria.phase06.geometry import (
    FootprintAlternative,
    NullMode,
    Rect,
    SlotPrediction,
    build_time_permutation_trials,
    find_joint_four_shutter_core,
    lattice_offsets,
    select_joint_product_set,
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


def test_translated_controls_sort_before_greedy_nonoverlap_selection():
    corridor = Rect(-0.025, 0.025, -0.025, 0.025)
    support = Rect(-3.0, 3.0, -3.0, 3.0)
    selected = translated_feasible_offsets(corridor, {"slot": support})
    assert selected == (
        (-180.0, 0.0),
        (0.0, -180.0),
        (0.0, 180.0),
        (180.0, 0.0),
        (-180.0, -180.0),
        (-180.0, 180.0),
        (180.0, -180.0),
        (180.0, 180.0),
        (-360.0, 0.0),
        (0.0, -360.0),
        (0.0, 360.0),
        (360.0, 0.0),
        (-360.0, -180.0),
        (-360.0, 180.0),
        (-180.0, -360.0),
        (-180.0, 360.0),
        (180.0, -360.0),
        (180.0, 360.0),
        (360.0, -180.0),
        (360.0, 180.0),
    )
    raw_order_selected = []
    raw_order_corridors = []
    for east_index, north_index in lattice_offsets():
        east = 30.0 * east_index
        north = 30.0 * north_index
        if east_index == north_index == 0:
            continue
        shifted = corridor.translated(east / 3600, north / 3600)
        if corridor.overlaps(shifted) or not support.contains(shifted):
            continue
        if any(shifted.overlaps(previous) for previous in raw_order_corridors):
            continue
        raw_order_selected.append((east, north))
        raw_order_corridors.append(shifted)
        if len(raw_order_selected) == 20:
            break
    assert tuple(raw_order_selected) != selected
    assert len(selected) == 20
    corridors = [corridor.translated(east / 3600, north / 3600) for east, north in selected]
    assert all(not corridor.overlaps(item) for item in corridors)
    assert all(
        not left.overlaps(right)
        for index, left in enumerate(corridors)
        for right in corridors[index + 1 :]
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


def test_joint_product_selector_applies_pair_cap_common_support_and_expansion():
    alternatives = []
    corridors = {}
    for shutter in range(6):
        shutter_id = f"s{shutter}"
        corridors[shutter_id] = Rect(-1.0, 1.0, -1.0, 1.0)
        for quadrant, (dx, dy) in enumerate(
            ((-0.14, -0.08), (0.12, -0.05), (-0.08, 0.13), (0.14, 0.1)), start=1
        ):
            alternatives.append(
                FootprintAlternative(
                    shutter_id,
                    f"p{shutter:02d}-q{quadrant}",
                    shutter * 15.0,
                    100 + shutter + (quadrant % 2),
                    quadrant,
                    Rect(dx - 0.45, dx + 0.45, dy - 0.45, dy + 0.45),
                )
            )
    alternatives.extend(
        [
            FootprintAlternative("s0", "late-s0", 500.0, 300, 1, Rect(-0.4, 0.4, -0.4, 0.4)),
            FootprintAlternative("s1", "late-s1", 501.0, 301, 2, Rect(-0.4, 0.4, -0.4, 0.4)),
        ]
    )
    selected = select_joint_product_set(
        tuple(alternatives),
        corridors,
        reference_midpoint_minutes=37.5,
        first_pair_cap=24,
        retained_core_cap=8,
        extra_shutters=2,
    )
    assert selected is not None
    assert selected.core_count > 0
    assert len(selected.ranked_core_ids) == 8
    assert len(selected.products) == 6
    assert len({item.shutter_id for item in selected.products}) == 6
    assert len(selected.supported_by_shutter) == 6
    assert selected.core_count <= 10_626
    assert selected.candidate_pairs_considered == 24
    assert all(not item.product_id.startswith("late-") for item in selected.products)
    no_support = tuple(
        FootprintAlternative(
            f"x{index}",
            f"x-product-{index}",
            index * 15.0,
            200 + index,
            (index % 4) + 1,
            Rect(index * 2.0, index * 2.0 + 0.8, 0.0, 0.8),
        )
        for index in range(6)
    )
    assert (
        select_joint_product_set(
            no_support,
            {f"x{index}": Rect(-1.0, 1.0, -1.0, 1.0) for index in range(6)},
            reference_midpoint_minutes=0.0,
        )
        is None
    )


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


def test_stage1_all_night_order_keeps_every_link_and_stops_at_k_overflow():
    def result(link_count: int) -> SearchResult:
        links = tuple(
            {
                "hypothesis_id": f"hypothesis-{index}",
                "member_shutter_ids": [f"s{index}-a", f"s{index}-b"],
                "member_frames": [0, 2],
            }
            for index in range(link_count)
        )
        return SearchResult(
            complete=True,
            links=links,
            peaks_per_exposure=((),),
            templates_attempted=8,
            maxima_per_exposure=(0,),
            hypotheses_evaluated=0,
            overflow_exposures=(),
            censored_exposures=(),
            static_raw_snr=0.0,
            static_difference_snr=0.0,
        )

    original_mid = datetime(2020, 1, 10, 12, tzinfo=UTC)
    selected = select_first_qualifying_stage1_night(
        {"2020-01-09": result(3), "2020-01-11": result(1)},
        {
            "2020-01-09": original_mid - timedelta(days=1),
            "2020-01-11": original_mid + timedelta(days=1),
        },
        original_midpoint_utc=original_mid,
    )
    assert selected["qualifying_dates"] == ["2020-01-09", "2020-01-11"]
    assert selected["selected_date"] == "2020-01-09"
    assert len(selected["links"]) == 3
    assert selected["status"] == "ambiguous_overflow"


def test_full_phase06_sequential_fixture_physical_path_holds_only_on_stage1_controls():
    suite = run_package0_feasibility_suite()
    assert suite["status"] == "HOLD"
    assert suite["full_approved_gate_demonstrated"] is False
    assert suite["review_disposition"] == "HOLD_PACKAGE_0_FEASIBILITY"
    assert suite["offline"] is True
    assert suite["network_requests"] == 0
    assert suite["candidate_data_access"] is False
    refit = suite["approved_seeded_physical_refit"]
    # All-member Stage-I links: the physical refit completes with no unresolved seed.
    assert refit["status"] == "passed"
    membership = refit["stage1_link_membership"]
    assert membership["selected_link_member_count"] == 6
    assert membership["stage1_fit_measurement_count"] == 10
    assert all(
        link["member_count_after"] == 6 and link["member_count_retired_rule"] == 2
        for links in membership["per_date"].values()
        for link in links
    )
    assert refit["original_family"]["resolutions"]["128"]["cells"] == 128 * 128
    assert refit["original_family"]["resolutions"]["256"]["cells"] == 256 * 256
    assert refit["stage1_link"]["ranks"] == [6]
    assert refit["stage1_link"]["unresolved_seeds"] == 0
    assert refit["stage1_link"]["retained_supported_modes"] > 0
    assert refit["stage2_prediction"]["within_two_degree_corridor"] is True
    assert refit["post_seal_truth_firewall"]["passed"] is True
    assert refit["stage2_common_physical_modes"]["count"] > 0
    # The approved Stage-I control rule is applied unchanged and cannot be satisfied.
    control = refit["stage1_control_decision"]
    assert control["controls_feasible"] is False and control["mode"] == "stop"
    geometry_diagnosis = control["null_geometry_diagnosis"]
    for per_date in geometry_diagnosis["per_date"].values():
        for support in per_date.values():
            counts = support["derangement_classification"]
            # The corrected per-mode uncertainty union changes which counterfactual
            # derangements fit qualified support. Null effectiveness and the required valid
            # control count remain unchanged; impossible mappings may now fall in either
            # non-valid category rather than only "both".
            assert counts["valid"] == 0 and counts["support_only"] == 0
            assert sum(counts.values()) == support["derangement_count"]
    assert any("null controls infeasible" in item for item in suite["full_gate_blockers"])
    assert suite["positive"]["strengthened_eligibility"] is False
    assert suite["positive"]["stage2_unique_common_link_under_approved_physics"] is True
    assert refit["synthetic_mover"]["name"].startswith("physical_bound")
    assert suite["synthetic_truth_firewall"]["passed"] is True
    for key in (
        "search_visible_digest_unchanged_after_latent_metadata_perturbation",
        "search_result_digest_unchanged_after_latent_metadata_perturbation",
        "queue_identity_unchanged_after_latent_metadata_perturbation",
        "predictions_unchanged_after_latent_metadata_perturbation",
        "generated_image_bytes_unchanged_after_latent_metadata_perturbation",
    ):
        assert suite["synthetic_truth_firewall"][key] is True
    # The retired tangent-plane fixture is a regression guard only and never counts.
    guard = suite["regression_guard_legacy_tangent_plane_fixture"]
    assert guard["diagnostic_only"] is True
    geometry = guard["detector_geometry"]
    assert geometry["shape_yx"] == [3072, 3080]
    assert geometry["native_scale_arcsec_pixel"] == pytest.approx(1.0124)
    assert 0.882 <= geometry["tangent_footprint_width_deg"] <= 0.912
    assert 0.884 <= geometry["tangent_footprint_height_deg"] <= 0.915
    assert geometry["local_pixel_backed_cutout_shape"] == [512, 512]
    assert geometry["products_have_independent_wcs_masks_times_fields_quadrants"] is True
    assert all(value > 1 for value in geometry["distinct_footprint_count_by_date"].values())
    positive = guard["positive"]
    assert positive["original_measured_member_count"] == 4
    assert positive["original_nonmember_diagnostic_measurement_count"] == 2
    assert positive["stage1_candidate_dates"] == ["2020-01-09", "2020-01-11"]
    assert positive["first_qualifying_date"] == positive["stage1_qualifying_dates"][0]
    assert set(positive["all_night_link_counts"]) == {"2020-01-09", "2020-01-11"}
    assert positive["all_night_link_counts"][positive["first_qualifying_date"]] >= 1
    assert (
        positive["stage1_selected_k_count"]
        == positive["all_night_link_counts"][positive["first_qualifying_date"]]
    )
    assert positive["stage1_null_mode"] == "time_permutation"
    assert positive["translated_control_count"] < 10
    assert positive["valid_time_permutation_trials"] >= 10
    assert positive["comparable_null_links"] == 0
    assert positive["stage2_prediction_fit_uses_measured_original_and_stage1"] is True
    assert positive["stage2_prediction_refit_model"] == (
        "legacy tangent-plane diagnostic; not approved physical evidence"
    )
    assert positive["stage2_prediction_sealed_before_products"] is True
    assert positive["stage2_prediction_independent_of_perturbed_latent_truth"] is True
    assert positive["stage2_opposite_time_side"] is True
    assert positive["stage2_offset_hours"] == (
        46 if positive["first_qualifying_date"] == "2020-01-09" else -46
    )
    assert positive["stage2_search_links"] == 1
    assert positive["stage2_controls_valid"] >= 10
    assert positive["stage2_control_false_links"] == 0
    assert positive["stage2_diagnostic_common_link_under_tangent_plane_model"] is True
    assert positive["stage2_unique_common_link_under_approved_physics"] is False
    assert positive["strengthened_eligibility"] is False
    assert positive["full_stage_ledger_events"] == len(EVENT_ORDER)
    for selection in positive["joint_product_selection"].values():
        assert selection["candidate_pairs_considered"] == 24
        assert selection["core_count"] <= 10_626
        assert selection["retained_best_eight"] == 8
        assert selection["expanded_sets"] == 8
        assert selection["supported_shutters"] >= 4
        assert len(selection["fields"]) > 1
        assert len(selection["quadrants"]) > 1
    gaia = positive["gaia_calibration"]
    assert gaia["all_passed"] is True
    assert gaia["fit_counts"] == [32]
    assert gaia["holdout_counts"] == [16]
    assert gaia["all_full_rank"] is True
    assert gaia["all_fit_hulls_contain_evaluation"] is True
    assert gaia["all_holdout_hulls_contain_evaluation"] is True
    assert gaia["minimum_fit_count_by_quadrant"] >= 3
    assert gaia["minimum_holdout_count_by_quadrant"] >= 2
    negative = guard["negative_variants"]
    assert negative["translated_control_end_to_end"]["passes"] is True
    assert negative["translated_control_end_to_end"]["control_mask_hole_censored"] is True
    assert negative["translated_control_end_to_end"]["nights_replayed_per_trial"] == [
        "2020-01-09",
        "2020-01-11",
    ]
    assert (
        negative["translated_control_end_to_end"]["first_qualifying_date_selection_replayed"]
        is True
    )
    assert negative["fewer_than_ten_both_modes"]["strengthened_withheld"] is True
    assert (
        negative["no_common_support_fails_before_acquisition"]["status"]
        == "failed_before_acquisition"
    )
    assert negative["static_contaminant"]["passes"] is True
    assert negative["k_overflow"]["passes"] is True
    assert negative["k_overflow"]["selected_first_qualifying_date"] == "2020-01-09"
    assert negative["k_overflow"]["stage2_opened"] is False
    assert negative["reference_starvation"]["passes"] is True
    assert negative["heldback_decoy"]["passes"] is True
    assert negative["maxima_overflow"]["passes"] is True
    assert negative["premature_heldback_access"]["denied"] is True
    assert negative["mask_hole"]["censored_exposure_count"] >= 1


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
