"""The study-only geometry path must reproduce the pixel fixture's sealed metadata inputs."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from indoria.phase06.contracts import canonical_sha256
from indoria.phase06.geometry import Rect
from indoria.phase06.initial_modes import InitialModePrediction
from indoria.phase06.mosaic_fixture import (
    _canonical_reference_rows,
    _fixture_footprint_alternatives,
    _json_compatible,
    _make_night_products,
    _slot_predictions_from_union,
    _stage1_ensemble_bundle,
    geometry_only_stage1_metadata,
)


def _selector_record(selector):
    return {
        "mode": selector.mode.value,
        "translated_offsets_arcsec": [list(value) for value in selector.translated_offsets_arcsec],
        "permutation_trial_ids": [trial.trial_id for trial in selector.permutation_trials],
        "decision_sha256": selector.decision_sha256,
        "translated_feasible_count": selector.translated_feasible_count,
        "valid_permutation_count": selector.valid_permutation_count,
        "stop_reason": selector.stop_reason,
    }


def test_geometry_only_study_path_matches_fixture_metadata_and_selector():
    from indoria.phase06.geometry import select_stage1_null_mode

    date = "2026-09-14"
    day_offset = -1
    origin_time = datetime(2026, 9, 15, 12, tzinfo=UTC)
    origin = (359.9999, 5.0)
    local_times = (-30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
    centers = tuple((index * 0.75, index * -0.2) for index in range(6))
    nominal = tuple(np.mean(np.asarray(centers), axis=0).tolist())
    covariance = np.repeat(np.eye(2)[None, None, :, :] * 0.25, 6, axis=1)
    prediction = InitialModePrediction(
        mode_ids=("i:100:100",),
        mode_status=("ok",),
        epochs_tai=(),
        centers_arcsec=np.asarray(centers, dtype=np.float64)[None, :, :],
        linear_covariance_arcsec2=covariance,
        covariance_arcsec2=covariance,
        outward_scale=np.ones((1, 6)),
        available=np.ones((1, 6), dtype=bool),
        cpu_seconds=0.0,
    )
    family_union = {
        "status": "certified",
        "within_two_degree_corridor": True,
        "slots": [{"center_arcsec": list(point), "radius_arcsec": 6.0} for point in centers],
    }
    fixture_generated = _make_night_products(
        date=date,
        day_offset=day_offset,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=nominal,
        latent_positions_arcsec=centers,
        search_seed_positions_arcsec=centers,
        plant_mover=False,
        local_times=local_times,
    )
    fixture = fixture_generated.search_fixture
    geometry = geometry_only_stage1_metadata(
        date=date,
        day_offset=day_offset,
        origin_time=origin_time,
        origin_ra_dec=origin,
        nominal_center_arcsec=nominal,
        search_seed_positions_arcsec=centers,
        family_union=family_union,
        mode_prediction=prediction,
        local_times=local_times,
    )

    expected_alternatives = _fixture_footprint_alternatives(
        date, origin, nominal, local_times=local_times
    )
    assert geometry["candidate_alternatives"] == [
        {
            "product_id": alternative.product_id,
            "shutter_id": alternative.shutter_id,
            "field_id": alternative.field_id,
            "quadrant": alternative.quadrant,
            "utc_midpoint_minutes": alternative.utc_midpoint_minutes,
            "footprint": alternative.footprint.as_json(),
        }
        for alternative in expected_alternatives
    ]
    assert geometry["selected_product_ids"] == list(fixture.selected_product_ids)
    assert geometry["selection_core_count"] == fixture.selection_core_count
    assert geometry["ranked_core_ids"] == [list(value) for value in fixture.ranked_core_ids]
    assert geometry["candidate_pairs_considered"] == fixture.candidate_pairs_considered
    assert geometry["expanded_set_count"] == fixture.expanded_set_count
    assert geometry["common_wcs"] == fixture.night.wcs.to_header(relax=True).tostring()
    assert geometry["mask_shape"] == list(fixture.night.masks.shape)
    assert (
        geometry["mask_sha256"]
        == hashlib.sha256(
            np.ascontiguousarray(fixture.night.masks, dtype=np.bool_).tobytes()
        ).hexdigest()
    )
    expected_support = fixture.night.predictions[0].search_support
    assert geometry["support"] == expected_support.as_json()
    assert geometry["calibration_passed"] == all(item.passed for item in fixture.calibration)

    fixture_products = []
    for product, calibration in zip(fixture.products, fixture.calibration, strict=True):
        fixture_products.append(
            {
                "product_id": product.product_id,
                "shutter_id": product.shutter_id,
                "field_id": product.field_id,
                "quadrant": product.quadrant,
                "midpoint_utc": product.midpoint_utc.isoformat(),
                "detector_wcs": product.detector_wcs.to_header(relax=True).tostring(),
                "detector_footprint": product.footprint.as_json(),
                "crop_wcs": product.crop_wcs.to_header(relax=True).tostring(),
                "reference_source_ids": [row["source_id"] for row in product.reference_rows],
                "reference_rows_sha256": canonical_sha256(
                    _canonical_reference_rows(product.reference_rows)
                ),
                "calibration": _json_compatible(calibration.__dict__),
            }
        )
    assert geometry["products"] == fixture_products

    expected_slots, expected_nominal = _slot_predictions_from_union(
        date, local_times, family_union, expected_support
    )
    assert geometry["slot_predictions"] == [row.canonical() for row in expected_slots]
    expected_bundle = _stage1_ensemble_bundle(date, prediction, expected_nominal, expected_slots)
    assert geometry["mode_bundle_sha256"] == expected_bundle.digest()
    support_by_exposure = {
        row.slot_id: row.search_support for row in expected_slots if row.search_support is not None
    }
    expected_selector = select_stage1_null_mode(
        target_corridor=Rect(-1.0, 1.0, -1.0, 1.0),
        support_by_exposure=support_by_exposure,
        slots_by_date={date: expected_slots},
        queue_digest=canonical_sha256([list(fixture.selected_product_ids)]),
        psf_fwhm_arcsec=2.5,
        ensembles={date: expected_bundle},
    )
    assert geometry["null_selector"] == _selector_record(expected_selector)

    assert [item["utc_midpoint_minutes"] for item in geometry["candidate_alternatives"][:4]] == [
        -30.0,
        -30.0,
        -30.0,
        -30.0,
    ]
    assert [item[1] for item in geometry["slot_predictions"]] == list(local_times)
    for product in geometry["products"]:
        shutter = int(product["shutter_id"].rsplit("s", 1)[1])
        expected_midpoint = origin_time + timedelta(days=day_offset, minutes=local_times[shutter])
        assert product["midpoint_utc"] == expected_midpoint.isoformat()

    fixture_evidence = {
        "candidate_alternatives": [
            {
                "product_id": item.product_id,
                "shutter_id": item.shutter_id,
                "field_id": item.field_id,
                "quadrant": item.quadrant,
                "utc_midpoint_minutes": item.utc_midpoint_minutes,
                "footprint": item.footprint.as_json(),
            }
            for item in expected_alternatives
        ],
        "selected_product_ids": list(fixture.selected_product_ids),
        "selection_core_count": fixture.selection_core_count,
        "ranked_core_ids": [list(value) for value in fixture.ranked_core_ids],
        "candidate_pairs_considered": fixture.candidate_pairs_considered,
        "expanded_set_count": fixture.expanded_set_count,
        "common_wcs": fixture.night.wcs.to_header(relax=True).tostring(),
        "mask_shape": list(fixture.night.masks.shape),
        "mask_sha256": hashlib.sha256(
            np.ascontiguousarray(fixture.night.masks, dtype=np.bool_).tobytes()
        ).hexdigest(),
        "support": fixture.night.predictions[0].search_support.as_json(),
        "calibration_passed": all(item.passed for item in fixture.calibration),
        "products": fixture_products,
        "slot_predictions": [row.canonical() for row in expected_slots],
        "mode_bundle_sha256": expected_bundle.digest(),
        "null_selector": _selector_record(expected_selector),
    }
    geometry_evidence = {
        key: geometry[key]
        for key in (
            "candidate_alternatives",
            "selected_product_ids",
            "selection_core_count",
            "ranked_core_ids",
            "candidate_pairs_considered",
            "expanded_set_count",
            "common_wcs",
            "mask_shape",
            "mask_sha256",
            "support",
            "calibration_passed",
            "products",
            "slot_predictions",
            "mode_bundle_sha256",
            "null_selector",
        )
    }
    assert fixture_evidence == geometry_evidence
    payload = {
        "schema": "phase06-package0-geometry-parity-regression-v1",
        "scene": {
            "date": date,
            "day_offset": day_offset,
            "origin_time": origin_time.isoformat(),
            "origin_ra_dec": list(origin),
            "local_times_minutes": list(local_times),
            "search_visible_centers_arcsec": [list(row) for row in centers],
            "plant_mover": False,
        },
        "fixture_and_geometry_outputs_identical": True,
        "outputs": fixture_evidence,
    }
    destination = os.environ.get("PHASE06_GEOMETRY_PARITY_EVIDENCE")
    if destination:
        digest = canonical_sha256(payload)
        artifact = {"payload": payload, "payload_sha256": digest}
        Path(destination).write_text(
            json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
