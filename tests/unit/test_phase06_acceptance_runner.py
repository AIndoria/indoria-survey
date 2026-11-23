"""Dedicated acceptance entrypoint: explicit sealed inputs, no historical-mover default.

Toy identities only. The committed acceptance seed is never evaluated here.
"""

from __future__ import annotations

import ast
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

import indoria.phase06.acceptance_truth as at
import indoria.phase06.mosaic_fixture as mf
import indoria.phase06.physical_truth as pt
from indoria.phase06.null_feasibility_truth import ORIGINAL_MINUTES, _epoch_utc

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/indoria/phase06"
APPROVAL = "ab" * 32  # toy reviewer-approval record hash
AMENDED = "9a" * 32  # toy amended-freeze approval hash (engineering only)
FROZEN = {
    "implementation_commit": "toy-commit",
    "freeze_package_sha256": "cd" * 32,
    "uv_lock_sha256": "ef" * 32,
    "assets_manifest_sha256": "12" * 32,
}


@pytest.fixture(scope="module")
def assets():
    return mf.open_package0_assets()


@pytest.fixture(scope="module")
def sealed(assets):
    """A toy selection, its layout and its measurement realization (toy identity only)."""

    for k in range(12):
        identity = f"toy-acceptance-runner-{k}-not-the-acceptance-seed"
        selection = at.select_acceptance_truth(identity, assets)
        if selection.status == "selected":
            break
    else:  # pragma: no cover
        pytest.skip("no toy identity selected a truth")
    layout = at.scene_layout(selection.orientation["orientation"], assets)
    matrix = at.measurement_noise_matrix(identity)
    scene_truth = pt.SealedStateTruth(
        selection.truth.state, layout.boresight_ra_dec_deg, at.ACCEPTANCE_ORIGIN_TIME, assets
    )
    measurement = at.build_original_measurement_realization(
        identity,
        selection.truth.truth_record["state_sha256"],
        scene_truth.offsets_arcsec(tuple(ORIGINAL_MINUTES)),
        matrix,
    )
    return identity, selection, layout, measurement


def _scene(sealed, assets):
    _, selection, layout, measurement = sealed
    return mf.build_acceptance_scene(
        selection, layout, measurement, reviewer_approval_sha256=APPROVAL,
        amended_reviewer_approval_sha256=AMENDED, frozen_identities=FROZEN, assets=assets,
    )  # fmt: skip


# 1 -------------------------------------------------------- selected physical state, not the mover
def test_runner_scene_renders_the_selected_physical_state_not_the_historical_mover(sealed, assets):
    _, selection, layout, _ = sealed
    scene = _scene(sealed, assets)
    assert scene.role == "full_product_acceptance"
    assert scene.truth_evidence["historical_mover_used"] is False
    assert (
        scene.truth_evidence["truth_state_sha256"] == selection.truth.truth_record["state_sha256"]
    )
    # the rendered track is the selected truth's own propagated direction at the original epochs
    origin = SkyCoord(
        ra=layout.boresight_ra_dec_deg[0] * u.deg, dec=layout.boresight_ra_dec_deg[1] * u.deg
    )
    for minute, direction in zip(ORIGINAL_MINUTES, selection.truth.directions_icrs, strict=True):
        point = SkyCoord(
            ra=math.degrees(math.atan2(direction[1], direction[0])) % 360.0 * u.deg,
            dec=math.degrees(math.asin(direction[2])) * u.deg,
        )
        east, north = origin.spherical_offsets_to(point)
        got = scene.trajectory(minute)
        assert got[0] == pytest.approx(east.to_value(u.arcsec), abs=2e-3)
        assert got[1] == pytest.approx(north.to_value(u.arcsec), abs=2e-3)
    # and it is not the historical diagnostic mover's track
    historical = _historical(assets)
    assert scene.trajectory(-30.0) != pytest.approx(historical.trajectory(-30.0), abs=1.0)


def _historical(assets):
    return mf._historical_diagnostic_scene(assets)


# 2 -------------------------------------------------------- origin equals the sealed boresight
def test_scene_origin_is_the_sealed_orientation_boresight(sealed, assets):
    _, selection, layout, _ = sealed
    scene = _scene(sealed, assets)
    assert scene.origin == tuple(layout.boresight_ra_dec_deg)
    assert scene.origin != (359.9999, 5.0)
    assert scene.truth_evidence["scene_boresight_ra_dec_deg"] == list(layout.boresight_ra_dec_deg)
    assert layout.digest() == selection.layout_sha256
    # a fixture minute is exactly REFERENCE_UTC + minutes under the acceptance origin_time
    for minute in (-30.0, 45.0, 1440.0 - 37.5, -2760.0 + 7.5):
        delta = pt.physical_epoch(scene.origin_time, minute) - _epoch_utc(minute)
        assert abs(delta.to_value("sec")) < 1e-6


# 3 -------------------------------------------------------- changing the historical mover is inert
def test_changing_the_historical_mover_has_no_effect_on_acceptance_inputs(
    sealed, assets, monkeypatch
):
    baseline = _scene(sealed, assets)
    base_track = [baseline.trajectory(m) for m in (-30.0, 0.0, 45.0, 1440.0)]
    base_seed = baseline.original_search_positions(tuple(7.5 + 15 * i - 37.5 for i in range(6)), ())

    def boom(*args, **kwargs):
        raise AssertionError("the historical mover must not be touched by the acceptance path")

    monkeypatch.setattr(pt, "MOVER_SPECIFICATION", {"poisoned": True})
    monkeypatch.setattr(mf, "MOVER_SPECIFICATION", {"poisoned": True})
    monkeypatch.setattr(mf, "PhysicalMoverTruth", boom)
    monkeypatch.setattr(pt, "PhysicalMoverTruth", boom)
    monkeypatch.setattr(mf, "_simulate_phase05_measurements", boom)
    again = _scene(sealed, assets)
    assert [again.trajectory(m) for m in (-30.0, 0.0, 45.0, 1440.0)] == base_track
    assert again.original_search_positions(tuple(7.5 + 15 * i - 37.5 for i in range(6)), ()) == (
        base_seed
    )
    assert again.truth_evidence == baseline.truth_evidence


def test_acceptance_code_path_contains_no_historical_fallback():
    source = (SRC / "mosaic_fixture.py").read_text()
    start = source.index("class AcceptanceInputError")
    end = source.index("def _run_legacy_tangent_plane_diagnostic_fixture(")
    entry = source[start:end]
    for forbidden in ("PhysicalMoverTruth", "MOVER_SPECIFICATION", "6005", "359.9999",
                      "_historical_diagnostic_scene", "_simulate_phase05_measurements"):  # fmt: skip
        assert forbidden not in entry, forbidden
    core_start = source.index("def _run_full_sequential_feasibility(")
    core = source[core_start : source.index("class AcceptanceInputError")]
    for forbidden in ("PhysicalMoverTruth", "6005", "359.9999", "SealedStateTruth",
                      "AcceptanceTruthSelection", "truth.state", "MOVER_SPECIFICATION"):  # fmt: skip
        assert forbidden not in core, forbidden
    # the sequential core takes the scene as a required positional input
    tree = ast.parse(source)
    core_def = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_full_sequential_feasibility"
    )  # fmt: skip
    assert [arg.arg for arg in core_def.args.args] == ["assets", "scene"]
    assert not core_def.args.defaults


# 4, 5 -------------------------------------------------------- frozen measurement stream, determinism
def test_measurements_use_the_frozen_stream_and_reproduce_exactly(sealed, assets):
    identity, selection, layout, measurement = sealed
    assert measurement.noise_integer_matrix == at.measurement_noise_matrix(identity)
    assert measurement.sigma_arcsec == 0.25
    truth = pt.SealedStateTruth(
        selection.truth.state, layout.boresight_ra_dec_deg, at.ACCEPTANCE_ORIGIN_TIME, assets
    ).offsets_arcsec(tuple(ORIGINAL_MINUTES))
    noise = np.asarray(measurement.noise_integer_matrix, dtype=float) * 1e-12 * 0.25
    for index in range(4):
        assert measurement.east_arcsec[index] == truth[index][0] + noise[index, 0]
        assert measurement.north_arcsec[index] == truth[index][1] + noise[index, 1]
    # not the historical seed-6005 stream
    historical = mf._simulate_phase05_measurements(
        tuple(ORIGINAL_MINUTES), truth, seed=6005, sigma_arcsec=0.25
    )
    historical_noise = historical.east_arcsec - np.asarray([p[0] for p in truth])
    assert not np.allclose(historical_noise, noise[:, 0], atol=1e-9)
    # byte/digest-identical on rebuild
    rebuilt = at.build_original_measurement_realization(
        identity, selection.truth.truth_record["state_sha256"], truth,
        at.measurement_noise_matrix(identity),
    )  # fmt: skip
    assert rebuilt == measurement and rebuilt.table_sha256 == measurement.table_sha256
    first = _scene(sealed, assets)
    second = _scene(sealed, assets)
    minutes = tuple(7.5 + 15 * i - 37.5 for i in range(6))
    assert first.original_search_positions(minutes, ()) == second.original_search_positions(
        minutes, ()
    )
    # search-visible record carries no truth identity or noise decomposition
    visible = measurement.search_visible_record()
    assert set(visible) == {"minutes", "east_arcsec", "north_arcsec", "sigma_arcsec"}
    # the six-shutter seeds are the measurements at members and interpolations between them
    seeds = first.original_search_positions(minutes, ())
    assert seeds[0] == (measurement.east_arcsec[0], measurement.north_arcsec[0])
    assert seeds[1] == (measurement.east_arcsec[1], measurement.north_arcsec[1])
    assert seeds[4] == (measurement.east_arcsec[2], measurement.north_arcsec[2])
    assert seeds[5] == (measurement.east_arcsec[3], measurement.north_arcsec[3])


def test_measurement_constructor_is_strict():
    with pytest.raises(ValueError):
        at.build_original_measurement_realization("t", "s", ((0.0, 0.0),) * 3, ((0, 0),) * 4)
    with pytest.raises(ValueError):
        at.build_original_measurement_realization(
            "t", "s", ((0.0, 0.0),) * 4, ((0, 0),) * 4, sigma_arcsec=0.3
        )


def test_stream_salts_reach_the_image_and_reference_generators(monkeypatch):
    captured = []

    class Stop(Exception):
        pass

    def spy(seed):
        captured.append(seed)
        raise Stop

    monkeypatch.setattr(mf, "native_noise_image", spy)
    alternative = mf._fixture_footprint_alternatives("2026-09-14", (10.0, 5.0), (0.0, 0.0))[0]
    for salt in (0, 12345):
        with pytest.raises(Stop):
            mf._make_full_product(
                alternative, midpoint_utc=datetime(2026, 9, 14, 12, tzinfo=UTC),
                origin_ra_dec=(10.0, 5.0), pointing_center_arcsec=(0.0, 0.0),
                calibration_center_arcsec=(0.0, 0.0), target_offset_arcsec=(0.0, 0.0),
                seed=777, image_salt=salt,
            )  # fmt: skip
    assert captured == [777, 777 ^ 12345]
    plain = mf._full_reference_grid((10.0, 5.0), (0.0, 0.0), "2026-09-14-f200-q1-s0")
    salted = mf._full_reference_grid((10.0, 5.0), (0.0, 0.0), "2026-09-14-f200-q1-s0", 99)
    zero = mf._full_reference_grid((10.0, 5.0), (0.0, 0.0), "2026-09-14-f200-q1-s0", 0)
    assert plain == zero and plain != salted


# 6, 7 -------------------------------------------------------- exact detector-WCS original coverage
def _offset_vector(origin, east_deg, north_deg):
    point = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg).spherical_offsets_by(
        east_deg * u.deg, north_deg * u.deg
    )
    return np.asarray(point.cartesian.xyz.value)


def _stub_directions(layout, original_offset_deg):
    """Directions: original epochs at a chosen offset; other dates exactly at their pointing."""

    origin = layout.boresight_ra_dec_deg
    center = SkyCoord(ra=origin[0] * u.deg, dec=origin[1] * u.deg)
    axis = np.asarray(layout.motion_axis_icrs)

    def directions(truth, minutes, assets_):
        if len(minutes) == 4:
            return [_offset_vector(origin, *original_offset_deg)] * 4
        shift = math.radians(layout.nominal_rate_deg_day * float(np.mean(minutes)) / 1440.0)
        pointing = np.asarray(center.cartesian.xyz.value) + shift * axis
        return [pointing / np.linalg.norm(pointing)] * len(minutes)

    return directions


def test_original_coverage_uses_exact_detector_footprints_not_the_old_circle(
    sealed, assets, monkeypatch
):
    _, selection, layout, _ = sealed
    erosion_deg = at.EDGE_EROSION_ARCSEC / 3600.0
    alternatives = mf._fixture_footprint_alternatives(
        "2026-09-15", layout.boresight_ra_dec_deg, (0.0, 0.0), local_times=at.LOCAL_TIMES_MIN
    )
    # a point inside an eroded quadrant footprint but outside the old 0.43 deg - erosion circle
    inside = (0.47, 0.0)
    assert math.hypot(*inside) > 0.43 - erosion_deg
    assert at.point_in_eroded_roster(alternatives, "2026-09-15-s0", *inside)
    assert not at.point_in_eroded_roster(alternatives, "2026-09-15-s0", 0.60, 0.0)
    # the erosion is applied to the footprint edge
    rect = alternatives[0].footprint
    assert not at.point_in_eroded_roster(
        (alternatives[0],), alternatives[0].shutter_id, rect.x_max_deg - 0.5 * erosion_deg, 0.0
    )
    # the full predicate no longer falsely rejects it...
    monkeypatch.setattr(at, "_directions_at", _stub_directions(layout, inside))
    assert at.raw_footprint_predicate(selection.truth, layout, assets) == (True, None)
    # ...and still rejects a point outside every eroded footprint, with the typed reason
    monkeypatch.setattr(at, "_directions_at", _stub_directions(layout, (0.60, 0.0)))
    ok, reason = at.raw_footprint_predicate(selection.truth, layout, assets)
    assert not ok and reason == "raw_footprint:original:0"


def test_original_coverage_predicate_contains_no_circle_proxy():
    source = Path(at.__file__).read_text()
    body = source[
        source.index("def raw_footprint_predicate(") : source.index("class AcceptanceTruth")
    ]
    assert "hypot" not in body and "0.43" not in body


# 8 -------------------------------------------------------- nothing starts without sealed inputs
def test_acceptance_fails_closed_before_any_pixel_without_sealed_inputs(
    sealed, assets, monkeypatch
):
    _, selection, layout, measurement = sealed

    def no_pixels(*args, **kwargs):
        raise AssertionError("pixels were generated before the sealed inputs were validated")

    monkeypatch.setattr(mf, "_make_full_night_products", no_pixels)
    monkeypatch.setattr(mf, "_make_full_product", no_pixels)
    base = {
        "selection": selection, "layout": layout, "measurement": measurement,
        "reviewer_approval_sha256": APPROVAL, "frozen_identities": FROZEN, "assets": assets,
    }  # fmt: skip
    hold = replace(selection, status="HOLD", truth=None, accepted_index=None)
    tampered = replace(measurement, east_arcsec=(measurement.east_arcsec[0] + 1e-3,
                                                  *measurement.east_arcsec[1:]))  # fmt: skip
    other_noise = replace(measurement, noise_integer_matrix=((1, 2),) * 4)
    bad_layout = replace(layout, boresight_ra_dec_deg=(1.0, 2.0))
    cases = {
        "no_selection": {**base, "selection": None},
        "hold_selection": {**base, "selection": hold},
        "no_measurement": {**base, "measurement": None},
        "tampered_measurement": {**base, "measurement": tampered},
        "foreign_noise": {**base, "measurement": other_noise},
        "wrong_layout": {**base, "layout": bad_layout},
        "no_layout": {**base, "layout": None},
        "no_approval": {**base, "reviewer_approval_sha256": ""},
        "short_approval": {**base, "reviewer_approval_sha256": "ab" * 10},
        "no_identities": {**base, "frozen_identities": {}},
        "partial_identities": {**base, "frozen_identities": {"implementation_commit": "x"}},
    }
    for name, kwargs in cases.items():
        with pytest.raises(mf.AcceptanceInputError):
            mf.run_full_product_acceptance_fixture(**kwargs)
        del name
    # required keyword-only inputs: there is no positional or default route
    with pytest.raises(TypeError):
        mf.run_full_product_acceptance_fixture()  # type: ignore[call-arg]


def test_a_failed_sealed_truth_does_not_fall_back_to_a_default(sealed, assets, monkeypatch):
    _, selection, layout, measurement = sealed
    broken = replace(selection, truth=replace(selection.truth, state=None))
    monkeypatch.setattr(mf, "_make_full_night_products", lambda *a, **k: 1 / 0)
    with pytest.raises(mf.AcceptanceInputError):
        mf.run_full_product_acceptance_fixture(
            selection=broken, layout=layout, measurement=measurement,
            reviewer_approval_sha256=APPROVAL, frozen_identities=FROZEN, assets=assets,
        )  # fmt: skip


def test_the_real_seed_is_still_guarded_inside_the_runner(sealed, assets):
    _, selection, layout, measurement = sealed
    real = replace(selection, amendment_sha256=at.ACCEPTANCE_AMENDMENT_SHA256)
    real_measurement = replace(measurement, amendment_sha256=at.ACCEPTANCE_AMENDMENT_SHA256)
    # without a valid approval the runner stops before deriving anything from the real identity
    with pytest.raises(mf.AcceptanceInputError):
        mf.run_full_product_acceptance_fixture(
            selection=real, layout=layout, measurement=real_measurement,
            reviewer_approval_sha256="", frozen_identities=FROZEN, assets=assets,
        )  # fmt: skip


# 9 -------------------------------------------------------- latent truth stays in the generator
def test_truth_is_unreachable_from_fit_search_null_and_queue_code():
    forbidden = ("physical_truth", "acceptance_truth", "null_feasibility_truth")
    for name in ("physical_ensemble", "feasibility", "geometry", "chronology", "full_product",
                 "initial_modes", "batched_fit", "null_geometry", "relocation", "parents"):  # fmt: skip
        tree = ast.parse((SRC / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(part in node.module for part in forbidden), (name, node.module)
            if isinstance(node, ast.Import):
                assert not any(part in alias.name for alias in node.names for part in forbidden)


def test_scene_trajectory_is_only_consumed_by_the_generator_calls():
    source = (SRC / "mosaic_fixture.py").read_text()
    core = source[source.index("def _run_full_sequential_feasibility(") : source.index(
        "class AcceptanceInputError")]  # fmt: skip
    tree = ast.parse(core)
    consumers = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for argument in node.args + [kw.value for kw in node.keywords]:
                names = {n.id for n in ast.walk(argument) if isinstance(n, ast.Name)}
                if names & {"trajectory", "latent_orig", "latent_positions", "stage2_positions"}:
                    func = node.func
                    consumers.add(func.id if isinstance(func, ast.Name) else ast.unparse(func))
    allowed = {"make_night", "tuple", "np.mean", "np.asarray", "_shift_generated_latent_truth",
               "_simulate_phase05_measurements", "zip", "trajectory"}  # fmt: skip
    # the search-visible seed callback receives latent only to discard it
    allowed |= {"scene.original_search_positions"}
    assert consumers <= allowed, consumers - allowed


# 10 -------------------------------------------------------- legacy diagnostic stays reproducible
def test_legacy_diagnostic_scene_is_unchanged_and_separate(assets):
    scene = mf._historical_diagnostic_scene(assets)
    assert scene.role == "historical_diagnostic"
    assert scene.origin == (359.9999, 5.0)
    assert scene.origin_time == datetime(2026, 9, 15, 12, tzinfo=UTC)
    assert scene.stream_salts is None
    assert scene.truth_evidence == pt.MOVER_SPECIFICATION
    # byte-identical track to the pre-refactor mover (values recorded before the refactor)
    got = scene.trajectory(-30.0), scene.trajectory(45.0), scene.trajectory(1440.0 - 37.5)
    expected = ((-26.557209, -9.636447), (-7.690523, -5.511222), (384.274245, 75.141701))
    for point, reference in zip(got, expected, strict=True):
        assert point == pytest.approx(reference, abs=2e-6)
    absolute = tuple(7.5 + 15.0 * index - 37.5 for index in range(6))
    latent = tuple(scene.trajectory(m) for m in absolute)
    direct = mf._simulate_phase05_measurements(absolute, latent, seed=6005, sigma_arcsec=0.25)
    assert scene.original_search_positions(absolute, latent) == tuple(
        zip(direct.east_arcsec.tolist(), direct.north_arcsec.tolist(), strict=True)
    )
    legacy = pt.PhysicalMoverTruth(scene.origin_time, assets)
    assert legacy.specification() == pt.MOVER_SPECIFICATION
    assert isinstance(legacy, pt.SealedStateTruth)


# 16 ------------------------------------------------ amended corridor arming (new reviewer approval)
def test_runner_refuses_before_any_pixel_without_the_amended_reviewer_approval(
    sealed, assets, monkeypatch
):
    from indoria.phase06.corridor_set import CorridorAcceptanceNotAuthorized

    _, selection, layout, measurement = sealed
    monkeypatch.setattr(mf, "_make_full_night_products", lambda *a, **k: 1 / 0)
    for approval in (None, "", "zz", "0" * 64):
        with pytest.raises(CorridorAcceptanceNotAuthorized):
            mf.run_full_product_acceptance_fixture(
                selection=selection, layout=layout, measurement=measurement,
                reviewer_approval_sha256=APPROVAL, amended_reviewer_approval_sha256=approval,
                frozen_identities=FROZEN, assets=assets,
            )  # fmt: skip


def test_armed_scene_carries_the_acceptance_corridor_context(sealed, assets):
    scene = _scene(sealed, assets)
    assert scene.corridor_context is not None
    assert scene.corridor_context.identity.kind == "acceptance"
    assert scene.corridor_context.amended_reviewer_approval_sha256 == AMENDED
    assert scene.truth_evidence["amended_reviewer_approval_sha256"] == AMENDED
