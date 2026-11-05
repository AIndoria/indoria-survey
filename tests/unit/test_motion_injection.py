import json
import shutil
from pathlib import Path

import numpy as np

from indoria.experiments.evaluate import summarize_recovery, wilson_interval
from indoria.experiments.inject import (
    make_tier_a_sequence,
    render_mover,
    resolve_tier_b_gain,
    tier_a_scenarios,
)


def test_tier_a_frozen_grid_is_complete_and_deterministic():
    first = tier_a_scenarios()
    assert len(first) == 512
    assert first == tier_a_scenarios()
    assert len({x.scenario_id for x in first}) == 512
    assert all(len(x.scenario_id) == 64 for x in first)


def test_renderer_is_repeatable_subpixel_and_tracks_drops():
    sequence = make_tier_a_sequence(size=96, seed=44)
    scenario = next(
        x
        for x in tier_a_scenarios()
        if x.target_snr == 20
        and x.speed_arcsec_min == 1
        and x.available_exposures == 4
        and x.missing_exposure_index == 2
    )
    a, truth_a = render_mover(sequence, scenario)
    b, truth_b = render_mover(sequence, scenario)
    assert truth_a == truth_b
    assert np.array_equal(a[0], b[0])
    assert truth_a["truth"][2]["dropped"] is True
    assert truth_a["truth"][0]["x"] % 1 != 0


def test_gain_omission_is_explicit_and_recovery_metrics_keep_denominators():
    sequence = make_tier_a_sequence(size=96, seed=45)
    scenario = tier_a_scenarios()[0]
    _, truth = render_mover(sequence, scenario, gain_mode="omitted")
    assert truth["gain_mode"] == "omitted"
    assert truth["gain_e_per_unit"] is None
    assert truth["gain_source"] is None
    assert wilson_interval(0, 0) == (None, None)
    metrics = summarize_recovery(
        rendered=1,
        eligible_appearances=4,
        matched_appearances=3,
        recoverable=1,
        recovered=0,
        pure_tracklets=0,
        all_tracklets=2,
        false_tracklets=2,
        analyzed_exposures=4,
    )
    assert metrics["detection_completeness"] == 0.75
    assert metrics["tracklet_recovery_rate"] == 0.0
    assert metrics["false_tracklets_per_exposure"] == 0.5


def test_tier_b_gain_hierarchy_requires_matching_units_and_authoritative_approximation():
    exact = resolve_tier_b_gain({"GAIN": 1.7, "GAINUNIT": "e-/image_unit", "BUNIT": "count"}, "zr")
    assert exact.mode == "exact" and exact.electrons_per_image_unit == 1.7
    no_units = resolve_tier_b_gain({"GAIN": 1.7, "BUNIT": "count"}, "zr")
    assert no_units.mode == "omitted" and no_units.electrons_per_image_unit is None
    approximate = resolve_tier_b_gain(
        {},
        "zr",
        {
            "value": 1.5,
            "units": "electron per image unit",
            "filtercode": "zr",
            "source": "doi:10.0000/example",
            "limitation": "published generic effective gain, not exposure-specific",
        },
    )
    assert approximate.mode == "approximate"
    assert approximate.limitation.startswith("published generic")


def test_tier_b_renderer_uses_real_wcs_times_and_is_deterministic():
    from pathlib import Path

    from indoria.experiments.inject import resolve_tier_b_gain
    from indoria.experiments.tier_b import _render_real_mover
    from indoria.experiments.workflow import _observation_value
    from indoria.images.preparation import prepare_exposure

    root = Path(__file__).parents[2]
    observations = _observation_value(root / "data/fixtures/phase02/observation-set.json", root)
    exposures = [
        prepare_exposure(
            root / row["science"]["path"],
            root / row["mask"]["path"],
            row["row"],
            exposure_id=row["exposure_id"],
        )
        for row in observations["exposures"][:4]
    ]
    images = tuple(np.asarray(item.image, dtype=np.float32) for item in exposures)
    variances = tuple(np.ones_like(item.image, dtype=float) for item in exposures)
    gains = (resolve_tier_b_gain({}, "zr"),) * len(exposures)
    psfs = ({"axis_ratio_major_minor": 1.1, "position_angle_pixel_radians": 0.25},) * len(exposures)
    scenario = next(
        item
        for item in tier_a_scenarios()
        if item.available_exposures == 4 and item.missing_exposure_index is None
    )
    rendered_a, truth_a = _render_real_mover(exposures, images, variances, gains, psfs, scenario)
    rendered_b, truth_b = _render_real_mover(exposures, images, variances, gains, psfs, scenario)
    assert all(np.array_equal(a, b) for a, b in zip(rendered_a, rendered_b, strict=True))
    assert truth_a == truth_b
    assert len(truth_a["truth"]) == 4
    assert truth_a["gain_mode"] == "omitted"
    assert truth_a["target_flux_formula"].startswith("background-only")
    assert any(np.any(a != b) for a, b in zip(images, rendered_a, strict=True))


def test_tier_b_background_and_psf_accept_noncontiguous_masks():
    from indoria.experiments.tier_b import _background_variance, _psf_ellipse

    rng = np.random.default_rng(20261105)
    image = 500 + rng.normal(0, 3, (256, 256))
    mask = np.zeros((256, 512), dtype=bool)[:, ::2]
    assert not mask.flags.c_contiguous
    _background_variance(image, mask)
    try:
        _psf_ellipse(image, mask, 2.8)
    except ValueError as error:
        assert "requires at least 20" in str(error)


def test_tier_b_retains_control_link_failure_and_continues_scenario(tmp_path, monkeypatch):
    from indoria.errors import CapacityError
    from indoria.experiments import tier_b
    from indoria.experiments.config import load_phase02_config

    source = Path(__file__).parents[2]
    root = tmp_path / "workspace"
    root.mkdir()
    shutil.copytree(source / "data/fixtures/phase02", root / "data/fixtures/phase02")
    shutil.copytree(source / "configs/phase02", root / "configs/phase02")
    scenario = next(
        item
        for item in tier_a_scenarios()
        if item.available_exposures == 4 and item.missing_exposure_index is None
    )
    monkeypatch.setattr(tier_b, "tier_a_scenarios", lambda seed: [scenario])
    calls = 0

    def fail_control_then_continue(exposures, images, config, scenario_id):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise CapacityError("linking_capacity_exceeded:active_hypotheses")
        return {
            "scenario_id": scenario_id,
            "detections": [],
            "stationary_detection_ids": [],
        }

    monkeypatch.setattr(tier_b, "_run_real_images", fail_control_then_continue)
    config = load_phase02_config(root / "configs/phase02/inject-grid.toml", root)
    result = tier_b.run_tier_b_grid(
        root,
        "tier-b-control-failure",
        config,
        Path("data/fixtures/phase02/observation-set.json"),
    )
    run_dir = root / result["run_path"]
    control = json.loads((run_dir / "no-injection-control.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "scenarios.jsonl").read_text().splitlines()]
    assert control["status"] == "failed"
    assert "active_hypotheses" in control["error"]
    assert len(rows) == 1 and rows[0]["status"] == "success"
    assert result["complete"] is False
