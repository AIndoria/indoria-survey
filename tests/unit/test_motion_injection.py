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
