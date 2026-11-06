from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from indoria.errors import CapacityError
from indoria.motion.extract import Detection
from indoria.motion.link import bounded_link_result
from tests.oracles.phase02_link_reference import bounded_link_result as reference_link


def _detection(index, minute, east, north=0.0, *, exposure=None, covariance=0.04):
    origin = SkyCoord(359.999, 80.0, unit="deg")
    sky = origin.spherical_offsets_by(east * u.arcsec, north * u.arcsec)
    return Detection(
        f"d{index}",
        exposure or f"e{index}",
        61000 + minute / 1440,
        sky.ra.deg,
        sky.dec.deg,
        ((covariance, 0.0), (0.0, covariance)),
        east,
        north,
        1000,
        10,
        100,
        2.8,
        1.1,
        0,
        (0, 0, 0),
    )


def _assert_equivalent(values):
    expected = reference_link(values, max_seed_pairs=50_000, max_hypotheses=50_000)
    actual = bounded_link_result(values, max_seed_pairs=50_000, max_hypotheses=50_000)
    assert [x.member_ids for x in actual.tracklets] == [x.member_ids for x in expected.tracklets]
    assert actual.discarded_subsets == expected.discarded_subsets
    assert actual.duplicate_member_sets == expected.duplicate_member_sets
    assert actual.final_hypotheses == expected.final_hypotheses
    assert actual.conflict_groups == expected.conflict_groups
    assert actual.seed_pairs == actual.root_viable_seeds
    assert actual.exact_admissible_seed_pairs >= actual.root_viable_seeds
    assert actual.exact_admissible_seed_pairs == (
        actual.root_viable_seeds + actual.root_impossible_seeds
    )
    for got, want in zip(actual.tracklets, expected.tracklets, strict=True):
        assert (got.flags, got.conflict_group, got.rank, got.dof) == (
            want.flags,
            want.conflict_group,
            want.rank,
            want.dof,
        )
        assert np.asarray(
            [
                got.epoch_tai_mjd,
                *got.position_arcsec,
                *got.velocity_arcsec_min,
                *np.asarray(got.parameter_covariance).ravel(),
                *np.asarray(got.residuals_arcsec).ravel(),
                got.chi2,
                got.speed_arcsec_min,
                got.pa_deg_east_of_north,
            ]
        ) == pytest.approx(
            np.asarray(
                [
                    want.epoch_tai_mjd,
                    *want.position_arcsec,
                    *want.velocity_arcsec_min,
                    *np.asarray(want.parameter_covariance).ravel(),
                    *np.asarray(want.residuals_arcsec).ravel(),
                    want.chi2,
                    want.speed_arcsec_min,
                    want.pa_deg_east_of_north,
                ]
            ),
            abs=1e-8,
        )


@pytest.mark.parametrize(
    "minutes,speed",
    [((0, 10, 20, 30), 1.0), ((0, 10, 20, 30, 40), 3.0), ((0, 10, 20, 30, 40, 50), 15.0)],
)
def test_equivalence_on_four_five_six_exposure_tracks(minutes, speed):
    values = [
        _detection(i, minute, speed * minute, exposure=f"e{i}") for i, minute in enumerate(minutes)
    ]
    _assert_equivalent(values)


def test_equivalence_with_missed_exposure_and_multiple_options():
    minutes = (0, 10, 20, 30, 40, 50)
    values = []
    for i, minute in enumerate(minutes):
        if i == 2:
            continue
        values.append(_detection(i, minute, minute, exposure=f"e{i}"))
        if i in (3, 4):
            values.append(
                _detection(100 + i, minute, minute + 0.12, exposure=f"e{i}", covariance=0.08)
            )
    _assert_equivalent(values)


def test_equivalence_on_crossing_alternatives_and_conflicts():
    values = []
    for frame, minute in enumerate((0, 10, 20, 30, 40)):
        if frame == 2:
            values.append(_detection(210, minute, 0, 0, exposure=f"x{frame}", covariance=0.0025))
            continue
        offset = minute - 20
        values.extend(
            (
                _detection(200 + frame, minute, offset, 0, exposure=f"x{frame}", covariance=0.0025),
                _detection(220 + frame, minute, 0, offset, exposure=f"x{frame}", covariance=0.0025),
            )
        )
    _assert_equivalent(values)


def test_equivalence_on_duplicate_and_rejected_seed_inputs():
    values = [_detection(i, i * 10, i * 10, exposure=f"d{i}") for i in range(5)]
    values.append(_detection(50, 20, 20.02, exposure="d2"))
    values.append(_detection(60, 0, 2500, exposure="off0"))
    values.append(_detection(61, 40, 2500, exposure="off1"))
    _assert_equivalent(values)


@pytest.mark.parametrize("seed", [1701, 1702, 1703, 1704])
def test_seeded_small_randomized_equivalence(seed):
    rng = np.random.default_rng(seed)
    speed = float(rng.choice((0.5, 2.0, 12.0)))
    minutes = (0, 10, 20, 30, 40)
    values = []
    for i, minute in enumerate(minutes):
        offset = rng.normal(0, 0.025)
        values.append(_detection(i, minute, speed * minute + offset, exposure=f"r{i}"))
        if rng.random() < 0.35:
            values.append(
                _detection(
                    100 + i, minute, speed * minute + rng.normal(0.14, 0.02), exposure=f"r{i}"
                )
            )
    _assert_equivalent(values)


def test_exact_admissible_but_root_impossible_seed_is_diagnostic_only():
    values = [_detection(0, 0, 0), _detection(1, 30, 30)]
    result = bounded_link_result(values)
    assert result.raw_candidate_pairs == 1
    assert result.exact_admissible_seed_pairs == 1
    assert result.root_impossible_seeds == 1
    assert result.root_viable_seeds == result.seed_pairs == 0


def test_viable_seed_cap_failure_preserves_all_search_diagnostics():
    values = [_detection(i, i * 10, i * 10) for i in range(5)]
    with pytest.raises(CapacityError, match="root_viable_seeds") as captured:
        bounded_link_result(values, max_seed_pairs=0)
    diagnostics = captured.value.diagnostics
    assert diagnostics["raw_candidate_pairs"] > 0
    assert diagnostics["exact_admissible_seed_pairs"] >= 1
    assert diagnostics["root_viable_seeds"] == 1
    assert diagnostics["visited_hypothesis_nodes"] == 0
    assert diagnostics["failure_category"] == "root_viable_seeds"
    assert diagnostics["linker_elapsed_seconds"] > 0
