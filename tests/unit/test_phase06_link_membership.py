"""Stage-I link membership: every compatible shutter of one hypothesis is retained."""

from __future__ import annotations

import pytest

from indoria.phase06.feasibility import (
    SyntheticNight,
    _make_images,
    _slot_predictions,
    _synthetic_wcs,
    _wcs_footprint,
    run_night_search,
)

TIMES = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)


def _search(night):
    return run_night_search(night, night.predictions)


def _night(present: tuple[int, ...], times=TIMES, hypotheses=None):
    wcs = _synthetic_wcs()
    omit = frozenset(range(len(times))) - frozenset(present)
    images, masks, static, movers = _make_images(
        "2020-01-03", times, wcs, mover_offsets=((0.0, 0.0),), omit_mover_indices=omit
    )
    support = _wcs_footprint(wcs, (64, 64))
    predictions = _slot_predictions(times, support=support, sigma_arcsec=60.0, slot_prefix="n")
    night = SyntheticNight(
        date="2020-01-03",
        fields=(101,) * len(times),
        quadrants=(1,) * len(times),
        times_minutes=times,
        predictions=predictions,
        wcs=wcs,
        images=images,
        masks=masks,
        static_positions_xy=static,
        mover_count=movers,
    )
    return night


@pytest.mark.parametrize("present", [(0, 3), (0, 2, 4, 5), (0, 1, 2, 3, 4, 5)])
def test_every_compatible_exposure_is_one_link(present):
    result = _search(_night(present))
    assert len(result.links) == 1
    link = result.links[0]
    assert link["member_frames"] == list(present)
    assert link["member_frames"] == sorted(link["member_frames"])
    assert link["member_shutter_ids"] == [f"2020-01-03-{f:02d}" for f in link["member_frames"]]
    assert set(link["member_frames"]) <= set(present)
    assert link["minimum_span_minutes"] >= 15.0


def test_exact_member_counts():
    two = _search(_night((0, 3))).links[0]["member_frames"]
    four = _search(_night((0, 2, 4, 5))).links[0]["member_frames"]
    six = _search(_night((0, 1, 2, 3, 4, 5))).links[0]["member_frames"]
    assert two == [0, 3]
    assert four == [0, 2, 4, 5]
    assert six == [0, 1, 2, 3, 4, 5]


def test_single_or_short_span_exposures_do_not_link():
    assert _search(_night((2,))).links == ()
    assert len(_search(_night((2, 3))).links) == 1  # exactly 15 minutes qualifies
    # exactly 15 minutes does qualify; a 10-minute pair does not
    short = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)
    assert _search(_night((0, 1), times=short)).links == ()


def test_distinct_hypotheses_remain_distinct_links():
    night = _night((0, 1, 2, 3, 4, 5))
    result = run_night_search(
        night,
        night.predictions,
        hypothesis_offsets_arcsec=(("a", 0.0, 0.0), ("b", 0.0, 0.0), ("far", 900.0, 900.0)),
    )
    ids = [link["hypothesis_id"] for link in result.links]
    assert ids == ["a", "b"]  # K counts links, not members
    assert all(len(link["member_frames"]) == 6 for link in result.links)


def test_membership_is_deterministic():
    first = _search(_night((0, 2, 4, 5))).links
    second = _search(_night((0, 2, 4, 5))).links
    assert first == second
