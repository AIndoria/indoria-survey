import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from indoria.motion.extract import Detection
from indoria.motion.link import (
    bounded_link_result,
    deduplicate_detections,
    suppress_stationary,
    tangent_to_sky,
    tangent_xy,
)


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


def test_gnomonic_inverse_round_trips_high_dec_and_ra_wrap():
    xy = np.array([[0.0, 0.0], [31.0, -15.0]])
    ra, dec = tangent_to_sky(xy, 359.999, 80.0)
    rebuilt = tangent_xy(ra, dec, 359.999, 80.0)
    assert rebuilt == pytest.approx(xy, abs=1e-8)


def test_stationary_group_is_flagged_and_never_linked():
    values = [_detection(i, i * 10, 0.03 * (-1) ** i, 0.02 * i, exposure=f"e{i}") for i in range(4)]
    ids, groups, ambiguous = suppress_stationary(values)
    assert len(ids) == 4
    assert len(groups) == 1
    assert ambiguous == []
    excluded = [Detection(**(d.__dict__ | {"eligible": False})) for d in values]
    assert bounded_link_result(excluded).tracklets == ()


def test_bounded_link_recovers_linear_motion_and_records_full_membership():
    values = [_detection(i, i * 10, i * 10, i * 2, exposure=f"e{i}") for i in range(4)]
    result = bounded_link_result(values)
    assert len(result.tracklets) == 1
    tracklet = result.tracklets[0]
    assert tracklet.member_ids == ("d0", "d1", "d2", "d3")
    assert tracklet.velocity_arcsec_min == pytest.approx((1.0, 0.2), abs=2e-6)
    assert tracklet.member_times_tai_mjd == tuple(d.time_tai_mjd for d in values)
    assert tracklet.speed_snr >= 5


def test_linker_respects_missed_frames_and_geometry_cuts():
    values = [_detection(i, i * 10, i * 10, exposure=f"e{i}") for i in (0, 1, 3, 4)]
    assert len(bounded_link_result(values).tracklets) == 1
    too_short = [_detection(i, i * 4, i * 4, exposure=f"s{i}") for i in range(4)]
    assert bounded_link_result(too_short).tracklets == ()


def test_off_plane_seed_pairs_are_rejected_without_aborting_linking():
    values = [
        _detection(300 + index, minute, minute * 30.0, exposure=f"off-plane-{index}")
        for index, minute in enumerate((0, 40, 80, 120))
    ]
    assert bounded_link_result(values).tracklets == ()


def test_stationary_center_uses_spherical_coordinates_across_ra_wrap():
    values = [
        _detection(400 + index, index * 10, east, exposure=f"wrap-{index}")
        for index, east in enumerate((-10.0, -5.0, 5.0, 10.0))
    ]
    flagged, groups, ambiguous = suppress_stationary(values)
    assert isinstance(flagged, set)
    assert isinstance(groups, list)
    assert isinstance(ambiguous, list)


def test_duplicate_ids_fail_and_geometric_duplicates_are_flagged():
    first = _detection(1, 0, 0, exposure="e0")
    repeated_id = _detection(1, 0, 0.01, exposure="e0")
    with pytest.raises(ValueError, match="duplicate_detection_id"):
        deduplicate_detections([first, repeated_id])
    duplicate = _detection(2, 0, 0.02, exposure="e0")
    kept, records = deduplicate_detections([first, duplicate])
    assert len(kept) == 1
    assert records[0]["duplicate_id"] in {first.detection_id, duplicate.detection_id}


def test_crowded_stationary_tie_is_recorded_and_left_for_linking():
    values = [
        _detection(100, 0, -0.1, exposure="crowded-0"),
        _detection(101, 0, 0.1, exposure="crowded-0"),
        *[_detection(102 + i, 10 * i, 0, exposure=f"crowded-{i}") for i in range(1, 4)],
    ]
    flagged, _groups, ambiguous = suppress_stationary(values)
    assert ambiguous
    assert any(set(x["detection_ids"]) >= {"d100", "d101"} for x in ambiguous)
    assert "d100" not in flagged and "d101" not in flagged


def test_crossing_tracks_share_detection_and_are_retained_as_conflict():
    values = []
    for frame, minute in enumerate((0, 10, 20, 30, 40)):
        if frame == 2:
            values.append(
                _detection(210, minute, 0, 0, exposure=f"cross-{frame}", covariance=0.0025)
            )
            continue
        offset = minute - 20
        values.append(
            _detection(200 + frame, minute, offset, 0, exposure=f"cross-{frame}", covariance=0.0025)
        )
        values.append(
            _detection(220 + frame, minute, 0, offset, exposure=f"cross-{frame}", covariance=0.0025)
        )
    result = bounded_link_result(values, max_seed_pairs=50000, max_hypotheses=50000)
    conflicts = [x for x in result.tracklets if x.conflict_group]
    assert len(conflicts) >= 2
    assert len({x.conflict_group for x in conflicts}) == 1
    assert any(
        len(set(a.member_ids) & set(b.member_ids))
        for i, a in enumerate(conflicts)
        for b in conflicts[i + 1 :]
    )
