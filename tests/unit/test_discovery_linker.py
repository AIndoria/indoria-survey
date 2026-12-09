"""Regression tests for the repaired linker/stationary path (indoria.discovery.linker)."""

from __future__ import annotations

import time

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

import indoria.discovery.linker as new
import indoria.motion.link as legacy
from indoria.motion.extract import Detection

BASE_MJD = 61000.0


def det(key, exposure, minute, east, north=0.0, *, origin=(120.0, 5.0), sigma=0.05, snr=50.0):
    sky = SkyCoord(*origin, unit="deg").spherical_offsets_by(east * u.arcsec, north * u.arcsec)
    c = sigma**2
    return Detection(
        key, exposure, BASE_MJD + minute / 1440.0, sky.ra.deg, sky.dec.deg,
        ((c, 0.0), (0.0, c)), east, north, 1000.0, 10.0, snr, 2.8, 1.1, 0, (0.0, 0.0, 0.0),
    )


def _link(module, dets, **kw):
    return module.bounded_link_result(
        dets, max_seed_pairs=100_000, max_hypotheses=100_000, deadline_seconds=60, **kw
    )


def test_defect_list_is_declared():
    assert len(new.DEFECT_FIXES) == len(set(new.DEFECT_FIXES)) >= 9


# ---- root_viable / viable_prefix pruning defects --------------------------------------------
def test_root_viable_includes_second_member_in_span_bound():
    # Audit case: exposures at 0, 4, 8, 25 min; a constant 2 arcsec/min mover (>=20 min span).
    minutes = [0, 4, 8, 25]
    dets = [det(f"m{i}", f"e{i}", t, 2.0 * t) for i, t in enumerate(minutes)]
    assert len(_link(legacy, dets).tracklets) == 0, "legacy defect must stay reproducible"
    got = _link(new, dets)
    assert [t.member_ids for t in got.tracklets] == [("m0", "m1", "m2", "m3")]
    assert got.root_viable_seeds >= 1


def test_viable_prefix_includes_selected_members_in_span_bound():
    # Track at 0, 5, 7, 30 min plus an exposure at 25 min holding only an unrelated source.
    track = [(0, 0), (5, 5), (7, 7), (30, 30)]
    dets = [det(f"m{i}", f"e{t:02d}", t, 1.5 * t) for i, (t, _) in enumerate(track)]
    dets.append(det("far", "e25", 25, 4000.0, 4000.0))
    assert len(_link(legacy, dets).tracklets) == 0
    got = _link(new, dets)
    assert [t.member_ids for t in got.tracklets] == [("m0", "m1", "m2", "m3")]


def test_full_quadrant_scale_motion_is_linkable():
    # 25 arcsec/min over 50 min is 0.35 deg: outside the historical 0.25 deg tangent cap.
    dets = [det(f"m{i}", f"e{i}", 10 * i, 0.0, 250.0 * i) for i in range(6)]
    assert max(len(t.member_ids) for t in _link(legacy, dets).tracklets) < 6  # truncated by the cap
    got = _link(new, dets)
    assert len(got.tracklets) == 1 and len(got.tracklets[0].member_ids) == 6


# ---- stationary suppression defects ---------------------------------------------------------
def _exposures(n=6):
    return [(f"e{i}", 10 * i) for i in range(n)]


def test_stationary_ambiguity_does_not_leak_across_exposure_pairs():
    dets = []
    for key, (exp, minute) in enumerate(_exposures(5)):
        dets.append(det(f"s{key}", exp, minute, 0.0))
    # a second source 0.05 arcsec from the star in exposure e1 makes only the e0/e1/e2 pairs ambiguous
    dets.append(det("s1x", "e1", 10, 0.05))
    old_ids, _, _ = legacy.suppress_stationary(dets)
    new_ids, _, new_amb = new.suppress_stationary(dets)
    assert "s0" not in old_ids, "legacy leak must stay reproducible"
    assert "s0" in new_ids and {"s2", "s3", "s4"} <= new_ids
    assert new_amb, "ambiguity must still be reported"


def test_stationary_component_does_not_strand_a_genuine_static_star():
    dets = [
        det("1:a", "e1", 10, 0.0),
        det("2:a", "e2", 20, 0.9),
        *[det(f"{i}:B", f"e{i}", 10 * i, 1.7) for i in range(3, 7)],
    ]
    old_ids, _, _ = legacy.suppress_stationary(dets)
    new_ids, groups, _ = new.suppress_stationary(dets)
    assert not any(x.endswith(":B") for x in old_ids), "legacy stranding must stay reproducible"
    assert {f"{i}:B" for i in range(3, 7)} <= new_ids
    assert len(groups) == 1


def test_stationary_picks_member_nearest_the_seed_not_lowest_id():
    dets = [
        det("1:z", "e1", 10, 0.0),
        det("2:z", "e2", 20, 0.0),
        det("3:z", "e3", 30, 0.0),
        det("3:a", "e3", 30, 0.6),  # lower ID in the same exposure but farther from the seed
    ]
    ids, groups, _ = new.suppress_stationary(dets)
    assert "3:z" in ids and "3:a" not in ids
    assert groups[0]["member_ids"] == ["1:z", "2:z", "3:z"]


def test_stationary_suppression_has_no_field_of_view_cap():
    far = [det(f"f{i}", f"e{i}", 10 * i, 0.0, origin=(120.0, 5.0)) for i in range(4)]
    far += [det(f"g{i}", f"e{i}", 10 * i, 0.0, origin=(120.9, 5.5)) for i in range(4)]  # ~1 deg away
    ids_new, groups, _ = new.suppress_stationary(far)
    assert len(groups) == 2 and ids_new == {d.detection_id for d in far}
    try:
        legacy.suppress_stationary(far)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("legacy cap must stay reproducible")


# ---- no change where no defect is triggered -------------------------------------------------
def _random_field(seed=0, per_exposure=60, extent=300.0):
    rng = np.random.default_rng(seed)
    dets = []
    for i in range(6):
        for k in range(per_exposure):
            dets.append(det(f"r{i}:{k:03d}", f"e{i}", 10 * i, *rng.uniform(-extent, extent, 2)))
    for i in range(6):
        dets.append(det(f"m{i}", f"e{i}", 10 * i, -200 + 6.0 * 10 * i, 50 + 3.0 * 10 * i))
    for i in range(6):  # a static star seen in every exposure
        dets.append(det(f"s{i}", f"e{i}", 10 * i, 123.0, -77.0))
    return dets


def test_defect_free_field_is_equivalent_to_historical_linker():
    dets = _random_field()
    old = _link(legacy, dets)
    got = _link(new, dets)
    assert [t.member_ids for t in got.tracklets] == [t.member_ids for t in old.tracklets]
    assert got.final_hypotheses == old.final_hypotheses
    assert got.conflict_groups == old.conflict_groups
    old_ids, old_groups, _ = legacy.suppress_stationary(dets)
    new_ids, new_groups, _ = new.suppress_stationary(dets)
    assert new_ids == old_ids and len(new_groups) == len(old_groups)


def test_deduplication_matches_historical_semantics_and_scales():
    rng = np.random.default_rng(3)
    dets = []
    for i in range(3):
        for k in range(200):
            e, n = rng.uniform(-50, 50, 2)
            dets.append(det(f"a{i}:{k}", f"e{i}", 10 * i, e, n))
            if k % 7 == 0:  # coincident duplicate with lower SNR
                dets.append(det(f"b{i}:{k}", f"e{i}", 10 * i, e, n, snr=10.0))
    old_kept, old_dup = legacy.deduplicate_detections(dets)
    new_kept, new_dup = new.deduplicate_detections(dets)
    assert [d.detection_id for d in new_kept] == [d.detection_id for d in old_kept]
    assert sorted(x["duplicate_id"] for x in new_dup) == sorted(x["duplicate_id"] for x in old_dup)
    big = [det(f"c{k}", "e0", 0, *rng.uniform(-3000, 3000, 2)) for k in range(20_000)]
    started = time.monotonic()
    new.deduplicate_detections(big)
    assert time.monotonic() - started < 20


def test_tracklet_is_kept_when_a_fixed_star_shares_its_footprint():
    dets = _random_field(seed=1)
    result = _link(new, dets)
    assert any(set(t.member_ids) == {f"m{i}" for i in range(6)} for t in result.tracklets)
    assert not any(set(t.member_ids) == {f"s{i}" for i in range(6)} for t in result.tracklets)
