"""Generator-only physical truth for the synthetic Package-0 mover.

This module renders a planted mover from the approved heliocentric force model. It is the
*truth object*: only the synthetic pixel/measurement generator and post-seal assertions may
import it. The fitter, ensemble, search and geometry code (``physical_ensemble``,
``feasibility``, ``geometry``) never see it, and a source-level test enforces that.

Replacement mover specification (frozen before the official fixture run)
-----------------------------------------------------------------------
The original fixture mover was a straight-line tangent-plane track (1.2 and 0.32 arcsec per
minute) that predates the approved physical model. Passed through the production original
screen and Stage-I refit it retains 682 original-arc cells but yields **zero** supported
Stage-I modes (all 682 refits are physically unbound), i.e. it is incompatible with the
approved physical domain. That outcome is preserved as evidence. The replacement below is a
bound orbit generated directly by the approved force model:

* epoch:             the fixture's physical zero (``origin_time`` + 37.5 min), which makes the
                     physical epoch of every exposure equal its product midpoint;
* direction:         the fixture's tangent origin (RA 359.9999 deg, Dec +5.0 deg) as seen from
                     the I41 observer at that epoch (the RA wrap is preserved);
* topocentric range: 0.30 au; heliocentric energy -211 km^2/s^2 (bound), outside the Earth
                     Hill radius;
* relative velocity: 0.3 km/s radial, 0.9 km/s east, 0.2 km/s north (ICRS tangent basis),
                     added to the observer's barycentric velocity (a slow, Earth-like mover).

Selection disclosure: a 75-minute, four-member original arc at 0.25 arcsec cannot constrain a
one-day extrapolation better than a few hundred arcsec for any orbit, so the sealed original
family must be compact enough for the fixture's pixel-backed supports. Candidate orbits were
therefore compared on *original-arc and Stage-I information only* (n=128 family radius at the
+/-1 day nights, boundness, Stage-I supported counts); no gate, threshold, grid or tolerance was
changed. Examined (range au; radial/east/north km/s -> family radius arcsec): 0.05; 0.3/0.6/0.16
-> ~1500; 0.02 -> ~1e5; 0.03 -> ~4700; 0.3; 1.8/3.6/0.96 -> ~350; 0.5; 3.0/6.0/1.6 and 1.0;
6.0/12.0/3.2 -> truth unbound, every Stage-I refit unbound; 0.5; 0.5/1.5/0.4 -> ~125; 0.1, 0.15 and
0.2 au at 4-8 km/s -> 2000-4400; a 2.2 au circular main-belt-like mover -> every Stage-I refit
unbound; and the frozen 0.3 au; 0.3/0.9/0.2 -> ~148. The frozen choice is the last of the
compact bound candidates; logs are in the planning evidence. Even this choice leaves the sealed
envelope too wide for the Stage-I control geometry and the two-degree cap (see the report).
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time, TimeDelta

from indoria.phase06.ephemeris import AU_KM, DynamicsAssets
from indoria.phase06.physical import PhysicalState, predict_observation, propagate

PHYSICAL_ZERO_OFFSET_MINUTES = 37.5

MOVER_SPECIFICATION: dict[str, Any] = {
    "name": "physical_bound_slow_neo_0p30_au",
    "origin_ra_dec_deg": [359.9999, 5.0],
    "topocentric_range_au": 0.30,
    "relative_radial_speed_km_s": 0.3,
    "relative_east_speed_km_s": 0.9,
    "relative_north_speed_km_s": 0.2,
    "physical_zero": "fixture origin_time + 37.5 minutes",
}


def physical_epoch(origin_time_utc: datetime, minutes_from_origin: float) -> Time:
    """Exact TAI epoch of the fixture's absolute-minute coordinate."""
    base = origin_time_utc + timedelta(minutes=PHYSICAL_ZERO_OFFSET_MINUTES)
    naive = base.replace(tzinfo=None)
    return (
        Time(naive, scale="utc") + TimeDelta(float(minutes_from_origin) * 60.0, format="sec")
    ).tai


class SealedStateTruth:
    """Generator-only renderer of an explicit sealed physical state (no hidden defaults).

    The acceptance fixture builds this directly from the single sealed ``TruthGeneration.state``
    and the sealed scene boresight; it never reads ``MOVER_SPECIFICATION``.
    """

    def __init__(
        self,
        state: PhysicalState,
        origin_ra_dec_deg: tuple[float, float],
        origin_time_utc: datetime,
        assets: DynamicsAssets,
    ):
        if not isinstance(state, PhysicalState):
            raise TypeError("a sealed PhysicalState is required")
        self._origin_time = origin_time_utc
        self._assets = assets
        self._cache: dict[float, tuple[float, float]] = {}
        ra, dec = origin_ra_dec_deg
        self._origin = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        self._state = state

    def offsets_arcsec(self, minutes: tuple[float, ...]) -> tuple[tuple[float, float], ...]:
        missing = tuple(sorted({float(m) for m in minutes} - set(self._cache)))
        if missing:
            epochs = tuple(physical_epoch(self._origin_time, m) for m in missing)
            propagation = propagate(
                self._state,
                tuple(self._assets.tdb_from_tai(epoch) for epoch in epochs),
                self._assets,
                with_sensitivity=False,
            )
            for minute, epoch in zip(missing, epochs, strict=True):
                observer, _, _ = self._assets.observer_state(epoch)
                prediction = predict_observation(propagation, epoch, observer, self._assets)
                point = SkyCoord(
                    ra=prediction.ra_rad * u.rad, dec=prediction.dec_rad * u.rad, frame="icrs"
                )
                east, north = self._origin.spherical_offsets_to(point)
                self._cache[minute] = (
                    float(east.to_value(u.arcsec)),
                    float(north.to_value(u.arcsec)),
                )
        return tuple(self._cache[float(m)] for m in minutes)

    def heliocentric_energy_km2_s2(self) -> float:
        from indoria.phase06.physical import earth_hill_and_energy

        return float(earth_hill_and_energy(self._state, self._state.epoch_tdb, self._assets)[2])


class PhysicalMoverTruth(SealedStateTruth):
    """Historical diagnostic mover (``MOVER_SPECIFICATION``). Not an acceptance truth."""

    def __init__(
        self, origin_time_utc: datetime, assets: DynamicsAssets, spec: dict[str, Any] | None = None
    ):
        self._spec = dict(spec or MOVER_SPECIFICATION)
        ra, dec = self._spec["origin_ra_dec_deg"]
        origin = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        direction = origin.cartesian.xyz.value
        east = np.cross([0.0, 0.0, 1.0], direction)
        east /= np.linalg.norm(east)
        north = np.cross(direction, east)
        north /= np.linalg.norm(north)
        zero = physical_epoch(origin_time_utc, 0.0)
        observer_position, observer_velocity, _ = assets.observer_state(zero)
        state = PhysicalState(
            observer_position + self._spec["topocentric_range_au"] * AU_KM * direction,
            observer_velocity
            + self._spec["relative_radial_speed_km_s"] * direction
            + self._spec["relative_east_speed_km_s"] * east
            + self._spec["relative_north_speed_km_s"] * north,
            assets.tdb_from_tai(zero),
        )
        super().__init__(state, (ra, dec), origin_time_utc, assets)
        self._zero = zero

    def specification(self) -> dict[str, Any]:
        return dict(self._spec)


def angular_rate_arcsec_per_minute(truth: PhysicalMoverTruth) -> float:
    (e0, n0), (e1, n1) = truth.offsets_arcsec((0.0, 15.0))
    return math.hypot(e1 - e0, n1 - n0) / 15.0
