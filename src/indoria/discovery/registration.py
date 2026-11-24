"""Deterministic measured registration scatter (frozen V4 covariance-inflation semantics).

The retrospective V4 implementation inflated positional covariance with ``max(0.2 arcsec, measured
registration scatter)`` where the scatter is the Phase-02 rule: mutual-nearest matches (<=2 arcsec)
of bright isolated stars between the first exposure and each other exposure, per-axis robust MAD of
the offsets after removing the median, scatter = hypot(axis MADs), maximum over exposures. This
module measures the same quantity from the science images of the window, so Arm A and Arm B use an
identical, data-derived value. It never uses truth, catalogs or candidates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sep
from scipy.spatial import cKDTree

MIN_MATCHES = 20
MAX_OFFSET_ARCSEC = 0.5  # Phase-02 preparation limit (registration_max_offset/scatter 0.5 arcsec)
MATCH_RADIUS_ARCSEC = 2.0
MIN_PEAK_SNR = 20.0
FLOOR_ARCSEC = 0.2  # all values equal RegistrationConfig.scatter_* (tested)


class RegistrationError(RuntimeError):
    """Typed window failure: registration unmeasurable or beyond the frozen 0.5 arcsec quality limit."""


@dataclass(frozen=True)
class RegistrationMeasurement:
    scatter_arcsec: float
    effective_arcsec: float  # max(0.2, scatter): the value passed to extraction
    per_exposure: list[dict]


def _unit(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def bright_isolated_stars(image: np.ndarray, bad: np.ndarray, wcs) -> np.ndarray:
    """(ra, dec) of unflagged, isolated, high-SNR peaks (mask-aware, deterministic)."""
    data = np.ascontiguousarray(image, dtype=np.float64)
    mask = np.ascontiguousarray(bad, dtype=bool)
    bkg = sep.Background(data, mask=mask, bw=64, bh=64)
    rms = np.ascontiguousarray(bkg.rms().astype(np.float64))
    ok = np.isfinite(rms) & (rms > 0)
    sub = np.ascontiguousarray(np.where(ok, data - bkg.back(), 0.0))
    rms = np.where(ok, rms, np.nanmedian(rms[ok]))
    objects = sep.extract(sub, 5.0, err=rms, mask=mask | ~ok, minarea=5, clean=False)
    if len(objects) == 0:
        return np.empty((0, 4))
    xi = np.clip(np.round(objects["x"]).astype(int), 0, data.shape[1] - 1)
    yi = np.clip(np.round(objects["y"]).astype(int), 0, data.shape[0] - 1)
    snr = objects["peak"] / rms[yi, xi]
    keep = (objects["flag"] == 0) & (snr >= MIN_PEAK_SNR)
    ra, dec = wcs.pixel_to_world_values(objects["x"][keep], objects["y"][keep])
    return np.column_stack((ra, dec, objects["x"][keep], objects["y"][keep]))


def measure_registration(prepared, native_subtracted: list[np.ndarray]) -> RegistrationMeasurement:
    ref_stars = bright_isolated_stars(native_subtracted[0], prepared[0].mask.astype(bool), prepared[0].wcs)
    if len(ref_stars) < MIN_MATCHES:
        raise RegistrationError("registration_requires_20_anchor_stars")
    ref_tree = cKDTree(_unit(ref_stars[:, 0], ref_stars[:, 1]))
    chord = 2 * np.sin(np.deg2rad(MATCH_RADIUS_ARCSEC / 3600) / 2)
    scatters, records = [], []
    for k, (exp, sub) in enumerate(zip(prepared[1:], native_subtracted[1:], strict=True), start=1):
        stars = bright_isolated_stars(sub, exp.mask.astype(bool), exp.wcs)
        if len(stars) < MIN_MATCHES:
            raise RegistrationError("registration_requires_20_frame_stars")
        tree = cKDTree(_unit(stars[:, 0], stars[:, 1]))
        d1, i1 = tree.query(_unit(ref_stars[:, 0], ref_stars[:, 1]), distance_upper_bound=chord)
        _, i2 = ref_tree.query(_unit(stars[:, 0], stars[:, 1]), distance_upper_bound=chord)
        pairs = [(i, j) for i, (d, j) in enumerate(zip(d1, i1, strict=True)) if np.isfinite(d) and j < len(stars) and i2[j] == i]
        if len(pairs) < MIN_MATCHES:
            raise RegistrationError("registration_has_fewer_than_20_mutual_matches")
        a = np.array([ref_stars[i, :2] for i, _ in pairs])
        b = np.array([stars[j, :2] for _, j in pairs])
        h, w = native_subtracted[0].shape
        if len({(int(ref_stars[i, 2] >= w / 2), int(ref_stars[i, 3] >= h / 2)) for i, _ in pairs}) < 4:
            raise RegistrationError("registration_matches_not_well_spread")
        east = ((b[:, 0] - a[:, 0] + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(a[:, 1])) * 3600.0
        north = (b[:, 1] - a[:, 1]) * 3600.0
        offsets = np.column_stack((east, north))
        median = np.median(offsets, axis=0)
        mad = 1.4826 * np.median(np.abs(offsets - median), axis=0)
        bulk = float(np.linalg.norm(median))
        if bulk > MAX_OFFSET_ARCSEC or float(max(mad)) > MAX_OFFSET_ARCSEC:
            raise RegistrationError("relative_registration_offset_or_scatter_exceeds_0.5_arcsec")
        scatters.append(float(np.hypot(*mad)))
        records.append({"exposure_id": exp.exposure_id, "matches": len(pairs), "median_offset_arcsec": median.tolist(),
                        "axis_mad_arcsec": mad.tolist(), "scatter_arcsec": scatters[-1]})
    scatter = max(scatters, default=0.0)
    return RegistrationMeasurement(scatter, max(FLOOR_ARCSEC, scatter), records)
