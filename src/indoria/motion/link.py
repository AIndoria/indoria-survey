from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

from indoria.motion.extract import Detection


@dataclass(frozen=True)
class Tracklet:
    member_ids: tuple[str, ...]
    epoch_tai_mjd: float
    origin_ra_deg: float
    origin_dec_deg: float
    position_arcsec: tuple[float, float]
    velocity_arcsec_min: tuple[float, float]
    parameter_covariance: tuple[tuple[float, ...], ...]
    residuals_arcsec: tuple[tuple[float, float], ...]
    chi2: float
    dof: int
    speed_arcsec_min: float
    pa_deg_east_of_north: float


def tangent_xy(ra_deg: np.ndarray, dec_deg: np.ndarray, ra0: float, dec0: float) -> np.ndarray:
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    vec = np.stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), axis=-1)
    origin = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    east = np.array([-np.sin(a0), np.cos(a0), 0.0])
    north = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    den = vec @ origin
    if np.any(den <= 0):
        raise ValueError("coordinate outside gnomonic hemisphere")
    return np.stack((vec @ east / den, vec @ north / den), axis=-1) * u.rad.to(u.arcsec)


def fit_tracklet(members: list[Detection]) -> Tracklet:
    if len(members) < 4 or len({m.exposure_id for m in members}) != len(members):
        raise ValueError("tracklet requires four distinct exposures")
    ordered = sorted(members, key=lambda m: (m.time_tai_mjd, m.detection_id))
    times = np.array([m.time_tai_mjd for m in ordered])
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must increase")
    epoch = float(np.mean(times))
    tau = (times - epoch) * 1440.0
    origin = SkyCoord(ordered[0].ra_deg, ordered[0].dec_deg, unit="deg")
    xy = tangent_xy(
        np.array([m.ra_deg for m in ordered]),
        np.array([m.dec_deg for m in ordered]),
        origin.ra.deg,
        origin.dec.deg,
    )
    covs = [np.asarray(m.covariance_arcsec2, dtype=float) for m in ordered]
    design = np.zeros((2 * len(ordered), 4))
    values = xy.reshape(-1)
    for i, t in enumerate(tau):
        design[2 * i, 0] = 1
        design[2 * i, 2] = t
        design[2 * i + 1, 1] = 1
        design[2 * i + 1, 3] = t
    whitened_a = []
    whitened_y = []
    for i, cov in enumerate(covs):
        if (
            cov.shape != (2, 2)
            or not np.all(np.isfinite(cov))
            or np.min(np.linalg.eigvalsh(cov)) <= 0
        ):
            raise ValueError("invalid positional covariance")
        L = np.linalg.cholesky(cov)
        whitened_a.append(np.linalg.solve(L, design[2 * i : 2 * i + 2]))
        whitened_y.append(np.linalg.solve(L, values[2 * i : 2 * i + 2]))
    A = np.vstack(whitened_a)
    y = np.concatenate(whitened_y)
    qmat, rmat = np.linalg.qr(A, mode="reduced")
    if np.linalg.matrix_rank(rmat) != 4:
        raise ValueError("singular motion fit")
    params = np.linalg.solve(rmat, qmat.T @ y)
    residual = values - design @ params
    chi2 = float(
        sum(
            residual[2 * i : 2 * i + 2] @ np.linalg.solve(covs[i], residual[2 * i : 2 * i + 2])
            for i in range(len(ordered))
        )
    )
    dof = 2 * len(ordered) - 4
    r_inverse = np.linalg.solve(rmat, np.eye(4))
    pcov = r_inverse @ r_inverse.T
    speed = float(np.hypot(params[2], params[3]))
    pa = float(np.degrees(np.arctan2(params[2], params[3])) % 360)
    return Tracklet(
        tuple(m.detection_id for m in ordered),
        epoch,
        origin.ra.deg,
        origin.dec.deg,
        (float(params[0]), float(params[1])),
        (float(params[2]), float(params[3])),
        tuple(map(tuple, pcov.tolist())),
        tuple(map(tuple, residual.reshape(-1, 2).tolist())),
        chi2,
        dof,
        speed,
        pa,
    )
