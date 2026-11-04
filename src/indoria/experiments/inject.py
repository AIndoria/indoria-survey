"""Deterministic PSF and photon-noise injection for controlled validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product

import numpy as np
from astropy.wcs import WCS


@dataclass(frozen=True)
class InjectionScenario:
    scenario_id: str
    seed: int
    target_snr: float
    speed_arcsec_min: float
    direction_deg_east_of_north: float
    start_fraction_xy: tuple[float, float]
    available_exposures: int
    missing_exposure_index: int | None


@dataclass(frozen=True)
class SyntheticSequence:
    images: tuple[np.ndarray, ...]
    masks: tuple[np.ndarray, ...]
    wcs: WCS
    times_tai_mjd: tuple[float, ...]
    seeing_fwhm_px: tuple[float, ...]
    gain_e_per_unit: float
    read_noise_units: float
    base_seed: int
    background_variance_units2: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class GainEvidence:
    mode: str
    electrons_per_image_unit: float | None
    source: str | None
    units: str | None
    limitation: str


def resolve_tier_b_gain(
    header: dict, filtercode: str, approximate: dict | None = None
) -> GainEvidence:
    """Apply the approved exact -> sourced approximate -> omitted gain hierarchy."""
    import math

    gain = header.get("GAIN")
    units = str(header.get("GAINUNIT", "")).strip().lower().replace(" ", "")
    bunit = str(header.get("BUNIT", "")).strip().lower()
    unit_matches = (
        units in {"e-/image_unit", "electron/image_unit"}
        or units in {"e-/adu", "electron/adu"}
        and "adu" in bunit
        or units in {"e-/count", "electron/count"}
        and "count" in bunit
    )
    if (
        type(gain) in (int, float)
        and math.isfinite(float(gain))
        and float(gain) > 0
        and unit_matches
    ):
        return GainEvidence(
            "exact",
            float(gain),
            f"FITS header GAIN with GAINUNIT={header.get('GAINUNIT')}",
            "electron per image unit",
            "header value treated as exposure-specific only because an explicit gain unit is present",
        )
    if approximate is not None:
        required = {"value", "units", "filtercode", "source", "limitation"}
        if (
            set(approximate) != required
            or type(approximate["value"]) not in (int, float)
            or not math.isfinite(float(approximate["value"]))
            or approximate["value"] <= 0
            or approximate["units"] != "electron per image unit"
            or approximate["filtercode"] != filtercode
            or not isinstance(approximate["source"], str)
            or not approximate["source"].startswith(("https://", "doi:"))
            or not isinstance(approximate["limitation"], str)
            or not approximate["limitation"]
        ):
            raise ValueError(
                "approximate gain requires authoritative source, matching filter, units and limitation"
            )
        return GainEvidence(
            "approximate",
            float(approximate["value"]),
            approximate["source"],
            approximate["units"],
            approximate["limitation"],
        )
    return GainEvidence(
        "omitted",
        None,
        None,
        None,
        "no defensible per-exposure or authoritative filter-specific gain; source shot noise omitted",
    )


def tier_a_scenarios(seed: int = 20261102) -> tuple[InjectionScenario, ...]:
    out = []
    for snr, speed, direction, frac, n_exp, missing in product(
        (3.0, 5.0, 10.0, 20.0),
        (0.3, 1.0, 5.0, 15.0),
        (0.0, 90.0, 180.0, 270.0),
        ((0.15, 0.35), (0.65, 0.85)),
        (4, 6),
        (None, 2),
    ):
        identity = {
            "seed": seed,
            "snr": snr,
            "speed": speed,
            "direction": direction,
            "frac": frac,
            "available_exposures": n_exp,
            "missing_exposure_index": missing,
        }
        scenario_id = sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        derived_seed = int(scenario_id[:8], 16) ^ seed
        out.append(
            InjectionScenario(
                scenario_id, derived_seed, snr, speed, direction, frac, n_exp, missing
            )
        )
    return tuple(out)


def make_tier_a_sequence(*, size: int = 1024, seed: int = 20261102) -> SyntheticSequence:
    if size < 64:
        raise ValueError("synthetic image must be at least 64 pixels")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size]
    background = 700 + 0.035 * x + 0.025 * y + 8 * np.sin(x / 91) * np.cos(y / 113)
    gain = 1.7
    read_noise = 5.5
    images = []
    masks = []
    variances = []
    seeing = (2.3, 2.5, 2.8, 3.0, 3.2, 3.4)
    star_count = max(160, size * size // 900)
    star_x = rng.uniform(8, size - 8, star_count)
    star_y = rng.uniform(8, size - 8, star_count)
    star_flux = rng.lognormal(mean=7.5, sigma=0.9, size=star_count)
    # A stable crowded patch is present in every exposure.
    cx, cy = size * 0.68, size * 0.67
    crowded = [
        (cx + dx, cy + dy, float(1800 + 250 * ((i * 7) % 9)))
        for i, (dx, dy) in enumerate(
            (
                (-8, -3),
                (-5, 1),
                (-2, 4),
                (1, -5),
                (3, 0),
                (6, 4),
                (9, -2),
                (0, 9),
                (-9, 8),
                (7, 9),
                (11, 5),
                (-12, -7),
            )
        )
    ]
    for frame in range(6):
        expected = background.copy()
        sigma = seeing[frame] / 2.354820045
        # Vectorized local Gaussian stamps for a realistic stable field.
        for sx, sy, flux in zip(star_x, star_y, star_flux, strict=True):
            ix0, iy0 = round(sx), round(sy)
            radius = max(4, int(np.ceil(4 * sigma)))
            ya, yb = max(0, iy0 - radius), min(size, iy0 + radius + 1)
            xa, xb = max(0, ix0 - radius), min(size, ix0 + radius + 1)
            syy, sxx = np.mgrid[ya:yb, xa:xb]
            expected[ya:yb, xa:xb] += (
                flux
                * np.exp(-((sxx - sx) ** 2 + (syy - sy) ** 2) / (2 * sigma**2))
                / (2 * np.pi * sigma**2)
            )
        for sx, sy, flux in crowded:
            radius = int(np.ceil(4 * sigma))
            ya, yb = max(0, int(sy) - radius), min(size, int(sy) + radius + 1)
            xa, xb = max(0, int(sx) - radius), min(size, int(sx) + radius + 1)
            syy, sxx = np.mgrid[ya:yb, xa:xb]
            expected[ya:yb, xa:xb] += (
                flux
                * np.exp(-((sxx - sx) ** 2 + (syy - sy) ** 2) / (2 * sigma**2))
                / (2 * np.pi * sigma**2)
            )
        variances.append((expected / gain + read_noise**2).astype(np.float32))
        noisy = rng.poisson(np.maximum(expected, 0) * gain) / gain
        noisy += rng.normal(0.0, read_noise, (size, size))
        images.append(noisy.astype(np.float32))
        masks.append(np.zeros((size, size), dtype=bool))
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [(size + 1) / 2, (size + 1) / 2]
    wcs.wcs.crval = [359.999, 80.0]
    wcs.wcs.cd = np.array([[-1 / 3600, 0], [0, 1 / 3600]])
    return SyntheticSequence(
        tuple(images),
        tuple(masks),
        wcs,
        tuple(61000 + i * 10 / 1440 for i in range(6)),
        seeing,
        gain,
        read_noise,
        seed,
        tuple(variances),
    )


def _integrated_psf(
    size: int,
    x: float,
    y: float,
    flux: float,
    fwhm: float,
    velocity_px_s: tuple[float, float],
    exptime_s: float,
    rng: np.random.Generator,
    gain: float | None,
    axis_ratio: float = 1.0,
    position_angle_rad: float = 0.0,
) -> np.ndarray:
    if not np.isfinite(axis_ratio) or axis_ratio < 1 or axis_ratio > 2.5:
        raise ValueError("invalid bounded elliptical PSF axis ratio")
    sigma_major = fwhm / 2.354820045 * np.sqrt(axis_ratio)
    sigma_minor = fwhm / 2.354820045 / np.sqrt(axis_ratio)
    cos_theta, sin_theta = np.cos(position_angle_rad), np.sin(position_angle_rad)
    distance_per_second = float(np.hypot(*velocity_px_s))
    n = max(8, int(np.ceil(exptime_s)), int(np.ceil(distance_per_second * exptime_s / 0.1)))
    times = (np.arange(n) + 0.5) / n * exptime_s - exptime_s / 2
    radius = int(np.ceil(4 * sigma_major + distance_per_second * exptime_s / 2)) + 2
    x0 = int(np.floor(x - radius))
    x1 = int(np.ceil(x + radius)) + 1
    y0 = int(np.floor(y - radius))
    y1 = int(np.ceil(y + radius)) + 1
    coords_x = np.arange(x0, x1, dtype=float)
    coords_y = np.arange(y0, y1, dtype=float)
    yy, xx = np.meshgrid(coords_y, coords_x, indexing="ij")
    expected = np.zeros((len(coords_y), len(coords_x)), dtype=float)
    subpixel = np.linspace(-0.4, 0.4, 5)
    for t in times:
        xt, yt = x + velocity_px_s[0] * t, y + velocity_px_s[1] * t
        sample = np.zeros_like(expected)
        for oy in subpixel:
            for ox in subpixel:
                dx, dy = xx + ox - xt, yy + oy - yt
                major = dx * cos_theta + dy * sin_theta
                minor = -dx * sin_theta + dy * cos_theta
                sample += np.exp(-(major**2 / sigma_major**2 + minor**2 / sigma_minor**2) / 2)
        sample /= len(subpixel) ** 2
        sample_sum = float(sample.sum())
        if sample_sum > 0:
            expected += sample / sample_sum * flux / n
    stamp = expected if gain is None else rng.poisson(np.maximum(expected, 0) * gain) / gain
    full = np.zeros((size, size), dtype=float)
    clip_x0, clip_y0 = max(0, x0), max(0, y0)
    clip_x1, clip_y1 = min(size, x1), min(size, y1)
    if clip_x0 < clip_x1 and clip_y0 < clip_y1:
        full[clip_y0:clip_y1, clip_x0:clip_x1] = stamp[
            clip_y0 - y0 : clip_y1 - y0, clip_x0 - x0 : clip_x1 - x0
        ]
    return full


def render_mover(
    sequence: SyntheticSequence, scenario: InjectionScenario, *, gain_mode: str = "exact"
) -> tuple[tuple[np.ndarray, ...], dict]:
    if gain_mode not in {"exact", "approximate", "omitted"}:
        raise ValueError("invalid gain mode")
    gain = (
        sequence.gain_e_per_unit
        if gain_mode == "exact"
        else (sequence.gain_e_per_unit if gain_mode == "approximate" else None)
    )
    if gain_mode == "approximate":
        gain_source = "tier-a synthetic detector model; not exposure-specific ZTF gain"
    elif gain_mode == "exact":
        gain_source = "frozen synthetic sequence parameter"
    else:
        gain_source = None
    n_exp = scenario.available_exposures
    images = [np.asarray(frame[:], dtype=np.float32).copy() for frame in sequence.images[:n_exp]]
    size = images[0].shape[0]
    x0 = size / 2 + scenario.start_fraction_xy[0]
    y0 = size / 2 + scenario.start_fraction_xy[1]
    theta = np.deg2rad(scenario.direction_deg_east_of_north)
    velocity_east_north = np.array(
        [scenario.speed_arcsec_min * np.sin(theta), scenario.speed_arcsec_min * np.cos(theta)]
    )
    # Invert the local WCS east/north Jacobian so pixel motion follows the
    # requested physical sky-plane direction even when RA increases leftward.
    step = 0.01
    center_sky = sequence.wcs.pixel_to_world_values(x0, y0)
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    center_coord = SkyCoord(*center_sky, unit="deg")
    jacobian = np.empty((2, 2), dtype=float)
    for axis in range(2):
        plus = [x0, y0]
        minus = [x0, y0]
        plus[axis] += step
        minus[axis] -= step
        plus_coord = SkyCoord(*sequence.wcs.pixel_to_world_values(*plus), unit="deg")
        minus_coord = SkyCoord(*sequence.wcs.pixel_to_world_values(*minus), unit="deg")
        east_p, north_p = center_coord.spherical_offsets_to(plus_coord)
        east_m, north_m = center_coord.spherical_offsets_to(minus_coord)
        jacobian[:, axis] = [
            (east_p.to_value(u.arcsec) - east_m.to_value(u.arcsec)) / (2 * step),
            (north_p.to_value(u.arcsec) - north_m.to_value(u.arcsec)) / (2 * step),
        ]
    pixel_velocity = np.linalg.solve(jacobian, velocity_east_north)
    vx, vy = map(float, pixel_velocity)
    target_fluxes = []
    aperture_background_variances = []
    truth = []
    rng = np.random.default_rng(scenario.seed)
    for index in range(n_exp):
        if scenario.missing_exposure_index == index:
            truth.append({"exposure_index": index, "dropped": True})
            target_fluxes.append(None)
            continue
        dt_min = index * 10.0 - (n_exp - 1) * 5.0
        x = x0 + vx * dt_min
        y = y0 + vy * dt_min
        # Sky noise in an aperture-sized PSF footprint; solve the source-shot-noise quadratic.
        aperture_radius = 1.5 * sequence.seeing_fwhm_px[index]
        variance_map = sequence.background_variance_units2[index]
        xa, xb = (
            max(0, int(np.floor(x - aperture_radius))),
            min(size, int(np.ceil(x + aperture_radius)) + 1),
        )
        ya, yb = (
            max(0, int(np.floor(y - aperture_radius))),
            min(size, int(np.ceil(y + aperture_radius)) + 1),
        )
        yy, xx = np.mgrid[ya:yb, xa:xb]
        aperture = (xx - x) ** 2 + (yy - y) ** 2 <= aperture_radius**2
        base_variance = float(np.sum(variance_map[ya:yb, xa:xb][aperture]))
        aperture_background_variances.append(base_variance)
        if gain is None:
            flux = scenario.target_snr * np.sqrt(base_variance)
        else:
            flux = 0.5 * (
                scenario.target_snr**2 / gain
                + np.sqrt(
                    (scenario.target_snr**2 / gain) ** 2
                    + 4 * scenario.target_snr**2 * base_variance
                )
            )
        v_s = (vx / 60, vy / 60)
        frame_profile = _integrated_psf(
            size, x, y, flux, sequence.seeing_fwhm_px[index], v_s, 30.0, rng, gain
        )
        images[index] += frame_profile.astype(np.float32)
        ra, dec = sequence.wcs.pixel_to_world_values(x, y)
        target_fluxes.append(float(flux))
        truth.append(
            {
                "exposure_index": index,
                "dropped": False,
                "x": float(x),
                "y": float(y),
                "ra_deg": float(ra),
                "dec_deg": float(dec),
                "flux": float(flux),
                "requested_target_snr": scenario.target_snr,
            }
        )
    return tuple(images), {
        "scenario": asdict(scenario),
        "gain_mode": gain_mode,
        "gain_e_per_unit": gain,
        "gain_source": gain_source,
        "gain_limitation": "synthetic controlled input; no calibrated ZTF claim",
        "target_fluxes": target_fluxes,
        "truth": truth,
        "velocity_px_min": [vx, vy],
        "aperture_background_variance_units2": aperture_background_variances,
        "target_flux_formula": "source-shot-noise quadratic"
        if gain is not None
        else "background-only nominal target; source-shot-noise omitted",
        "seed": scenario.seed,
        "renderer": "integrated-gaussian-psf-v1",
        "temporal_max_step_seconds": 1.0,
        "temporal_max_motion_px": 0.1,
        "subpixel_quadrature": "5x5",
        "velocity_east_north_arcsec_min": velocity_east_north.tolist(),
    }
