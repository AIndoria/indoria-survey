"""Offline, hash-pinned DE440s and I41 observer state primitives.

This module intentionally has no network code.  The caller supplies an
externally retained manifest and asset root; every input is verified before it
is opened.  The hot ephemeris evaluator uses cached SPK type-2 coefficients,
while ``direct_body_state`` remains the jplephem reference implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import astropy.units as u
import erfa
import numpy as np
from astropy.coordinates import EarthLocation
from astropy.table import QTable
from astropy.time import Time, TimeDelta
from astropy.utils import iers
from astropy.utils.iers import LeapSeconds
from jplephem.spk import SPK
from numpy.polynomial.chebyshev import chebder, chebval

from indoria.benchmark.truth import load_i41_observatory_source
from indoria.phase06.contracts import IsolationError, SchemaError

AU_KM = 149_597_870.700
C_KM_S = 299_792.458
EARTH_EQUATORIAL_RADIUS_KM = 6378.137
SECONDS_PER_DAY = 86400.0
REQUIRED_BODIES = (1, 2, 4, 5, 6, 7, 8, 10, 301, 399)
GM_NAMES = {
    1: "BODY1_GM",
    2: "BODY2_GM",
    4: "BODY4_GM",
    5: "BODY5_GM",
    6: "BODY6_GM",
    7: "BODY7_GM",
    8: "BODY8_GM",
    10: "BODY10_GM",
    301: "BODY301_GM",
    399: "BODY399_GM",
}


@dataclass(frozen=True)
class SegmentCache:
    center: int
    target: int
    start_jd: float
    end_jd: float
    initial_jd: float
    interval_days: float
    coefficients_km: np.ndarray  # (records, xyz, Chebyshev coefficient)


@dataclass(frozen=True)
class DynamicsAssets:
    root: Path
    manifest: dict[str, Any]
    kernel: SPK
    segments: dict[tuple[int, int], SegmentCache]
    gm_km3_s2: dict[int, float]
    iers_table: iers.IERS_B
    leap_seconds: tuple[tuple[float, float, float], ...]
    site: EarthLocation
    manifest_sha256: str
    observer_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, Time]] = field(
        default_factory=dict, compare=False, repr=False
    )
    tdb_cache: dict[tuple[float, float], Time] = field(
        default_factory=dict, compare=False, repr=False
    )

    def body_state(
        self, body: int, tdb: Time | tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return SSB barycentric position [km] and velocity [km/s]."""
        jd1, jd2 = _tdb_parts(tdb)
        return _body_state_cached(body, jd1, jd2, self.segments)

    def direct_body_state(
        self, body: int, tdb: Time | tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reference result through direct jplephem segment evaluation."""
        jd1, jd2 = _tdb_parts(tdb)
        return _body_state_direct(body, jd1, jd2, self.kernel)

    def body_positions_packed(
        self, bodies: tuple[int, ...], jd1: np.ndarray, jd2: np.ndarray
    ) -> np.ndarray:
        """Return packed SSB body positions [km] at vector two-part TDB epochs.

        The result has shape ``(epoch, body, xyz)``.  This position-only API is
        the dynamics hot path; it deliberately does not calculate velocities.
        """
        first = np.asarray(jd1, dtype=np.float64)
        second = np.asarray(jd2, dtype=np.float64)
        if (
            first.ndim != 1
            or second.shape != first.shape
            or not np.isfinite(first).all()
            or not np.isfinite(second).all()
        ):
            raise SchemaError("packed_ephemeris_epoch_shape_invalid")
        if (
            not bodies
            or len(set(bodies)) != len(bodies)
            or not set(bodies).issubset(REQUIRED_BODIES)
        ):
            raise SchemaError("packed_ephemeris_body_order_invalid")
        return _body_positions_packed(bodies, first, second, self.segments)

    def observer_state(self, tai: Time) -> tuple[np.ndarray, np.ndarray, Time]:
        """Return I41 barycentric state at an exact TAI reception instant."""
        if not isinstance(tai, Time) or not tai.isscalar or tai.scale != "tai":
            raise SchemaError("observer_epoch_must_be_scalar_tai")
        key = (float(tai.tai.jd1), float(tai.tai.jd2))
        if key in self.observer_cache:
            return self.observer_cache[key]
        _verify_pinned_tai_offset(tai, self.leap_seconds)
        utc = tai.utc
        _require_eop_coverage(utc, self.iers_table)
        with (
            iers.conf.set_temp("auto_download", False),
            iers.conf.set_temp("auto_max_age", None),
            iers.conf.set_temp("iers_degraded_accuracy", "error"),
            iers.earth_orientation_table.set(self.iers_table),
        ):
            site_pos, site_vel = self.site.get_gcrs_posvel(utc)
        earth_pos, earth_vel = self.body_state(399, self.tdb_from_tai(tai))
        result = (
            earth_pos + site_pos.xyz.to_value(u.km),
            earth_vel + site_vel.xyz.to_value(u.km / u.s),
            tai.tdb,
        )
        self.observer_cache[key] = result
        return result

    def tdb_from_tai(self, tai: Time) -> Time:
        """Convert exact TAI to topocentric TDB at the frozen I41 location."""
        if not isinstance(tai, Time) or not tai.isscalar or tai.scale != "tai":
            raise SchemaError("dynamics_epoch_must_be_scalar_tai")
        key = (float(tai.tai.jd1), float(tai.tai.jd2))
        if key in self.tdb_cache:
            return self.tdb_cache[key]
        _verify_pinned_tai_offset(tai, self.leap_seconds)
        with (
            iers.conf.set_temp("auto_download", False),
            iers.conf.set_temp("auto_max_age", None),
            iers.conf.set_temp("iers_degraded_accuracy", "error"),
            iers.earth_orientation_table.set(self.iers_table),
        ):
            located_tai = Time(tai.jd1, tai.jd2, format="jd", scale="tai", location=self.site)
            result = located_tai.tdb
        self.tdb_cache[key] = result
        return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _contained_regular(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise IsolationError("dynamics_asset_path_invalid")
    root = root.resolve(strict=True)
    candidate = root / relative
    current = root
    for part in Path(relative).parts:
        if part in (".", ".."):
            raise IsolationError("dynamics_asset_path_escape")
        current = current / part
        if current.is_symlink():
            raise IsolationError("dynamics_asset_symlink_forbidden")
    resolved = candidate.resolve(strict=True)
    resolved.relative_to(root)
    if not resolved.is_file():
        raise IsolationError("dynamics_asset_not_regular_file")
    return resolved


def _verify_asset(root: Path, entry: dict[str, Any], name: str) -> Path:
    if not isinstance(entry, dict):
        raise SchemaError(f"dynamics_asset_entry_invalid:{name}")
    path = _contained_regular(root, entry.get("path", ""))
    size = path.stat().st_size
    if (
        type(entry.get("size_bytes")) is not int
        or entry["size_bytes"] != size
        or not isinstance(entry.get("sha256"), str)
        or sha256_file(path) != entry["sha256"]
    ):
        raise IsolationError(f"dynamics_asset_digest_or_size_mismatch:{name}")
    if path.stat().st_mode & 0o222:
        raise IsolationError(f"dynamics_asset_not_read_only:{name}")
    return path


def _parse_gm_table(text: str) -> dict[int, float]:
    values: dict[int, float] = {}
    for line in text.splitlines():
        match = re.match(r"\s*BODY(\d+)_GM\s*=\s*\(\s*([+\-\d.EeDd]+)\s*\)", line)
        if match:
            values[int(match.group(1))] = float(match.group(2).replace("D", "E"))
    if not set(REQUIRED_BODIES).issubset(values):
        raise SchemaError("de440_gm_table_missing_required_body")
    return {body: values[body] for body in REQUIRED_BODIES}


def _read_bulletin_b(path: Path) -> iers.IERS_B:
    """Parse the Bulletin B daily final-value table, rejecting extensions."""
    rows: list[tuple[float, ...]] = []
    in_section = False
    final = False
    for line in path.read_text("ascii").splitlines():
        if "1 - DAILY FINAL VALUES OF x, y, UT1-UTC" in line:
            in_section = True
            continue
        if in_section and "Final values" in line:
            final = True
            continue
        if in_section and "Preliminary extension" in line:
            break
        if not (in_section and final):
            continue
        fields = line.split()
        if len(fields) < 14 or not fields[0].isdigit() or len(fields[0]) != 4:
            continue
        _, _, _, mjd = map(float, fields[:4])
        xp_mas, yp_mas, dut1_ms, dx_mas, dy_mas = map(float, fields[4:9])
        rows.append((mjd, xp_mas, yp_mas, dut1_ms, dx_mas, dy_mas))
    if len(rows) < 3 or any(b[0] - a[0] != 1 for a, b in pairwise(rows)):
        raise SchemaError("bulletin_b_final_table_missing_or_noncontiguous")
    table = QTable()
    data = np.asarray(rows, dtype=np.float64)
    table["MJD"] = data[:, 0] * u.day
    table["PM_x"] = data[:, 1] * u.mas
    table["PM_y"] = data[:, 2] * u.mas
    table["UT1_UTC"] = data[:, 3] * u.ms
    table["dX_2000A"] = data[:, 4] * u.mas
    table["dY_2000A"] = data[:, 5] * u.mas
    return iers.IERS_B(table)


def _parse_leap_seconds(path: Path) -> tuple[tuple[float, float, float], ...]:
    """Return effective MJD, base TAI−UTC, and seconds/day slope."""
    rows = []
    pattern = re.compile(
        r"=JD\s+([0-9.]+)\s+TAI-UTC=\s*([0-9.]+)\s*S\s*\+\s*"
        r"\(MJD\s*-\s*([0-9.]+)\)\s*X\s*([0-9.]+)\s*S"
    )
    for line in path.read_text("ascii").splitlines():
        match = pattern.search(line)
        if match:
            jd, offset, _, rate = map(float, match.groups())
            rows.append((jd - 2_400_000.5, offset, rate))
    if not rows or any(b[0] <= a[0] for a, b in pairwise(rows)):
        raise SchemaError("pinned_leap_second_table_invalid")
    return tuple(rows)


def _install_pinned_erfa_leap_seconds(path: Path) -> None:
    """Install the pinned modern integer leap table without network fallback."""
    months = {
        "JAN": 1,
        "FEB": 2,
        "MAR": 3,
        "APR": 4,
        "MAY": 5,
        "JUN": 6,
        "JUL": 7,
        "AUG": 8,
        "SEP": 9,
        "OCT": 10,
        "NOV": 11,
        "DEC": 12,
    }
    pattern = re.compile(r"\s*(\d{4})\s+([A-Z]{3})\s+\d+\s*=JD\s+[0-9.]+\s+TAI-UTC=\s*([0-9.]+)")
    rows: list[tuple[int, int, float]] = []
    for line in path.read_text("ascii").splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        year, month, offset = match.groups()
        if int(year) >= 1972:
            rows.append((int(year), months[month], float(offset)))
    if not rows or rows[-1][2] != 37.0:
        raise IsolationError("pinned_leap_second_asset_has_no_current_integer_table")
    pinned = LeapSeconds(rows=rows, names=["year", "month", "tai_utc"])
    try:
        # Retain ERFA's pre-1972 conventions while updating/checking every
        # post-1972 integer leap step against the frozen source.
        pinned.update_erfa_leap_seconds()
    except ValueError as error:
        raise IsolationError("pinned_leap_seconds_conflict_with_erfa_table") from error


def _verify_pinned_tai_offset(tai: Time, rows: tuple[tuple[float, float, float], ...]) -> None:
    mjd = float(tai.utc.mjd)
    candidates = [row for row in rows if row[0] <= mjd]
    if not candidates:
        raise IsolationError("pinned_leap_seconds_do_not_cover_epoch")
    _, base, rate = candidates[-1]
    # TAI-UTC's linear pre-1972 terms use a reference MJD, retained by the
    # official file as the third term; for post-1972 the rate is exactly zero.
    # The parsed table's rate term is only used as a conservative consistency
    # check here; production Phase-06 epochs are post-1972 integer steps.
    if rate != 0.0:
        raise IsolationError("pre_1972_tai_utc_requires_explicit_reference_mjd")
    expected = base
    actual = float((tai.tai.jd1 - tai.utc.jd1 + tai.tai.jd2 - tai.utc.jd2) * SECONDS_PER_DAY)
    if abs(actual - expected) > 1e-6:
        raise IsolationError("astropy_leap_table_differs_from_pinned_iers_input")


def _require_eop_coverage(epoch_utc: Time, table: iers.IERS_B) -> None:
    mjd = float(epoch_utc.mjd)
    lo = float(table["MJD"][0].to_value(u.day))
    hi = float(table["MJD"][-1].to_value(u.day)) + 1.0
    if not lo <= mjd <= hi:
        raise IsolationError("pinned_bulletin_b_does_not_cover_epoch")


def _tdb_parts(epoch: Time | tuple[float, float]) -> tuple[float, float]:
    if isinstance(epoch, Time):
        if not epoch.isscalar or epoch.scale != "tdb":
            raise SchemaError("dynamics_epoch_must_be_scalar_tdb")
        return float(epoch.jd1), float(epoch.jd2)
    if (
        not isinstance(epoch, tuple)
        or len(epoch) != 2
        or not all(math.isfinite(float(value)) for value in epoch)
    ):
        raise SchemaError("dynamics_epoch_must_be_two_part_jd")
    return float(epoch[0]), float(epoch[1])


def _load_segment(segment: Any) -> SegmentCache:
    initial_jd, interval_days, coefficients = segment.load_array()
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.ndim != 3 or coefficients.shape[0] != 3:
        raise SchemaError("unsupported_spk_type2_coefficient_shape")
    coefficients = np.ascontiguousarray(np.moveaxis(coefficients, 0, 1))
    return SegmentCache(
        center=int(segment.center),
        target=int(segment.target),
        start_jd=float(segment.start_jd),
        end_jd=float(segment.end_jd),
        initial_jd=float(initial_jd),
        interval_days=float(interval_days),
        coefficients_km=coefficients,
    )


def _evaluate_segment(
    segment: SegmentCache, jd1: float, jd2: float
) -> tuple[np.ndarray, np.ndarray]:
    delta = (jd1 - segment.initial_jd) + jd2
    if delta < -1e-10 or delta > segment.end_jd - segment.initial_jd + 1e-10:
        raise IsolationError("cached_spk_segment_out_of_range")
    raw_index = delta / segment.interval_days
    index = math.floor(raw_index)
    if index == segment.coefficients_km.shape[0]:
        index -= 1
        fraction = 1.0
    else:
        fraction = raw_index - index
    if not 0 <= index < segment.coefficients_km.shape[0]:
        raise IsolationError("cached_spk_record_index_out_of_range")
    x = 2.0 * fraction - 1.0
    coeff = segment.coefficients_km[index]
    position = np.asarray([chebval(x, axis) for axis in coeff], dtype=np.float64)
    scale = 2.0 / (segment.interval_days * SECONDS_PER_DAY)
    velocity = np.asarray([chebval(x, chebder(axis)) * scale for axis in coeff])
    return position, velocity


def _segment_direct(
    kernel: SPK, center: int, target: int, jd1: float, jd2: float
) -> tuple[np.ndarray, np.ndarray]:
    try:
        position, velocity_per_day = kernel[center, target].compute_and_differentiate(jd1, jd2)
    except KeyError as error:
        raise IsolationError(f"de440_segment_unavailable:{center}:{target}") from error
    return np.asarray(position, dtype=np.float64), np.asarray(velocity_per_day) / SECONDS_PER_DAY


def _body_state_cached(
    body: int, jd1: float, jd2: float, segments: dict[tuple[int, int], SegmentCache]
) -> tuple[np.ndarray, np.ndarray]:
    if body in (301, 399):
        emb_pos, emb_vel = _evaluate_segment(segments[(0, 3)], jd1, jd2)
        rel_pos, rel_vel = _evaluate_segment(segments[(3, body)], jd1, jd2)
        return emb_pos + rel_pos, emb_vel + rel_vel
    try:
        return _evaluate_segment(segments[(0, body)], jd1, jd2)
    except KeyError as error:
        raise IsolationError(f"de440_body_unavailable:{body}") from error


def _evaluate_segment_positions_packed(
    segment: SegmentCache, jd1: np.ndarray, jd2: np.ndarray
) -> np.ndarray:
    delta = (jd1 - segment.initial_jd) + jd2
    if np.any(delta < -1e-10) or np.any(delta > segment.end_jd - segment.initial_jd + 1e-10):
        raise IsolationError("cached_spk_segment_out_of_range")
    delta = np.clip(delta, 0.0, segment.end_jd - segment.initial_jd)
    raw_index = delta / segment.interval_days
    index = np.floor(raw_index).astype(np.int64)
    final = index == segment.coefficients_km.shape[0]
    index[final] -= 1
    fraction = raw_index - index
    fraction[final] = 1.0
    if np.any(index < 0) or np.any(index >= segment.coefficients_km.shape[0]):
        raise IsolationError("cached_spk_record_index_out_of_range")
    x = 2.0 * fraction - 1.0
    coefficients = segment.coefficients_km[index]
    # Vectorized Clenshaw recurrence over epoch and Cartesian axes.
    b1 = np.zeros((len(jd1), 3), dtype=np.float64)
    b2 = np.zeros_like(b1)
    for order in range(coefficients.shape[2] - 1, 0, -1):
        b0 = coefficients[:, :, order] + 2.0 * x[:, None] * b1 - b2
        b2, b1 = b1, b0
    return np.ascontiguousarray(coefficients[:, :, 0] + x[:, None] * b1 - b2)


def _body_positions_packed(
    bodies: tuple[int, ...],
    jd1: np.ndarray,
    jd2: np.ndarray,
    segments: dict[tuple[int, int], SegmentCache],
) -> np.ndarray:
    result = np.empty((len(jd1), len(bodies), 3), dtype=np.float64)
    cache: dict[tuple[int, int], np.ndarray] = {}

    def segment(center: int, target: int) -> np.ndarray:
        key = (center, target)
        if key not in cache:
            try:
                cache[key] = _evaluate_segment_positions_packed(segments[key], jd1, jd2)
            except KeyError as error:
                raise IsolationError(f"de440_segment_unavailable:{center}:{target}") from error
        return cache[key]

    for column, body in enumerate(bodies):
        if body in (301, 399):
            result[:, column] = segment(0, 3) + segment(3, body)
        else:
            result[:, column] = segment(0, body)
    return result


def _body_state_direct(
    body: int, jd1: float, jd2: float, kernel: SPK
) -> tuple[np.ndarray, np.ndarray]:
    if body in (301, 399):
        emb_pos, emb_vel = _segment_direct(kernel, 0, 3, jd1, jd2)
        rel_pos, rel_vel = _segment_direct(kernel, 3, body, jd1, jd2)
        return emb_pos + rel_pos, emb_vel + rel_vel
    return _segment_direct(kernel, 0, body, jd1, jd2)


def validate_testpo(testpo_path: Path, assets: DynamicsAssets) -> dict[str, int | float | str]:
    """Compare supported JPL PLEPH vector components with pinned testpo.440."""
    # PLEPH numbering differs from SPK NAIF body IDs.
    mapping = {
        1: 1,
        2: 2,
        3: 399,
        4: 4,
        5: 5,
        6: 6,
        7: 7,
        8: 8,
        9: 9,
        10: 301,
        11: 10,
        12: 0,
        13: 3,
    }
    start_jd = min(value.start_jd for value in assets.segments.values())
    end_jd = max(value.end_jd for value in assets.segments.values())
    errors: list[float] = []
    compared = 0
    for line in Path(testpo_path).read_text("ascii").splitlines():
        fields = line.split()
        if len(fields) != 7 or fields[0] != "440":
            continue
        jd = float(fields[2])
        target, center, component = map(int, fields[3:6])
        expected = float(fields[6])
        if (
            jd < start_jd
            or jd > end_jd
            or target not in mapping
            or center not in mapping
            or component not in range(1, 7)
        ):
            continue
        target_body, center_body = mapping[target], mapping[center]
        target_pos, target_vel = (
            (np.zeros(3), np.zeros(3))
            if target_body == 0
            else _body_state_cached(target_body, jd, 0.0, assets.segments)
        )
        center_pos, center_vel = (
            (np.zeros(3), np.zeros(3))
            if center_body == 0
            else _body_state_cached(center_body, jd, 0.0, assets.segments)
        )
        if component <= 3:
            actual = (target_pos[component - 1] - center_pos[component - 1]) / AU_KM
        else:
            actual = (
                (target_vel[component - 4] - center_vel[component - 4]) * SECONDS_PER_DAY / AU_KM
            )
        errors.append(abs(actual - expected))
        compared += 1
    if not errors:
        raise IsolationError("jpl_testpo_has_no_supported_de440s_reference_rows")
    maximum = max(errors)
    if maximum > 1e-12:
        raise IsolationError("jpl_testpo_reference_parity_failed")
    return {
        "status": "passed",
        "rows_compared": compared,
        "max_abs_au_or_au_per_day_error": maximum,
        "coverage_scope": "supported PLEPH Cartesian components inside the DE440s SPK span",
    }


def validate_i41_site_erfa(
    tai: Time, assets: DynamicsAssets, *, derivative_step_seconds: float = 0.5
) -> dict[str, float | str]:
    """Cross-check Astropy site pos/vel against an explicit ERFA c2t chain."""
    if not math.isfinite(derivative_step_seconds) or derivative_step_seconds <= 0:
        raise SchemaError("site_validation_step_invalid")

    def independent_position(epoch_tai: Time) -> np.ndarray:
        epoch_utc = epoch_tai.utc
        epoch_tt = epoch_tai.tt
        with (
            iers.conf.set_temp("auto_download", False),
            iers.conf.set_temp("auto_max_age", None),
            iers.conf.set_temp("iers_degraded_accuracy", "error"),
            iers.earth_orientation_table.set(assets.iers_table),
        ):
            epoch_ut1 = epoch_utc.ut1
            xp, yp = assets.iers_table.pm_xy(epoch_utc)
        transform = erfa.c2t06a(
            float(epoch_tt.jd1),
            float(epoch_tt.jd2),
            float(epoch_ut1.jd1),
            float(epoch_ut1.jd2),
            float(xp.to_value(u.rad)),
            float(yp.to_value(u.rad)),
        )
        x, y, z = assets.site.to_geocentric()
        return transform.T @ np.asarray([x.to_value(u.m), y.to_value(u.m), z.to_value(u.m)])

    _verify_pinned_tai_offset(tai, assets.leap_seconds)
    _require_eop_coverage(tai.utc, assets.iers_table)
    step = TimeDelta(derivative_step_seconds, format="sec")
    pos_minus = independent_position(tai - step)
    pos_plus = independent_position(tai + step)
    erfa_velocity = (pos_plus - pos_minus) / (2.0 * derivative_step_seconds)
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
        iers.conf.set_temp("iers_degraded_accuracy", "error"),
        iers.earth_orientation_table.set(assets.iers_table),
    ):
        astropy_position, astropy_velocity = assets.site.get_gcrs_posvel(tai.utc)
    position_error_m = float(
        np.linalg.norm(independent_position(tai) - astropy_position.xyz.to_value(u.m))
    )
    velocity_error_m_s = float(
        np.linalg.norm(erfa_velocity - astropy_velocity.xyz.to_value(u.m / u.s))
    )
    return {
        "status": "measured",
        "position_error_m": position_error_m,
        "velocity_error_m_s": velocity_error_m_s,
        "derivative_step_seconds": derivative_step_seconds,
    }


def open_dynamics_assets(manifest_path: Path, root: Path) -> DynamicsAssets:
    """Load and verify the frozen, local-only numerical assets."""
    manifest_path = Path(manifest_path)
    root = Path(root).resolve(strict=True)
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SchemaError("dynamics_asset_manifest_invalid_json") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_name") != "phase06_dynamics_assets"
        or manifest.get("schema_version") != 1
        or manifest.get("ephemeris") != "DE440s"
        or manifest.get("runtime_network_fallback") is not False
    ):
        raise SchemaError("dynamics_asset_manifest_contract_mismatch")
    entries = manifest.get("assets")
    if not isinstance(entries, dict):
        raise SchemaError("dynamics_asset_manifest_entries_missing")
    required = {"spk", "gm", "iers_b", "leap_seconds", "testpo"}
    if not required.issubset(entries):
        raise SchemaError("dynamics_asset_manifest_asset_missing")
    paths = {key: _verify_asset(root, entries[key], key) for key in required}
    gm_text = paths["gm"].read_text("ascii")
    gms = _parse_gm_table(gm_text)
    kernel = SPK.open(str(paths["spk"]))
    segment_rows = [segment for segment in kernel.segments if segment.data_type == 2]
    segments = {
        (segment.center, segment.target): _load_segment(segment) for segment in segment_rows
    }
    required_segments = {(0, body) for body in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)}
    required_segments |= {(3, 301), (3, 399)}
    if not required_segments.issubset(segments):
        kernel.close()
        raise SchemaError("de440s_missing_required_type2_segment")
    iers_table = _read_bulletin_b(paths["iers_b"])
    leaps = _parse_leap_seconds(paths["leap_seconds"])
    _install_pinned_erfa_leap_seconds(paths["leap_seconds"])
    source, _ = load_i41_observatory_source(root)
    site_source = json.loads(source)
    lon = math.radians(float(site_source["longitude"]))
    rho_cos = float(site_source["rhocosphi"])
    rho_sin = float(site_source["rhosinphi"])
    site = EarthLocation.from_geocentric(
        EARTH_EQUATORIAL_RADIUS_KM * rho_cos * math.cos(lon),
        EARTH_EQUATORIAL_RADIUS_KM * rho_cos * math.sin(lon),
        EARTH_EQUATORIAL_RADIUS_KM * rho_sin,
        unit=u.km,
    )
    return DynamicsAssets(
        root=root,
        manifest=manifest,
        kernel=kernel,
        segments=segments,
        gm_km3_s2=gms,
        iers_table=iers_table,
        leap_seconds=leaps,
        site=site,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )
