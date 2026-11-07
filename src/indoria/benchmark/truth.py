"""Truth-source request and response primitives. This module is curator/scorer only."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from typing import Any

SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
_HORIZONS_ROW_MARKERS = {
    "*",
    "C",
    "N",
    "A",
    "m",
    "i",
    "r",
    "e",
    "t",
    "s",
    *(sun + marker for sun in ("*", "C", "N", "A") for marker in ("m", "i", "r", "e", "t", "s")),
}


def skybot_params(
    epoch_utc: datetime, ra_deg: float, dec_deg: float, radius_deg: float
) -> list[tuple[str, str]]:
    if (
        epoch_utc.tzinfo is None
        or epoch_utc.utcoffset() is None
        or epoch_utc.utcoffset().total_seconds() != 0
    ):
        raise ValueError("SkyBoT TIME must be UTC")
    if not (
        math.isfinite(ra_deg)
        and 0 <= ra_deg < 360
        and math.isfinite(dec_deg)
        and -90 <= dec_deg <= 90
    ):
        raise ValueError("invalid J2000 cone center")
    if not (math.isfinite(radius_deg) and 0 < radius_deg <= 2):
        raise ValueError("invalid bounded cone radius")
    stamp = epoch_utc.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    # SkyBoT requires its documented nonstandard controls alongside SCS parameters.
    return [
        ("-observer", "I41"),
        ("-objFilter", "100"),
        ("-refsys", "EQJ2000"),
        ("-output", "all"),
        ("-filter", "0"),
        ("TIME", stamp),
        ("RA", f"{ra_deg:.10f}"),
        ("DEC", f"{dec_deg:.10f}"),
        ("SR", f"{radius_deg:.8f}"),
        ("RESPONSEFORMAT", "json"),
    ]


def _numbered(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        n = int(value)
        return n if n > 0 else None
    return None


def parse_skybot(body: bytes) -> list[dict]:
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("invalid SkyBoT JSON") from e
    if not isinstance(data, list):
        raise TypeError("SkyBoT response is not a complete result array")
    rows = []
    for item in data:
        if not isinstance(item, dict):
            raise TypeError("malformed SkyBoT row")
        number = _numbered(item.get("Num"))
        # Server-side objFilter=100 defines asteroid class membership; classes include orbital subclasses.
        cls = str(item.get("Class", "")).strip().lower()
        if number is None or "comet" in cls or "planet" in cls or "satellite" in cls:
            continue
        ra_hours = item.get("RA (hour)", item.get("RA (hms)"))
        ra_degrees = item.get("RA (deg)", item.get("_raj2000"))
        try:
            if ra_degrees is not None:
                ra_deg = float(ra_degrees)
            elif ra_hours is not None:
                parts = [float(x) for x in str(ra_hours).replace(":", " ").split()]
                if len(parts) == 1:
                    ra_deg = parts[0] * 15.0
                elif len(parts) == 3:
                    ra_deg = (parts[0] + parts[1] / 60 + parts[2] / 3600) * 15.0
                else:
                    raise ValueError
            else:
                raise ValueError
            dec_value = item.get("DEC (deg)", item.get("DEC (dms)"))
            dec_parts = str(dec_value).replace(":", " ").split()
            if len(dec_parts) == 1:
                dec = float(dec_parts[0])
            elif len(dec_parts) == 3:
                sign = -1 if dec_parts[0].startswith("-") else 1
                dec = sign * (
                    abs(float(dec_parts[0])) + float(dec_parts[1]) / 60 + float(dec_parts[2]) / 3600
                )
            else:
                raise ValueError
            if not (0 <= ra_deg < 360 and -90 <= dec <= 90):
                raise ValueError
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("invalid SkyBoT coordinate units/value") from e
        rows.append(
            {
                "number": number,
                "name": str(item.get("Name", "")),
                "ra_deg": ra_deg,
                "dec_deg": dec,
                "raw": item,
            }
        )
    rows.sort(key=lambda r: r["number"])
    return rows


def parse_horizons_json(body: bytes, *, expected_command: str) -> dict:
    try:
        obj = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("invalid Horizons JSON") from e
    if not isinstance(obj, dict) or obj.get("error") or "result" not in obj:
        raise ValueError("Horizons error response")
    result = obj["result"]
    if not isinstance(result, str) or "$$SOE" not in result or "$$EOE" not in result:
        raise ValueError("missing Horizons ephemeris block")
    header = result.split("$$SOE", 1)[0]
    target_lines = [
        line.strip() for line in header.splitlines() if line.strip().startswith("Target body name:")
    ]
    if len(target_lines) != 1:
        raise ValueError("Horizons target identity mismatch")
    # Horizons may resolve an ambiguous query to a different numbered body. Match
    # the leading target number exactly rather than accepting it as a substring.
    match = re.match(r"Target body name:\s*(\d+)\s", target_lines[0])
    if match is None or match.group(1) != expected_command:
        raise ValueError("Horizons target identity mismatch")
    return obj


def horizons_params(object_number: int, utc_times: list[datetime]) -> list[tuple[str, str]]:
    if not isinstance(object_number, int) or isinstance(object_number, bool) or object_number <= 0:
        raise ValueError("Horizons primary target must be a numbered small body")
    if not utc_times or any(
        t.tzinfo is None or t.utcoffset() is None or t.utcoffset().total_seconds() != 0
        for t in utc_times
    ):
        raise ValueError("Horizons times must be explicit UTC")
    stamps = []
    for value in utc_times:
        timestamp = value.astimezone(UTC)
        stamps.append(
            timestamp.strftime("%Y-%b-%d %H:%M:%S") + f".{timestamp.microsecond // 1000:03d}"
        )
    return [
        ("format", "json"),
        ("COMMAND", f"'{object_number};'"),
        ("OBJ_DATA", "YES"),
        ("MAKE_EPHEM", "YES"),
        ("EPHEM_TYPE", "OBSERVER"),
        ("CENTER", "I41@399"),
        ("REF_SYSTEM", "ICRF"),
        ("ANG_FORMAT", "DEG"),
        ("EXTRA_PREC", "YES"),
        ("TIME_TYPE", "UT"),
        # Horizons requires each calendar instant in TLIST to be quote-wrapped.
        # The API URL encoder handles the spaces and single quotes on transport.
        ("TLIST", " ".join(f"'{stamp}'" for stamp in stamps)),
        ("QUANTITIES", "'1,9,36,37'"),
    ]


def verify_horizons_observer(
    body: bytes,
    *,
    expected_name: str = "Palomar Mountain--ZTF",
    expected_lon_east_deg: float = 243.1402,
    expected_lat_deg: float = 33.3572755,
    tolerance_deg: float = 0.001,
) -> dict:
    obj = json.loads(body)
    text = obj.get("result") if isinstance(obj, dict) else None
    if not isinstance(text, str):
        raise TypeError("Horizons observer response is malformed")
    lines = text.splitlines()
    name = next(
        (line.split(":", 1)[1].strip() for line in lines if line.startswith("Center-site name:")),
        None,
    )
    geodetic = next(
        (line.split(":", 1)[1].strip() for line in lines if line.startswith("Center geodetic :")),
        None,
    )
    if "wldini(): error" in text.lower() or name != expected_name or geodetic is None:
        raise ValueError("Horizons observer site identity mismatch")
    try:
        parts = [float(x.strip()) for x in geodetic.split("{", 1)[0].split(",")]
        lon, lat, alt = parts
    except (ValueError, TypeError) as e:
        raise ValueError("invalid Horizons observer coordinates") from e
    delta_lon = (lon - expected_lon_east_deg + 180) % 360 - 180
    if abs(delta_lon) > tolerance_deg or abs(lat - expected_lat_deg) > tolerance_deg:
        raise ValueError("Horizons observer coordinates mismatch")
    return {
        "site_name": name,
        "longitude_east_deg": lon,
        "latitude_deg": lat,
        "altitude_km": alt,
        "mpc_code": "I41",
        "authoritative_source_uri": "https://vo.imcce.fr/webservices/data/displayIAUObsCodes.php",
        "authoritative_source_access_date": "2026-11-06",
        "authoritative_longitude_east_deg": 243.14022,
        "authoritative_rho_cos_phi": 0.836322,
        "authoritative_rho_sin_phi": 0.546875,
    }


def parse_horizons_ephemeris(
    body: bytes, *, expected_number: int, requested_utc: list[datetime]
) -> list[dict]:
    obj = parse_horizons_json(body, expected_command=str(expected_number))
    text = obj["result"]
    block = text.split("$$SOE", 1)[1].split("$$EOE", 1)[0]
    rows = []
    for line in block.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            stamp = datetime.strptime(parts[0] + " " + parts[1], "%Y-%b-%d %H:%M:%S.%f").replace(
                tzinfo=UTC
            )
            offset = 3 if len(parts) > 2 and parts[2] in _HORIZONS_ROW_MARKERS else 2
            ra = float(parts[offset])
            dec = float(parts[offset + 1])

            def optional(token):
                return None if token.lower() in {"n.a.", "na", "nan"} else float(token)

            magnitude = optional(parts[offset + 2])
            ra3 = optional(parts[offset + 4])
            dec3 = optional(parts[offset + 5])
            major = optional(parts[offset + 6])
            minor = optional(parts[offset + 7])
            theta = optional(parts[offset + 8])
            area = optional(parts[offset + 9])
            if not (0 <= ra < 360 and -90 <= dec <= 90):
                raise ValueError
        except (ValueError, IndexError) as e:
            raise ValueError("invalid Horizons ephemeris row") from e
        rows.append(
            {
                "time_utc": stamp.isoformat().replace("+00:00", "Z"),
                "ra_deg": ra,
                "dec_deg": dec,
                "predicted_v": magnitude,
                "ra_3sigma_arcsec": ra3,
                "dec_3sigma_arcsec": dec3,
                "ellipse_major_3sigma_arcsec": major,
                "ellipse_minor_3sigma_arcsec": minor,
                "ellipse_theta_deg": theta,
                "ellipse_area_3sigma_arcsec2": area,
                "uncertainty_semantics": "formal_3sigma",
                "coordinate_frame": "ICRF",
                "angular_units": "degrees",
                "raw_row": line,
            }
        )
    if len(rows) != len(requested_utc):
        raise ValueError("Horizons row count differs from requested instants")
    for row, requested in zip(rows, requested_utc, strict=True):
        delta = abs(
            (datetime.fromisoformat(row["time_utc"]) - requested.astimezone(UTC)).total_seconds()
        )
        if delta > 0.001:
            raise ValueError("Horizons returned timestamp mismatch")
    return rows
