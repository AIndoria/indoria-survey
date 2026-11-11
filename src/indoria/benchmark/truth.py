"""Truth-source request and response primitives. This module is curator/scorer only."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
MPC_OBSCODES_URL = "https://data.minorplanetcenter.net/api/obscodes"
MPC_OBSCODES_DOCUMENTATION_URL = "https://docs.minorplanetcenter.net/mpc-ops-docs/apis/obscodes/"
MPC_OBSCODES_PATH = Path("data/reference/mpc-observatory-codes.json")
MPC_OBSCODES_EVIDENCE_PATH = Path("data/reference/mpc-observatory-codes.evidence.json")
I41_ORIGINAL_CONSTANTS = {
    "longitude_east_deg": 243.14022,
    "rho_cos_phi": 0.836322,
    "rho_sin_phi": 0.546875,
}
_I41_COORDINATE_TOLERANCES = {
    "longitude_deg": 0.001,
    "latitude_deg": 0.001,
    "altitude_km": 0.01,
    "rho_component": 0.00001,
}


class HorizonsObserverVerificationError(RuntimeError):
    """Horizons response could not be confirmed for the frozen I41 observer."""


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
    epoch_utc: datetime | Time,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    maximum_radius_deg: float = 2.0,
) -> list[tuple[str, str]]:
    if isinstance(epoch_utc, Time):
        if not epoch_utc.isscalar:
            raise ValueError("SkyBoT TIME must be a scalar UTC instant")
        stamp = epoch_utc.utc.isot + "Z"
    else:
        if (
            epoch_utc.tzinfo is None
            or epoch_utc.utcoffset() is None
            or epoch_utc.utcoffset().total_seconds() != 0
        ):
            raise ValueError("SkyBoT TIME must be UTC")
        stamp = epoch_utc.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    if not (
        math.isfinite(ra_deg)
        and 0 <= ra_deg < 360
        and math.isfinite(dec_deg)
        and -90 <= dec_deg <= 90
    ):
        raise ValueError("invalid J2000 cone center")
    if (
        not math.isfinite(maximum_radius_deg)
        or maximum_radius_deg <= 0
        or not math.isfinite(radius_deg)
        or not 0 < radius_deg <= maximum_radius_deg
    ):
        raise ValueError("invalid bounded cone radius")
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


def parse_skybot(body: bytes, *, preserve_invalid_positions: bool = False) -> list[dict]:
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
        except (KeyError, TypeError, ValueError):
            if not preserve_invalid_positions:
                raise ValueError("invalid SkyBoT coordinate units/value") from None
            ra_deg = dec = None
        row = {
            "number": number,
            "name": str(item.get("Name", "")),
            "ra_deg": ra_deg,
            "dec_deg": dec,
            "raw": item,
        }
        if preserve_invalid_positions:
            row["position_status"] = (
                "invalid_or_unavailable_conservatively_retained"
                if ra_deg is None or dec is None
                else "valid"
            )
        rows.append(row)
    if preserve_invalid_positions:
        rows.sort(
            key=lambda r: (
                r["number"],
                hashlib.sha256(
                    json.dumps(
                        r["raw"], sort_keys=True, separators=(",", ":"), default=str
                    ).encode()
                ).hexdigest(),
            )
        )
    else:
        rows.sort(key=lambda r: r["number"])
    return rows


def parse_skybot_response(
    body: bytes | None,
    response_semantics: str,
    *,
    preserve_invalid_positions: bool = False,
) -> list[dict]:
    """Validate transport semantics against the actual bounded SkyBoT result bytes."""
    if response_semantics == "complete_empty_http_204":
        if body is not None:
            raise ValueError("SkyBoT HTTP 204 must not have a response body")
        return []
    if response_semantics not in ("complete_empty_http_200", "complete_nonempty"):
        raise ValueError("SkyBoT response has no complete successful transport semantics")
    if body is None or not body:
        raise ValueError("SkyBoT HTTP 200 requires its actual nonempty JSON body")
    rows = parse_skybot(body, preserve_invalid_positions=preserve_invalid_positions)
    expected = "complete_nonempty" if rows else "complete_empty_http_200"
    if response_semantics != expected:
        raise ValueError("SkyBoT response semantics disagree with parsed numbered asteroid rows")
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


def _as_utc_time(value: datetime | Time) -> Time:
    if isinstance(value, Time):
        return value.utc
    if value.tzinfo is None or value.utcoffset() is None or value.utcoffset().total_seconds() != 0:
        raise ValueError("time must be explicit UTC")
    return Time(value.astimezone(UTC), scale="utc")


def utc_time_stamp(value: datetime | Time, *, milliseconds: bool = False) -> str:
    """Format an exact Astropy UTC instant, including a leap second when present."""
    stamp = _as_utc_time(value)
    stamp.precision = 3 if milliseconds else 0
    result = stamp.isot
    return result


def _time_key(value: datetime | Time) -> tuple[float, float]:
    tai = _as_utc_time(value).tai
    return float(tai.jd1), float(tai.jd2)


def horizons_params(object_number: int, utc_times: list[datetime | Time]) -> list[tuple[str, str]]:
    if not isinstance(object_number, int) or isinstance(object_number, bool) or object_number <= 0:
        raise ValueError("Horizons primary target must be a numbered small body")
    if not utc_times:
        raise ValueError("Horizons times must be explicit UTC")
    stamps = []
    for value in utc_times:
        timestamp = _as_utc_time(value)
        timestamp.precision = 3
        stamps.append(timestamp.strftime("%Y-%b-%d %H:%M:%S.%f"))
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
    source_bytes: bytes,
    source_evidence: dict,
) -> dict:
    source = parse_i41_observatory_source(source_bytes, source_evidence)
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
    if "wldini(): error" in text.lower() or name != source["name"] or geodetic is None:
        raise ValueError("Horizons observer site identity mismatch")
    try:
        parts = [float(x.strip()) for x in geodetic.split("{", 1)[0].split(",")]
        lon, lat, alt = parts
    except (ValueError, TypeError) as e:
        raise ValueError("invalid Horizons observer coordinates") from e
    delta_lon = (lon - source["longitude_east_deg"] + 180) % 360 - 180
    if abs(delta_lon) > _I41_COORDINATE_TOLERANCES["longitude_deg"]:
        raise ValueError("Horizons observer coordinates mismatch")
    # MPC rho terms describe geocentric position in units of Earth's equatorial
    # radius. Convert them back to WGS84 geodetic coordinates and compare with
    # the exact Horizons echo. The source is rounded to six decimal places.
    equatorial_radius_km = 6378.137
    longitude_rad = math.radians(source["longitude_east_deg"])
    x = equatorial_radius_km * source["rho_cos_phi"] * math.cos(longitude_rad)
    y = equatorial_radius_km * source["rho_cos_phi"] * math.sin(longitude_rad)
    z = equatorial_radius_km * source["rho_sin_phi"]
    derived = EarthLocation.from_geocentric(x, y, z, unit=u.km).to_geodetic("WGS84")
    delta_lat = lat - float(derived.lat.deg)
    delta_alt = alt - float(derived.height.to_value(u.km))
    if (
        abs(delta_lat) > _I41_COORDINATE_TOLERANCES["latitude_deg"]
        or abs(delta_alt) > _I41_COORDINATE_TOLERANCES["altitude_km"]
    ):
        raise ValueError("Horizons observer geodetic coordinates mismatch")
    # Independently round-trip the echoed geodetic coordinates to the MPC
    # rho convention, retaining both source values and computed deltas.
    echoed = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, alt * u.km)
    x_echo, y_echo, z_echo = (float(value.to_value(u.km)) for value in echoed.to_geocentric())
    echoed_rho_cos = math.hypot(x_echo, y_echo) / equatorial_radius_km
    echoed_rho_sin = z_echo / equatorial_radius_km
    rho_cos_delta = echoed_rho_cos - source["rho_cos_phi"]
    rho_sin_delta = echoed_rho_sin - source["rho_sin_phi"]
    if (
        abs(rho_cos_delta) > _I41_COORDINATE_TOLERANCES["rho_component"]
        or abs(rho_sin_delta) > _I41_COORDINATE_TOLERANCES["rho_component"]
    ):
        raise ValueError("Horizons observer rho comparison mismatch")
    return {
        "site_name": name,
        "longitude_east_deg": lon,
        "latitude_deg": lat,
        "altitude_km": alt,
        "mpc_code": "I41",
        "authoritative_source": source["source_evidence"],
        "authoritative_record": source["record"],
        "original_i41_constants": I41_ORIGINAL_CONSTANTS.copy(),
        "derived_wgs84_geodetic": {
            "longitude_east_deg": source["longitude_east_deg"],
            "latitude_deg": float(derived.lat.deg),
            "altitude_km": float(derived.height.to_value(u.km)),
        },
        "comparison": {
            "longitude_delta_deg": delta_lon,
            "latitude_delta_deg": delta_lat,
            "altitude_delta_km": delta_alt,
            "echoed_rho_cos_phi": echoed_rho_cos,
            "echoed_rho_sin_phi": echoed_rho_sin,
            "rho_cos_delta": rho_cos_delta,
            "rho_sin_delta": rho_sin_delta,
        },
        "tolerances": _I41_COORDINATE_TOLERANCES.copy(),
    }


def require_horizons_observer(
    body: bytes,
    *,
    source_bytes: bytes,
    source_evidence: dict,
) -> dict:
    """Wrap any observer parse/mismatch as a campaign-stopping I41 failure."""
    try:
        return verify_horizons_observer(
            body, source_bytes=source_bytes, source_evidence=source_evidence
        )
    except Exception as error:
        raise HorizonsObserverVerificationError(str(error)) from error


def parse_i41_observatory_source(source_bytes: bytes, source_evidence: dict) -> dict:
    """Validate byte-identified MPC API evidence and extract the I41 record."""
    required = {
        "schema_name",
        "schema_version",
        "source_uri",
        "source_documentation_uri",
        "request_method",
        "request_body",
        "request_started_at_utc",
        "retrieved_at_utc",
        "response_url",
        "response_status",
        "response_headers",
        "media_type",
        "sha256",
        "size_bytes",
    }
    if not isinstance(source_evidence, dict) or set(source_evidence) != required:
        raise ValueError("authoritative I41 source evidence is missing or malformed")
    response_headers = source_evidence["response_headers"]
    content_type = (
        response_headers.get("content-type") if isinstance(response_headers, dict) else None
    )
    if (
        source_evidence["schema_name"] != "phase03_authoritative_observatory_source"
        or source_evidence["schema_version"] != 1
        or source_evidence["source_uri"] != MPC_OBSCODES_URL
        or source_evidence["source_documentation_uri"] != MPC_OBSCODES_DOCUMENTATION_URL
        or source_evidence["request_method"] != "GET"
        or source_evidence["request_body"] != {"obscode": "I41"}
        or type(source_evidence["response_status"]) is not int
        or source_evidence["response_status"] != 200
        or source_evidence["response_url"] != MPC_OBSCODES_URL
        or source_evidence["media_type"] != "application/json"
        or not isinstance(content_type, str)
        or content_type.split(";", 1)[0].strip().lower() != "application/json"
        or type(source_evidence["size_bytes"]) is not int
        or source_evidence["size_bytes"] != len(source_bytes)
        or source_evidence["sha256"] != hashlib.sha256(source_bytes).hexdigest()
    ):
        raise ValueError("authoritative I41 source identity or digest mismatch")
    content_length = response_headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) != len(source_bytes):
                raise ValueError("authoritative I41 source response length mismatch")
        except (TypeError, ValueError) as error:
            raise ValueError("authoritative I41 source response length mismatch") from error
    try:
        timestamps = []
        for key in ("request_started_at_utc", "retrieved_at_utc"):
            value = source_evidence[key]
            if not isinstance(value, str) or not value.endswith("Z"):
                raise ValueError
            parsed = datetime.fromisoformat(value)
            if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
                raise ValueError
            timestamps.append(parsed)
        if timestamps[0] > timestamps[1]:
            raise ValueError
        source_record = json.loads(source_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("authoritative I41 source evidence or JSON is invalid") from error
    if not isinstance(source_record, dict) or source_record.get("obscode") != "I41":
        raise ValueError("authoritative I41 source record is missing or ambiguous")
    try:
        longitude = float(source_record["longitude"])
        rho_cos = float(source_record["rhocosphi"])
        rho_sin = float(source_record["rhosinphi"])
        name = source_record["name"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("authoritative I41 source record is malformed") from error
    if (
        not all(math.isfinite(value) for value in (longitude, rho_cos, rho_sin))
        or not 0 <= longitude < 360
        or not isinstance(name, str)
    ):
        raise ValueError("authoritative I41 longitude is invalid")
    if name != "Palomar Mountain--ZTF":
        raise ValueError("authoritative I41 source site name mismatch")
    if (
        abs(longitude - I41_ORIGINAL_CONSTANTS["longitude_east_deg"]) > 1e-7
        or abs(rho_cos - I41_ORIGINAL_CONSTANTS["rho_cos_phi"]) > 5e-7
        or abs(rho_sin - I41_ORIGINAL_CONSTANTS["rho_sin_phi"]) > 5e-7
    ):
        raise ValueError("authoritative I41 source differs from frozen source constants")
    longitude_degrees = int(longitude)
    longitude_minutes = int((longitude - longitude_degrees) * 60)
    longitude_seconds = (longitude - longitude_degrees) * 3600 - longitude_minutes * 60
    return {
        "name": name,
        "longitude_east_deg": longitude,
        "rho_cos_phi": rho_cos,
        "rho_sin_phi": rho_sin,
        "record": {
            "code": "I41",
            "longitude_dms": [longitude_degrees, longitude_minutes, longitude_seconds],
            "longitude_east_deg": longitude,
            "longitude_source_degrees_east": source_record["longitude"],
            "rho_cos_phi": rho_cos,
            "rho_sin_phi": rho_sin,
            "name": name,
            "updated_at": source_record.get("updated_at"),
        },
        "source_evidence": {
            **source_evidence,
            "path": MPC_OBSCODES_PATH.as_posix(),
            "source_sha256": source_evidence["sha256"],
            "source_size_bytes": source_evidence["size_bytes"],
            "evidence": source_evidence.copy(),
            "artifact": {
                "path": MPC_OBSCODES_PATH.as_posix(),
                "sha256": source_evidence["sha256"],
                "size_bytes": source_evidence["size_bytes"],
                "kind": "i41_observatory_code_source",
                "media_type": source_evidence["media_type"],
            },
        },
    }


def load_i41_observatory_source(root: Path) -> tuple[bytes, dict]:
    root = root.resolve()
    paths = [root / MPC_OBSCODES_PATH, root / MPC_OBSCODES_EVIDENCE_PATH]
    for path in paths:
        current = root
        for part in path.relative_to(root).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("authoritative I41 source evidence may not use symlinks")
        if not current.is_file():
            raise ValueError("authoritative I41 observatory source evidence is unavailable")
        current.resolve(strict=True).relative_to(root)
    source_path, evidence_path = paths
    source_bytes = source_path.read_bytes()
    evidence = json.loads(evidence_path.read_text("utf-8"))
    parse_i41_observatory_source(source_bytes, evidence)
    return source_bytes, evidence


def verify_i41_truth_provenance(root: Path, truth_record: dict) -> None:
    """Recheck persisted source bytes and the exact Horizons site echo offline."""
    observer = truth_record.get("observer_metadata", {})
    if isinstance(observer, dict) and observer.get("synthetic") is True:
        return
    from indoria.benchmark.schemas import canonical_sha256, verify_artifact

    authority = observer.get("authoritative_source") if isinstance(observer, dict) else None
    if not isinstance(authority, dict):
        raise TypeError("I41 authoritative observer evidence is missing")
    sidecar = authority.get("evidence")
    source_artifact = authority.get("artifact")
    if not isinstance(sidecar, dict) or not isinstance(source_artifact, dict):
        raise TypeError("I41 authoritative source bytes are not described")
    source_path = verify_artifact(root, source_artifact)
    horizons_sources = [
        source
        for source in truth_record.get("sources", [])
        if isinstance(source, dict) and source.get("request_url") == HORIZONS_URL
    ]
    if len(horizons_sources) != 1 or not isinstance(horizons_sources[0].get("artifact"), dict):
        raise ValueError("I41 Horizons response evidence is missing or ambiguous")
    horizons_path = verify_artifact(root, horizons_sources[0]["artifact"])
    verified = verify_horizons_observer(
        horizons_path.read_bytes(),
        source_bytes=source_path.read_bytes(),
        source_evidence=sidecar,
    )
    if canonical_sha256(verified) != canonical_sha256(observer):
        raise ValueError("I41 observer metadata differs from verified source/response evidence")


def parse_horizons_ephemeris(
    body: bytes, *, expected_number: int, requested_utc: list[datetime | Time]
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
            date_parts = parts[0].split("-")
            if len(date_parts) != 3 or date_parts[1] not in {
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
            }:
                raise ValueError
            month = datetime.strptime(date_parts[1], "%b").month
            stamp = Time(
                f"{int(date_parts[0]):04d}-{month:02d}-{int(date_parts[2]):02d}T{parts[1]}",
                format="isot",
                scale="utc",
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
                "time_utc": utc_time_stamp(stamp, milliseconds=True) + "Z",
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
        returned_time = Time(row["time_utc"].removesuffix("Z"), format="isot", scale="utc")
        delta = abs((returned_time.tai - _as_utc_time(requested).tai).to_value(u.s))
        if delta > 0.001:
            raise ValueError("Horizons returned timestamp mismatch")
    return rows
