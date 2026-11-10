"""Explicitly bounded public alert-source discovery primitives.

No request is made on import. The documented public ZTF alert archive is
reached only by an explicit caller, and response bodies are size-capped.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import zlib
from html.parser import HTMLParser
from typing import Any

ALERT_LISTING_URL = "https://ztf.uw.edu/alerts/public/"
ALERT_OBJECT_ROOT = "https://ztf.uw.edu/alerts/public/"
ALERT_DOMAIN_START = "2024-09-01"
ALERT_DOMAIN_END = "2024-10-01"
ALERT_USER_AGENT = "Indoria-Survey/0.1.0 (Phase 04 research)"
MAX_LISTING_BYTES = 2 * 1024 * 1024
MAX_ALERT_PREFIX_BYTES = 1024 * 1024


class AlertSourceError(ValueError):
    """Public alert listing or response does not meet its documented contract."""


class _Links(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def parse_alert_listing(html: bytes) -> list[dict[str, Any]]:
    """Parse only dated public alert tar identifiers in the frozen month."""
    if len(html) > MAX_LISTING_BYTES:
        raise AlertSourceError("alert_listing_response_exceeds_cap")
    try:
        decoded = html.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise AlertSourceError("alert_listing_not_utf8") from error
    parser = _Links()
    parser.feed(decoded)
    rows: dict[str, dict[str, Any]] = {}
    for href in parser.hrefs:
        match = re.search(r"ztf_public_(\d{8})\.tar\.gz$", href)
        if not match:
            continue
        date = f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:]}"
        if not ALERT_DOMAIN_START <= date < ALERT_DOMAIN_END:
            continue
        identifier = f"ztf_public_{match.group(1)}.tar.gz"
        if identifier in rows:
            continue
        rows[identifier] = {
            "identifier": identifier,
            "utc_night": date,
            "uri": ALERT_OBJECT_ROOT + identifier,
        }
    return sorted(rows.values(), key=lambda item: item["identifier"])


def hash_rank_alert_nights(rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    if type(limit) is not int or not 0 <= limit <= 12:
        raise AlertSourceError("alert_night_limit_out_of_range")
    if len({row.get("identifier") for row in rows}) != len(rows):
        raise AlertSourceError("duplicate_alert_night_identifier")
    ranked = []
    for row in rows:
        identifier = row.get("identifier")
        match = (
            re.fullmatch(r"ztf_public_(\d{8})\.tar\.gz", identifier)
            if isinstance(identifier, str)
            else None
        )
        if match is None or not ALERT_DOMAIN_START.replace("-", "") <= match.group(
            1
        ) < ALERT_DOMAIN_END.replace("-", ""):
            raise AlertSourceError("alert_identifier_outside_frozen_domain")
        date = f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:8]}"
        if row.get("utc_night") not in (None, date):
            raise AlertSourceError("alert_listing_date_identity_mismatch")
        if row.get("uri") not in (None, ALERT_OBJECT_ROOT + identifier):
            raise AlertSourceError("alert_listing_uri_identity_mismatch")
        digest = hashlib.sha256(f"phase04-alert-v1|{identifier}".encode()).hexdigest()
        ranked.append({**row, "rank_sha256": digest})
    return sorted(ranked, key=lambda item: (item["rank_sha256"], item["identifier"]))[:limit]


def bounded_listing_record(
    *,
    status: int,
    headers: dict[str, str],
    body: bytes,
    retrieved_at_utc: str,
    request_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    if status != 200:
        raise AlertSourceError("alert_listing_requires_http_200")
    if len(body) > MAX_LISTING_BYTES:
        raise AlertSourceError("alert_listing_response_exceeds_cap")
    return {
        "schema_name": "phase04_alert_listing_evidence",
        "schema_version": 1,
        "source_service": "official_ztf_uw_public_alert_archive",
        "listing_uri": ALERT_LISTING_URL,
        "request_headers": {
            key.lower(): value for key, value in sorted((request_headers or {}).items())
        },
        "retrieved_at_utc": retrieved_at_utc,
        "http_status": status,
        "response_headers": {key.lower(): value for key, value in sorted(headers.items())},
        "body_size_bytes": len(body),
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "entries": hash_rank_alert_nights(parse_alert_listing(body)),
    }


def fetch_alert_prefix(identifier: str, *, transport=None) -> tuple[dict[str, Any], bytes]:
    """Fetch at most the first MiB of one pre-ranked archive identity once."""
    import httpx

    if not re.fullmatch(r"ztf_public_202409\d{2}\.tar\.gz", identifier):
        raise AlertSourceError("alert_object_identifier_outside_frozen_domain")
    uri = ALERT_OBJECT_ROOT + identifier
    headers = {
        "User-Agent": ALERT_USER_AGENT,
        "Range": f"bytes=0-{MAX_ALERT_PREFIX_BYTES - 1}",
        "Accept-Encoding": "identity",
    }
    with (
        httpx.Client(timeout=60.0, follow_redirects=False, transport=transport) as client,
        client.stream("GET", uri, headers=headers) as response,
    ):
        body = bytearray()
        for block in response.iter_raw():
            remaining = MAX_ALERT_PREFIX_BYTES - len(body)
            if remaining <= 0:
                break
            body.extend(block[:remaining])
            if len(block) > remaining:
                break
        value = bytes(body)
        content_range = response.headers.get("content-range", "")
        range_match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", content_range)
        total_bytes = int(range_match.group(2)) if range_match else None
        expected_length = (
            min(MAX_ALERT_PREFIX_BYTES, total_bytes) if total_bytes is not None else None
        )
        contract_valid = (
            response.status_code == 206
            and range_match is not None
            and int(range_match.group(1)) == len(value) - 1
            and total_bytes is not None
            and len(value) == expected_length
            and response.headers.get("content-encoding", "identity").lower() in {"", "identity"}
        )
        evidence = {
            "schema_name": "phase04_alert_prefix_evidence",
            "schema_version": 1,
            "identifier": identifier,
            "request_uri": uri,
            "request_headers": {
                "User-Agent": headers["User-Agent"],
                "Range": headers["Range"],
                "Accept-Encoding": "identity",
            },
            "attempt_count": 1,
            "http_status": response.status_code,
            "response_headers": {
                key.lower(): value for key, value in sorted(response.headers.items())
            },
            "received_bytes": len(value),
            "body_sha256": hashlib.sha256(value).hexdigest(),
            "truncated_at_client_cap": len(value) == MAX_ALERT_PREFIX_BYTES,
            "range_honored": response.status_code == 206 and range_match is not None,
            "content_range_total_bytes": total_bytes,
            "contract_valid": contract_valid,
            "gzip_signature_valid": value.startswith(b"\x1f\x8b\x08"),
        }
        return evidence, value


def inspect_alert_prefix(body: bytes) -> dict[str, Any]:
    """Inspect the first tar member without requiring a complete archive."""
    if len(body) > MAX_ALERT_PREFIX_BYTES:
        raise AlertSourceError("alert_prefix_exceeds_cap")
    result: dict[str, Any] = {
        "gzip_signature_valid": body.startswith(b"\x1f\x8b\x08"),
        "first_member_found": False,
        "first_member_is_regular_file": False,
        "avro_ocf_signature_valid": False,
        "first_member_size_bytes": None,
    }
    try:
        with tarfile.open(fileobj=io.BytesIO(body), mode="r|gz") as archive:
            member = archive.next()
            if member is None:
                return result
            result.update(
                {
                    "first_member_found": True,
                    "first_member_name_sha256": hashlib.sha256(
                        member.name.encode("utf-8")
                    ).hexdigest(),
                    "first_member_is_regular_file": member.isfile(),
                    "first_member_size_bytes": member.size,
                }
            )
            if member.isfile():
                stream = archive.extractfile(member)
                if stream is not None:
                    avro_prefix = stream.read(256 * 1024)
                    result["avro_ocf_signature_valid"] = avro_prefix.startswith(b"Obj\x01")
                    metadata, _position = _parse_avro_ocf_metadata(avro_prefix)
                    schema_bytes = metadata.get("avro.schema")
                    if schema_bytes is not None:
                        try:
                            schema = json.loads(schema_bytes)
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            schema = None
                        if isinstance(schema, dict):
                            root_fields = {
                                field.get("name")
                                for field in schema.get("fields", [])
                                if isinstance(field, dict)
                            }
                            recursive_fields = _schema_field_names(schema)
                            result["schema_sha256"] = hashlib.sha256(schema_bytes).hexdigest()
                            result["schema_has_science_template_difference_cutouts"] = {
                                "cutoutScience",
                                "cutoutTemplate",
                                "cutoutDifference",
                            } <= root_fields
                            result["schema_has_gzip_fits_stamp_data"] = any(
                                row[0] == "stampData" and "bytes" in row[1]
                                for row in recursive_fields
                            )
                            result["schema_version"] = schema.get("doc")
    except (AlertSourceError, EOFError, OSError, tarfile.TarError, zlib.error) as error:
        result["prefix_parse_error"] = type(error).__name__
    return result


def _read_avro_long(data: bytes, position: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if position >= len(data) or shift > 63:
            raise AlertSourceError("avro_metadata_truncated")
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            break
        shift += 7
    return (value >> 1) ^ -(value & 1), position


def _read_avro_bytes(data: bytes, position: int) -> tuple[bytes, int]:
    length, position = _read_avro_long(data, position)
    if length < 0 or position + length > len(data):
        raise AlertSourceError("avro_metadata_value_truncated")
    return data[position : position + length], position + length


def _parse_avro_ocf_metadata(data: bytes) -> tuple[dict[str, bytes], int]:
    if not data.startswith(b"Obj\x01"):
        raise AlertSourceError("avro_object_container_signature_invalid")
    position = 4
    result: dict[str, bytes] = {}
    while True:
        count, position = _read_avro_long(data, position)
        if count == 0:
            break
        if count < 0:
            count = -count
            _block_size, position = _read_avro_long(data, position)
        for _ in range(count):
            key_bytes, position = _read_avro_bytes(data, position)
            value_bytes, position = _read_avro_bytes(data, position)
            result[key_bytes.decode("utf-8", errors="strict")] = value_bytes
    if position + 16 > len(data):
        raise AlertSourceError("avro_sync_marker_truncated")
    return result, position + 16


def _schema_field_names(schema: Any) -> list[tuple[str, list[str]]]:
    found: list[tuple[str, list[str]]] = []
    if isinstance(schema, dict):
        for field in schema.get("fields", []):
            if isinstance(field, dict) and isinstance(field.get("name"), str):
                field_type = field.get("type")
                normalized = field_type if isinstance(field_type, list) else [field_type]
                type_names = [
                    item.get("type") if isinstance(item, dict) else item for item in normalized
                ]
                found.append((field["name"], [str(item) for item in type_names]))
                found.extend(_schema_field_names(field_type))
        for key, value in schema.items():
            if key != "fields":
                found.extend(_schema_field_names(value))
    elif isinstance(schema, list):
        for value in schema:
            found.extend(_schema_field_names(value))
    return found
