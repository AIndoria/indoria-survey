"""MOST/IBE object-aware proposal discovery with deterministic bounded queues."""

from __future__ import annotations

import csv
import hashlib
import html
import itertools
import json
import math
import re
import shlex
import time as system_time
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from datetime import time as datetime_time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

from astropy.time import Time

from indoria.archive.irsa import COLUMNS, parse_csv
from indoria.archive.observation_sets import iter_ordered_windows, observation_identity
from indoria.benchmark.config import BenchmarkConfig
from indoria.benchmark.discovery_client import (
    IBE_SEARCH_URL,
    MOST_URL,
    CampaignBudget,
    DiscoveryClient,
    DiscoveryRequestError,
)
from indoria.benchmark.exclusions import load_exposure_exclusions
from indoria.benchmark.schemas import seal_record, validate_record
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import artifact_record
from indoria.provenance.storage import atomic_json

MOST_REQUIRED = {
    "field",
    "ccdid",
    "qid",
    "filtercode",
    "pid",
    "time_value",
    "time_format",
}
ALIASES = {
    "image_id": "pid",
    "imageid": "pid",
    "science_product_id": "pid",
    "date_obs": "obsdate",
    "obs_date": "obsdate",
    "mjd": "mjd_obs",
    "mjdobs": "mjd_obs",
    "obs_mjd": "mjd_obs",
    "jd": "obsjd",
    "jdate": "obsjd",
    "obs_jd": "obsjd",
    "ccd": "ccdid",
    "quad": "qid",
    "filter": "filtercode",
    "fracday": "filefracday",
    "file_frac_day": "filefracday",
    "match_flag": "match",
}
DATE_BLOCKS = (
    (datetime(2018, 6, 1, tzinfo=UTC), datetime(2018, 12, 1, tzinfo=UTC)),
    (datetime(2018, 12, 1, tzinfo=UTC), datetime(2019, 6, 1, tzinfo=UTC)),
)


class DiscoveryContractError(ValueError):
    """An upstream response is not complete or does not preserve source identity."""


def _ibe_archive_request_evidence(evidence: dict, params: list[tuple[str, str]]) -> dict:
    """Adapt DiscoveryClient evidence to the Phase 00 artifact provenance contract."""
    attempts = evidence.get("attempts")
    if (
        evidence.get("service") != "ibe"
        or evidence.get("response_status") != 200
        or not isinstance(attempts, list)
        or not attempts
        or not isinstance(attempts[-1], dict)
        or attempts[-1].get("status") != 200
        or not isinstance(attempts[-1].get("url"), str)
    ):
        raise DiscoveryContractError("ibe_request_evidence_incomplete")
    return {
        "request_url": evidence.get("request_url"),
        "canonical_params": dict(params),
        "request_key": evidence.get("request_key"),
        "cache_hit": evidence.get("cache_hit"),
        "source_service": "irsa_ztf",
        "url": attempts[-1]["url"],
        "status": evidence["response_status"],
        "response_headers": evidence.get("response_headers"),
        "retrieved_at_utc": evidence.get("retrieved_at_utc"),
        "attempts": attempts,
    }


def _canonical_column(value: str) -> str:
    key = "_".join(value.strip().strip("|").lower().replace("-", " ").split())
    return ALIASES.get(key, key)


class _MOSTHtml(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell_depth = 0
        self._cell_text: list[str] = []
        self._anchor: tuple[str, list[str]] | None = None
        self.anchors: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag.lower() == "table":
            self._table = []
            self.tables.append(self._table)
        elif tag.lower() == "tr" and self._table is not None:
            self._row = []
        elif tag.lower() in {"td", "th"} and self._row is not None:
            self._cell_depth += 1
            self._cell_text = []
        elif tag.lower() == "a" and values.get("href"):
            self._anchor = (values["href"], [])

    def handle_data(self, data):
        if self._cell_depth:
            self._cell_text.append(data)
        if self._anchor is not None:
            self._anchor[1].append(data)

    def handle_endtag(self, tag):
        if tag.lower() in {"td", "th"} and self._cell_depth and self._row is not None:
            self._row.append(" ".join("".join(self._cell_text).split()))
            self._cell_depth = 0
            self._cell_text = []
        elif tag.lower() == "tr" and self._row is not None and self._table is not None:
            if self._row:
                self._table.append(self._row)
            self._row = None
        elif tag.lower() == "a" and self._anchor is not None:
            self.anchors.append((self._anchor[0], " ".join("".join(self._anchor[1]).split())))
            self._anchor = None
        elif tag.lower() == "table":
            self._table = None


def _table_columns(header: list[str]) -> list[str]:
    return [_canonical_column(value) for value in header]


def _rows_from_html(body: bytes) -> tuple[list[dict] | None, str | None]:
    parser = _MOSTHtml()
    try:
        parser.feed(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise DiscoveryContractError("most_html_encoding_invalid") from error
    for table in parser.tables:
        if not table:
            continue
        for header_index, header in enumerate(table[:5]):
            columns = _table_columns(header)
            if not (set(columns) & {"obsjd", "mjd_obs", "obsdate"}):
                continue
            if not {"field", "ccdid", "qid", "filtercode"}.issubset(columns):
                continue
            if not (set(columns) & {"pid", "filefracday"}):
                continue
            result = []
            for row in table[header_index + 1 :]:
                if not row or all(not value for value in row):
                    continue
                if len(row) != len(columns):
                    raise DiscoveryContractError("most_html_table_row_fields_mismatch")
                values = dict(zip(columns, row, strict=True))
                if set(columns).intersection({"pid", "filefracday"}) and values.get("field"):
                    result.append(values)
            return result, None
    metadata_links = [
        href
        for href, label in parser.anchors
        if "image metadata" in label.casefold() and "matched object position" in label.casefold()
    ]
    if len(metadata_links) == 1:
        return None, urljoin(MOST_URL, html.unescape(metadata_links[0]))
    if len(metadata_links) > 1:
        raise DiscoveryContractError("most_multiple_metadata_table_links")
    return None, None


def _parse_ipac_or_ascii(body: bytes) -> list[dict] | dict | None:
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DiscoveryContractError("most_table_encoding_invalid") from error
    lines = [line.rstrip("\r\n") for line in text.splitlines()]
    fixlen_lines = [line for line in lines if line.lstrip().casefold().startswith("\\fixlen")]
    fixlen_match = (
        re.fullmatch(r"\\fixlen\s*=\s*([TF])", fixlen_lines[0].strip(), re.IGNORECASE)
        if fixlen_lines
        else None
    )
    if len(fixlen_lines) > 1 or (fixlen_lines and fixlen_match is None):
        raise DiscoveryContractError("most_ipac_fixlen_metadata_invalid")
    fixed_marker = bool(fixlen_match and fixlen_match.group(1).upper() == "T")
    null_lines = [line for line in lines if line.lstrip().casefold().startswith("\\null")]
    null_match = (
        re.fullmatch(r"\\null\s*=\s*\"?(.*?)\"?", null_lines[0].strip(), re.IGNORECASE)
        if null_lines
        else None
    )
    if len(null_lines) > 1 or (null_lines and null_match is None):
        raise DiscoveryContractError("most_ipac_null_metadata_invalid")
    null_value = null_match.group(1).strip().strip('"') if null_match else None
    if null_value == "":
        raise DiscoveryContractError("most_ipac_null_metadata_invalid")
    # MOST Brief may return an IPAC-style table. Pipe-delimited column headers
    # are authoritative. In fixlen mode they also define exact byte/character
    # slices for following non-pipe records.
    pipe_lines = [line for line in lines if line.lstrip().startswith("|")]
    if fixed_marker and not pipe_lines:
        raise DiscoveryContractError("most_ipac_fixed_header_missing")
    for index, line in enumerate(pipe_lines):
        columns = _table_columns([part.strip() for part in line.strip().strip("|").split("|")])
        if len(set(columns)) != len(columns) or any(not column for column in columns):
            raise DiscoveryContractError("most_ipac_column_names_invalid")
        if not {"field", "ccdid", "qid", "filtercode"}.issubset(columns):
            continue
        if not (set(columns) & {"pid", "filefracday"}):
            continue
        if not (set(columns) & {"obsjd", "mjd_obs", "obsdate"}):
            continue
        if fixed_marker:
            header_line = line
            boundaries = [i for i, char in enumerate(header_line) if char == "|"]
            if (
                len(boundaries) != len(columns) + 1
                or boundaries[0] != len(header_line) - len(header_line.lstrip())
                or boundaries[-1] != len(header_line.rstrip()) - 1
            ):
                raise DiscoveryContractError("most_ipac_fixed_header_boundaries_invalid")
            if any(ord(character) > 127 for character in header_line):
                raise DiscoveryContractError("most_ipac_fixed_width_non_ascii_header")
            fixed_boundaries = tuple(boundaries)
            fixed_width = len(header_line)

            def slices(
                record: str,
                error_code: str,
                *,
                delimiter: str = "space",
                record_width: int = fixed_width,
                positions: tuple[int, ...] = fixed_boundaries,
            ) -> list[str]:
                if len(record) != record_width:
                    raise DiscoveryContractError(error_code)
                if not record.isascii():
                    raise DiscoveryContractError("most_ipac_fixed_width_non_ascii")
                expected = "|" if delimiter == "pipe" else " "
                if any(record[position] != expected for position in positions):
                    raise DiscoveryContractError(error_code)
                return [record[a + 1 : b].strip() for a, b in itertools.pairwise(positions)]

            all_lines = [line.rstrip("\r\n") for line in text.splitlines()]
            actual_header = next(
                i for i, candidate in enumerate(all_lines) if candidate == header_line
            )
            cursor = actual_header + 1
            if cursor >= len(all_lines) or not all_lines[cursor].lstrip().startswith("|"):
                raise DiscoveryContractError("most_ipac_fixed_type_row_missing")
            type_line = all_lines[cursor]
            if [i for i, char in enumerate(type_line) if char == "|"] != boundaries:
                raise DiscoveryContractError("most_ipac_fixed_metadata_boundaries_mismatch")
            types = [
                value.casefold()
                for value in slices(
                    type_line, "most_ipac_fixed_type_row_width_mismatch", delimiter="pipe"
                )
            ]
            allowed_types = {
                "int",
                "integer",
                "long",
                "short",
                "byte",
                "double",
                "float",
                "real",
                "char",
                "string",
                "date",
                "boolean",
            }
            if any(value.casefold() not in allowed_types for value in types):
                raise DiscoveryContractError("most_ipac_fixed_type_invalid")
            type_by_column = dict(zip(columns, types, strict=True))
            if any(
                type_by_column.get(name) not in {"int", "integer", "long", "short", "byte"}
                for name in ("field", "ccdid", "qid")
            ):
                raise DiscoveryContractError("most_ipac_fixed_identity_type_invalid")
            if type_by_column.get("filtercode") not in {"char", "string"}:
                raise DiscoveryContractError("most_ipac_fixed_filter_type_invalid")
            if "pid" in type_by_column and type_by_column["pid"] not in {"int", "integer", "long"}:
                raise DiscoveryContractError("most_ipac_fixed_pid_type_invalid")
            if "filefracday" in type_by_column and type_by_column["filefracday"] not in {
                "int",
                "integer",
                "long",
                "char",
                "string",
            }:
                raise DiscoveryContractError("most_ipac_fixed_filefracday_type_invalid")
            time_columns = [
                name for name in ("obsjd", "mjd_obs", "obsdate") if name in type_by_column
            ]
            if not time_columns or any(
                type_by_column[name]
                not in (
                    {"double", "float", "real"} if name != "obsdate" else {"char", "string", "date"}
                )
                for name in time_columns
            ):
                raise DiscoveryContractError("most_ipac_fixed_time_type_invalid")
            metadata = {
                "columns": columns,
                "types": types,
                "units": None,
                "null_value": null_value,
                "fixed_width": True,
            }
            cursor += 1
            if cursor < len(all_lines) and all_lines[cursor].lstrip().startswith("|"):
                unit_line = all_lines[cursor]
                if [i for i, char in enumerate(unit_line) if char == "|"] != boundaries:
                    raise DiscoveryContractError("most_ipac_fixed_metadata_boundaries_mismatch")
                metadata["units"] = slices(
                    unit_line, "most_ipac_fixed_unit_row_width_mismatch", delimiter="pipe"
                )
                cursor += 1
            result = []
            data_started = False
            for record in all_lines[cursor:]:
                if not record.strip() or record.lstrip().startswith(("\\", "#")):
                    if data_started and record.lstrip().startswith(("|", "\\")):
                        raise DiscoveryContractError("most_ipac_fixed_metadata_after_data")
                    continue
                if record.lstrip().startswith("|"):
                    raise DiscoveryContractError("most_ipac_fixed_unexpected_pipe_row")
                values = slices(record, "most_ipac_fixed_data_row_width_mismatch")
                if all(value == "" for value in values):
                    raise DiscoveryContractError("most_ipac_fixed_blank_data_record")
                row = {}
                for name, kind, value in zip(columns, types, values, strict=True):
                    if null_value is not None and value == null_value:
                        value = ""
                    if value:
                        try:
                            if kind in {"int", "integer", "long", "short", "byte"}:
                                int(value)
                            elif kind in {"double", "float", "real"}:
                                number = float(value)
                                if not math.isfinite(number):
                                    raise ValueError
                            elif kind == "boolean" and value.casefold() not in {
                                "t",
                                "f",
                                "true",
                                "false",
                                "1",
                                "0",
                            }:
                                raise ValueError
                        except ValueError as error:
                            raise DiscoveryContractError(
                                "most_ipac_fixed_value_type_invalid"
                            ) from error
                    row[name] = value
                result.append(row)
                data_started = True
            return {"rows": result, "metadata": metadata}

        actual_header = next(i for i, candidate in enumerate(lines) if candidate == line)
        if any(
            row.strip() and not row.lstrip().startswith(("|", "#", "\\"))
            for row in lines[actual_header + 1 :]
        ):
            raise DiscoveryContractError("most_ipac_unmarked_fixed_width_rows")
        result = []
        for row_line in pipe_lines[index + 1 :]:
            parts = [part.strip() for part in row_line.strip().strip("|").split("|")]
            lowered = [part.lower() for part in parts]
            if not parts or all(not part for part in parts):
                continue
            if all(re.fullmatch(r"[-+0-9.eE]+", part or "x") for part in parts):
                # Numeric/type rows are not object search records.
                continue
            if lowered and lowered[0] in {"int", "double", "char", "string", "long"}:
                continue
            if len(parts) != len(columns):
                raise DiscoveryContractError("most_ipac_table_row_fields_mismatch")
            result.append(dict(zip(columns, parts, strict=True)))
        return {
            "rows": result,
            "metadata": {
                "columns": columns,
                "types": None,
                "units": None,
                "null_value": null_value,
                "fixed_width": False,
            },
        }
    nonempty = [
        line.strip() for line in lines if line.strip() and not line.lstrip().startswith(("#", "\\"))
    ]
    if not nonempty:
        return None
    header = nonempty[0]
    if "," in header or "\t" in header:
        delimiter = "," if "," in header else "\t"
        rows = list(csv.reader(nonempty, delimiter=delimiter))
        columns = _table_columns(rows[0])
        if not {"field", "ccdid", "qid", "filtercode"}.issubset(columns):
            return None
        if not (set(columns) & {"pid", "filefracday"}):
            return None
        if not (set(columns) & {"obsjd", "mjd_obs", "obsdate"}):
            return None
        result = []
        for row in rows[1:]:
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) != len(columns):
                raise DiscoveryContractError("most_csv_row_fields_mismatch")
            result.append(dict(zip(columns, row, strict=True)))
        return result
    try:
        columns_raw = shlex.split(header)
    except ValueError:
        return None
    columns = _table_columns(columns_raw)
    if not {"field", "ccdid", "qid", "filtercode"}.issubset(columns):
        return None
    if not (set(columns) & {"pid", "filefracday"}):
        return None
    if not (set(columns) & {"obsjd", "mjd_obs", "obsdate"}):
        return None
    result = []
    for line in nonempty[1:]:
        try:
            parts = shlex.split(line)
        except ValueError:
            raise DiscoveryContractError("most_ascii_row_invalid")
        if len(parts) != len(columns):
            raise DiscoveryContractError("most_ascii_row_fields_mismatch")
        result.append(dict(zip(columns, parts, strict=True)))
    return result


def _float(value, name: str) -> float:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError) as error:
        raise DiscoveryContractError(f"most_{name}_invalid") from error
    if not math.isfinite(result):
        raise DiscoveryContractError(f"most_{name}_nonfinite")
    return result


def _int(value, name: str, *, minimum: int = 0) -> int:
    text = str(value).strip()
    try:
        numeric = int(text)
    except (TypeError, ValueError) as error:
        raise DiscoveryContractError(f"most_{name}_invalid") from error
    if numeric < minimum:
        raise DiscoveryContractError(f"most_{name}_out_of_range")
    return numeric


def normalize_most_rows(rows: list[dict]) -> list[dict]:
    normalized = []
    seen = {}
    for raw in rows:
        if not isinstance(raw, dict):
            raise DiscoveryContractError("most_row_invalid")
        item = {_canonical_column(str(k)): v for k, v in raw.items()}
        missing = {"field", "ccdid", "qid", "filtercode"} - set(item)
        if missing or not (set(item) & {"pid", "filefracday"}):
            raise DiscoveryContractError("most_exact_product_identity_missing")
        field = _int(item["field"], "field", minimum=1)
        ccdid = _int(item["ccdid"], "ccdid", minimum=1)
        qid = _int(item["qid"], "qid", minimum=1)
        filtercode = str(item["filtercode"]).strip()
        if filtercode not in {"zg", "zr", "zi"}:
            raise DiscoveryContractError("most_filter_not_public_science_filter")
        if "match" in item and str(item["match"]).strip().casefold() not in {"1", "true", "yes"}:
            continue
        if "obsjd" in item and str(item["obsjd"]).strip():
            jd = _float(item["obsjd"], "obsjd")
            instant = Time(jd, format="jd", scale="utc")
            time_format = "jd_utc"
            time_value = jd
        elif "mjd_obs" in item and str(item["mjd_obs"]).strip():
            mjd = _float(item["mjd_obs"], "mjd_obs")
            instant = Time(mjd, format="mjd", scale="utc")
            time_format = "mjd_utc"
            time_value = mjd
        elif "obsdate" in item and str(item["obsdate"]).strip():
            raw_date = str(item["obsdate"]).strip().replace("Z", "+00:00")
            try:
                parsed = datetime.fromisoformat(raw_date)
            except ValueError as error:
                raise DiscoveryContractError("most_obsdate_invalid") from error
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            instant = Time(parsed.astimezone(UTC), scale="utc")
            time_format = "iso_utc"
            time_value = instant.isot
        else:
            raise DiscoveryContractError("most_time_column_missing")
        timestamp = instant.to_datetime(timezone=UTC)
        pid = _int(item["pid"], "pid", minimum=1) if str(item.get("pid", "")).strip() else None
        fracday = str(item.get("filefracday", "")).strip() or None
        if fracday is not None and (len(fracday) != 14 or not fracday.isdigit()):
            raise DiscoveryContractError("most_filefracday_invalid")
        if pid is None and fracday is None:
            raise DiscoveryContractError("most_exact_product_identity_missing")
        product_key = (
            pid,
            fracday,
            field,
            ccdid,
            qid,
            filtercode,
        )
        row = {
            "pid": pid,
            "filefracday": fracday,
            "field": field,
            "ccdid": ccdid,
            "qid": qid,
            "filtercode": filtercode,
            "time_value": time_value,
            "time_format": time_format,
            "hit_time_utc": timestamp.isoformat().replace("+00:00", "Z"),
            "utc_night": timestamp.date().isoformat(),
            "raw_row": raw,
        }
        prior = seen.get(product_key)
        if prior is not None and prior != row:
            raise DiscoveryContractError("most_conflicting_duplicate_product_identity")
        seen[product_key] = row
        normalized.append(row)
    return sorted(
        seen.values(),
        key=lambda row: (
            row["hit_time_utc"],
            row["field"],
            row["ccdid"],
            row["qid"],
            row["filtercode"],
            row["pid"] or 0,
            row["filefracday"] or "",
        ),
    )


def parse_most_response(body: bytes, *, max_rows: int = 100000) -> dict:
    """Parse a complete MOST table or return one advertised metadata-table URL."""
    if not isinstance(body, bytes) or not body:
        raise DiscoveryContractError("most_empty_response")
    if body.lstrip().lower().startswith((b"<!doctype html", b"<html")):
        html_rows, auxiliary_url = _rows_from_html(body)
        if html_rows is not None:
            if len(html_rows) >= max_rows:
                raise DiscoveryContractError("most_row_limit_or_overflow")
            return {
                "status": "complete_nonempty" if html_rows else "complete_empty",
                "rows": normalize_most_rows(html_rows),
            }
        if auxiliary_url is not None:
            parsed = urlparse(auxiliary_url)
            if (
                parsed.scheme != "https"
                or parsed.hostname != "irsa.ipac.caltech.edu"
                or not parsed.path.casefold().startswith("/workspace/")
                or "most" not in parsed.path.casefold()
            ):
                raise DiscoveryContractError("most_advertised_metadata_table_url_unsafe")
            return {
                "status": "metadata_table_advertised",
                "rows": None,
                "metadata_table_url": auxiliary_url,
            }
        raise DiscoveryContractError("most_html_has_no_complete_metadata_table")
    parsed_table = _parse_ipac_or_ascii(body)
    if parsed_table is None:
        raise DiscoveryContractError("most_response_is_not_a_recognized_complete_table")
    if isinstance(parsed_table, dict):
        rows = parsed_table["rows"]
        column_metadata = parsed_table["metadata"]
    else:
        rows = parsed_table
        column_metadata = None
    if len(rows) >= max_rows:
        raise DiscoveryContractError("most_row_limit_or_overflow")
    normalized = normalize_most_rows(rows)
    return {
        "status": "complete_nonempty" if normalized else "complete_empty",
        "rows": normalized,
        "column_metadata": column_metadata,
    }


def most_params(number: int, block: tuple[datetime, datetime]) -> list[tuple[str, str]]:
    if type(number) is not int or number <= 0:
        raise ValueError("MOST query requires a positive numbered asteroid")
    start, end = block
    fmt = lambda value: value.astimezone(UTC).strftime("%Y %m %d %H:%M:%S")
    return [
        ("catalog", "ztf"),
        ("input_type", "name_input"),
        ("obj_name", str(number)),
        ("obs_begin", fmt(start)),
        ("obs_end", fmt(end)),
        ("ephem_step", "0.01"),
        ("output_mode", "Brief"),
    ]


def ibe_group_params(group: tuple[int, int, int, str, str]) -> list[tuple[str, str]]:
    field, ccdid, qid, filtercode, night = group
    if filtercode not in {"zg", "zr", "zi"}:
        raise ValueError("IBE group filter is unsupported")
    date_value = date.fromisoformat(night)
    start = datetime.combine(date_value, datetime_time.min, UTC)
    end = start + timedelta(days=1)
    start_jd = float(Time(start, scale="utc").jd)
    end_jd = float(Time(end, scale="utc").jd)
    where = (
        f"obsjd>={start_jd:.12f} AND obsjd<{end_jd:.12f} "
        f"AND field={int(field)} AND ccdid={int(ccdid)} AND qid={int(qid)} "
        f"AND filtercode='{filtercode}'"
    )
    return [("WHERE", where), ("COLUMNS", COLUMNS), ("ct", "csv")]


def _most_to_ibe_join(hit: dict, rows_by_pid: dict, rows_by_fracday: dict) -> dict:
    candidates = []
    if hit["pid"] is not None:
        candidates = rows_by_pid.get(
            (hit["pid"], hit["field"], hit["ccdid"], hit["qid"], hit["filtercode"]), []
        )
        if (
            len(candidates) == 1
            and hit["filefracday"] is not None
            and candidates[0]["filefracday"] != hit["filefracday"]
        ):
            raise DiscoveryContractError("most_ibe_pid_filefracday_conflict")
    elif hit["filefracday"] is not None:
        candidates = rows_by_fracday.get(
            (hit["filefracday"], hit["field"], hit["ccdid"], hit["qid"], hit["filtercode"]), []
        )
    if len(candidates) != 1:
        raise DiscoveryContractError("most_hit_does_not_join_uniquely_to_ibe_product_identity")
    return candidates[0]


def _window_key(window: list[dict]) -> tuple:
    return tuple(observation_identity(row) for row in window)


def _skipped_intervening(window: list[dict], all_rows: list[dict]) -> list[dict]:
    ordered = sorted(
        all_rows,
        key=lambda row: (
            float(row["obsjd"]),
            int(row["pid"]),
            row["filefracday"],
        ),
    )
    indexes = {observation_identity(row): index for index, row in enumerate(ordered)}
    selected = [indexes[observation_identity(row)] for row in window]
    skipped = []
    for left, right in itertools.pairwise(selected):
        skipped.extend(
            {
                "identity": list(observation_identity(row)),
                "obsjd": row["obsjd"],
                "pid": row["pid"],
            }
            for row in ordered[left + 1 : right]
        )
    return skipped


def _median_midpoint_tai(window: list[dict]) -> float:
    values = sorted(
        float(Time(float(row["obsjd"]), format="jd", scale="utc").tai.jd)
        + (float(row["exptime"]) / 2.0) / 86400.0
        for row in window
    )
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def _round_robin_object_groups(
    pool_objects: list[dict], grouped_hits: dict[int, dict]
) -> list[dict]:
    ordered_by_object = {}
    for obj in pool_objects:
        number = obj["number"]
        ordered_by_object[number] = sorted(
            grouped_hits.get(number, {}).values(),
            key=lambda item: (
                item["physical_group"][4],
                item["physical_group"][0],
                item["physical_group"][1],
                item["physical_group"][2],
                item["physical_group"][3],
            ),
        )
    result = []
    max_depth = max((len(rows) for rows in ordered_by_object.values()), default=0)
    for depth in range(max_depth):
        for obj in pool_objects:
            rows = ordered_by_object[obj["number"]]
            if depth < len(rows):
                result.append(rows[depth])
    return result


def _corrected_corpus_inputs(
    pool_objects: list[dict], corpus: dict
) -> tuple[list[dict], list[dict]]:
    """Rebuild the deterministic object/block inputs from a sealed offline parse."""
    requests = corpus.get("requests")
    if not isinstance(requests, list) or len(requests) != len(pool_objects) * len(DATE_BLOCKS):
        raise DiscoveryContractError("corrected_most_corpus_request_count_invalid")
    object_by_rank = {rank: item for rank, item in enumerate(pool_objects)}
    block_by_identity = {
        (
            block[0].isoformat().replace("+00:00", "Z"),
            block[1].isoformat().replace("+00:00", "Z"),
        ): (index, block)
        for index, block in enumerate(DATE_BLOCKS)
    }
    block_rows: list[dict] = []
    statuses = []
    for entry in requests:
        object_index = entry["pool_rank"]
        obj = object_by_rank.get(object_index)
        block_identity = tuple(entry["date_block"])
        block_info = block_by_identity.get(block_identity)
        if (
            obj is None
            or obj["number"] != entry["object_number"]
            or block_info is None
            or entry["ordinal"] != len(statuses) + 1
        ):
            raise DiscoveryContractError("corrected_most_corpus_pool_or_order_mismatch")
        expected_object_index = (entry["ordinal"] - 1) // len(DATE_BLOCKS)
        expected_block_index = (entry["ordinal"] - 1) % len(DATE_BLOCKS)
        if object_index != expected_object_index:
            raise DiscoveryContractError("corrected_most_corpus_object_order_mismatch")
        block_index, (start, end) = block_info
        if block_index != expected_block_index:
            raise DiscoveryContractError("corrected_most_corpus_block_order_mismatch")
        status = entry["status"]
        request_parent = {
            "source_corpus_manifest_sha256": corpus["source_corpus_manifest_sha256"],
            "ordinal": entry["ordinal"],
            "request_sha256": entry["request_sha256"],
            "http_status": entry["http_status"],
            "response_sha256": entry["response_sha256"],
            "response_size_bytes": entry["response_size_bytes"],
            "attempt_count": 1,
        }
        if status == "unavailable_ambiguous_400":
            if (
                entry["object_number"] != 2015
                or entry["rows"] is not None
                or entry["http_status"] != 400
            ):
                raise DiscoveryContractError("corrected_most_ambiguous_entry_invalid")
            request_parent["interpretation"] = (
                "frozen_numeric_asteroid_target_ambiguity_unavailable"
            )
            statuses.append(
                {
                    "object_number": obj["number"],
                    "pool_order": object_index,
                    "block_index": block_index,
                    "date_block": list(block_identity),
                    "status": status,
                    "raw_result_count": None,
                    "in_half_open_year_count": None,
                    "request": request_parent,
                }
            )
            continue
        if (
            status not in {"complete_nonempty", "complete_empty"}
            or entry["http_status"] != 200
            or not isinstance(entry["rows"], list)
        ):
            raise DiscoveryContractError("corrected_most_corpus_complete_status_invalid")
        accepted = []
        for hit in entry["rows"]:
            hit_time = datetime.fromisoformat(hit["hit_time_utc"])
            if start <= hit_time < end:
                accepted.append(hit)
        block_rows.extend(
            {
                "object_number": obj["number"],
                "pool_order": object_index,
                "block_index": block_index,
                **hit,
            }
            for hit in accepted
        )
        statuses.append(
            {
                "object_number": obj["number"],
                "pool_order": object_index,
                "block_index": block_index,
                "date_block": list(block_identity),
                "status": status,
                "raw_result_count": len(entry["rows"]),
                "in_half_open_year_count": len(accepted),
                "column_metadata": entry["column_metadata"],
                "request": request_parent,
            }
        )
    return block_rows, statuses


def run_object_discovery(
    root: Path,
    config: BenchmarkConfig,
    pool_freeze_path: Path,
    pool_commitment_path: Path,
    *,
    execution_binding_path: Path | None = None,
    execution_binding_commitment_path: Path | None = None,
    most_corpus_path: Path | None = None,
    corpus_execution_binding_path: Path | None = None,
    corpus_execution_attestation_path: Path | None = None,
    ibe_corpus_commitment_path: Path | None = None,
    ibe_corpus_attestation_path: Path | None = None,
    offline_ibe_reparse: bool = False,
    output_path: Path | None = None,
    transport=None,
) -> dict:
    """Complete bounded MOST/IBE discovery and persist the ordered proposal inventory.

    A supplied corrected MOST corpus is an offline source parent. In that mode
    no MOST request is issued; only the already-authorized IBE stage runs.
    """
    root = root.resolve()
    if config.curation_mode != "object_aware_v1":
        raise DiscoveryContractError("discovery_requires_object_aware_config")
    for source_path in (pool_freeze_path, pool_commitment_path):
        source_path = source_path.resolve(strict=True)
        source_path.relative_to(root)
    freeze_path = pool_freeze_path.resolve(strict=True)
    freeze = validate_record(json.loads(freeze_path.read_text("utf-8")), "object_pool_freeze")
    commitment_path = pool_commitment_path.resolve(strict=True)
    commitment = validate_record(
        json.loads(commitment_path.read_text("utf-8")), "phase03_commitment"
    )
    freeze_digest = sha256_file(freeze_path)[0]
    if (
        not freeze["minimums_met"]
        or freeze["status"] != "success"
        or commitment["freeze_kind"] != "object_pool_freeze"
        or commitment["freeze_sha256"] != freeze_digest
        or commitment["plan_sha256"] != config.raw["plan"]["sha256"]
        or commitment["code_head"] != freeze["code_head"]
    ):
        raise DiscoveryContractError("pushed_pool_freeze_commitment_mismatch")
    pool_artifact = {
        "path": freeze_path.relative_to(root).as_posix(),
        "sha256": freeze_digest,
        "size_bytes": freeze_path.stat().st_size,
        "kind": "object_pool_freeze",
        "media_type": "application/json",
    }
    commitment_artifact = {
        "path": commitment_path.relative_to(root).as_posix(),
        "sha256": sha256_file(commitment_path)[0],
        "size_bytes": commitment_path.stat().st_size,
        "kind": "phase03_commitment",
        "media_type": "application/json",
    }
    pool_record_path = root / freeze["pool_record"]["path"]
    if sha256_file(pool_record_path) != (
        freeze["pool_record"]["sha256"],
        freeze["pool_record"]["size_bytes"],
    ):
        raise DiscoveryContractError("object_pool_record_integrity_mismatch")
    pool = validate_record(json.loads(pool_record_path.read_text("utf-8")), "benchmark_object_pool")
    excluded_exposures, exclusion_artifact = load_exposure_exclusions(root, config)
    if (
        freeze["exposure_exclusion_list"] != exclusion_artifact
        or pool["exposure_exclusion_list"] != exclusion_artifact
        or freeze["exposure_exclusion_identity_count"] != len(excluded_exposures)
        or freeze["exposure_exclusion_identity_set_sha256"]
        != config.raw["exposure_exclusions"]["identity_set_sha256"]
    ):
        raise DiscoveryContractError("pool_freeze_exposure_exclusion_parent_mismatch")
    from indoria.experiments.provenance import source_identity

    source = source_identity(root)
    old_execution_binding = None
    old_execution_attestation = None
    if execution_binding_path is None or execution_binding_commitment_path is None:
        if source["git_dirty"] is not False or source["git_head"] != freeze["code_head"]:
            raise DiscoveryContractError("object_discovery_requires_pool_freeze_code_revision")
    else:
        binding_path = execution_binding_path.resolve(strict=True)
        binding_path.relative_to(root)
        binding = validate_record(
            json.loads(binding_path.read_text("utf-8")), "freeze_a_execution_binding"
        )
        binding_commit_path = execution_binding_commitment_path.resolve(strict=True)
        binding_commit_path.relative_to(root)
        binding_commit = validate_record(
            json.loads(binding_commit_path.read_text("utf-8")), "freeze_a_execution_attestation"
        )
        proof_path = root / binding["equivalence_proof_artifact"]["path"]
        if (
            source["git_dirty"] is not False
            or (most_corpus_path is None and source["git_head"] != binding["authorized_code_head"])
            or binding["predecessor_freeze_sha256"] != sha256_file(freeze_path)[0]
            or binding["predecessor_pool_sha256"] != freeze["pool_record_sha256"]
            or binding["predecessor_commitment_sha256"] != sha256_file(commitment_path)[0]
            or binding["original_config_sha256"] != config.sha256
            or binding["original_plan_sha256"] != config.raw["plan"]["sha256"]
            or sha256_file(proof_path)[0] != binding["equivalence_proof_sha256"]
            or binding_commit["binding_sha256"] != sha256_file(binding_path)[0]
            or binding_commit["binding_path"] != binding_path.relative_to(root).as_posix()
            or binding_commit["code_head"] != binding["authorized_code_head"]
            or binding_commit["plan_sha256"] != binding["amended_plan_sha256"]
        ):
            raise DiscoveryContractError("freeze_a_execution_binding_verification_failed")
        old_execution_binding = binding
        old_execution_attestation = binding_commit
    source_corpus_artifact = None
    corpus_binding_artifact = None
    corpus_attestation_artifact = None
    ibe_source_corpus_artifact = None
    ibe_source_corpus_attestation_artifact = None
    corrected_corpus = None
    if most_corpus_path is not None:
        if (
            corpus_execution_binding_path is None
            or corpus_execution_attestation_path is None
            or old_execution_binding is None
            or old_execution_attestation is None
        ):
            raise DiscoveryContractError("most_corpus_requires_successor_and_predecessor_bindings")
        from indoria.benchmark.corpus_binding import verify_most_corpus_binding

        most_corpus_path = most_corpus_path.resolve(strict=True)
        most_corpus_path.relative_to(root)
        corpus_binding_path = corpus_execution_binding_path.resolve(strict=True)
        corpus_attestation_path = corpus_execution_attestation_path.resolve(strict=True)
        corpus_binding, _corpus_attestation, corrected_corpus = verify_most_corpus_binding(
            root,
            corpus_binding_path,
            corpus_attestation_path,
            config_sha256=config.sha256,
            code_head=source["git_head"],
            allow_descendant_code=offline_ibe_reparse,
        )
        if (
            corpus_binding["predecessor_freeze_sha256"] != freeze_digest
            or corpus_binding["predecessor_pool_sha256"] != freeze["pool_record_sha256"]
            or corpus_binding["predecessor_freeze_a_binding_sha256"]
            != sha256_file(execution_binding_path.resolve(strict=True))[0]
            or corpus_binding["predecessor_freeze_a_attestation_sha256"]
            != sha256_file(execution_binding_commitment_path.resolve(strict=True))[0]
            or corpus_binding["source_corpus_commitment_sha256"]
            != corrected_corpus["source_corpus_file_sha256"]
            or corpus_binding["source_corpus_manifest_sha256"]
            != corrected_corpus["source_corpus_manifest_sha256"]
            or sha256_file(most_corpus_path)[0]
            != corpus_binding["corrected_discovery_artifact"]["sha256"]
        ):
            raise DiscoveryContractError("most_corpus_successor_lineage_mismatch")
        source_corpus_artifact = {
            "path": most_corpus_path.relative_to(root).as_posix(),
            "sha256": sha256_file(most_corpus_path)[0],
            "size_bytes": most_corpus_path.stat().st_size,
            "kind": "phase03_corrected_most_discovery",
            "media_type": "application/json",
        }
        corpus_binding_artifact = {
            "path": corpus_binding_path.relative_to(root).as_posix(),
            "sha256": sha256_file(corpus_binding_path)[0],
            "size_bytes": corpus_binding_path.stat().st_size,
            "kind": "most_corpus_execution_binding",
            "media_type": "application/json",
        }
        corpus_attestation_artifact = {
            "path": corpus_attestation_path.relative_to(root).as_posix(),
            "sha256": sha256_file(corpus_attestation_path)[0],
            "size_bytes": corpus_attestation_path.stat().st_size,
            "kind": "most_corpus_execution_attestation",
            "media_type": "application/json",
        }
    ibe_response_corpus = None
    if offline_ibe_reparse:
        if (
            corrected_corpus is None
            or ibe_corpus_commitment_path is None
            or ibe_corpus_attestation_path is None
            or output_path is None
        ):
            raise DiscoveryContractError("offline_ibe_reparse_inputs_incomplete")
        from indoria.benchmark.ibe_corpus import verify_ibe_response_corpus

        ibe_corpus_commitment_path = ibe_corpus_commitment_path.resolve(strict=True)
        ibe_corpus_attestation_path = ibe_corpus_attestation_path.resolve(strict=True)
        ibe_corpus_commitment_path.relative_to(root)
        ibe_corpus_attestation_path.relative_to(root)
        ibe_response_corpus, _ibe_attestation = verify_ibe_response_corpus(
            root,
            ibe_corpus_commitment_path,
            ibe_corpus_attestation_path,
            budget_state=json.loads(
                (root / "data/derived/phase03-object-aware-v1/campaign-budget.json").read_text(
                    "utf-8"
                )
            ),
        )
        ibe_source_corpus_artifact = {
            "path": ibe_corpus_commitment_path.relative_to(root).as_posix(),
            "sha256": sha256_file(ibe_corpus_commitment_path)[0],
            "size_bytes": ibe_corpus_commitment_path.stat().st_size,
            "kind": "phase03_ibe_response_corpus_commitment",
            "media_type": "application/json",
        }
        ibe_source_corpus_attestation_artifact = {
            "path": ibe_corpus_attestation_path.relative_to(root).as_posix(),
            "sha256": sha256_file(ibe_corpus_attestation_path)[0],
            "size_bytes": ibe_corpus_attestation_path.stat().st_size,
            "kind": "phase03_source_corpus_push_attestation",
            "media_type": "application/json",
        }
    elif ibe_corpus_commitment_path is not None or ibe_corpus_attestation_path is not None:
        raise DiscoveryContractError("ibe_corpus_requires_offline_reparse_mode")
    budget = CampaignBudget(root, config)
    client = DiscoveryClient(
        root,
        config,
        transport=transport,
        budget=budget,
        allow_network=not offline_ibe_reparse,
    )
    block_rows: list[dict] = []
    object_block_statuses = []
    service_contract_blocker = None
    if corrected_corpus is not None:
        block_rows, object_block_statuses = _corrected_corpus_inputs(
            pool["objects"], corrected_corpus
        )
    try:
        # Object-major, hash-pool order; each object searches the two fixed blocks.
        for object_index, obj in () if corrected_corpus is not None else enumerate(pool["objects"]):
            for block_index, block in enumerate(DATE_BLOCKS):
                if service_contract_blocker is not None:
                    object_block_statuses.append(
                        {
                            "object_number": obj["number"],
                            "pool_order": object_index,
                            "block_index": block_index,
                            "date_block": [
                                block[0].isoformat().replace("+00:00", "Z"),
                                block[1].isoformat().replace("+00:00", "Z"),
                            ],
                            "status": "not_requested_after_service_contract_blocker",
                        }
                    )
                    continue
                params = most_params(obj["number"], block)
                request_before = len(client.evidence)
                try:
                    response_path, evidence = client.get(MOST_URL, params)
                    body = response_path.read_bytes()
                    parsed = parse_most_response(
                        body, max_rows=config.raw["discovery"]["max_rows_per_response"]
                    )
                    if parsed["status"] == "metadata_table_advertised":
                        table_path, table_evidence = client.get_most_auxiliary(
                            parsed["metadata_table_url"]
                        )
                        table_parsed = parse_most_response(
                            table_path.read_bytes(),
                            max_rows=config.raw["discovery"]["max_rows_per_response"],
                        )
                        if table_parsed["status"] == "metadata_table_advertised":
                            raise DiscoveryContractError("most_nested_metadata_table_link")
                        parsed = table_parsed
                        evidence = {"most_search": evidence, "metadata_table": table_evidence}
                    start, end = block
                    accepted = []
                    for hit in parsed["rows"]:
                        hit_time = datetime.fromisoformat(hit["hit_time_utc"])
                        # MOST's inclusive block boundary is locally normalized to the frozen half-open year.
                        if start <= hit_time < end:
                            accepted.append(hit)
                    block_rows.extend(
                        {
                            "object_number": obj["number"],
                            "pool_order": object_index,
                            "block_index": block_index,
                            **hit,
                        }
                        for hit in accepted
                    )
                    object_block_statuses.append(
                        {
                            "object_number": obj["number"],
                            "pool_order": object_index,
                            "block_index": block_index,
                            "date_block": [
                                start.isoformat().replace("+00:00", "Z"),
                                end.isoformat().replace("+00:00", "Z"),
                            ],
                            "status": parsed["status"],
                            "raw_result_count": len(parsed["rows"]),
                            "in_half_open_year_count": len(accepted),
                            "column_metadata": parsed.get("column_metadata"),
                            "request": evidence,
                        }
                    )
                except Exception as error:  # noqa: BLE001 - preserve every bounded source failure in inventory.
                    request_evidence = client.evidence[request_before:]
                    object_block_statuses.append(
                        {
                            "object_number": obj["number"],
                            "pool_order": object_index,
                            "block_index": block_index,
                            "date_block": [
                                block[0].isoformat().replace("+00:00", "Z"),
                                block[1].isoformat().replace("+00:00", "Z"),
                            ],
                            "status": "failed",
                            "failure": {"type": type(error).__name__, "reason": str(error)[:400]},
                            "request_evidence": request_evidence,
                        }
                    )
                    if isinstance(error, DiscoveryContractError) or (
                        isinstance(error, DiscoveryRequestError)
                        and "html_or_empty_response" in str(error)
                    ):
                        service_contract_blocker = str(error)[:400]
                    if budget.active_remaining <= 0 or budget.bytes_remaining <= 0:
                        break
            if budget.active_remaining <= 0 or budget.bytes_remaining <= 0:
                break
        # Deduplicate exact MOST hits by object and public product identity; a
        # repeated boundary record from the two inclusive date blocks is one hit.
        dedup_hits = {}
        for hit in block_rows:
            key = (
                hit["object_number"],
                hit["pid"],
                hit["filefracday"],
                hit["field"],
                hit["ccdid"],
                hit["qid"],
                hit["filtercode"],
                hit["hit_time_utc"],
            )
            dedup_hits[key] = hit
        grouped_hits: dict[int, dict] = defaultdict(dict)
        for hit in dedup_hits.values():
            physical_group = (
                hit["field"],
                hit["ccdid"],
                hit["qid"],
                hit["filtercode"],
                hit["utc_night"],
            )
            grouped_hits[hit["object_number"]].setdefault(
                physical_group,
                {
                    "object_number": hit["object_number"],
                    "physical_group": physical_group,
                    "hits": [],
                },
            )["hits"].append(hit)
        round_robin_groups = _round_robin_object_groups(pool["objects"], grouped_hits)
        unique_physical_groups = []
        group_parents: dict[tuple, list[dict]] = defaultdict(list)
        for queue_index, item in enumerate(round_robin_groups):
            group = item["physical_group"]
            group_parents[group].append(item)
            if group not in unique_physical_groups:
                unique_physical_groups.append(group)
        group_order = {group: index for index, group in enumerate(unique_physical_groups)}
        max_groups = int(config.raw["selection"]["max_group_queries"])
        queried_groups = unique_physical_groups[:max_groups]
        sealed_ibe_requests = {}
        if offline_ibe_reparse:
            sealed_ibe_requests = {
                item["request_key"]: item for item in ibe_response_corpus["requests"]
            }
            expected_keys = set()
            for group in queried_groups:
                params = ibe_group_params(group)
                expected_keys.add(
                    hashlib.sha256(
                        json.dumps(
                            [IBE_SEARCH_URL, params],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest()
                )
            if expected_keys != set(sealed_ibe_requests):
                raise DiscoveryContractError("ibe_corpus_query_domain_mismatch")
        group_records = []
        object_group_windows: dict[tuple, dict] = {}
        all_rows = []
        for group_index, group in enumerate(queried_groups):
            if service_contract_blocker is not None:
                group_records.append(
                    {
                        "group": list(group),
                        "queue_index": group_order[group],
                        "object_numbers": sorted(
                            (item["object_number"] for item in group_parents[group]),
                            key=lambda number: next(
                                obj["hash_rank"]
                                for obj in pool["objects"]
                                if obj["number"] == number
                            ),
                        ),
                        "status": "not_queried_after_service_contract_blocker",
                        "hit_count": sum(len(item["hits"]) for item in group_parents[group]),
                    }
                )
                continue
            request_before = len(client.evidence)
            group_row = {
                "group": list(group),
                "queue_index": group_order[group],
                "object_numbers": sorted(
                    (item["object_number"] for item in group_parents[group]),
                    key=lambda number: next(
                        obj["hash_rank"] for obj in pool["objects"] if obj["number"] == number
                    ),
                ),
                "status": "pending",
                "hit_count": sum(len(item["hits"]) for item in group_parents[group]),
            }
            try:
                params = ibe_group_params(group)
                response_path, evidence = client.get(IBE_SEARCH_URL, params)
                if offline_ibe_reparse:
                    sealed_request = sealed_ibe_requests.get(evidence["request_key"])
                    if (
                        sealed_request is None
                        or evidence.get("cache_hit") is not True
                        or evidence.get("response_status") != sealed_request["response_status"]
                        or evidence.get("response_sha256") != sealed_request["response_sha256"]
                        or evidence.get("response_size_bytes")
                        != sealed_request["response_size_bytes"]
                        or evidence.get("request_url") != sealed_request["request_url"]
                        or evidence.get("request_params") != sealed_request["request_params"]
                    ):
                        raise DiscoveryContractError("ibe_corpus_cached_response_mismatch")
                body = response_path.read_bytes()
                exposures = parse_csv(body)
                if len(exposures) >= config.raw["discovery"]["max_rows_per_response"]:
                    raise DiscoveryContractError("ibe_group_row_limit_or_overflow")
                rows = [exposure.row for exposure in exposures]
                for row in rows:
                    row_group = (
                        int(row["field"]),
                        int(row["ccdid"]),
                        int(row["qid"]),
                        row["filtercode"],
                        Time(float(row["obsjd"]), format="jd", scale="utc")
                        .to_datetime(timezone=UTC)
                        .date()
                        .isoformat(),
                    )
                    if row_group != group:
                        raise DiscoveryContractError("ibe_group_response_contains_out_of_group_row")
                query_artifact = artifact_record(
                    response_path,
                    root,
                    kind="metadata_csv",
                    media_type="text/csv",
                    source_service="irsa_ztf",
                    request_url=IBE_SEARCH_URL,
                    request_params=dict(params),
                    retrieved_at_utc=evidence["retrieved_at_utc"],
                    request_evidence=_ibe_archive_request_evidence(evidence, params),
                )
                all_rows.extend(rows)
                rows_by_pid: dict[tuple, list] = defaultdict(list)
                rows_by_fracday: dict[tuple, list] = defaultdict(list)
                for row in rows:
                    rows_by_pid[
                        (
                            int(row["pid"]),
                            int(row["field"]),
                            int(row["ccdid"]),
                            int(row["qid"]),
                            row["filtercode"],
                        )
                    ].append(row)
                    rows_by_fracday[
                        (
                            row["filefracday"],
                            int(row["field"]),
                            int(row["ccdid"]),
                            int(row["qid"]),
                            row["filtercode"],
                        )
                    ].append(row)
                best_by_object = {}
                for parent in group_parents[group]:
                    matched_hits = []
                    join_failures = []
                    for hit in parent["hits"]:
                        try:
                            ibe_row = _most_to_ibe_join(hit, rows_by_pid, rows_by_fracday)
                            matched_hits.append(
                                {
                                    "hit": hit,
                                    "product_identity": list(observation_identity(ibe_row)),
                                }
                            )
                        except DiscoveryContractError as error:
                            join_failures.append({"hit": hit, "reason": str(error)})
                    parent["matched_hits"] = matched_hits
                    parent["join_failures"] = join_failures
                    if matched_hits:
                        best_by_object[parent["object_number"]] = {
                            "hit_times_tai": [
                                float(Time(item["hit"]["hit_time_utc"], scale="utc").tai.jd)
                                for item in matched_hits
                            ],
                            "best": None,
                        }
                # One streaming pass ranks every accepted cadence window for
                # every object sharing this physical group. It retains only
                # the winning window, avoiding an unbounded candidate list.
                group_window_count = 0
                if best_by_object:
                    for accepted_order, window in enumerate(iter_ordered_windows(rows)):
                        group_window_count += 1
                        if group_window_count % 1000 == 0:
                            budget.ensure_active()
                        center = _median_midpoint_tai(window)
                        product_tuple = [list(observation_identity(row)) for row in window]
                        tie_tuple = tuple(
                            tuple(str(value) for value in row) for row in product_tuple
                        )
                        start_utc = (
                            Time(float(window[0]["obsjd"]), format="jd", scale="utc")
                            .to_datetime(timezone=UTC)
                            .isoformat()
                            .replace("+00:00", "Z")
                        )
                        for proposal_state in best_by_object.values():
                            distance = min(
                                abs(center - hit_time) * 1440.0
                                for hit_time in proposal_state["hit_times_tai"]
                            )
                            rank = (distance, accepted_order, tie_tuple)
                            current = proposal_state["best"]
                            if current is None or rank < current["rank"]:
                                proposal_state["best"] = {
                                    "rank": rank,
                                    "window": window,
                                    "accepted_order": accepted_order,
                                    "distance_minutes": distance,
                                    "product_tuple": product_tuple,
                                    "window_start_utc": start_utc,
                                }
                for parent in group_parents[group]:
                    matched_hits = parent.get("matched_hits", [])
                    join_failures = parent.get("join_failures", [])
                    state = best_by_object.get(parent["object_number"])
                    best = state["best"] if state is not None else None
                    record = {
                        "object_number": parent["object_number"],
                        "pool_hash_rank": next(
                            obj["hash_rank"]
                            for obj in pool["objects"]
                            if obj["number"] == parent["object_number"]
                        ),
                        "physical_group": list(group),
                        "queue_index": group_order[group],
                        "most_hits": parent["hits"],
                        "most_ibe_joined_hits": matched_hits,
                        "join_failures": join_failures,
                        "cadence_window_count": group_window_count,
                        "status": "proposal"
                        if best is not None
                        else ("no_cadence_window" if matched_hits else "no_exact_ibe_join"),
                    }
                    if best is not None:
                        product_tuple = best["product_tuple"]
                        previous_exposure_overlaps = [
                            identity
                            for identity in best["product_tuple"]
                            if tuple(identity) in excluded_exposures
                        ]
                        win_id = hashlib.sha256(
                            json.dumps(
                                product_tuple, sort_keys=True, separators=(",", ":")
                            ).encode()
                        ).hexdigest()[:24]
                        record.update(
                            {
                                "window_id": win_id,
                                "product_tuple": product_tuple,
                                "window_start_utc": best["window_start_utc"],
                                "ordered_rows": best["window"],
                                "ordering_distance_minutes": best["distance_minutes"],
                                "selected_accepted_order": best["accepted_order"],
                                "skipped_intervening": _skipped_intervening(best["window"], rows),
                                "metadata_artifact": {
                                    "path": query_artifact["relative_path"],
                                    "sha256": query_artifact["sha256"],
                                    "size_bytes": query_artifact["size_bytes"],
                                    "kind": "metadata_csv",
                                    "media_type": "text/csv",
                                },
                                "previous_exposure_overlaps": previous_exposure_overlaps,
                            }
                        )
                        if previous_exposure_overlaps:
                            record["status"] = "excluded_previous_exposure_identity"
                    object_group_windows[(parent["object_number"], group, "status")] = record
                group_row.update(
                    {
                        "status": "complete",
                        "ibe_request": evidence,
                        "metadata_artifact": {
                            "path": query_artifact["relative_path"],
                            "sha256": query_artifact["sha256"],
                            "size_bytes": query_artifact["size_bytes"],
                            "kind": "metadata_csv",
                            "media_type": "text/csv",
                        },
                        "metadata_record": query_artifact,
                        "row_count": len(rows),
                        "row_identities": [list(observation_identity(row)) for row in rows],
                    }
                )
            except Exception as error:  # noqa: BLE001 - preserve a failed exact group and stop source-contract drift.
                group_row.update(
                    {
                        "status": "failed",
                        "failure": {"type": type(error).__name__, "reason": str(error)[:400]},
                        "request_evidence": client.evidence[request_before:],
                    }
                )
                for parent in group_parents[group]:
                    object_group_windows[(parent["object_number"], group, "status")] = {
                        "object_number": parent["object_number"],
                        "physical_group": list(group),
                        "queue_index": group_order[group],
                        "status": "ibe_group_failed",
                        "failure": {"type": type(error).__name__, "reason": str(error)[:400]},
                    }
                if isinstance(error, DiscoveryContractError):
                    service_contract_blocker = str(error)[:400]
            group_records.append(group_row)
            if budget.active_remaining <= 0 or budget.bytes_remaining <= 0:
                break
        recorded_groups = {tuple(item["group"]) for item in group_records}
        for group in unique_physical_groups:
            if group in recorded_groups:
                continue
            group_records.append(
                {
                    "group": list(group),
                    "queue_index": group_order[group],
                    "object_numbers": [item["object_number"] for item in group_parents[group]],
                    "status": "not_queried_group_cap_or_deadline",
                    "hit_count": sum(len(item["hits"]) for item in group_parents[group]),
                }
            )
        proposal_queue = []
        for group in unique_physical_groups:
            for parent in sorted(
                group_parents[group],
                key=lambda item: next(
                    obj["hash_rank"]
                    for obj in pool["objects"]
                    if obj["number"] == item["object_number"]
                ),
            ):
                proposal = object_group_windows.get((parent["object_number"], group, "status"))
                if proposal is None:
                    proposal = {
                        "object_number": parent["object_number"],
                        "physical_group": list(group),
                        "queue_index": group_order[group],
                        "status": "not_processed_due_to_group_cap",
                    }
                proposal_queue.append(proposal)
        selected_proposals = []
        for index, proposal in enumerate(proposal_queue):
            item = dict(proposal)
            item["proposal_index"] = index
            if (
                len(selected_proposals)
                < int(config.raw["discovery"]["max_object_window_proposals"])
                and item["status"] == "proposal"
            ):
                item["proposal_status"] = "selected_for_horizons_screen"
                selected_proposals.append(item)
            elif item["status"] == "proposal":
                item["proposal_status"] = "not_examined_proposal_cap"
            else:
                item["proposal_status"] = item["status"]
            proposal_queue[index] = item
        scheduled_most_complete = len(object_block_statuses) == len(pool["objects"]) * 2 and all(
            item["status"] in {"complete_empty", "complete_nonempty", "unavailable_ambiguous_400"}
            for item in object_block_statuses
        )
        scheduled_groups = min(len(unique_physical_groups), max_groups)
        scheduled_groups_complete = len(group_records) >= scheduled_groups and all(
            item["status"] == "complete" for item in group_records[:scheduled_groups]
        )
        inventory_complete = (
            scheduled_most_complete
            and scheduled_groups_complete
            and service_contract_blocker is None
        )
        stop_reason = (
            None
            if inventory_complete
            else (service_contract_blocker or "object_aware_discovery_budget_or_service_incomplete")
        )
        record = seal_record(
            {
                "schema_name": "benchmark_discovery",
                "schema_version": 3
                if offline_ibe_reparse
                else (2 if corrected_corpus is not None else 1),
                "campaign_id": "phase03-object-aware-v1",
                "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "plan_sha256": config.raw["plan"]["sha256"],
                "status": "success" if inventory_complete else "incomplete",
                "pool_freeze": pool_artifact,
                "pool_commitment": commitment_artifact,
                **(
                    {
                        "most_source_corpus": source_corpus_artifact,
                        "execution_binding": corpus_binding_artifact,
                        "execution_attestation": corpus_attestation_artifact,
                    }
                    if corrected_corpus is not None
                    else {}
                ),
                **(
                    {
                        "ibe_source_corpus": ibe_source_corpus_artifact,
                        "ibe_source_corpus_attestation": ibe_source_corpus_attestation_artifact,
                    }
                    if offline_ibe_reparse
                    else {}
                ),
                "exposure_exclusion_list": exclusion_artifact,
                "exposure_exclusion_identity_count": len(excluded_exposures),
                "exposure_exclusion_identity_set_sha256": config.raw["exposure_exclusions"][
                    "identity_set_sha256"
                ],
                "code_head": source["git_head"],
                "config_sha256": config.sha256,
                "source_documentation": [
                    {
                        "service": "JPL SBDB Query API",
                        "url": "https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html",
                    },
                    {
                        "service": "IRSA MOST Program Interface",
                        "url": "https://irsa.ipac.caltech.edu/applications/MOST/MOSTProgramInterface.html",
                    },
                    {
                        "service": "IRSA MOST tutorial",
                        "url": "https://caltech-ipac.github.io/irsa-tutorials/most-queries/",
                    },
                    {
                        "service": "IRSA IBE search",
                        "url": "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci",
                    },
                ],
                "population": {
                    "pool_object_count": len(pool["objects"]),
                    "objects_with_any_most_hit": len(
                        {row["object_number"] for row in dedup_hits.values()}
                    ),
                    "most_hit_count": len(dedup_hits),
                    "object_block_statuses": object_block_statuses,
                    "group_proposal_count": len(unique_physical_groups),
                    "group_queries_completed": sum(
                        item["status"] == "complete" for item in group_records
                    ),
                    "object_window_proposal_count": len(
                        [item for item in proposal_queue if item["status"] == "proposal"]
                    ),
                    "horizon_screen_limit": config.raw["discovery"]["max_object_window_proposals"],
                },
                "requests": [*client.evidence],
                "groups": group_records,
                "proposals": proposal_queue,
                "resources": {
                    "logical_requests": dict(budget.state["logical_requests"]),
                    "attempts_charged": budget.state["attempts_charged"],
                    "source_response_bytes": budget.state["response_bytes_charged"],
                    "combined_active_seconds_so_far": budget.state["active_seconds_charged"]
                    + (system_time.monotonic() - budget.run_started),
                    "unique_physical_groups_considered": len(unique_physical_groups),
                    "unique_groups_queried": sum(
                        "ibe_request" in item or "request_evidence" in item
                        for item in group_records
                    ),
                    "object_window_proposals_screenable": len(selected_proposals),
                },
                "inventory_complete": inventory_complete,
                "stop_reason": stop_reason,
            }
        )
        validate_record(record, "benchmark_discovery")
        queried_group_count = sum(
            "ibe_request" in item or "request_evidence" in item for item in group_records
        )
        directory = root / "data/derived/phase03-object-aware-v1/discovery"
        directory.mkdir(parents=True, exist_ok=True)
        if output_path is None:
            output_path = directory / (
                "benchmark-discovery-corrected.json"
                if corrected_corpus is not None
                else "benchmark-discovery.json"
            )
        else:
            output_path = output_path.resolve()
            output_path.relative_to(root)
        if output_path.exists():
            raise DiscoveryContractError("object_discovery_record_already_exists")
        atomic_json(output_path, record)
        return {
            "discovery": {
                "path": output_path.relative_to(root).as_posix(),
                "sha256": sha256_file(output_path)[0],
                "size_bytes": output_path.stat().st_size,
            },
            "status": record["status"],
            "inventory_complete": inventory_complete,
            "most_requests": budget.state["logical_requests"]["most"],
            "ibe_requests": budget.state["logical_requests"]["ibe"],
            "groups_queried": queried_group_count,
            "object_window_proposals": len(selected_proposals),
            "source_response_bytes": budget.state["response_bytes_charged"],
            "stop_reason": stop_reason,
        }
    finally:
        client.close()
        budget.close()
