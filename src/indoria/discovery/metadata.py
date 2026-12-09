"""Frozen IRSA ZTF metadata retrieval, canonicalisation and exposure-exclusion provenance.

Endpoint: IRSA TAP ``sync`` (ADQL) on table ``ztf.ztf_current_meta_sci``. Only exposure metadata is
requested: no pixels, catalogs, truth or candidate information. Every non-empty raw response is persisted
under its SHA-256 BEFORE it is parsed; the canonical candidate-window pool and the final selection manifest
are hashed.

Completeness certification (revision 9). Each chunk is requested as VOTable with an explicit ``MAXREC``. A
response contributes to the pool only if ``certify_votable`` accepts it: well-formed XML; exactly one
``RESOURCE type="results"`` holding exactly one ``TABLE``; exactly one ``INFO name="QUERY_STATUS"`` in the whole
document, a direct child of that resource, with value ``OK``; exactly the requested columns; ``TABLEDATA``
serialisation; every row with one cell per column; fewer rows than ``MAXREC``. ``OVERFLOW`` (the TAP truncation
signal), ``ERROR``, a missing, repeated or other status, truncated or non-VOTable bodies are never used. IRSA
behaviour observed on the development domain: a complete result carries one ``OK``; a result truncated by
``MAXREC`` carries ``OVERFLOW``.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from astropy.time import Time

from indoria.discovery.selection import require_domain

TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
TABLE = "ztf.ztf_current_meta_sci"
COLUMNS = ("pid", "expid", "field", "ccdid", "qid", "filtercode", "imgtypecode", "infobits", "seeing", "maglimit",
           "obsjd", "obsdate", "ra", "dec", "filefracday")
CENTRAL_CCDS = (6, 7, 10, 11)  # central CCDs, one quadrant (qid = 1): windows are per CCD-quadrant
CHUNK_DAYS = 30
RESPONSE_FORMAT = "votable"
MAXREC = 200_000  # per chunk; about ten times the largest chunk observed on the development domain
CERTIFICATION_ID = "indoria-tap-votable-completeness-v1"
DEC_BAND = (-39.0, 39.0)  # conservative |ecliptic latitude| <= 15 deg pre-filter; exact cut applied after retrieval
NUMERIC = {"pid": int, "expid": int, "field": int, "ccdid": int, "qid": int, "infobits": int,
           "seeing": float, "maglimit": float, "obsjd": float, "ra": float, "dec": float}


def build_adql(rule, jd_start: float, jd_end: float) -> str:
    ccds = ",".join(str(c) for c in CENTRAL_CCDS)
    return (
        f"SELECT {','.join(COLUMNS)} FROM {TABLE} WHERE filtercode='{rule.filtercode}' AND imgtypecode='o' "
        f"AND infobits=0 AND ccdid IN ({ccds}) AND qid=1 AND seeing BETWEEN {rule.seeing_arcsec_min} AND {rule.seeing_arcsec_max} "
        f"AND maglimit>={rule.maglimit_min} AND dec BETWEEN {DEC_BAND[0]} AND {DEC_BAND[1]} "
        f"AND obsjd>={jd_start:.6f} AND obsjd<{jd_end:.6f} ORDER BY obsjd, pid"
    )


def query_params(adql: str) -> list[tuple[str, str]]:
    return [("REQUEST", "doQuery"), ("LANG", "ADQL"), ("FORMAT", RESPONSE_FORMAT), ("MAXREC", str(MAXREC)), ("QUERY", adql)]


def jd_chunks(rule) -> list[tuple[float, float]]:
    require_domain(rule)
    start = Time(rule.date_start_utc + "T00:00:00", scale="utc").jd
    end = Time(rule.date_end_utc + "T00:00:00", scale="utc").jd + 1.0
    chunks, cur = [], start
    while cur < end:
        nxt = min(cur + CHUNK_DAYS, end)
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


@dataclass
class ParseResult:
    rows: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)  # malformed rows, with reasons
    duplicates: list[dict] = field(default_factory=list)  # dropped duplicates, with the kept pid


class UncertifiedResponse(ValueError):
    """A TAP response that is not positively certified complete. ``reason`` is a stable code; ``retryable`` is False
    for a truncated (``OVERFLOW``) result, which the same request would truncate again."""

    def __init__(self, reason: str, detail: str = "", *, retryable: bool = True):
        super().__init__(f"{reason}: {detail}"[:300] if detail else reason)
        self.reason, self.retryable = reason, retryable


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def certify_votable(body: bytes, *, maxrec: int = MAXREC) -> list[dict]:
    """Pure. The rows (column -> text) of a TAP VOTable result that is positively certified complete, else raise."""
    if not body or not body.strip():
        raise UncertifiedResponse("empty_response")
    if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
        raise UncertifiedResponse("forbidden_xml_declaration")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as err:  # includes every truncated transfer
        raise UncertifiedResponse("malformed_xml", str(err)) from err
    if _local(root.tag) != "VOTABLE":
        raise UncertifiedResponse("not_a_votable", _local(root.tag))
    statuses = [e for e in root.iter() if _local(e.tag) == "INFO" and e.get("name") == "QUERY_STATUS"]
    values = [e.get("value") for e in statuses]
    message = " ".join((e.text or "").strip() for e in statuses if (e.text or "").strip())
    if "ERROR" in values:
        raise UncertifiedResponse("query_status_error", message)
    if "OVERFLOW" in values:
        raise UncertifiedResponse("query_status_overflow", "the result was truncated", retryable=False)
    if values != ["OK"]:
        raise UncertifiedResponse("query_status_missing_or_ambiguous", repr(values))
    results = [e for e in root if _local(e.tag) == "RESOURCE" and e.get("type") == "results"]
    if len(results) != 1 or statuses[0] not in list(results[0]):
        raise UncertifiedResponse("unexpected_result_structure", "QUERY_STATUS must sit in the single results resource")
    tables = [e for e in root.iter() if _local(e.tag) == "TABLE"]
    if len(tables) != 1 or tables[0] not in list(results[0]):
        raise UncertifiedResponse("unexpected_result_structure", "exactly one TABLE in the results resource is required")
    names = [e.get("name") for e in tables[0] if _local(e.tag) == "FIELD"]
    if len(names) != len(set(names)) or set(names) != set(COLUMNS):
        raise UncertifiedResponse("unexpected_columns", repr(names))
    data = [e for e in tables[0] if _local(e.tag) == "DATA"]
    if len(data) != 1 or [_local(e.tag) for e in data[0]] != ["TABLEDATA"]:
        raise UncertifiedResponse("unsupported_serialization", "exactly one DATA/TABLEDATA is required")
    rows = []
    for tr in data[0][0]:
        cells = list(tr)
        if _local(tr.tag) != "TR" or len(cells) != len(names) or any(_local(c.tag) != "TD" for c in cells):
            raise UncertifiedResponse("malformed_table_row", f"row {len(rows) + 1}")
        rows.append({name: (cell.text or "") for name, cell in zip(names, cells, strict=True)})
    if len(rows) >= maxrec:
        raise UncertifiedResponse("row_limit_reached", f"{len(rows)} rows with MAXREC {maxrec}", retryable=False)
    return rows


def parse_metadata(body: bytes) -> ParseResult:
    """Certify ``body`` (``UncertifiedResponse`` otherwise), canonicalise its rows and resolve duplicates."""
    return resolve_duplicates(_canonicalise(certify_votable(body)))


def _canonicalise(raw_rows: list[dict], *, into: ParseResult | None = None) -> ParseResult:
    """Append the valid rows, canonicalised, to ``into``; duplicates are resolved only once all rows are present."""
    out = into or ParseResult()
    for raw in raw_rows:
        try:
            row = {c: raw[c].strip() for c in COLUMNS}
            if any(v == "" for v in row.values()):
                raise ValueError("empty required value")
            typed = {c: NUMERIC[c](row[c]) if c in NUMERIC else row[c] for c in COLUMNS}
            if any(isinstance(v, float) and not math.isfinite(v) for v in typed.values()):  # "nan" would pass the quality filters
                raise ValueError("non-finite numeric value")
            if len(row["filefracday"]) != 14 or not row["filefracday"].isdigit():
                raise ValueError("malformed filefracday")
            if not (0 <= typed["ra"] < 360 and -90 <= typed["dec"] <= 90) or typed["seeing"] <= 0:
                raise ValueError("value out of range")
        except (KeyError, ValueError) as err:
            out.rejected.append({"row": {k: raw.get(k) for k in COLUMNS}, "reason": str(err)})
            continue
        canonical = {"pid": str(typed["pid"]), "expid": str(typed["expid"]), "field": str(typed["field"]),
                     "ccdid": str(typed["ccdid"]), "qid": str(typed["qid"]), "filtercode": typed["filtercode"],
                     "imgtypecode": typed["imgtypecode"], "infobits": str(typed["infobits"]),
                     "seeing": f"{typed['seeing']:.6f}", "maglimit": f"{typed['maglimit']:.6f}",
                     "obsjd": f"{typed['obsjd']:.7f}", "obsdate": row["obsdate"], "ra": f"{typed['ra']:.7f}",
                     "dec": f"{typed['dec']:.7f}", "filefracday": row["filefracday"]}
        out.rows.append(canonical)
    return out


def resolve_duplicates(result: ParseResult) -> ParseResult:
    """One row per (field, ccdid, qid, obsjd) and per ``pid``, independent of input order: rows are taken in ascending
    NUMERIC ``pid`` order (equal pids by their canonical column values) and a row is dropped if an already kept row
    holds its (field, ccdid, qid, obsjd) or, failing that, its ``pid``."""
    by_key: dict[tuple, dict] = {}
    by_pid: dict[str, dict] = {}
    kept_rows = []
    for row in sorted(result.rows, key=lambda r: (int(r["pid"]), tuple(r[c] for c in COLUMNS))):
        key = (row["field"], row["ccdid"], row["qid"], row["obsjd"])
        kept = by_key.get(key) or by_pid.get(row["pid"])
        if kept is not None:
            result.duplicates.append({"dropped": row["pid"], "kept": kept["pid"]})
            continue
        by_key[key] = by_pid[row["pid"]] = row
        kept_rows.append(row)
    result.rows = kept_rows
    return result


def canonical_pool(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (float(r["obsjd"]), int(r["field"]), int(r["ccdid"]), int(r["qid"]), int(r["pid"])))


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class MetadataUnavailable(RuntimeError):
    """A TAP chunk could not be certified complete under the frozen retry policy. Raised before any pixel is opened,
    so the attempt is a retryable pre-pixel infrastructure attempt. ``log`` carries every chunk attempt."""

    def __init__(self, message: str, log: list[dict]):
        super().__init__(message)
        self.log = log


def fetch_metadata(rule, transport, raw_store, *, policy=None, sleep=None) -> tuple[ParseResult, list[dict]]:
    """``transport(url, params) -> (status, bytes)``; ``raw_store(sha256, body)`` persists raw bytes.

    Every chunk runs under ``operations.OPS.irsa_tap_metadata`` (deterministic exponential backoff, no jitter). Every
    non-empty body of any HTTP status is stored before it is examined. An HTTP 200 body that ``certify_votable`` rejects
    is a failed attempt: retried, except a truncated result (``OVERFLOW`` / row limit), which ends the chunk at once.
    A transport exception or a retryable status is retried. Any chunk without a certified response raises
    ``MetadataUnavailable``: there is never a partial pool, hence never a selection shortfall over incomplete metadata."""
    import time

    from indoria.discovery import operations as ops

    policy = policy or ops.OPS.irsa_tap_metadata
    sleep = sleep or time.sleep
    result, log = ParseResult(), []
    for jd0, jd1 in jd_chunks(rule):
        adql = build_adql(rule, jd0, jd1)
        attempts, certified = [], None
        for k in range(1, policy.max_attempts + 1):
            rec = {"attempt": k}
            retry = True
            try:
                status, body = transport(TAP_URL, query_params(adql))
            except Exception as err:  # transport failure: retryable
                status, body = None, b""
                rec["error"] = repr(err)[:300]
            body = body or b""
            digest = hashlib.sha256(body).hexdigest()
            rec.update(status=status, sha256=digest, bytes=len(body))
            if body:
                raw_store(digest, body)
            if status == 200:
                try:
                    certified = certify_votable(body)
                except UncertifiedResponse as err:
                    rec["error"] = f"uncertified_metadata_response: {err}"[:300]
                    retry = err.retryable
            elif status is not None and status not in policy.retryable_statuses:
                rec["error"] = f"non_retryable_http_{status}"
                retry = False
            attempts.append(rec)
            if certified is not None or not retry:
                break
            if k < policy.max_attempts:
                rec["sleep_after_seconds"] = policy.delay_after(k)
                sleep(policy.delay_after(k))
        last = attempts[-1]
        log.append({"jd_start": jd0, "jd_end": jd1, "adql": adql, "maxrec": MAXREC, "attempts": attempts, "status": last["status"],
                    "sha256": last["sha256"], "bytes": last["bytes"], "certified": certified is not None,
                    "certified_rows": len(certified) if certified is not None else None})
        if certified is None:
            raise MetadataUnavailable(f"metadata chunk {jd0} not certified complete after {len(attempts)} attempt(s) "
                                      f"(last status {last['status']}: {last.get('error', '')})"[:300], log)
        _canonicalise(certified, into=result)
    return resolve_duplicates(result), log
