"""Frozen IRSA ZTF metadata retrieval, canonicalisation and exposure-exclusion provenance.

Endpoint: IRSA TAP ``sync`` (ADQL) on table ``ztf.ztf_current_meta_sci``. Only exposure metadata is
requested: no pixels, catalogs, truth or candidate information. Every raw response is retained with
its SHA-256; the canonical candidate-window pool and the final selection manifest are hashed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field

from astropy.time import Time

TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
TABLE = "ztf.ztf_current_meta_sci"
COLUMNS = ("pid", "expid", "field", "ccdid", "qid", "filtercode", "imgtypecode", "infobits", "seeing", "maglimit",
           "obsjd", "obsdate", "ra", "dec", "filefracday")
CENTRAL_CCDS = (6, 7, 10, 11)  # central CCDs, one quadrant (qid = 1): windows are per CCD-quadrant
CHUNK_DAYS = 30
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
    return [("REQUEST", "doQuery"), ("LANG", "ADQL"), ("FORMAT", "csv"), ("QUERY", adql)]


def jd_chunks(rule) -> list[tuple[float, float]]:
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


def parse_metadata(body: bytes, *, into: ParseResult | None = None, seen: dict | None = None) -> ParseResult:
    out = into or ParseResult()
    seen = seen if seen is not None else {}
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    if not reader.fieldnames or not set(COLUMNS) <= set(reader.fieldnames):
        raise ValueError("metadata response lacks required columns")
    for raw in reader:
        try:
            row = {c: raw[c].strip() for c in COLUMNS}
            if any(v == "" for v in row.values()):
                raise ValueError("empty required value")
            typed = {c: NUMERIC[c](row[c]) if c in NUMERIC else row[c] for c in COLUMNS}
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
        key = (canonical["field"], canonical["ccdid"], canonical["qid"], canonical["obsjd"])
        kept = seen.get(key) or seen.get(("pid", canonical["pid"]))
        if kept is not None:
            winner = min(kept["pid"], canonical["pid"])  # deterministic: smallest pid wins
            out.duplicates.append({"dropped": max(kept["pid"], canonical["pid"]), "kept": winner})
            if canonical["pid"] < kept["pid"]:
                out.rows[out.rows.index(kept)] = canonical
                seen[key] = seen[("pid", canonical["pid"])] = canonical
            continue
        seen[key] = seen[("pid", canonical["pid"])] = canonical
        out.rows.append(canonical)
    return out


def canonical_pool(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (float(r["obsjd"]), int(r["field"]), int(r["ccdid"]), int(r["qid"]), int(r["pid"])))


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class MetadataUnavailable(RuntimeError):
    """A TAP chunk stayed unavailable (or unparsable) after the frozen retry policy. Raised before any pixel is opened,
    so the attempt is a retryable pre-pixel infrastructure attempt. ``log`` carries every chunk attempt."""

    def __init__(self, message: str, log: list[dict]):
        super().__init__(message)
        self.log = log


def fetch_metadata(rule, transport, raw_store, *, policy=None, sleep=None) -> tuple[ParseResult, list[dict]]:
    """``transport(url, params) -> (status, bytes)``; ``raw_store(sha256, body)`` persists raw bytes.

    Every chunk runs under ``operations.OPS.irsa_tap_metadata`` (deterministic exponential backoff, no jitter). A 200
    whose CSV lacks the required columns (e.g. a TAP error document) is treated as a retryable failed attempt. A
    transport exception is a retryable attempt. Exhaustion raises ``MetadataUnavailable`` (never a partial pool)."""
    import time

    from indoria.discovery import operations as ops

    policy = policy or ops.OPS.irsa_tap_metadata
    sleep = sleep or time.sleep
    result, seen, log = ParseResult(), {}, []
    for jd0, jd1 in jd_chunks(rule):
        adql = build_adql(rule, jd0, jd1)
        attempts, parsed = [], False
        for k in range(1, policy.max_attempts + 1):
            rec = {"attempt": k}
            try:
                status, body = transport(TAP_URL, query_params(adql))
            except Exception as err:  # transport failure: retryable
                status, body = None, b""
                rec["error"] = repr(err)[:300]
            digest = hashlib.sha256(body or b"").hexdigest()
            rec.update(status=status, sha256=digest, bytes=len(body or b""))
            if status == 200:
                try:
                    trial = ParseResult()
                    parse_metadata(body, into=trial, seen={})  # header/shape check only; the real parse follows
                    raw_store(digest, body)
                    parse_metadata(body, into=result, seen=seen)
                    attempts.append(rec)
                    parsed = True
                    break
                except ValueError as err:
                    rec["error"] = f"unparsable_metadata_response: {err}"[:300]
            elif status is not None and status not in policy.retryable_statuses:
                rec["error"] = f"non_retryable_http_{status}"
                attempts.append(rec)
                break
            if k < policy.max_attempts:
                rec["sleep_after_seconds"] = policy.delay_after(k)
                attempts.append(rec)
                sleep(policy.delay_after(k))
            else:
                attempts.append(rec)
        log.append({"jd_start": jd0, "jd_end": jd1, "adql": adql, "attempts": attempts,
                    "status": attempts[-1]["status"], "sha256": attempts[-1]["sha256"], "bytes": attempts[-1]["bytes"]})
        if not parsed:
            raise MetadataUnavailable(f"metadata chunk {jd0} unavailable after {len(attempts)} attempts (last status {attempts[-1]['status']})", log)
    return result, log
