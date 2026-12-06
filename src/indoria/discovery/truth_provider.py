"""Comprehensive known-object truth provider (post-seal only) and the artificial-object role.

Frozen semantics
----------------
* Source: IMCCE SkyBoT cone search, ``-observer I41`` (ZTF/Palomar), ``-objFilter 111`` (asteroids,
  planets, comets; numbered AND unnumbered), ``-output all``, J2000/ICRS, JSON.
* One cone per exposure, at the exposure's midpoint UTC. Revision 9: centre and radius come from THAT
  exposure's own sealed WCS (``windows.footprint_cone``: centre of its footprint, radius to the farthest
  position on its full image boundary) plus a 0.05 deg margin, so every sky position that can count as
  eligible in an exposure lies inside the cone that certifies it. An exposure without a demonstrably
  covering cone is never queried and never certified.
  Predicted positions come directly from those per-epoch responses (complete per-exposure
  astrometry for the frozen 2 arcsec association). SkyBoT's per-row position error is retained.
* No 20-object truncation: every row of every response is kept.
* Provenance: request parameters, HTTP status, raw-body SHA-256 and row counts are written to a
  certificate; raw bodies are stored by hash. Failures are retained in the certificate.
* Coverage certification: ``coverage_complete`` is True only if every exposure's cone returned a
  parseable complete response and every row had a valid position. Any failed query, unparsable row or
  non-200/204 status sets it False. A provider returning normally never implies completeness.
  Revision 6: certification is per exposure (``certify_response``, pure); requests run under the frozen
  ``operations.OPS.skybot_truth`` policy; governed finalize persists and resumes per exposure (finalization.py).
* Objects are classified ``numbered_asteroid`` (``Num`` is a positive integer), ``provisional_asteroid``
  (``Num`` absent, null or blank, with a usable ``Name``), ``comet`` (Class contains "comet" or designation starts
  C/ P/ D/ X/ I/ A/; identified by a usable ``Name``). Planets are retained as context but are not scored as movers
  (``kind`` rejects them; they are listed in the certificate).
* Identity (revision 9, amendment 1): an exposure is never certified if a row has no stable supported identity (a
  present but zero, negative or malformed ``Num``; a name-based identity without a usable ``Name``) or if differing
  rows resolve to one identity. Conflicting identities contribute no position. Rows identical in every field are one
  row; their number is recorded.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.time import Time

from indoria.discovery.truth import KnownObject, WindowTruth

SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
FOOTPRINT_MARGIN_DEG = 0.05
MAX_REQUESTS_PER_WINDOW = 12
COMET_PREFIXES = ("C/", "P/", "D/", "X/", "I/", "A/")
PLACEHOLDER_NAMES = ("none", "null", "nan", "n/a", "unknown")


def skybot_all_classes_params(epoch_utc: Time, ra: float, dec: float, radius_deg: float) -> list[tuple[str, str]]:
    return [
        ("-observer", "I41"), ("-objFilter", "111"), ("-refsys", "EQJ2000"), ("-output", "all"), ("-filter", "0"),
        ("TIME", epoch_utc.utc.isot + "Z"), ("RA", f"{ra:.10f}"), ("DEC", f"{dec:.10f}"),
        ("SR", f"{radius_deg:.8f}"), ("RESPONSEFORMAT", "json"),
    ]


def _parse_ra(item: dict) -> float:
    if item.get("RA (deg)") is not None:
        return float(item["RA (deg)"])
    parts = [float(x) for x in str(item["RA (hms)"]).replace(":", " ").split()]
    return (parts[0] + parts[1] / 60 + parts[2] / 3600) * 15.0


def _parse_dec(item: dict) -> float:
    if item.get("DEC (deg)") is not None:
        return float(item["DEC (deg)"])
    parts = str(item["DEC (dms)"]).replace(":", " ").split()
    sign = -1 if parts[0].startswith("-") else 1
    return sign * (abs(float(parts[0])) + float(parts[1]) / 60 + float(parts[2]) / 3600)


def _object_number(item: dict) -> int | None:
    """The positive object number, ``None`` if the row carries none; a present but invalid value raises."""
    num = item.get("Num")
    if num is None or (isinstance(num, str) and not num.strip()):
        return None
    if isinstance(num, str) and re.fullmatch(r"[0-9]+", num.strip()):
        num = int(num.strip())
    if isinstance(num, bool) or not isinstance(num, int) or num <= 0:
        raise ValueError(f"invalid object number {item.get('Num')!r}")
    return num


def _usable_designation(name: str) -> str:
    """``name`` (stripped) if it can identify an object, else raise."""
    body = next((name[len(p):] for p in COMET_PREFIXES if name.startswith(p)), name)
    if not any(c.isalnum() for c in body) or name.casefold() in PLACEHOLDER_NAMES:
        raise ValueError(f"no usable designation: {name!r}")
    return name


def classify(item: dict) -> tuple[str, str, str]:
    """(kind, key, designation). Raises ``ValueError`` when no stable supported identity can be established."""
    raw_name = item.get("Name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    cls = str(item.get("Class", "")).lower()
    if "comet" in cls or name.startswith(COMET_PREFIXES):
        name = _usable_designation(name)
        return "comet", f"comet:{name}", name
    number = _object_number(item)
    if number is not None:
        return "numbered_asteroid", f"num:{number}", str(number)
    name = _usable_designation(name)
    return "provisional_asteroid", f"prov:{name}", name


@dataclass
class Provenance:
    requests: list = field(default_factory=list)
    failures: list = field(default_factory=list)


def query_key(window_id: str, exposure_id: str, params) -> str:
    """Identity of one per-exposure SkyBoT query: the sealed window/exposure and the exact request parameters."""
    body = {"url": SKYBOT_URL, "window_id": window_id, "exposure_id": exposure_id, "params": [list(p) for p in params]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def certify_response(status, body: bytes) -> dict:
    """Pure, deterministic certification of one exposure's response (revision 6).

    Certified iff HTTP 204 with an empty body, or HTTP 200 whose body is a JSON array in which every row is either a
    planet/satellite/star context row or a minor-body row with a valid position and a stable identity (``classify``),
    and no two differing rows share an identity. Rows identical in every field count once. Returns {"certified",
    "reason", "objects": [(key, kind, designation, ra, dec, vmag, err)], "context": [...], "row_failures": [...],
    "duplicate_rows_collapsed"}; an identity with conflicting rows appears in no object."""
    if status == 204 and not body:
        return {"certified": True, "reason": "http_204_empty", "objects": [], "context": [], "row_failures": []}
    if status != 200:
        return {"certified": False, "reason": f"http_{status}", "objects": [], "context": [], "row_failures": []}
    try:
        rows = json.loads(body)
        if not isinstance(rows, list):
            raise TypeError("SkyBoT response is not a result array")
    except (ValueError, TypeError) as err:
        return {"certified": False, "reason": f"unparsable_response:{err}"[:300], "objects": [], "context": [], "row_failures": []}
    objects, context, failures = [], [], []
    seen: dict[str, str] = {}  # identity -> canonical text of its first row
    conflicting: set[str] = set()
    duplicates = 0
    for item in rows:
        try:
            if not isinstance(item, dict):
                raise TypeError("row is not an object")
            cls = str(item.get("Class", "")).lower()
            if "planet" in cls or "satellite" in cls or "star" in cls:
                context.append({"name": item.get("Name"), "class": item.get("Class")})
                continue
            ra, dec = _parse_ra(item), _parse_dec(item)
            if not (math.isfinite(ra) and math.isfinite(dec) and 0 <= ra < 360 and -90 <= dec <= 90):
                raise ValueError("position out of range")
            kind, key, designation = classify(item)
            text = json.dumps(item, sort_keys=True)
        except Exception as err:  # a row we cannot use makes the exposure uncertified
            failures.append({"error": f"unusable_row:{err}", "row": str(item)[:200]})
            continue
        if key in seen:
            if seen[key] == text:
                duplicates += 1
            else:
                conflicting.add(key)
                failures.append({"error": f"conflicting_rows_for_identity:{key}"[:300], "row": str(item)[:200]})
            continue
        seen[key] = text
        v, e = item.get("VMag (mag)"), item.get("Err (arcsec)")
        vmag = float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
        err = float(e) if isinstance(e, (int, float)) and math.isfinite(float(e)) else None
        objects.append((key, kind, designation, ra, dec, vmag, err))
    objects = [o for o in objects if o[0] not in conflicting]  # never choose between conflicting positions
    if failures:
        return {"certified": False, "reason": "unusable_rows", "objects": objects, "context": context, "row_failures": failures,
                "duplicate_rows_collapsed": duplicates}
    return {"certified": True, "reason": "http_200_complete", "objects": objects, "context": context, "row_failures": [],
            "duplicate_rows_collapsed": duplicates}


class SkybotTruthProvider:
    """``windows``: window_id -> {"exposures": [{"exposure_id","midpoint_utc","midpoint_tai_mjd","footprint_ok": callable(ra,dec)->bool,
    "cone": {"center": (ra, dec), "radius_deg": float} or None}]}. Built by the runner from the sealed window geometry
    (WCS only; never from candidates).

    Revision 6 splits the provider into ``exposure_requests`` (query identity), ``fetch_exposure`` (frozen retry policy),
    ``certify_response`` (pure) and ``assemble`` (WindowTruth from per-exposure certified results), so that governed
    finalize can persist every exposure's response and resume. ``query`` keeps the in-memory one-pass behaviour."""

    def __init__(self, windows: dict, transport, raw_dir: Path, *, attempts: int | None = None, sleep=time.sleep, policy=None):
        from indoria.discovery.operations import OPS

        self.windows, self.transport, self.raw_dir = windows, transport, Path(raw_dir)
        self.policy = policy or OPS.skybot_truth
        self.attempts = attempts or self.policy.max_attempts
        self.sleep = sleep

    def exposure_requests(self, window_id: str) -> list[dict]:
        info = self.windows[window_id]
        out = []
        for n, ex in enumerate(info["exposures"], start=1):
            cone = ex.get("cone")
            params = [] if cone is None else skybot_all_classes_params(
                Time(ex["midpoint_utc"], format="isot", scale="utc"), cone["center"][0], cone["center"][1], cone["radius_deg"] + FOOTPRINT_MARGIN_DEG)
            out.append({"window_id": window_id, "exposure_id": ex["exposure_id"], "params": [list(p) for p in params],
                        "query_key": query_key(window_id, ex["exposure_id"], params), "within_budget": n <= MAX_REQUESTS_PER_WINDOW,
                        "coverage_guaranteed": cone is not None})
        return out

    def fetch_exposure(self, request: dict, on_attempt=None) -> dict:
        """Up to ``self.attempts`` attempts under the frozen policy. Returns {"status", "body", "sha256", "cert", "attempts"};
        ``on_attempt(record)`` is called for every attempt (governed finalize audits it)."""
        attempts, last = [], None
        params = [tuple(p) for p in request["params"]]
        for k in range(1, self.attempts + 1):
            rec = {"attempt": k}
            try:
                status, body = self.transport(SKYBOT_URL, params)
                body = body or b""
            except Exception as err:  # transport failure is evidence, not an exception for the caller
                status, body = None, b""
                rec["error"] = repr(err)[:300]
            digest = hashlib.sha256(body).hexdigest()
            rec.update(status=status, sha256=digest, bytes=len(body))
            cert = certify_response(status, body) if status is not None else {"certified": False, "reason": "transport_failure"}
            rec["certified"] = cert["certified"]
            rec["reason"] = cert["reason"]
            if body and status in (200, 204):
                self.raw_dir.mkdir(parents=True, exist_ok=True)
                path = self.raw_dir / f"{digest}.json"
                if not path.exists():
                    path.write_bytes(body)
                    path.chmod(0o444)
            attempts.append(rec)
            if on_attempt is not None:
                on_attempt(rec)
            last = {"status": status, "body": body, "sha256": digest, "cert": cert, "attempts": attempts}
            if cert["certified"]:
                return last
            if k < self.attempts:
                self.sleep(self.policy.delay_after(k))
        return last or {"status": None, "body": b"", "sha256": None, "cert": {"certified": False, "reason": "no_attempt"}, "attempts": attempts}

    def assemble(self, window_id: str, results: dict) -> WindowTruth:
        """``results``: exposure_id -> {"cert": certify_response(...), "status", "sha256", "attempts"} (missing -> uncertified)."""
        info = self.windows[window_id]
        prov = Provenance()
        by_key: dict[str, dict] = {}
        times, inside, planets = {}, {}, []
        for req in self.exposure_requests(window_id):
            eid = req["exposure_id"]
            ex = next(x for x in info["exposures"] if x["exposure_id"] == eid)
            times[eid] = ex["midpoint_tai_mjd"]
            res = results.get(eid)
            if not req["coverage_guaranteed"]:
                prov.failures.append({"label": eid, "error": f"footprint_coverage_not_guaranteed: {ex.get('cone_error')}"[:300]})
                continue
            if not req["within_budget"]:
                prov.failures.append({"label": eid, "error": "request_budget_exceeded"})
                continue
            if res is None:
                prov.failures.append({"label": eid, "error": "not_queried"})
                continue
            for a in res.get("attempts", []):
                prov.requests.append({"label": eid, **{k: a.get(k) for k in ("attempt", "status", "sha256", "bytes", "error")}, "params": req["params"]})
            if res.get("cached"):  # certified in an earlier governed invocation; loaded from the store, not re-queried
                prov.requests.append({"label": eid, "status": res.get("status"), "sha256": res.get("sha256"), "cached_certified": True, "params": req["params"]})
            cert = res["cert"]
            if not cert["certified"]:
                prov.failures.append({"label": eid, "error": cert["reason"], "sha256": res.get("sha256")})
                for f in cert.get("row_failures", []):
                    prov.failures.append({"label": eid, **f})
            for c in cert.get("context", []):
                planets.append({"exposure_id": eid, **c})
            for key, kind, designation, ra, dec, vmag, err in cert.get("objects", []):
                rec = by_key.setdefault(key, {"kind": kind, "designation": designation, "positions": {}, "vmag": [], "err": []})
                rec["positions"][eid] = (ra, dec)
                if vmag is not None:
                    rec["vmag"].append(vmag)
                if err is not None:
                    rec["err"].append(err)
        objects = []
        for key, rec in sorted(by_key.items()):
            vmag = float(np.median(rec["vmag"])) if rec["vmag"] else None
            err = float(np.max(rec["err"])) if rec["err"] else None
            objects.append(KnownObject(key, rec["kind"], rec["designation"], rec["positions"], vmag, "skybot-imcce", None, err))
            inside[key] = {eid: bool(next(ex for ex in info["exposures"] if ex["exposure_id"] == eid)["footprint_ok"](*pos))
                           for eid, pos in rec["positions"].items()}
        complete = (not prov.failures) and len(info["exposures"]) > 0 and all(
            ex.get("cone") is not None and (results.get(ex["exposure_id"]) or {}).get("cert", {}).get("certified") for ex in info["exposures"])
        certificate = {
            "provider": "skybot-imcce-allclasses-per-exposure-footprint-cone-v4", "url": SKYBOT_URL,
            "exposures_queried": len(info["exposures"]), "requests": prov.requests, "failures": prov.failures,
            "objects_total": len(objects),
            "objects_by_kind": {k: sum(1 for o in objects if o.kind == k) for k in ("numbered_asteroid", "provisional_asteroid", "comet")},
            "planets_or_other_excluded": planets,
            "cones": {ex["exposure_id"]: ({"center": list(ex["cone"]["center"]), "query_radius_deg": ex["cone"]["radius_deg"] + FOOTPRINT_MARGIN_DEG}
                                          if ex.get("cone") else None) for ex in info["exposures"]},
            "positional_error_arcsec_gt_2": sorted(o.key for o in objects if o.uncertainty_arcsec and o.uncertainty_arcsec > 2.0),
            "truncation": "none: all rows of every response are retained",
            "exact_duplicate_rows_collapsed": sum((results.get(ex["exposure_id"]) or {}).get("cert", {}).get("duplicate_rows_collapsed", 0)
                                                  for ex in info["exposures"]),
            "certification": "per exposure: HTTP 204 empty, or HTTP 200 JSON array whose every row is usable and unambiguously identified (certify_response)",
            "coverage_complete": bool(complete),
        }
        return WindowTruth(window_id, tuple(objects), times, inside, ("skybot-imcce",), bool(complete), certificate)

    def query(self, window_id: str) -> WindowTruth:
        """One in-memory pass (development tools): every exposure fetched under the frozen policy, then assembled."""
        results = {}
        for req in self.exposure_requests(window_id):
            if req["within_budget"] and req["coverage_guaranteed"]:
                results[req["exposure_id"]] = self.fetch_exposure(req)
        return self.assemble(window_id, results)


# ------------------------------------------------------------------ artificial objects ----------
@dataclass(frozen=True)
class ArtificialCheckResult:
    candidate_id: str
    status: str  # CLEAR | MATCH | NOT_CHECKED
    detail: str = ""


class ArtificialObjectProvider:
    """Role (frozen): FINAL CANDIDATE DISPOSITION ONLY. Runs after scoring on the unresolved candidates
    and may annotate them (satellite/debris match). It never changes P1-P5 inputs, never feeds back
    into discovery, and its failure is recorded as ``NOT_CHECKED`` (an undecided annotation), never
    silently treated as CLEAR. The benchmark freeze ships the NOT_CHECKED implementation."""

    def check(self, candidates: list[dict]) -> list[ArtificialCheckResult]:
        return [ArtificialCheckResult(c["candidate_id"], "NOT_CHECKED", "no artificial-object source is frozen for this benchmark")
                for c in candidates]


def default_transport(allowed_host: str = "ssp.imcce.fr", timeout: float = 90.0, max_bytes: int = 20 * 1024**2):
    import httpx

    client = httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout)

    def transport(url, params):
        if allowed_host not in url:
            raise ValueError("host not allowed")
        r = client.get(url, params=params)
        if len(r.content) > max_bytes:
            raise ValueError("response exceeds size bound")
        return r.status_code, r.content

    return transport
