"""Comprehensive known-object truth provider (post-seal only) and the artificial-object role.

Frozen semantics
----------------
* Source: IMCCE SkyBoT cone search, ``-observer I41`` (ZTF/Palomar), ``-objFilter 111`` (asteroids,
  planets, comets; numbered AND unnumbered), ``-output all``, J2000/ICRS, JSON.
* One cone per exposure, at the exposure's midpoint UTC, centred on the quadrant footprint centre with
  radius = footprint half-diagonal + 0.05 deg margin. The footprint is contained in every cone, so an
  object inside the usable footprint at any exposure has a predicted position at that exposure.
  Predicted positions come directly from those per-epoch responses (complete per-exposure
  astrometry for the frozen 2 arcsec association). SkyBoT's per-row position error is retained.
* No 20-object truncation: every row of every response is kept.
* Provenance: request parameters, HTTP status, raw-body SHA-256 and row counts are written to a
  certificate; raw bodies are stored by hash. Failures are retained in the certificate.
* Coverage certification: ``coverage_complete`` is True only if every exposure's cone returned a
  parseable complete response and every row had a valid position. Any failed query, unparsable row or
  non-200/204 status sets it False. A provider returning normally never implies completeness.
* Objects are classified ``numbered_asteroid`` (Num present), ``provisional_asteroid`` (no Num),
  ``comet`` (Class contains "comet" or designation starts C/ P/ D/ X/ I/). Planets are retained as
  context but are not scored as movers (``kind`` rejects them; they are listed in the certificate).
"""

from __future__ import annotations

import hashlib
import json
import math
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


def classify(item: dict) -> tuple[str, str, str]:
    """(kind, key, designation)."""
    num = item.get("Num")
    name = str(item.get("Name", "")).strip()
    cls = str(item.get("Class", "")).lower()
    numbered = isinstance(num, int) and num > 0 or (isinstance(num, str) and num.strip().isdigit())
    if "comet" in cls or name.startswith(COMET_PREFIXES):
        return "comet", f"comet:{name}", name
    if numbered:
        return "numbered_asteroid", f"num:{int(num)}", str(int(num))
    return "provisional_asteroid", f"prov:{name}", name


@dataclass
class Provenance:
    requests: list = field(default_factory=list)
    failures: list = field(default_factory=list)


class SkybotTruthProvider:
    """``windows``: window_id -> {"exposures": [{"exposure_id","midpoint_utc","midpoint_tai_mjd","footprint_ok": callable(ra,dec)->bool}],
    "center": (ra, dec), "radius_deg": float}. Built by the runner from the sealed window geometry
    (WCS only; never from candidates)."""

    def __init__(self, windows: dict, transport, raw_dir: Path, *, attempts: int = 3, sleep=time.sleep):
        self.windows, self.transport, self.raw_dir = windows, transport, Path(raw_dir)
        self.attempts, self.sleep = attempts, sleep

    def _fetch(self, params, prov: Provenance, label: str):
        last = None
        for attempt in range(1, self.attempts + 1):
            try:
                status, body = self.transport(SKYBOT_URL, params)
            except Exception as err:  # transport failure is evidence, not an exception for the caller
                last = {"label": label, "attempt": attempt, "error": repr(err)}
                self.sleep(min(2.0 * attempt, 10.0))
                continue
            digest = hashlib.sha256(body or b"").hexdigest()
            record = {"label": label, "attempt": attempt, "status": status, "sha256": digest,
                      "bytes": len(body or b""), "params": [list(p) for p in params]}
            prov.requests.append(record)
            if status in (429, 500, 502, 503, 504, 408):
                last = {**record, "error": f"http_{status}"}
                self.sleep(min(2.0 * attempt, 10.0))
                continue
            return status, body or b"", digest
        prov.failures.append(last or {"label": label, "error": "no_attempt"})
        return None, b"", None

    def query(self, window_id: str) -> WindowTruth:
        info = self.windows[window_id]
        prov = Provenance()
        by_key: dict[str, dict] = {}
        times, inside, planets = {}, {}, []
        n_requests = 0
        for ex in info["exposures"]:
            eid = ex["exposure_id"]
            times[eid] = ex["midpoint_tai_mjd"]
            n_requests += 1
            if n_requests > MAX_REQUESTS_PER_WINDOW:
                prov.failures.append({"label": eid, "error": "request_budget_exceeded"})
                continue
            params = skybot_all_classes_params(Time(ex["midpoint_utc"], format="isot", scale="utc"),
                                               info["center"][0], info["center"][1], info["radius_deg"] + FOOTPRINT_MARGIN_DEG)
            status, body, digest = self._fetch(params, prov, eid)
            if status is None:
                continue
            if digest and body:
                self.raw_dir.mkdir(parents=True, exist_ok=True)
                (self.raw_dir / f"{digest}.json").write_bytes(body)
            if status == 204 and not body:
                continue
            if status != 200:
                prov.failures.append({"label": eid, "error": f"http_{status}", "sha256": digest})
                continue
            try:
                rows = json.loads(body)
                if not isinstance(rows, list):
                    raise TypeError("SkyBoT response is not a result array")
            except (ValueError, TypeError) as err:
                prov.failures.append({"label": eid, "error": f"unparsable_response:{err}", "sha256": digest})
                continue
            for item in rows:
                try:
                    if not isinstance(item, dict):
                        raise TypeError("row is not an object")
                    cls = str(item.get("Class", "")).lower()
                    if "planet" in cls or "satellite" in cls or "star" in cls:
                        planets.append({"exposure_id": eid, "name": item.get("Name"), "class": item.get("Class")})
                        continue
                    ra, dec = _parse_ra(item), _parse_dec(item)
                    if not (math.isfinite(ra) and math.isfinite(dec) and 0 <= ra < 360 and -90 <= dec <= 90):
                        raise ValueError("position out of range")
                    kind, key, designation = classify(item)
                except Exception as err:  # a row we cannot use is retained as a failure
                    prov.failures.append({"label": eid, "error": f"unusable_row:{err}", "row": str(item)[:200]})
                    continue
                rec = by_key.setdefault(key, {"kind": kind, "designation": designation, "positions": {}, "vmag": [], "err": []})
                rec["positions"][eid] = (ra, dec)
                v = item.get("VMag (mag)")
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    rec["vmag"].append(float(v))
                e = item.get("Err (arcsec)")
                if isinstance(e, (int, float)) and math.isfinite(float(e)):
                    rec["err"].append(float(e))
        objects = []
        for key, rec in sorted(by_key.items()):
            vmag = float(np.median(rec["vmag"])) if rec["vmag"] else None
            err = float(np.max(rec["err"])) if rec["err"] else None
            objects.append(KnownObject(key, rec["kind"], rec["designation"], rec["positions"], vmag, "skybot-imcce", None, err))
            inside[key] = {eid: bool(next(ex for ex in info["exposures"] if ex["exposure_id"] == eid)["footprint_ok"](*pos))
                           for eid, pos in rec["positions"].items()}
        complete = (not prov.failures) and len(info["exposures"]) > 0 and all(
            any(r["label"] == ex["exposure_id"] and r["status"] in (200, 204) for r in prov.requests) for ex in info["exposures"]
        )
        certificate = {
            "provider": "skybot-imcce-allclasses-per-exposure-cone-v1", "url": SKYBOT_URL,
            "exposures_queried": len(info["exposures"]), "requests": prov.requests, "failures": prov.failures,
            "objects_total": len(objects),
            "objects_by_kind": {k: sum(1 for o in objects if o.kind == k) for k in ("numbered_asteroid", "provisional_asteroid", "comet")},
            "planets_or_other_excluded": planets, "cone_radius_deg": info["radius_deg"] + FOOTPRINT_MARGIN_DEG,
            "positional_error_arcsec_gt_2": sorted(o.key for o in objects if o.uncertainty_arcsec and o.uncertainty_arcsec > 2.0),
            "truncation": "none: all rows of every response are retained",
            "coverage_complete": bool(complete),
        }
        return WindowTruth(window_id, tuple(objects), times, inside, ("skybot-imcce",), bool(complete), certificate)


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
