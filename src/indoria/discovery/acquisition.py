"""Product acquisition with hash/provenance and a typed availability taxonomy (revision 6; ordering amended in revision 7).

Production: anonymous HTTPS to IRSA only, under the frozen retry/backoff policy ``operations.OPS.irsa_products``.
Offline fixture mode copies files by basename from a local directory (tests, development, ``--offline-fixture-root``);
an optional fault plan injects archive statuses so the availability semantics are testable end to end.

Every product request returns a provenance record ``{url, kind, outcome, status, path, sha256, bytes, attempts}`` and
never raises for an archive or network condition. ``outcome`` is one of ``operations.PRODUCT_OUTCOMES``.

Two phases (revision 7), under one per-window budget:

1. REQUIRED: the science and mask products of EVERY selected exposure, in exposure order. The window outcome is decided
   here and only here:
   * every science and mask product OK -> ``ACQUIRED``;
   * first non-OK science/mask product ARCHIVE_UNAVAILABLE -> ``ACQUISITION_UNAVAILABLE`` (infrastructure; both arms),
     failure class ``ACCESS_DENIED`` for a persistent 401/403, else ``ARCHIVE_UNAVAILABLE``;
   * first non-OK science/mask product ABSENT (404/410) -> ``FAILED`` class ``PRODUCT_ABSENT``;
   * first non-OK science/mask product INVALID -> ``FAILED`` class ``INVALID_PRODUCT``.
   After the first non-OK required product nothing further is requested (``NOT_ATTEMPTED``).
2. OPTIONAL (only if phase 1 ended ``ACQUIRED``): the Arm-B difference products, within whatever remains of the budget.
   A difference product never decides the window and is never requested before every required product is safely
   acquired, so its retries/backoff cannot consume required capacity. Its outcome is passed to Arm B as that exposure's
   availability reason (``missing`` for ABSENT, ``archive_unavailable`` — including ``budget_exhausted`` —,
   ``access_denied``, ``invalid_product``), and Arm B's frozen rule applies (fewer than four usable products ->
   ``ARM_B_UNAVAILABLE``). Arm A never depends on a difference product.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from indoria.archive.irsa import ScienceExposure
from indoria.discovery import operations as ops
from indoria.discovery.frontend_b import difference_url

ALLOWED_HOST = "irsa.ipac.caltech.edu"
MAX_BYTES = 200 * 1024**2
KINDS = ("science", "mask", "difference")
REQUIRED_KINDS = ("science", "mask")
OPTIONAL_KINDS = ("difference",)
DIFF_REASON = {ops.ABSENT: "missing", ops.ARCHIVE_UNAVAILABLE: "archive_unavailable", ops.INVALID: "invalid_product", ops.NOT_ATTEMPTED: "not_attempted"}


class AcquisitionError(RuntimeError):
    pass


def product_urls(row: dict) -> dict[str, str]:
    se = ScienceExposure(row)
    return {"science": se.product_url_for("science"), "mask": se.product_url_for("mask"),
            "difference": difference_url(se.product_url_for("science"))}


def _record(url: str, kind: str, res: dict, dest: Path) -> dict:
    rec = {"url": url, "kind": kind, "outcome": res["outcome"], "status": res.get("status"), "path": None, "sha256": None, "bytes": 0,
           "attempts": res.get("attempts", [])}
    if res.get("reason"):
        rec["reason"] = res["reason"]
    if res["outcome"] == ops.OK:
        body = res["body"]
        if len(body) > MAX_BYTES:
            rec.update(outcome=ops.INVALID, reason="product_exceeds_size_bound", bytes=len(body))
            return rec
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        rec.update(path=str(dest), sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))
    return rec


def http_fetcher(*, policy: ops.RetryPolicy = ops.OPS.irsa_products, sleep=time.sleep, clock=time.monotonic):
    """Production fetch: ``fetch(url, dest, kind, deadline) -> provenance``. One HTTP client per window."""
    import httpx

    client = httpx.Client(trust_env=False, follow_redirects=False, timeout=policy.request_timeout_seconds)

    def fetch(url: str, dest: Path, kind: str = "product", deadline: float | None = None) -> dict:
        if ALLOWED_HOST not in url:
            return {"url": url, "kind": kind, "outcome": ops.INVALID, "status": None, "path": None, "sha256": None, "bytes": 0,
                    "attempts": [], "reason": "host_not_allowed"}

        def request():
            try:
                r = client.get(url)
            except httpx.HTTPError as err:  # transport-level: timeouts, resets, DNS
                raise ops.TransportFailure(repr(err)) from None
            return r.status_code, r.content

        return _record(url, kind, ops.run_with_policy(request, policy, sleep=sleep, clock=clock, deadline=deadline), Path(dest))

    return fetch


VIRTUAL_CLOCK_KEY = "__virtual_clock__"


class VirtualClock:
    """Offline test clock: ``sleep`` and injected request time advance it instantly (budget tests without waiting)."""

    def __init__(self, start: float = 0.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += float(seconds)


def fixture_fetcher(root: Path, *, faults: dict | None = None, policy: ops.RetryPolicy = ops.OPS.irsa_products, sleep=lambda s: None,
                    clock=time.monotonic, calls: list | None = None):
    """Offline fetch by basename. ``faults``: basename -> list of statuses served before the file (``"transport"`` = no
    status, or ``{"status": s, "elapsed_seconds": x}`` to also advance a ``VirtualClock`` by the request time); a list
    longer than the policy's attempts makes the product ARCHIVE_UNAVAILABLE. Missing file -> 404."""
    faults = {k: list(v) for k, v in (faults or {}).items() if k != VIRTUAL_CLOCK_KEY}

    def fetch(url: str, dest: Path, kind: str = "product", deadline: float | None = None) -> dict:
        name = url.rsplit("/", 1)[-1]
        src = Path(root) / name

        def request():
            if calls is not None:
                calls.append(name)
            plan = faults.get(name)
            if plan:
                status = plan.pop(0)
                if isinstance(status, dict):
                    if isinstance(clock, VirtualClock):
                        clock.sleep(status.get("elapsed_seconds", 0.0))
                    status = status["status"]
                if status == "transport":
                    raise ops.TransportFailure("injected transport failure")
                return int(status), b""
            if not src.exists():
                return 404, b""
            return 200, src.read_bytes()

        return _record(url, kind, ops.run_with_policy(request, policy, sleep=sleep, clock=clock, deadline=deadline), Path(dest))

    return fetch


def load_fault_plan(path: Path | None) -> dict | None:
    return json.loads(Path(path).read_text()) if path else None


def _not_attempted(url: str, kind: str) -> dict:
    return {"url": url, "kind": kind, "outcome": ops.NOT_ATTEMPTED, "status": None, "path": None, "sha256": None, "bytes": 0, "attempts": []}


def acquire_window(rows: list[dict], directory: Path, fetch, *, budget_seconds: float = ops.OPS.window_acquisition_budget_seconds,
                   clock=time.monotonic) -> dict:
    """Returns ``{"outcome", "failure_class", "decided_by", "products": {exposure_id: {kind: provenance}}, "wall_seconds"}``.
    Never raises for archive/network conditions (see the module docstring for the window outcome rule)."""
    t0 = clock()
    deadline = t0 + budget_seconds
    urls = {row["expid"]: product_urls(row) for row in rows}
    products: dict = {row["expid"]: {} for row in rows}
    order: list[list[str]] = []
    outcome, failure_class, decided_by = "ACQUIRED", None, None
    # ---- phase 1: every required product of every exposure; the window outcome is decided here only
    for row in rows:
        eid = row["expid"]
        for kind in REQUIRED_KINDS:
            url = urls[eid][kind]
            if outcome != "ACQUIRED":
                products[eid][kind] = _not_attempted(url, kind)
                continue
            products[eid][kind] = fetch(url, Path(directory) / url.rsplit("/", 1)[-1], kind, deadline)
            order.append([eid, kind])
            res = products[eid][kind]["outcome"]
            if res != ops.OK:
                reason = products[eid][kind].get("reason")
                decided_by = {"exposure_id": eid, "kind": kind, "outcome": res, "reason": reason}
                if res == ops.ARCHIVE_UNAVAILABLE:
                    outcome = "ACQUISITION_UNAVAILABLE"
                    failure_class = "ACCESS_DENIED" if reason == "access_denied_persistent" else "ARCHIVE_UNAVAILABLE"
                else:
                    outcome, failure_class = "FAILED", ("PRODUCT_ABSENT" if res == ops.ABSENT else "INVALID_PRODUCT")
    required_done = clock()
    # ---- phase 2: optional Arm-B difference products, only after every required product is safely acquired
    for row in rows:
        eid = row["expid"]
        for kind in OPTIONAL_KINDS:
            url = urls[eid][kind]
            if outcome != "ACQUIRED":
                products[eid][kind] = _not_attempted(url, kind)
                continue
            products[eid][kind] = fetch(url, Path(directory) / url.rsplit("/", 1)[-1], kind, deadline)
            order.append([eid, kind])
    products = {eid: {k: products[eid][k] for k in KINDS} for eid in products}
    return {"outcome": outcome, "failure_class": failure_class, "decided_by": decided_by, "products": products,
            "request_order": order, "required_phase_wall_seconds": round(required_done - t0, 3),
            "wall_seconds": round(clock() - t0, 3), "budget_seconds": budget_seconds, "policy_sha256": ops.OPS.sha256(),
            "acquisition_order": ops.OPS.acquisition_order}


def difference_availability(provenance: dict) -> tuple[dict, dict]:
    """(exposure_id -> local path of every OK difference product, exposure_id -> Arm-B availability reason for the rest)."""
    paths, reasons = {}, {}
    for eid, entry in provenance["products"].items():
        d = entry["difference"]
        if d["outcome"] == ops.OK:
            paths[eid] = Path(d["path"])
        elif d.get("reason") == "access_denied_persistent":
            reasons[eid] = "access_denied"
        else:
            reasons[eid] = DIFF_REASON.get(d["outcome"], "missing")
    return paths, reasons
