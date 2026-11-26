"""Frozen operational policy (revision 6): network retry/backoff, availability taxonomy, process timeouts.

None of these values is a scientific threshold. They decide how the governed run waits for, retries and classifies
archive/network conditions, and how long a worker process may live. The detector configuration
(``config.FrozenBenchmarkConfig``) is unchanged; this policy has its own canonical SHA-256, pinned by the freeze.

Retry schedule: attempt k (1-based) that fails retryably is followed by a sleep of
``min(initial_delay_seconds * backoff_factor ** (k - 1), max_delay_seconds)`` seconds, for k < max_attempts.
There is no jitter. The schedule is a pure function of the policy, so it is reproducible and auditable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

SCHEMA = "indoria-discovery-operations-policy-v1"

# HTTP statuses that indicate a transient archive/network condition (retried, then ARCHIVE_UNAVAILABLE)
RETRYABLE_STATUSES = (408, 425, 429, 500, 502, 503, 504)
# HTTP statuses that mean the product genuinely does not exist for anonymous public access
ABSENT_STATUSES = (403, 404, 410)

# ----- product-level acquisition outcomes (acquired-products.json "outcome")
OK = "OK"
ABSENT = "ABSENT"  # 403/404/410 after a definitive answer: the product genuinely does not exist
ARCHIVE_UNAVAILABLE = "ARCHIVE_UNAVAILABLE"  # retryable status / transport error after the frozen policy, or budget exhausted
INVALID = "INVALID"  # non-retryable unexpected status, oversize body, disallowed host: a pipeline/acquisition defect
NOT_ATTEMPTED = "NOT_ATTEMPTED"  # the window outcome was already decided by an earlier science/mask product
PRODUCT_OUTCOMES = (OK, ABSENT, ARCHIVE_UNAVAILABLE, INVALID, NOT_ATTEMPTED)

# ----- window/arm failure classes (sealed payload "failure.class"); only ARCHIVE_UNAVAILABLE is non-scientific
FAILURE_CLASSES = {
    "ARCHIVE_UNAVAILABLE": "infrastructure: science/mask product unavailable after the frozen retry policy (ACQUISITION_UNAVAILABLE, never FAILED)",
    "PRODUCT_ABSENT": "a metadata-listed science/mask product does not exist (deterministic; recurs on retry; FAILED)",
    "INVALID_PRODUCT": "malformed/oversize product or non-retryable unexpected archive answer (FAILED)",
    "PROCESSING_FAILURE": "deterministic preparation/registration failure on valid products (FAILED)",
    "SOFTWARE_ERROR": "untyped exception in pipeline code (FAILED)",
    "CAPACITY_FAILURE": "typed linker/tiling capacity limit (FAILED; also a P4 violation)",
    "WORKER_TIMEOUT": "the window worker exceeded the frozen parent timeout and was killed (FAILED; also a P4 violation)",
    "WORKER_CRASH": "the window worker exited non-zero without sealing (FAILED)",
}
CAPACITY_CLASSES = ("CAPACITY_FAILURE", "WORKER_TIMEOUT")


@dataclass(frozen=True)
class RetryPolicy:
    name: str
    max_attempts: int
    initial_delay_seconds: float
    backoff_factor: float
    max_delay_seconds: float
    request_timeout_seconds: float
    retryable_statuses: tuple[int, ...] = RETRYABLE_STATUSES
    jitter: str = "none"

    def delay_after(self, attempt: int) -> float:
        """Sleep after failed attempt ``attempt`` (1-based) when another attempt follows."""
        return float(min(self.initial_delay_seconds * self.backoff_factor ** (attempt - 1), self.max_delay_seconds))

    def schedule(self) -> list[float]:
        return [self.delay_after(k) for k in range(1, self.max_attempts)]


@dataclass(frozen=True)
class OperationsPolicy:
    schema: str = SCHEMA
    irsa_products: RetryPolicy = field(default_factory=lambda: RetryPolicy("irsa-ibe-products", 6, 5.0, 2.0, 120.0, 180.0))
    irsa_tap_metadata: RetryPolicy = field(default_factory=lambda: RetryPolicy("irsa-tap-metadata", 6, 10.0, 2.0, 300.0, 900.0))
    skybot_truth: RetryPolicy = field(default_factory=lambda: RetryPolicy("imcce-skybot-conesearch", 4, 5.0, 3.0, 60.0, 90.0))
    # per-window archive acquisition wall budget; once exhausted no further request is started and every remaining
    # product is ARCHIVE_UNAVAILABLE (reason budget_exhausted). Acquisition time is reported separately from P4 compute.
    window_acquisition_budget_seconds: float = 2400.0
    # parent-side worker timeout: above acquisition budget + the frozen P4 per-window wall limit (3600 s) + 600 s margin
    window_worker_timeout_seconds: float = 6600.0
    visual_worker_timeout_seconds: float = 3600.0
    absent_statuses: tuple[int, ...] = ABSENT_STATUSES

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


OPS = OperationsPolicy()


class TransportFailure(RuntimeError):
    """A request that produced no HTTP status (connect/read timeout, reset, DNS); always retryable."""


def run_with_policy(request, policy: RetryPolicy, *, sleep, clock=None, deadline: float | None = None) -> dict:
    """Execute ``request() -> (status, body)`` under ``policy``. Never raises for network conditions.

    Returns ``{"outcome", "status", "body", "attempts": [...]}`` where outcome is OK (200), ABSENT, ARCHIVE_UNAVAILABLE
    or INVALID. Each attempt records its number, status or transport error, and the sleep that followed it. ``deadline``
    (a ``clock()`` value) stops further attempts; remaining work is ARCHIVE_UNAVAILABLE with reason budget_exhausted."""
    attempts: list[dict] = []
    for k in range(1, policy.max_attempts + 1):
        if deadline is not None and clock is not None and clock() >= deadline:
            return {"outcome": ARCHIVE_UNAVAILABLE, "status": None, "body": None, "attempts": attempts, "reason": "budget_exhausted"}
        rec: dict = {"attempt": k}
        try:
            status, body = request()
        except TransportFailure as err:
            rec["error"] = str(err)[:300]
            status, body = None, None
        rec["status"] = status
        if status == 200:
            attempts.append(rec)
            return {"outcome": OK, "status": 200, "body": body, "attempts": attempts}
        if status in OPS.absent_statuses:
            attempts.append(rec)
            return {"outcome": ABSENT, "status": status, "body": None, "attempts": attempts}
        if status is not None and status not in policy.retryable_statuses:
            attempts.append(rec)
            return {"outcome": INVALID, "status": status, "body": None, "attempts": attempts, "reason": f"non_retryable_http_{status}"}
        if k < policy.max_attempts:
            rec["sleep_after_seconds"] = policy.delay_after(k)
            attempts.append(rec)
            sleep(policy.delay_after(k))
        else:
            attempts.append(rec)
    return {"outcome": ARCHIVE_UNAVAILABLE, "status": attempts[-1].get("status") if attempts else None, "body": None, "attempts": attempts,
            "reason": "retries_exhausted"}
