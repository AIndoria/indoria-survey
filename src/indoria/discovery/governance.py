"""Pre-truth governance primitives for the prospective benchmark (no truth, scoring or acceptance imports).

* ``Audit``: append-only hash chain that is *recomputed* (not trusted) every time an existing log is opened.
* ``verify_runtime_identity``: one fail-closed verifier used immediately before ``execute`` and again before
  ``finalize`` may open truth.
* ``verify_runtime_environment``: the interpreter version, ``uv.lock`` and the installed versions of every numerical
  package that affects discovery or scoring must equal the freeze's ``runtime_environment`` (revision 6).
* One-shot guards for governed output directories; ``truth began`` (resumable truth collection) is distinct from
  ``terminal`` (revision 6).
* ``AttemptLedger``: the append-only, hash-chained execution-attempt history named by the authorisation record. It
  survives new output directories, so a prospective attempt that opened pixels can never be replaced silently.

Audit chain convention: event k is ``{"seq": k, "kind": ..., **fields, "chain": c_k}`` with
``c_0 = "0" * 64`` and ``c_k = SHA-256(c_{k-1} + canonical_json(event_k without "chain"))``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from indoria.discovery.config import FROZEN
from indoria.discovery.records import canonical, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[3]
ZERO_HASH = "0" * 64
MODULE_DIR = Path("src") / "indoria" / "discovery"
RUNNER = Path("tools") / "run_discovery_benchmark.py"
# any of these in the audit chain means pipeline truth has begun (the run is then in resumable truth collection, or later)
TRUTH_EVENT_KINDS = ("truth_gate_opening", "truth_resume", "truth_query", "truth_gate_refused", "truth_exposure_certified",
                     "truth_exposure_uncertified", "truth_collection_incomplete", "truth_terminalized_incomplete", "acceptance_committed")
# any of these in an output directory means a governed run already exists there
GOVERNED_STATE = ("audit.jsonl", "selection", "sealed", "metadata", "windows", "visual", "review", "adjudication", "truth", "EXECUTE-RECEIPT.json",
                  "EXECUTION-RECEIPT.json", "acceptance-result.json", "acceptance-result.json.pending", "serendipity-disposition.json", "FILE-HASHES.json",
                  "PRE-PIXEL-ATTEMPT.json", "ATTEMPT-ABORTED.json")
# numerical/runtime packages whose versions affect discovery, scoring or the governed transports (pinned by the freeze)
ENVIRONMENT_PACKAGES = ("numpy", "scipy", "astropy", "pyerfa", "astropy-iers-data", "sep", "pillow", "httpx")
ATTEMPT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{5,79}$")


class AuthorisationError(RuntimeError):
    pass


class RuntimeIdentityError(AuthorisationError):
    """The running code or configuration is not exactly what the freeze package pins."""


class AuditIntegrityError(RuntimeError):
    """The hash-chained audit log is malformed, edited, truncated or reordered."""


class ReviewGateError(RuntimeError):
    """finalize refused: the execute handoff, visual stage or human-review record is incomplete or inconsistent."""


class HandoffIntegrityError(ReviewGateError):
    """The execute -> review -> finalize handoff does not match the frozen identity or the audit prefix."""


class GovernedRunStateError(RuntimeError):
    """A governed run already exists in the target output directory (production runs are one-shot)."""


class TerminalStateError(RuntimeError):
    """The run is terminal (EXECUTION-RECEIPT.json exists); nothing may run again."""


class TruthStartedError(TerminalStateError):
    """Pipeline truth has begun: pre-truth stages (review, adjudication) are closed; only truth collection/terminalization remain."""


class AttemptLedgerError(AuthorisationError):
    """The execution-attempt ledger refuses this execute (attempt spent, completed, unacknowledged consumption, or invalid)."""


# ------------------------------------------------------------------------------------------ audit ----
def _chain(prev: str, body: dict) -> str:
    return sha256_text(prev + canonical(body))


def verify_audit_file(path: Path) -> tuple[int, str, list[dict]]:
    """Recompute the whole chain. Returns (events, chain_head, events). Raises AuditIntegrityError on any inconsistency."""
    path = Path(path)
    events, prev = [], ZERO_HASH
    if not path.exists():
        return 0, prev, events
    text = path.read_text()
    if text and not text.endswith("\n"):
        raise AuditIntegrityError("audit log does not end with a newline (truncated or edited)")
    for n, line in enumerate(text.splitlines(), start=1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditIntegrityError(f"audit line {n} is not valid JSON") from exc
        if not isinstance(event, dict) or not isinstance(event.get("chain"), str) or "kind" not in event:
            raise AuditIntegrityError(f"audit line {n} is malformed")
        if event.get("seq") != n:
            raise AuditIntegrityError(f"audit sequence is not contiguous at line {n} (found {event.get('seq')!r})")
        body = {k: v for k, v in event.items() if k != "chain"}
        try:
            expected = _chain(prev, body)
        except (TypeError, ValueError) as exc:
            raise AuditIntegrityError(f"audit event {n} cannot be canonicalised") from exc
        if expected != event["chain"]:
            raise AuditIntegrityError(f"audit hash chain broken at event {n}")
        prev = event["chain"]
        events.append(event)
    return len(events), prev, events


class Audit:
    """Append-only hash-chained event log used for the truth-separation proof (verified on open)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.n, self.prev, self._events = verify_audit_file(self.path)

    def event(self, kind: str, **fields) -> int:
        self.n += 1
        body = {"seq": self.n, "kind": kind, **fields}
        body["chain"] = _chain(self.prev, {k: v for k, v in body.items() if k != "chain"})
        self.prev = body["chain"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(body, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())  # crash semantics depend on durable events (pixels_opened, truth certification)
        self._events.append(json.loads(json.dumps(body, sort_keys=True)))
        return self.n

    def events(self) -> list[dict]:
        return list(self._events)

    def verify(self) -> tuple[int, str]:
        n, head, _ = verify_audit_file(self.path)
        if (n, head) != (self.n, self.prev):
            raise AuditIntegrityError("audit log changed underneath the open writer")
        return n, head


# ------------------------------------------------------------------------------- runtime identity ----
def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeIdentityError(f"git {' '.join(args)} failed in {repo}: {exc}") from exc


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_runtime_identity(package: dict, *, repo_root: Path | None = None) -> dict:
    """Fail-closed check that the running code is exactly the code pinned by the freeze package.

    1. git HEAD equals ``package["code"]["commit"]``;
    2. the compiled-in configuration SHA equals ``package["configuration"]["sha256"]``;
    3. ``tools/run_discovery_benchmark.py`` hashes to ``production_runner.entry_point_sha256``;
    4. every ``production_runner.modules`` entry hashes to its frozen SHA, is tracked by git, and no unlisted
       ``*.py`` file exists in ``src/indoria/discovery``;
    5. no tracked file under ``src``, ``tools``, ``configs`` or ``uv.lock`` differs from HEAD (staged or unstaged), so
       uncommitted edits cannot hide behind an unchanged HEAD;
    6. the operational policy SHA-256 equals ``operations_policy.sha256`` (revision 6);
    7. the runtime environment (interpreter, uv.lock, numerical package versions) equals ``runtime_environment``.
    """
    repo = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        frozen_commit = package["code"]["commit"]
        frozen_config = package["configuration"]["sha256"]
        runner_sha = package["production_runner"]["entry_point_sha256"]
        modules = package["production_runner"]["modules"]
    except (KeyError, TypeError) as exc:
        raise RuntimeIdentityError(f"freeze package lacks a pinned runtime identity field: {exc}") from exc
    if not isinstance(modules, dict) or not modules:
        raise RuntimeIdentityError("freeze package pins no production modules")
    head = _git(repo, "rev-parse", "HEAD").strip()
    if head != frozen_commit:
        raise RuntimeIdentityError(f"checked-out code {head} is not the frozen commit {frozen_commit}")
    if FROZEN.sha256() != frozen_config:
        raise RuntimeIdentityError("code configuration differs from the frozen configuration")
    runner = repo / RUNNER
    if not runner.exists() or _sha_file(runner) != runner_sha:
        raise RuntimeIdentityError("production entry point differs from the frozen entry point")
    module_dir = repo / MODULE_DIR
    tracked = set(_git(repo, "ls-files", "--", str(MODULE_DIR), str(RUNNER)).splitlines())
    if str(RUNNER) not in tracked:
        raise RuntimeIdentityError("production entry point is not tracked by git")
    for name, frozen in sorted(modules.items()):
        path = module_dir / name
        if not path.exists() or _sha_file(path) != frozen:
            raise RuntimeIdentityError(f"pinned module {name} differs from its frozen SHA-256")
        if str(MODULE_DIR / name) not in tracked:
            raise RuntimeIdentityError(f"pinned module {name} is not tracked by git")
    extra = sorted(p.name for p in module_dir.glob("*.py") if p.name not in modules)
    if extra:
        raise RuntimeIdentityError(f"modules present that the freeze package does not pin: {extra}")
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no", "--", "src", "tools", "configs", "uv.lock").strip()
    if dirty:
        raise RuntimeIdentityError(f"tracked frozen code is modified relative to HEAD:\n{dirty}")
    from indoria.discovery.operations import OPS

    if package.get("operations_policy", {}).get("sha256") != OPS.sha256():
        raise RuntimeIdentityError("operational policy (retry/backoff/timeouts) differs from the frozen policy")
    env = verify_runtime_environment(package, repo_root=repo)
    return {"git_head": head, "configuration_sha256": frozen_config, "entry_point_sha256": runner_sha, "modules_verified": len(modules),
            "runtime_environment": env}


def current_runtime_environment(repo_root: Path | None = None) -> dict:
    """The runtime identity the freeze pins: interpreter, uv.lock and every numerical package version."""
    from importlib import metadata as md

    repo = Path(repo_root) if repo_root is not None else REPO_ROOT
    lock = repo / "uv.lock"
    packages = {}
    for name in ENVIRONMENT_PACKAGES:
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    return {"python_implementation": sys.implementation.name, "python_version": platform.python_version(),
            "uv_lock_sha256": _sha_file(lock) if lock.exists() else None, "packages": packages}


def verify_runtime_environment(package: dict, *, repo_root: Path | None = None) -> dict:
    """Fail closed unless the interpreter, uv.lock and every pinned package version equal the freeze."""
    pinned = package.get("runtime_environment")
    if not isinstance(pinned, dict) or not {"python_version", "uv_lock_sha256", "packages", "python_implementation"} <= set(pinned):
        raise RuntimeIdentityError("freeze package lacks a pinned runtime_environment")
    current = current_runtime_environment(repo_root)
    if pinned["uv_lock_sha256"] is None or current["uv_lock_sha256"] != pinned["uv_lock_sha256"]:
        raise RuntimeIdentityError("uv.lock differs from the frozen lockfile (or is missing)")
    for key in ("python_implementation", "python_version"):
        if current[key] != pinned[key]:
            raise RuntimeIdentityError(f"interpreter {key} {current[key]} differs from the frozen {pinned[key]}")
    if set(pinned["packages"]) != set(ENVIRONMENT_PACKAGES):
        raise RuntimeIdentityError("freeze package pins a different numerical package set")
    bad = sorted(n for n in ENVIRONMENT_PACKAGES if pinned["packages"][n] is None or current["packages"][n] != pinned["packages"][n])
    if bad:
        raise RuntimeIdentityError(f"installed package versions differ from the freeze: {[(n, current['packages'][n], pinned['packages'][n]) for n in bad]}")
    return current


def assert_imported_from_repo(repo_root: Path | None = None) -> None:
    """The interpreter must be importing the pinned source tree, not another installed copy."""
    repo = Path(repo_root) if repo_root is not None else REPO_ROOT
    here = Path(__file__).resolve().parent
    if here != (repo / MODULE_DIR).resolve():
        raise RuntimeIdentityError(f"indoria.discovery is imported from {here}, not from the pinned tree {repo / MODULE_DIR}")


def load_freeze(freeze_path: Path, authorisation_path: Path | None, *, offline_fixture: bool, repo_root: Path | None = None,
                enforce_identity: bool | None = None) -> tuple[dict, str]:
    text = Path(freeze_path).read_text()
    freeze_sha = hashlib.sha256(text.encode()).hexdigest()
    package = json.loads(text)
    if package["configuration"]["sha256"] != FROZEN.sha256():
        raise RuntimeIdentityError("code configuration differs from the frozen configuration")
    if not offline_fixture:
        if authorisation_path is None or not Path(authorisation_path).exists():
            raise AuthorisationError("no execution authorisation record")
        auth = json.loads(Path(authorisation_path).read_text())
        if auth.get("freeze_sha256") != freeze_sha or auth.get("execution_authorised") is not True:
            raise AuthorisationError("authorisation record does not authorise this exact freeze package")
        validate_authorisation_attempt(auth)
    if (not offline_fixture) if enforce_identity is None else enforce_identity:
        verify_runtime_identity(package, repo_root=repo_root)
    return package, freeze_sha


# ---------------------------------------------------------------------------------- one-shot guards ----
def assert_fresh_output_dir(out: Path) -> None:
    """A production execute must start from a directory that holds no governed state (no implicit resume)."""
    out = Path(out)
    if not out.exists():
        return
    if not out.is_dir():
        raise GovernedRunStateError(f"{out} exists and is not a directory")
    present = sorted(p.name for p in out.iterdir())
    if present:
        raise GovernedRunStateError(f"output directory already holds governed run state {present}; production runs are one-shot and never resumed")


def assert_not_terminal(out: Path, events: list[dict] | None = None) -> None:
    """Refuses once the run is terminal (EXECUTION-RECEIPT.json). Truth having begun is NOT terminal (revision 6)."""
    out = Path(out)
    if (out / "EXECUTION-RECEIPT.json").exists():
        raise TerminalStateError("EXECUTION-RECEIPT.json already exists: this run is terminal")


def truth_started(events: list[dict]) -> bool:
    return any(e["kind"] in TRUTH_EVENT_KINDS for e in events)


def assert_pre_truth(out: Path, events: list[dict]) -> None:
    """Pre-truth stages (review, adjudication) refuse once the run is terminal or pipeline truth has begun."""
    assert_not_terminal(out, events)
    if truth_started(events):
        raise TruthStartedError("pipeline truth has begun for this run: pre-truth review and adjudication records are closed")


# ------------------------------------------------------------------------------ attempt ledger ----
def validate_authorisation_attempt(auth: dict) -> None:
    """A production authorisation must name a unique execution attempt and an absolute ledger path (revision 6)."""
    aid, ledger = auth.get("execution_attempt_id"), auth.get("attempt_ledger")
    if not isinstance(aid, str) or not ATTEMPT_ID_PATTERN.match(aid):
        raise AuthorisationError("authorisation record lacks a valid execution_attempt_id")
    if not isinstance(ledger, str) or not Path(ledger).is_absolute():
        raise AuthorisationError("authorisation record lacks an absolute attempt_ledger path")
    ack = auth.get("acknowledges_consumed_attempts", [])
    if not isinstance(ack, list) or not all(isinstance(x, str) for x in ack) or aid in ack:
        raise AuthorisationError("acknowledges_consumed_attempts must be a list of other attempt IDs")


ATTEMPT_STATES = ("NEW", "PRE_PIXEL", "SPENT", "EXECUTED", "SHORTFALL")


class AttemptLedger:
    """Append-only, hash-chained (same convention as ``Audit``) history of prospective execution attempts.

    Events: ``attempt_try_started``, ``attempt_pre_pixel_ended``, ``attempt_selection_shortfall``, ``attempt_pixels_opened``,
    ``attempt_execute_completed``, ``attempt_aborted_spent``, ``attempt_finalized``. ``pixels_opened`` becomes true for an
    attempt at the moment ``attempt_pixels_opened`` is durably appended; execute appends it before the first benchmark
    product request is issued, so no pixel is ever requested by an attempt the ledger does not mark as spent."""

    def __init__(self, path: Path):
        self.audit = Audit(Path(path))

    def events(self, attempt_id: str | None = None) -> list[dict]:
        ev = self.audit.events()
        return [e for e in ev if attempt_id is None or e.get("attempt_id") == attempt_id]

    def append(self, kind: str, attempt_id: str, **fields) -> int:
        return self.audit.event(kind, attempt_id=attempt_id, **fields)

    def head(self) -> dict:
        return {"events": self.audit.n, "chain_head": self.audit.prev}

    def state(self, attempt_id: str) -> str:
        kinds = [e["kind"] for e in self.events(attempt_id)]
        if not kinds:
            return "NEW"
        if "attempt_execute_completed" in kinds:
            return "EXECUTED"
        if "attempt_pixels_opened" in kinds or "attempt_aborted_spent" in kinds:
            return "SPENT"
        if "attempt_selection_shortfall" in kinds:
            return "SHORTFALL"
        return "PRE_PIXEL"

    def tries(self, attempt_id: str) -> int:
        return sum(1 for e in self.events(attempt_id) if e["kind"] == "attempt_try_started")

    def consumed_attempts(self, freeze_sha: str) -> list[str]:
        """Attempts under this freeze that opened benchmark pixels (spent, aborted or executed)."""
        ids = sorted({e["attempt_id"] for e in self.events() if e.get("freeze_sha256") == freeze_sha and e["kind"] == "attempt_try_started"})
        return [a for a in ids if self.state(a) in ("SPENT", "EXECUTED")]

    def check_execute_allowed(self, attempt_id: str, freeze_sha: str, acknowledged: list[str]) -> str:
        state = self.state(attempt_id)
        if state not in ("NEW", "PRE_PIXEL"):
            raise AttemptLedgerError(f"execution attempt {attempt_id} is {state}: a prospective attempt that opened pixels or ended "
                                     "can never be re-executed; a new attempt needs a new authorisation acknowledging the consumed sample")
        foreign = [e for e in self.events(attempt_id) if e.get("freeze_sha256") not in (None, freeze_sha)]
        if foreign:
            raise AttemptLedgerError(f"execution attempt {attempt_id} belongs to a different freeze package")
        unack = [a for a in self.consumed_attempts(freeze_sha) if a != attempt_id and a not in acknowledged]
        if unack:
            raise AttemptLedgerError(f"benchmark pixels under this freeze were already consumed by attempts {unack}; the authorisation must "
                                     "acknowledge them explicitly (acknowledges_consumed_attempts)")
        return state


def ledger_for_execute(auth: dict | None, attempt: dict | None, out: Path) -> tuple[AttemptLedger | None, str | None, list[str]]:
    """(ledger, attempt_id, acknowledged) from a production authorisation or an explicit offline ``attempt`` dict."""
    src = auth if auth is not None else attempt
    if src is None:
        return None, None, []
    ledger_path = Path(src["attempt_ledger"]).resolve()
    out_res = Path(out).resolve()
    if ledger_path == out_res or out_res in ledger_path.parents:
        raise AttemptLedgerError("the attempt ledger must live outside the run output directory")
    return AttemptLedger(ledger_path), src["execution_attempt_id"], list(src.get("acknowledges_consumed_attempts", []))
