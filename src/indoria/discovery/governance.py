"""Pre-truth governance primitives for the prospective benchmark (no truth, scoring or acceptance imports).

* ``Audit``: append-only hash chain that is *recomputed* (not trusted) every time an existing log is opened.
* ``verify_runtime_identity``: one fail-closed verifier used immediately before ``execute`` and again before
  ``finalize`` may open truth.
* One-shot guards for governed output directories.

Audit chain convention: event k is ``{"seq": k, "kind": ..., **fields, "chain": c_k}`` with
``c_0 = "0" * 64`` and ``c_k = SHA-256(c_{k-1} + canonical_json(event_k without "chain"))``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from indoria.discovery.config import FROZEN
from indoria.discovery.records import canonical, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[3]
ZERO_HASH = "0" * 64
MODULE_DIR = Path("src") / "indoria" / "discovery"
RUNNER = Path("tools") / "run_discovery_benchmark.py"
TRUTH_EVENT_KINDS = ("truth_gate_opening", "truth_query", "truth_gate_refused")
# any of these in an output directory means a governed run already exists there
GOVERNED_STATE = ("audit.jsonl", "selection", "sealed", "metadata", "windows", "visual", "review", "truth", "EXECUTE-RECEIPT.json",
                  "EXECUTION-RECEIPT.json", "acceptance-result.json", "serendipity-disposition.json", "FILE-HASHES.json")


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
    """The run already opened truth or finalized; finalize may not run again."""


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
    5. no tracked file under ``src``, ``tools`` or ``configs`` differs from HEAD (staged or unstaged), so uncommitted edits
       cannot hide behind an unchanged HEAD.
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
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no", "--", "src", "tools", "configs").strip()
    if dirty:
        raise RuntimeIdentityError(f"tracked frozen code is modified relative to HEAD:\n{dirty}")
    return {"git_head": head, "configuration_sha256": frozen_config, "entry_point_sha256": runner_sha, "modules_verified": len(modules)}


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
    out = Path(out)
    for name in ("EXECUTION-RECEIPT.json", "acceptance-result.json"):
        if (out / name).exists():
            raise TerminalStateError(f"{name} already exists: this run is terminal and truth is not queried again")
    if events and any(e["kind"] in TRUTH_EVENT_KINDS for e in events):
        raise TerminalStateError("the audit log shows truth was already opened for this run; finalize is one-shot")
