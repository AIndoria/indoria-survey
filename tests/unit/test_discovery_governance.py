"""Revision-4 governance: runtime identity at execute and finalize, cryptographic execute -> review -> finalize handoff,
audit-chain verification, one-shot/terminal semantics and the pre-truth import boundary. Synthetic data only; no network."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from discovery_synthetic import seal_empty_adjudication
from test_discovery_execution import NO_EXCLUSIONS, RULE, _execute, _fixture, _freeze, _skybot

from indoria.discovery import adjudication, execution, finalization, governance, review
from indoria.discovery.config import FROZEN
from indoria.discovery.governance import (
    Audit,
    AuditIntegrityError,
    GovernedRunStateError,
    HandoffIntegrityError,
    RuntimeIdentityError,
    TerminalStateError,
    verify_audit_file,
    verify_runtime_identity,
)
from indoria.discovery.window_exec import ImmutableOutputError, write_text

REAL = Path(__file__).resolve().parents[2]
FORBIDDEN_LAST = ("truth", "truth_provider", "scoring", "acceptance", "sealing", "metrics", "serendipity", "finalization")
GIT = ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false"]


# ------------------------------------------------------------------------------------ helpers ----
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def make_repo(root: Path) -> Path:
    """A throwaway git repository that mirrors the pinned files (the real tree may be dirty during development)."""
    repo = root / "repo"
    (repo / "src" / "indoria" / "discovery").mkdir(parents=True)
    (repo / "tools").mkdir()
    (repo / "configs").mkdir()
    for p in (REAL / "src" / "indoria" / "discovery").glob("*.py"):
        shutil.copy(p, repo / "src" / "indoria" / "discovery" / p.name)
    shutil.copy(REAL / "tools" / "run_discovery_benchmark.py", repo / "tools" / "run_discovery_benchmark.py")
    shutil.copy(REAL / "uv.lock", repo / "uv.lock")
    (repo / "src" / "indoria" / "other.py").write_text("X = 1\n")
    (repo / "configs" / "c.toml").write_text("a = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fixture")
    return repo


def package_for(repo: Path) -> dict:
    from indoria.discovery.operations import OPS

    return {"configuration": {"sha256": FROZEN.sha256()}, "code": {"commit": _git(repo, "rev-parse", "HEAD")},
            "selection": {"exclusion_manifest_sha256": "e"}, "operations_policy": {"sha256": OPS.sha256()},
            "runtime_environment": governance.current_runtime_environment(repo),
            "production_runner": {"entry_point_sha256": _sha(repo / "tools" / "run_discovery_benchmark.py"),
                                  "modules": {p.name: _sha(p) for p in sorted((repo / "src" / "indoria" / "discovery").glob("*.py"))}}}


def write_freeze(path: Path, package: dict) -> Path:
    path.write_text(json.dumps(package, sort_keys=True))
    return path


class Counting:
    """Truth-transport double that counts every call: refusals must leave it at zero."""

    def __init__(self, exposures):
        self.inner, self.calls = _skybot(exposures), 0

    def __call__(self, url, params):
        self.calls += 1
        return self.inner(url, params)


def kinds(out: Path) -> list[str]:
    return [json.loads(x)["kind"] for x in (out / "audit.jsonl").read_text().splitlines()]


def assert_no_truth(out: Path, counter: Counting):
    assert counter.calls == 0 and not (out / "truth").exists() and not (out / "acceptance-result.json").exists()
    assert "truth_query" not in kinds(out) and "truth_gate_opening" not in kinds(out)


def _cheap_copy(src, dst):
    """Copy every text/JSON file (tests tamper with them); hard-link binary products to save disk."""
    if not str(src).endswith((".fits", ".fz", ".png", ".gif", ".zip")):  # JSON/JSONL are tamper targets: always real copies
        return shutil.copy2(src, dst)
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def clone(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, symlinks=True, copy_function=_cheap_copy)
    return dst


def rewrite(path: Path, text: str):
    if path.exists():
        path.unlink()  # never write through a shared inode
    path.write_text(text)


EXECUTE_SCRIPT = textwrap.dedent("""
    import json, sys
    from pathlib import Path
    cfg = json.load(open(sys.argv[1]))
    from indoria.discovery import execution, governance
    from indoria.discovery.selection import SelectionRule
    governance.LEDGER_ROOT = Path(cfg["ledger_root"])  # the fresh interpreter must not read the real account ledgers
    body = open(cfg["body"], "rb").read()
    rule = SelectionRule(**cfg["rule"])
    rule = SelectionRule(date_start_utc=rule.date_start_utc, date_end_utc=rule.date_end_utc, n_windows=rule.n_windows,
                         galactic_targets=tuple(cfg["rule"]["galactic_targets"]), max_abs_ecliptic_latitude_deg=90.0)
    receipt = execution.run_execute(Path(cfg["out"]), Path(cfg["freeze"]), None, metadata_transport=lambda u, p: (200, body),
                                    exposure_exclusions=cfg["exclusions"], offline_fixture_root=Path(cfg["products"]), rule=rule,
                                    blind_review=cfg["blind_review"], repo_root=Path(cfg["repo"]), enforce_identity=True)
    bad = [m for m in sys.modules if m.startswith("indoria.discovery.") and m.rsplit(".", 1)[-1] in %r]
    other = [m for m in sys.modules if ("truth" in m or "skybot" in m.lower() or m.startswith(("indoria.benchmark", "indoria.phase05")))]
    print(json.dumps({"state": receipt["state"], "bad": bad, "other": other}))
""" % (FORBIDDEN_LAST,))


def execute_in_fresh_interpreter(tmp: Path, name: str, *, blind_review: bool, repo: Path, freeze: Path, products: Path, body: bytes) -> tuple[Path, dict]:
    out = tmp / name
    (tmp / f"{name}.body").write_bytes(body)
    cfg = {"out": str(out), "freeze": str(freeze), "products": str(products), "body": str(tmp / f"{name}.body"), "repo": str(repo), "blind_review": blind_review,
           "exclusions": NO_EXCLUSIONS, "ledger_root": str(governance.LEDGER_ROOT), "rule": {"date_start_utc": RULE.date_start_utc, "date_end_utc": RULE.date_end_utc, "n_windows": RULE.n_windows,
                                                 "galactic_targets": list(RULE.galactic_targets)}}
    (tmp / f"{name}.json").write_text(json.dumps(cfg))
    (tmp / "run_exec.py").write_text(EXECUTE_SCRIPT)
    proc = subprocess.run([sys.executable, str(tmp / "run_exec.py"), str(tmp / f"{name}.json")], capture_output=True, text=True, cwd=REAL)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return out, json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One identity-enforced execute (run in a fresh interpreter) plus a second, different execution for transplant tests."""
    tmp = tmp_path_factory.mktemp("gov")
    exposures, products, body = _fixture(tmp)
    repo = make_repo(tmp)
    freeze = write_freeze(tmp / "freeze.json", package_for(repo))
    out, report = execute_in_fresh_interpreter(tmp, "main", blind_review=True, repo=repo, freeze=freeze, products=products, body=body)
    other, _ = execute_in_fresh_interpreter(tmp, "other", blind_review=False, repo=repo, freeze=freeze, products=products, body=body)
    pre_adjudication = clone(out, tmp / "main-pre-adjudication")  # execute done, nothing sealed after it yet
    for run in (out, other):  # the production flow: execute -> (review) -> adjudicate seal (explicit empty) -> finalize
        seal_empty_adjudication(run, freeze, repo_root=repo)
    return {"tmp": tmp, "exposures": exposures, "products": products, "body": body, "repo": repo, "freeze": freeze, "out": out, "other": other, "report": report, "pre": pre_adjudication}


def fin(world, out, *, freeze=None, repo=None, counter=None, **kw):
    counter = counter or Counting(world["exposures"])
    return finalization.finalize(out, counter, freeze_path=freeze or world["freeze"], repo_root=repo or world["repo"], **kw), counter


def refused(world, tmp_path, mutate, exc=(execution.ReviewGateError, execution.AuthorisationError, AuditIntegrityError), *, waive=True, freeze=None, repo=None):
    """Clone the executed run, apply a tamper, and prove finalize refuses with zero truth-provider invocations."""
    out = clone(world["out"], tmp_path / "run")
    if waive:
        review.waive_review(out, reviewer="t", reason="governance test")
    counter = Counting(world["exposures"])
    state = mutate(out) if mutate else None
    with pytest.raises(exc):
        finalization.finalize(out, counter, freeze_path=(state or {}).get("freeze", freeze or world["freeze"]), repo_root=(state or {}).get("repo", repo or world["repo"]))
    assert_no_truth(out, counter)
    return out


# ============================================== 5. import boundary (actual execute command path) ====
def test_execute_in_a_fresh_interpreter_loads_no_truth_scoring_acceptance_or_gate_modules(world):
    assert world["report"]["state"] == "VISUAL_PRODUCTS_READY"
    assert world["report"]["bad"] == [] and world["report"]["other"] == [], world["report"]


def test_production_execute_cli_path_loads_no_truth_modules_and_verifies_identity_first(world, tmp_path):
    """tools/run_discovery_benchmark.py execute: real CLI entry (shortfall path: the frozen rule with a fixture domain finds too little in the 2025 fixture)."""
    repo = make_repo(tmp_path)
    package = package_for(repo)
    import dataclasses

    from indoria.discovery import exclusions
    from indoria.discovery.selection import SelectionRule

    manifest = {"exposure_ids": [], "field_nights": []}
    manifest["sha256"] = exclusions.digest(manifest)
    package["selection"]["exclusion_manifest_sha256"] = manifest["sha256"]
    package["selection"]["rule"] = json.loads(json.dumps(dataclasses.asdict(SelectionRule())))
    freeze = write_freeze(tmp_path / "freeze.json", package)
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"freeze_sha256": _sha(freeze), "execution_authorised": True, "execution_attempt_id": "cli-test-attempt-0001"}))
    (tmp_path / "exclusions.json").write_text(json.dumps(manifest))
    (tmp_path / "release.json").write_text(json.dumps({"source_url": "https://www.ztf.caltech.edu/ztf-public-releases.html", "release_identifier": "synthetic",
                                                       "retrieved_utc": "2026-12-08", "document_sha256": "ab" * 32, "coverage_through_utc": "2026-12-31",
                                                       "products": ["single_exposure_science_images", "single_exposure_metadata"]}))
    (tmp_path / "body.csv").write_bytes(world["body"])
    script = textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        sys.path.insert(0, {str(REAL / "tools")!r})
        import run_discovery_benchmark as tool
        from indoria.discovery import governance
        governance.REPO_ROOT = Path({str(repo)!r})
        governance.LEDGER_ROOT = Path({str(tmp_path / "ledgers")!r})
        governance.assert_imported_from_repo = lambda repo_root=None: None
        body = open({str(tmp_path / "body.csv")!r}, "rb").read()
        calls = []
        tool.tap_transport = lambda url, params: calls.append(1) or (200, body)
        from functools import partial
        from indoria.discovery import execution, selection
        argv = ["execute", "--freeze", {str(freeze)!r}, "--authorisation", {str(auth)!r}, "--exclusions", {str(tmp_path / "exclusions.json")!r}, "--out", {str(tmp_path / "cli-out")!r}, "--release-record", {str(tmp_path / "release.json")!r}]
        from datetime import datetime
        class Clock(datetime):  # a fixed day before the first checkpoint is due
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 12, 8, tzinfo=tz)
        execution.datetime = Clock
        try:  # revision 11: authorised and identity-verified, but no checkpoint is due: no query, no ledger entry, no output
            tool.main(argv)
            raise SystemExit("a checkpoint that is not due was not refused")
        except selection.CheckpointNotAvailable:
            assert not calls and not Path({str(tmp_path / "ledgers")!r}).exists() and not Path({str(tmp_path / "cli-out")!r}).exists()
        execution.rule_from_freeze = lambda frozen: selection.SelectionRule(date_start_utc="2025-11-01", date_end_utc="2025-11-30")
        rc = tool.main(argv)
        bad = [m for m in sys.modules if m.startswith("indoria.discovery.") and m.rsplit(".", 1)[-1] in {FORBIDDEN_LAST!r}]
        other = [m for m in sys.modules if "truth" in m or "skybot" in m.lower() or m.startswith("indoria.benchmark")]
        print(json.dumps({{"rc": rc, "bad": bad, "other": other}}))
    """)
    (tmp_path / "cli.py").write_text(script)
    proc = subprocess.run([sys.executable, str(tmp_path / "cli.py")], capture_output=True, text=True, cwd=REAL)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report == {"rc": 0, "bad": [], "other": []}
    assert json.loads((tmp_path / "cli-out" / "EXECUTION-RECEIPT.json").read_text())["status"] == "SELECTION_SHORTFALL_INCONCLUSIVE"
    kinds_seen = kinds(tmp_path / "cli-out")
    assert "truth_query" not in kinds_seen and kinds_seen[0] == "start"
    ledger = governance.AttemptLedger(tmp_path / "ledgers" / _sha(freeze) / governance.LEDGER_FILE, _sha(freeze))  # the canonical ledger, not a chosen one
    assert [e["kind"] for e in ledger.audit.events()] == ["ledger_genesis", "attempt_try_started", "attempt_selection_shortfall"]


def test_execution_module_ast_has_no_truth_side_imports():
    import ast

    for name in ("execution.py", "governance.py", "adjudication.py"):
        tree = ast.parse((REAL / "src" / "indoria" / "discovery" / name).read_text())
        imported = {n.module.rsplit(".", 1)[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert not (imported & {*FORBIDDEN_LAST, "TruthGate", "SkybotTruthProvider", "default_transport"}), name


# ============================================================ 1. runtime identity (unit) ====
def _tamper_cases():
    def edit_module(repo):
        (repo / "src/indoria/discovery/review.py").write_text((repo / "src/indoria/discovery/review.py").read_text() + "\n# edit\n")

    def edit_runner(repo):
        (repo / "tools/run_discovery_benchmark.py").write_text((repo / "tools/run_discovery_benchmark.py").read_text() + "\n# edit\n")

    def edit_other_tracked(repo):
        (repo / "src/indoria/other.py").write_text("X = 2\n")

    def stage_edit(repo):
        edit_other_tracked(repo)
        _git(repo, "add", "-A")

    def new_commit(repo):
        (repo / "configs/c.toml").write_text("a = 2\n")
        _git(repo, "commit", "-q", "-am", "move HEAD")

    def extra_module(repo):
        (repo / "src/indoria/discovery/extra.py").write_text("Y = 1\n")

    def edit_configs(repo):
        (repo / "configs/c.toml").write_text("a = 9\n")

    return {"pinned-module-edit": edit_module, "runner-edit": edit_runner, "tracked-unpinned-edit": edit_other_tracked, "staged-edit": stage_edit,
            "head-moved": new_commit, "unpinned-extra-module": extra_module, "configs-edit": edit_configs}


def test_runtime_identity_accepts_the_pinned_tree_and_rejects_every_deviation(tmp_path):
    repo = make_repo(tmp_path / "ok")
    package = package_for(repo)
    assert verify_runtime_identity(package, repo_root=repo)["modules_verified"] == len(package["production_runner"]["modules"])
    for name, tamper in _tamper_cases().items():
        r = make_repo(tmp_path / name)
        pkg = package_for(r)
        tamper(r)
        with pytest.raises(RuntimeIdentityError):
            verify_runtime_identity(pkg, repo_root=r)
    bad_cfg = package_for(repo)
    bad_cfg["configuration"]["sha256"] = "0" * 64
    with pytest.raises(RuntimeIdentityError):
        verify_runtime_identity(bad_cfg, repo_root=repo)
    missing = package_for(repo)
    del missing["production_runner"]
    with pytest.raises(RuntimeIdentityError):
        verify_runtime_identity(missing, repo_root=repo)
    wrong_hash = package_for(repo)
    wrong_hash["production_runner"]["modules"]["review.py"] = "0" * 64
    with pytest.raises(RuntimeIdentityError):
        verify_runtime_identity(wrong_hash, repo_root=repo)


def test_uncommitted_edit_with_unchanged_head_is_rejected(tmp_path):
    repo = make_repo(tmp_path)
    package = package_for(repo)
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "src/indoria/discovery/serendipity.py").write_text("# altered\n")
    assert _git(repo, "rev-parse", "HEAD") == head  # HEAD alone would not notice
    with pytest.raises(RuntimeIdentityError, match="serendipity.py"):
        verify_runtime_identity(package, repo_root=repo)


def test_interpreter_must_import_the_pinned_tree():
    governance.assert_imported_from_repo(REAL)
    with pytest.raises(RuntimeIdentityError):
        governance.assert_imported_from_repo(REAL / "tools")


def test_execute_refuses_a_changed_pinned_module_before_any_metadata_or_network_work(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    for name, tamper in (("module", _tamper_cases()["pinned-module-edit"]), ("head", _tamper_cases()["head-moved"])):
        repo = make_repo(tmp_path / name)
        freeze = write_freeze(tmp_path / f"{name}-freeze.json", package_for(repo))
        tamper(repo)
        calls = []
        with pytest.raises(RuntimeIdentityError):
            execution.run_execute(tmp_path / f"{name}-out", freeze, None, metadata_transport=lambda u, p: calls.append(1) or (200, body), exposure_exclusions=NO_EXCLUSIONS,
                                  offline_fixture_root=products, rule=RULE, repo_root=repo, enforce_identity=True)
        assert calls == [] and not (tmp_path / f"{name}-out").exists()


# ======================================================== 1. runtime identity at finalize ====
@pytest.mark.parametrize("label,expected", [("pinned-module-edit", "differs from its frozen SHA-256"), ("head-moved", "not the frozen commit"),
                                            ("runner-edit", "entry point"), ("unpinned-extra-module", "do not pin|does not pin"),
                                            ("tracked-unpinned-edit", "modified relative to HEAD"), ("staged-edit", "modified relative to HEAD")])
def test_finalize_refuses_changed_code_with_zero_truth(world, tmp_path, label, expected):
    import re

    repo = tmp_path / "repo-copy"
    shutil.copytree(world["repo"], repo, symlinks=True)  # same HEAD and files as the frozen tree
    verify_runtime_identity(json.loads(world["freeze"].read_text()), repo_root=repo)  # pristine copy passes: the refusal below has one cause
    _tamper_cases()[label](repo)
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    counter = Counting(world["exposures"])
    with pytest.raises(execution.AuthorisationError, match=expected):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=repo)
    assert_no_truth(out, counter)
    reasons = [json.loads(x).get("reason", "") for x in (out / "audit.jsonl").read_text().splitlines()]
    assert any(re.search(expected, r) for r in reasons)


def test_finalize_rechecks_identity_immediately_before_truth_opens(world, tmp_path, monkeypatch):
    """Identity passes at the gate, then the code 'changes' before the provider is invoked: still zero truth queries."""
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    calls = []

    def flaky(package, repo_root=None):  # the gate's own check (governance.load_freeze) already passed; this is the second, pre-truth one
        calls.append(1)
        raise RuntimeIdentityError("code changed between the gate and the truth opening")

    monkeypatch.setattr(finalization, "verify_runtime_identity", flaky)
    counter = Counting(world["exposures"])
    with pytest.raises(RuntimeIdentityError, match="between the gate"):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert len(calls) == 1 and counter.calls == 0 and "truth_gate_opening" not in kinds(out) and not (out / "acceptance-result.json").exists()


def test_finalize_refuses_a_different_freeze_package(world, tmp_path):
    pkg = json.loads(world["freeze"].read_text())
    pkg["note"] = "a different freeze package"
    other = write_freeze(tmp_path / "other-freeze.json", pkg)
    refused(world, tmp_path, None, freeze=other)


def test_finalize_requires_the_runtime_identity_the_run_was_executed_under(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    counter = Counting(world["exposures"])
    r = make_repo(tmp_path / "moved")
    pkg = json.loads(world["freeze"].read_text())
    (r / "src/indoria/discovery/windows.py").write_text((r / "src/indoria/discovery/windows.py").read_text() + "\n# local edit\n")
    with pytest.raises(execution.AuthorisationError, match="windows.py|frozen commit"):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=r)
    assert_no_truth(out, counter)
    assert pkg["code"]["commit"]  # the freeze itself is untouched


def test_production_finalize_command_rejects_a_non_production_run(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    counter = Counting(world["exposures"])
    with pytest.raises(RuntimeIdentityError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"], require_production=True)  # receipt mode is offline_fixture
    assert_no_truth(out, counter)


# ========================================================== 2. execute -> review -> finalize handoff ====
def test_replacing_the_execute_receipt_refuses_with_zero_truth(world, tmp_path):
    def mutate(out):
        receipt = json.loads((out / "EXECUTE-RECEIPT.json").read_text())
        receipt["note"] = "replaced"
        rewrite(out / "EXECUTE-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True))
    out = refused(world, tmp_path, mutate)
    assert "execute-receipt.json" in " ".join(json.loads(x).get("reason", "") for x in (out / "audit.jsonl").read_text().splitlines()).lower()


def test_toggling_blind_review_requested_in_the_receipt_refuses(world, tmp_path):
    def mutate(out):
        receipt = json.loads((out / "EXECUTE-RECEIPT.json").read_text())
        receipt["blind_review_requested"] = not receipt["blind_review_requested"]
        rewrite(out / "EXECUTE-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True))
    refused(world, tmp_path, mutate)


def test_execute_receipt_and_visual_record_are_written_read_only(world):
    out = world["out"]
    for p in (out / "EXECUTE-RECEIPT.json", out / "visual" / "VISUAL-STAGE-RECORD.json", out / "selection" / "selection-manifest.json"):
        assert not p.stat().st_mode & 0o222, p
    with pytest.raises(ImmutableOutputError):
        write_text(out / "EXECUTE-RECEIPT.json", "{}")


def test_visual_stage_record_replaced_by_empty_object_refuses_even_with_every_arm_seal_intact(world, tmp_path):
    out = refused(world, tmp_path, lambda o: rewrite(o / "visual" / "VISUAL-STAGE-RECORD.json", "{}"))
    execution.verify_all_seals(out, json.loads((out / "selection" / "selection-manifest.json").read_text()))  # seals still verify


def test_visual_stage_record_with_forged_self_hash_but_wrong_identity_refuses(world, tmp_path):
    def mutate(out):
        p = out / "visual" / "VISUAL-STAGE-RECORD.json"
        record = json.loads(p.read_text())
        record["spec_sha256"] = "f" * 64
        record["record_sha256"] = execution.visual_record_digest(record)  # self-hash recomputed correctly
        rewrite(p, json.dumps(record, indent=1, sort_keys=True))
    refused(world, tmp_path, mutate)


@pytest.mark.parametrize("key,value", [("window_ids", ["x"]), ("seals_sha256", "0" * 64), ("selection_sha256", "0" * 64), ("freeze_sha256", "0" * 64),
                                       ("code_commit", "dead"), ("seals_unchanged", False)])
def test_visual_stage_record_must_carry_the_execute_identity(world, tmp_path, key, value):
    def mutate(out):
        p = out / "visual" / "VISUAL-STAGE-RECORD.json"
        record = json.loads(p.read_text())
        record[key] = value
        record["record_sha256"] = execution.visual_record_digest(record)
        rewrite(p, json.dumps(record, indent=1, sort_keys=True))
    refused(world, tmp_path, mutate)


def test_visual_manifest_changed_after_the_stage_refuses(world, tmp_path):
    def mutate(out):
        m = next((out / "visual").glob("*/visual-manifest.json"))
        rewrite(m, m.read_text() + " ")
    refused(world, tmp_path, mutate)


def test_selection_manifest_changed_refuses(world, tmp_path):
    refused(world, tmp_path, lambda o: rewrite(o / "selection" / "selection-manifest.json", (o / "selection" / "selection-manifest.json").read_text() + " "))


def test_arm_seal_payload_changed_refuses(world, tmp_path):
    def mutate(out):
        victim = next((out / "sealed").glob("*.B.sealed.json"))
        rewrite(victim, victim.read_text() + " ")
    refused(world, tmp_path, mutate, exc=(execution.TruthSeparationError,))


def test_modifying_the_visual_record_after_review_sealing_refuses(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    review.seal_review(out, reviewer="t", reviewed_windows=[wid], all_windows=[wid])
    assert review.verify_review(out)["state"] == "SEALED"
    p = out / "visual" / "VISUAL-STAGE-RECORD.json"
    record = json.loads(p.read_text())
    record["wall_seconds_total"] += 1.0
    record["record_sha256"] = execution.visual_record_digest(record)  # even a self-consistent edit is caught
    rewrite(p, json.dumps(record, indent=1, sort_keys=True))
    with pytest.raises(review.ReviewError):
        review.verify_review(out)
    counter = Counting(world["exposures"])
    with pytest.raises(execution.ReviewGateError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out, counter)


def test_review_seal_or_waiver_from_another_execution_is_refused(world, tmp_path):
    other = clone(world["other"], tmp_path / "other")
    wid = json.loads((other / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    assert json.loads((other / "EXECUTE-RECEIPT.json").read_text())["blind_review_requested"] is False
    # (a) waiver transplanted from the other execution
    review.waive_review(other, reviewer="t", reason="other run")
    out = clone(world["out"], tmp_path / "a")
    (out / "review").mkdir(exist_ok=True)
    shutil.copy(other / "review" / "REVIEW-WAIVER.json", out / "review" / "REVIEW-WAIVER.json")
    counter = Counting(world["exposures"])
    with pytest.raises(review.ReviewError):
        review.verify_review(out)
    with pytest.raises(execution.ReviewGateError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out, counter)
    # (b) seal transplanted from a different execution
    other2 = clone(world["other"], tmp_path / "other2")
    review.seal_review(other2, reviewer="t", reviewed_windows=[wid], all_windows=[wid])
    out2 = clone(world["out"], tmp_path / "b")
    (out2 / "review").mkdir(exist_ok=True)
    for name in ("REVIEW-SEAL.json",):
        shutil.copy(other2 / "review" / name, out2 / "review" / name)
    counter2 = Counting(world["exposures"])
    with pytest.raises(execution.ReviewGateError):
        finalization.finalize(out2, counter2, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out2, counter2)


def test_premature_review_record_cannot_exist_before_execute_completes(tmp_path):
    out = tmp_path / "out"
    (out / "visual").mkdir(parents=True)
    with pytest.raises(review.ReviewError):
        review.waive_review(out, reviewer="t", reason="premature")


def test_operator_recorded_receipt_sha_is_an_optional_external_anchor(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    counter = Counting(world["exposures"])
    with pytest.raises(execution.ReviewGateError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"], expected_execute_receipt_sha256="0" * 64)
    assert_no_truth(out, counter)


# ================================================================ 3. audit hash-chain verification ====
def _audit_lines(out: Path) -> list[str]:
    return (out / "audit.jsonl").read_text().splitlines()


def _write_audit(out: Path, lines: list[str]):
    rewrite(out / "audit.jsonl", "\n".join(lines) + "\n")


def _audit_refusal(world, tmp_path, lines_fn, exc=AuditIntegrityError):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    _write_audit(out, lines_fn(_audit_lines(out)))
    before = (out / "audit.jsonl").read_bytes()
    counter = Counting(world["exposures"])
    with pytest.raises(exc):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert counter.calls == 0 and not (out / "truth").exists() and not (out / "acceptance-result.json").exists()
    after = (out / "audit.jsonl").read_bytes()
    assert after == before if exc is AuditIntegrityError else after.startswith(before)  # a corrupted chain is never extended
    return out


def test_mutated_pre_truth_audit_event_refuses(world, tmp_path):
    def edit(lines):
        e = json.loads(lines[3])
        e["window_id"] = "tampered"
        lines[3] = json.dumps(e, sort_keys=True)
        return lines
    _audit_refusal(world, tmp_path, edit)


def test_deleted_pre_truth_audit_event_refuses(world, tmp_path):
    _audit_refusal(world, tmp_path, lambda lines: lines[:4] + lines[5:])


def test_truncated_audit_tail_refuses(world, tmp_path):
    _audit_refusal(world, tmp_path, lambda lines: lines[:-2], exc=HandoffIntegrityError)  # chain still valid, but the execute stop event is gone
    _audit_refusal(world, tmp_path / "b", lambda lines: lines[:-1], exc=execution.ReviewGateError)  # the adjudication-seal event is gone


def test_reordered_pre_truth_audit_events_refuse(world, tmp_path):
    def swap(lines):
        lines[2], lines[3] = lines[3], lines[2]
        return lines
    _audit_refusal(world, tmp_path, swap)


def test_malformed_audit_lines_refuse(world, tmp_path):
    _audit_refusal(world, tmp_path, lambda lines: lines[:2] + ["{not json"] + lines[3:])
    _audit_refusal(world, tmp_path / "b", lambda lines: [*lines[:-1], json.dumps({"kind": "x"})])  # no seq / chain fields


def test_recomputed_chain_is_required_not_stored_chain_fields(tmp_path):
    p = tmp_path / "audit.jsonl"
    a = Audit(p)
    for k in ("one", "two", "three"):
        a.event(k, value=1)
    n, head, events = verify_audit_file(p)
    assert n == 3 and head == a.prev and [e["seq"] for e in events] == [1, 2, 3]
    lines = p.read_text().splitlines()
    forged = json.loads(lines[1])
    forged["value"] = 2  # keep the stored chain field: a log that merely trusted `chain` would accept this
    p.write_text("\n".join([lines[0], json.dumps(forged, sort_keys=True), lines[2]]) + "\n")
    with pytest.raises(AuditIntegrityError, match="hash chain broken at event 2"):
        Audit(p)
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")  # deleted event: sequence gap
    with pytest.raises(AuditIntegrityError, match="not contiguous"):
        Audit(p)
    p.write_text("\n".join(lines).rstrip("\n"))  # missing trailing newline
    with pytest.raises(AuditIntegrityError):
        Audit(p)
    p.write_text("\n".join(lines) + "\n")
    assert Audit(p).n == 3 and Audit(p).prev == head


def test_audit_chain_starts_from_the_documented_zero_hash(tmp_path):
    p = tmp_path / "audit.jsonl"
    Audit(p).event("one")
    event = json.loads(p.read_text())
    body = {k: v for k, v in event.items() if k != "chain"}
    assert event["chain"] == hashlib.sha256(("0" * 64 + json.dumps(body, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()


# =========================================================================== 4. one-shot / terminal ====
def test_second_execute_into_the_same_governed_output_refuses_before_any_metadata_or_network_work(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    shortfall = type(RULE)(date_start_utc="2025-11-01", date_end_utc="2025-11-30", n_windows=2, galactic_targets=(0, 0, 2), max_abs_ecliptic_latitude_deg=90.0)
    first = _execute(tmp_path, body, products, rule=shortfall)
    assert first["state"] == "TERMINAL_SHORTFALL"
    calls = []
    out = tmp_path / "out"
    snapshot = {p.name: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(GovernedRunStateError):
        execution.run_execute(out, tmp_path / "freeze.json", None, metadata_transport=lambda u, p: calls.append(1) or (200, body), exposure_exclusions=NO_EXCLUSIONS,
                              offline_fixture_root=products, rule=shortfall)
    assert calls == [] and snapshot == {p.name: p.read_bytes() for p in out.rglob("*") if p.is_file()}


@pytest.mark.parametrize("name", ["audit.jsonl", "selection", "sealed", "EXECUTE-RECEIPT.json", "EXECUTION-RECEIPT.json", "acceptance-result.json", "review"])
def test_any_pre_existing_governed_state_blocks_execute(tmp_path, name):
    exposures, products, body = _fixture(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    if name in ("selection", "sealed", "review"):
        (out / name).mkdir()
    else:
        (out / name).write_text("{}")
    calls = []
    with pytest.raises(GovernedRunStateError):
        execution.run_execute(out, _freeze(tmp_path), None, metadata_transport=lambda u, p: calls.append(1) or (200, body), exposure_exclusions=NO_EXCLUSIONS,
                              offline_fixture_root=products, rule=RULE)
    assert calls == []


def test_empty_or_absent_output_directory_is_accepted(tmp_path):
    governance.assert_fresh_output_dir(tmp_path / "absent")
    (tmp_path / "empty").mkdir()
    governance.assert_fresh_output_dir(tmp_path / "empty")


def test_finalize_runs_once_then_is_terminal_and_read_only(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    final, counter = fin(world, out)
    assert final["state"] == "FINALIZED" and counter.calls >= 1 and final["audit_events"] == len(_audit_lines(out))
    k = kinds(out)
    assert k.index("review_gate") < k.index("truth_gate_opening") and k[-1] == "finalize_complete"
    n, head, _ = verify_audit_file(out / "audit.jsonl")
    assert head == final["audit_chain_head"] and n == final["audit_events"]
    for name in ("acceptance-result.json", "serendipity-disposition.json", "EXECUTION-RECEIPT.json", "FILE-HASHES.json", "audit.jsonl"):
        assert not (out / name).stat().st_mode & 0o222, name
    before = {p.name: p.read_bytes() for p in out.glob("*") if p.is_file()}
    queried = counter.calls
    with pytest.raises(TerminalStateError):
        fin(world, out)
    assert counter.calls == queried  # no new truth query
    assert before == {p.name: p.read_bytes() for p in out.glob("*") if p.is_file()}
    with pytest.raises(ImmutableOutputError):
        write_text(out / "acceptance-result.json", "{}")


def test_existing_acceptance_result_or_terminal_receipt_blocks_finalize(world, tmp_path):
    for name, exc in (("acceptance-result.json", HandoffIntegrityError), ("EXECUTION-RECEIPT.json", TerminalStateError)):
        out = clone(world["out"], tmp_path / name)
        review.waive_review(out, reviewer="t", reason="governance test")
        (out / name).write_text(json.dumps({"planted": True}))
        counter = Counting(world["exposures"])
        with pytest.raises(exc):  # a planted (uncommitted) acceptance result refuses; a terminal receipt is terminal
            finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
        assert counter.calls == 0 and not (out / "truth").exists() and json.loads((out / name).read_text()) == {"planted": True}


def test_a_planted_truth_event_without_the_governed_gate_sequence_refuses(world, tmp_path):
    """Revision 6: truth having begun is resumable, not terminal, but only for a chain that shows the governed gate order."""
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    Audit(out / "audit.jsonl").event("truth_gate_opening")  # no finalize_start / review_gate before it
    counter = Counting(world["exposures"])
    with pytest.raises(HandoffIntegrityError, match="without a preceding"):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert counter.calls == 0


def test_refused_finalize_is_not_terminal_and_a_later_valid_finalize_succeeds(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    counter = Counting(world["exposures"])
    with pytest.raises(execution.ReviewGateError):  # review neither sealed nor waived
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert counter.calls == 0 and "finalize_refused" in kinds(out)
    review.waive_review(out, reviewer="t", reason="governance test")
    final, counter = fin(world, out)
    assert final["state"] == "FINALIZED" and final["review_gate"] == "WAIVED"


def test_identity_enforced_execute_receipt_is_bound_into_the_audit_chain(world):
    out = world["out"]
    receipt = json.loads((out / "EXECUTE-RECEIPT.json").read_text())
    events = [json.loads(x) for x in _audit_lines(out)]
    stop = next(e for e in events if e["kind"] == "execute_stopped_before_truth")
    assert stop["receipt_sha256"] == _sha(out / "EXECUTE-RECEIPT.json") and receipt["identity_enforced"] is True
    assert receipt["audit_prefix"] == {"events": stop["seq"] - 1, "chain_head": events[stop["seq"] - 2]["chain"]}
    record = json.loads((out / "visual" / "VISUAL-STAGE-RECORD.json").read_text())
    assert record["record_sha256"] == execution.visual_record_digest(record) == receipt["visual_stage_record_sha256"]


# ===================================================== 6. window execution seals (geometry, resources) ====
def _wdir(out: Path) -> Path:
    wid = json.loads((out / "EXECUTE-RECEIPT.json").read_text())["window_ids"][0]
    return out / "windows" / wid


def _edit_json(path: Path, fn):
    data = json.loads(path.read_text())
    fn(data)
    rewrite(path, json.dumps(data, sort_keys=True))


def _geometry_edit(fn):
    return lambda out: _edit_json(_wdir(out) / "geometry.json", fn)


def _resource_edit(key):
    def mutate(out):
        def fn(d):
            assert key in d["resources"]
            d["resources"][key] = d["resources"][key] * 3 + 1
        _edit_json(_wdir(out) / "worker-result.json", fn)
    return mutate


def _wcs_edit(d):
    original = d["exposures"][0]["wcs_header"]
    d["exposures"][0]["wcs_header"] = original.replace("CTYPE1", "CTYPX1", 1)
    assert d["exposures"][0]["wcs_header"] != original


def _move_center(d):
    d["exposures"][-1]["truth_cone"]["center"][0] += 0.5


def _grow_radius(d):
    d["exposures"][-1]["truth_cone"]["radius_deg"] += 0.5


def _shift_midpoint(d):
    d["exposures"][0]["midpoint_tai_mjd"] += 0.01


@pytest.mark.parametrize("name, mutate", [
    ("center", _geometry_edit(_move_center)),
    ("radius", _geometry_edit(_grow_radius)),
    ("midpoint", _geometry_edit(_shift_midpoint)),
    ("wcs", _geometry_edit(_wcs_edit)),
    ("wall_seconds", _resource_edit("wall_seconds")),
    ("peak_rss", _resource_edit("peak_rss_gib")),
    ("scratch", _resource_edit("scratch_gib")),
    ("geometry_deleted", lambda out: (_wdir(out) / "geometry.json").unlink()),
    ("worker_result_deleted", lambda out: (_wdir(out) / "worker-result.json").unlink()),
    ("acquired_products_edited", lambda out: _edit_json(_wdir(out) / "acquired-products.json", lambda d: d.update(tampered=True))),
])
def test_window_input_tamper_after_execute_refuses_with_zero_truth(world, tmp_path, name, mutate):
    out = refused(world, tmp_path, mutate)
    reasons = " ".join(json.loads(x).get("reason", "") for x in (out / "audit.jsonl").read_text().splitlines())
    assert "execution seal" in reasons, name


def test_window_seal_edited_transplanted_or_removed_refuses(world, tmp_path):
    def edit_unhashed(out):
        _edit_json(_wdir(out) / "WINDOW-EXECUTION-SEAL.json", lambda d: d["files"].update({"worker-result.json": "0" * 64}))
    refused(world, tmp_path / "a", edit_unhashed)

    def edit_and_rehash(out):  # a self-consistent forgery still disagrees with the files and with the receipt aggregate
        def fn(d):
            d["files"]["geometry.json"] = "1" * 64
            d["seal_sha256"] = execution.window_seal_digest(d)
        _edit_json(_wdir(out) / "WINDOW-EXECUTION-SEAL.json", fn)
    refused(world, tmp_path / "b", edit_and_rehash)

    def transplant(out):  # the other execution's seal for the same window
        src = _wdir(world["other"]) / "WINDOW-EXECUTION-SEAL.json"
        rewrite(_wdir(out) / "WINDOW-EXECUTION-SEAL.json", src.read_text())
    refused(world, tmp_path / "c", transplant)
    refused(world, tmp_path / "d", lambda out: (_wdir(out) / "WINDOW-EXECUTION-SEAL.json").unlink())


def test_window_seal_aggregate_is_bound_by_the_receipt_and_the_audit_chain(world, tmp_path):
    receipt = json.loads((world["out"] / "EXECUTE-RECEIPT.json").read_text())
    selection = json.loads((world["out"] / "selection" / "selection-manifest.json").read_text())
    hashes, inputs = execution.verify_window_seals(world["out"], selection, receipt["selection_sha256"], execution.verify_all_seals(world["out"], selection))
    assert execution.sha256_text(execution.canonical(hashes)) == receipt["window_seals_sha256"]
    assert any(e["kind"] == "window_seals_complete" and e["window_seals_sha256"] == receipt["window_seals_sha256"] for e in map(json.loads, _audit_lines(world["out"])))
    w = _wdir(world["out"])
    seal = json.loads((w / "WINDOW-EXECUTION-SEAL.json").read_text())
    assert seal["schema"] == "indoria-window-execution-seal-v2" and seal["window_id"] == w.name and seal["config_sha256"] == FROZEN.sha256()
    assert seal["selection_sha256"] == receipt["selection_sha256"] and set(seal["arm_seals"]) == {"A", "B"}
    assert all(seal["files"][n] for n in ("geometry.json", "worker-result.json", "acquired-products.json"))
    for name in ("geometry.json", "worker-result.json", "acquired-products.json", "WINDOW-EXECUTION-SEAL.json"):
        assert not (w / name).stat().st_mode & 0o222, name
    assert inputs[w.name]["geometry"] is not None and "resources" in inputs[w.name]["worker_result"]


def test_receipt_without_matching_window_aggregate_refuses(world, tmp_path):
    def mutate(out):
        receipt = json.loads((out / "EXECUTE-RECEIPT.json").read_text())
        receipt["window_seals_sha256"] = "0" * 64
        rewrite(out / "EXECUTE-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True))
    refused(world, tmp_path, mutate)


def test_window_seals_are_rechecked_immediately_before_truth(world, tmp_path, monkeypatch):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    counter, real, calls = Counting(world["exposures"]), finalization.verify_window_seals, []

    def second_call_sees_a_tampered_file(*a, **k):
        calls.append(1)
        if len(calls) == 2:  # the pre-truth re-check, after the gate has already passed
            _edit_json(_wdir(out) / "geometry.json", _move_center)
        return real(*a, **k)
    monkeypatch.setattr(finalization, "verify_window_seals", second_call_sees_a_tampered_file)
    with pytest.raises(HandoffIntegrityError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert len(calls) == 2
    assert_no_truth(out, counter)


def test_finalize_parses_truth_context_from_the_sealed_bytes_only(world, tmp_path):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    final, counter = fin(world, out)
    assert final["state"] == "FINALIZED" and counter.calls >= 1
    receipt = json.loads((world["out"] / "EXECUTE-RECEIPT.json").read_text())
    assert final["window_seals_sha256"] == receipt["window_seals_sha256"]


# ================================================= 7. sealed pre-truth adjudication (P2 labels) ====
def _candidate_pairs(out):
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    return [(arm, c) for arm, ids in adjudication.candidate_ids(out, selection).items() for c in ids]


def adjudication_entry(out, arm, cid, label, **over):
    """A protocol-complete decided label (evidence = the candidate's own sealed packet summary)."""
    ev = next(str(p.relative_to(out)) for p in (out / "windows").glob(f"*/packets/{arm}/{cid}/packet-summary.json"))
    entry = {"label": label, "evidence": [ev], "justification": "fixed-position raw blink shows the source in every exposure",
             "reviewer": "governance-test", "timestamp_utc": "2026-11-25T12:00:00Z", "attests_no_known_object_lookup": True}
    entry.update(over)
    return {k: v for k, v in entry.items() if v is not None}


def _seal(world, out, labels, **kw):
    return adjudication.seal_adjudication(out, labels, freeze_path=world["freeze"], repo_root=world["repo"], **kw)


def _pre(world, tmp_path, name="pre"):
    out = clone(world["pre"], tmp_path / name)
    review.waive_review(out, reviewer="t", reason="governance test")
    return out


def test_finalize_has_no_adjudications_argument_and_requires_a_sealed_record(world, tmp_path):
    import inspect

    assert "adjudications" not in inspect.signature(finalization.finalize).parameters
    out = _pre(world, tmp_path)
    counter = Counting(world["exposures"])
    with pytest.raises(adjudication.AdjudicationError, match="no sealed adjudication record"):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out, counter)


def test_explicit_empty_record_is_sealed_read_only_and_audited_before_truth(world, tmp_path):
    out = _pre(world, tmp_path)
    record = _seal(world, out, {})
    assert record["explicit_empty"] is True and record["label_count"] == 0 and not (out / adjudication.RECORD_PATH).stat().st_mode & 0o222
    final, _ = fin(world, out)
    k = kinds(out)
    assert k.index("execute_stopped_before_truth") < k.index("adjudication_sealed") < k.index("finalize_start") < k.index("review_gate") < k.index("truth_gate_opening")
    assert final["adjudication_record_sha256"] == record["record_sha256"]
    event = next(json.loads(x) for x in _audit_lines(out) if json.loads(x)["kind"] == "adjudication_sealed")
    assert event["record_file_sha256"] == hashlib.sha256((out / adjudication.RECORD_PATH).read_bytes()).hexdigest()


def test_sealed_labels_give_the_same_result_as_passing_the_dict_directly(world, tmp_path):
    pairs = _candidate_pairs(world["pre"])
    assert pairs, "the synthetic fixture must produce at least one candidate to adjudicate"
    labels, entries = {}, {}
    sealed_out = _pre(world, tmp_path, "sealed")
    for arm, cid in pairs:
        labels.setdefault(arm, {})[cid] = "stationary_chain"
        entries.setdefault(arm, {})[cid] = adjudication_entry(sealed_out, arm, cid, "stationary_chain")
    _seal(world, sealed_out, entries)
    sealed_final, _ = fin(world, sealed_out)
    direct_out = _pre(world, tmp_path, "direct")  # the pre-revision-5 path: evaluate_outputs with an in-memory dict
    selection = json.loads((direct_out / "selection" / "selection-manifest.json").read_text())
    direct = finalization.evaluate_outputs(direct_out, selection, Counting(world["exposures"]), adjudications=labels)
    sealed_result = json.loads((sealed_out / "acceptance-result.json").read_text())
    for key in ("verdicts", "scoring_summary", "adjudication_report", "per_window_scores", "arm_comparison"):
        assert json.loads(json.dumps(direct[key], default=float)) == sealed_result[key], key
    assert sealed_final["verdicts"] == {a: direct["verdicts"][a]["verdict"] for a in ("A", "B")}


def test_label_tamper_after_sealing_refuses_before_truth(world, tmp_path):
    pairs = _candidate_pairs(world["pre"])
    arm, cid = pairs[0]

    def sealed_run(name):
        out = _pre(world, tmp_path, name)
        _seal(world, out, {arm: {cid: "undecided"}})
        return out

    def run_refused(out, mutate, exc=adjudication.AdjudicationError):
        mutate(out)
        counter = Counting(world["exposures"])
        with pytest.raises(exc):
            finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
        assert_no_truth(out, counter)

    p = lambda out: out / adjudication.RECORD_PATH  # noqa: E731
    run_refused(sealed_run("change"), lambda out: _edit_json(p(out), lambda d: d["labels"][arm].update({cid: "artifact_or_residual"})))
    run_refused(sealed_run("remove"), lambda out: _edit_json(p(out), lambda d: d["labels"][arm].pop(cid)))
    def forge(d):  # self-consistent forgery: labels changed and the self-hash recomputed
        d["labels"][arm][cid] = "artifact_or_residual"
        d["record_sha256"] = adjudication.record_digest(d)
    run_refused(sealed_run("rehash"), lambda out: _edit_json(p(out), forge))
    run_refused(sealed_run("delete"), lambda out: p(out).unlink())
    if len(pairs) > 1:
        other_arm, other_cid = next(x for x in pairs if x != (arm, cid))
        run_refused(sealed_run("add"), lambda out: _edit_json(p(out), lambda d: d["labels"][other_arm].update({other_cid: "stationary_chain"})))
    empty = _pre(world, tmp_path, "empty")
    _seal(world, empty, {})
    run_refused(empty, lambda out: _edit_json(p(out), lambda d: d["labels"][arm].update({cid: "stationary_chain"})))


def test_adjudication_record_from_another_execution_refuses(world, tmp_path):
    out = _pre(world, tmp_path)
    _seal(world, out, {})
    foreign = world["other"] / adjudication.RECORD_PATH  # sealed against the other execution's receipt
    rewrite(out / adjudication.RECORD_PATH, foreign.read_text())
    counter = Counting(world["exposures"])
    with pytest.raises(adjudication.AdjudicationError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out, counter)


def test_a_record_not_bound_to_the_receipt_is_refused_even_if_the_audit_agrees(world, tmp_path):
    """Forge a record with a different binding AND a matching self-hash; only the audit-recorded file hash would catch a swap, so the binding must too."""
    out = _pre(world, tmp_path)
    _seal(world, out, {})
    record = json.loads((out / adjudication.RECORD_PATH).read_text())
    record["binding"]["execute_receipt_sha256"] = "f" * 64
    record["record_sha256"] = adjudication.record_digest(record)
    rewrite(out / adjudication.RECORD_PATH, json.dumps(record, indent=1, sort_keys=True))
    counter = Counting(world["exposures"])
    with pytest.raises(adjudication.AdjudicationError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out, counter)


def test_labels_for_nonexistent_candidates_or_outside_the_vocabulary_are_rejected_at_sealing(world, tmp_path):
    out = _pre(world, tmp_path)
    before = (out / "audit.jsonl").read_bytes()
    pairs = _candidate_pairs(out)
    with pytest.raises(adjudication.AdjudicationError, match="no sealed arm-A payload contains"):
        _seal(world, out, {"A": {"not-a-candidate": "stationary_chain"}})
    with pytest.raises(adjudication.AdjudicationError, match="frozen vocabulary"):
        _seal(world, out, {pairs[0][0]: {pairs[0][1]: "definitely_a_planet"}})
    with pytest.raises(adjudication.AdjudicationError, match="keyed by arm"):
        _seal(world, out, {"C": {}})
    assert not (out / adjudication.RECORD_PATH).exists() and (out / "audit.jsonl").read_bytes() == before


def test_adjudication_can_be_sealed_only_once_and_not_after_finalize(world, tmp_path):
    out = _pre(world, tmp_path)
    _seal(world, out, {})
    with pytest.raises(adjudication.AdjudicationError, match="already sealed"):
        _seal(world, out, {})
    fin(world, out)
    with pytest.raises(TerminalStateError):
        _seal(world, out, {})


def test_adjudication_vocabulary_is_the_frozen_metrics_vocabulary():
    from indoria.discovery import metrics

    assert metrics.ADJUDICATION_LABELS is adjudication.ADJUDICATION_LABELS and "undecided" in adjudication.ADJUDICATION_LABELS


# ============================================ 8. post-truth serendipity is non-gating and typed ====
def test_serendipity_failure_does_not_strand_terminalization_or_change_p1_p5(world, tmp_path, monkeypatch):
    base = clone(world["out"], tmp_path / "base")
    review.waive_review(base, reviewer="t", reason="governance test")
    good, _ = fin(world, base)
    assert good["serendipity_disposition_status"] == "COMPLETE" and good["serendipity_error"] is None

    out = clone(world["out"], tmp_path / "boom")
    review.waive_review(out, reviewer="t", reason="governance test")

    def boom(*a, **k):
        raise RuntimeError("exploratory failure")
    monkeypatch.setattr(finalization.serendipity, "disposition", boom)
    final, counter = fin(world, out)
    assert final["state"] == "FINALIZED" and final["serendipity_disposition_status"] == "FAILED"
    assert final["serendipity_error"]["error_type"] == "RuntimeError" and "exploratory failure" in final["serendipity_error"]["error_message"]
    for key in ("verdicts", "scoring_summary", "per_window_scores", "adjudication_report", "operational", "arm_comparison"):
        assert json.loads((out / "acceptance-result.json").read_text())[key] == json.loads((base / "acceptance-result.json").read_text())[key], key
    assert final["verdicts"] == good["verdicts"]
    failed = json.loads((out / "serendipity-disposition.json").read_text())
    assert failed["status"] == "SERENDIPITY_DISPOSITION_FAILED" and failed["gating"] is False
    k = kinds(out)
    assert k.index("truth_gate_opening") < k.index("serendipity_disposition") < k.index("finalize_complete") and k[-1] == "finalize_complete"
    assert next(json.loads(x) for x in _audit_lines(out) if json.loads(x)["kind"] == "serendipity_disposition")["status"] == "FAILED"
    queried = counter.calls
    with pytest.raises(TerminalStateError):
        fin(world, out, counter=counter)
    assert counter.calls == queried
    for name in ("EXECUTION-RECEIPT.json", "acceptance-result.json", "serendipity-disposition.json", "FILE-HASHES.json", "audit.jsonl"):
        assert not (out / name).stat().st_mode & 0o222, name


# ============================================ 9. revision 6: runtime environment identity ====
def test_runtime_environment_and_operations_policy_mismatch_refuse(world):
    package = package_for(world["repo"])
    assert verify_runtime_identity(package, repo_root=world["repo"])["runtime_environment"]["packages"]["numpy"]
    for mutate in (lambda p: p["runtime_environment"]["packages"].update(numpy="0.0.1"),
                   lambda p: p["runtime_environment"]["packages"].update(sep="0.0.1"),
                   lambda p: p["runtime_environment"]["packages"].pop("astropy"),
                   lambda p: p["runtime_environment"].update(python_version="3.0.0"),
                   lambda p: p["runtime_environment"].update(uv_lock_sha256="0" * 64),
                   lambda p: p.pop("runtime_environment"),
                   lambda p: p["operations_policy"].update(sha256="0" * 64)):
        bad = json.loads(json.dumps(package))
        mutate(bad)
        with pytest.raises(RuntimeIdentityError):
            verify_runtime_identity(bad, repo_root=world["repo"])


def test_runtime_environment_mismatch_refuses_execute_before_any_metadata_work(world, tmp_path):
    bad = package_for(world["repo"])
    bad["runtime_environment"]["packages"]["scipy"] = "0.0.0"
    freeze = write_freeze(tmp_path / "bad-freeze.json", bad)
    calls = []
    with pytest.raises(RuntimeIdentityError, match="package versions"):
        execution.run_execute(tmp_path / "out", freeze, None, metadata_transport=lambda u, p: calls.append(1) or (200, world["body"]),
                              exposure_exclusions=NO_EXCLUSIONS, offline_fixture_root=world["products"], rule=RULE, repo_root=world["repo"], enforce_identity=True)
    assert calls == [] and not (tmp_path / "out").exists()


def test_installed_environment_drift_after_execute_refuses_finalize_with_zero_truth(world, tmp_path, monkeypatch):
    out = clone(world["out"], tmp_path / "run")
    review.waive_review(out, reviewer="t", reason="governance test")
    real = governance.current_runtime_environment

    def drift(repo_root=None):
        env = real(repo_root)
        env["packages"]["numpy"] = "9.9.9"
        return env

    monkeypatch.setattr(governance, "current_runtime_environment", drift)
    counter = Counting(world["exposures"])
    with pytest.raises(RuntimeIdentityError):
        finalization.finalize(out, counter, freeze_path=world["freeze"], repo_root=world["repo"])
    assert_no_truth(out, counter)


def test_an_edited_lockfile_refuses_even_with_unchanged_head(world, tmp_path):
    repo = make_repo(tmp_path)
    package = package_for(repo)
    verify_runtime_identity(package, repo_root=repo)
    (repo / "uv.lock").write_text((repo / "uv.lock").read_text() + "\n# drift\n")
    with pytest.raises(RuntimeIdentityError):
        verify_runtime_identity(package, repo_root=repo)
