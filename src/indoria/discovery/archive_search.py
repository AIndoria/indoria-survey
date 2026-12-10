"""Retrospective archive search: deterministic batch derivation over the retained, already-exposed metadata pools.

This is NOT a prospective benchmark. The metadata pools were exposed by earlier runs; nothing here is blind to them. What the rules
below guarantee is narrower and mechanical: the order in which archival windows are searched is fixed before any archive-search
pixel is opened and never depends on what an earlier batch revealed.

Batch ``k`` (k = 1, 2, ...) is a pure function of
  * the retained pools (pinned by SHA-256),
  * the base exclusion manifest (observations consumed by governed runs or forensic work),
  * the campaign seed (SHA-256 of the batch-1 freeze package file),
  * ``k``.
It does not read any pixel, candidate, truth or result. The remaining eligible pool for batch ``k`` is the retained pool minus the
base exclusions minus every exposure and (field, night) of the windows DERIVED for batches 1..k-1, whether or not those batches
were run, finished or succeeded.

Each batch is the exact deterministic roster of ``selection.select_windows`` (one window per field and per Palomar night, exact
Galactic-stratum targets 7 / 7 / 28, seeded priority ``SHA-256(batch_seed|window_key)``) with
``batch_seed = SHA-256("indoria-archive-search-v1|<campaign_seed>|batch|<k>")``.

Predeclared fallback when exact targets are impossible for the remaining pool: reduce the targets and report it, never stop the
campaign and never borrow a window from another stratum.
  1. Cap every stratum target at the number of windows that stratum can supply alone under the field and night caps.
  2. If still infeasible, reduce by one the stratum with the largest remaining target (ties: the higher Galactic stratum index).
  3. Repeat until feasible. A batch smaller than 42 is reported as a fallback batch with its applied targets.
  4. When the targets reach zero, the campaign is exhausted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from indoria.discovery.selection import SelectionRule, build_candidate_windows, select_windows

CAMPAIGN_ID = "indoria-archive-search-v1"
ARCHIVE_POOL_PATHS = (  # the retained, already-exposed metadata pools (2020-02-02..2021-12-30, 2022-2023, 2024-2025)
    "runs/phase07-prospective-rev10-primary-20261207-01/metadata/pool.json",
    "runs/phase07-prospective-rev8-primary-20261129-01-try2/metadata/pool.json",
    "runs/phase07-prospective-rev9a1-primary-20261205-01/metadata/pool.json",
)
SCHEDULE_SCHEMA = "indoria-archive-search-schedule-v1"


def batch_seed(campaign_seed: str, batch: int) -> str:
    return hashlib.sha256(f"{CAMPAIGN_ID}|{campaign_seed}|batch|{batch}".encode()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pools(pools: list[dict], root: Path) -> list[dict]:
    """Load the pinned pool files (repository-relative ``path``, ``sha256``, ``rows``); any mismatch refuses before selection."""
    rows: list[dict] = []
    for pool in pools:
        path = Path(root) / pool["path"]
        if not path.is_file() or sha256_file(path) != pool["sha256"]:
            raise ValueError(f"archive pool {pool['path']} is missing or differs from its pinned SHA-256")
        part = json.loads(path.read_text())
        if len(part) != pool["rows"]:
            raise ValueError(f"archive pool {pool['path']} has {len(part)} rows, pinned {pool['rows']}")
        rows.extend(part)
    return rows


def _targets_rule(rule: SelectionRule, targets: tuple) -> SelectionRule:
    return replace(rule, galactic_targets=tuple(targets), n_windows=sum(targets))


def select_batch(rows: list[dict], campaign_seed: str, batch: int, rule: SelectionRule, excluded_exposure_ids: set,
                 excluded_fields_nights: set) -> dict:
    """The batch-``batch`` selection with the predeclared fallback; ``rule`` carries the nominal 7 / 7 / 28 targets."""
    seed = batch_seed(campaign_seed, batch)
    nominal = tuple(rule.galactic_targets)
    targets, steps = nominal, []
    while sum(targets) > 0:
        sel = select_windows(rows, seed, _targets_rule(rule, targets), excluded_exposure_ids=excluded_exposure_ids,
                             excluded_fields_nights=excluded_fields_nights)
        if sel["status"] == "SELECTED":
            sel["archive_search"] = {"campaign_id": CAMPAIGN_ID, "campaign_seed": campaign_seed, "batch": batch, "batch_seed": seed,
                                     "nominal_targets": list(nominal), "applied_targets": list(targets), "fallback_steps": steps,
                                     "fallback_applied": targets != nominal, "exhausted": False}
            return sel
        alone = sel["selector"]["infeasibility_certificate"]["max_windows_per_stratum_alone"]
        capped = tuple(min(t, int(alone[str(g)])) for g, t in enumerate(targets))
        if capped != targets:
            steps.append({"rule": "cap_at_stratum_supply", "from": list(targets), "to": list(capped)})
            targets = capped
            continue
        g = max(range(len(targets)), key=lambda i: (targets[i], i))
        reduced = tuple(t - 1 if i == g else t for i, t in enumerate(targets))
        steps.append({"rule": "reduce_largest_target", "from": list(targets), "to": list(reduced)})
        targets = reduced
    candidates = build_candidate_windows(rows, rule, set(excluded_exposure_ids), set(excluded_fields_nights))
    return {"status": "EXHAUSTED", "rule_id": None, "seed": seed, "windows": [], "candidate_windows": len(candidates),
            "archive_search": {"campaign_id": CAMPAIGN_ID, "campaign_seed": campaign_seed, "batch": batch, "batch_seed": seed,
                               "nominal_targets": list(nominal), "applied_targets": [0] * len(nominal), "fallback_steps": steps,
                               "fallback_applied": True, "exhausted": True}}


def consume_windows(windows: list[dict], excluded_exposure_ids: set, excluded_fields_nights: set) -> tuple[set, set]:
    ids = set(excluded_exposure_ids) | {str(e) for w in windows for e in w["exposure_ids"]}
    fns = set(excluded_fields_nights) | {(str(w["field"]), w["night"]) for w in windows}
    return ids, fns


def derive_schedule(rows: list[dict], campaign_seed: str, rule: SelectionRule, base_ids: set, base_fns: set, *,
                    through_batch: int | None = None) -> list[dict]:
    """Every batch from 1 until the pool is exhausted (or ``through_batch``), each excluding all earlier derived batches."""
    ids, fns = set(base_ids), set(base_fns)
    out, k = [], 1
    while through_batch is None or k <= through_batch:
        sel = select_batch(rows, campaign_seed, k, rule, ids, fns)
        info = sel["archive_search"]
        out.append({"batch": k, "status": sel["status"], "batch_seed": info["batch_seed"], "applied_targets": info["applied_targets"],
                    "fallback_applied": info["fallback_applied"], "fallback_steps": info["fallback_steps"],
                    "candidate_windows_before_batch": sel["candidate_windows"], "windows": len(sel["windows"]),
                    "window_keys": [w["window_key"] for w in sel["windows"]],
                    "field_nights": sorted({(str(w["field"]), w["night"]) for w in sel["windows"]}),
                    "exposure_ids": sorted({str(e) for w in sel["windows"] for e in w["exposure_ids"]})})
        if sel["status"] == "EXHAUSTED":
            break
        ids, fns = consume_windows(sel["windows"], ids, fns)
        k += 1
    return out


def exclusions_before_batch(schedule: list[dict], batch: int, base_ids: set, base_fns: set) -> tuple[set, set]:
    """Base exclusions plus the derived windows of batches < ``batch`` (for building the freeze of a later batch)."""
    ids, fns = set(base_ids), set(base_fns)
    for entry in schedule[: batch - 1]:
        ids |= set(entry["exposure_ids"])
        fns |= {tuple(x) for x in entry["field_nights"]}
    return ids, fns


__all__ = ["ARCHIVE_POOL_PATHS", "CAMPAIGN_ID", "SCHEDULE_SCHEMA", "batch_seed", "load_pools", "select_batch", "derive_schedule", "consume_windows",
           "exclusions_before_batch", "sha256_file"]
