from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indoria.phase06.contracts import IsolationError, ProvenanceError, safe_file
from indoria.phase06.loader import validate_no_links_or_escapes
from indoria.phase06.parents import (
    DATA_FILES,
    PHASE05_ROOT,
    audit_phase05_parents,
)
from indoria.provenance.hashing import sha256_file


@dataclass(frozen=True)
class RelocatedRoots:
    root: Path
    planning_root: Path
    code_root: Path
    output_root: Path
    copied_parent_files: int
    copied_parent_bytes: int
    planning_tree_files: int
    planning_tree_bytes: int
    code_tree_files: int
    code_tree_bytes: int


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ProvenanceError("relocated replay repository cannot be copied") from error
    return result.stdout.strip()


def _copy_file(source_root: Path, relative: str | Path, destination_root: Path) -> tuple[int, int]:
    source = safe_file(source_root, relative)
    target = destination_root / Path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target, follow_symlinks=False)
    target.chmod(0o444)
    digest_source = sha256_file(source)
    digest_target = sha256_file(target)
    if digest_source != digest_target:
        raise ProvenanceError("physically copied parent file changed during relocation")
    return 1, digest_source[1]


def _make_readonly(root: Path) -> None:
    for directory, dirs, names in os.walk(root, topdown=False, followlinks=False):
        current = Path(directory)
        for name in names:
            path = current / name
            if path.is_symlink():
                raise IsolationError("relocated inputs contain a symlink")
            path.chmod(0o444)
        for name in dirs:
            path = current / name
            if path.is_symlink():
                raise IsolationError("relocated inputs contain a symlink")
            path.chmod(0o555)
        current.chmod(0o555)


def prepare_relocated_roots(
    planning_source: Path,
    code_source: Path,
    destination: Path,
) -> RelocatedRoots:
    """Build a physical, read-only replay root from only committed Package 0 parents."""

    if destination.exists() and any(destination.iterdir()):
        raise IsolationError("relocation destination already contains files")
    destination.mkdir(parents=True, exist_ok=True)
    audit = audit_phase05_parents(planning_source, code_source)
    planning_root = destination / "planning"
    code_root = destination / "code"
    output_root = destination / "output"
    output_root.mkdir()

    for source, target in ((planning_source, planning_root), (code_source, code_root)):
        status_rows = _git(source, "status", "--porcelain").splitlines()
        if any(not row.startswith("?? ") for row in status_rows):
            raise IsolationError("relocation requires tracked source files to be committed")
        try:
            subprocess.run(
                ["git", "clone", "--local", "--no-hardlinks", str(source), str(target)],
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise ProvenanceError(
                "cannot physically clone a canonical parent repository"
            ) from error
        expected_head = _git(source, "rev-parse", "HEAD")
        if _git(target, "rev-parse", "HEAD") != expected_head:
            raise ProvenanceError("relocated repository checkout differs from its canonical source")

    copied_files = copied_bytes = 0
    required_data = [relative for relative, _ in DATA_FILES.values()]
    required_data += [
        Path("data/derived/phase05/truth-v1/skybot-results.json"),
        Path("data/derived/phase05/truth-v1/horizons-results-progress.json"),
    ]
    for relative in required_data:
        count, size = _copy_file(code_source, relative, code_root)
        copied_files += count
        copied_bytes += size

    freeze_b = audit["resolved_tracklets"]
    freeze_b_doc_path = DATA_FILES["freeze_b"][0]
    freeze_b_doc = json.loads((code_root / freeze_b_doc_path).read_text("utf-8"))
    case_by_id = {row.get("case_id"): row for row in freeze_b_doc.get("ordered_cases", [])}
    copied_paths = {str(relative) for relative in required_data}
    for resolved in freeze_b:
        case = case_by_id.get(resolved.case_id)
        if case is None:
            raise ProvenanceError("resolved Phase 05 case disappeared during relocation")
        for artifact in case.get("artifacts", []):
            if artifact.get("kind") in {"candidates", "tracklets", "preparation"}:
                relative = str(artifact["path"])
                if relative not in copied_paths:
                    count, size = _copy_file(code_source, relative, code_root)
                    copied_files += count
                    copied_bytes += size
                    copied_paths.add(relative)
        for science, mask in resolved.product_pairs:
            for product in (science, mask):
                relative = product.path
                if relative not in copied_paths:
                    count, size = _copy_file(code_source, relative, code_root)
                    copied_files += count
                    copied_bytes += size
                    copied_paths.add(relative)

    handoff = json.loads(
        (planning_source / PHASE05_ROOT / "truth-v1/phase06-unmatched-handoff.json").read_text(
            "utf-8"
        )
    )
    skybot = json.loads(
        (code_source / "data/derived/phase05/truth-v1/skybot-results.json").read_text("utf-8")
    )
    horizons = json.loads(
        (code_source / "data/derived/phase05/truth-v1/horizons-results-progress.json").read_text(
            "utf-8"
        )
    )
    sky_by_window = {row.get("window_id"): row for row in skybot.get("results", [])}
    horizons_by_key = {
        (row.get("window_id"), int(row.get("object_number", -1))): row
        for row in horizons.get("results", [])
    }
    for entry in handoff.get("entries", []):
        if entry.get("association_status") not in {"unmatched", "truth_unavailable"}:
            continue
        window_id = entry["window_id"]
        artifacts: list[dict[str, Any]] = [
            sky_by_window[window_id]["response_artifact"],
        ]
        for request in entry["catalog_coverage"]["horizons_requests"]:
            row = horizons_by_key[(window_id, int(request["object_number"]))]
            artifacts.append(row["response_artifact"])
        for artifact in artifacts:
            relative = str(artifact["path"])
            if relative not in copied_paths:
                count, size = _copy_file(code_source, relative, code_root)
                copied_files += count
                copied_bytes += size
                copied_paths.add(relative)

    _make_readonly(planning_root)
    _make_readonly(code_root)
    planning_metrics = validate_no_links_or_escapes(planning_root, writable=False)
    code_metrics = validate_no_links_or_escapes(code_root, writable=False)
    validate_no_links_or_escapes(output_root, writable=True)
    return RelocatedRoots(
        root=destination,
        planning_root=planning_root,
        code_root=code_root,
        output_root=output_root,
        copied_parent_files=copied_files,
        copied_parent_bytes=copied_bytes,
        planning_tree_files=planning_metrics["files"],
        planning_tree_bytes=planning_metrics["bytes"],
        code_tree_files=code_metrics["files"],
        code_tree_bytes=code_metrics["bytes"],
    )
