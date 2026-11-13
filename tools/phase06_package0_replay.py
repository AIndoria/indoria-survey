from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from indoria.phase06.feasibility import run_package0_feasibility_suite
from indoria.phase06.parents import audit_phase05_parents
from indoria.phase06.relocation import prepare_relocated_roots
from indoria.phase06.resources import PHASE06_MEMORY_MAX_BYTES, run_bounded_process_tree
from indoria.provenance.storage import atomic_json

PLANNING_SOURCE = Path("../indoria-survey-plans")


def _compact_parent_audit(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "resolved_tracklets"}


def _socket_blocked_replay_code(
    output_file: str, original_code_root: Path, original_plan_root: Path
) -> str:
    return f"""\
import errno, json, socket, sys
from pathlib import Path
sys.path.insert(0, '/run/phase06/workspace/src')
sys.path.insert(0, '/run/phase06/runtime/venv/lib/python3.12/site-packages')
from indoria.phase06.feasibility import run_package0_feasibility_suite
from indoria.phase06.loader import validate_no_links_or_escapes
from indoria.phase06.parents import audit_phase05_parents
from indoria.phase06.contracts import canonical_sha256
original_code = Path({str(original_code_root)!r})
original_plan = Path({str(original_plan_root)!r})
assert not (original_code / '.git').exists()
assert not (original_code / 'data').exists()
assert not (original_plan / '.git').exists()
network_error = None
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(0.2)
try:
    sock.connect(('1.1.1.1', 443))
except OSError as error:
    network_error = error.errno
finally:
    sock.close()
assert network_error in {{errno.ENETUNREACH, errno.EPERM, errno.EACCES, errno.EHOSTUNREACH}}
plan_metrics = validate_no_links_or_escapes(Path('/run/phase06/planning'), writable=False)
code_metrics = validate_no_links_or_escapes(Path('/run/phase06/workspace'), writable=False)
parents = audit_phase05_parents(Path('/run/phase06/planning'), Path('/run/phase06/workspace'))
suite = run_package0_feasibility_suite(quadrant_geometry=parents['representative_quadrant_geometry'])
assert suite['status'] == 'HOLD', suite
parents.pop('resolved_tracklets', None)
payload = {{
  'schema_name': 'phase06_package0_relocated_replay',
  'schema_version': 1,
  'network_blocked': True,
  'external_socket_errno': network_error,
  'original_roots_inaccessible': True,
  'planning_inputs_read_only': True,
  'code_inputs_read_only': True,
  'planning_tree': plan_metrics,
  'code_tree': code_metrics,
  'parent_audit': parents,
  'synthetic_feasibility': suite,
}}
payload['record_sha256'] = canonical_sha256(payload)
Path({output_file!r}).write_text(json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\\n', encoding='utf-8')
"""


def _run_bwrap_replay(
    roots, report_path: Path, original_code_root: Path, original_plan_root: Path
) -> dict[str, Any]:
    replay_code = _socket_blocked_replay_code(
        "/run/phase06/out/relocated-replay.json",
        original_code_root.resolve(),
        original_plan_root.resolve(),
    )
    command = [
        "bwrap",
        "--unshare-net",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--tmpfs",
        "/run",
        "--dir",
        "/run/phase06",
        "--dir",
        "/run/phase06/runtime",
        "--ro-bind",
        str(Path.cwd() / ".venv"),
        "/run/phase06/runtime/venv",
        "--tmpfs",
        "/home/aindoria/Projects/indoria-survey",
        "--tmpfs",
        "/home/aindoria/Projects/indoria-survey-plans",
        "--dir",
        "/run/phase06/workspace",
        "--ro-bind",
        str(roots.code_root),
        "/run/phase06/workspace",
        "--dir",
        "/run/phase06/planning",
        "--ro-bind",
        str(roots.planning_root),
        "/run/phase06/planning",
        "--dir",
        "/run/phase06/out",
        "--bind",
        str(roots.output_root),
        "/run/phase06/out",
        "--chdir",
        "/run/phase06/workspace",
        "--setenv",
        "HOME",
        "/run/phase06",
        "--",
        "/usr/bin/python3.12",
        "-c",
        replay_code,
    ]
    measurement = run_bounded_process_tree(
        command,
        sample_interval_ms=100,
        sampled_rss_limit_bytes=PHASE06_MEMORY_MAX_BYTES,
        timeout_seconds=1800,
    )
    if measurement.enforcement_event is not None or measurement.exit_code != 0:
        raise RuntimeError(
            f"relocated sandbox replay failed: {measurement.enforcement_event or measurement.exit_code}"
        )
    source_report = roots.output_root / "relocated-replay.json"
    if not source_report.is_file():
        raise RuntimeError("relocated sandbox did not produce its separate output report")
    payload = json.loads(source_report.read_text("utf-8"))
    measurement_payload = measurement.as_json()
    measurement_payload.pop("command", None)
    measurement_payload.pop("cgroup_path", None)
    payload["resource_measurement"] = measurement_payload
    payload.pop("record_sha256", None)
    from indoria.phase06.contracts import canonical_sha256

    payload["record_sha256"] = canonical_sha256(payload)
    atomic_json(report_path, payload)
    return {
        "network_blocked": payload["network_blocked"],
        "external_socket_errno": payload["external_socket_errno"],
        "original_roots_inaccessible": payload["original_roots_inaccessible"],
        "planning_inputs_read_only": payload["planning_inputs_read_only"],
        "code_inputs_read_only": payload["code_inputs_read_only"],
        "planning_tree": payload["planning_tree"],
        "code_tree": payload["code_tree"],
        "parent_audit": _compact_parent_audit(payload["parent_audit"]),
        "synthetic_status": payload["synthetic_feasibility"]["status"],
        "full_approved_gate_demonstrated": payload["synthetic_feasibility"][
            "full_approved_gate_demonstrated"
        ],
        "synthetic_not_demonstrated": payload["synthetic_feasibility"]["not_demonstrated"],
        "resource_measurement": measurement_payload,
        "relocated_report_sha256": payload["record_sha256"],
        "relocated_report_bytes": source_report.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 06 Package 0 offline feasibility and relocated replay"
    )
    parser.add_argument("--planning-root", type=Path, default=PLANNING_SOURCE)
    parser.add_argument("--code-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    parent_audit = audit_phase05_parents(args.planning_root, args.code_root)
    feasibility = run_package0_feasibility_suite(
        quadrant_geometry=parent_audit["representative_quadrant_geometry"]
    )
    if feasibility["status"] != "HOLD":
        raise SystemExit("Package 0 review disposition was not fail-closed")
    with tempfile.TemporaryDirectory(prefix="phase06-p0-physical-relocation-") as temporary:
        roots = prepare_relocated_roots(
            args.planning_root, args.code_root, Path(temporary) / "roots"
        )
        replay = _run_bwrap_replay(roots, args.output, args.code_root, args.planning_root)
        replay["physical_relocation"] = {
            "copied_parent_files": roots.copied_parent_files,
            "copied_parent_bytes": roots.copied_parent_bytes,
            "planning_tree_files": roots.planning_tree_files,
            "planning_tree_bytes": roots.planning_tree_bytes,
            "code_tree_files": roots.code_tree_files,
            "code_tree_bytes": roots.code_tree_bytes,
        }
    report = {
        "schema_name": "phase06_package0_execution_report",
        "schema_version": 1,
        "status": "HOLD_PACKAGE_0_FEASIBILITY",
        "parent_audit": _compact_parent_audit(parent_audit),
        "synthetic_feasibility": feasibility,
        "relocated_replay": replay,
    }
    from indoria.phase06.contracts import canonical_sha256

    report["record_sha256"] = canonical_sha256(report)
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
