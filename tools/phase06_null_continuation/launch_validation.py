"""Launch-time validations. Any failure aborts the launch before a single science execution.

The geometry-parity replay runs the frozen test that produced ``preflight/geometry-parity.json``
(``PHASE06_GEOMETRY_PARITY_EVIDENCE`` makes it write ``{"payload", "payload_sha256"}``; the sha is
``indoria.phase06.contracts.canonical_sha256`` of the payload).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import Frozen
from .systemd_layer import EXPECTED_SCOPE, EXPECTED_SLICE, verify_limits

EXPECTED_PAYLOAD_SHA256 = "e3a1a35671c5ef2b6ad78ca388b97773896bcdb84f3aa144da1e3f9c93853ecc"
PARITY_TEST_ID = (
    "tests/unit/test_phase06_geometry_parity.py"
    "::test_geometry_only_study_path_matches_fixture_metadata_and_selector"
)
PARITY_EVIDENCE_ENV = "PHASE06_GEOMETRY_PARITY_EVIDENCE"
NETWORK_PROBE = (
    "import socket,sys,time\n"
    "s=socket.socket();s.settimeout(2)\n"
    "try:\n s.connect(('1.1.1.1',53))\n"
    "except OSError as e:\n print('blocked',e.errno,flush=True);time.sleep(3);sys.exit(0)\n"
    "print('REACHED',flush=True);sys.exit(7)\n"
)


def _wait(layer, handles: dict[str, Any], timeout: float, poll: float) -> dict[str, float]:
    cpu: dict[str, float] = {}
    t0 = layer.now()
    while True:
        for unit in handles:
            value = layer.scope_cpu_seconds(unit)
            if value is not None:
                cpu[unit] = max(cpu.get(unit, 0.0), value)
        if all(h.poll() is not None for h in handles.values()):
            return cpu
        if layer.now() - t0 > timeout:
            for unit in handles:
                layer.terminate_scope(unit)
            layer.sleep(poll)
            return cpu
        layer.sleep(poll)


def run_launch_validations(
    layer,
    *,
    frozen: Frozen,
    science: dict[str, Any],
    spec_factory: Callable[[str, int], dict[str, Any]],
    expected_sha256: str = EXPECTED_PAYLOAD_SHA256,
    concurrency: int = 6,
    timeout_seconds: float = 900.0,
    poll_seconds: float = 0.5,
) -> dict[str, Any]:
    failures: list[str] = []
    report: dict[str, Any] = {"schema": "phase06-package0-null-feasibility-launch-validation-v1"}
    try:
        frozen.open_dynamics_assets(
            Path(science["assets_manifest_path"]), Path(science["assets_root"])
        )
        report["asset_verification"] = "open_dynamics_assets_ok"
    except Exception as error:  # noqa: BLE001 - any failure aborts the launch
        report["asset_verification"] = f"{type(error).__name__}:{error}"
        failures.append("asset_verification_failed")
    slice_back = layer.readback_slice()
    report["slice_readback"] = slice_back
    problems = verify_limits(slice_back, EXPECTED_SLICE)
    if slice_back is not None:
        problems = [p for p in problems if p != "no_pid_membership"]  # anchor holds membership
    if problems:
        failures.append(f"slice_enforcement_readback_failed:{problems}")

    scope_reports: dict[str, Any] = {}

    def run_group(kind: str, count: int) -> dict[str, Any]:
        specs = [spec_factory(kind, n) for n in range(count)]
        handles = {s["unit"]: layer.launch(s) for s in specs}
        for spec in specs:
            back = layer.readback(spec["unit"])
            problems = verify_limits(back, EXPECTED_SCOPE)
            scope_reports[spec["unit"]] = {"kind": kind, "readback": back, "problems": problems}
            if problems:
                failures.append(f"scope_enforcement_readback_failed:{spec['unit']}:{problems}")
        cpu = _wait(layer, handles, timeout_seconds, poll_seconds)
        for spec in specs:
            entry = scope_reports[spec["unit"]]
            entry["exit_code"] = handles[spec["unit"]].poll()
            entry["cpu_seconds"] = cpu.get(spec["unit"], 0.0)
        return {"specs": specs, "handles": handles}

    net = run_group("network_check", 1)
    for spec in net["specs"]:
        if scope_reports[spec["unit"]]["exit_code"] != 0:
            failures.append("network_not_blocked_inside_bwrap")
    replay = run_group("geometry_replay", concurrency)
    shas = []
    for spec in replay["specs"]:
        entry = scope_reports[spec["unit"]]
        sha = None
        try:
            artifact = json.loads(Path(spec["artifact_path"]).read_text("utf-8"))
            sha = artifact["payload_sha256"]
            if frozen.canonical_sha256 is not None:
                recomputed = frozen.canonical_sha256(artifact["payload"])
                if recomputed != sha:
                    failures.append(f"parity_payload_recompute_mismatch:{spec['unit']}")
        except (OSError, ValueError, KeyError):
            failures.append(f"parity_artifact_missing:{spec['unit']}")
        entry["payload_sha256"] = sha
        shas.append(sha)
        if entry["exit_code"] != 0:
            failures.append(f"parity_replay_nonzero_exit:{spec['unit']}")
        if sha != expected_sha256:
            failures.append(f"parity_payload_sha_mismatch:{spec['unit']}")
    report["scopes"] = scope_reports
    report["expected_payload_sha256"] = expected_sha256
    report["validation_cpu_seconds"] = sum(s["cpu_seconds"] for s in scope_reports.values())
    report["failures"] = failures
    report["passed"] = not failures
    return report
