"""Real-systemd harness smoke test with a NON-SCIENTIFIC payload (no ``indoria`` import)."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .coordinator import process_tree_pids
from .systemd_layer import (
    EXPECTED_SCOPE,
    EXPECTED_SLICE,
    THREAD_KEYS,
    SystemdLayer,
    scope_properties,
    scope_spec,
    verify_limits,
    worker_cpu,
)

PAYLOAD = Path(__file__).with_name("smoke_payload.py")


def _spec(layer, work: Path, name: str, worker: int, mode: str, *, properties=None, extra=None,
          bwrap_wrapped=True):  # fmt: skip
    cache = work / "caches" / name
    wdir = work / "scopes" / name
    wdir.mkdir(parents=True, exist_ok=True)
    result = wdir / "result.json"
    env = {"PYTHONDONTWRITEBYTECODE": "1", **{k: "1" for k in THREAD_KEYS}}
    inner = [sys.executable, "-I", str(PAYLOAD), mode, str(result)] + ([extra] if extra else [])
    spec = scope_spec(
        unit=f"{layer.slice_name.removesuffix('.slice')}-{name}", slice_name=layer.slice_name,
        worker=worker, cpu=worker_cpu(worker), worker_dir=wdir, cache=cache, env=env,
        chdir=work, inner=inner, wheel_dir=None, properties=properties,
    )  # fmt: skip
    if not bwrap_wrapped:  # informational no-bwrap probe only
        spec["argv"] = ["taskset", "-c", str(worker_cpu(worker)), *inner]
    spec["result"] = str(result)
    return spec


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def run_smoke(out: Path, work: Path) -> dict:
    uid = uuid.uuid4().hex[:8]
    slice_name = f"p0-cont-smoke-{uid}.slice"
    layer = SystemdLayer(slice_name)
    work.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"schema": "phase06-package0-continuation-harness-smoke-v1", "slice": slice_name,
                      "payload": "non-scientific; stdlib only; no indoria import"}  # fmt: skip
    t_start = time.monotonic()
    problems: list[str] = []
    layer.prepare()
    layer.start_anchor()
    try:
        evidence["slice_readback"] = layer.readback_slice()
        slice_problems = [
            p for p in verify_limits(evidence["slice_readback"], EXPECTED_SLICE)
            if p != "no_pid_membership"
        ]  # fmt: skip
        if slice_problems:
            problems.append(f"slice_readback:{slice_problems}")

        # ---- 6 concurrent load scopes
        specs = [_spec(layer, work, f"load{k}", k, "load") for k in range(6)]
        handles = {s["unit"]: layer.launch(s) for s in specs}
        scopes = {s["unit"]: {"cpu_pin": s["cpu"], "readback": layer.readback(s["unit"]),
                              "max_pids": 0, "max_tree_pids": 0, "swap_max_seen": 0,
                              "cpu_last": 0.0, "rss_peak": 0} for s in specs}  # fmt: skip
        for s in specs:
            sc = scopes[s["unit"]]
            sc["limit_problems"] = verify_limits(sc["readback"], EXPECTED_SCOPE)
        deadline = time.monotonic() + 60
        while any(h.poll() is None for h in handles.values()) and time.monotonic() < deadline:
            for s in specs:
                u, sc = s["unit"], scopes[s["unit"]]
                cpu = layer.scope_cpu_seconds(u)
                if cpu is not None:
                    sc["cpu_last"] = max(sc["cpu_last"], cpu)
                roots = layer.scope_root_pids(u)
                tree = process_tree_pids(layer, roots)
                sc["max_pids"] = max(sc["max_pids"], len(roots))
                sc["max_tree_pids"] = max(sc["max_tree_pids"], len(tree))
                sc["rss_peak"] = max(sc["rss_peak"], sum(layer.process_rss_bytes(p) for p in tree))
                swap = layer.scope_swap_current(u)
                sc["swap_max_seen"] = max(sc["swap_max_seen"], swap or 0)
            time.sleep(0.1)
        for s in specs:
            sc = scopes[s["unit"]]
            res = _read(s["result"]) or {}
            sc["result"] = res
            sc["exit_code"] = handles[s["unit"]].poll()
            sc["affinity_ok"] = res.get("affinity") == [s["cpu"]]
            sc["network_blocked"] = str(res.get("external_connect", "")).startswith("blocked")
            sc["descendants_visible"] = sc["max_tree_pids"] >= 3
            if sc["limit_problems"] or not (sc["affinity_ok"] and sc["network_blocked"]):
                problems.append(f"load_scope_check_failed:{s['unit']}")
            if sc["swap_max_seen"] != 0 or sc["exit_code"] != 0:
                problems.append(f"load_scope_swap_or_exit:{s['unit']}")
            if not sc["descendants_visible"]:
                problems.append(f"descendants_not_visible:{s['unit']}")
        slice_cpu = layer.slice_cpu_seconds()
        scope_sum = sum(sc["cpu_last"] for sc in scopes.values())
        evidence["load_scopes"] = scopes
        evidence["cpu"] = {
            "expected_seconds_approx": 24.0, "slice_final_read_seconds": slice_cpu,
            "scope_sum_last_observed_seconds": scope_sum,
            "discrepancy_seconds": None if slice_cpu is None else slice_cpu - scope_sum,
        }  # fmt: skip
        if slice_cpu is None:
            problems.append("slice_cpu_unavailable")

        # ---- OOM scope
        oom_props = ["MemoryMax=33554432", "MemorySwapMax=0", "CPUQuota=100%", "IPAddressDeny=any"]
        oom = _spec(layer, work, "oom", 0, "oom", properties=oom_props)
        handle = layer.launch(oom)
        oom_kills, readback = 0, layer.readback(oom["unit"])
        evidence_oom_pre = layer.scope_result(oom["unit"])
        deadline = time.monotonic() + 30
        while handle.poll() is None and time.monotonic() < deadline:
            value = layer.scope_oom_kills(oom["unit"])
            oom_kills = max(oom_kills, value or 0)
            time.sleep(0.01)
        result = layer.scope_result(oom["unit"])
        evidence["oom_scope"] = {
            "memory_max_readback": (readback or {}).get("memory.max"),
            "oom_kill_events_observed_while_alive": oom_kills,
            "systemd_scope_result": result,
            "scope_client_exit_code": handle.poll(),
            "result_before_exit": evidence_oom_pre,
            "note": "OOMPolicy=stop: systemd stops the whole scope after a kernel OOM kill",
            "detected": result == "oom-kill",
        }
        layer.reset_failed(oom["unit"])
        if not evidence["oom_scope"]["detected"]:
            problems.append("oom_not_detected")

        # ---- cancel scope
        lin = _spec(layer, work, "linger", 1, "linger")
        handle = layer.launch(lin)
        deadline = time.monotonic() + 15
        info = None
        while info is None and time.monotonic() < deadline:
            info = _read(lin["result"])
            time.sleep(0.05)
        pids = sorted(process_tree_pids(layer, layer.scope_root_pids(lin["unit"])))
        layer.terminate_scope(lin["unit"])
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (
            handle.poll() is None or any(_alive(p) for p in pids)
        ):
            time.sleep(0.05)
        evidence["cancel_scope"] = {
            "pids_before_terminate": pids,
            "children_reported": (info or {}).get("children"),
            "alive_after_terminate": [p for p in pids if _alive(p)],
            "scope_client_exited": handle.poll() is not None,
            "seconds_to_terminate": round(10 - (deadline - time.monotonic()), 2),
        }
        if evidence["cancel_scope"]["alive_after_terminate"] or not pids:
            problems.append("cancel_left_descendants")

        # ---- informational: does IPAddressDeny alone block loopback (no bwrap)?
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        probe = _spec(layer, work, "ipdeny", 2, "loopback", extra=str(listener.getsockname()[1]),
                      bwrap_wrapped=False)  # fmt: skip
        handle = layer.launch(probe)
        deadline = time.monotonic() + 15
        while handle.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        listener.close()
        res = _read(probe["result"]) or {}
        evidence["ip_address_deny_alone_blocks_loopback"] = str(
            res.get("loopback_connect", "")
        ).startswith("blocked")
        evidence["ip_address_deny_probe_result"] = res.get("loopback_connect")
    finally:
        layer.stop_anchor()
        parts = slice_name.removesuffix(".slice").split("-")
        # dashes in slice names mean hierarchy; stopping the top-most created slice stops children
        top_down = ["-".join(parts[:depth]) + ".slice" for depth in range(1, len(parts))]
        listing = ""
        for _ in range(20):
            for name in (*top_down, slice_name):
                subprocess.run(
                    ["systemctl", "--user", "stop", name], capture_output=True, check=False
                )
            subprocess.run(
                ["systemctl", "--user", "reset-failed"], capture_output=True, check=False
            )
            time.sleep(0.25)
            listing = subprocess.run(
                ["systemctl", "--user", "list-units", "--all", "--no-legend", "p0*"],
                capture_output=True, text=True, check=False,
            ).stdout.strip()  # fmt: skip
            if not listing:
                break
        evidence["remaining_units_after_cleanup"] = listing
        if listing:
            problems.append("units_remain_after_cleanup")
    evidence["wall_seconds"] = time.monotonic() - t_start
    evidence["problems"] = problems
    evidence["passed"] = not problems
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True, default=str) + "\n")
    return evidence


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args(argv)
    evidence = run_smoke(args.out, args.work)
    print(json.dumps({"passed": evidence["passed"], "problems": evidence["problems"]}))
    return 0 if evidence["passed"] else 1


__all__ = ["main", "os", "run_smoke", "scope_properties"]

if __name__ == "__main__":
    raise SystemExit(main())
