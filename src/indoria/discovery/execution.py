"""Governed execution of the prospective benchmark.

metadata -> canonical pool -> deterministic selection -> selection seal -> per-window worker
(product acquisition, Arm A, Arm B or typed unavailable record, candidate packets, arm seals)
-> verification that every arm record is sealed -> truth provider -> scoring -> metrics ->
acceptance verdict -> execution receipt. Every scientific parameter comes from the frozen package or
frozen code; nothing is supplied interactively. One process per window.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

from indoria.discovery import acceptance, metadata, metrics, records, scoring
from indoria.discovery.config import FROZEN
from indoria.discovery.records import build_arm_payload, canonical, sha256_text
from indoria.discovery.sealing import ArmSeal, TruthGate, TruthSeparationError, seal_arm_output, verify_seal
from indoria.discovery.selection import SelectionRule, select_windows
from indoria.discovery.truth import WindowTruth
from indoria.discovery.truth_provider import ArtificialObjectProvider, SkybotTruthProvider
from indoria.discovery.window_exec import ARMS, TYPED_FAILURES, _failed_payload, execute_window, write_text  # noqa: F401

class AuthorisationError(RuntimeError):
    pass


class Audit:
    """Append-only hash-chained event log used for the truth-separation proof."""

    def __init__(self, path: Path):
        self.path, self.n, self.prev = path, 0, "0" * 64
        if path.exists():
            for line in path.read_text().splitlines():
                self.n += 1
                self.prev = json.loads(line)["chain"]

    def event(self, kind: str, **fields) -> int:
        self.n += 1
        body = {"seq": self.n, "kind": kind, **fields}
        body["chain"] = sha256_text(self.prev + canonical(body))
        self.prev = body["chain"]
        with self.path.open("a") as f:
            f.write(json.dumps(body, sort_keys=True) + "\n")
        return self.n

    def events(self) -> list[dict]:
        return [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []


# --------------------------------------------------------------------------------- evaluation ----
def _wcs(header_string: str) -> WCS:
    return WCS(fits.Header.fromstring(header_string))


def truth_windows_from_geometry(out: Path, window_ids: list[str]) -> dict:
    windows = {}
    for wid in window_ids:
        g = json.loads((Path(out) / "windows" / wid / "geometry.json").read_text())
        exps = []
        for e in g["exposures"]:
            w, (ny, nx) = _wcs(e["wcs_header"]), e["shape"]
            def ok(ra, dec, w=w, ny=ny, nx=nx):
                x, y = w.world_to_pixel_values(ra, dec)
                return bool(20 <= x < nx - 20 and 20 <= y < ny - 20)
            exps.append({"exposure_id": e["exposure_id"], "midpoint_tai_mjd": e["midpoint_tai_mjd"], "midpoint_utc": e["midpoint_utc"], "footprint_ok": ok})
        windows[wid] = {"center": tuple(g["center"]), "radius_deg": g["radius_deg"], "exposures": exps}
    return windows


class _AuditedProvider:
    def __init__(self, inner, audit: Audit):
        self.inner, self.audit = inner, audit

    def query(self, window_id: str):
        self.audit.event("truth_query", window_id=window_id)
        return self.inner.query(window_id)


def evaluate_outputs(out: Path, selection_manifest: dict, skybot_transport, *, adjudications: dict | None = None,
                     artificial: ArtificialObjectProvider | None = None) -> dict:
    out = Path(out)
    audit = Audit(out / "audit.jsonl")
    sealed = out / "sealed"
    windows = selection_manifest["windows"]
    sel_sha = sha256_text(canonical(selection_manifest))
    payloads, seal_ok = {}, {}
    for w in windows:
        for arm in ARMS:
            seal = ArmSeal(**json.loads((sealed / f"{w['window_id']}.{arm}.seal.json").read_text()))
            try:
                verify_seal(sealed, seal)
                seal_ok[(w["window_id"], arm)] = True
                audit.event("arm_seal_verified", window_id=w["window_id"], arm=arm, payload_sha256=seal.payload_sha256)
            except TruthSeparationError:
                seal_ok[(w["window_id"], arm)] = False
                audit.event("arm_seal_FAILED", window_id=w["window_id"], arm=arm)
            payloads[(w["window_id"], arm)] = json.loads((sealed / seal.path).read_text())
    last_seal_seq = audit.n
    gate = TruthGate(sealed, selection_manifest)
    geometry = truth_windows_from_geometry(out, [w["window_id"] for w in windows if (out / "windows" / w["window_id"] / "geometry.json").exists()])
    provider = SkybotTruthProvider(geometry, skybot_transport, out / "truth" / "raw")
    audit.event("truth_gate_opening")
    truth_by_window: dict[str, WindowTruth] = {}
    try:
        opened = gate.open(_AuditedProvider(_Partial(provider, geometry), audit))
        truth_by_window = opened
    except TruthSeparationError as err:
        audit.event("truth_gate_refused", reason=str(err))
    queries = [e for e in audit.events() if e["kind"] == "truth_query"]
    truth_calls_before_seals = sum(1 for e in queries if e["seq"] < last_seal_seq)
    opened_after = bool(truth_by_window) and all(e["seq"] > last_seal_seq for e in queries)
    # ---- scoring, acceptance
    arm_scores = {a: [] for a in ARMS}
    arm_windows = {a: [] for a in ARMS}
    adjudications = adjudications or {}
    for w in windows:
        wid = w["window_id"]
        wr = json.loads((out / "windows" / wid / "worker-result.json").read_text()) if (out / "windows" / wid / "worker-result.json").exists() else {}
        res = wr.get("resources", {})
        for arm in ARMS:
            payload = payloads[(wid, arm)]
            status = payload.get("status", "EXECUTED")
            rec = acceptance.WindowRecord(wid, status if status in ("EXECUTED", "ARM_B_UNAVAILABLE") else "FAILED",
                                          failure=(payload.get("failure") or {}).get("type"), seal_verified=seal_ok[(wid, arm)],
                                          wall_seconds=res.get("wall_seconds"), peak_rss_gib=res.get("peak_rss_gib"), scratch_gib=res.get("scratch_gib"),
                                          adjudications={k: v for k, v in adjudications.get(arm, {}).items()})
            if status == "EXECUTED" and wid in truth_by_window:
                score = scoring.score_window(payload, truth_by_window[wid])
                rec.score = score
                rec.coverage_complete_tiles = bool(payload["coverage"]["complete_exactly_once"])
                arm_scores[arm].append(score)
            elif status == "EXECUTED":
                rec.coverage_complete_tiles = bool(payload["coverage"]["complete_exactly_once"])
            arm_windows[arm].append(rec)
    verdicts, summaries = {}, {}
    for arm in ARMS:
        ev = acceptance.ArmEvidence(arm, arm_windows[arm], len(windows), opened_after, truth_calls_before_seals)
        verdicts[arm] = acceptance.evaluate_arm(ev)
        summaries[arm] = scoring.summarize(arm_scores[arm]) if arm_scores[arm] else {}
    artificial = artificial or ArtificialObjectProvider()
    unresolved = [{"candidate_id": c} for s in arm_scores["A"] + arm_scores["B"] for c in s["unresolved_candidate_ids"]]
    result = {
        "selection_manifest_sha256": sel_sha, "config_sha256": FROZEN.sha256(), "verdicts": verdicts, "scoring_summary": summaries,
        "operational": {a: metrics.operational_summary([p for (wid, arm), p in payloads.items() if arm == a]) for a in ARMS},
        "arm_comparison": metrics.compare_arms(arm_scores["A"], arm_scores["B"]),
        "adjudication_report": {a: metrics.adjudication_report(arm_scores[a], adjudications.get(a, {})) for a in ARMS},
        "artificial_object_dispositions": [vars(x) for x in artificial.check(unresolved)],
        "truth_audit": {"events": len(audit.events()), "last_seal_seq": last_seal_seq, "truth_queries": len(queries),
                        "truth_calls_before_seals": truth_calls_before_seals, "opened_after_all_seals": opened_after, "chain_head": audit.prev},
        "per_window_scores": {f"{s['window_id']}.{a}": s for a in ARMS for s in arm_scores[a]},
    }
    write_text(out / "acceptance-result.json", json.dumps(result, indent=1, sort_keys=True, default=float))
    return result


class _Partial:
    """Wrap the provider so a window without geometry (e.g. a failed window) yields incomplete truth."""

    def __init__(self, provider, geometry):
        self.provider, self.geometry = provider, geometry

    def query(self, window_id):
        if window_id not in self.geometry:
            return WindowTruth(window_id, (), {}, {}, (), False, {"error": "window has no geometry (acquisition failed)"})
        return self.provider.query(window_id)


# ------------------------------------------------------------------------------- orchestrator ----
def load_freeze(freeze_path: Path, authorisation_path: Path | None, *, offline_fixture: bool) -> tuple[dict, str]:
    text = Path(freeze_path).read_text()
    freeze_sha = hashlib.sha256(text.encode()).hexdigest()
    package = json.loads(text)
    if package["configuration"]["sha256"] != FROZEN.sha256():
        raise AuthorisationError("code configuration differs from the frozen configuration")
    if not offline_fixture:
        if authorisation_path is None or not Path(authorisation_path).exists():
            raise AuthorisationError("no execution authorisation record")
        auth = json.loads(Path(authorisation_path).read_text())
        if auth.get("freeze_sha256") != freeze_sha or auth.get("execution_authorised") is not True:
            raise AuthorisationError("authorisation record does not authorise this exact freeze package")
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if head != package["code"]["commit"]:
            raise AuthorisationError("checked-out code is not the frozen commit")
    return package, freeze_sha


def run_benchmark(out: Path, freeze_path: Path, authorisation_path: Path | None, *, metadata_transport, skybot_transport,
                  exposure_exclusions: dict, offline_fixture_root: Path | None = None, rule: SelectionRule | None = None,
                  python: str = sys.executable) -> dict:
    offline = offline_fixture_root is not None
    package, freeze_sha = load_freeze(freeze_path, authorisation_path, offline_fixture=offline)
    if rule is not None and not offline:
        raise AuthorisationError("selection rule overrides are only permitted in offline fixture mode")
    rule = rule or SelectionRule()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    audit = Audit(out / "audit.jsonl")
    audit.event("start", freeze_sha256=freeze_sha, mode="offline_fixture" if offline else "production")
    # 1. metadata -> canonical pool
    raw_dir = out / "metadata" / "raw"
    def store(digest, body):
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / f"{digest}.csv").write_bytes(body)
    parsed, log = metadata.fetch_metadata(rule, metadata_transport, store)
    pool = metadata.canonical_pool(parsed.rows)
    pool_sha = metadata.sha256_json(pool)
    write_text(out / "metadata" / "pool.json", canonical(pool))
    write_text(out / "metadata" / "log.json", canonical({"chunks": log, "rejected": parsed.rejected, "duplicates": parsed.duplicates, "pool_sha256": pool_sha}))
    audit.event("metadata_pool", pool_sha256=pool_sha, rows=len(pool))
    # 2-3. deterministic selection (seed = freeze package SHA-256) and its seal
    selection = select_windows(pool, freeze_sha, rule, excluded_exposure_ids=set(exposure_exclusions["exposure_ids"]),
                               excluded_fields_nights={tuple(x) for x in exposure_exclusions["field_nights"]})
    selection["metadata_pool_sha256"] = pool_sha
    selection["exclusion_manifest_sha256"] = exposure_exclusions["sha256"]
    sel_sha = write_text(out / "selection" / "selection-manifest.json", canonical(selection), readonly=True)
    audit.event("selection_sealed", selection_sha256=sel_sha, status=selection["status"])
    if selection["status"] != "SELECTED":
        receipt = {"status": "SELECTION_SHORTFALL_INCONCLUSIVE", "freeze_sha256": freeze_sha, "selection_sha256": sel_sha,
                   "stratum_counts_selected": selection["stratum_counts_selected"], "stratum_counts_available": selection["stratum_counts_available"],
                   "pixels_opened": False}
        write_text(out / "EXECUTION-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True))
        return receipt
    # 4. one worker process per window
    for w in selection["windows"]:
        cmd = [python, "-m", "indoria.discovery.window_worker", "--out", str(out), "--window-id", w["window_id"]]
        if offline:
            cmd += ["--offline-fixture-root", str(offline_fixture_root)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        audit.event("window_worker", window_id=w["window_id"], returncode=proc.returncode)
        if proc.returncode != 0:  # a crashed worker still gets typed failed seals so the gate stays complete
            exc = RuntimeError(f"worker exit {proc.returncode}: {proc.stderr[-300:]}")
            for arm in ARMS:
                if not (out / "sealed" / f"{w['window_id']}.{arm}.seal.json").exists():
                    seal_arm_output(out / "sealed", arm, w["window_id"], _failed_payload(arm, w["window_id"], FROZEN.sha256(), exc, True), sel_sha)
    # 5-9. verification, truth, scoring, metrics, acceptance
    result = evaluate_outputs(out, selection, skybot_transport)
    receipt = {"status": "EXECUTED", "mode": "offline_fixture" if offline else "production", "freeze_sha256": freeze_sha,
               "code_commit": package["code"]["commit"], "metadata_pool_sha256": pool_sha, "selection_sha256": sel_sha,
               "verdicts": {a: result["verdicts"][a]["verdict"] for a in ARMS}, "truth_audit": result["truth_audit"],
               "acceptance_result_sha256": hashlib.sha256((out / "acceptance-result.json").read_bytes()).hexdigest()}
    write_text(out / "EXECUTION-RECEIPT.json", json.dumps(receipt, indent=1, sort_keys=True))
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*"))
              if p.is_file() and "products" not in p.parts and "packets" not in p.parts and p.name != "FILE-HASHES.json"}
    write_text(out / "FILE-HASHES.json", json.dumps(hashes, indent=1, sort_keys=True))
    return receipt
