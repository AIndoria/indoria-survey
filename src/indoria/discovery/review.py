"""Blind human serendipity record (pre-truth). Append-only marks, then an immutable seal or an explicit waiver.

A mark says only "this looks like X here"; the reviewer is never asked whether it is known, novel or real.
Nothing in this module reads truth, candidates or scores, and nothing here can alter an algorithmic record.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

from indoria.discovery.records import canonical
from indoria.discovery.visual_spec import CATEGORIES, PRODUCTS, WINDOW_REVIEW_STATUS

TILES = tuple(f"r{r}c{c}" for r in range(3) for c in range(3))


class ReviewError(RuntimeError):
    pass


def _dir(out: Path) -> Path:
    return Path(out) / "review"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _assert_pre_truth(out: Path) -> None:
    """Revision 6: the review record is closed once pipeline truth has begun or the run is terminal."""
    from indoria.discovery.governance import TruthStartedError, assert_pre_truth, verify_audit_file

    try:
        assert_pre_truth(out, verify_audit_file(Path(out) / "audit.jsonl")[2])
    except TruthStartedError as exc:
        raise ReviewError(str(exc)) from exc
    except Exception as exc:  # TerminalStateError or a broken chain: no review change
        raise ReviewError(f"review refused: {exc}") from exc


def _write_readonly_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.chmod(0o644)
        tmp.unlink()
    tmp.write_text(text)
    tmp.chmod(0o444)
    os.replace(tmp, path)


def is_sealed(out: Path) -> bool:
    return (_dir(out) / "REVIEW-SEAL.json").exists()


def is_waived(out: Path) -> bool:
    return (_dir(out) / "REVIEW-WAIVER.json").exists()


def read_marks(out: Path) -> list[dict]:
    p = _dir(out) / "marks.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _visual_manifest(out: Path, window_id: str) -> dict:
    p = Path(out) / "visual" / window_id / "visual-manifest.json"
    if not p.exists():
        raise ReviewError(f"no visual products exist for window {window_id}; the visual stage must run before review")
    return json.loads(p.read_text())


def tile_xy_to_frame(out: Path, window_id: str, tile: str, tile_xy: tuple[float, float], frame: int, product: str) -> dict:
    """Deterministic conversion of a position read from the displayed tile image (origin lower-left of the
    outer window, +y up, pixels) to detector/reference pixel coordinates and, where defined, RA/Dec."""
    m = _visual_manifest(out, window_id)
    t = next(x for x in m["tiles"] if x["tile"] == tile)
    ox0, _, oy0, _ = t["outer"]
    x, y = ox0 + float(tile_xy[0]), oy0 + float(tile_xy[1])
    geometry = json.loads((Path(out) / "windows" / window_id / "geometry.json").read_text())
    ident = m["chronological_exposures"][frame - 1]
    exposures = {g["exposure_id"]: g for g in geometry["exposures"]}
    if product == "science-native":
        g = exposures[ident["exposure_id"]]
        system = f"native detector pixels of exposure {ident['exposure_id']}"
    else:
        g = exposures[m["reference_exposure_id"]]
        system = f"registered reference grid (exposure {m['reference_exposure_id']})"
    wcs = WCS(fits.Header.fromstring(g["wcs_header"]))
    ra, dec = (float(v) for v in wcs.pixel_to_world_values(x, y))
    return {"frame_xy": [x, y], "ra_deg": ra, "dec_deg": dec, "coordinate_system": system}


def add_mark(out: Path, *, window_id: str, tile: str, products: list[str], frames: list[int], category: str, text: str,
             reviewer: str, tile_xy: tuple[float, float] | None = None, clock=_now) -> dict:
    out = Path(out)
    _assert_pre_truth(out)
    if is_sealed(out) or is_waived(out):
        raise ReviewError("the review record is sealed or waived and is immutable")
    if category not in CATEGORIES:
        raise ReviewError(f"category must be one of {CATEGORIES}")
    if tile not in TILES:
        raise ReviewError(f"tile must be one of {TILES}")
    bad = [p for p in products if p not in PRODUCTS]
    if bad or not products:
        raise ReviewError(f"products must be a non-empty subset of {PRODUCTS}")
    m = _visual_manifest(out, window_id)
    n = len(m["chronological_exposures"])
    if any(not 1 <= f <= n for f in frames):
        raise ReviewError(f"frames must lie in 1..{n}")
    if not reviewer.strip():
        raise ReviewError("reviewer identity is required")
    marks = read_marks(out)
    rec = {"review_id": f"M{len(marks) + 1:04d}", "window_id": window_id, "tile": tile, "products": sorted(products), "frames": sorted(frames),
           "category": category, "text": text, "reviewer": reviewer, "timestamp_utc": clock(), "tile_xy": list(tile_xy) if tile_xy else None}
    if tile_xy is not None:
        first = frames[0] if frames else 1
        rec["position"] = tile_xy_to_frame(out, window_id, tile, tile_xy, first, products[0])
    else:
        rec["position"] = None
    rec["prev_chain"] = marks[-1]["chain"] if marks else "0" * 64
    rec["chain"] = _sha(rec["prev_chain"] + canonical({k: v for k, v in rec.items() if k != "chain"}))
    d = _dir(out)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "marks.jsonl").open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def seal_review(out: Path, *, reviewer: str, reviewed_windows: list[str], all_windows: list[str], clock=_now) -> dict:
    """'Review complete'. Windows not declared reviewed are recorded NOT_REVIEWED (never a negative observation)."""
    out = Path(out)
    _assert_pre_truth(out)
    if is_sealed(out):
        raise ReviewError("already sealed")
    if is_waived(out):
        raise ReviewError("the review was waived; it cannot also be sealed")
    marks = read_marks(out)
    unknown = set(reviewed_windows) - set(all_windows)
    if unknown:
        raise ReviewError(f"unknown windows: {sorted(unknown)}")
    stray = {m["window_id"] for m in marks} - set(reviewed_windows)
    if stray:
        raise ReviewError(f"marks exist for windows not declared reviewed: {sorted(stray)}")
    status = {w: ("REVIEWED" if w in reviewed_windows else "NOT_REVIEWED") for w in all_windows}
    assert set(status.values()) <= set(WINDOW_REVIEW_STATUS)
    body = {"reviewer": reviewer, "sealed_utc": clock(), "window_status": status, "marks": len(marks),
            "marks_sha256": _sha(canonical(marks)), "marks_chain_head": marks[-1]["chain"] if marks else None,
            "visual_stage_record_sha256": hashlib.sha256((out / "visual" / "VISUAL-STAGE-RECORD.json").read_bytes()).hexdigest(),
            "execute_binding": execute_binding(out)}
    path = _dir(out) / "REVIEW-SEAL.json"
    _dir(out).mkdir(parents=True, exist_ok=True)
    _write_readonly_atomic(path, canonical(body))
    mp = _dir(out) / "marks.jsonl"
    if mp.exists():
        mp.chmod(0o444)
    return body


def waive_review(out: Path, *, reviewer: str, reason: str, clock=_now) -> dict:
    out = Path(out)
    _assert_pre_truth(out)
    if is_sealed(out) or is_waived(out):
        raise ReviewError("the review record is already sealed or waived")
    if read_marks(out):
        raise ReviewError("marks already exist; seal them instead of waiving")
    body = {"reviewer": reviewer, "reason": reason, "waived_utc": clock(), "windows": "ALL_NOT_REVIEWED", "execute_binding": execute_binding(out),
            "visual_stage_record_sha256": hashlib.sha256((out / "visual" / "VISUAL-STAGE-RECORD.json").read_bytes()).hexdigest()}
    _dir(out).mkdir(parents=True, exist_ok=True)
    _write_readonly_atomic(_dir(out) / "REVIEW-WAIVER.json", canonical(body))
    return body


def _verify_binding(out: Path, record: dict) -> None:
    """A seal or waiver is valid only for the exact execute receipt and visual-stage record it was made against."""
    current = execute_binding(out)
    if record.get("execute_binding") != current:
        raise ReviewError("the review record is not bound to this execute stage (transplanted, premature or stale)")
    vsha = hashlib.sha256((out / "visual" / "VISUAL-STAGE-RECORD.json").read_bytes()).hexdigest()
    if record.get("visual_stage_record_sha256") != vsha:
        raise ReviewError("the visual-stage record changed after the review was sealed or waived")


def verify_review(out: Path) -> dict:
    """State of the human-review gate for finalize: re-hashes the seal against the marks."""
    out = Path(out)
    if is_sealed(out):
        seal = json.loads((_dir(out) / "REVIEW-SEAL.json").read_text())
        marks = read_marks(out)
        if _sha(canonical(marks)) != seal["marks_sha256"] or len(marks) != seal["marks"]:
            raise ReviewError("review marks changed after sealing")
        _verify_binding(out, seal)
        return {"state": "SEALED", "seal_sha256": hashlib.sha256((_dir(out) / "REVIEW-SEAL.json").read_bytes()).hexdigest(), "window_status": seal["window_status"]}
    if is_waived(out):
        _verify_binding(out, json.loads((_dir(out) / "REVIEW-WAIVER.json").read_text()))
        return {"state": "WAIVED", "waiver_sha256": hashlib.sha256((_dir(out) / "REVIEW-WAIVER.json").read_bytes()).hexdigest()}
    return {"state": "OPEN"}


def execute_binding(out: Path) -> dict:
    """Identity of the exact execute stage this review record belongs to (recomputed from the files on disk)."""
    out = Path(out)
    rp, vp = out / "EXECUTE-RECEIPT.json", out / "visual" / "VISUAL-STAGE-RECORD.json"
    if not rp.exists() or not vp.exists():
        raise ReviewError("the execute receipt and the visual-stage record must exist before a review is recorded")
    receipt = json.loads(rp.read_text())
    return {"execute_receipt_sha256": hashlib.sha256(rp.read_bytes()).hexdigest(), "visual_stage_record_file_sha256": hashlib.sha256(vp.read_bytes()).hexdigest(),
            "visual_stage_record_sha256": receipt.get("visual_stage_record_sha256"), "freeze_sha256": receipt.get("freeze_sha256"),
            "selection_sha256": receipt.get("selection_sha256"), "window_ids": receipt.get("window_ids")}


def blank_status(all_windows: list[str]) -> dict:
    return {w: "NOT_REVIEWED" for w in all_windows}


__all__ = ["ReviewError", "add_mark", "seal_review", "waive_review", "verify_review", "read_marks", "is_sealed", "is_waived", "tile_xy_to_frame"]
