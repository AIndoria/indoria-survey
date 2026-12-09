"""Blind whole-field visual products for one window (post-seal, pre-truth, candidate-independent).

Inputs are only already-acquired image products (hash-checked against the acquisition provenance and the
sealed arm records) and frozen specification. No candidate, truth, catalog or annotation enters any image.
Reads sealed records; never writes to them. Imports no truth/scoring/provider/acceptance/gate module.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from indoria.discovery.config import FROZEN
from indoria.discovery.differencing import background_subtract, leave_one_out, warp
from indoria.discovery.frontend_a import _window_grid, align_window, window_scales
from indoria.discovery.frontend_b import load_difference
from indoria.discovery.records import canonical
from indoria.discovery.seal_io import ArmSeal, TruthSeparationError, verify_seal
from indoria.discovery.visual_spec import (
    PRODUCT_LABEL,
    PRODUCTS,
    VISUAL,
    VisualSpec,
    contact_layout,
    plan_visual_tiles,
    tile_coverage,
)
from indoria.images.preparation import prepare_exposure

ARMS = ("A", "B")


class VisualOrderError(RuntimeError):
    """The visual stage was requested before every algorithmic record was sealed and verified."""


def _write(path: Path, data: bytes | str, *, readonly: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(0o644)
    raw = data.encode() if isinstance(data, str) else data
    path.write_bytes(raw)
    if readonly:
        path.chmod(0o444)
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------ display ----
def stretch_bounds(frames: list[np.ndarray], spec: VisualSpec = VISUAL) -> tuple[float, float]:
    """Frozen rule: median - lo_sigma*s .. median + hi_sigma*s over the pooled finite pixels of all frames."""
    vals = np.concatenate([f[np.isfinite(f)].ravel() for f in frames]) if frames else np.empty(0)
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    s = float(spec.mad_to_sigma * np.median(np.abs(vals - med)))
    s = s if s > 0 else 1.0
    return med - spec.stretch_lo_sigma * s, med + spec.stretch_hi_sigma * s


def to_grey(a: np.ndarray, lo: float, hi: float, spec: VisualSpec = VISUAL) -> np.ndarray:
    """8-bit display image quantised to ``spec.grey_levels`` levels; +y up (rows flipped)."""
    x = np.clip((np.nan_to_num(a, nan=lo, posinf=hi, neginf=lo) - lo) / (hi - lo), 0.0, 1.0)
    level = np.floor(x * (spec.grey_levels - 1) + 0.5)
    return np.ascontiguousarray((level * (255.0 / (spec.grey_levels - 1))).round().astype(np.uint8)[::-1])


def _font(spec: VisualSpec):
    try:
        return ImageFont.load_default(size=spec.banner_font_px)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def framed(grey: np.ndarray, lines: list[str], spec: VisualSpec = VISUAL) -> Image.Image:
    """Banner strip above the frame (text never overlays pixels)."""
    h, w = grey.shape
    img = Image.new("L", (w, h + spec.banner_px), 0)
    draw = ImageDraw.Draw(img)
    font = _font(spec)
    for i, text in enumerate(lines):
        draw.text((3, 2 + i * (spec.banner_font_px + 1)), text, fill=255, font=font)
    img.paste(Image.fromarray(grey), (0, spec.banner_px))
    return img


def contact_sheet(frames: list[Image.Image], spec: VisualSpec = VISUAL, gap: int = 4) -> Image.Image:
    rows, cols = contact_layout(len(frames), spec)
    fw, fh = frames[0].size
    sheet = Image.new("L", (cols * fw + (cols + 1) * gap, rows * fh + (rows + 1) * gap), 96)
    for k, f in enumerate(frames):
        r, c = divmod(k, cols)
        sheet.paste(f, (gap + c * (fw + gap), gap + r * (fh + gap)))
    return sheet


def save_gif(frames: list[Image.Image], path: Path, spec: VisualSpec = VISUAL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=spec.gif_frame_ms, loop=0, optimize=False)


def save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=False, compress_level=6)


# ------------------------------------------------------------------------------------- inputs ----
def _filefracday(science_path: str) -> str:
    m = re.search(r"ztf_(\d{14})_", Path(science_path).name)
    return m.group(1) if m else Path(science_path).name


def north_position_angle_deg(wcs, shape) -> float:
    ny, nx = shape
    x0, y0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    ra, dec = (float(v) for v in wcs.pixel_to_world_values(x0, y0))
    x1, y1 = (float(v) for v in wcs.world_to_pixel_values(ra, min(dec + 0.01, 89.9)))
    return float(math.degrees(math.atan2(x1 - x0, y1 - y0)))


def load_window_inputs(out: Path, window: dict) -> dict:
    """Prepared exposures plus provenance, verifying every product hash against provenance and sealed records."""
    out = Path(out)
    wid = window["window_id"]
    wdir = out / "windows" / wid
    prov_path = wdir / "acquired-products.json"
    if not prov_path.exists():
        return {"status": "WINDOW_NO_PIXELS", "reason": "acquisition failed; no acquired products exist for this window"}
    acq = json.loads(prov_path.read_text())
    if acq.get("outcome") != "ACQUIRED":  # revision 6 layout: typed window outcome + per-exposure products
        return {"status": "WINDOW_NO_PIXELS", "reason": f"window acquisition outcome {acq.get('outcome')} ({acq.get('failure_class')}); no usable products"}
    prov = acq["products"]
    sealed = out / "sealed"
    payloads = {}
    for arm in ARMS:
        seal_path = sealed / f"{wid}.{arm}.seal.json"
        if not seal_path.exists():
            raise VisualOrderError(f"arm {arm} of window {wid} is not sealed: visual products are generated only after sealing")
        seal = ArmSeal(**json.loads(seal_path.read_text()))
        try:
            verify_seal(sealed, seal)
        except TruthSeparationError as exc:
            raise VisualOrderError(str(exc)) from exc
        payloads[arm] = json.loads((sealed / seal.path).read_text())
    prepared, diff_paths = [], {}
    checks = {}
    for row in window["rows"]:
        e = prov[row["expid"]]
        for kind in ("science", "mask"):
            actual = sha256_file(Path(e[kind]["path"]))
            if actual != e[kind]["sha256"]:
                raise VisualOrderError(f"{kind} product of exposure {row['expid']} changed after acquisition")
            for arm in ARMS:
                sealed_prod = (payloads[arm].get("products") or {}).get(row["expid"], {}).get(kind)
                if sealed_prod and sealed_prod["sha256"] != actual:
                    raise VisualOrderError(f"{kind} product of exposure {row['expid']} differs from the sealed record")
            checks[f"{row['expid']}.{kind}"] = actual
        prepared.append(prepare_exposure(Path(e["science"]["path"]), Path(e["mask"]["path"]), row, exposure_id=row["expid"]))
        d = e.get("difference") or {}
        if d.get("status") == 200:
            if sha256_file(Path(d["path"])) != d["sha256"]:
                raise VisualOrderError(f"difference product of exposure {row['expid']} changed after acquisition")
            diff_paths[row["expid"]] = Path(d["path"])
    prepared.sort(key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))
    geometry = json.loads((wdir / "geometry.json").read_text())
    utc = {g["exposure_id"]: g["midpoint_utc"] for g in geometry["exposures"]}
    rows = {r["expid"]: r for r in window["rows"]}
    ident = [{"frame": k + 1, "exposure_id": e.exposure_id, "filefracday": _filefracday(str(e.science_path)),
              "midpoint_utc": utc[e.exposure_id], "filter": rows[e.exposure_id]["filtercode"]} for k, e in enumerate(prepared)]
    return {"status": "OK", "prepared": prepared, "diff_paths": diff_paths, "payloads": payloads, "identity": ident, "input_hashes": checks,
            "sealed_payload_sha256": {a: json.loads((sealed / f"{wid}.{a}.seal.json").read_text())["payload_sha256"] for a in ARMS}}


# ----------------------------------------------------------------------------------- generation ----
def _align_all(prepared, arrays, bads, ref, ra, dec, shape, origin, reg):
    """Warp (array, bad) pairs onto the tile grid of the reference exposure; the reference itself is sliced."""
    ox0, oy0 = origin
    out_v, out_b = [], []
    for e, a, b in zip(prepared, arrays, bads, strict=True):
        if e.exposure_id == ref.exposure_id:
            sl = (slice(oy0, oy0 + shape[0]), slice(ox0, ox0 + shape[1]))
            bad = b[sl] | ~np.isfinite(a[sl])
            out_v.append(np.where(bad, np.nan, a[sl]))
            out_b.append(bad)
        else:
            xi, yi = e.wcs.world_to_pixel_values(ra, dec)
            v, bad = warp(a, b, xi, yi, reg)
            out_v.append(v)
            out_b.append(bad)
    return out_v, out_b


def generate_window(out: Path, window: dict, spec: VisualSpec = VISUAL, *, make_zip: bool = True, cfg=FROZEN) -> dict:
    """Write every blind product for the window under out/visual/<window_id>/ and return the manifest."""
    t_start = time.monotonic()
    out = Path(out)
    wid = window["window_id"]
    vdir = out / "visual" / wid
    inputs = load_window_inputs(out, window)
    if inputs["status"] != "OK":
        manifest = {"window_id": wid, "spec_sha256": spec.sha256(), "status": inputs["status"], "reason": inputs["reason"], "tiles": []}
        _write(vdir / "visual-manifest.json", canonical(manifest), readonly=True)
        _write(vdir / "visual-cost.json", json.dumps({"wall_seconds": time.monotonic() - t_start, "disk_bytes": 0}))
        return manifest
    prepared, ident, reg = inputs["prepared"], inputs["identity"], cfg.registration
    ref = prepared[0]
    ny, nx = ref.image.shape
    tiles = plan_visual_tiles(ny, nx, spec)
    coverage = tile_coverage(ny, nx, tiles)
    if not coverage["complete_exactly_once"]:
        raise RuntimeError("visual tile cores do not partition the quadrant exactly once")
    sub_native = [background_subtract(e.image, e.mask.astype(bool), reg) for e in prepared]
    finite_only = [~np.isfinite(s) for s in sub_native]
    mask_by_id = {e.exposure_id: e.mask.astype(bool) for e in prepared}
    scales = window_scales(prepared, sub_native, reg)
    b_payload = inputs["payloads"]["B"]
    b_ids = list(b_payload.get("usable_exposure_ids") or []) if b_payload.get("status") == "EXECUTED" else []
    diffs = {}
    for e in prepared:
        if e.exposure_id in b_ids and e.exposure_id in inputs["diff_paths"]:
            data, _, _ = load_difference(inputs["diff_paths"][e.exposure_id], e.image.shape, e.wcs, cfg.arm_b)
            if data is not None:
                diffs[e.exposure_id] = data
    b_usable = [e for e in prepared if e.exposure_id in diffs]
    b_reason = None if b_usable else {"arm_b_status": b_payload.get("status"), "detail": b_payload.get("unavailable") or b_payload.get("failure")}
    manifest_tiles, failures = [], []
    for ti, tile in enumerate(tiles):
        ox0, ox1, oy0, oy1 = tile.outer
        origin, ra, dec = _window_grid(tile, ref.wcs)
        shape = ra.shape
        entry = {"tile": tile.name, "index": ti + 1, "core": list(tile.core), "outer": list(tile.outer), "products": {}}
        sets: dict[str, tuple[list[np.ndarray], list[dict]]] = {}
        try:
            sets["science-native"] = ([s[oy0:oy1, ox0:ox1] for s in sub_native], ident)
            reg_sci, _ = _align_all(prepared, sub_native, finite_only, ref, ra, dec, shape, origin, reg)
            sets["science-registered"] = (reg_sci, ident)
            aligned, bads = align_window(prepared, sub_native, ref.wcs, ra, dec, origin, shape, cfg)
            sets["arm-a-residual"] = ([d[0] for d in leave_one_out(aligned, bads, scales, reg)], ident)
            del aligned, bads
            if b_usable:
                dv, _ = _align_all(b_usable, [diffs[e.exposure_id] for e in b_usable], [mask_by_id[e.exposure_id] | ~np.isfinite(diffs[e.exposure_id]) for e in b_usable],
                                   ref, ra, dec, shape, origin, reg)
                b_ident = [i for i in ident if i["exposure_id"] in diffs]
                sets["arm-b-difference"] = ([np.where(np.isfinite(v), v, 0.0) for v in dv], b_ident)
        except Exception as exc:  # typed generation failure; nothing is silently omitted
            failures.append({"tile": tile.name, "stage": "frame_computation", "error": type(exc).__name__, "message": str(exc)[:300]})
        tdir = vdir / "tiles" / tile.name
        for product in PRODUCTS:
            if product == "arm-b-difference" and not b_usable:
                rec = {"product": product, "status": "ARM_B_UNAVAILABLE", **(b_reason or {})}
                _write(tdir / "arm-b-difference.UNAVAILABLE.json", canonical(rec))
                entry["products"][product] = {"status": "ARM_B_UNAVAILABLE", "file": f"tiles/{tile.name}/arm-b-difference.UNAVAILABLE.json"}
                continue
            if product not in sets:
                entry["products"][product] = {"status": "GENERATION_FAILED"}
                continue
            try:
                arrays, idents = sets[product]
                lo, hi = stretch_bounds(arrays, spec)
                kind, frame_kind = PRODUCT_LABEL[product]
                imgs = []
                for k, (a, idn) in enumerate(zip(arrays, idents, strict=True)):
                    lines = [f"WIN {wid[:20]}   TILE {tile.name} ({ti + 1}/9)   FRAME {k + 1}/{len(arrays)}",
                             f"FFD {idn['filefracday']}   UTC {idn['midpoint_utc'][:23]}Z   FILTER {idn['filter']}",
                             f"{kind} | {frame_kind} | core x[{tile.core[0]}:{tile.core[1]}] y[{tile.core[2]}:{tile.core[3]}] +{spec.display_halo_px}px halo"]
                    imgs.append(framed(to_grey(a, lo, hi, spec), lines, spec))
                gif, png = tdir / f"{product}.gif", tdir / f"{product}.contact.png"
                save_gif(imgs, gif, spec)
                save_png(contact_sheet(imgs, spec), png)
                if product == "science-registered":
                    step = max(1, math.ceil(max(arrays[0].shape) / spec.thumb_px))
                    save_png(Image.fromarray(to_grey(arrays[0][::step, ::step], lo, hi, spec)), tdir / "thumb.png")
                size = gif.stat().st_size + png.stat().st_size
                entry["products"][product] = {
                    "status": "OK", "frames": len(imgs), "stretch": [lo, hi], "gif": f"tiles/{tile.name}/{product}.gif", "contact_sheet": f"tiles/{tile.name}/{product}.contact.png",
                    "gif_sha256": sha256_file(gif), "contact_sheet_sha256": sha256_file(png), "bytes": size,
                    "note": "OVERSIZE_SOFT_CAP" if size > spec.soft_size_cap_mib * 2**20 else None,
                    "frame_identity": [{k: v for k, v in i.items()} for i in idents],
                }
            except Exception as exc:
                failures.append({"tile": tile.name, "product": product, "stage": "render", "error": type(exc).__name__, "message": str(exc)[:300]})
                entry["products"][product] = {"status": "GENERATION_FAILED"}
        manifest_tiles.append(entry)
        del sets
    pa = north_position_angle_deg(ref.wcs, ref.image.shape)
    manifest = {
        "window_id": wid, "status": "OK", "spec_id": spec.spec_id, "spec_sha256": spec.sha256(), "config_sha256": cfg.sha256(),
        "orientation": spec.orientation, "north_position_angle_deg_from_plus_y_toward_plus_x": pa,
        "reference_exposure_id": ref.exposure_id, "reference_shape_ny_nx": [ny, nx], "chronological_exposures": ident,
        "arm_b_usable_exposure_ids": [e.exposure_id for e in b_usable], "grid": {"rows": spec.grid_rows, "cols": spec.grid_cols,
        "halo_px": spec.display_halo_px, "coverage": coverage}, "tiles": manifest_tiles, "generation_failures": failures,
        "inputs": {"product_sha256": inputs["input_hashes"], "sealed_payload_sha256": inputs["sealed_payload_sha256"]},
        "registered_method": spec.registered_method, "native_method": spec.native_method, "scales": scales,
    }
    _write(vdir / "index.html", render_index(manifest, spec))
    if make_zip:
        write_review_zip(vdir, manifest, spec)
    manifest["index_sha256"] = sha256_file(vdir / "index.html")
    _write(vdir / "visual-manifest.json", canonical(manifest), readonly=True)
    disk = sum(f.stat().st_size for f in vdir.rglob("*") if f.is_file())
    _write(vdir / "visual-cost.json", json.dumps({"wall_seconds": round(time.monotonic() - t_start, 2), "disk_bytes": disk}))
    return manifest


# ------------------------------------------------------------------------------------ packaging ----
def render_index(manifest: dict, spec: VisualSpec = VISUAL) -> str:
    wid = manifest["window_id"]
    by = {t["tile"]: t for t in manifest["tiles"]}
    rows_html = []
    for r in reversed(range(spec.grid_rows)):  # +y up: row 2 is the top of the map
        cells = []
        for c in range(spec.grid_cols):
            t = by.get(f"r{r}c{c}")
            if t is None:
                cells.append("<td>missing</td>")
                continue
            links = []
            for p in PRODUCTS:
                info = t["products"][p]
                if info["status"] == "OK":
                    links.append(f'<div>{p}: <a href="{info["gif"]}" onclick="show(this.href);return false">blink</a> · '
                                 f'<a href="{info["contact_sheet"]}" onclick="show(this.href);return false">sheet</a></div>')
                elif info["status"] == "ARM_B_UNAVAILABLE":
                    links.append(f'<div>{p}: <a href="{info["file"]}">ARM_B_UNAVAILABLE</a></div>')
                else:
                    links.append(f"<div>{p}: GENERATION_FAILED</div>")
            thumb = f'<img src="tiles/{t["tile"]}/thumb.png" width="{spec.thumb_px}" loading="lazy">' if t["products"]["science-registered"]["status"] == "OK" else ""
            cells.append(f"<td><b>{t['tile']}</b> ({t['index']}/9)<br>{thumb}{''.join(links)}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    chron = "".join(f"<tr><td>{i['frame']}</td><td>{i['filefracday']}</td><td>{i['midpoint_utc']}</td><td>{i['filter']}</td></tr>" for i in manifest["chronological_exposures"])
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + html.escape(wid) + " blind visual products</title>"
        "<style>body{font-family:monospace;background:#111;color:#ddd}td{vertical-align:top;border:1px solid #444;padding:4px;font-size:12px}a{color:#8cf}"
        "#v{max-width:100%;image-rendering:pixelated}</style></head><body>"
        f"<h3>Blind visual serendipity products: window {html.escape(wid)}</h3>"
        "<p>Candidate-independent. No candidates, truth, catalogs or annotations appear in any image. Map shown with +y up "
        f"(tile row r2 on top). Spec {spec.spec_id} sha256 {manifest['spec_sha256'][:16]}…</p>"
        f"<p>{html.escape(manifest['orientation'])} North position angle for this window: "
        f"{manifest['north_position_angle_deg_from_plus_y_toward_plus_x']:.1f} deg.</p>"
        "<p>Click a link to load it in the viewer below (works from a local file; no server needed).</p>"
        "<table>" + "".join(rows_html) + "</table><h4>Viewer</h4><img id='v' alt='select a product'>"
        "<script>function show(u){document.getElementById('v').src=u}</script>"
        "<h4>Chronological exposures</h4><table><tr><td>frame</td><td>filefracday</td><td>midpoint UTC</td><td>filter</td></tr>" + chron + "</table></body></html>"
    )


def write_review_zip(vdir: Path, manifest: dict, spec: VisualSpec = VISUAL) -> Path:
    """Model-review packet: every animation and contact sheet plus manifest, timestamps, grid geometry, checksums."""
    files = sorted(p for p in (vdir / "tiles").rglob("*") if p.is_file() and p.name != "thumb.png")
    meta = {
        "manifest.json": canonical({k: v for k, v in manifest.items() if k not in ("inputs",)}),
        "timestamps.json": canonical(manifest["chronological_exposures"]),
        "grid.json": canonical({"grid": manifest["grid"], "tiles": [{k: t[k] for k in ("tile", "index", "core", "outer")} for t in manifest["tiles"]]}),
    }
    sums = {str(p.relative_to(vdir)): sha256_file(p) for p in files}
    sums.update({n: hashlib.sha256(b.encode()).hexdigest() for n, b in meta.items()})
    meta["SHA256SUMS"] = "".join(f"{h}  {n}\n" for n, h in sorted(sums.items()))
    path = vdir / f"MODEL-REVIEW-{manifest['window_id']}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(meta):
            zi = zipfile.ZipInfo(name, spec.zip_timestamp)
            z.writestr(zi, meta[name])
        for p in files:
            zi = zipfile.ZipInfo(str(p.relative_to(vdir)), spec.zip_timestamp)
            z.writestr(zi, p.read_bytes())
    return path
