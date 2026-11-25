"""Blind Visual Serendipity Lane: products, state machine, review record and post-truth disposition (synthetic data only)."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from discovery_synthetic import make_window, seal_empty_adjudication, write_fits_products
from PIL import Image
from test_discovery_execution import MOVER, NO_EXCLUSIONS, RULE, _execute, _fixture, _freeze, _skybot

from indoria.discovery import execution, finalization, review, serendipity, visual
from indoria.discovery.visual_spec import PRODUCTS, VISUAL, contact_layout, plan_visual_tiles, tile_coverage

SRC = Path(__file__).resolve().parents[2] / "src" / "indoria" / "discovery"
FORBIDDEN = {"truth", "truth_provider", "scoring", "acceptance", "sealing", "metrics", "serendipity", "execution"}


@pytest.fixture(scope="module")
def executed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vis")
    exposures, products, body = _fixture(tmp)
    receipt = _execute(tmp, body, products)
    return tmp, tmp / "out", receipt, exposures, products, body


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.rsplit(".", 1)[-1])
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            names.update(a.name.rsplit(".", 1)[-1] for a in node.names)
    return names


def test_visual_modules_import_no_truth_provider_scoring_or_gate_modules():
    for mod in ("visual.py", "visual_spec.py", "visual_worker.py", "review.py"):
        assert not (_imports(SRC / mod) & FORBIDDEN), mod
    code = ("import sys, indoria.discovery.visual_worker, indoria.discovery.review;"
            "bad=[m for m in sys.modules if m.startswith('indoria.discovery.') and m.rsplit('.',1)[-1] in %r];"
            "sys.exit(1 if bad else 0)" % sorted(FORBIDDEN))
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_every_quadrant_pixel_belongs_to_exactly_one_tile_core_for_awkward_sizes():
    for ny, nx in ((3080, 3072), (1600, 1792), (1000, 1001), (7, 11)):
        tiles = plan_visual_tiles(ny, nx)
        assert len(tiles) == 9 and tile_coverage(ny, nx, tiles)["complete_exactly_once"]
        for t in tiles:  # halo contains the core and stays inside the grid
            assert t.outer[0] <= t.core[0] and t.outer[1] >= t.core[1] and 0 <= t.outer[2] and t.outer[3] <= ny


def test_stretch_and_grey_quantisation_are_deterministic_and_shared_by_all_frames():
    rng = np.random.default_rng(1)
    frames = [rng.normal(10, 3, (40, 50)) for _ in range(6)]
    lo, hi = visual.stretch_bounds(frames)
    assert (lo, hi) == visual.stretch_bounds([f.copy() for f in frames])
    s = 1.4826 * np.median(np.abs(np.concatenate([f.ravel() for f in frames]) - np.median(np.concatenate([f.ravel() for f in frames]))))
    med = np.median(np.concatenate([f.ravel() for f in frames]))
    assert lo == pytest.approx(med - 2 * s) and hi == pytest.approx(med + 8 * s)
    g = visual.to_grey(frames[0], lo, hi)
    assert len(np.unique(g)) <= VISUAL.grey_levels and np.array_equal(g, visual.to_grey(frames[0], lo, hi))
    flipped = visual.to_grey(frames[0][::-1], lo, hi)  # +y up: array row 0 is drawn at the bottom, so grey rows are the flipped array rows
    assert np.array_equal(flipped, visual.to_grey(frames[0], lo, hi)[::-1])
    assert np.array_equal(visual.to_grey(frames[0], lo, hi)[0], visual.to_grey(frames[0][-1:], lo, hi)[0]) and not np.array_equal(visual.to_grey(frames[0], lo, hi), visual.to_grey(frames[0], lo, hi)[::-1])
    flat = visual.stretch_bounds([np.full((4, 4), 5.0)])
    assert flat[1] > flat[0]  # zero-spread fallback
    assert visual.to_grey(np.array([[np.nan]]), lo, hi)[0, 0] == 0


def test_contact_layout_two_by_three_and_sheet_holds_every_frame(executed):
    assert contact_layout(6) == (2, 3) and contact_layout(4) == (2, 3) and contact_layout(5) == (2, 3) and contact_layout(3) == (1, 3)
    _, out, _, _, _, _ = executed
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    m = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    tile = m["tiles"][4]
    for p in ("science-registered", "science-native", "arm-a-residual", "arm-b-difference"):
        info = tile["products"][p]
        assert info["status"] == "OK" and info["frames"] == 6
        gif = Image.open(out / "visual" / wid / info["gif"])
        sheet = Image.open(out / "visual" / wid / info["contact_sheet"])
        assert gif.n_frames == 6
        fw, fh = gif.size
        assert sheet.size == (3 * fw + 4 * 4, 2 * fh + 3 * 4)  # every frame laid out, same size as the animation frames
        for k in range(6):  # each contact-sheet cell equals the corresponding animation frame (same stretch/tile/orientation)
            gif.seek(k)
            r, c = divmod(k, 3)
            cell = sheet.crop((4 + c * (fw + 4), 4 + r * (fh + 4), 4 + c * (fw + 4) + fw, 4 + r * (fh + 4) + fh))
            assert np.array_equal(np.asarray(cell), np.asarray(gif.convert("L")))


def test_all_nine_tiles_cover_the_quadrant_and_chronology_is_deterministic(executed):
    _, out, _, exposures, _, _ = executed
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    m = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    assert [t["tile"] for t in m["tiles"]] == [f"r{r}c{c}" for r in range(3) for c in range(3)]
    assert m["grid"]["coverage"]["complete_exactly_once"] and not m["generation_failures"]
    order = [i["exposure_id"] for i in m["chronological_exposures"]]
    assert order == [e.exposure_id for e in sorted(exposures, key=lambda e: (e.midpoint_tai_mjd, e.exposure_id))]
    assert [i["frame"] for i in m["chronological_exposures"]] == list(range(1, 7))
    assert len(m["chronological_exposures"]) == 6 and all(len(i["filefracday"]) == 14 and i["filefracday"].isdigit() for i in m["chronological_exposures"])


def test_registered_and_native_detector_products_are_distinct(executed):
    _, out, _, _, _, _ = executed
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    m = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    t = m["tiles"][4]["products"]
    assert t["science-registered"]["gif_sha256"] != t["science-native"]["gif_sha256"]
    assert t["science-registered"]["stretch"] != t["science-native"]["stretch"] or t["science-registered"]["gif_sha256"] != t["science-native"]["gif_sha256"]
    reg_img, nat_img = (Image.open(out / "visual" / wid / t[p]["gif"]) for p in ("science-registered", "science-native"))
    reg_img.seek(5), nat_img.seek(5)  # the last exposure carries the largest dither: registration must change the pixels
    assert not np.array_equal(np.asarray(reg_img.convert("L")), np.asarray(nat_img.convert("L")))
    assert "no interpolation" in m["native_method"]


def test_blind_products_carry_labels_but_no_candidate_or_truth_markers(executed):
    _, out, _, _, _, _ = executed
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    html = (out / "visual" / wid / "index.html").read_text()
    assert "candidate" not in html.lower().replace("candidate-independent", "").replace("no candidates", "") and "truth" not in html.lower().replace("no candidates, truth", "")
    m = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    ident = m["tiles"][0]["products"]["science-registered"]["frame_identity"][2]
    assert ident["filefracday"] and ident["midpoint_utc"] and ident["filter"]
    # banner occupies its own strip: the pixel area beneath is pure image, strip contains text pixels
    gif = Image.open(out / "visual" / wid / m["tiles"][0]["products"]["science-registered"]["gif"]).convert("L")
    banner = np.asarray(gif)[: VISUAL.banner_px]
    assert (banner == 255).sum() > 100


def test_products_regenerate_bit_identically_and_never_touch_sealed_records(executed, tmp_path):
    tmp, out, _, _, _, _ = executed
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    wid = selection["windows"][0]["window_id"]
    sealed_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / "sealed").iterdir()}
    first = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    visual.generate_window(out, selection["windows"][0], make_zip=False)
    second = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    for k in ("tiles", "chronological_exposures", "inputs"):
        assert first[k] == second[k]
    assert sealed_before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / "sealed").iterdir()}
    rec = json.loads((out / "visual" / "VISUAL-STAGE-RECORD.json").read_text())
    assert rec["seals_unchanged"] is True and "separately" in rec["accounting_note"]


def test_model_review_zip_contains_every_product_manifest_timestamps_grid_and_checksums(executed):
    _, out, _, _, _, _ = executed
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    z = zipfile.ZipFile(out / "visual" / wid / f"MODEL-REVIEW-{wid}.zip")
    names = set(z.namelist())
    assert {"manifest.json", "timestamps.json", "grid.json", "SHA256SUMS"} <= names
    assert sum(n.endswith(".gif") for n in names) == 36 and sum(n.endswith(".contact.png") for n in names) == 36
    sums = dict(reversed(line.split("  ", 1)) for line in z.read("SHA256SUMS").decode().splitlines())
    for n in names - {"SHA256SUMS"}:
        assert hashlib.sha256(z.read(n)).hexdigest() == sums[n], n


def test_arm_b_unavailable_is_an_explicit_record_not_a_substitution(tmp_path):
    exposures, products, body = _fixture(tmp_path, with_diff=False)
    _execute(tmp_path, body, products)
    out = tmp_path / "out"
    wid = json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]
    m = json.loads((out / "visual" / wid / "visual-manifest.json").read_text())
    assert len(m["tiles"]) == 9 and all(t["products"]["arm-b-difference"]["status"] == "ARM_B_UNAVAILABLE" for t in m["tiles"])
    rec = json.loads((out / "visual" / wid / "tiles" / "r1c1" / "arm-b-difference.UNAVAILABLE.json").read_text())
    assert rec["status"] == "ARM_B_UNAVAILABLE"
    assert not (out / "visual" / wid / "tiles" / "r1c1" / "arm-b-difference.gif").exists()
    assert "ARM_B_UNAVAILABLE" in (out / "visual" / wid / "index.html").read_text()
    assert m["tiles"][0]["products"]["arm-a-residual"]["status"] == "OK"  # Arm A products unaffected


def test_visual_stage_refuses_before_sealing(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    out = tmp_path / "out"
    _execute(tmp_path, body, products)
    selection = json.loads((out / "selection" / "selection-manifest.json").read_text())
    for p in list((out / "sealed").glob("*.A.seal.json")):
        p.chmod(0o644)
        p.unlink()
    with pytest.raises(visual.VisualOrderError):
        visual.generate_window(out, selection["windows"][0], make_zip=False)


# ------------------------------------------------------------------------------ state machine ----
def test_execute_ends_before_truth_and_records_the_stop(executed):
    _, out, receipt, _, _, _ = executed
    assert receipt["state"] == "VISUAL_PRODUCTS_READY" and receipt["truth_queried"] is False
    kinds = [json.loads(x)["kind"] for x in (out / "audit.jsonl").read_text().splitlines()]
    assert "truth_query" not in kinds and "truth_gate_opening" not in kinds and kinds[-1] == "execute_stopped_before_truth"
    assert kinds.index("algorithmic_sealing_complete") < kinds.index("visual_stage_start") < kinds.index("visual_stage_done")
    assert not (out / "truth").exists() and not (out / "acceptance-result.json").exists()


def _fin(executed, out, exposures, **kw):
    seal_empty_adjudication(out, executed[0] / "freeze.json")
    return finalization.finalize(out, _skybot(exposures), freeze_path=executed[0] / "freeze.json", **kw)


def _clone(executed, tmp_path):
    import shutil

    _, out, _, exposures, _, _ = executed
    dst = tmp_path / "copy"
    shutil.copytree(out, dst, symlinks=True)
    return dst, exposures


def test_finalize_refuses_until_review_is_sealed_or_waived_and_makes_no_truth_query(executed, tmp_path):
    out, exposures = _clone(executed, tmp_path)
    with pytest.raises(execution.ReviewGateError):
        _fin(executed, out, exposures)
    kinds = [json.loads(x)["kind"] for x in (out / "audit.jsonl").read_text().splitlines()]
    assert "finalize_refused" in kinds and "truth_query" not in kinds and not (out / "truth").exists()
    review.waive_review(out, reviewer="abe", reason="not inspecting")
    final = _fin(executed, out, exposures)
    assert final["review_gate"] == "WAIVED" and final["truth_audit"]["opened_after_all_seals"]
    events = [json.loads(x) for x in (out / "audit.jsonl").read_text().splitlines()]
    k = [e["kind"] for e in events]
    assert k.index("review_gate") < k.index("truth_gate_opening")


def test_finalize_refuses_without_visual_stage_or_with_a_broken_seal(executed, tmp_path):
    out, exposures = _clone(executed, tmp_path)
    review.waive_review(out, reviewer="abe", reason="x")
    (out / "visual" / "VISUAL-STAGE-RECORD.json").chmod(0o644)
    (out / "visual" / "VISUAL-STAGE-RECORD.json").unlink()
    with pytest.raises(execution.ReviewGateError):
        _fin(executed, out, exposures)
    (out / "visual" / "VISUAL-STAGE-RECORD.json").write_text("{}")
    victim = next((out / "sealed").glob("*.A.sealed.json"))
    victim.chmod(0o644)
    victim.write_text(victim.read_text() + " ")
    with pytest.raises(execution.TruthSeparationError):
        _fin(executed, out, exposures)
    assert not (out / "truth").exists()


def test_no_blind_review_flag_lets_finalize_run_without_a_review_record(tmp_path):
    exposures, products, body = _fixture(tmp_path)
    receipt = _execute(tmp_path, body, products, blind_review=False)
    assert receipt["blind_review_requested"] is False
    seal_empty_adjudication(tmp_path / "out", tmp_path / "freeze.json")
    final = finalization.finalize(tmp_path / "out", _skybot(exposures), freeze_path=tmp_path / "freeze.json")
    assert final["review_gate"] == "NOT_REQUESTED"


# ------------------------------------------------------------------------------------ review ----
def _wid(out):
    return json.loads((out / "selection" / "selection-manifest.json").read_text())["windows"][0]["window_id"]


def test_review_record_validation_immutability_and_not_reviewed_semantics(executed, tmp_path):
    out, _ = _clone(executed, tmp_path)
    wid = _wid(out)
    clock = lambda: "2026-01-01T00:00:00Z"  # noqa: E731
    with pytest.raises(review.ReviewError):
        review.add_mark(out, window_id=wid, tile="r9c9", products=["science-native"], frames=[1], category="MOVING", text="", reviewer="abe")
    with pytest.raises(review.ReviewError):
        review.add_mark(out, window_id=wid, tile="r1c1", products=["science-native"], frames=[1], category="LOOKS_REAL", text="", reviewer="abe")
    with pytest.raises(review.ReviewError):
        review.add_mark(out, window_id=wid, tile="r1c1", products=["science-native"], frames=[99], category="MOVING", text="", reviewer="abe")
    m = review.add_mark(out, window_id=wid, tile="r1c1", products=["science-native"], frames=[3], category="ONE_FRAME_EVENT", text="two pixels", reviewer="abe",
                        tile_xy=(100.0, 120.0), clock=clock)
    assert m["review_id"] == "M0001" and m["position"]["coordinate_system"].startswith("native detector pixels") and m["position"]["ra_deg"] > 0
    reg = review.add_mark(out, window_id=wid, tile="r1c1", products=["science-registered"], frames=[3], category="OTHER_WEIRD", text="", reviewer="abe", tile_xy=(100.0, 120.0), clock=clock)
    assert reg["position"]["coordinate_system"].startswith("registered reference grid")
    assert [x["review_id"] for x in review.read_marks(out)] == ["M0001", "M0002"]
    with pytest.raises(review.ReviewError):  # marks on a window not declared reviewed
        review.seal_review(out, reviewer="abe", reviewed_windows=[], all_windows=[wid])
    seal = review.seal_review(out, reviewer="abe", reviewed_windows=[wid], all_windows=[wid, "other"], clock=clock)
    assert seal["window_status"] == {wid: "REVIEWED", "other": "NOT_REVIEWED"}
    with pytest.raises(review.ReviewError):
        review.add_mark(out, window_id=wid, tile="r1c1", products=["science-native"], frames=[1], category="MOVING", text="", reviewer="abe")
    with pytest.raises(review.ReviewError):
        review.waive_review(out, reviewer="abe", reason="late")
    assert review.verify_review(out)["state"] == "SEALED"
    p = out / "review" / "marks.jsonl"
    p.chmod(0o644)
    p.write_text(p.read_text().replace("two pixels", "edited"))
    with pytest.raises(review.ReviewError):
        review.verify_review(out)


def test_waiver_and_seal_are_mutually_exclusive(executed, tmp_path):
    out, _ = _clone(executed, tmp_path)
    review.waive_review(out, reviewer="abe", reason="r")
    with pytest.raises(review.ReviewError):
        review.seal_review(out, reviewer="abe", reviewed_windows=[], all_windows=[_wid(out)])


# ---------------------------------------------------------------- post-truth disposition ----
def test_post_truth_disposition_classifies_marks_and_cannot_change_p1_p5(executed, tmp_path):
    out_a, exposures = _clone(executed, tmp_path / "a")
    out_b, _ = _clone(executed, tmp_path / "b")
    wid = _wid(out_a)
    # a mark on the (injected) mover where it appears in frame 1, a detector-like mark far away, and one weird unmatched mark
    geometry = json.loads((out_a / "windows" / wid / "geometry.json").read_text())
    from astropy.io import fits
    from astropy.wcs import WCS

    ref = WCS(fits.Header.fromstring(geometry["exposures"][0]["wcs_header"]))
    manifest = json.loads((out_a / "visual" / wid / "visual-manifest.json").read_text())
    tile = next(t for t in manifest["tiles"] if t["core"][0] <= MOVER[0] < t["core"][1] and t["core"][2] <= MOVER[1] < t["core"][3])
    mover_xy = (MOVER[0] - tile["outer"][0], MOVER[1] - tile["outer"][2])
    review.add_mark(out_a, window_id=wid, tile=tile["tile"], products=["arm-a-residual"], frames=[1, 2], category="MOVING", text="moves", reviewer="abe", tile_xy=mover_xy)
    review.add_mark(out_a, window_id=wid, tile=tile["tile"], products=["science-native"], frames=[1], category="OTHER_WEIRD", text="odd", reviewer="abe", tile_xy=(5.0, 5.0))
    review.add_mark(out_a, window_id=wid, tile=tile["tile"], products=["science-native"], frames=[1], category="DETECTOR_LIKE", text="", reviewer="abe", tile_xy=(300.0, 300.0))
    review.seal_review(out_a, reviewer="abe", reviewed_windows=[wid], all_windows=[wid])
    review.waive_review(out_b, reviewer="abe", reason="none")
    fa = _fin(executed, out_a, exposures)
    fb = _fin(executed, out_b, exposures)
    # P1-P5 results are byte-identical with or without human marks
    ra = json.loads((out_a / "acceptance-result.json").read_text())
    rb = json.loads((out_b / "acceptance-result.json").read_text())
    for key in ("verdicts", "scoring_summary", "per_window_scores", "operational", "arm_comparison", "adjudication_report"):
        assert ra[key] == rb[key], key
    d = json.loads((out_a / "serendipity-disposition.json").read_text())
    assert d["affects_p1_p5_or_verdict"] is False and d["marks_total"] == 3
    classes = {m["review_id"]: m["classification"] for m in d["marks"]}
    assert classes["M0001"] in ("visual_also_algorithmic", "visual_only_known_object")
    assert classes["M0003"] == "visual_only_detector_artifact" and classes["M0002"] in ("visual_only_unresolved", "visual_only_detector_artifact")
    assert set(d["counts"]) >= {"visual_also_algorithmic", "visual_only_known_object", "visual_only_detector_artifact", "visual_only_unresolved", "algorithm_only_candidate", "neither_or_unreviewed"}
    db = json.loads((out_b / "serendipity-disposition.json").read_text())
    assert db["windows_not_reviewed"] == [wid] and db["counts"]["neither_or_unreviewed"] >= 1
    assert fa["verdicts"] == fb["verdicts"]


def test_disposition_function_cannot_modify_inputs():
    src = (SRC / "serendipity.py").read_text()
    assert "write_text" not in src and "open(\"w\"" not in src and ".write_" not in src
