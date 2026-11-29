"""Revision-8 amendment: no Arm-B archive product can alter Arm A, and an unreadable or malformed difference product is
typed Arm-B unavailability, never a software crash. Synthetic data only; no network.

Malformed inputs here are built deterministically and never corrupt a tile-compression stream decoded by native code
(random corruption of such streams can crash the interpreter)."""

from __future__ import annotations

import json
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from discovery_synthetic import make_window, seal_empty_adjudication
from test_discovery_execution import _execute, _fixture, _freeze, _skybot
from test_discovery_rev6 import _payloads, _window

from indoria.discovery import acquisition, finalization, frontend_b, packet, review, window_exec
from indoria.discovery.config import FROZEN

DIFFS = "*scimrefdiffimg.fits.fz"


# ------------------------------------------------------------------------- difference-product variants ----
def _hdu(path: Path) -> fits.PrimaryHDU:
    with fits.open(path, memmap=False) as hdus:
        return fits.PrimaryHDU(hdus[0].data.copy(), header=hdus[0].header.copy())


def _rewrite(path: Path, *, data=None, **cards):
    hdu = _hdu(path)
    if data is not None:
        hdu = fits.PrimaryHDU(data, header=hdu.header)
    for key, value in cards.items():
        hdu.header[key] = value
    hdu.writeto(path, overwrite=True)


def _unparsable_status(path: Path):
    raw = bytearray(path.read_bytes())
    at = raw.index(b"STATUS  =")
    raw[at : at + 80] = b"STATUS  = 1x'?".ljust(80)
    path.write_bytes(bytes(raw))


def _without_status(path: Path):
    hdu = _hdu(path)
    del hdu.header["STATUS"]
    hdu.writeto(path, overwrite=True)


def _shift_wcs(path: Path):
    _rewrite(path, CRVAL1=_hdu(path).header["CRVAL1"] + 5.0 / 3600.0)


def _corrupt_gzip(path: Path):
    hdu = _hdu(path)
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(hdu.data, header=hdu.header, compression_type="GZIP_1")]).writeto(path, overwrite=True)
    raw = bytearray(path.read_bytes())
    start = raw.index(b"\x1f\x8b\x08")  # first gzip member in the heap: break its deflate stream
    raw[start + 10 : start + 40] = b"\xff" * 30
    path.write_bytes(bytes(raw))


# name -> (mutation of one served difference file, the typed reason load_difference must give it)
MALFORMED = {
    "random_bytes": (lambda p: p.write_bytes(np.random.default_rng(1).bytes(5000)), "invalid_product"),
    "empty_file": (lambda p: p.write_bytes(b""), "invalid_product"),
    "html_error_page": (lambda p: p.write_bytes(b"<html>503 Service Unavailable</html>"), "invalid_product"),
    "truncated": (lambda p: p.write_bytes(p.read_bytes()[: p.stat().st_size // 3]), "invalid_product"),
    "no_2d_image_hdu": (lambda p: fits.PrimaryHDU().writeto(p, overwrite=True), "invalid_product"),
    "one_dimensional": (lambda p: fits.PrimaryHDU(np.zeros(10, np.float32)).writeto(p, overwrite=True), "invalid_product"),
    "corrupt_gzip_tile": (_corrupt_gzip, "invalid_product"),
    "status_text": (lambda p: _rewrite(p, STATUS="bad"), "invalid_product"),
    "status_decimal_text": (lambda p: _rewrite(p, STATUS="1.0"), "invalid_product"),
    "status_undefined": (lambda p: _rewrite(p, STATUS=fits.card.UNDEFINED), "status_not_1"),
    "status_logical": (lambda p: _rewrite(p, STATUS=True), "invalid_product"),
    "status_non_integral": (lambda p: _rewrite(p, STATUS=1.5), "invalid_product"),
    "status_unparsable_card": (_unparsable_status, "invalid_product"),
    "status_zero": (lambda p: _rewrite(p, STATUS=0), "status_not_1"),
    "status_absent": (_without_status, "status_not_1"),
    "shape_mismatch": (lambda p: _rewrite(p, data=np.zeros((10, 12), np.float32)), "shape_mismatch"),
    "wcs_incompatible": (_shift_wcs, "wcs_incompatible"),
}


@pytest.fixture(scope="module")
def one_diff(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rev8-one")
    exposures, _ = make_window(n_stars=15, seed=2)
    e = exposures[0]
    header = e.wcs.to_header()
    header["STATUS"] = 1
    path = tmp / "d.fits"
    fits.PrimaryHDU((e.image - 200.0).astype(np.float32), header=header).writeto(path)
    return e, path


def _copy(one_diff, tmp_path) -> tuple:
    exposure, source = one_diff
    return exposure, Path(shutil.copy(source, tmp_path / "d.fits"))


@pytest.mark.parametrize("name", sorted(MALFORMED))
def test_every_malformed_or_unusable_product_returns_a_typed_reason_and_never_raises(one_diff, tmp_path, name):
    exposure, path = _copy(one_diff, tmp_path)
    mutate, expected = MALFORMED[name]
    mutate(path)
    data, reason, meta = frontend_b.load_difference(path, exposure.image.shape, exposure.wcs)
    assert data is None and reason == expected, (name, reason, meta)
    if reason == "invalid_product":
        assert meta["error_type"] and "error" in meta
    json.dumps(meta)  # diagnostics are always plain values


@pytest.mark.parametrize("error", [OSError, ValueError, TypeError, StopIteration, KeyError, AttributeError, IndexError, RuntimeError, EOFError, zlib.error,
                                   fits.VerifyError])
def test_any_parser_exception_during_the_read_is_invalid_product(one_diff, monkeypatch, error):
    exposure, path = one_diff

    def broken(*a, **k):
        raise error("injected")
    monkeypatch.setattr(frontend_b.fits, "open", broken)
    data, reason, meta = frontend_b.load_difference(path, exposure.image.shape, exposure.wcs)
    assert data is None and reason == "invalid_product" and meta["error_type"] == error.__name__


def test_host_memory_exhaustion_is_not_disguised_as_a_bad_product(one_diff, monkeypatch):
    exposure, path = one_diff

    def exhausted(*a, **k):
        raise MemoryError
    monkeypatch.setattr(frontend_b.fits, "open", exhausted)
    with pytest.raises(MemoryError):
        frontend_b.load_difference(path, exposure.image.shape, exposure.wcs)


def test_a_usable_product_is_unchanged_and_diagnostic_cards_never_reject_it(one_diff, tmp_path):
    exposure, path = _copy(one_diff, tmp_path)
    written = np.asarray(_hdu(path).data, dtype=np.float64)
    data, reason, _ = frontend_b.load_difference(path, exposure.image.shape, exposure.wcs)
    assert reason == "ok" and data.dtype == np.float64 and np.array_equal(data, written, equal_nan=True)
    _rewrite(path, STATUS="1", MAGZP="not-a-number", SEEING=fits.card.UNDEFINED)  # a textual integer was accepted before
    data2, reason, meta = frontend_b.load_difference(path, exposure.image.shape, exposure.wcs)
    assert reason == "ok" and np.array_equal(data2, written, equal_nan=True) and meta["magzp"] == "not-a-number"
    assert frontend_b.load_difference(tmp_path / "absent.fits", exposure.image.shape)[1] == "invalid_product"


def test_a_missing_product_keeps_its_acquisition_reason_and_four_usable_products_are_still_required(tmp_path):
    exposures, products, _ = _fixture(tmp_path)
    paths = {e.exposure_id: p for e, p in zip(exposures, sorted(products.glob(DIFFS)), strict=True)}
    assert FROZEN.arm_b.min_usable_products == 4
    ids = [e.exposure_id for e in exposures]
    for eid in ids[:2]:
        paths[eid].write_bytes(b"not a FITS file")
    two_bad = frontend_b.run_arm_b(exposures, paths)
    assert not isinstance(two_bad, dict) and sorted(two_bad.exposures) == ids[2:]
    paths[ids[2]].write_bytes(b"not a FITS file")
    three_bad = frontend_b.run_arm_b(exposures, paths)
    assert three_bad["status"] == "ARM_B_UNAVAILABLE" and three_bad["usable_exposures"] == 3
    assert [three_bad["products"][i] for i in ids] == ["invalid_product"] * 3 + ["ok"] * 3
    del paths[ids[0]]
    gone = frontend_b.run_arm_b(exposures, paths, diff_reasons={ids[0]: "archive_unavailable"})
    assert gone["products"][ids[0]] == "archive_unavailable" and gone["products"][ids[1]] == "invalid_product"


# ------------------------------------------------------------------- Arm A is independent of Arm-B products ----
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rev8")
    exposures, products, body = _fixture(tmp)
    return {"exposures": exposures, "products": products, "window": _window(body), "baseline": _run_window(tmp / "valid", products, _window(body))}


def _run_window(out: Path, products: Path, window: dict, *, faults: dict | None = None) -> dict:
    packet._STAR_CACHE.clear()  # production runs one worker process per window; the cache must not carry over between in-process runs
    fetch = acquisition.fixture_fetcher(products, faults=faults)
    window_exec.execute_window(window, "s" * 64, out, fetch)
    payloads = _payloads(out)
    root = out / "windows" / window["window_id"] / "packets" / "A"
    summaries = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("*/packet-summary.json"))}
    return {"A": payloads["A"], "B": payloads["B"], "summaries": summaries}


def _variant_products(world, tmp_path, mutate) -> Path:
    directory = tmp_path / "products"
    directory.mkdir()
    for source in world["products"].iterdir():
        shutil.copy(source, directory / source.name)
    for path in sorted(directory.glob(DIFFS)):
        mutate(path)
    return directory


def _assert_arm_a_identical(baseline: dict, other: dict):
    a, b = baseline["A"], other["A"]
    assert a["status"] == b["status"] == "EXECUTED" and a["candidates"]
    for key in ("candidates", "detections", "packets", "packet_errors", "stationary_evidence", "usable_exposure_ids"):
        assert a[key] == b[key], key
    assert b["packet_errors"] == [] and all(v["status"] == "EVALUATED" for v in b["stationary_evidence"]["candidates"].values())
    assert baseline["summaries"].keys() == other["summaries"].keys() and other["summaries"]
    for cid, summary in other["summaries"].items():
        assert summary == baseline["summaries"][cid], cid  # rows, morphology, native evidence and file list
        assert all(r["files"]["arm-b-difference"] == "UNAVAILABLE" for r in summary["native_evidence"]["rows"].values())
        assert not any(name.startswith("arm-b") for name in summary["files"])


def test_baseline_has_a_usable_arm_b_and_arm_a_packets_carry_no_arm_b_evidence(world):
    base = world["baseline"]
    assert base["B"]["status"] == "EXECUTED" and base["B"]["packet_errors"] == [] and base["B"]["candidates"]
    _assert_arm_a_identical(base, base)


@pytest.mark.parametrize("name", ["random_bytes", "empty_file", "truncated", "no_2d_image_hdu", "corrupt_gzip_tile", "status_text",
                                  "status_unparsable_card", "status_zero", "shape_mismatch", "wcs_incompatible"])
def test_a_bad_difference_product_served_with_http_200_never_touches_arm_a(world, tmp_path, name):
    mutate, reason = MALFORMED[name]
    run = _run_window(tmp_path / "out", _variant_products(world, tmp_path, mutate), world["window"])
    _assert_arm_a_identical(world["baseline"], run)
    assert run["B"]["status"] == "ARM_B_UNAVAILABLE" and "failure" not in run["B"]
    assert set(run["B"]["unavailable"]["products"].values()) == {reason}


@pytest.mark.parametrize("status, reason", [(404, "missing"), (403, "access_denied"), (503, "archive_unavailable")])
def test_a_missing_inaccessible_or_unavailable_difference_product_never_touches_arm_a(world, tmp_path, status, reason):
    faults = {p.name: [status] * 12 for p in world["products"].glob(DIFFS)}
    run = _run_window(tmp_path / "out", world["products"], world["window"], faults=faults)
    _assert_arm_a_identical(world["baseline"], run)
    assert run["B"]["status"] == "ARM_B_UNAVAILABLE" and set(run["B"]["unavailable"]["products"].values()) == {reason}


def test_different_valid_difference_pixels_never_touch_arm_a(world, tmp_path):
    def scaled(path):
        _rewrite(path, data=(_hdu(path).data * 3.0 + 40.0).astype(np.float32))
    run = _run_window(tmp_path / "out", _variant_products(world, tmp_path, scaled), world["window"])
    _assert_arm_a_identical(world["baseline"], run)


def test_arm_a_packet_building_never_receives_or_reads_a_difference_product(world, tmp_path, monkeypatch):
    seen, real = [], window_exec.build_candidate_packet

    def spy(prepared, result, row, out_dir, **kw):
        seen.append((Path(out_dir).name, kw.get("diff_paths")))
        return real(prepared, result, row, out_dir, **kw)

    def exploding(*a, **k):
        raise RuntimeError("the packet builder read an Arm-B product")
    monkeypatch.setattr(window_exec, "build_candidate_packet", spy)
    monkeypatch.setattr(packet, "load_difference", exploding)
    run = _run_window(tmp_path / "out", world["products"], world["window"])
    assert {arm for arm, _ in seen} == {"A", "B"}
    assert all(paths is None for arm, paths in seen if arm == "A") and all(paths for arm, paths in seen if arm == "B")
    _assert_arm_a_identical(world["baseline"], run)
    assert run["B"]["packet_errors"]  # only the Arm-B packets use the (here sabotaged) Arm-B reader


def test_end_to_end_malformed_differences_leave_the_arm_a_p2_evaluation_identical(tmp_path):
    results = {}
    for name in ("valid", "malformed"):
        root = tmp_path / name
        root.mkdir()
        exposures, products, body = _fixture(root)
        if name == "malformed":
            for p in products.glob(DIFFS):
                p.write_bytes(b"HTTP 200 but not a FITS file")
        _execute(root, body, products)
        out = root / "out"
        review.waive_review(out, reviewer="t", reason="rev8 test")
        seal_empty_adjudication(out, _freeze(root))
        finalization.finalize(out, _skybot(exposures), freeze_path=_freeze(root))
        results[name] = (json.loads((out / "acceptance-result.json").read_text()), _payloads(out), out)
    (good, good_payloads, _), (bad, bad_payloads, bad_out) = results["valid"], results["malformed"]
    p2 = lambda r: r["verdicts"]["A"]["gates"][1]  # noqa: E731
    assert p2(good) == p2(bad)
    assert good_payloads["A"]["stationary_evidence"] == bad_payloads["A"]["stationary_evidence"]
    assert good_payloads["A"]["packets"] == bad_payloads["A"]["packets"]
    assert bad_payloads["B"]["status"] == "ARM_B_UNAVAILABLE"
    assert set(bad_payloads["B"]["unavailable"]["products"].values()) == {"invalid_product"}
    visual = json.loads((bad_out / "visual" / "VISUAL-STAGE-RECORD.json").read_text())
    assert all(w["status"] == "OK" for w in visual["windows"].values())
