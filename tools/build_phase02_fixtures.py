#!/usr/bin/env python3
"""Build/check a small deterministic Indoria-only Phase 02 FITS fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time

from indoria.experiments.config import load_phase02_config
from indoria.experiments.inject import InjectionScenario, make_tier_a_sequence, render_mover
from indoria.experiments.schemas import seal_record
from indoria.images.fits import inspect
from indoria.images.preparation import prepare_exposure
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

ROOT = Path(__file__).parents[1]
RELATIVE = Path("data/fixtures/phase02")
CONFIG = Path("configs/phase02/detect-link.toml")
SCENARIO = InjectionScenario(
    "fixture-linear-mover-v1", 20261115, 20.0, 1.0, 90.0, (0.15, 0.35), 6, None
)


def _write_fits(path: Path, data: np.ndarray, wcs_header, *, frame: int, mask: bool) -> None:
    header = wcs_header.copy()
    start = Time(61000 + frame * 10 / 1440, format="mjd", scale="utc")
    header["OBSJD"] = float(start.jd)
    header["OBSMJD"] = float(start.mjd)
    header["SHUTOPEN"] = start.utc.isot
    header["DATE-OBS"] = start.utc.isot
    header["EXPTIME"] = 30.0
    header["BUNIT"] = "count"
    header["FILTER"] = "zr"
    header["FIELD"] = 700001
    header["CCDID"] = 1
    header["QID"] = 1
    header["MASKVER"] = "synthetic-ztf-semantics-v1" if mask else ""
    fits.PrimaryHDU(
        np.asarray(data, dtype=np.uint16 if mask else np.float32), header=header
    ).writeto(path, overwrite=True, checksum=False)


def _build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sequence = make_tier_a_sequence(size=256, seed=20261115)
    rendered, truth = render_mover(sequence, SCENARIO, gain_mode="exact")
    config_path = ROOT / CONFIG
    config = load_phase02_config(config_path, ROOT)
    builder_path = ROOT / "tools/build_phase02_fixtures.py"
    inventory = {
        "tools/build_phase02_fixtures.py": sha256_file(builder_path)[0],
        "src/indoria/experiments/inject.py": sha256_file(
            ROOT / "src/indoria/experiments/inject.py"
        )[0],
    }
    rows = []
    for i, image in enumerate(rendered):
        science_rel = f"exposure-{i:02d}-science.fits"
        mask_rel = f"exposure-{i:02d}-mask.fits"
        _write_fits(out / science_rel, image, sequence.wcs.to_header(), frame=i, mask=False)
        _write_fits(
            out / mask_rel,
            np.zeros(image.shape, dtype=np.uint16),
            sequence.wcs.to_header(),
            frame=i,
            mask=True,
        )
        time = Time(61000 + i * 10 / 1440, format="mjd", scale="utc")
        row = {
            "pid": str(900000 + i),
            "filefracday": f"20261115{100000 + i:06d}",
            "field": "700001",
            "ccdid": "1",
            "qid": "1",
            "filtercode": "zr",
            "imgtypecode": "o",
            "obsdate": time.utc.isot,
            "obsjd": f"{time.jd:.12f}",
            "exptime": "30.0",
            "ra": "359.999",
            "dec": "80.0",
        }
        science = out / science_rel
        mask = out / mask_rel
        exposure_id = f"fixture-{i:02d}"
        prepared = prepare_exposure(science, mask, row, exposure_id=exposure_id)

        def fixture_product(path: Path, filename: str, *, selected_row: dict) -> dict:
            digest, size_bytes = sha256_file(path)
            return {
                "artifact_id": "sha256:" + digest,
                "sha256": digest,
                "size_bytes": size_bytes,
                "path": (RELATIVE / filename).as_posix(),
                "kind": "synthetic_fixture",
                "media_type": "application/fits",
                "source_service": "indoria_synthetic",
                "request_url": None,
                "request_params": None,
                "retrieved_at_utc": None,
                "request_evidence": None,
                "selected_row_identity": {
                    k: str(selected_row[k])
                    for k in ("pid", "filefracday", "field", "ccdid", "qid", "filtercode")
                },
                "parent_artifact_ids": [],
            }

        rows.append(
            {
                "exposure_id": exposure_id,
                "row": row,
                "query_artifact_sha256": None,
                "science": fixture_product(science, science_rel, selected_row=row),
                "mask": fixture_product(mask, mask_rel, selected_row=row),
                "inspection": inspect(science, row),
                "mask_evidence": prepared.mask_evidence,
                "quality": prepared.quality,
                "start_utc": prepared.start_utc,
                "start_tai_mjd": prepared.start_tai_mjd,
                "midpoint_tai_mjd": prepared.midpoint_tai_mjd,
                "exposure_seconds": prepared.exposure_seconds,
                "seeing_fwhm_px": prepared.seeing_fwhm_px,
            }
        )
    observation_set = {
        "schema_name": "observation_set",
        "schema_version": 1,
        "created_at_utc": "2026-11-02T00:00:00Z",
        "status": "success",
        "parents": [],
        "plan_id": "phase-02",
        "plan_sha256": config.values["plan"]["sha256"],
        "code_head": None,
        "code_dirty": None,
        "source_inventory": inventory,
        "config_sha256": config.normalized_sha256,
        "original_config": {
            "path": CONFIG.as_posix(),
            "sha256": config.source_sha256,
            "size_bytes": config_path.stat().st_size,
            "media_type": "application/toml",
            "kind": "config",
        },
        "exposures": rows,
        "query_artifacts": [],
        "selection_config_sha256": hashlib.sha256(
            b"phase02-small-synthetic-fixture-v1"
        ).hexdigest(),
        "temporal_selection": {"method": "synthetic_fixture", "skipped_intervening": []},
        "set_quality": {
            "synthetic_fixture": True,
            "roi_pixels": 256,
            "registration_scatter_arcsec": 0.0,
            "registration": [],
        },
    }
    observation_set = seal_record(observation_set)
    atomic_json(out / "observation-set.json", observation_set)
    truth["observation_set_sha256"] = sha256_file(out / "observation-set.json")[0]
    truth["scenario_id"] = SCENARIO.scenario_id
    atomic_json(out / "truth.json", truth)
    attribution = {
        "fixture": "phase02-deterministic-synthetic-v1",
        "origin": "Generated entirely by Indoria Survey tools; no archive, catalog, third-party image, or known-object information is used.",
        "scenario": {
            "seed": SCENARIO.seed,
            "target_snr": SCENARIO.target_snr,
            "speed_arcsec_min": SCENARIO.speed_arcsec_min,
            "direction_deg_east_of_north": SCENARIO.direction_deg_east_of_north,
            "frames": 6,
        },
        "truth_separation": "truth.json is a post-output evaluator input and is not referenced by observation-set.json or detector APIs.",
    }
    atomic_json(out / "ATTRIBUTION.json", attribution)
    files = {}
    for path in sorted(out.iterdir()):
        if path.is_file():
            digest, size = sha256_file(path)
            files[path.name] = {"sha256": digest, "size_bytes": size}
    atomic_json(
        out / "manifest.json",
        {
            "schema_name": "phase02_fixture_manifest",
            "schema_version": 1,
            "files": files,
            "attribution": attribution,
        },
    )
    return files


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT / RELATIVE
    with tempfile.TemporaryDirectory(prefix="phase02-fixture-") as temporary:
        generated = Path(temporary) / "fixture"
        expected = _build(generated)
        if args.check:
            current = target / "manifest.json"
            manifest = json.loads(current.read_text("utf-8"))
            if expected != manifest["files"]:
                raise SystemExit("Phase 02 fixture differs from deterministic rebuild")
            for name, record in expected.items():
                if sha256_file(target / name) != (record["sha256"], record["size_bytes"]):
                    raise SystemExit(f"Phase 02 fixture hash mismatch: {name}")
            return 0
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(generated, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
