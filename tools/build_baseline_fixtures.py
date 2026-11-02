"""Create the tiny deterministic, self-generated Phase 01 engineering controls."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/fixtures/baselines"
SEED = 20261102
PLAN_ID = "phase-01"
PLAN_SHA256 = "3a6fb79cca699cd9023d757ad4112ca5b5685680e97d510cae9aad5e011b39fc"
SYNTHETIC_REVISION = "0" * 64


def identity(path: Path) -> dict:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def make_alert(rng: np.random.Generator) -> None:
    alert = {
        "candid": "indoria-synthetic-phase01",
        "candidate": {"programid": 1, "rb": None},
    }
    for index, name in enumerate(("Science", "Template", "Difference")):
        image = rng.normal(loc=0.0, scale=0.04 + index * 0.01, size=(21, 19)).astype("float32")
        image[10, 8 + index] += 1.0
        buffer = io.BytesIO()
        fits.PrimaryHDU(image).writeto(buffer, checksum=False)
        packed = gzip.compress(buffer.getvalue(), mtime=0)
        alert[f"cutout{name}"] = {
            "stampData": {"$binary": base64.b64encode(packed).decode("ascii")}
        }
    (OUT / "braai-synthetic-alert.json").write_text(
        json.dumps(alert, sort_keys=True, separators=(",", ":")) + "\n"
    )


def make_images(rng: np.random.Generator) -> None:
    controls = OUT / "deepstreaks"
    controls.mkdir(parents=True, exist_ok=True)
    Image.new("L", (96, 64), 0).save(controls / "blank.png", optimize=False)
    noise = rng.integers(0, 256, size=(64, 96), dtype=np.uint8)
    Image.fromarray(noise, mode="L").save(controls / "seeded-noise.png", optimize=False)
    for name, endpoints in (
        ("short-line.png", ((42, 32), (52, 32))),
        ("long-line.png", ((9, 46), (87, 13))),
    ):
        canvas = Image.new("L", (96, 64), 0)
        ImageDraw.Draw(canvas).line(endpoints, fill=255, width=2)
        canvas.save(controls / name, optimize=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    make_alert(rng)
    make_images(rng)
    all_files = [OUT / "braai-synthetic-alert.json", *sorted((OUT / "deepstreaks").glob("*.png"))]
    source = {
        "description": "Indoria-created deterministic synthetic engineering control; no astronomical truth labels",
        "url": None,
        "upstream_repository": "AIndoria/indoria-survey",
        "upstream_revision": SYNTHETIC_REVISION,
        "terms": "Indoria-generated fixture; no third-party input or external data rights asserted",
    }
    braai_path = OUT / "braai-synthetic-alert.json"
    braai_manifest = {
        "schema_version": 1,
        "manifest_type": "baseline_inputs",
        "task": "braai_rb",
        "dataset_id": "braai-synthetic-engineering-v1",
        "description": "Synthetic stamps for deterministic preprocessing and adapter tests only.",
        "labels_status": "unlabeled",
        "terms": source["terms"],
        "records": [
            {
                "input_id": "synthetic-triplet",
                "path": braai_path.relative_to(ROOT).as_posix(),
                **identity(braai_path),
                "kind": "synthetic_alert_triplet",
                "label": None,
                "label_source": None,
                "source": source,
            }
        ],
    }
    (OUT / "braai-inputs.json").write_text(
        json.dumps(braai_manifest, sort_keys=True, indent=2) + "\n"
    )
    ds_manifest = {
        "schema_version": 1,
        "manifest_type": "baseline_inputs",
        "task": "deepstreaks_branches",
        "dataset_id": "deepstreaks-synthetic-controls-v1",
        "description": "Blank, seeded noise and drawn line controls. These are not labeled astronomical examples.",
        "labels_status": "unlabeled",
        "terms": source["terms"],
        "records": [
            {
                "input_id": path.stem,
                "path": path.relative_to(ROOT).as_posix(),
                **identity(path),
                "kind": "synthetic_image_control",
                "label": None,
                "label_source": None,
                "source": source,
            }
            for path in sorted((OUT / "deepstreaks").glob("*.png"))
        ],
    }
    (OUT / "deepstreaks-inputs.json").write_text(
        json.dumps(ds_manifest, sort_keys=True, indent=2) + "\n"
    )
    fixture_manifest = {
        "schema_version": 1,
        "manifest_type": "baseline_fixture",
        "fixture_id": "phase01-synthetic-controls-v1",
        "plan_id": PLAN_ID,
        "plan_sha256": PLAN_SHA256,
        "seed": SEED,
        "generator": "tools/build_baseline_fixtures.py",
        "generated_files": {
            path.relative_to(ROOT).as_posix(): identity(path) for path in all_files
        },
        "attribution": "Created by Indoria Survey solely for engineering controls; not scientific evaluation data.",
    }
    (OUT / "manifest.json").write_text(
        json.dumps(fixture_manifest, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
