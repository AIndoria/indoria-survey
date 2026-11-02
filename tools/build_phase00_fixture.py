from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import WriterLock


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, default=Path("."))
    p.add_argument("--source-run", default="runs/live-fetch")
    p.add_argument("--output", default="data/fixtures/ztf-science")
    a = p.parse_args()
    root = a.workspace.resolve()
    with WriterLock(root):
        _build(root, a)


def _build(root: Path, a) -> None:
    out = (root / a.output).resolve()
    out.relative_to(root)
    out.mkdir(parents=True, exist_ok=False)
    source = json.loads((root / a.source_run / "inspection.json").read_text())
    fits_path = (root / source["path"]).resolve()
    digest, size = sha256_file(fits_path)
    with fits.open(fits_path, memmap=True, mode="readonly") as hdus:
        hdu = hdus[0]
        data = hdu.data
        y0 = data.shape[0] // 2 - 16
        x0 = data.shape[1] // 2 - 16
        cut = data[y0 : y0 + 32, x0 : x0 + 32].copy()
        header = hdu.header.copy()
        header.update(WCS(header).slice((slice(y0, y0 + 32), slice(x0, x0 + 32))).to_header())
        header.add_history("Derived central 32x32 fixture; see manifest.json")
    hdu = fits.PrimaryHDU(cut, header)
    hdu.add_checksum(when=datetime(2000, 1, 1, 0, 0, 0))
    fits.HDUList([hdu]).writeto(out / "science-32.fits", overwrite=False)
    query = json.loads((root / "runs/live-query/query.json").read_text())
    row = next(r for r in query["rows"] if r["filefracday"] == "20180411467847")
    with (out / "metadata.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    fh, fs = sha256_file(out / "science-32.fits")
    mh, ms = sha256_file(out / "metadata.csv")
    query_manifest = root / "runs/live-query/manifest.json"
    query_config = root / "runs/live-query/config.json"
    manifest = {
        "plan_id": "phase-00",
        "plan_sha256": "184b7a6651e9c82b3c6d753137d3e2327c424cdda59ceabc1ee08cc2425a9ff1",
        "query_manifest_sha256": sha256_file(query_manifest)[0]
        if query_manifest.exists()
        else None,
        "query_config_sha256": sha256_file(query_config)[0] if query_config.exists() else None,
        "fixture_builder_sha256": sha256_file(root / "tools/build_phase00_fixture.py")[0],
        "schema_version": 1,
        "manifest_type": "fixture",
        "fixture": "ztf-science",
        "parent_url": source["source_url"],
        "parent_sha256": digest,
        "parent_size_bytes": size,
        "metadata_row": row,
        "metadata_response_sha256": query["metadata_sha256"],
        "crop": {
            "hdu": 0,
            "x0": x0,
            "y0": y0,
            "width": 32,
            "height": 32,
            "operation": "integer-pixel central slice; WCS sliced with Astropy; pixels preserved",
        },
        "files": {
            "science-32.fits": {"sha256": fh, "size_bytes": fs},
            "metadata.csv": {"sha256": mh, "size_bytes": ms},
        },
        "attribution": "Zwicky Transient Facility public science image accessed via NASA/IPAC IRSA ZTF Image Service (DOI 10.26131/IRSA539).",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    (out / "README.md").write_text(
        "Derived 32x32 central pixel fixture from public ZTF science image. Pixels are unchanged; WCS is sliced to the cropped window. Parent digest, exact source, metadata row, and file hashes are in manifest.json.\n\nAttribution: Based on ZTF public science data served by NASA/IPAC IRSA, ZTF Image Service DOI 10.26131/IRSA539. See https://irsa.ipac.caltech.edu/Missions/ztf.html and https://irsa.ipac.caltech.edu/docs/program_interface/ztf_metadata.html.\n"
    )


if __name__ == "__main__":
    main()
