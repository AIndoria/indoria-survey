"""Product acquisition with hash/provenance. Production: anonymous HTTPS to IRSA only. Offline fixture
mode copies files by basename from a local directory (used by tests and by `--offline-fixture-root`)."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from indoria.archive.irsa import ScienceExposure
from indoria.discovery.frontend_b import difference_url

ALLOWED_HOST = "irsa.ipac.caltech.edu"
MAX_BYTES = 200 * 1024**2


class AcquisitionError(RuntimeError):
    pass


def product_urls(row: dict) -> dict[str, str]:
    se = ScienceExposure(row)
    return {"science": se.product_url_for("science"), "mask": se.product_url_for("mask"),
            "difference": difference_url(se.product_url_for("science"))}


def http_fetch(url: str, dest: Path, *, attempts: int = 3, timeout: float = 180.0) -> dict:
    import httpx

    if ALLOWED_HOST not in url:
        raise AcquisitionError("host not allowed")
    last = None
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout) as client:
        for attempt in range(1, attempts + 1):
            try:
                r = client.get(url)
            except httpx.HTTPError as err:
                last = repr(err)
                continue
            if r.status_code in (404, 403):
                return {"url": url, "status": r.status_code, "path": None, "sha256": None, "bytes": 0}
            if r.status_code != 200:
                last = f"http_{r.status_code}"
                continue
            if len(r.content) > MAX_BYTES:
                raise AcquisitionError("product exceeds size bound")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return {"url": url, "status": 200, "path": str(dest), "sha256": hashlib.sha256(r.content).hexdigest(), "bytes": len(r.content)}
    raise AcquisitionError(f"acquisition failed: {last}")


def fixture_fetch(root: Path):
    def fetch(url: str, dest: Path) -> dict:
        src = Path(root) / url.rsplit("/", 1)[-1]
        if not src.exists():
            return {"url": url, "status": 404, "path": None, "sha256": None, "bytes": 0}
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        data = dest.read_bytes()
        return {"url": url, "status": 200, "path": str(dest), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return fetch


def acquire_window(rows: list[dict], directory: Path, fetch) -> dict:
    """Returns {exposure_id: {"science": prov, "mask": prov, "difference": prov}}; science/mask must exist."""
    out = {}
    for row in rows:
        urls = product_urls(row)
        entry = {}
        for kind, url in urls.items():
            entry[kind] = fetch(url, Path(directory) / url.rsplit("/", 1)[-1])
        if entry["science"]["status"] != 200 or entry["mask"]["status"] != 200:
            raise AcquisitionError(f"science/mask product unavailable for exposure {row['expid']}")
        out[row["expid"]] = entry
    return out
