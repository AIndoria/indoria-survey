import asyncio
import os
from datetime import datetime
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.skipif(
    os.getenv("INDORIA_RUN_INTEGRATION") != "1",
    reason="set INDORIA_RUN_INTEGRATION=1 to query public IRSA",
)
def test_public_query_full_product_and_fits_gate(tmp_path: Path) -> None:
    from indoria.archive.http import ArchiveClient
    from indoria.archive.irsa import SEARCH, QuerySpec, parse_csv, query_params
    from indoria.config import load_config
    from indoria.images.fits import inspect

    root = Path(__file__).parents[2]
    cfg = load_config(root / "configs/phase00.toml", root)
    query = cfg.query
    spec = QuerySpec(
        float(query["ra_deg"]),
        float(query["dec_deg"]),
        datetime.fromisoformat(str(query["start_utc"])),
        datetime.fromisoformat(str(query["end_utc"])),
        *[query.get(k) for k in ("field", "ccdid", "qid", "filtercode", "filefracday")],
    )
    client = ArchiveClient(
        tmp_path,
        tmp_path / "data/raw",
        tmp_path / "data/cache",
        user_agent=str(cfg.network["user_agent"]),
        timeout=60,
        max_bytes=int(cfg.network["max_query_bytes"]),
    )
    csv_path, _, _ = asyncio.run(client.get(SEARCH, query_params(spec)))
    rows = parse_csv(csv_path.read_bytes())
    assert rows
    product = rows[0].product_url
    client.max_bytes = int(cfg.network["max_product_bytes"])
    client.timeout = 180
    fits_path, _, _ = asyncio.run(client.get(product))
    details = inspect(fits_path)
    assert details["wcs_available"]
    assert details["date_obs"] or details["mjd_obs"] or details["jd"], (
        "live FITS time metadata gate failed"
    )
