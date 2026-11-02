from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime

from astropy.time import Time

SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
COLUMNS = "pid,filefracday,field,ccdid,qid,filtercode,imgtypecode,obsdate,obsjd,exptime,ra,dec"


@dataclass(frozen=True)
class QuerySpec:
    ra_deg: float
    dec_deg: float
    start_utc: datetime
    end_utc: datetime
    field: int | None = None
    ccdid: int | None = None
    qid: int | None = None
    filtercode: str | None = None
    filefracday: str | None = None


@dataclass(frozen=True)
class ScienceExposure:
    row: dict[str, str]

    @property
    def product_url(self) -> str:
        return self.product_url_for("science")

    def product_url_for(self, kind: str) -> str:
        r = self.row
        f = str(int(r["field"])).zfill(6)
        c = str(int(r["ccdid"])).zfill(2)
        day = r["filefracday"]
        if len(day) != 14 or r["imgtypecode"] != "o":
            raise ValueError("unsupported ZTF product identity")
        suffixes = {"science": "sciimg.fits", "mask": "mskimg.fits"}
        if kind not in suffixes:
            raise ValueError("unsupported ZTF product kind")
        return f"{DATA}/{day[:4]}/{day[4:8]}/{day[8:]}/ztf_{day}_{f}_{r['filtercode']}_c{c}_{r['imgtypecode']}_q{r['qid']}_{suffixes[kind]}"


def parse_csv(body: bytes) -> tuple[ScienceExposure, ...]:
    text = body.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or not set(COLUMNS.split(",")).issubset(reader.fieldnames):
        raise ValueError("missing IRSA columns")
    rows = []
    identities = {}
    for row in reader:
        if any(row.get(k) in (None, "") for k in COLUMNS.split(",")):
            raise ValueError("null required IRSA value")
        typed = {str(k): str(v) for k, v in row.items()}
        if len(typed["filefracday"]) != 14 or not typed["filefracday"].isdigit():
            raise ValueError("invalid filefracday")
        if typed["filtercode"] not in ("zg", "zr", "zi") or typed["imgtypecode"] != "o":
            raise ValueError("unsupported science row")
        try:
            int(typed["pid"])
            int(typed["field"])
            int(typed["ccdid"])
            int(typed["qid"])
            float(typed["obsjd"])
            float(typed["exptime"])
            float(typed["ra"])
            float(typed["dec"])
        except ValueError as exc:
            raise ValueError("invalid typed IRSA value") from exc
        identity = tuple(typed[k] for k in ("filefracday", "field", "ccdid", "qid", "filtercode"))
        if identity in identities:
            if identities[identity] != typed:
                raise ValueError("conflicting duplicate product identity")
            continue
        identities[identity] = typed
        rows.append(ScienceExposure(typed))
    return tuple(
        sorted(
            rows,
            key=lambda x: (
                x.row["filefracday"],
                int(x.row["field"]),
                int(x.row["ccdid"]),
                int(x.row["qid"]),
                x.row["filtercode"],
                int(x.row["pid"]),
            ),
        )
    )


def query_params(q: QuerySpec) -> dict[str, str]:
    start = Time(q.start_utc, scale="utc").jd
    end = Time(q.end_utc, scale="utc").jd
    clauses = [f"obsjd>={start:.12f}", f"obsjd<{end:.12f}"]
    for k in ("field", "ccdid", "qid", "filtercode", "filefracday"):
        v = getattr(q, k)
        if v is not None:
            clauses.append(f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}")
    return {
        "POS": f"{q.ra_deg},{q.dec_deg}",
        "INTERSECT": "OVERLAPS",
        "COLUMNS": COLUMNS,
        "WHERE": " AND ".join(clauses),
        "ct": "csv",
    }
