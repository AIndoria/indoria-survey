"""Double-transcribe the published Phase 03 cadence roster from the paper PDF.

The source PDF is deliberately user-supplied and is not committed. Poppler's
layout-preserving and content-order extractors are parsed independently; any
row or value disagreement fails closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

EXPECTED_PDF_SHA256 = "724a04c646a95d015cc160b2b4f4bfcc68c378ad7c029a3336343270dc5e6b3f"
TABLE_COUNTS = {"A1": 42, "A2": 26, "A3": 55}
EXPECTED_FIELD_COUNT = 65


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_text(text: str) -> tuple[list[dict], dict[str, int]]:
    active_table: str | None = None
    counts = {table: 0 for table in TABLE_COUNTS}
    rows: list[dict] = []
    for line in text.splitlines():
        if re.search(r"\bTable A1\.", line):
            active_table = "A1"
            continue
        if re.search(r"\bTable A2\.", line):
            active_table = "A2"
            continue
        if re.search(r"\bTable A3\.", line) and "continued" not in line.lower():
            active_table = "A3"
            continue
        if active_table is None:
            continue
        if not re.match(r"^\s*\d{2}-\d{2}-\d{2,4}\s+\d{3}\s+", line):
            continue

        source_tokens = line.split()
        if len(source_tokens) < 7:
            raise ValueError("appendix_roster_row_truncated")
        date_text, field_text, ra_text, dec_text, gal_lat_text, gal_lon_text, epoch_text = (
            source_tokens[:7]
        )
        date_format = "%m-%d-%y" if len(date_text.rsplit("-", 1)[1]) == 2 else "%m-%d-%Y"
        date = datetime.strptime(date_text, date_format).date().isoformat()
        # One published A3 row prints `3.0889.`; retain that raw token and
        # remove the typesetting punctuation for its numeric value only.
        gal_lat_numeric = gal_lat_text.removesuffix(".")
        values = {
            "field_id": int(field_text),
            "ra_deg": float(ra_text.replace("−", "-")),
            "dec_deg": float(dec_text.replace("−", "-")),
            "galactic_latitude_deg": float(gal_lat_numeric.replace("−", "-")),
            "galactic_longitude_deg": float(gal_lon_text.replace("−", "-")),
            "published_epoch_count": int(epoch_text),
        }
        counts[active_table] += 1
        rows.append(
            {
                "table": active_table,
                "row_locator": f"{active_table}:{counts[active_table]}",
                "utc_date": date,
                **values,
                "source_line": line.strip(),
            }
        )
    return rows, counts


def _canonical_rows(rows: list[dict]) -> bytes:
    return json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def build_roster(pdf: Path) -> dict:
    pdf = pdf.resolve(strict=True)
    pdf_bytes = pdf.read_bytes()
    pdf_sha256 = _sha(pdf_bytes)
    if pdf_sha256 != EXPECTED_PDF_SHA256:
        raise ValueError("phase03_cadence_roster_source_pdf_digest_mismatch")
    version = subprocess.run(["pdftotext", "-v"], check=True, capture_output=True, text=True)
    extractor_version = (version.stderr or version.stdout).splitlines()[0].strip()
    results = {}
    for method, mode in (("layout", "-layout"), ("content_order", "-raw")):
        extracted = subprocess.run(
            ["pdftotext", mode, str(pdf), "-"], check=True, capture_output=True
        ).stdout
        rows, counts = _parse_text(extracted.decode("utf-8"))
        if counts != TABLE_COUNTS or len(rows) != 123:
            raise ValueError(f"phase03_cadence_roster_{method}_count_mismatch")
        results[method] = {
            "rows": rows,
            "row_sha256": _sha(_canonical_rows(rows)),
            "text_sha256": _sha(extracted),
            "table_counts": counts,
        }
    left, right = results["layout"], results["content_order"]
    semantic_rows = lambda rows: [
        {key: value for key, value in row.items() if key != "source_line"} for row in rows
    ]
    semantic_layout = semantic_rows(left["rows"])
    semantic_raw = semantic_rows(right["rows"])
    if semantic_layout != semantic_raw or _sha(_canonical_rows(semantic_layout)) != _sha(
        _canonical_rows(semantic_raw)
    ):
        raise ValueError("phase03_cadence_roster_transcriptions_disagree")
    field_ids = sorted({row["field_id"] for row in left["rows"]})
    keys = [(row["utc_date"], row["field_id"]) for row in left["rows"]]
    if len(set(keys)) != 123 or len(field_ids) != EXPECTED_FIELD_COUNT:
        raise ValueError("phase03_cadence_roster_key_or_field_count_mismatch")
    return {
        "schema_name": "phase03_cadence_first_published_roster",
        "schema_version": 1,
        "campaign_id": "phase03-cadence-first-v1",
        "source": {
            "citation": "Kupfer et al. 2021, MNRAS 505, 1254, Tables A1-A3 including continuation",
            "publication_url": "https://academic.oup.com/mnras/article/505/1/1254/6274690",
            "author_manuscript_url": "https://arxiv.org/abs/2105.02758",
            "source_pdf_sha256": pdf_sha256,
            "source_pdf_bytes": len(pdf_bytes),
            "extractor": extractor_version,
            "transcriptions": {
                name: {
                    "method": method,
                    "text_sha256": results[method]["text_sha256"],
                    "normalized_rows_sha256": _sha(_canonical_rows(semantic_layout)),
                }
                for name, method in (
                    ("transcription_a", "layout"),
                    ("transcription_b", "content_order"),
                )
            },
            "numeric_normalization": "Convert Unicode minus to ASCII minus. Preserve source_line; strip one trailing period only from the galactic-latitude numeric token in A3:32 (field 513, 2018-12-17), where the PDF prints 3.0889. as punctuation.",
            "aggregate_discrepancy": {
                "paper_summary_field_count": 64,
                "appendix_distinct_field_count": EXPECTED_FIELD_COUNT,
                "operational_rule": "Use every independently verified appendix date/field row; do not delete a field to force equality with the aggregate summary.",
            },
        },
        "counts": {
            "table_rows": TABLE_COUNTS,
            "total_rows": len(left["rows"]),
            "unique_date_field_keys": len(set(keys)),
            "distinct_field_ids": len(field_ids),
            "distinct_utc_dates": len({row["utc_date"] for row in left["rows"]}),
            "field_ids": field_ids,
            "transcriptions_identical": True,
        },
        "roster": left["rows"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = build_roster(args.source_pdf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(value["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
