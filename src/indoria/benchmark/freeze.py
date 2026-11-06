"""Durable candidate output commitment assembled before truth scoring."""

from __future__ import annotations

import json
from pathlib import Path

from indoria.benchmark.bundle import freeze_outputs
from indoria.benchmark.runner import case_freeze_record
from indoria.benchmark.schemas import canonical_sha256, validate_record
from indoria.provenance.storage import atomic_json


def freeze_campaign_outputs(
    workspace: Path,
    input_freeze_path: Path,
    *,
    outputs_dir: Path | None = None,
    output_path: Path,
    code_head: str,
) -> dict:
    root = workspace.resolve()
    input_path = input_freeze_path if input_freeze_path.is_absolute() else root / input_freeze_path
    input_path = input_path.resolve(strict=True)
    input_path.relative_to(root)
    input_freeze = validate_record(json.loads(input_path.read_text("utf-8")), "benchmark_freeze")
    if not input_freeze["minimums_met"]:
        raise ValueError("cannot freeze outputs for an incomplete input selection")
    if input_freeze["code_head"] != code_head or input_freeze["code_dirty"] is not False:
        raise ValueError("output freeze code does not match the clean frozen input engine")
    result_records = []
    results_root = (outputs_dir or root / "runs/phase03/blind-results").resolve()
    results_root.relative_to(root)
    for expected in input_freeze["cases"]:
        result_path = results_root / f"{expected['case_id']}.json"
        result = validate_record(json.loads(result_path.read_text("utf-8")), "blind_case_result")
        if result["case_id"] != expected["case_id"]:
            raise ValueError("blind result order/identity differs from frozen input")
        result_records.append(case_freeze_record(root, result))
    record = freeze_outputs(
        root,
        result_records,
        input_freeze_sha256=canonical_sha256(input_freeze),
        code_head=code_head,
    )
    path = output_path if output_path.is_absolute() else root / output_path
    path = path.resolve()
    path.relative_to(root)
    if path.exists():
        raise ValueError("candidate output freeze is immutable and already exists")
    atomic_json(path, record)
    return record
