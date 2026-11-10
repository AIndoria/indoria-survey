"""Explicit sanitized bundle export and output commitments."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indoria.benchmark.schemas import canonical_sha256, seal_record
from indoria.benchmark.selection import neutral_case_id

_FORBIDDEN = {
    "object_number",
    "object_name",
    "designation",
    "predicted_position",
    "ephemeris",
    "truth_path",
    "difficulty_stratum",
}
_FORBIDDEN_FITS_KEYWORDS = {
    "ASTEROID",
    "DESIGNATION",
    "HORIZONS_ID",
    "MPC_DES",
    "OBJECT_NAME",
    "OBJNAME",
    "TARGET",
    "TARGET_ID",
    "TARGETID",
}


def _walk_keys(x: Any):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k).lower()
            yield from _walk_keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk_keys(v)


def verify_blind_payload(record: dict) -> None:
    if _FORBIDDEN.intersection(_walk_keys(record)):
        raise ValueError("truth-bearing key in blind payload")


def verify_blind_fits_headers(path: Path) -> None:
    """Reject nonstandard FITS headers that directly disclose target identity."""
    from astropy.io import fits

    try:
        with fits.open(path, mode="readonly", memmap=True, do_not_scale_image_data=True) as hdus:
            for hdu in hdus:
                for key in hdu.header:
                    normalized = str(key).strip().upper()
                    if normalized in _FORBIDDEN_FITS_KEYWORDS:
                        raise ValueError(
                            "target-identifying FITS header is forbidden in blind input"
                        )
    except OSError as error:
        raise ValueError("blind bundle contains unreadable FITS input") from error


def export_bundle(
    source_root: Path,
    destination: Path,
    observation_set: dict,
    config_file: Path,
    *,
    engine_head: str,
    engine_plan_sha256: str,
    case_id: str | None = None,
) -> dict:
    verify_blind_payload(observation_set)
    identity_rows = [exposure["row"] for exposure in observation_set.get("exposures", [])]
    expected_case_id = neutral_case_id(
        [
            "|".join(str(row[k]) for k in ("filefracday", "field", "ccdid", "qid", "filtercode"))
            for row in identity_rows
        ]
    )
    if case_id is not None and case_id != expected_case_id:
        raise ValueError("case ID must depend only on ordered product identities")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("bundle destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "data/raw").mkdir(parents=True, exist_ok=True)
    (destination / "configs/phase02").mkdir(parents=True, exist_ok=True)
    (destination / "data/cache").mkdir(exist_ok=True)
    (destination / "runs").mkdir(exist_ok=True)
    # Only accepted observation-set referenced products and one frozen engine config are exported.
    shutil.copyfile(config_file, destination / "configs/phase02/detect-link.toml")
    obs_copy = json.loads(json.dumps(observation_set))
    copied = set()

    def copy_artifact(art):
        # Phase 02 observation-set query artifacts use the archive schema's
        # ``relative_path`` key, while file and bundle descriptors use
        # ``path``. Accept both without rewriting the observation record.
        artifact_path = art.get("path", art.get("relative_path"))
        if not isinstance(artifact_path, str):
            raise TypeError("bundle artifact path is missing")
        rel = Path(artifact_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("artifact path escape")
        src = source_root / rel
        if any(part.is_symlink() for part in (src, *src.parents) if part != source_root.parent):
            raise ValueError("symlink in blind input")
        src = src.resolve(strict=True)
        src.relative_to(source_root.resolve())
        if src.stat().st_nlink > 1:
            raise ValueError("hard-linked input is not permitted in blind bundle")
        if (
            hashlib.sha256(src.read_bytes()).hexdigest() != art["sha256"]
            or src.stat().st_size != art["size_bytes"]
        ):
            raise ValueError("input artifact integrity failure")
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        copied.add(rel.as_posix())

    for art in obs_copy.get("query_artifacts", []):
        copy_artifact(art)
    for exposure in obs_copy["exposures"]:
        for product in ("science", "mask"):
            art = exposure[product]
            copy_artifact(art)
            if Path(art["path"]).suffix.lower() in {".fits", ".fit", ".fts"}:
                verify_blind_fits_headers(destination / art["path"])
    # Keep the observation record outside the writable run mount.
    observation_path = "data/derived/phase03/observation-set.json"
    (destination / observation_path).parent.mkdir(parents=True, exist_ok=True)
    (destination / observation_path).write_text(
        json.dumps(obs_copy, sort_keys=True, separators=(",", ":")) + "\n"
    )
    files = []
    for p in sorted(x for x in destination.rglob("*") if x.is_file()):
        files.append(
            {
                "path": p.relative_to(destination).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "kind": "accepted_engine_config"
                if p.name == "detect-link.toml"
                else "observation_input",
                "media_type": "application/toml"
                if p.suffix == ".toml"
                else "application/json"
                if p.suffix == ".json"
                else "application/fits",
            }
        )
    result = {
        "schema_name": "blind_bundle",
        "schema_version": 1,
        "status": "success",
        "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "case_id": case_id or canonical_sha256([x["sha256"] for x in files])[:24],
        "observation_set": observation_path,
        "config": "configs/phase02/detect-link.toml",
        "inputs": files,
        "engine_head": engine_head,
        "engine_plan_sha256": engine_plan_sha256,
    }
    verify_blind_payload(result)
    return seal_record(result)


def freeze_outputs(
    root: Path,
    case_records: list[dict],
    *,
    input_freeze_sha256: str,
    code_head: str,
) -> dict:
    root = root.resolve()

    def descriptor(path: str, kind: str, media_type: str = "application/json") -> dict:
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("output artifact path must be relative and contained")
        candidate = root / rel
        if candidate.is_symlink():
            raise ValueError("output artifact cannot be a symlink")
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
        if not resolved.is_file():
            raise ValueError("output artifact must be a regular file")
        return {
            "path": rel.as_posix(),
            "size_bytes": resolved.stat().st_size,
            "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
            "kind": kind,
            "media_type": media_type,
        }

    cases = []
    outputs = []
    for record in case_records:
        result_artifact = descriptor(record["result_path"], "blind_case_result")
        bundle_artifact = descriptor(record["bundle_path"], "blind_bundle")
        scientific = [
            descriptor(x["path"], x["kind"], x.get("media_type", "application/json"))
            for x in record["scientific_outputs"]
        ]
        outputs.extend([result_artifact, *scientific])
        cases.append(
            {
                "case_id": record["case_id"],
                "status": record["status"],
                "failure_code": record["failure_code"],
                "elapsed_seconds": record["elapsed_seconds"],
                "bundle": bundle_artifact,
                "result": result_artifact,
                "scientific_outputs": scientific,
            }
        )
    aggregate = canonical_sha256({"cases": cases, "outputs": outputs})
    return seal_record(
        {
            "schema_name": "candidate_output_freeze",
            "schema_version": 1,
            "status": "success",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "input_freeze_sha256": input_freeze_sha256,
            "code_head": code_head,
            "case_order": [x["case_id"] for x in case_records],
            "cases": cases,
            "outputs": outputs,
            "aggregate_sha256": aggregate,
        }
    )
