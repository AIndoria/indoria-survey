"""Frozen historical exposure identities excluded from Phase 03 selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ExposureExclusionError(ValueError):
    """The historical Phase 02/03 exclusion artifact is missing or inconsistent."""


def load_exposure_exclusions(
    root: Path, config: dict
) -> tuple[set[tuple[str, int, int, int, str]], dict]:
    settings = config.raw["exposure_exclusions"]
    path = root / settings["path"]
    if path.is_symlink():
        raise ExposureExclusionError("phase03_exposure_exclusion_symlink_rejected")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root.resolve())
    except (OSError, ValueError) as error:
        raise ExposureExclusionError("phase03_exposure_exclusion_path_invalid") from error
    if not resolved.is_file():
        raise ExposureExclusionError("phase03_exposure_exclusion_not_a_file")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != settings["sha256"]:
        raise ExposureExclusionError("phase03_exposure_exclusion_digest_mismatch")
    try:
        value = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExposureExclusionError("phase03_exposure_exclusion_json_invalid") from error
    expected = {
        "schema_name",
        "schema_version",
        "campaign_id",
        "identity_schema",
        "basis",
        "source_scope",
        "sources",
        "identity_count",
        "identity_set_sha256",
        "identities",
    }
    if (
        not isinstance(value, dict)
        or set(value) != expected
        or value["schema_name"] != "phase03_exposure_exclusion_list"
        or value["schema_version"] != 1
        or value["campaign_id"] != "phase03-object-aware-v1"
        or value["identity_schema"] != ["filefracday", "field", "ccdid", "qid", "filtercode"]
        or not isinstance(value["basis"], str)
        or not isinstance(value["source_scope"], list)
        or not isinstance(value["sources"], list)
        or not isinstance(value["identities"], list)
    ):
        raise ExposureExclusionError("phase03_exposure_exclusion_schema_invalid")
    if (
        value["identity_count"] != settings["identity_count"]
        or len(value["identities"]) != value["identity_count"]
    ):
        raise ExposureExclusionError("phase03_exposure_exclusion_count_mismatch")
    identities = []
    for identity in value["identities"]:
        if (
            not isinstance(identity, list)
            or len(identity) != 5
            or any(not isinstance(item, str) for item in identity)
            or not identity[0]
            or not all(item.isdecimal() and str(int(item)) == item for item in identity[1:4])
            or identity[4] not in {"zg", "zr", "zi"}
        ):
            raise ExposureExclusionError("phase03_exposure_exclusion_identity_invalid")
        identities.append(tuple(identity))
    if identities != sorted(set(identities)):
        raise ExposureExclusionError("phase03_exposure_exclusion_order_or_duplicate_invalid")
    set_digest = hashlib.sha256(
        json.dumps(value["identities"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if set_digest != value["identity_set_sha256"] or set_digest != settings["identity_set_sha256"]:
        raise ExposureExclusionError("phase03_exposure_exclusion_identity_digest_mismatch")
    for source in value["sources"]:
        if (
            not isinstance(source, dict)
            or set(source) != {"path", "sha256", "size_bytes"}
            or not isinstance(source["path"], str)
            or len(source["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in source["sha256"])
            or type(source["size_bytes"]) is not int
            or source["size_bytes"] < 0
        ):
            raise ExposureExclusionError("phase03_exposure_exclusion_source_provenance_invalid")
    artifact = {
        "path": resolved.relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": len(raw_bytes),
        "kind": "phase03_exposure_exclusion_list",
        "media_type": "application/json",
    }
    return {
        (identity[0], int(identity[1]), int(identity[2]), int(identity[3]), identity[4])
        for identity in identities
    }, artifact
