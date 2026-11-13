from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


class Phase06Error(RuntimeError):
    """Base error with a stable machine-readable code."""

    code = "phase06_error"

    def __init__(self, message: str):
        super().__init__(message)


class SchemaError(Phase06Error):
    code = "phase06_schema_error"


class ProvenanceError(Phase06Error):
    code = "phase06_provenance_error"


class IsolationError(Phase06Error):
    code = "phase06_isolation_error"


class StageOrderError(Phase06Error):
    code = "phase06_stage_order_error"


class EvidenceStatus(StrEnum):
    PRESENT = "present"
    COMPLETE_EMPTY = "complete_empty"
    UNAVAILABLE = "unavailable"
    NOT_IN_SCOPE = "not_in_scope"


@dataclass(frozen=True)
class EvidenceValue:
    """An explicit evidence state; absence is never represented as an empty success."""

    status: EvidenceStatus
    value: Any = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status is EvidenceStatus.PRESENT:
            if self.value is None or self.reason is not None:
                raise SchemaError(
                    "present evidence needs a value and cannot carry an absence reason"
                )
        elif self.status is EvidenceStatus.COMPLETE_EMPTY:
            if self.value not in (None, [], {}) or not self.reason:
                raise SchemaError("complete-empty evidence needs an explicit semantic reason")
        elif self.status in {EvidenceStatus.UNAVAILABLE, EvidenceStatus.NOT_IN_SCOPE} and (
            self.value is not None or not self.reason
        ):
            raise SchemaError("absent evidence needs a reason and cannot carry a value")

    def require(self, label: str) -> Any:
        if self.status is not EvidenceStatus.PRESENT:
            raise ProvenanceError(
                f"required evidence {label} is {self.status.value}: {self.reason}"
            )
        return self.value


def canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise SchemaError("record is not canonical JSON") from error


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def record_payload(record: dict[str, Any], digest_key: str = "record_sha256") -> dict[str, Any]:
    if not isinstance(record, dict) or digest_key not in record:
        raise SchemaError(f"record lacks {digest_key}")
    return {key: value for key, value in record.items() if key != digest_key}


def verify_record_digest(record: dict[str, Any], expected: str | None = None) -> str:
    declared = record.get("record_sha256")
    actual = canonical_sha256(record_payload(record))
    if not isinstance(declared, str) or declared != actual or (expected and actual != expected):
        raise ProvenanceError("canonical record digest mismatch")
    return actual


def safe_file(root: Path, relative: str | Path, *, require_regular: bool = True) -> Path:
    """Resolve an evidence file without allowing links, traversal, or escape."""

    rel = PurePosixPath(str(relative).replace(os.sep, "/"))
    if rel.is_absolute() or not rel.parts or any(part in {"", ".", ".."} for part in rel.parts):
        raise IsolationError("evidence path is not a confined relative path")
    root_abs = root.resolve(strict=True)
    current = root_abs
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise IsolationError("evidence paths may not contain symlinks")
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(root_abs)
    except (OSError, ValueError) as error:
        raise IsolationError("evidence path is missing or escapes its root") from error
    if require_regular and not resolved.is_file():
        raise IsolationError("evidence artifact is not a regular file")
    return resolved


def validate_member(member: Any) -> dict[str, Any]:
    required = {
        "detection_id",
        "exposure_id",
        "time_tai_mjd",
        "position_icrs_deg",
        "covariance_east_north_arcsec2",
    }
    if not isinstance(member, dict) or set(member) != required:
        raise SchemaError("member row has unexpected fields")
    detection_id = member["detection_id"]
    exposure_id = member["exposure_id"]
    if not isinstance(detection_id, str) or not detection_id or not isinstance(exposure_id, str):
        raise SchemaError("member identity is malformed")
    try:
        epoch = float(member["time_tai_mjd"])
        ra, dec = map(float, member["position_icrs_deg"])
        cov = np.asarray(member["covariance_east_north_arcsec2"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SchemaError("member astrometry is malformed") from error
    if (
        not math.isfinite(epoch)
        or not math.isfinite(ra)
        or not math.isfinite(dec)
        or not 0 <= ra < 360
        or not -90 <= dec <= 90
        or cov.shape != (2, 2)
        or not np.all(np.isfinite(cov))
        or not np.allclose(cov, cov.T, rtol=0, atol=1e-12)
    ):
        raise SchemaError("member astrometry is outside its finite coordinate/covariance domain")
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise SchemaError("member covariance is not positive definite")
    return {
        "detection_id": detection_id,
        "exposure_id": exposure_id,
        "time_tai_mjd": epoch,
        "position_icrs_deg": [ra, dec],
        "covariance_east_north_arcsec2": cov.tolist(),
    }


def angular_delta_deg(left: float, right: float) -> float:
    """Signed shortest wrap-aware difference left - right in degrees."""

    return (float(left) - float(right) + 180.0) % 360.0 - 180.0


def spherical_separation_arcsec(a: tuple[float, float], b: tuple[float, float]) -> float:
    ra1, dec1 = np.deg2rad([float(a[0]), float(a[1])])
    ra2, dec2 = np.deg2rad([float(b[0]), float(b[1])])
    ddec = dec2 - dec1
    dra = (ra2 - ra1 + np.pi) % (2 * np.pi) - np.pi
    hav = np.sin(ddec / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin(dra / 2) ** 2
    angle = 2 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))
    return float(np.rad2deg(angle) * 3600.0)
