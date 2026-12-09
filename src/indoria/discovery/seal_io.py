"""Arm-output sealing primitives (discovery side): write read-only sealed output and verify it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from indoria.discovery.records import canonical, sha256_text


class TruthSeparationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArmSeal:
    arm: str
    window_id: str
    path: str
    payload_sha256: str
    config_sha256: str
    selection_manifest_sha256: str

    def seal_sha256(self) -> str:
        return sha256_text(canonical(asdict(self)))


def seal_arm_output(directory: Path, arm: str, window_id: str, payload: dict, selection_sha: str) -> ArmSeal:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{window_id}.{arm}.sealed.json"
    if path.exists():
        raise TruthSeparationError(f"refusing to overwrite sealed output {path}")
    text = canonical(payload)
    path.write_text(text)
    path.chmod(0o444)
    seal = ArmSeal(arm, window_id, path.name, sha256_text(text), payload["config_sha256"], selection_sha)
    (directory / f"{window_id}.{arm}.seal.json").write_text(canonical(asdict(seal)))
    return seal


def verify_seal(directory: Path, seal: ArmSeal) -> None:
    path = directory / seal.path
    if not path.exists():
        raise TruthSeparationError(f"missing sealed output for arm {seal.arm}")
    if sha256_text(path.read_text()) != seal.payload_sha256:
        raise TruthSeparationError(f"sealed output for arm {seal.arm} changed after sealing")


