"""Seal discovery output and gate truth access behind both arms' completed, verified seals.

Discovery code never imports this module's truth side: `TruthGate` is the only route to a truth
provider and it refuses to call it until every required arm output exists on disk and re-hashes to
its seal. Truth providers are injected; nothing here knows how truth is obtained.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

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


class TruthProvider(Protocol):
    def query(self, window_id: str) -> object: ...


class TruthGate:
    """Opens truth only after every (window, arm) seal in the selection manifest verifies."""

    def __init__(self, directory: Path, selection_manifest: dict, arms: tuple[str, ...] = ("A", "B")):
        self.directory = Path(directory)
        self.selection = selection_manifest
        self.selection_sha = sha256_text(canonical(selection_manifest))
        self.arms = arms
        self.opened = False

    def _seals(self) -> list[ArmSeal]:
        seals = []
        for window in self.selection["windows"]:
            for arm in self.arms:
                seal_path = self.directory / f"{window['window_id']}.{arm}.seal.json"
                if not seal_path.exists():
                    raise TruthSeparationError(
                        f"arm {arm} not sealed for window {window['window_id']}: truth stays closed"
                    )
                seal = ArmSeal(**json.loads(seal_path.read_text()))
                if seal.selection_manifest_sha256 != self.selection_sha:
                    raise TruthSeparationError("seal does not belong to this selection manifest")
                verify_seal(self.directory, seal)
                seals.append(seal)
        return seals

    def open(self, provider: TruthProvider) -> dict[str, object]:
        seals = self._seals()  # raises unless every arm of every window is complete and intact
        self.opened = True
        return {w["window_id"]: provider.query(w["window_id"]) for w in self.selection["windows"] if seals}
