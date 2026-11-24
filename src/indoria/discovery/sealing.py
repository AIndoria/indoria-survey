"""Truth gate: opens a truth provider only after every arm of every window is sealed and verified."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from indoria.discovery.records import canonical, sha256_text
from indoria.discovery.seal_io import ArmSeal, TruthSeparationError, seal_arm_output, verify_seal  # noqa: F401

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
