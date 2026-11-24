"""Window loading: observation set -> prepared exposures (no truth involved)."""

from __future__ import annotations

import json
from pathlib import Path

from indoria.images.preparation import prepare_exposure


def load_prepared_window(root: Path, observation_set_path: Path):
    obs = json.loads(Path(observation_set_path).read_text())
    return [
        prepare_exposure(
            root / ex["science"]["path"], root / ex["mask"]["path"], ex["row"],
            exposure_id=ex["exposure_id"],
        )
        for ex in obs["exposures"]
    ]
