from pathlib import Path

import pytest

from indoria.experiments.config import load_phase02_config


def test_phase02_config_rejects_unknown_keys_and_limit_escalation(tmp_path):
    config = Path(__file__).parents[2] / "configs/phase02/detect-link.toml"
    root = tmp_path / "workspace"
    root.mkdir()
    copied = root / "config.toml"
    text = config.read_text()
    copied.write_text(text.replace("linker_seconds = 600", "linker_seconds = 601"))
    with pytest.raises(ValueError, match="hard resource limit"):
        load_phase02_config(copied, root)
    copied.write_text(text.replace("roi_pixels = 1024", "roi_pixels = 1024\nunknown = 1"))
    with pytest.raises(ValueError, match="invalid Phase 02 preparation keys"):
        load_phase02_config(copied, root)


def test_phase02_config_rejects_path_overlap_and_credentials(tmp_path):
    config = Path(__file__).parents[2] / "configs/phase02/detect-link.toml"
    root = tmp_path / "workspace"
    root.mkdir()
    copied = root / "config.toml"
    copied.write_text(
        config.read_text().replace('cache = "data/cache"', 'cache = "data/raw/cache"')
    )
    with pytest.raises(ValueError, match="paths overlap"):
        load_phase02_config(copied, root)
    copied.write_text(config.read_text().replace('id = "phase-02"', 'id = "token-private"'))
    with pytest.raises(ValueError, match="plan identity"):
        load_phase02_config(copied, root)
