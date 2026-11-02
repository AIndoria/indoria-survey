from pathlib import Path

import pytest

from indoria.config import load_config


def test_config_has_only_plan_digest_references():
    root = Path(__file__).parents[2]
    cfg = load_config(root / "configs/phase00.toml", root)
    assert cfg.plan_id == "phase-00" and len(cfg.plan_sha256) == 64
    assert (cfg.raw.name, cfg.cache.name, cfg.fixtures.name, cfg.runs.name) == (
        "raw",
        "cache",
        "fixtures",
        "runs",
    )


def test_rejects_bad_nested_options_and_bounds(tmp_path):
    root = Path(__file__).parents[2]
    text = (root / "configs/phase00.toml").read_text()
    for bad in (
        text.replace("ra_deg = 255.57691", "ra_deg = inf"),
        text.replace("attempts = 3", "attempts = 4"),
        text.replace("field = 535", "field = 1000000"),
    ):
        config = tmp_path / "bad.toml"
        config.write_text(bad)
        with pytest.raises((ValueError, OverflowError)):
            load_config(config, root)


def test_rejects_path_escape(tmp_path):
    root = Path(__file__).parents[2]
    text = (
        (root / "configs/phase00.toml").read_text().replace('raw = "data/raw"', 'raw = "../escape"')
    )
    config = tmp_path / "bad.toml"
    config.write_text(text)
    with pytest.raises((ValueError, OSError)):
        load_config(config, root)
