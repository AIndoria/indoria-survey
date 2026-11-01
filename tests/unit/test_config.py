from pathlib import Path

from indoria.config import load_config


def test_config_has_only_plan_digest_references():
    root = Path(__file__).parents[2]
    cfg = load_config(root / "configs/phase00.toml", root)
    assert cfg.plan_id == "phase-00" and len(cfg.plan_sha256) == 64
