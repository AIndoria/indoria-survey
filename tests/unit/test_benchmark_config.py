from pathlib import Path

import pytest

from indoria.benchmark.config import load_config

PROJECT = Path(__file__).resolve().parents[2]


def test_frozen_phase03_config_loads_with_exact_plan_identity():
    config = load_config(PROJECT / "configs/phase03/benchmark.toml", PROJECT)
    assert config.raw["plan"]["id"] == "phase-03"
    assert config.raw["selection"]["minimum_cases"] == 8


def test_object_aware_config_has_exact_candidate_identity_and_resource_caps():
    config = load_config(PROJECT / "configs/phase03/object-aware.toml", PROJECT)
    assert config.curation_mode == "object_aware_v1"
    assert (
        config.raw["plan"]["sha256"]
        == "754439cb5fb184223b6f46d81883c63f0e591d8d7ed0d22840951d3765436869"
    )
    assert config.raw["truth"]["jpl_user_agent_contact"] == "research@indoria.org"
    assert config.raw["selection"]["minimum_utc_nights"] == 4


def test_object_aware_config_rejects_cap_drift(tmp_path):
    source = (PROJECT / "configs/phase03/object-aware.toml").read_text()
    source = source.replace("max_horizons_requests = 128", "max_horizons_requests = 129")
    path = tmp_path / "object-aware.toml"
    path.write_text(source)
    with pytest.raises(ValueError):
        load_config(path, tmp_path)


def test_object_aware_config_rejects_fallback_fields(tmp_path):
    source = (PROJECT / "configs/phase03/object-aware.toml").read_text()
    source += "\n[retained_fallback]\nenabled = true\n"
    path = tmp_path / "object-aware.toml"
    path.write_text(source)
    with pytest.raises(ValueError):
        load_config(path, tmp_path)


@pytest.mark.parametrize(
    "replacement",
    [
        ("match_radius_arcsec = 2.0", "match_radius_arcsec = 3.0"),
        ("max_requests = 300", "max_requests = 301"),
        ('sha256 = "b85d', 'api_key = "secret"\nsha256 = "b85d'),
    ],
)
def test_config_rejects_scientific_or_network_bound_changes(tmp_path, replacement):
    source = (PROJECT / "configs/phase03/benchmark.toml").read_text()
    changed = source.replace(*replacement)
    assert changed != source
    path = tmp_path / "benchmark.toml"
    path.write_text(changed)
    with pytest.raises(ValueError):
        load_config(path, tmp_path)


def test_config_rejects_path_outside_workspace(tmp_path):
    with pytest.raises(ValueError):
        load_config(PROJECT / "configs/phase03/benchmark.toml", tmp_path)
