import json
from pathlib import Path
from types import SimpleNamespace

from indoria.experiments.config import load_phase02_config
from indoria.experiments.schemas import canonical_sha256
from indoria.experiments.tier_a import (
    _gain_summary_fields,
    _scenario_wall_seconds,
    _target_scenario_count,
)
from indoria.phase05.tier_b_campaign import (
    ACCEPTED_DETECT_LINK_SHA256,
    BACKGROUND_ORDER,
    DIRECTION_GRID,
    SNR_GRID,
    SPEED_GRID,
    TierBCampaignError,
    _check_freeze,
    _scenario_payload,
    build_balanced_scenarios,
    prove_serial_parallel_equivalence,
)
from indoria.provenance.hashing import sha256_file


def test_balanced_grid_order_parent_binding_and_cell_coverage():
    root = Path(__file__).parents[2]
    config = load_phase02_config(root / "configs/phase02/inject-grid.toml", root)
    parents = [
        {"background_id": key, "observation_set_sha256": str(index) * 64}
        for index, key in enumerate(BACKGROUND_ORDER, start=1)
    ]
    scenarios = build_balanced_scenarios(config, parents)

    assert len(scenarios) == 64
    assert [(x.direction_index, x.snr_index, x.speed_index) for x in scenarios] == [
        (k, i, j) for k in range(4) for i in range(4) for j in range(4)
    ]
    assert [
        (x.target_snr, x.speed_arcsec_min, x.direction_deg_east_of_north) for x in scenarios[:4]
    ] == [(SNR_GRID[0], SPEED_GRID[j], DIRECTION_GRID[0]) for j in range(4)]
    assert len({x.scenario_id for x in scenarios}) == 64
    assert [sum(x.background_id == key for x in scenarios) for key in BACKGROUND_ORDER] == [32, 32]
    for scenario in scenarios:
        k, i, j = (
            scenario.direction_index,
            scenario.snr_index,
            scenario.speed_index,
        )
        assert scenario.start_fraction_xy == ((0.15, 0.35), (0.65, 0.85))[k // 2]
        assert scenario.available_exposures == (4, 6)[(i + k // 2) % 2]
        assert scenario.missing_exposure_index == (None, 2)[(j + k // 2) % 2]
        assert scenario.background_id == BACKGROUND_ORDER[(i + j + k) % 2]
    for snr_index in range(4):
        for speed_index in range(4):
            cell = [
                x for x in scenarios if (x.snr_index, x.speed_index) == (snr_index, speed_index)
            ]
            assert len(cell) == 4
            assert [sum(x.background_id == key for x in cell) for key in BACKGROUND_ORDER] == [2, 2]
    changed_parent = [dict(item) for item in parents]
    changed_parent[0]["observation_set_sha256"] = "f" * 64
    changed = build_balanced_scenarios(config, changed_parent)
    assert scenarios[0].scenario_id != changed[0].scenario_id
    assert scenarios[0].scenario_id == build_balanced_scenarios(config, parents)[0].scenario_id


def test_synthetic_serial_parallel_tier_b_equivalence():
    root = Path(__file__).parents[2]
    config = load_phase02_config(root / "configs/phase02/inject-grid.toml", root)

    evidence = prove_serial_parallel_equivalence(config)

    assert evidence["passed"] is True
    assert evidence["fixtures_only"] is True
    assert evidence["real_backgrounds_or_campaign_scenarios_used"] is False
    assert (
        evidence["serial_scientific_projection_sha256"]
        == evidence["parallel_scientific_projection_sha256"]
    )


def test_preinjection_freeze_detects_modified_bytes(tmp_path, monkeypatch):
    project_root = Path(__file__).parents[2]
    config = load_phase02_config(project_root / "configs/phase02/inject-grid.toml", project_root)
    root = tmp_path
    head = "1" * 40

    def fake_run(argv, *, cwd, **kwargs):
        return SimpleNamespace(stdout=head + "\n" if argv[-1] == "HEAD" else "")

    monkeypatch.setattr("indoria.phase05.tier_b_campaign.subprocess.run", fake_run)
    config_sha, _ = sha256_file(config.source_path)
    detect_source = project_root / "configs/phase02/detect-link.toml"
    detect_path = root / "configs/phase02/detect-link.toml"
    detect_path.parent.mkdir(parents=True)
    detect_path.write_bytes(detect_source.read_bytes())
    detect_sha, _ = sha256_file(detect_path)
    background_refs = [
        {"background_id": key, "observation_set_sha256": str(index) * 64}
        for index, key in enumerate(BACKGROUND_ORDER, start=1)
    ]
    payload = {
        "schema_name": "phase05_tier_b_preinjection_freeze",
        "schema_version": 1,
        "campaign_id": "phase05-tier-b-balanced-v1",
        "plan": {
            "sha256": "1764fb852b6236a39c011c4ba51ad17f1a1f47d2e02adb429bd1eb2f6ea861fe",
            "commit": "ed37afcd60764e0e21a07fc0d6e3c11ccb7b7fb3",
        },
        "combined_roster": {
            "sha256": "b864a1e5a64c3f5e5e763cebd9b273ec305ab7aef68a8aa603abfc6c712d616f",
            "planning_commit": "f68366279efba946bb4344f944116594f3450218",
        },
        "code": {"commit": head, "dirty": False},
        "configs": {
            "injection_grid": {
                "sha256": config_sha,
                "normalized_sha256": config.normalized_sha256,
            },
            "phase02_detect_link": {
                "sha256": detect_sha,
                "accepted_sha256": ACCEPTED_DETECT_LINK_SHA256,
            },
        },
        "background_selection": {"backgrounds": background_refs},
        "recipe": {
            "scenarios": [
                _scenario_payload(item)
                for item in build_balanced_scenarios(config, background_refs)
            ]
        },
        "resource_limits": {
            "tier_b_wall_seconds": 18 * 60 * 60,
            "workers": 2,
            "aggregate_process_tree_rss_bytes": 4 * 1024**3,
            "all_scenarios_and_controls_precommitted": 66,
            "new_archive_requests": 0,
            "new_archive_bytes": 0,
            "prior_metadata_response_bytes": 1_310_793_113,
            "metadata_budget_bytes": 3 * 1024**3,
        },
    }
    payload["record_sha256"] = canonical_sha256(payload)
    path = root / "freeze.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = _check_freeze(root, path, config)
    assert result["record_sha256"] == payload["record_sha256"]

    payload["campaign_id"] = "altered"
    path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        _check_freeze(root, path, config)
    except TierBCampaignError as error:
        assert "record_hash_invalid" in str(error)
    else:
        raise AssertionError("modified pre-injection freeze was accepted")


def test_evaluator_target_denominator_uses_frozen_tier_population():
    assert (
        _target_scenario_count(
            {"scenario_count": 64, "target_scenario_count": 64, "scenarios": [{}] * 64}
        )
        == 64
    )
    assert _target_scenario_count({"scenario_count": 16, "scenarios": [{}] * 16}) == 512
    try:
        _target_scenario_count({"scenario_count": 64, "target_scenario_count": 64, "scenarios": []})
    except ValueError as error:
        assert "differs from truth rows" in str(error)
    else:
        raise AssertionError("mismatched frozen truth denominator was accepted")


def test_evaluator_keeps_omitted_scalar_gain_optional():
    assert _gain_summary_fields(
        {
            "gain_mode": "omitted",
            "gain_by_exposure": [{"mode": "omitted"}, {"mode": "omitted"}],
        }
    ) == {
        "gain_e_per_unit": None,
        "gain_limitation": None,
        "gain_source": None,
    }
    assert _gain_summary_fields(
        {
            "gain_e_per_unit": 1.25,
            "gain_limitation": None,
            "gain_source": "authoritative fixture",
        }
    ) == {
        "gain_e_per_unit": 1.25,
        "gain_limitation": None,
        "gain_source": "authoritative fixture",
    }


def test_evaluator_uses_tier_b_wall_time_field():
    assert _scenario_wall_seconds({"wall_seconds": 12.5}) == 12.5
    assert _scenario_wall_seconds({"elapsed_seconds": 9.0, "wall_seconds": 12.5}) == 9.0
