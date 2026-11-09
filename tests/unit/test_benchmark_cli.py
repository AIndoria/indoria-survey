import json

import pytest

from indoria.benchmark.sandbox import SandboxError
from indoria.benchmark.truth_client import TruthRequestError
from indoria.cli import benchmark
from indoria.cli.main import _parser, main


def _error_from_main(capsys, argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code, json.loads(capsys.readouterr().err)


def test_benchmark_argument_errors_are_structured(capsys):
    code, error = _error_from_main(capsys, ["benchmark", "run"])
    assert code == 2
    assert error["status"] == "failed"
    assert error["error"] == "configuration_error"


def test_object_aware_curate_accepts_distinct_inventory_output_path():
    args = _parser().parse_args(
        [
            "benchmark",
            "curate",
            "--discovery",
            "runs/discovery.json",
            "--discovery-execution-binding",
            "runs/binding.json",
            "--discovery-execution-attestation",
            "runs/attestation.json",
            "--output",
            "runs/phase03/inventory-endpoint-corrected.json",
        ]
    )
    assert args.output.as_posix() == "runs/phase03/inventory-endpoint-corrected.json"


def test_cadence_first_curate_has_pinned_campaign_config_and_optional_output():
    args = _parser().parse_args(
        [
            "benchmark",
            "cadence-first-curate",
            "--output",
            "runs/phase03/cadence-inventory.json",
        ]
    )
    assert args.config.as_posix() == "configs/phase03/cadence-first.toml"
    assert args.output.as_posix() == "runs/phase03/cadence-inventory.json"


def test_benchmark_score_requires_commitment_attestation(capsys):
    code, error = _error_from_main(
        capsys,
        [
            "benchmark",
            "score",
            "--input-freeze",
            "runs/input.json",
            "--output-freeze",
            "runs/output.json",
            "--truth",
            ".",
        ],
    )
    assert code == 2
    assert error["status"] == "failed"
    assert error["error"] == "configuration_error"


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (TruthRequestError("truth_timeout"), "truth_request_error"),
        (SandboxError("bwrap unavailable"), "sandbox_isolation_failure"),
        (RuntimeError("unexpected"), "phase03_error"),
    ],
)
def test_benchmark_operational_errors_are_structured(monkeypatch, capsys, failure, expected_code):
    monkeypatch.setattr(
        benchmark, "run_benchmark", lambda *args, **kwargs: (_ for _ in ()).throw(failure)
    )
    code, error = _error_from_main(
        capsys,
        [
            "benchmark",
            "curate",
            "--census",
            "runs/census.json",
            "--budget-carryover",
            "runs/carryover.json",
        ],
    )
    assert code == 1
    assert error["status"] == "failed"
    assert error["error"] == expected_code
    assert error["message"]


def test_benchmark_interruption_has_stable_exit_and_json(monkeypatch, capsys):
    monkeypatch.setattr(
        benchmark,
        "run_benchmark",
        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    code, error = _error_from_main(
        capsys,
        [
            "benchmark",
            "curate",
            "--census",
            "runs/census.json",
            "--budget-carryover",
            "runs/carryover.json",
        ],
    )
    assert code == 130
    assert error == {"schema_version": 1, "status": "interrupted", "error": "interrupted"}
