"""Run one preregistered Phase 02 covariance validation realization."""

from __future__ import annotations

import argparse
from pathlib import Path

from indoria.experiments.config import load_phase02_config
from indoria.experiments.covariance import (
    validate_centroid_covariance,
    validate_frozen_covariance,
)
from indoria.experiments.provenance import environment_identity, source_identity
from indoria.experiments.schemas import seal_record
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=(20261105, 20261106))
    parser.add_argument("--config", type=Path, default=Path("configs/phase02/detect-link.toml"))
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.workspace.resolve()
    config_path = (root / args.config).resolve()
    config_path.relative_to(root)
    config = load_phase02_config(config_path, root)
    low_snr_inflation = bool(config.values["covariance"]["low_snr_inflation"])
    if low_snr_inflation != (args.seed == 20261106):
        raise SystemExit(
            "seed 20261105 requires the original frozen model; seed 20261106 requires the predeclared fallback"
        )
    output = config.path_values["runs"] / "phase02" / f"covariance-validation-{args.seed}.json"
    if output.exists():
        raise SystemExit(f"refusing to repeat independent validation seed {args.seed}")

    raw = validate_centroid_covariance(
        seed=args.seed,
        repetitions=100,
        size=128,
        covariance_scale=float(config.values["covariance"]["global_scale"]),
        low_snr_inflation=low_snr_inflation,
    )
    scored = validate_frozen_covariance(
        raw,
        scale=float(config.values["covariance"]["global_scale"]),
        low_snr_inflation=low_snr_inflation,
    )
    record = seal_record(
        {
            "schema_name": "phase02_covariance_validation_run",
            "schema_version": 1,
            "status": "success" if scored["passed"] else "failed",
            "plan_id": "phase-02",
            "plan_sha256": config.values["plan"]["sha256"],
            "code_identity": source_identity(root),
            "environment": environment_identity(root),
            "config": {
                "path": config_path.relative_to(root).as_posix(),
                "sha256": config.source_sha256,
                "normalized_sha256": config.normalized_sha256,
                "size_bytes": config_path.stat().st_size,
            },
            "covariance_model": {
                "global_scale": float(config.values["covariance"]["global_scale"]),
                "low_snr_inflation": low_snr_inflation,
                "formula": "g*C0" if not low_snr_inflation else "g*(1+(5/S)^2)*C0 for S>=5",
            },
            "command": f"uv run --locked python -m tools.phase02_covariance_validate --seed {args.seed}",
            "seed": args.seed,
            "repetitions_per_cell": 100,
            "raw_validation": raw,
            "score": scored,
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, record)
    print(
        {
            "path": output.relative_to(root).as_posix(),
            "sha256": sha256_file(output)[0],
            "seed": args.seed,
            "passed": scored["passed"],
            "fallback_authorized": scored["low_snr_fallback_authorized"],
            "failures": scored["failures"],
            "eligible_matches": scored["valid_matches"],
            "attempts": scored["attempts"],
        }
    )


if __name__ == "__main__":
    main()
