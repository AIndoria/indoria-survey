"""Command routing for the isolated Phase 03 truth-blind benchmark."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from indoria.benchmark.config import load_config
from indoria.benchmark.curate import curate_benchmark
from indoria.benchmark.freeze import freeze_campaign_outputs
from indoria.benchmark.runner import run_campaign, run_case
from indoria.benchmark.schemas import canonical_sha256, validate_record, verify_artifact
from indoria.benchmark.score import score_benchmark
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json


def _root_path(root: Path, value: Path) -> Path:
    candidate = value if value.is_absolute() else root / value
    candidate = candidate.resolve()
    candidate.relative_to(root.resolve())
    return candidate


def _read_record(root: Path, path: Path, family: str) -> tuple[Path, dict]:
    record_path = _root_path(root, path)
    record = validate_record(json.loads(record_path.read_text("utf-8")), family)
    return record_path, record


def _require_object_aware_commitment(
    root: Path, freeze_path: Path, freeze: dict, freeze_kind: str
) -> dict:
    """Require the exact private planning commitment before using a frozen parent."""
    if freeze_kind == "object_pool_freeze" or freeze.get("curation_mode") == "object_aware_v1":
        campaign_root = root / "data/derived/phase03-object-aware-v1"
        name = (
            "object-pool-commitment.json"
            if freeze_kind == "object_pool_freeze"
            else "benchmark-freeze-commitment.json"
        )
    elif freeze.get("curation_mode") == "cadence_first_v1":
        campaign_root = root / "data/derived/phase03-cadence-first-v1"
        name = "freeze-b-commitment.json"
    else:
        raise ValueError("frozen benchmark has no supported campaign commitment contract")
    commitment_path = campaign_root / name
    commitment = validate_record(
        json.loads(commitment_path.read_text("utf-8")), "phase03_commitment"
    )
    if (
        commitment["freeze_kind"] != freeze_kind
        or commitment["freeze_sha256"] != sha256_file(freeze_path)[0]
        or commitment["plan_sha256"] != freeze["plan_sha256"]
        or commitment["code_head"] != freeze["code_head"]
        or commitment["repository_private"] is not True
        or commitment["planning_remote_head"] != commitment["planning_commit_sha"]
    ):
        raise ValueError("benchmark freeze lacks its exact verified private planning commitment")
    return commitment


def _export_existing(root: Path, freeze_path: Path, case_id: str, destination: Path) -> dict:
    resolved_freeze_path, freeze = _read_record(root, freeze_path, "benchmark_freeze")
    if freeze.get("curation_mode") in {"object_aware_v1", "cadence_first_v1"}:
        _require_object_aware_commitment(root, resolved_freeze_path, freeze, "benchmark_freeze")
    if not freeze["minimums_met"]:
        raise ValueError("cannot export an incomplete benchmark freeze")
    case = next((x for x in freeze["cases"] if x["case_id"] == case_id), None)
    if case is None:
        raise ValueError("case is absent from the frozen input inventory")
    bundle_path = verify_artifact(root, case["bundle"])
    bundle_record = validate_record(json.loads(bundle_path.read_text("utf-8")), "blind_bundle")
    source_dir = bundle_path.parent
    destination = _root_path(root, destination)
    if destination.exists():
        if any(destination.iterdir()):
            raise ValueError("export destination must be empty")
    else:
        destination.mkdir(parents=True)
    for artifact in bundle_record["inputs"]:
        source = verify_artifact(source_dir, artifact)
        target = destination / artifact["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    copied_observation = destination / bundle_record["observation_set"]
    copied_observation.parent.mkdir(parents=True, exist_ok=True)
    # The observation record is part of the explicit input inventory.
    source_obs = verify_artifact(
        source_dir,
        next(x for x in bundle_record["inputs"] if x["path"] == bundle_record["observation_set"]),
    )
    if not copied_observation.exists():
        shutil.copyfile(source_obs, copied_observation)
    (destination / "runs").mkdir(exist_ok=True)
    for artifact in bundle_record["inputs"]:
        copied = verify_artifact(destination, artifact)
        if copied.stat().st_size != artifact["size_bytes"]:
            raise ValueError("export copy size mismatch")
    bundle_output = destination / "bundle.json"
    atomic_json(bundle_output, bundle_record)
    digest, size = sha256_file(bundle_output)
    return {
        "case_id": case_id,
        "bundle": {
            "path": bundle_output.relative_to(root).as_posix(),
            "sha256": digest,
            "size_bytes": size,
        },
        "input_freeze_sha256": canonical_sha256(freeze),
    }


def run_benchmark(root: Path, args, *, archive_transport=None, truth_transport=None) -> dict:
    root = root.resolve()
    source = root
    python = str(source / ".venv/bin/python")
    if args.benchmark_command == "cadence-first-metadata":
        from indoria.benchmark.cadence_campaign import run_cadence_metadata

        return run_cadence_metadata(root, args.config, transport=archive_transport)
    if args.benchmark_command == "cadence-first-freeze":
        from indoria.benchmark.cadence_binding import freeze_cadence_population

        return freeze_cadence_population(
            root,
            args.config,
            source_commitment_path=args.source_commitment,
        )
    if args.benchmark_command == "cadence-first-curate":
        from indoria.benchmark.cadence_execution import run_cadence_first_curation

        return run_cadence_first_curation(
            root,
            args.config,
            archive_transport=archive_transport,
            truth_transport=truth_transport,
            output_path=_root_path(root, args.output) if args.output is not None else None,
        )
    if args.benchmark_command == "cadence-first-recovery-binding":
        from indoria.benchmark.cadence_archive_recovery import (
            write_archive_recovery_binding,
        )

        return write_archive_recovery_binding(
            root,
            args.config,
            args.output,
        )
    if args.benchmark_command == "cadence-first-recovery-canary":
        from indoria.benchmark.cadence_archive_recovery import (
            run_archive_recovery_canary,
        )

        return run_archive_recovery_canary(
            root,
            args.config,
            binding_path=args.binding,
            planning_commit=args.planning_commit,
            planning_binding_sha256=args.binding_sha256,
            archive_transport=archive_transport,
        )
    if args.benchmark_command == "cadence-first-recovery-continuation-binding":
        from indoria.benchmark.cadence_archive_recovery import (
            write_archive_recovery_continuation_binding,
        )

        return write_archive_recovery_continuation_binding(
            root,
            args.config,
            args.output,
        )
    if args.benchmark_command == "cadence-first-recovery-run":
        from indoria.benchmark.cadence_archive_recovery import run_archive_recovery

        return run_archive_recovery(
            root,
            args.config,
            binding_path=args.binding,
            planning_commit=args.planning_commit,
            planning_binding_sha256=args.binding_sha256,
            archive_transport=archive_transport,
            truth_transport=truth_transport,
        )
    if args.benchmark_command == "cadence-first-distinct-reconcile":
        from indoria.benchmark.cadence_archive_recovery import (
            reconcile_distinct_preparation_inventory,
        )

        return reconcile_distinct_preparation_inventory(
            root,
            args.config,
            parent_inventory_path=args.parent_inventory,
        )
    if args.benchmark_command == "cadence-first-distinct-freeze":
        from indoria.benchmark.cadence_archive_recovery import (
            freeze_reconciled_distinct_preparation_inventory,
        )

        return freeze_reconciled_distinct_preparation_inventory(
            root,
            args.config,
            reconciled_inventory_path=args.reconciled_inventory,
        )
    if args.benchmark_command == "cadence-first-preflight":
        from indoria.benchmark.cadence_first import (
            assert_live_metadata_source_ready,
            load_campaign_config,
            load_exclusions,
            load_roster,
            load_schema_evidence,
        )

        config, config_sha256 = load_campaign_config(root, args.config)
        roster, roster_artifact = load_roster(root)
        exclusions, exclusions_artifact = load_exclusions(root)
        schema, schema_artifact = load_schema_evidence(root)
        assert_live_metadata_source_ready(schema)
        return {
            "campaign_id": config["campaign"]["id"],
            "status": "metadata_schema_ready",
            "ibe_requests": 0,
            "truth_requests": 0,
            "roster": roster_artifact,
            "source_schema": schema_artifact,
            "historical_exclusions": exclusions_artifact,
            "excluded_product_identity_count": len(exclusions),
            "config_sha256": config_sha256,
            "double_transcription_counts": roster["counts"],
            "programid_exposure_requirement": False,
        }
    if args.benchmark_command == "curate":
        config = load_config(_root_path(root, args.config), root)
        if config.curation_mode == "object_aware_v1":
            if args.census is not None or args.budget_carryover is not None or args.offline:
                raise ValueError(
                    "object-aware curation rejects retained-domain and offline fallback options"
                )
            if args.discovery is None:
                raise ValueError(
                    "object-aware curation requires the completed --discovery inventory"
                )
            if (
                args.discovery_execution_binding is None
                or args.discovery_execution_attestation is None
            ):
                raise ValueError(
                    "object-aware curation requires the verified discovery execution binding"
                )
            from indoria.benchmark.curate_object_aware import curate_object_aware

            return curate_object_aware(
                root,
                config,
                _root_path(root, args.discovery),
                discovery_binding_path=_root_path(root, args.discovery_execution_binding),
                discovery_attestation_path=_root_path(root, args.discovery_execution_attestation),
                output_path=_root_path(root, args.output) if args.output is not None else None,
                archive_transport=archive_transport,
                truth_transport=truth_transport,
            )
        if args.census is None or args.budget_carryover is None:
            raise ValueError("retained-domain curation requires --census and --budget-carryover")
        if args.discovery is not None:
            raise ValueError(
                "retained-domain curation cannot consume an object-aware discovery record"
            )
        return curate_benchmark(
            root,
            config,
            args.census,
            budget_carryover_path=_root_path(root, args.budget_carryover),
            offline=args.offline,
            archive_transport=archive_transport,
            truth_transport=truth_transport,
        )
    if args.benchmark_command in {"pool", "object-pool"}:
        config = load_config(_root_path(root, args.config), root)
        from indoria.benchmark.object_pool import run_object_pool

        return run_object_pool(root, config, transport=truth_transport)
    if args.benchmark_command == "discover":
        config = load_config(_root_path(root, args.config), root)
        from indoria.benchmark.discovery import run_object_discovery

        return run_object_discovery(
            root,
            config,
            _root_path(root, args.pool_freeze),
            _root_path(root, args.pool_commitment),
            execution_binding_path=(
                _root_path(root, args.execution_binding) if args.execution_binding else None
            ),
            execution_binding_commitment_path=(
                _root_path(root, args.execution_binding_commitment)
                if args.execution_binding_commitment
                else None
            ),
            most_corpus_path=(_root_path(root, args.most_corpus) if args.most_corpus else None),
            corpus_execution_binding_path=(
                _root_path(root, args.corpus_execution_binding)
                if args.corpus_execution_binding
                else None
            ),
            corpus_execution_attestation_path=(
                _root_path(root, args.corpus_execution_attestation)
                if args.corpus_execution_attestation
                else None
            ),
            ibe_corpus_commitment_path=(
                _root_path(root, args.ibe_corpus_commitment) if args.ibe_corpus_commitment else None
            ),
            ibe_corpus_attestation_path=(
                _root_path(root, args.ibe_corpus_attestation)
                if args.ibe_corpus_attestation
                else None
            ),
            offline_ibe_reparse=args.offline_ibe_reparse,
            output_path=_root_path(root, args.output) if args.output else None,
            transport=truth_transport,
        )
    if args.benchmark_command == "bind-ibe-tranche2":
        from indoria.benchmark.ibe_tranche2 import build_ibe_tranche2_binding

        output = _root_path(root, args.output)
        if output.exists():
            raise ValueError("tranche-two execution binding already exists")
        record = build_ibe_tranche2_binding(root)
        atomic_json(output, record)
        return {
            "binding": {
                "path": output.relative_to(root).as_posix(),
                "sha256": sha256_file(output)[0],
                "size_bytes": output.stat().st_size,
            },
            "authorized_code_head": record["authorized_code_head"],
            "plan_sha256": record["plan_sha256"],
            "queue": record["authorized_ibe_queue"],
        }
    if args.benchmark_command == "attest-ibe-tranche2":
        from indoria.benchmark.ibe_tranche2 import install_ibe_tranche2_attestation

        planning_binding = args.planning_binding
        if not planning_binding.is_absolute():
            planning_binding = root / planning_binding
        return install_ibe_tranche2_attestation(
            root,
            planning_binding,
            binding_commit=args.binding_commit,
        )
    if args.benchmark_command == "discover-ibe-tranche2":
        config = load_config(_root_path(root, args.config), root)
        from indoria.benchmark.ibe_tranche2 import run_ibe_tranche2_discovery

        return run_ibe_tranche2_discovery(
            root,
            config,
            output_path=_root_path(root, args.output),
            transport=truth_transport,
        )
    if args.benchmark_command == "retained-diagnostic":
        from indoria.benchmark.retained_diagnostic import run_retained_domain_diagnostic

        return run_retained_domain_diagnostic(
            root,
            _root_path(root, args.census) if not args.census.is_absolute() else args.census,
            archive_transport=archive_transport,
            truth_transport=truth_transport,
        )
    if args.benchmark_command == "retained-diagnostic-retry":
        from indoria.benchmark.retained_diagnostic import run_skybot_204_retry

        return run_skybot_204_retry(
            root,
            _root_path(root, args.census) if not args.census.is_absolute() else args.census,
            archive_transport=archive_transport,
            truth_transport=truth_transport,
        )
    if args.benchmark_command == "export":
        return _export_existing(root, args.freeze, args.case_id, args.output)
    if args.benchmark_command == "run":
        bundle_path = _root_path(root, args.bundle)
        bundle_record = validate_record(json.loads(bundle_path.read_text("utf-8")), "blind_bundle")
        object_aware_freeze_path = root / "runs/phase03/object-aware-v1/freeze.json"
        if object_aware_freeze_path.is_file():
            object_aware_freeze = validate_record(
                json.loads(object_aware_freeze_path.read_text("utf-8")), "benchmark_freeze"
            )
            if object_aware_freeze.get("curation_mode") == "object_aware_v1" and any(
                item["case_id"] == bundle_record["case_id"] for item in object_aware_freeze["cases"]
            ):
                raise ValueError("object-aware frozen cases must run through committed run-all")
        if bundle_path.is_relative_to(root / "runs/phase03/object-aware-v1/blind-bundles"):
            raise ValueError("object-aware frozen cases must run through committed run-all")
        if bundle_path.name != "bundle.json":
            raise ValueError("--bundle must point to the committed bundle.json record")
        bundle_descriptor = {
            "path": bundle_path.relative_to(root).as_posix(),
            "sha256": sha256_file(bundle_path)[0],
            "size_bytes": bundle_path.stat().st_size,
            "kind": "blind_bundle",
            "media_type": "application/json",
        }
        result_dir = _root_path(root, args.output)
        result = run_case(
            root,
            {"case_id": bundle_record["case_id"], "bundle": bundle_descriptor},
            source=source,
            python=python,
            timeout=args.timeout,
            result_dir=result_dir,
        )
        result_path = root / result["result_path"]
        result_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(result_path, result)
        return result
    if args.benchmark_command == "freeze-outputs":
        identity = source_identity(root)
        if identity["git_dirty"] is not False or identity["git_head"] is None:
            raise ValueError("candidate output freeze requires a clean committed code revision")
        input_path, input_freeze = _read_record(root, args.input_freeze, "benchmark_freeze")
        if input_freeze.get("curation_mode") in {"object_aware_v1", "cadence_first_v1"}:
            _require_object_aware_commitment(root, input_path, input_freeze, "benchmark_freeze")
        return freeze_campaign_outputs(
            root,
            args.input_freeze,
            outputs_dir=args.outputs,
            output_path=args.output,
            code_head=identity["git_head"],
        )
    if args.benchmark_command == "run-all":
        input_path, input_freeze = _read_record(root, args.input_freeze, "benchmark_freeze")
        if input_freeze.get("curation_mode") in {"object_aware_v1", "cadence_first_v1"}:
            _require_object_aware_commitment(root, input_path, input_freeze, "benchmark_freeze")
        identity = source_identity(root)
        if identity["git_dirty"] is not False or identity["git_head"] != input_freeze["code_head"]:
            raise ValueError("runner code differs from the clean frozen engine revision")
        results = run_campaign(
            root,
            input_freeze,
            source=source,
            python=python,
            timeout=args.timeout,
            result_dir=args.output,
        )
        return {"case_count": len(results), "results": results}
    if args.benchmark_command == "score":
        input_path, input_freeze = _read_record(root, args.input_freeze, "benchmark_freeze")
        if input_freeze.get("curation_mode") in {"object_aware_v1", "cadence_first_v1"}:
            _require_object_aware_commitment(root, input_path, input_freeze, "benchmark_freeze")
        output_path, output_freeze = _read_record(
            root, args.output_freeze, "candidate_output_freeze"
        )
        attestation_path, attestation = _read_record(
            root, args.commitment_attestation, "phase03_output_commitment_attestation"
        )
        if args.truth.resolve() != root:
            raise ValueError(
                "--truth must explicitly identify the workspace root containing the private vault"
            )
        score = score_benchmark(
            root,
            input_freeze,
            output_freeze,
            args.truth,
            input_freeze_artifact={
                "path": input_path.relative_to(root).as_posix(),
                "sha256": sha256_file(input_path)[0],
                "size_bytes": input_path.stat().st_size,
                "kind": "benchmark_freeze",
                "media_type": "application/json",
            },
            output_freeze_artifact={
                "path": output_path.relative_to(root).as_posix(),
                "sha256": sha256_file(output_path)[0],
                "size_bytes": output_path.stat().st_size,
                "kind": "candidate_output_freeze",
                "media_type": "application/json",
            },
            output_commitment_attestation=attestation,
            output_commitment_attestation_artifact={
                "path": attestation_path.relative_to(root).as_posix(),
                "sha256": sha256_file(attestation_path)[0],
                "size_bytes": attestation_path.stat().st_size,
                "kind": "phase03_output_commitment_attestation",
                "media_type": "application/json",
            },
        )
        score_path = (
            root / "runs/phase03/scores" / f"{score['record_id'].removeprefix('sha256:')}.json"
        )
        score_path.parent.mkdir(parents=True, exist_ok=True)
        if score_path.exists():
            raise ValueError("score record already exists; scores are immutable")
        atomic_json(score_path, score)
        return {"score": score, "score_path": score_path.relative_to(root).as_posix()}
    if args.benchmark_command == "replay":
        from indoria.benchmark.replay import replay_benchmark

        return replay_benchmark(
            root,
            _root_path(root, args.manifest),
            source=source,
            python=python,
            offline=args.offline,
        )
    raise ValueError("unsupported Phase 03 benchmark command")
