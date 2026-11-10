from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from indoria.archive.http import ArchiveClient
from indoria.archive.irsa import SEARCH, QuerySpec, ScienceExposure, parse_csv, query_params
from indoria.config import load_config
from indoria.errors import ArchiveError, ConfigurationError, FitsError, ReplayError, SelectionError
from indoria.images.fits import inspect
from indoria.provenance.hashing import sha256_file
from indoria.provenance.manifests import (
    artifact_record,
    begin,
    environment_differences,
    finish,
    validate_fixture_manifest,
    verify_artifact,
    verify_manifest,
)
from indoria.provenance.storage import WriterLock, atomic_json


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ConfigurationError(message)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="indoria")
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("configs/phase00.toml"))
    parser.add_argument("--run-id")
    parser.add_argument("--debug", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for command in ("query", "fetch"):
        child = sub.add_parser(command)
        child.add_argument("--offline", action="store_true")
        child.add_argument("--refresh", action="store_true")
    sub.choices["fetch"].add_argument("--query-run", required=True)
    sub.choices["fetch"].add_argument("--row", type=int, default=0)
    inspect_parser = sub.add_parser("inspect")
    inspect_parser.add_argument("--fits", required=True)
    replay_parser = sub.add_parser("replay")
    replay_parser.add_argument("--manifest", required=True)
    motion = sub.add_parser("motion")
    motion_sub = motion.add_subparsers(dest="motion_command", required=True, parser_class=_Parser)
    acquire = motion_sub.add_parser("acquire")
    acquire.add_argument("--config", type=Path, default=Path("configs/phase02/acquire.toml"))
    acquire.add_argument("--offline", action="store_true")
    detect = motion_sub.add_parser("detect-link")
    detect.add_argument("--config", type=Path, default=Path("configs/phase02/detect-link.toml"))
    detect.add_argument("--observations", type=Path, required=True)
    inject = motion_sub.add_parser("inject")
    inject.add_argument("--config", type=Path, default=Path("configs/phase02/inject-grid.toml"))
    inject.add_argument("--observations", type=Path)
    inject.add_argument("--tier", choices=("A", "B"), default="A")
    evaluate = motion_sub.add_parser("evaluate")
    evaluate.add_argument("--truth", type=Path, required=True)
    evaluate.add_argument("--run-manifest", type=Path, required=True)
    motion_replay = motion_sub.add_parser("replay")
    motion_replay.add_argument("--manifest", type=Path, required=True)
    benchmark = sub.add_parser("benchmark")
    benchmark_sub = benchmark.add_subparsers(
        dest="benchmark_command", required=True, parser_class=_Parser
    )
    curate = benchmark_sub.add_parser("curate")
    curate.add_argument("--config", type=Path, default=Path("configs/phase03/benchmark.toml"))
    curate.add_argument("--census", type=Path)
    curate.add_argument("--budget-carryover", type=Path)
    curate.add_argument("--discovery", type=Path)
    curate.add_argument("--discovery-execution-binding", type=Path)
    curate.add_argument("--discovery-execution-attestation", type=Path)
    curate.add_argument("--output", type=Path)
    curate.add_argument("--offline", action="store_true")
    object_pool = benchmark_sub.add_parser("pool", aliases=["object-pool"])
    object_pool.add_argument(
        "--config", type=Path, default=Path("configs/phase03/object-aware.toml")
    )
    discovery = benchmark_sub.add_parser("discover")
    discovery.add_argument("--config", type=Path, default=Path("configs/phase03/object-aware.toml"))
    discovery.add_argument("--pool-freeze", type=Path, required=True)
    discovery.add_argument("--pool-commitment", type=Path, required=True)
    discovery.add_argument("--execution-binding", type=Path)
    discovery.add_argument("--execution-binding-commitment", type=Path)
    discovery.add_argument("--most-corpus", type=Path)
    discovery.add_argument("--corpus-execution-binding", type=Path)
    discovery.add_argument("--corpus-execution-attestation", type=Path)
    discovery.add_argument("--ibe-corpus-commitment", type=Path)
    discovery.add_argument("--ibe-corpus-attestation", type=Path)
    discovery.add_argument("--offline-ibe-reparse", action="store_true")
    discovery.add_argument("--output", type=Path)
    tranche2_binding = benchmark_sub.add_parser("bind-ibe-tranche2")
    tranche2_binding.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase03-object-aware-v1/ibe-tranche2-execution-binding.json"),
    )
    tranche2_attest = benchmark_sub.add_parser("attest-ibe-tranche2")
    tranche2_attest.add_argument("--planning-binding", type=Path, required=True)
    tranche2_attest.add_argument("--binding-commit", required=True)
    tranche2_discovery = benchmark_sub.add_parser("discover-ibe-tranche2")
    tranche2_discovery.add_argument(
        "--config", type=Path, default=Path("configs/phase03/object-aware.toml")
    )
    tranche2_discovery.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/derived/phase03-object-aware-v1/discovery/benchmark-discovery-ibe-tranche2.json"
        ),
    )
    retained_diagnostic = benchmark_sub.add_parser("retained-diagnostic")
    retained_diagnostic.add_argument("--census", type=Path, required=True)
    retained_retry = benchmark_sub.add_parser("retained-diagnostic-retry")
    retained_retry.add_argument("--census", type=Path, required=True)
    cadence_preflight = benchmark_sub.add_parser("cadence-first-preflight")
    cadence_preflight.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_metadata = benchmark_sub.add_parser("cadence-first-metadata")
    cadence_metadata.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_freeze = benchmark_sub.add_parser("cadence-first-freeze")
    cadence_freeze.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_freeze.add_argument(
        "--source-commitment",
        type=Path,
        default=Path("data/derived/phase03-cadence-first-v1/ibe-corpus-commitment.json"),
    )
    cadence_curate = benchmark_sub.add_parser("cadence-first-curate")
    cadence_curate.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_curate.add_argument("--output", type=Path)
    cadence_recovery_binding = benchmark_sub.add_parser("cadence-first-recovery-binding")
    cadence_recovery_binding.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_recovery_binding.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase03-cadence-first-v1/archive-recovery/binding.json"),
    )
    cadence_recovery_canary = benchmark_sub.add_parser("cadence-first-recovery-canary")
    cadence_recovery_canary.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_recovery_canary.add_argument(
        "--binding",
        type=Path,
        default=Path("data/derived/phase03-cadence-first-v1/archive-recovery/binding.json"),
    )
    cadence_recovery_canary.add_argument("--planning-commit", required=True)
    cadence_recovery_canary.add_argument("--binding-sha256", required=True)
    cadence_recovery_continue_binding = benchmark_sub.add_parser(
        "cadence-first-recovery-continuation-binding"
    )
    cadence_recovery_continue_binding.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_recovery_continue_binding.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/derived/phase03-cadence-first-v1/archive-recovery/continuation-binding.json"
        ),
    )
    cadence_recovery_run = benchmark_sub.add_parser("cadence-first-recovery-run")
    cadence_recovery_run.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_recovery_run.add_argument(
        "--binding",
        type=Path,
        default=Path(
            "data/derived/phase03-cadence-first-v1/archive-recovery/continuation-binding.json"
        ),
    )
    cadence_recovery_run.add_argument("--planning-commit", required=True)
    cadence_recovery_run.add_argument("--binding-sha256", required=True)
    cadence_reconcile = benchmark_sub.add_parser("cadence-first-distinct-reconcile")
    cadence_reconcile.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_reconcile.add_argument(
        "--parent-inventory",
        type=Path,
        default=Path(
            "data/derived/phase03-cadence-first-v1/archive-recovery/distinct-preparation/parents/tranche1-cumulative-inventory.json"
        ),
    )
    cadence_distinct_freeze = benchmark_sub.add_parser("cadence-first-distinct-freeze")
    cadence_distinct_freeze.add_argument(
        "--config", type=Path, default=Path("configs/phase03/cadence-first.toml")
    )
    cadence_distinct_freeze.add_argument(
        "--reconciled-inventory",
        type=Path,
        default=Path(
            "data/derived/phase03-cadence-first-v1/archive-recovery/distinct-preparation/reconciled-inventory.json"
        ),
    )
    export = benchmark_sub.add_parser("export")
    export.add_argument("--freeze", type=Path, required=True)
    export.add_argument("--case-id", required=True)
    export.add_argument("--output", type=Path, required=True)
    run = benchmark_sub.add_parser("run")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--timeout", type=int, default=900)
    run_all = benchmark_sub.add_parser("run-all")
    run_all.add_argument("--input-freeze", type=Path, required=True)
    run_all.add_argument("--output", type=Path, required=True)
    run_all.add_argument("--timeout", type=int, default=900)
    freeze = benchmark_sub.add_parser("freeze-outputs")
    freeze.add_argument("--input-freeze", type=Path, required=True)
    freeze.add_argument("--outputs", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    score = benchmark_sub.add_parser("score")
    score.add_argument("--input-freeze", type=Path, required=True)
    score.add_argument("--output-freeze", type=Path, required=True)
    score.add_argument("--commitment-attestation", type=Path, required=True)
    score.add_argument("--truth", type=Path, required=True)
    benchmark_replay = benchmark_sub.add_parser("replay")
    benchmark_replay.add_argument("--manifest", type=Path, required=True)
    benchmark_replay.add_argument("--offline", action="store_true")
    phase04 = sub.add_parser("phase04")
    phase04_sub = phase04.add_subparsers(
        dest="phase04_command", required=True, parser_class=_Parser
    )
    phase04_diag = phase04_sub.add_parser("diagnose-phase03")
    phase04_diag.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase04/phase03-attrition-diagnostic.json"),
    )
    phase04_roster = phase04_sub.add_parser("native-roster")
    phase04_roster.add_argument("--limit", type=int, default=32)
    phase04_roster.add_argument(
        "--output", type=Path, default=Path("data/derived/phase04/native-roster.json")
    )
    phase04_native_products = phase04_sub.add_parser("native-products")
    phase04_native_products.add_argument(
        "--roster", type=Path, default=Path("data/derived/phase04/native-roster.json")
    )
    phase04_native_products.add_argument(
        "--progress",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/product-acquisition.json"),
    )
    phase04_native_products.add_argument("--roster-commitment-sha256", required=True)
    phase04_native_products.add_argument("--planning-commit", required=True)
    phase04_native_products.add_argument("--execution-binding-sha256", required=True)
    phase04_native_products.add_argument("--execution-binding-commit", required=True)
    phase04_native_products.add_argument("--expected-code-head", required=True)
    phase04_native_prepare = phase04_sub.add_parser("native-prepare")
    phase04_native_prepare.add_argument(
        "--products",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/product-acquisition.json"),
    )
    phase04_native_prepare.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/native-window-campaign.json"),
    )
    phase04_native_prepare.add_argument("--expected-products-sha256", required=True)
    phase04_native_prepare.add_argument("--execution-binding-sha256", required=True)
    phase04_native_prepare.add_argument("--execution-binding-commit", required=True)
    phase04_native_prepare.add_argument("--expected-code-head", required=True)
    phase04_native_truth = phase04_sub.add_parser("native-truth")
    phase04_native_truth.add_argument(
        "--candidate-campaign",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/native-window-campaign.json"),
    )
    phase04_native_truth.add_argument(
        "--products",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/product-acquisition.json"),
    )
    phase04_native_truth.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/truth-discovery.json"),
    )
    phase04_native_truth.add_argument("--candidate-campaign-sha256", required=True)
    phase04_native_truth.add_argument("--candidate-freeze-sha256", required=True)
    phase04_native_truth.add_argument("--candidate-freeze-commit", required=True)
    phase04_native_truth.add_argument("--expected-candidate-code-head", required=True)
    phase04_native_truth.add_argument("--expected-code-head", required=True)
    phase04_native_candidates = phase04_sub.add_parser("native-candidates")
    phase04_native_candidates.add_argument(
        "--preparation",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/prepared-windows.json"),
    )
    phase04_native_candidates.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase04/native-campaign/candidate-streams.json"),
    )
    phase04_native_candidates.add_argument("--expected-preparation-sha256", required=True)
    phase04_native_candidates.add_argument("--expected-code-head", required=True)
    phase04_native_samples = phase04_sub.add_parser("native-samples")
    phase04_native_samples.add_argument("--candidate-freeze", type=Path, required=True)
    phase04_native_samples.add_argument(
        "--samples",
        type=Path,
        default=Path("data/derived/phase04/vault/native-samples-corrected-1.json"),
    )
    phase04_native_samples.add_argument(
        "--tensors",
        type=Path,
        default=Path("data/derived/phase04/vault/native-cutouts-corrected-1.npz"),
    )
    phase04_native_samples.add_argument(
        "--splits",
        type=Path,
        default=Path("data/derived/phase04/vault/native-splits-corrected-1.json"),
    )
    phase04_native_samples.add_argument(
        "--duplicate-edges",
        type=Path,
        default=Path("data/derived/phase04/vault/native-duplicate-edges-corrected-1.json"),
    )
    phase04_native_samples.add_argument(
        "--parents",
        type=Path,
        default=Path("data/derived/phase04/vault/native-corpus-parents-corrected-1.json"),
    )
    phase04_native_samples.add_argument("--expected-code-head", required=True)
    phase04_alerts = phase04_sub.add_parser("alert-listing")
    phase04_alerts.add_argument(
        "--output", type=Path, default=Path("data/derived/phase04/alert-listing.json")
    )
    phase04_alerts.add_argument(
        "--raw-output",
        type=Path,
        default=Path("data/raw/phase04/alert-listing.html"),
    )
    phase04_alerts.add_argument(
        "--budget-ledger",
        type=Path,
        default=Path("data/derived/phase04/budget-ledger.json"),
    )
    phase04_alert_prefix = phase04_sub.add_parser("alert-prefix")
    phase04_alert_prefix.add_argument(
        "--listing", type=Path, default=Path("data/derived/phase04/alert-listing.json")
    )
    phase04_alert_prefix.add_argument(
        "--output", type=Path, default=Path("data/derived/phase04/alert-prefix-evidence.json")
    )
    phase04_alert_prefix.add_argument(
        "--raw-output",
        type=Path,
        default=Path("data/raw/phase04/alert-prefix/selected-night.prefix"),
    )
    phase04_alert_prefix.add_argument(
        "--budget-ledger",
        type=Path,
        default=Path("data/derived/phase04/budget-ledger.json"),
    )
    phase04_inspect_prefix = phase04_sub.add_parser("inspect-alert-prefix")
    phase04_inspect_prefix.add_argument(
        "--evidence",
        type=Path,
        default=Path("data/derived/phase04/alert-prefix-evidence.json"),
    )
    phase04_inspect_prefix.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/phase04/alert-prefix-inspection.json"),
    )
    phase04_build_splits = phase04_sub.add_parser("build-splits")
    phase04_build_splits.add_argument("--samples", type=Path, required=True)
    phase04_build_splits.add_argument("--exposed-ids", type=Path)
    phase04_build_splits.add_argument("--diagnostic-ids", type=Path)
    phase04_build_splits.add_argument("--extra-edges", type=Path)
    phase04_build_splits.add_argument(
        "--output", type=Path, default=Path("data/derived/phase04/split-manifest.json")
    )
    phase04_freeze = phase04_sub.add_parser("freeze-corpus")
    phase04_freeze.add_argument("--samples", type=Path, required=True)
    phase04_freeze.add_argument("--splits", type=Path, required=True)
    phase04_freeze.add_argument("--parents", type=Path, required=True)
    phase04_freeze.add_argument("--code-sha", required=True)
    phase04_freeze.add_argument("--plan-sha", required=True)
    phase04_freeze.add_argument(
        "--budget-ledger",
        type=Path,
        default=Path("data/derived/phase04/budget-ledger.json"),
    )
    phase04_freeze.add_argument(
        "--output", type=Path, default=Path("data/derived/phase04/corpus-freeze.json")
    )
    return parser


def _artifact_equal(left: dict, right: dict) -> bool:
    return left == right


def _run_query(root: Path, run: Path, config, args, transport) -> tuple[dict, dict]:
    query = config.query
    spec = QuerySpec(
        float(query["ra_deg"]),
        float(query["dec_deg"]),
        datetime.fromisoformat(query["start_utc"]),
        datetime.fromisoformat(query["end_utc"]),
        *[query.get(key) for key in ("field", "ccdid", "qid", "filtercode", "filefracday")],
    )
    params = query_params(spec)
    client = ArchiveClient(
        root,
        config.raw,
        config.cache,
        user_agent=config.network["user_agent"],
        attempts=config.network["attempts"],
        interval=config.network["interval_seconds"],
        timeout=config.network["query_timeout_seconds"],
        max_bytes=config.network["max_query_bytes"],
        metadata_ttl=config.network["metadata_ttl_seconds"],
        transport=transport,
    )
    path, _digest, _size = asyncio.run(
        client.get(SEARCH, params, offline=args.offline, refresh=args.refresh)
    )
    try:
        rows = parse_csv(path.read_bytes())
    except (OSError, UnicodeError, ValueError) as error:
        raise ArchiveError("invalid_metadata_schema") from error
    metadata_artifact = artifact_record(
        path,
        root,
        kind="metadata_csv",
        media_type="text/csv",
        source_service="irsa_ztf",
        request_url=SEARCH,
        request_params=params,
        retrieved_at_utc=client.last_evidence["retrieved_at_utc"],
        request_evidence=client.last_evidence,
    )
    manifest = {"inputs": [metadata_artifact]}
    result = {
        "rows": [row.row for row in rows],
        "metadata_artifact": metadata_artifact,
        "count": len(rows),
    }
    atomic_json(run / "query.json", result)
    return result, manifest


def _run_fetch(root: Path, run: Path, config, args, transport) -> tuple[dict, dict]:
    parent = (root / args.query_run).resolve()
    try:
        parent.relative_to(root)
        parent_manifest_path = parent / "manifest.json"
        parent_manifest = verify_manifest(parent_manifest_path, root)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SelectionError("invalid_query_run") from error
    if parent_manifest["command"] != "query":
        raise SelectionError("parent_run_is_not_query")
    query_path = parent / "query.json"
    try:
        query = json.loads(query_path.read_text())
        metadata_artifact = query["metadata_artifact"]
        rows = query["rows"]
        metadata_path = verify_artifact(metadata_artifact, root)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise SelectionError("query_run_missing_valid_metadata") from error
    if (
        len(parent_manifest["inputs"]) != 1
        or not _artifact_equal(parent_manifest["inputs"][0], metadata_artifact)
        or not isinstance(rows, list)
    ):
        raise SelectionError("query_artifact_link_mismatch")
    try:
        parsed_rows = [exposure.row for exposure in parse_csv(metadata_path.read_bytes())]
        if parsed_rows != rows:
            raise ValueError("query rows do not match selected metadata CSV")
    except (OSError, ValueError) as error:
        raise SelectionError("query_metadata_schema_mismatch") from error
    if type(args.row) is not int or not 0 <= args.row < len(rows):
        raise SelectionError("selected_row_out_of_range")
    row = rows[args.row]
    try:
        exposure = ScienceExposure(row)
        product_url = exposure.product_url
    except (KeyError, TypeError, ValueError) as error:
        raise SelectionError("invalid_selected_exposure") from error
    client = ArchiveClient(
        root,
        config.raw,
        config.cache,
        user_agent=config.network["user_agent"],
        attempts=config.network["attempts"],
        interval=config.network["interval_seconds"],
        timeout=config.network["product_timeout_seconds"],
        max_bytes=config.network["max_product_bytes"],
        transport=transport,
    )
    product_path, _, _ = asyncio.run(
        client.get(
            product_url,
            offline=args.offline,
            refresh=args.refresh,
            media_type="application/fits",
            kind="science_full",
        )
    )
    product_artifact = artifact_record(
        product_path,
        root,
        kind="science_full",
        media_type="application/fits",
        source_service="irsa_ztf",
        request_url=product_url,
        request_params=None,
        retrieved_at_utc=client.last_evidence["retrieved_at_utc"],
        request_evidence=client.last_evidence,
        selected_row=row,
        parent_ids=[metadata_artifact["artifact_id"]],
    )
    try:
        inspection = inspect(product_path, row)
    except (OSError, ValueError) as error:
        raise FitsError("invalid_science_fits") from error
    parent_reference = {
        "path": parent.relative_to(root).as_posix(),
        "manifest_sha256": sha256_file(parent_manifest_path)[0],
    }
    result = {
        "product_artifact": product_artifact,
        "metadata_artifact": metadata_artifact,
        "metadata_row": row,
        "selected_row_index": args.row,
        "query_manifest_sha256": parent_reference["manifest_sha256"],
        "inspection": inspection,
    }
    atomic_json(run / "inspection.json", result)
    return result, {"inputs": [metadata_artifact, product_artifact], "parents": [parent_reference]}


def _verify_fetch_chain(manifest: dict, manifest_path: Path, root: Path) -> tuple[dict, Path]:
    if manifest["command"] != "fetch" or len(manifest["parents"]) != 1:
        raise ReplayError("replay_requires_fetch_manifest")
    run = manifest_path.parent
    try:
        record = json.loads((run / "inspection.json").read_text())
        metadata = record["metadata_artifact"]
        product = record["product_artifact"]
        row = record["metadata_row"]
        index = record["selected_row_index"]
        if type(index) is not int or index < 0:
            raise ValueError("invalid selected row index")
        if len(manifest["inputs"]) != 2 or not _artifact_equal(manifest["inputs"][0], metadata):
            raise ValueError("fetch metadata linkage mismatch")
        if not _artifact_equal(manifest["inputs"][1], product):
            raise ValueError("fetch product linkage mismatch")
        if product["kind"] != "science_full" or metadata["kind"] != "metadata_csv":
            raise ValueError("fetch artifact kinds mismatch")
        if product["parent_artifact_ids"] != [metadata["artifact_id"]]:
            raise ValueError("product parent artifact link mismatch")
        if product["selected_row_identity"] != {
            key: str(row[key])
            for key in ("pid", "filefracday", "field", "ccdid", "qid", "filtercode")
        }:
            raise ValueError("product selected row identity mismatch")
        query_run = (root / manifest["parents"][0]["path"]).resolve()
        query_run.relative_to(root.resolve())
        query_manifest_path = query_run / "manifest.json"
        if sha256_file(query_manifest_path)[0] != manifest["parents"][0]["manifest_sha256"]:
            raise ValueError("query parent manifest digest mismatch")
        query_manifest = verify_manifest(query_manifest_path, root)
        if query_manifest["command"] != "query" or query_manifest["inputs"] != [metadata]:
            raise ValueError("query metadata artifact linkage mismatch")
        query_record = json.loads((query_run / "query.json").read_text())
        if query_record["metadata_artifact"] != metadata:
            raise ValueError("query output metadata artifact mismatch")
        query_config = json.loads((query_run / "config.json").read_text())["normalized_config"][
            "query"
        ]
        query_spec = QuerySpec(
            float(query_config["ra_deg"]),
            float(query_config["dec_deg"]),
            datetime.fromisoformat(query_config["start_utc"]),
            datetime.fromisoformat(query_config["end_utc"]),
            *[
                query_config.get(key)
                for key in ("field", "ccdid", "qid", "filtercode", "filefracday")
            ],
        )
        if metadata["request_url"] != SEARCH or metadata["request_params"] != query_params(
            query_spec
        ):
            raise ValueError("query request differs from recorded configuration")
        query_rows = query_record["rows"]
        if index >= len(query_rows) or query_rows[index] != row:
            raise ValueError("selected row is not in linked query response")
        metadata_path = verify_artifact(metadata, root)
        parsed_rows = [exposure.row for exposure in parse_csv(metadata_path.read_bytes())]
        if parsed_rows != query_rows:
            raise ValueError("linked metadata CSV differs from query rows")
        product_path = verify_artifact(product, root)
        if product["request_url"] != ScienceExposure(row).product_url:
            raise ValueError("product request URL differs from selected exposure")
        if record.get("query_manifest_sha256") != manifest["parents"][0]["manifest_sha256"]:
            raise ValueError("query manifest digest differs in inspection record")
        if record.get("inspection") != inspect(product_path, row):
            raise ValueError("recorded FITS inspection differs from current inspection")
        return record, product_path
    except ReplayError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ReplayError("fetch_provenance_chain_invalid") from error


def _replay(root: Path, manifest_path: Path) -> dict:
    try:
        manifest_path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise ReplayError("manifest_outside_workspace") from error
    try:
        data = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ReplayError("manifest_unreadable") from error
    if isinstance(data, dict) and data.get("manifest_type") == "fixture":
        try:
            fixture = validate_fixture_manifest(data)
            base = manifest_path.parent.resolve()
            base.relative_to(root.resolve())
            for filename, info in fixture["files"].items():
                path = (base / filename).resolve()
                path.relative_to(root.resolve())
                if sha256_file(path) != (info["sha256"], info["size_bytes"]):
                    raise ValueError("fixture file integrity failure")
            inspection = inspect(base / "science-32.fits", fixture["metadata_row"])
            return {"fixture": fixture["fixture"], "inspection": inspection}
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ReplayError("fixture_manifest_invalid") from error
    try:
        manifest = verify_manifest(manifest_path, root)
        record, product_path = _verify_fetch_chain(manifest, manifest_path, root)
        environment = json.loads((manifest_path.parent / "environment.json").read_text())
        return {
            "inspection": inspect(product_path, record["metadata_row"]),
            "environment_differences": environment_differences(environment),
        }
    except ReplayError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ReplayError("run_manifest_invalid") from error


def main(argv: list[str] | None = None, *, transport=None) -> None:
    try:
        args = _parser().parse_args(argv)
    except ConfigurationError as error:
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "failed",
                    "error": error.code,
                    "message": str(error),
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(error.exit_code)
    root = args.workspace.resolve()
    if args.command == "motion":
        try:
            from indoria.cli.motion import run_motion

            result = run_motion(root, args, transport=transport)
            print(
                json.dumps(
                    {"schema_version": 1, "status": "success", "result": result},
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return
        except KeyboardInterrupt:
            print(
                json.dumps({"schema_version": 1, "status": "interrupted", "error": "interrupted"}),
                file=sys.stderr,
            )
            raise SystemExit(130)
        except Exception as error:  # noqa: BLE001 - stable motion CLI error boundary.
            code = getattr(error, "code", "internal_error")
            exit_code = getattr(error, "exit_code", 1)
            print(
                json.dumps(
                    {"schema_version": 1, "status": "failed", "error": code, "message": str(error)},
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            raise SystemExit(exit_code)
    if args.command == "benchmark":
        try:
            from indoria.cli.benchmark import run_benchmark

            result = run_benchmark(root, args, archive_transport=transport)
            print(
                json.dumps(
                    {"schema_version": 1, "status": "success", "result": result},
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return
        except KeyboardInterrupt:
            print(
                json.dumps({"schema_version": 1, "status": "interrupted", "error": "interrupted"}),
                file=sys.stderr,
            )
            raise SystemExit(130)
        except Exception as error:  # noqa: BLE001 - stable benchmark CLI error boundary.
            from indoria.benchmark.sandbox import SandboxError
            from indoria.benchmark.truth_client import TruthRequestError

            code = getattr(error, "code", None)
            if code is None:
                code = (
                    "truth_request_error"
                    if isinstance(error, TruthRequestError)
                    else "sandbox_isolation_failure"
                    if isinstance(error, SandboxError)
                    else "phase03_error"
                )
            print(
                json.dumps(
                    {"schema_version": 1, "status": "failed", "error": code, "message": str(error)},
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            raise SystemExit(getattr(error, "exit_code", 1))
    if args.command == "phase04":
        try:
            from indoria.cli.phase04 import run_phase04

            result = run_phase04(root, args, transport=transport)
            print(
                json.dumps(
                    {"schema_version": 1, "status": "success", "result": result},
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            return
        except KeyboardInterrupt:
            print(
                json.dumps({"schema_version": 1, "status": "interrupted", "error": "interrupted"}),
                file=sys.stderr,
            )
            raise SystemExit(130)
        except Exception as error:  # noqa: BLE001 - stable Phase 04 CLI error boundary.
            print(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "failed",
                        "error": getattr(error, "code", "phase04_error"),
                        "message": str(error),
                    },
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            raise SystemExit(getattr(error, "exit_code", 1))
    try:
        config_path = (root / args.config).resolve()
        config_path.relative_to(root)
        config = load_config(config_path, root)
    except (OSError, ValueError) as error:
        detail = ConfigurationError("invalid configuration")
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "failed",
                    "error": detail.code,
                    "message": str(error),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        raise SystemExit(detail.exit_code)
    run_id = (
        args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        error = ConfigurationError("invalid run id")
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "failed",
                    "error": error.code,
                    "message": str(error),
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(error.exit_code)
    run = (config.runs / run_id).resolve()
    try:
        run.relative_to(root)
    except ValueError:
        error = ConfigurationError("run path escapes workspace")
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "failed",
                    "error": error.code,
                    "message": str(error),
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(error.exit_code)
    try:
        with WriterLock(root):
            manifest = begin(
                root,
                run,
                config,
                args.command,
                vars(args) | {"workspace": ".", "config": args.config.as_posix()},
            )
            try:
                if args.command == "query":
                    result, additions = _run_query(root, run, config, args, transport)
                elif args.command == "fetch":
                    result, additions = _run_fetch(root, run, config, args, transport)
                elif args.command == "inspect":
                    fits_path = (root / args.fits).resolve()
                    fits_path.relative_to(root)
                    try:
                        details = inspect(fits_path)
                    except (OSError, ValueError) as error:
                        raise FitsError("invalid_fits") from error
                    result = {"sha256": sha256_file(fits_path)[0], "inspection": details}
                    additions = {"inputs": [], "parents": []}
                    atomic_json(run / "inspection.json", result)
                else:
                    manifest_path = (root / args.manifest).resolve()
                    result = _replay(root, manifest_path)
                    additions = {"inputs": [], "parents": []}
                    atomic_json(run / "inspection.json", result)
                manifest.update(additions)
                finish(run, manifest, "success")
                print(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "status": "success",
                            "run_path": run.relative_to(root).as_posix(),
                            "result": result,
                        },
                        sort_keys=True,
                    )
                )
            except BaseException as error:
                try:
                    atomic_json(
                        run / "failure.json", {"error": type(error).__name__, "message": str(error)}
                    )
                    finish(
                        run,
                        manifest,
                        "failed",
                        error_code=getattr(error, "code", type(error).__name__),
                    )
                except OSError:
                    pass
                raise
    except KeyboardInterrupt:
        print(
            json.dumps({"schema_version": 1, "status": "interrupted", "error": "interrupted"}),
            file=sys.stderr,
        )
        raise SystemExit(130)
    except Exception as error:  # noqa: BLE001 - CLI boundary maps unexpected failures to JSON.
        code = getattr(error, "code", "internal_error")
        exit_code = getattr(error, "exit_code", 1)
        print(
            json.dumps(
                {"schema_version": 1, "status": "failed", "error": code, "message": str(error)},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        raise SystemExit(exit_code)
