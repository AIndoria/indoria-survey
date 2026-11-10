"""Explicit Phase 04 audit and dataset-freeze commands."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from indoria.phase04.budget import Phase04BudgetLedger, request_identity_sha256
from indoria.phase04.corpus import (
    make_corpus_freeze,
    sha256_file,
    verify_corpus_freeze,
)
from indoria.phase04.diagnostic import build_phase03_attrition_diagnostic
from indoria.phase04.leakage import exposed_sample_ids_from_context, make_split_manifest
from indoria.phase04.native import (
    accepted_phase02_context,
    build_native_roster,
    phase03_exposed_context,
)
from indoria.phase04.sources import (
    ALERT_LISTING_URL,
    ALERT_USER_AGENT,
    MAX_LISTING_BYTES,
    bounded_listing_record,
    fetch_alert_prefix,
    hash_rank_alert_nights,
    inspect_alert_prefix,
    parse_alert_listing,
)
from indoria.provenance.storage import atomic_json


def _workspace_path(root: Path, value: Path) -> Path:
    candidate = value if value.is_absolute() else root / value
    resolved = candidate.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _fetch_listing(*, transport=None) -> tuple[int, dict[str, str], bytes, bool]:
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=0)
    headers = {"User-Agent": ALERT_USER_AGENT}
    with (
        httpx.Client(
            timeout=60.0,
            follow_redirects=False,
            headers=headers,
            limits=limits,
            transport=transport,
        ) as client,
        client.stream(
            "GET",
            ALERT_LISTING_URL,
            headers={"Accept": "text/html", "Accept-Encoding": "identity"},
        ) as response,
    ):
        body = bytearray()
        truncated = False
        for block in response.iter_bytes():
            remaining = MAX_LISTING_BYTES - len(body)
            body.extend(block[:remaining])
            if len(block) > remaining:
                truncated = True
                break
        content_length = response.headers.get("content-length")
        if content_length is not None and int(content_length) > MAX_LISTING_BYTES:
            truncated = True
        return response.status_code, dict(response.headers), bytes(body), truncated


def run_phase04(root: Path, args, *, transport=None) -> dict[str, Any]:
    root = root.resolve()
    if args.phase04_command == "native-products":
        from indoria.phase04.native_campaign import run_native_product_acquisition

        return run_native_product_acquisition(
            root,
            commitment_sha256=args.roster_commitment_sha256,
            planning_commit=args.planning_commit,
            execution_binding_sha256=args.execution_binding_sha256,
            execution_binding_commit=args.execution_binding_commit,
            expected_code_head=args.expected_code_head,
            roster_path=args.roster,
            progress_path=args.progress,
            transport=transport,
        )
    if args.phase04_command == "native-prepare":
        from indoria.phase04.native_campaign import run_native_window_campaign

        return run_native_window_campaign(
            root,
            products_path=args.products,
            output_path=args.output,
            expected_products_sha256=args.expected_products_sha256,
            execution_binding_sha256=args.execution_binding_sha256,
            execution_binding_commit=args.execution_binding_commit,
            expected_code_head=args.expected_code_head,
        )
    if args.phase04_command == "native-truth":
        from indoria.phase04.native_truth import run_native_truth_discovery

        return run_native_truth_discovery(
            root,
            candidate_campaign_path=args.candidate_campaign,
            products_path=args.products,
            output_path=args.output,
            candidate_campaign_sha256=args.candidate_campaign_sha256,
            candidate_freeze_sha256=args.candidate_freeze_sha256,
            candidate_freeze_commit=args.candidate_freeze_commit,
            expected_candidate_code_head=args.expected_candidate_code_head,
            expected_code_head=args.expected_code_head,
            transport=transport,
        )
    if args.phase04_command == "native-candidates":
        from indoria.phase04.native_campaign import run_native_candidate_stream

        return run_native_candidate_stream(
            root,
            preparation_path=args.preparation,
            output_path=args.output,
            expected_preparation_sha256=args.expected_preparation_sha256,
            expected_code_head=args.expected_code_head,
        )
    if args.phase04_command == "native-samples":
        from indoria.phase04.native_dataset import build_native_dataset

        return build_native_dataset(
            root,
            candidate_freeze_path=args.candidate_freeze,
            samples_path=args.samples,
            tensors_path=args.tensors,
            splits_path=args.splits,
            duplicate_edges_path=args.duplicate_edges,
            parents_path=args.parents,
            expected_code_head=args.expected_code_head,
        )
    if args.phase04_command == "diagnose-phase03":
        value = build_phase03_attrition_diagnostic(root)
        path = _workspace_path(root, args.output)
        atomic_json(path, value)
        digest, size = sha256_file(path)
        return {
            "artifact": str(path.relative_to(root)),
            "sha256": digest,
            "size_bytes": size,
            "counts": value["aggregate"],
        }
    if args.phase04_command == "native-roster":
        value = build_native_roster(root, limit=args.limit)
        path = _workspace_path(root, args.output)
        atomic_json(path, value)
        return {
            "artifact": str(path.relative_to(root)),
            "sha256": value["record_sha256"],
            "candidate_count_before_cap": value["candidate_count_before_cap"],
            "selected_count": value["selected_count"],
            "rejections": value["rejection_counts"],
        }
    if args.phase04_command == "alert-listing":
        path = _workspace_path(root, args.output)
        raw_path = _workspace_path(root, args.raw_output)
        budget = Phase04BudgetLedger(_workspace_path(root, args.budget_ledger))
        if path.exists() or raw_path.exists():
            raise ValueError("alert_listing_artifact_exists_preserve_prior_attempt")
        request_id = request_identity_sha256(
            method="GET",
            uri=ALERT_LISTING_URL,
            headers={
                "User-Agent": ALERT_USER_AGENT,
                "Accept": "text/html",
                "Accept-Encoding": "identity",
            },
        )
        attempt_id = budget.reserve_request(
            identity_sha256=request_id,
            request_uri=ALERT_LISTING_URL,
            service="official_ztf_uw_public_alert_archive",
            logical_counter="alert_requests",
            max_response_bytes=MAX_LISTING_BYTES,
            timeout_seconds=60,
        )
        started = time.monotonic()
        try:
            status, headers, body, truncated = _fetch_listing(transport=transport)
        except Exception:
            budget.settle_request(
                attempt_id,
                response_status=None,
                response_bytes=None,
                response_sha256=None,
                elapsed_seconds=time.monotonic() - started,
                retryable=True,
            )
            raise
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(body)
        budget.settle_request(
            attempt_id,
            response_status=status,
            response_bytes=None if truncated else len(body),
            response_sha256=None if truncated else hashlib.sha256(body).hexdigest(),
            elapsed_seconds=time.monotonic() - started,
            retryable=status in {408, 425, 429} or status >= 500,
        )
        if truncated:
            failure = {
                "schema_name": "phase04_alert_listing_failure_evidence",
                "schema_version": 1,
                "source_service": "official_ztf_uw_public_alert_archive",
                "listing_uri": ALERT_LISTING_URL,
                "retrieved_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "http_status": status,
                "response_headers": {key.lower(): value for key, value in sorted(headers.items())},
                "maximum_response_bytes": MAX_LISTING_BYTES,
                "captured_prefix_bytes": len(body),
                "captured_prefix_sha256": hashlib.sha256(body).hexdigest(),
                "raw_body_path": str(raw_path.relative_to(root)),
                "failure_reason": "alert_listing_response_exceeds_cap",
            }
            atomic_json(path, failure)
            raise ValueError("alert_listing_response_exceeds_cap")
        try:
            value = bounded_listing_record(
                status=status,
                headers=headers,
                body=body,
                retrieved_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                request_headers={
                    "User-Agent": ALERT_USER_AGENT,
                    "Accept": "text/html",
                    "Accept-Encoding": "identity",
                },
            )
        except Exception as error:
            value = {
                "schema_name": "phase04_alert_listing_failure_evidence",
                "schema_version": 1,
                "source_service": "official_ztf_uw_public_alert_archive",
                "listing_uri": ALERT_LISTING_URL,
                "retrieved_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "http_status": status,
                "response_headers": {key.lower(): value for key, value in sorted(headers.items())},
                "body_size_bytes": len(body),
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "raw_body_path": str(raw_path.relative_to(root)),
                "failure_reason": str(error),
            }
            atomic_json(path, value)
            raise
        value["raw_body_path"] = str(raw_path.relative_to(root))
        value["raw_body_retention"] = "ignored user-fetched source bytes; do not commit"
        atomic_json(path, value)
        budget.charge_counters({"alert_nights": len(value["entries"])})
        return {
            "artifact": str(path.relative_to(root)),
            "body_sha256": value["body_sha256"],
            "entry_count": len(value["entries"]),
            "selected_nights": len(value["entries"]),
        }
    if args.phase04_command == "alert-prefix":
        listing_path = _workspace_path(root, args.listing)
        listing = _read_json(listing_path)
        if (
            listing.get("schema_name") != "phase04_alert_listing_evidence"
            or listing.get("source_service") != "official_ztf_uw_public_alert_archive"
            or listing.get("listing_uri") != ALERT_LISTING_URL
            or not isinstance(listing.get("entries"), list)
            or len(listing["entries"]) != 12
        ):
            raise ValueError("alert_prefix_requires_frozen_hash_ranked_12_night_listing")
        raw_listing_value = listing.get("raw_body_path")
        if not isinstance(raw_listing_value, str):
            raise ValueError("alert_prefix_listing_raw_body_parent_missing")
        raw_listing_path = _workspace_path(root, Path(raw_listing_value))
        listing_body_sha, listing_body_size = sha256_file(raw_listing_path)
        if listing_body_sha != listing.get("body_sha256") or listing_body_size != listing.get(
            "body_size_bytes"
        ):
            raise ValueError("alert_prefix_listing_raw_body_hash_mismatch")
        recomputed_entries = hash_rank_alert_nights(
            parse_alert_listing(raw_listing_path.read_bytes())
        )
        if recomputed_entries != listing["entries"]:
            raise ValueError("alert_prefix_listing_entry_replay_mismatch")
        if listing.get("entries") != sorted(
            listing["entries"],
            key=lambda row: (row.get("rank_sha256", ""), row.get("identifier", "")),
        ):
            raise ValueError("alert_prefix_listing_order_invalid")
        selected = listing["entries"][0]
        evidence_path = _workspace_path(root, args.output)
        raw_path = _workspace_path(root, args.raw_output)
        budget = Phase04BudgetLedger(_workspace_path(root, args.budget_ledger))
        if evidence_path.exists() or raw_path.exists():
            raise ValueError("alert_prefix_artifact_exists_preserve_prior_attempt")
        headers = {
            "User-Agent": ALERT_USER_AGENT,
            "Range": "bytes=0-1048575",
            "Accept-Encoding": "identity",
        }
        request_id = request_identity_sha256(
            method="GET",
            uri=f"https://ztf.uw.edu/alerts/public/{selected['identifier']}",
            headers=headers,
        )
        attempt_id = budget.reserve_request(
            identity_sha256=request_id,
            request_uri=f"https://ztf.uw.edu/alerts/public/{selected['identifier']}",
            service="official_ztf_uw_public_alert_archive",
            logical_counter="alert_requests",
            max_response_bytes=1024 * 1024,
            timeout_seconds=60,
        )
        started = time.monotonic()
        try:
            evidence, body = fetch_alert_prefix(selected["identifier"], transport=transport)
        except Exception:
            budget.settle_request(
                attempt_id,
                response_status=None,
                response_bytes=None,
                response_sha256=None,
                elapsed_seconds=time.monotonic() - started,
                retryable=True,
            )
            raise
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(body)
        budget.settle_request(
            attempt_id,
            response_status=evidence["http_status"],
            response_bytes=len(body),
            response_sha256=evidence["body_sha256"],
            elapsed_seconds=time.monotonic() - started,
            retryable=evidence["http_status"] in {408, 425, 429} or evidence["http_status"] >= 500,
        )
        evidence["listing_record_path"] = str(listing_path.relative_to(root))
        evidence["listing_record_sha256"] = sha256_file(listing_path)[0]
        evidence["hash_rank"] = selected["rank_sha256"]
        evidence["source_bytes_charged_for_listing_and_prefix"] = listing["body_size_bytes"] + len(
            body
        )
        evidence["container_inspection"] = inspect_alert_prefix(body)
        evidence["raw_prefix_artifact"] = {
            "path": str(raw_path.relative_to(root)),
            "sha256": evidence["body_sha256"],
            "size_bytes": len(body),
            "retention": "ignored user-fetched source bytes; do not commit",
        }
        atomic_json(evidence_path, evidence)
        digest, size = sha256_file(evidence_path)
        if not evidence.get("contract_valid"):
            raise ValueError("alert_prefix_response_preserved_but_range_contract_invalid")
        return {
            "evidence_path": str(evidence_path.relative_to(root)),
            "evidence_sha256": digest,
            "evidence_size_bytes": size,
            "archive_identity": selected["identifier"],
            "http_status": evidence["http_status"],
            "prefix_bytes": len(body),
            "gzip_signature_valid": evidence["gzip_signature_valid"],
            "first_member_found": evidence["container_inspection"]["first_member_found"],
            "avro_ocf_signature_valid": evidence["container_inspection"][
                "avro_ocf_signature_valid"
            ],
        }
    if args.phase04_command == "inspect-alert-prefix":
        evidence_path = _workspace_path(root, args.evidence)
        evidence = _read_json(evidence_path)
        raw_descriptor = evidence.get("raw_prefix_artifact")
        if not isinstance(raw_descriptor, dict):
            raise ValueError("alert_prefix_evidence_lacks_raw_parent")
        raw_path = _workspace_path(root, Path(raw_descriptor["path"]))
        digest, size = sha256_file(raw_path)
        if digest != raw_descriptor.get("sha256") or size != raw_descriptor.get("size_bytes"):
            raise ValueError("alert_prefix_raw_parent_hash_mismatch")
        body = raw_path.read_bytes()
        inspection = {
            "schema_name": "phase04_alert_prefix_inspection",
            "schema_version": 1,
            "source_evidence_path": str(evidence_path.relative_to(root)),
            "source_evidence_sha256": sha256_file(evidence_path)[0],
            "raw_source_sha256": digest,
            "raw_source_size_bytes": size,
            "inspection": inspect_alert_prefix(body),
            "documented_schema_uri": "https://zwickytransientfacility.github.io/ztf-avro-alert/schema.html",
            "archive_documentation_uri": "https://ztf.uw.edu/alerts/public/",
            "official_ztf_access_document_uri": "https://www.ztf.caltech.edu/ztf-alert-stream.html",
        }
        output_path = _workspace_path(root, args.output)
        atomic_json(output_path, inspection)
        output_sha, output_size = sha256_file(output_path)
        return {
            "inspection_path": str(output_path.relative_to(root)),
            "inspection_sha256": output_sha,
            "inspection_size_bytes": output_size,
            "schema_has_cutout_channels": inspection["inspection"].get(
                "schema_has_science_template_difference_cutouts", False
            ),
            "schema_has_stamp_bytes": inspection["inspection"].get(
                "schema_has_gzip_fits_stamp_data", False
            ),
        }
    if args.phase04_command == "freeze-corpus":
        samples_path = _workspace_path(root, args.samples)
        splits_path = _workspace_path(root, args.splits)
        samples = _read_json(samples_path)
        splits = _read_json(splits_path)
        evidence = _read_json(_workspace_path(root, args.parents))
        budget_ledger_path = _workspace_path(root, args.budget_ledger)
        budget_ledger = _read_json(budget_ledger_path)
        freeze = make_corpus_freeze(
            campaign_id="phase04-v1",
            code_sha=args.code_sha,
            plan_sha=args.plan_sha,
            samples=samples,
            splits=splits,
            budget_ledger=budget_ledger,
            evidence_parents=evidence["evidence_parents"],
        )
        path = _workspace_path(root, args.output)
        atomic_json(path, freeze)
        verify_corpus_freeze(freeze, samples, splits)
        return {"artifact": str(path.relative_to(root)), "record_sha256": freeze["record_sha256"]}
    if args.phase04_command == "build-splits":
        samples = _read_json(_workspace_path(root, args.samples))
        if not isinstance(samples, list):
            raise ValueError("split_input_samples_must_be_array")
        exposed_ids = (
            _read_json(_workspace_path(root, args.exposed_ids)) if args.exposed_ids else []
        )
        diagnostic_ids = (
            _read_json(_workspace_path(root, args.diagnostic_ids)) if args.diagnostic_ids else []
        )
        edges = _read_json(_workspace_path(root, args.extra_edges)) if args.extra_edges else []
        if not isinstance(exposed_ids, list) or not isinstance(diagnostic_ids, list):
            raise ValueError("split_exclusion_inputs_must_be_arrays")
        if not isinstance(edges, list):
            raise ValueError("split_extra_edges_must_be_array")
        phase02_context = accepted_phase02_context(root)
        phase03_context = phase03_exposed_context(root)
        automatic_exposed_ids = exposed_sample_ids_from_context(
            samples,
            exposed_nights=(phase02_context["utc_nights"] + phase03_context["exposed_utc_nights"]),
            exposed_fields=(phase02_context["field_ids"] + phase03_context["exposed_field_ids"]),
            exposed_exposures=(
                phase02_context["exposure_ids"] + phase03_context["exposed_exposures"]
            ),
            exposed_windows=phase03_context["exposed_windows"],
            exposed_objects=phase03_context["exposed_objects"],
        )
        automatic_exposed_ids.update(exposed_ids)
        manifest = make_split_manifest(
            samples,
            exposed_sample_ids=automatic_exposed_ids,
            diagnostic_sample_ids=diagnostic_ids,
            extra_edges=[tuple(edge) for edge in edges],
        )
        path = _workspace_path(root, args.output)
        atomic_json(path, manifest)
        return {
            "artifact": str(path.relative_to(root)),
            "record_sha256": manifest["record_sha256"],
            "component_count": manifest["component_count"],
            "sample_count": len(manifest["sample_assignments"]),
            "explicit_exposed_sample_count": len(manifest["explicit_exposed_sample_ids"]),
            "diagnostic_only_sample_count": sum(
                split == "diagnostic_only" for split in manifest["sample_assignments"].values()
            ),
        }
    raise ValueError("unknown_phase04_command")
