"""Canonical Phase 04 corpus records, label evidence, budgets, and freezes."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABELS = frozenset({"real_mover", "real_stationary_other", "bogus_artifact", "ambiguous"})
MODEL_OR_OUTCOME_SOURCES = frozenset(
    {
        "model",
        "braai",
        "deepstreaks",
        "broker",
        "linker",
        "link",
        "tracklet",
        "recovery",
        "recovered",
        "prune",
        "classifier",
        "classify",
        "score",
        "drb",
        "rb",
        "realbogus",
        "real_bogus",
    }
)


class CorpusError(ValueError):
    """A Phase 04 corpus record is malformed or violates its evidence contract."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_label_evidence(label: str, evidence: Mapping[str, Any]) -> None:
    """Validate only the independent evidence routes authorized by Phase 04."""
    if label not in LABELS:
        raise CorpusError("label_not_in_phase04_vocabulary")
    route = evidence.get("route")
    sources = evidence.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
        raise CorpusError("label_sources_invalid")
    source_tokens = [
        {token for token in re.split(r"[^a-z0-9]+", source.strip().lower()) if token}
        for source in sources
    ]
    if any(MODEL_OR_OUTCOME_SOURCES.intersection(tokens) for tokens in source_tokens):
        raise CorpusError("model_or_outcome_cannot_be_label_truth")
    if label == "ambiguous":
        if route == "independent_authority_unresolved":
            if not _nonempty(evidence.get("reason")):
                raise CorpusError("unresolved_label_requires_reason")
            if not sources or not all(_nonempty(item) for item in sources):
                raise CorpusError("unresolved_label_requires_source_identity")
            digest = evidence.get("evidence_sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise CorpusError("unresolved_label_requires_evidence_hash")
            return
        if route != "dual_human_review":
            raise CorpusError("ambiguous_label_requires_documented_route")
    if route == "independent_authority":
        if not sources or not all(_nonempty(item) for item in sources):
            raise CorpusError("independent_label_requires_source_identity")
        digest = evidence.get("evidence_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise CorpusError("independent_label_requires_evidence_hash")
        if label == "bogus_artifact":
            raise CorpusError("authoritative_absence_does_not_establish_bogus")
        return
    if route != "dual_human_review":
        raise CorpusError("label_requires_independent_route")
    reviewers = evidence.get("reviewers")
    if not isinstance(reviewers, list) or len(reviewers) != 2:
        raise CorpusError("human_label_requires_two_reviewers")
    if any(not _nonempty(item) for item in reviewers) or reviewers[0] == reviewers[1]:
        raise CorpusError("human_reviewers_must_be_distinct")
    if evidence.get("reviewers_blind_to_model_scores") is not True:
        raise CorpusError("human_reviewers_must_be_blind_to_model_scores")
    if evidence.get("reviewers_blind_to_split") is not True:
        raise CorpusError("human_reviewers_must_be_blind_to_split")
    reviewer_labels = evidence.get("reviewer_labels")
    if (
        not isinstance(reviewer_labels, list)
        or len(reviewer_labels) != 2
        or any(item not in LABELS for item in reviewer_labels)
    ):
        raise CorpusError("human_label_requires_two_recorded_independent_labels")
    agreement = evidence.get("agreement")
    if agreement == "agree":
        if reviewer_labels[0] != reviewer_labels[1] or reviewer_labels[0] != label:
            raise CorpusError("human_agreement_does_not_match_final_label")
    elif agreement == "independently_adjudicated":
        adjudicator = evidence.get("adjudicator")
        if (
            not _nonempty(adjudicator)
            or adjudicator in reviewers
            or evidence.get("adjudicated_label") != label
        ):
            raise CorpusError("human_adjudication_record_invalid")
    elif agreement == "disagreement_retained_ambiguous":
        if label != "ambiguous" or reviewer_labels[0] == reviewer_labels[1]:
            raise CorpusError("only_disagreement_may_be_retained_as_ambiguous")
    else:
        raise CorpusError("human_disagreement_must_be_adjudicated_or_ambiguous")
    digest = evidence.get("evidence_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise CorpusError("human_label_requires_evidence_hash")


def validate_sample(sample: Mapping[str, Any]) -> None:
    required = {
        "sample_id",
        "domain",
        "source_uri",
        "source_sha256",
        "label",
        "label_evidence",
        "group_keys",
        "exposed_status",
    }
    if not required.issubset(sample):
        raise CorpusError("sample_missing_required_fields")
    if not _nonempty(sample["sample_id"]) or not _nonempty(sample["source_uri"]):
        raise CorpusError("sample_identity_invalid")
    if sample["domain"] not in {"alert", "native"}:
        raise CorpusError("sample_domain_invalid")
    if not isinstance(sample["source_sha256"], str) or len(sample["source_sha256"]) != 64:
        raise CorpusError("sample_source_digest_invalid")
    if any(char not in "0123456789abcdef" for char in sample["source_sha256"]):
        raise CorpusError("sample_source_digest_invalid")
    if not isinstance(sample["group_keys"], Mapping):
        raise CorpusError("sample_group_keys_invalid")
    group_keys = sample["group_keys"]
    if not group_keys.get("observing_night") or not group_keys.get("field_id"):
        raise CorpusError("sample_requires_night_and_field_leakage_keys")
    if not group_keys.get("exposure_ids") and not group_keys.get("window_id"):
        raise CorpusError("sample_requires_exposure_or_window_leakage_key")
    if sample["label"] == "real_mover" and not group_keys.get("known_object_id"):
        raise CorpusError("real_mover_requires_known_object_leakage_key")
    if type(sample["exposed_status"]) is not bool:
        raise CorpusError("sample_exposed_status_invalid")
    validate_label_evidence(sample["label"], sample["label_evidence"])


@dataclass(frozen=True)
class BudgetCaps:
    alert_nights: int = 12
    alert_requests: int = 48
    alert_packets: int = 100_000
    alert_cutouts: int = 12_000
    native_cutouts: int = 12_000
    decoded_native_stamps: int = 30_000
    native_windows: int = 32
    native_pairs: int = 192
    native_product_identities: int = 384
    skybot_requests: int = 32
    horizons_requests: int = 64
    source_bytes: int = 30 * 1024**3
    disk_bytes: int = 60 * 1024**3
    active_seconds: int = 12 * 60 * 60
    automated_wall_seconds: int = 24 * 60 * 60
    training_seconds: int = 12 * 60 * 60
    process_tree_ram_bytes: int = 8 * 1024**3
    gpu_vram_bytes: int = 8 * 1024**3
    cpu_workers: int = 8
    training_runs: int = 9
    checkpoints: int = 9
    double_reviewed_stamps: int = 6_000
    annotation_person_seconds: int = 24 * 60 * 60


def validate_budget_ledger(ledger: Mapping[str, Any], caps: BudgetCaps | None = None) -> None:
    """Ensure cumulative counters are nonnegative and within fixed campaign caps."""
    caps = caps or BudgetCaps()
    if "schema_name" in ledger:
        if (
            ledger.get("schema_name") != "phase04_campaign_budget_ledger"
            or ledger.get("campaign_id") != "phase04-v1"
            or not isinstance(ledger.get("counters"), Mapping)
        ):
            raise CorpusError("budget_ledger_schema_invalid")
        counters = ledger["counters"]
    else:
        counters = ledger
    limits = {
        "alert_nights": caps.alert_nights,
        "alert_requests": caps.alert_requests,
        "alert_packets": caps.alert_packets,
        "alert_cutouts": caps.alert_cutouts,
        "native_cutouts": caps.native_cutouts,
        "decoded_native_stamps": caps.decoded_native_stamps,
        "native_windows": caps.native_windows,
        "native_pairs": caps.native_pairs,
        "native_product_identities": caps.native_product_identities,
        "skybot_requests": caps.skybot_requests,
        "horizons_requests": caps.horizons_requests,
        "source_bytes": caps.source_bytes,
        "disk_bytes": caps.disk_bytes,
        "active_seconds": caps.active_seconds,
        "automated_wall_seconds": caps.automated_wall_seconds,
        "training_seconds": caps.training_seconds,
        "process_tree_ram_bytes": caps.process_tree_ram_bytes,
        "gpu_vram_bytes": caps.gpu_vram_bytes,
        "cpu_workers": caps.cpu_workers,
        "training_runs": caps.training_runs,
        "checkpoints": caps.checkpoints,
        "double_reviewed_stamps": caps.double_reviewed_stamps,
        "annotation_person_seconds": caps.annotation_person_seconds,
    }
    unknown = set(counters) - set(limits)
    if unknown:
        raise CorpusError("unknown_budget_counter:" + ",".join(sorted(unknown)))
    for key, maximum in limits.items():
        value = counters.get(key, 0)
        if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
            raise CorpusError(f"budget_counter_invalid:{key}")
        if value > maximum:
            raise CorpusError(f"budget_exceeded:{key}")


def carry_forward_ledger(previous: Mapping[str, Any], delta: Mapping[str, Any]) -> dict[str, Any]:
    """Add a recorded delta without permitting a run-ID reset."""
    validate_budget_ledger(previous)
    validate_budget_ledger(delta)
    previous_is_record = "schema_name" in previous
    previous_counters = previous["counters"] if previous_is_record else previous
    delta_counters = delta.get("counters", {}) if "schema_name" in delta else delta
    keys = set(previous_counters) | set(delta_counters)
    result: dict[str, Any] = {}
    for key in sorted(keys):
        old = previous_counters.get(key, 0)
        added = delta_counters.get(key, 0)
        if type(old) not in {int, float} or type(added) not in {int, float}:
            raise CorpusError("budget_counter_not_numeric")
        result[key] = old + added
    if previous_is_record:
        updated = {**previous, "counters": result}
    else:
        updated = result
    validate_budget_ledger(updated)
    return updated


def artifact_record(path: Path, *, role: str) -> dict[str, Any]:
    digest, size = sha256_file(path)
    return {"role": role, "sha256": digest, "size_bytes": size, "name": path.name}


def make_corpus_freeze(
    *,
    campaign_id: str,
    code_sha: str,
    plan_sha: str,
    samples: Iterable[Mapping[str, Any]],
    splits: Mapping[str, Any],
    budget_ledger: Mapping[str, Any],
    evidence_parents: Iterable[Mapping[str, Any]],
    freeze_kind: str = "phase04_partial_corpus_freeze",
) -> dict[str, Any]:
    rows = sorted((dict(row) for row in samples), key=lambda item: item["sample_id"])
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise CorpusError("duplicate_sample_id")
    for row in rows:
        validate_sample(row)
    if splits.get("schema_name") != "phase04_split_manifest":
        raise CorpusError("corpus_freeze_requires_phase04_split_manifest")
    from indoria.phase04.leakage import verify_split_manifest

    verify_split_manifest(rows, splits)
    assignments = splits.get("sample_assignments")
    components = splits.get("components")
    if not isinstance(assignments, Mapping) or not isinstance(components, list):
        raise CorpusError("split_manifest_components_invalid")
    split_manifest = True
    split_digest = canonical_sha256(dict(splits))
    component_counts_by_split = {
        split: sum(
            bool(component) and all(assignments.get(sample_id) == split for sample_id in component)
            for component in components
        )
        for split in ("train", "validation", "test", "diagnostic_only")
    }
    if set(assignments) != {row["sample_id"] for row in rows}:
        raise CorpusError("split_inventory_mismatch")
    if any(
        value not in {"train", "validation", "test", "diagnostic_only"}
        for value in assignments.values()
    ):
        raise CorpusError("split_label_invalid")
    if not re.fullmatch(r"[0-9a-f]{40}", code_sha):
        raise CorpusError("freeze_code_identity_invalid")
    if not re.fullmatch(r"[0-9a-f]{64}", plan_sha):
        raise CorpusError("freeze_plan_digest_invalid")
    validate_budget_ledger(budget_ledger)
    parents = sorted(
        (dict(parent) for parent in evidence_parents), key=lambda item: item.get("sha256", "")
    )
    if not parents or any(
        not isinstance(parent.get("path"), str)
        or not isinstance(parent.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", parent["sha256"])
        or type(parent.get("size_bytes")) is not int
        or parent["size_bytes"] < 0
        for parent in parents
    ):
        raise CorpusError("freeze_evidence_parent_invalid")
    split_domain_label_counts = {
        domain: {
            split: {
                label: sum(
                    row["domain"] == domain
                    and row["label"] == label
                    and assignments[row["sample_id"]] == split
                    for row in rows
                )
                for label in sorted(LABELS)
            }
            for split in ("train", "validation", "test", "diagnostic_only")
        }
        for domain in ("alert", "native")
    }
    payload = {
        "schema_name": "phase04_corpus_freeze",
        "schema_version": 1,
        "freeze_kind": freeze_kind,
        "campaign_id": campaign_id,
        "code_sha": code_sha,
        "plan_sha256": plan_sha,
        "sample_count": len(rows),
        "samples_sha256": canonical_sha256(rows),
        "splits_sha256": split_digest,
        "split_manifest": split_manifest,
        "component_count": len(components) if components is not None else None,
        "component_counts_by_split": component_counts_by_split,
        "budget_ledger": dict(budget_ledger),
        "evidence_parents": parents,
        "label_counts": {
            label: sum(row["label"] == label for row in rows) for label in sorted(LABELS)
        },
        "split_counts": {
            split: sum(assignments[row["sample_id"]] == split for row in rows)
            for split in ("train", "validation", "test", "diagnostic_only")
        },
        "split_domain_label_counts": split_domain_label_counts,
    }
    return {**payload, "record_sha256": canonical_sha256(payload)}


def verify_corpus_freeze(
    freeze: Mapping[str, Any], samples: Iterable[Mapping[str, Any]], splits: Mapping[str, Any]
) -> None:
    if not all(
        isinstance(freeze.get(field), str) for field in ("campaign_id", "code_sha", "plan_sha256")
    ):
        raise CorpusError("freeze_identity_missing")
    expected = make_corpus_freeze(
        campaign_id=freeze["campaign_id"],
        code_sha=freeze["code_sha"],
        plan_sha=freeze["plan_sha256"],
        samples=samples,
        splits=splits,
        budget_ledger=freeze.get("budget_ledger", {}),
        evidence_parents=freeze.get("evidence_parents", []),
        freeze_kind=freeze.get("freeze_kind", "phase04_partial_corpus_freeze"),
    )
    if dict(freeze) != expected:
        raise CorpusError("freeze_record_replay_mismatch")
