"""Frozen evidence-minimum checks that report rather than repair shortfalls."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from indoria.phase04.corpus import LABELS


def classification_evidence_gate(
    samples: Iterable[Mapping[str, object]],
    splits: Mapping[str, object],
    *,
    minimum_per_label: int = 30,
    minimum_test_components: int = 5,
) -> dict[str, object]:
    """Evaluate the reviewed per-domain held-out minimum without changing splits."""
    rows = list(samples)
    if splits.get("schema_name") == "phase04_split_manifest":
        from indoria.phase04.leakage import verify_split_manifest

        verify_split_manifest(rows, splits)
        assignments = splits.get("sample_assignments")
        component_ids = splits.get("component_ids")
        if not isinstance(assignments, Mapping) or not isinstance(component_ids, Mapping):
            raise ValueError("evidence_gate_split_manifest_invalid")
    else:
        assignments = splits
        component_ids = {}
    if not all(isinstance(sample_id, str) for sample_id in assignments):
        raise ValueError("evidence_gate_split_assignments_invalid")
    by_domain: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id not in assignments:
            raise ValueError("evidence_gate_split_missing")
        by_domain[str(row["domain"])].append(row)
    result: dict[str, object] = {}
    for domain, domain_rows in sorted(by_domain.items()):
        counts: dict[str, dict[str, int]] = {
            split: {label: 0 for label in sorted(LABELS)}
            for split in ("train", "validation", "test", "diagnostic_only")
        }
        test_components: dict[str, set[str]] = defaultdict(set)
        for row in domain_rows:
            split = assignments[str(row["sample_id"])]
            label = str(row["label"])
            if split not in counts or label not in counts[split]:
                continue
            counts[split][label] += 1
            if split == "test" and label in {
                "real_mover",
                "real_stationary_other",
                "bogus_artifact",
            }:
                component = component_ids.get(str(row["sample_id"])) or row.get("component_id")
                if isinstance(component, str) and component:
                    test_components[label].add(component)
        real_count = counts["test"]["real_mover"] + counts["test"]["real_stationary_other"]
        bogus_count = counts["test"]["bogus_artifact"]
        real_components = set().union(
            test_components["real_mover"], test_components["real_stationary_other"]
        )
        components = real_components | test_components["bogus_artifact"]
        shortfalls = []
        if real_count < minimum_per_label:
            shortfalls.append("test_real_below_minimum")
        if bogus_count < minimum_per_label:
            shortfalls.append("test_bogus_below_minimum")
        if len(components) < minimum_test_components:
            shortfalls.append("test_components_below_minimum")
        train_known = counts["train"]["real_mover"] + counts["train"]["real_stationary_other"]
        val_known = (
            counts["validation"]["real_mover"] + counts["validation"]["real_stationary_other"]
        )
        if train_known == 0 or counts["train"]["bogus_artifact"] == 0:
            shortfalls.append("both_classes_not_represented_in_train")
        if val_known == 0 or counts["validation"]["bogus_artifact"] == 0:
            shortfalls.append("both_classes_not_represented_in_validation")
        result[domain] = {
            "counts_by_split_and_label": counts,
            "heldout_real_labels": real_count,
            "heldout_bogus_labels": bogus_count,
            "heldout_independent_components": len(components),
            "shortfalls": shortfalls,
            "scientific_gate_passed": not shortfalls,
        }
    return result
