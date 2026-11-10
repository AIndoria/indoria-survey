from __future__ import annotations

from indoria.phase04.gates import classification_evidence_gate
from indoria.phase04.leakage import make_split_manifest


def _component_rows(prefix: str, index: int, *, size: int = 1) -> list[dict]:
    rows = []
    night = f"2018-{index // 28 + 1:02d}-{index % 28 + 1:02d}"
    for label in ("real_mover", "bogus_artifact"):
        for sample_index in range(size):
            sample_id = f"{prefix}-{index}-{label}-{sample_index}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "domain": "native",
                    "label": label,
                    "group_keys": {
                        "observing_night": night,
                        "field_id": f"{prefix}-{index}",
                        "exposure_ids": [f"exposure-{prefix}-{index}"],
                    },
                    "exposed_status": False,
                }
            )
    return rows


def test_classification_gate_uses_component_ids_from_frozen_split_manifest():
    rows = []
    component_counts = {"train": 0, "validation": 0, "test": 0}
    candidate_index = 0
    while min(component_counts.values()) < 5:
        size = 6 if component_counts["test"] < 5 else 1
        candidate = _component_rows("candidate", candidate_index, size=size)
        candidate_manifest = make_split_manifest(candidate)
        split = candidate_manifest["sample_assignments"][candidate[0]["sample_id"]]
        if split in component_counts and component_counts[split] < 5:
            rows.extend(candidate)
            component_counts[split] += 1
        candidate_index += 1
    manifest = make_split_manifest(rows)
    result = classification_evidence_gate(rows, manifest)
    assert result["native"]["heldout_real_labels"] == 30
    assert result["native"]["heldout_bogus_labels"] == 30
    assert result["native"]["heldout_independent_components"] == 5
    assert result["native"]["scientific_gate_passed"] is True
    assert result["native"]["shortfalls"] == []
