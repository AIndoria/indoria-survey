from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .common import (
    A_RANGE,
    B_RANGE,
    PRESERVED_INDICES,
    RETRY_INDEX,
    WORKERS,
    canonical_sha256,
)


def build_assignment(roster: Sequence[tuple[str, str]], workers: int = WORKERS) -> dict[str, Any]:
    """Frozen static shard plan from the frozen roster (list of (cell_id, noise_id) pairs).

    A executions i in 5..36 go to worker (i-5) mod W; B executions i in 37..44 go to worker
    (i-37) mod W. Each worker runs its list in ascending index. Indices 1..4 are preserved;
    index 5 is attempt 2 (attempt 1 is the interrupted original).
    """

    if len(roster) != 44:
        raise ValueError("frozen_roster_must_have_44_executions")
    rows = []
    per_worker: dict[str, list[int]] = {str(k): [] for k in range(workers)}
    for index in list(A_RANGE) + list(B_RANGE):
        cell_id, noise_id = roster[index - 1]
        if (index in A_RANGE) != (noise_id == "A"):
            raise ValueError("roster_phase_mismatch")
        worker = (index - 5) % workers if index in A_RANGE else (index - 37) % workers
        per_worker[str(worker)].append(index)
        rows.append(
            {
                "execution_index": index,
                "cell_id": cell_id,
                "noise_id": noise_id,
                "phase": noise_id,
                "worker": worker,
                "attempt": 2 if index == RETRY_INDEX else 1,
            }
        )
    body = {
        "schema": "phase06-package0-null-feasibility-continuation-assignment-v1",
        "workers": workers,
        "preserved_indices": list(PRESERVED_INDICES),
        "retry": {"execution_index": RETRY_INDEX, "attempt": 2},
        "executions": rows,
        "per_worker": per_worker,
    }
    return {**body, "assignment_sha256": canonical_sha256(body)}


def verify_assignment(assignment: dict[str, Any], roster: Sequence[tuple[str, str]]) -> None:
    expected = build_assignment(roster, assignment["workers"])
    if assignment != expected:
        raise ValueError("assignment_does_not_match_frozen_static_plan")
