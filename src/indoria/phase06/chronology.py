from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indoria.phase06.contracts import (
    ProvenanceError,
    SchemaError,
    StageOrderError,
    canonical_sha256,
    verify_record_digest,
)
from indoria.provenance.storage import atomic_json

EVENT_ORDER = (
    "stage1_metadata_sealed",
    "stage1_product_queue_sealed",
    "stage1_products_acquired",
    "stage1_references_frozen",
    "stage1_null_mode_sealed",
    "stage1_search_pixels_opened",
    "stage1_search_complete",
    "stage1_transition_sealed",
    "stage2_prediction_sealed",
    "stage2_product_queue_sealed",
    "stage2_products_acquired",
    "stage2_references_frozen",
    "stage2_search_pixels_opened",
    "heldback_pixels_opened",
    "package0_fixture_complete",
)

PRE_PIXEL_EVENTS = frozenset(
    {
        "stage1_metadata_sealed",
        "stage1_product_queue_sealed",
        "stage1_products_acquired",
        "stage1_references_frozen",
        "stage1_null_mode_sealed",
        "stage1_transition_sealed",
        "stage2_prediction_sealed",
        "stage2_product_queue_sealed",
        "stage2_products_acquired",
        "stage2_references_frozen",
    }
)


def _utc(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise SchemaError("stage timestamp must be ISO-8601 UTC") from error
    if result.tzinfo is None or result.utcoffset() != UTC.utcoffset(result):
        raise SchemaError("stage timestamp must be timezone-aware UTC")
    return result


@dataclass
class Phase06StageLedger:
    """Hash-chained, fail-closed Package 0 chronology."""

    run_id: str
    plan_sha256: str
    code_commit: str
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise SchemaError("stage ledger run identity is empty")
        for label, value, width in (
            ("plan", self.plan_sha256, 64),
            ("code commit", self.code_commit, 40),
        ):
            if (
                not isinstance(value, str)
                or len(value) != width
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise SchemaError(f"stage ledger {label} reference is malformed")

    def append(
        self,
        name: str,
        *,
        timestamp_utc: str,
        input_sha256: str,
        output_sha256: str,
        target_pixels_accessed: bool = False,
        heldback_pixels_accessed: bool = False,
    ) -> dict[str, Any]:
        if type(target_pixels_accessed) is not bool or type(heldback_pixels_accessed) is not bool:
            raise SchemaError("stage ledger access flags must be booleans")
        expected_index = len(self.events)
        if expected_index >= len(EVENT_ORDER) or name != EVENT_ORDER[expected_index]:
            expected = (
                EVENT_ORDER[expected_index]
                if expected_index < len(EVENT_ORDER)
                else "no further event"
            )
            raise StageOrderError(f"stage event {name} is out of order; expected {expected}")
        if name in PRE_PIXEL_EVENTS and target_pixels_accessed:
            raise StageOrderError("target pixels are unavailable before the sealed search stage")
        if name != "heldback_pixels_opened" and heldback_pixels_accessed:
            raise StageOrderError("held-back pixels may be opened only at the held-back stage")
        if name == "heldback_pixels_opened" and not heldback_pixels_accessed:
            raise StageOrderError("held-back event must record an actual held-back open")
        if (
            name in {"stage1_search_pixels_opened", "stage2_search_pixels_opened"}
            and not target_pixels_accessed
        ):
            raise StageOrderError("search pixel-open event must record actual target access")
        for label, value in (("input", input_sha256), ("output", output_sha256)):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise SchemaError(f"stage {label} digest is malformed")
        when = _utc(timestamp_utc)
        if self.events and when <= _utc(self.events[-1]["timestamp_utc"]):
            raise StageOrderError("stage chronology must advance strictly in UTC")
        previous = self.events[-1]["event_sha256"] if self.events else None
        event = {
            "ordinal": expected_index,
            "event": name,
            "timestamp_utc": timestamp_utc,
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
            "target_pixels_accessed": bool(target_pixels_accessed),
            "heldback_pixels_accessed": bool(heldback_pixels_accessed),
            "previous_event_sha256": previous,
        }
        event["event_sha256"] = canonical_sha256(event)
        self.events.append(event)
        return event

    def seal(self) -> dict[str, Any]:
        if len(self.events) != len(EVENT_ORDER):
            raise StageOrderError("Package 0 stage ledger is incomplete")
        payload = {
            "schema_name": "phase06_package0_stage_chronology",
            "schema_version": 1,
            "run_id": self.run_id,
            "plan_sha256": self.plan_sha256,
            "code_commit": self.code_commit,
            "events": self.events,
        }
        return {**payload, "record_sha256": canonical_sha256(payload)}

    def write(self, path: Path) -> dict[str, Any]:
        record = self.seal()
        atomic_json(path, record)
        return record


def verify_stage_ledger(record: Any) -> dict[str, Any]:
    required = {
        "schema_name",
        "schema_version",
        "run_id",
        "plan_sha256",
        "code_commit",
        "events",
        "record_sha256",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise SchemaError("stage chronology record fields are malformed")
    if (
        record["schema_name"] != "phase06_package0_stage_chronology"
        or record["schema_version"] != 1
        or not isinstance(record["events"], list)
        or len(record["events"]) != len(EVENT_ORDER)
    ):
        raise SchemaError("stage chronology identity or event count is invalid")
    verify_record_digest(record)
    previous = None
    previous_time = None
    for ordinal, event in enumerate(record["events"]):
        event_fields = {
            "ordinal",
            "event",
            "timestamp_utc",
            "input_sha256",
            "output_sha256",
            "target_pixels_accessed",
            "heldback_pixels_accessed",
            "previous_event_sha256",
            "event_sha256",
        }
        if (
            not isinstance(event, dict)
            or set(event) != event_fields
            or event.get("ordinal") != ordinal
        ):
            raise SchemaError("stage chronology event ordinal is malformed")
        if (
            type(event.get("target_pixels_accessed")) is not bool
            or type(event.get("heldback_pixels_accessed")) is not bool
        ):
            raise SchemaError("stage chronology access flags are malformed")
        if (
            event.get("event") != EVENT_ORDER[ordinal]
            or event.get("previous_event_sha256") != previous
        ):
            raise StageOrderError("stage chronology order or hash chain is broken")
        actual_event_sha = canonical_sha256(
            {key: value for key, value in event.items() if key != "event_sha256"}
        )
        if event.get("event_sha256") != actual_event_sha:
            raise ProvenanceError("stage event digest mismatch")
        current_time = _utc(event["timestamp_utc"])
        if previous_time is not None and current_time <= previous_time:
            raise StageOrderError("stage chronology timestamps are not increasing")
        if event["event"] in PRE_PIXEL_EVENTS and event["target_pixels_accessed"]:
            raise StageOrderError("stage chronology exposes pixels before the search stage")
        if event["event"] == "heldback_pixels_opened" and not event["heldback_pixels_accessed"]:
            raise StageOrderError("stage chronology does not prove held-back access")
        if (
            event["event"] in {"stage1_search_pixels_opened", "stage2_search_pixels_opened"}
            and not event["target_pixels_accessed"]
        ):
            raise StageOrderError("stage chronology does not prove search pixel access")
        if event["event"] != "heldback_pixels_opened" and event["heldback_pixels_accessed"]:
            raise StageOrderError("held-back pixels were accessed outside the held-back stage")
        previous = event["event_sha256"]
        previous_time = current_time
    return record
