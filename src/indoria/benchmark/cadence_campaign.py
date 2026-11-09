"""Cumulative, serial acquisition of the cadence-first metadata population."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from indoria.archive.http import ArchiveClient
from indoria.benchmark.cadence_first import (
    ACTIVE_SECONDS_CAP,
    CAMPAIGN_ID,
    METADATA_RESPONSE_CAP,
    RESPONSE_BYTE_CAP,
    build_cadence_population,
    load_campaign_config,
    load_exclusions,
    load_roster,
    load_schema_evidence,
    metadata_query_params,
    parse_metadata_csv,
    roster_keys,
)
from indoria.config import load_config as load_phase00_config
from indoria.errors import OfflineError
from indoria.experiments.provenance import source_identity
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json

IBE_URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
CAMPAIGN_ROOT = Path("data/derived/phase03-cadence-first-v1")
LEDGER_PATH = CAMPAIGN_ROOT / "campaign-budget.json"
CORPUS_PATH = CAMPAIGN_ROOT / "ibe-corpus.json"
POPULATION_PATH = CAMPAIGN_ROOT / "cadence-population.json"


class CadenceCampaignError(RuntimeError):
    """A fail-closed cadence-first campaign or budget error."""


def _now_utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise CadenceCampaignError("campaign_ledger_timestamp_missing_timezone")
    return parsed.astimezone(UTC)


def _request_key(params: dict[str, str]) -> str:
    payload = json.dumps([IBE_URL, params], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CadenceLedger:
    """Crash-conservative campaign accounting with one writer and no reset."""

    def __init__(self, root: Path, *, config_sha256: str, roster_sha256: str, code_head: str):
        self.root = root.resolve()
        self.directory = self.root / CAMPAIGN_ROOT
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.root / LEDGER_PATH
        self.lock_path = self.directory / "campaign.lock"
        self.lock = self.lock_path.open("a+b")
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock.close()
            raise CadenceCampaignError("cadence_first_campaign_already_active") from error
        self.config_sha256 = config_sha256
        self.roster_sha256 = roster_sha256
        self.code_head = code_head
        self.started = time.monotonic()
        try:
            self._load_or_create()
            self.state["active_run_started_utc"] = _now_utc()
            self.save()
        except BaseException:
            self.close(commit_elapsed=False)
            raise

    def _load_or_create(self) -> None:
        if self.path.is_symlink():
            raise CadenceCampaignError("cadence_budget_symlink_rejected")
        if self.path.exists():
            self.path.resolve(strict=True).relative_to(self.root)
            self.state = json.loads(self.path.read_text("utf-8"))
            self._validate()
            previous_start = self.state.get("active_run_started_utc")
            if previous_start is not None:
                elapsed = max(0.0, (datetime.now(UTC) - _parse_utc(previous_start)).total_seconds())
                self.state["active_seconds_charged"] += elapsed
                for request in self.state["requests"].values():
                    if request["status"] == "in_flight":
                        conservative = min(
                            METADATA_RESPONSE_CAP,
                            RESPONSE_BYTE_CAP - self.state["source_response_bytes_charged"],
                        )
                        request["status"] = "interrupted_unknown_consumption"
                        request["attempts_charged"] = 3
                        request["response_bytes_charged"] = conservative
                        request["failure"] = (
                            "interrupted; maximum per-logical-response charge applied"
                        )
                        self.state["source_response_bytes_charged"] += conservative
                self.state["active_run_started_utc"] = None
                self.save()
        else:
            self.state = {
                "schema_name": "phase03_cadence_first_campaign_budget",
                "schema_version": 1,
                "campaign_id": CAMPAIGN_ID,
                "plan_sha256": self._plan_sha256(),
                "plan_containing_commit": self._plan_commit(),
                "config_sha256": self.config_sha256,
                "roster_sha256": self.roster_sha256,
                "code_head": self.code_head,
                "ibe_logical_requests_charged": 0,
                "source_response_bytes_charged": 0,
                "active_seconds_charged": 0.0,
                "last_request_start_utc": None,
                "active_run_started_utc": None,
                "requests": {},
            }
            self.save()
        if self.state["active_seconds_charged"] >= ACTIVE_SECONDS_CAP:
            raise CadenceCampaignError("cadence_first_active_time_cap_exhausted")
        if self.state["source_response_bytes_charged"] > RESPONSE_BYTE_CAP:
            raise CadenceCampaignError("cadence_first_source_byte_cap_exhausted")

    def _plan_sha256(self) -> str:
        from indoria.benchmark.cadence_first import PLAN_SHA256

        return PLAN_SHA256

    def _plan_commit(self) -> str:
        from indoria.benchmark.cadence_first import PLAN_COMMIT

        return PLAN_COMMIT

    def _validate(self) -> None:
        expected = {
            "schema_name",
            "schema_version",
            "campaign_id",
            "plan_sha256",
            "plan_containing_commit",
            "config_sha256",
            "roster_sha256",
            "code_head",
            "ibe_logical_requests_charged",
            "source_response_bytes_charged",
            "active_seconds_charged",
            "last_request_start_utc",
            "active_run_started_utc",
            "requests",
        }
        if (
            set(self.state) != expected
            or self.state["schema_name"] != "phase03_cadence_first_campaign_budget"
            or self.state["schema_version"] != 1
            or self.state["campaign_id"] != CAMPAIGN_ID
            or self.state["plan_sha256"] != self._plan_sha256()
            or self.state["plan_containing_commit"] != self._plan_commit()
            or self.state["config_sha256"] != self.config_sha256
            or self.state["roster_sha256"] != self.roster_sha256
            or self.state["code_head"] != self.code_head
            or type(self.state["ibe_logical_requests_charged"]) is not int
            or not 0 <= self.state["ibe_logical_requests_charged"] <= 123
            or type(self.state["source_response_bytes_charged"]) is not int
            or self.state["source_response_bytes_charged"] < 0
            or type(self.state["active_seconds_charged"]) not in (int, float)
            or self.state["active_seconds_charged"] < 0
            or not isinstance(self.state["requests"], dict)
        ):
            raise CadenceCampaignError("cadence_budget_state_invalid_or_different_campaign")

    def save(self) -> None:
        atomic_json(self.path, self.state)

    @property
    def source_bytes_remaining(self) -> int:
        return max(0, RESPONSE_BYTE_CAP - self.state["source_response_bytes_charged"])

    @property
    def active_seconds_remaining(self) -> float:
        return max(
            0.0,
            ACTIVE_SECONDS_CAP
            - self.state["active_seconds_charged"]
            - (time.monotonic() - self.started),
        )

    async def request_start_gate(self) -> None:
        if self.active_seconds_remaining <= 0:
            raise CadenceCampaignError("cadence_first_active_time_cap_exhausted")
        previous = self.state.get("last_request_start_utc")
        if previous is not None:
            delay = 1.0 - (datetime.now(UTC) - _parse_utc(previous)).total_seconds()
            if delay > 0:
                if delay >= self.active_seconds_remaining:
                    raise CadenceCampaignError("cadence_first_active_deadline_before_request")
                await asyncio.sleep(delay)
        self.state["last_request_start_utc"] = _now_utc()
        self.save()

    def reserve_request(self, request_key: str, record: dict) -> None:
        if request_key in self.state["requests"]:
            raise CadenceCampaignError("cadence_ibe_request_identity_already_reserved")
        if self.state["ibe_logical_requests_charged"] >= 123:
            raise CadenceCampaignError("cadence_first_ibe_request_cap_exhausted")
        if self.source_bytes_remaining <= 0:
            raise CadenceCampaignError("cadence_first_source_byte_cap_exhausted")
        if self.active_seconds_remaining <= 0:
            raise CadenceCampaignError("cadence_first_active_time_cap_exhausted")
        self.state["ibe_logical_requests_charged"] += 1
        self.state["requests"][request_key] = {
            **record,
            "status": "in_flight",
            "attempts_charged": 0,
            "response_bytes_charged": 0,
            "attempts": [],
            "response": None,
        }
        self.save()

    def finish_request(self, request_key: str, result: dict, bytes_charged: int) -> None:
        if type(bytes_charged) is not int or bytes_charged < 0:
            raise CadenceCampaignError("cadence_ibe_request_byte_count_invalid")
        request = self.state["requests"].get(request_key)
        if request is None or request["status"] != "in_flight":
            raise CadenceCampaignError("cadence_ibe_request_state_invalid")
        request.update(result)
        request["response_bytes_charged"] = bytes_charged
        self.state["source_response_bytes_charged"] += bytes_charged
        if self.state["source_response_bytes_charged"] > RESPONSE_BYTE_CAP:
            self.save()
            raise CadenceCampaignError("cadence_first_source_byte_cap_exhausted")
        self.save()

    def close(self, *, commit_elapsed: bool = True) -> None:
        if getattr(self, "lock", None) is None or self.lock.closed:
            return
        try:
            if hasattr(self, "state"):
                if commit_elapsed:
                    self.state["active_seconds_charged"] += max(
                        0.0, time.monotonic() - self.started
                    )
                self.state["active_run_started_utc"] = None
                self.save()
        finally:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_UN)
            self.lock.close()


def _artifact(root: Path, path: Path, digest: str, size: int) -> dict:
    resolved = path.resolve(strict=True)
    resolved.relative_to(root.resolve())
    if sha256_file(resolved) != (digest, size):
        raise CadenceCampaignError("cadence_ibe_response_artifact_integrity_failure")
    return {
        "path": resolved.relative_to(root.resolve()).as_posix(),
        "sha256": digest,
        "size_bytes": size,
        "kind": "ibe_science_metadata_csv",
        "media_type": "text/csv",
    }


def run_cadence_metadata(root: Path, config_path: Path, *, transport=None) -> dict:
    """Acquire exact appendix-key IBE metadata once and freeze truth-free schedules."""
    root = root.resolve()
    config, config_sha = load_campaign_config(root, config_path)
    roster, roster_artifact = load_roster(root)
    exclusions, exclusions_artifact = load_exclusions(root)
    schema, schema_artifact = load_schema_evidence(root)
    from indoria.benchmark.cadence_first import assert_live_metadata_source_ready

    assert_live_metadata_source_ready(schema)
    identity = source_identity(root)
    if identity.get("git_dirty") is not False or not identity.get("git_head"):
        raise CadenceCampaignError("cadence_metadata_requires_clean_committed_code")
    phase00 = load_phase00_config(root / "configs/phase00.toml", root)
    raw = Path(phase00.path_values["raw"])
    cache = Path(phase00.path_values["cache"])
    base_max = int(phase00.network["max_product_bytes"])

    ledger = CadenceLedger(
        root,
        config_sha256=config_sha,
        roster_sha256=roster_artifact["sha256"],
        code_head=identity["git_head"],
    )
    client = ArchiveClient(
        root,
        raw,
        cache,
        user_agent="indoria-survey/0.1.0 phase03 public ZTF metadata",
        attempts=3,
        interval=1.0,
        timeout=60.0,
        max_bytes=base_max,
        transport=transport,
        request_start_gate=ledger.request_start_gate,
    )
    request_rows: dict[str, list[dict]] = {}
    statuses = []
    roster_by_key = {(str(row["utc_date"]), int(row["field_id"])): row for row in roster["roster"]}
    try:
        for key in roster_keys(roster):
            group_key = (key.utc_date, key.field_id)
            source_row = roster_by_key[group_key]
            params = metadata_query_params(
                key, (float(source_row["ra_deg"]), float(source_row["dec_deg"]))
            )
            request_key = _request_key(params)
            previous = ledger.state["requests"].get(request_key)
            row_status = {
                "utc_date": key.utc_date,
                "field_id": key.field_id,
                "request_key": request_key,
            }
            if previous is not None:
                row_status["status"] = (
                    "complete_nonempty"
                    if previous["status"] == "complete_nonempty"
                    else "complete_empty"
                    if previous["status"] == "complete_empty"
                    else "failed"
                )
                if previous.get("response") is not None:
                    response = previous["response"]
                    path = root / response["path"]
                    if sha256_file(path) != (response["sha256"], response["size_bytes"]):
                        raise CadenceCampaignError("cadence_ibe_resume_response_hash_mismatch")
                    if previous["status"] == "complete_nonempty":
                        request_rows[request_key] = [
                            {**item, "source_request_key": request_key}
                            for item in parse_metadata_csv(path.read_bytes(), key)
                        ]
                if previous.get("status") == "interrupted_unknown_consumption":
                    row_status["status"] = "failed"
                    row_status["failure"] = previous.get("failure")
                row_status["request_params"] = previous.get("request_params")
                row_status["request_evidence"] = previous.get("request_evidence")
                statuses.append(row_status)
                continue

            # Do not reserve or consume a logical request when the cadence
            # campaign's active-time budget cannot reach a request start.
            # The already persisted request-start gate applies the one-second
            # serial interval and the transport timeout is shortened to the
            # remaining campaign time below.
            if ledger.active_seconds_remaining < 1.0:
                break

            params_identity = [list(pair) for pair in sorted(params.items())]
            try:
                ledger.reserve_request(
                    request_key,
                    {
                        "utc_date": key.utc_date,
                        "field_id": key.field_id,
                        "request_url": IBE_URL,
                        "request_params": params_identity,
                        "reserved_at_utc": _now_utc(),
                    },
                )
            except CadenceCampaignError as error:
                if any(
                    reason in str(error)
                    for reason in (
                        "request_cap_exhausted",
                        "byte_cap_exhausted",
                        "active_time_cap_exhausted",
                    )
                ):
                    break
                raise
            remaining = min(METADATA_RESPONSE_CAP, ledger.source_bytes_remaining)
            evidence = None
            response_path = None
            digest = None
            size = None
            try:
                client.timeout = min(60.0, ledger.active_seconds_remaining)
                try:
                    response_path, digest, size = asyncio.run(
                        client.get(
                            IBE_URL,
                            params,
                            offline=True,
                            media_type="text/csv",
                            kind="metadata_csv",
                            max_bytes=remaining,
                        )
                    )
                except OfflineError:
                    response_path, digest, size = asyncio.run(
                        client.get(
                            IBE_URL,
                            params,
                            offline=False,
                            media_type="text/csv",
                            kind="metadata_csv",
                            max_bytes=remaining,
                        )
                    )
                evidence = dict(client.last_evidence)
                response_artifact = _artifact(root, response_path, digest, size)
                parsed = parse_metadata_csv(response_path.read_bytes(), key)
                status_value = "complete_nonempty" if parsed else "complete_empty"
                request_rows[request_key] = [
                    {**item, "source_request_key": request_key} for item in parsed
                ]
                row_status.update(
                    {
                        "status": status_value,
                        "response": response_artifact,
                        "http_status": evidence.get("status"),
                        "cache_hit": evidence.get("cache_hit", False),
                        "request_params": params_identity,
                        "request_evidence": evidence,
                    }
                )
                record_result = {
                    "status": status_value,
                    "response": response_artifact,
                    "http_status": evidence.get("status"),
                    "cache_hit": evidence.get("cache_hit", False),
                    "attempts": evidence.get("attempts", []),
                    "request_evidence": evidence,
                }
            except Exception as error:  # noqa: BLE001 - evidence is kept and the roster continues.
                evidence = dict(client.last_evidence)
                response_bytes = int(evidence.get("bytes_received", 0) or 0)
                row_status.update(
                    {
                        "status": "failed",
                        "failure": f"{type(error).__name__}:{str(error)[:300]}",
                        "request_params": params_identity,
                        "request_evidence": evidence,
                    }
                )
                record_result = {
                    "status": "failed",
                    "failure": row_status["failure"],
                    "attempts": evidence.get("attempts", []),
                    "request_evidence": evidence,
                    "http_status": evidence.get("status"),
                    "cache_hit": evidence.get("cache_hit", False),
                }
                if response_path is not None and digest is not None and size is not None:
                    response_artifact = _artifact(root, response_path, digest, size)
                    record_result["response"] = response_artifact
                    row_status["response"] = response_artifact
                record_result["response_bytes_charged"] = response_bytes
                ledger.finish_request(request_key, record_result, response_bytes)
                statuses.append(row_status)
                if ledger.source_bytes_remaining <= 0 or ledger.active_seconds_remaining <= 0:
                    break
                continue
            response_bytes = int(evidence.get("bytes_received", 0) or 0)
            record_result["response_bytes_charged"] = response_bytes
            ledger.finish_request(request_key, record_result, response_bytes)
            statuses.append(row_status)
            if ledger.active_seconds_remaining <= 0:
                break

        completed_keys = {(item["utc_date"], item["field_id"]) for item in statuses}
        for key in roster_keys(roster):
            if (key.utc_date, key.field_id) not in completed_keys:
                statuses.append(
                    {
                        "utc_date": key.utc_date,
                        "field_id": key.field_id,
                        "request_key": None,
                        "status": "not_attempted",
                    }
                )
        statuses.sort(key=lambda item: (item["utc_date"], int(item["field_id"])))
        all_rows = [row for values in request_rows.values() for row in values]
        source_corpus = {
            "schema_name": "phase03_cadence_first_ibe_source_corpus",
            "schema_version": 1,
            "campaign_id": CAMPAIGN_ID,
            "plan_sha256": config["plan"]["sha256"],
            "plan_containing_commit": config["plan"]["containing_commit"],
            "config_sha256": config_sha,
            "code_head": identity["git_head"],
            "code_dirty": identity["git_dirty"],
            "survey_context": {
                "published_domain": "Kupfer et al. (2021) appendix field/date roster",
                "publication_describes_partnership_share": True,
                "per_exposure_programid_verified": False,
                "membership_basis": "exact published field/date plus archive-confirmed zr cadence products",
            },
            "roster": roster_artifact,
            "schema_observation": schema_artifact,
            "historical_exclusions": exclusions_artifact,
            "request_order": [[key.utc_date, key.field_id] for key in roster_keys(roster)],
            "requests": statuses,
            "parsed_row_count": len(all_rows),
            "budget": {
                "ibe_logical_requests_charged": ledger.state["ibe_logical_requests_charged"],
                "source_response_bytes_charged": ledger.state["source_response_bytes_charged"],
                "active_seconds_charged_before_close": ledger.state["active_seconds_charged"]
                + max(0.0, time.monotonic() - ledger.started),
            },
            "inventory_complete": all(item["status"] != "not_attempted" for item in statuses),
            "truth_or_detector_outputs_consulted": False,
        }
        atomic_json(root / CORPUS_PATH, source_corpus)
        population = build_cadence_population(all_rows, roster, exclusions, statuses)
        population.update(
            {
                "plan_sha256": config["plan"]["sha256"],
                "plan_containing_commit": config["plan"]["containing_commit"],
                "config_sha256": config_sha,
                "code_head": identity["git_head"],
                "survey_context": source_corpus["survey_context"],
                "roster": roster_artifact,
                "exclusion_list": exclusions_artifact,
                "source_schema": schema_artifact,
                "source_corpus": {
                    "path": CORPUS_PATH.as_posix(),
                    "sha256": sha256_file(root / CORPUS_PATH)[0],
                    "size_bytes": (root / CORPUS_PATH).stat().st_size,
                    "kind": "phase03_cadence_first_ibe_source_corpus",
                    "media_type": "application/json",
                },
            }
        )
        population["status"] = (
            "success" if source_corpus["inventory_complete"] else "bounded_incomplete"
        )
        atomic_json(root / POPULATION_PATH, population)
        population_digest, population_size = sha256_file(root / POPULATION_PATH)
        return {
            "campaign_id": CAMPAIGN_ID,
            "status": population["status"],
            "population": {
                "path": POPULATION_PATH.as_posix(),
                "sha256": population_digest,
                "size_bytes": population_size,
                "frozen_window_count": population["frozen_window_count"],
                "field_night_group_count": population["field_night_group_count"],
            },
            "source_corpus_sha256": sha256_file(root / CORPUS_PATH)[0],
            "metadata_requests": len([x for x in statuses if x["status"] != "not_attempted"]),
            "metadata_rows": len(all_rows),
            "request_status_counts": {
                value: sum(1 for row in statuses if row["status"] == value)
                for value in ("complete_nonempty", "complete_empty", "failed", "not_attempted")
            },
            "ibe_logical_requests_charged": ledger.state["ibe_logical_requests_charged"],
            "source_response_bytes_charged": ledger.state["source_response_bytes_charged"],
            "active_seconds_charged": ledger.state["active_seconds_charged"]
            + max(0.0, time.monotonic() - ledger.started),
            "truth_requests": 0,
            "detector_outputs_consulted": False,
        }
    finally:
        client.close()
        ledger.close()
