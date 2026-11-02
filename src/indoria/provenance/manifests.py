from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from indoria import __version__
from indoria.config import digest_json
from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import atomic_json, request_key

HASH = re.compile(r"^[0-9a-f]{64}$")
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
RUN_COMMANDS = {"query", "fetch", "inspect", "replay"}
COMMON_ARGUMENTS = {"workspace", "config", "run_id", "debug", "command"}
RUN_KEYS = {
    "schema_version",
    "status",
    "run_id",
    "command",
    "arguments",
    "started_at_utc",
    "finished_at_utc",
    "config_sha256",
    "inputs",
    "outputs",
    "parents",
    "warnings",
    "error_code",
}
OUTPUT_KEYS = {"path", "sha256", "size_bytes"}
PARENT_KEYS = {"path", "manifest_sha256"}
ARTIFACT_KEYS = {
    "artifact_id",
    "sha256",
    "size_bytes",
    "relative_path",
    "kind",
    "media_type",
    "source_service",
    "request_url",
    "request_params",
    "retrieved_at_utc",
    "request_evidence",
    "selected_row_identity",
    "parent_artifact_ids",
}
FIXTURE_KEYS = {
    "schema_version",
    "manifest_type",
    "fixture",
    "plan_id",
    "plan_sha256",
    "query_manifest_sha256",
    "query_config_sha256",
    "fixture_builder_sha256",
    "parent_url",
    "parent_sha256",
    "parent_size_bytes",
    "metadata_row",
    "metadata_response_sha256",
    "crop",
    "files",
    "attribution",
}
ROW_IDENTITY_KEYS = {"pid", "filefracday", "field", "ccdid", "qid", "filtercode"}


def utcnow() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _hash(value: object) -> bool:
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def _path(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(part not in ("", ".", "..") for part in path.parts)


def _time(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == datetime.now(UTC).utcoffset()


def validate_output_record(record: object) -> dict:
    if not isinstance(record, dict) or set(record) != OUTPUT_KEYS:
        raise ValueError("invalid output record fields")
    if not _path(record["path"]) or not _hash(record["sha256"]):
        raise ValueError("invalid output record path/hash")
    if type(record["size_bytes"]) is not int or record["size_bytes"] < 0:
        raise ValueError("invalid output record size")
    return record


def validate_artifact_record(record: object) -> dict:
    if not isinstance(record, dict) or set(record) != ARTIFACT_KEYS:
        raise ValueError("invalid artifact record fields")
    if (
        not _hash(record["sha256"])
        or record["artifact_id"] != "sha256:" + record["sha256"]
        or type(record["size_bytes"]) is not int
        or record["size_bytes"] <= 0
        or not _path(record["relative_path"])
    ):
        raise ValueError("invalid artifact identity/path/size")
    for key in ("kind", "media_type"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"invalid artifact {key}")
    for key in ("source_service", "request_url"):
        if record[key] is not None and (not isinstance(record[key], str) or not record[key]):
            raise ValueError(f"invalid artifact {key}")
    if record["request_params"] is not None and not isinstance(record["request_params"], dict):
        raise ValueError("invalid artifact request parameters")
    if record["retrieved_at_utc"] is not None and not _time(record["retrieved_at_utc"]):
        raise ValueError("invalid artifact retrieval time")
    evidence = record["request_evidence"]
    if (
        record["source_service"] != "irsa_ztf"
        or record["request_url"] is None
        or record["retrieved_at_utc"] is None
        or evidence is None
    ):
        raise ValueError("archive artifact lacks source or request provenance")
    parsed_url = urlsplit(record["request_url"])
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != "irsa.ipac.caltech.edu"
        or parsed_url.port not in (None, 443)
        or parsed_url.username is not None
        or parsed_url.password is not None
        or not parsed_url.path.startswith(
            ("/ibe/search/ztf/products/sci", "/ibe/data/ztf/products/sci/")
        )
    ):
        raise ValueError("invalid archive artifact URL")
    if evidence is not None:
        evidence_keys = {
            "request_url",
            "canonical_params",
            "request_key",
            "cache_hit",
            "source_service",
            "response_url",
            "status",
            "response_headers",
            "retrieved_at_utc",
            "attempts",
        }
        if not isinstance(evidence, dict) or set(evidence) != evidence_keys:
            raise ValueError("invalid artifact request evidence")
        if (
            evidence["request_url"] != record["request_url"]
            or evidence["canonical_params"] != record["request_params"]
            or not isinstance(evidence["request_key"], str)
            or not _hash(evidence["request_key"])
            or type(evidence["cache_hit"]) is not bool
            or evidence["source_service"] != record["source_service"]
            or not isinstance(evidence["response_url"], str)
            or type(evidence["status"]) is not int
            or not 100 <= evidence["status"] <= 599
            or not isinstance(evidence["response_headers"], dict)
            or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in evidence["response_headers"].items()
            )
            or evidence["retrieved_at_utc"] != record["retrieved_at_utc"]
            or not isinstance(evidence["attempts"], list)
            or evidence["request_url"] != record["request_url"]
            or evidence["request_key"]
            != request_key(record["request_url"], record["request_params"])
            or (evidence["cache_hit"] and evidence["attempts"])
            or (not evidence["cache_hit"] and not evidence["attempts"])
        ):
            raise ValueError("invalid artifact request evidence values")
        for attempt in evidence["attempts"]:
            if (
                not isinstance(attempt, dict)
                or type(attempt.get("attempt")) is not int
                or attempt["attempt"] < 1
                or set(attempt) not in ({"attempt", "status"}, {"attempt", "error"})
                or (
                    "status" in attempt
                    and (type(attempt["status"]) is not int or not 100 <= attempt["status"] <= 599)
                )
                or ("error" in attempt and not isinstance(attempt["error"], str))
            ):
                raise ValueError("invalid artifact attempt evidence")
        if (
            not evidence["cache_hit"]
            and evidence["attempts"][-1].get("status") != evidence["status"]
        ):
            raise ValueError("artifact attempt evidence does not end with recorded response")
        response_url = urlsplit(evidence["response_url"])
        if (
            response_url.scheme != "https"
            or response_url.hostname != "irsa.ipac.caltech.edu"
            or response_url.port not in (None, 443)
            or response_url.username is not None
            or response_url.password is not None
            or not response_url.path.startswith(
                ("/ibe/search/ztf/products/sci", "/ibe/data/ztf/products/sci/")
            )
        ):
            raise ValueError("invalid archive response URL")
    row = record["selected_row_identity"]
    if row is not None and (
        not isinstance(row, dict)
        or set(row) != ROW_IDENTITY_KEYS
        or any(not isinstance(value, str) or not value for value in row.values())
    ):
        raise ValueError("invalid selected row identity")
    parents = record["parent_artifact_ids"]
    if not isinstance(parents, list) or any(not _artifact_id(item) for item in parents):
        raise ValueError("invalid artifact parents")
    return record


def _artifact_id(value: object) -> bool:
    return isinstance(value, str) and value.startswith("sha256:") and _hash(value[7:])


def validate_parent_record(record: object) -> dict:
    if not isinstance(record, dict) or set(record) != PARENT_KEYS:
        raise ValueError("invalid parent record")
    if not _path(record["path"]) or not _hash(record["manifest_sha256"]):
        raise ValueError("invalid parent record path/hash")
    return record


def validate_run_manifest(
    manifest: object, *, run_id: str | None = None, complete: bool = True
) -> dict:
    if not isinstance(manifest, dict) or set(manifest) != RUN_KEYS:
        raise ValueError("invalid run manifest fields")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValueError("unsupported run manifest version")
    if not isinstance(manifest["status"], str) or manifest["status"] not in {
        "running",
        "success",
        "failed",
    }:
        raise ValueError("invalid run status")
    if complete and manifest["status"] != "success":
        raise ValueError("run is not successful")
    identity = manifest["run_id"]
    if (
        not isinstance(identity, str)
        or not RUN_ID.fullmatch(identity)
        or (run_id is not None and identity != run_id)
    ):
        raise ValueError("invalid run identity")
    if (
        not isinstance(manifest["command"], str)
        or manifest["command"] not in RUN_COMMANDS
        or not isinstance(manifest["arguments"], dict)
    ):
        raise ValueError("invalid command/arguments")
    expected_arguments = {
        "query": COMMON_ARGUMENTS | {"offline", "refresh"},
        "fetch": COMMON_ARGUMENTS | {"offline", "refresh", "query_run", "row"},
        "inspect": COMMON_ARGUMENTS | {"fits"},
        "replay": COMMON_ARGUMENTS | {"manifest"},
    }[manifest["command"]]
    arguments = manifest["arguments"]
    if set(arguments) != expected_arguments:
        raise ValueError("invalid command argument fields")
    if (
        arguments["workspace"] != "."
        or not _path(arguments["config"])
        or arguments["command"] != manifest["command"]
        or type(arguments["debug"]) is not bool
        or (
            arguments["run_id"] is not None
            and (
                not isinstance(arguments["run_id"], str)
                or not RUN_ID.fullmatch(arguments["run_id"])
            )
        )
    ):
        raise ValueError("invalid common command arguments")
    if manifest["command"] in {"query", "fetch"} and (
        type(arguments["offline"]) is not bool or type(arguments["refresh"]) is not bool
    ):
        raise ValueError("invalid cache command arguments")
    if manifest["command"] == "fetch" and (
        not _path(arguments["query_run"])
        or type(arguments["row"]) is not int
        or arguments["row"] < 0
    ):
        raise ValueError("invalid fetch selection arguments")
    if manifest["command"] == "inspect" and not _path(arguments["fits"]):
        raise ValueError("invalid inspect path argument")
    if manifest["command"] == "replay" and not _path(arguments["manifest"]):
        raise ValueError("invalid replay path argument")
    if not _time(manifest["started_at_utc"]) or not _hash(manifest["config_sha256"]):
        raise ValueError("invalid run time/config identity")
    status = manifest["status"]
    if status in {"success", "failed"} and not _time(manifest["finished_at_utc"]):
        raise ValueError("missing run completion time")
    if status == "running" and manifest["finished_at_utc"] is not None:
        raise ValueError("running run has finish time")
    if status == "success" and manifest["error_code"] is not None:
        raise ValueError("successful run has error code")
    if status == "running" and manifest["error_code"] is not None:
        raise ValueError("running run has error code")
    if status == "failed" and (
        not isinstance(manifest["error_code"], str) or not manifest["error_code"]
    ):
        raise ValueError("failed run missing error code")
    for key in ("inputs", "outputs", "parents", "warnings"):
        if not isinstance(manifest[key], list):
            raise TypeError(f"invalid {key}")
    for value in manifest["outputs"]:
        validate_output_record(value)
    if len({value["path"] for value in manifest["outputs"]}) != len(manifest["outputs"]):
        raise ValueError("duplicate output path")
    for value in manifest["inputs"]:
        validate_artifact_record(value)
    if len({value["artifact_id"] for value in manifest["inputs"]}) != len(manifest["inputs"]):
        raise ValueError("duplicate input artifact")
    for value in manifest["parents"]:
        validate_parent_record(value)
    if len({value["path"] for value in manifest["parents"]}) != len(manifest["parents"]):
        raise ValueError("duplicate parent run")
    if any(not isinstance(value, str) for value in manifest["warnings"]):
        raise ValueError("invalid warnings")
    if status == "success":
        paths = {value["path"] for value in manifest["outputs"]}
        required = {"config.json", "environment.json"}
        result = {"query.json"} if manifest["command"] == "query" else {"inspection.json"}
        if not required.issubset(paths) or not result.issubset(paths):
            raise ValueError("successful run missing required outputs")
        if manifest["command"] == "query":
            if manifest["parents"] or len(manifest["inputs"]) != 1:
                raise ValueError("query run must link one metadata artifact and no parent run")
            if manifest["inputs"][0]["kind"] != "metadata_csv":
                raise ValueError("query run input is not metadata CSV")
        if manifest["command"] == "fetch":
            if len(manifest["parents"]) != 1 or len(manifest["inputs"]) != 2:
                raise ValueError("fetch run must link query parent, metadata and FITS artifacts")
            kinds = {value["kind"] for value in manifest["inputs"]}
            if kinds != {"metadata_csv", "science_full"}:
                raise ValueError("fetch run has incomplete science artifact inputs")
    return manifest


def validate_fixture_manifest(manifest: object) -> dict:
    if not isinstance(manifest, dict) or set(manifest) != FIXTURE_KEYS:
        raise ValueError("invalid fixture manifest fields")
    if (
        type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or manifest["manifest_type"] != "fixture"
        or manifest["fixture"] != "ztf-science"
    ):
        raise ValueError("unsupported fixture manifest")
    for key in (
        "plan_sha256",
        "parent_sha256",
        "metadata_response_sha256",
        "fixture_builder_sha256",
    ):
        if not _hash(manifest[key]):
            raise ValueError(f"invalid fixture {key}")
    if (
        manifest["plan_id"] != "phase-00"
        or (
            manifest["query_manifest_sha256"] is not None
            and not _hash(manifest["query_manifest_sha256"])
        )
        or (
            manifest["query_config_sha256"] is not None
            and not _hash(manifest["query_config_sha256"])
        )
    ):
        raise ValueError("invalid fixture linkage")
    url = manifest["parent_url"]
    parsed_parent = urlsplit(url) if isinstance(url, str) else None
    if (
        parsed_parent is None
        or parsed_parent.scheme != "https"
        or parsed_parent.hostname != "irsa.ipac.caltech.edu"
        or parsed_parent.port not in (None, 443)
        or parsed_parent.username is not None
        or parsed_parent.password is not None
        or not parsed_parent.path.startswith("/ibe/data/ztf/products/sci/")
    ):
        raise ValueError("invalid fixture parent URL")
    if type(manifest["parent_size_bytes"]) is not int or manifest["parent_size_bytes"] <= 0:
        raise ValueError("invalid fixture parent size")
    row = manifest["metadata_row"]
    required_row = {
        "pid",
        "filefracday",
        "field",
        "ccdid",
        "qid",
        "filtercode",
        "imgtypecode",
        "obsdate",
        "obsjd",
        "exptime",
        "ra",
        "dec",
    }
    if (
        not isinstance(row, dict)
        or not required_row.issubset(row)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in row.items())
    ):
        raise ValueError("invalid selected metadata row")
    crop = manifest["crop"]
    if (
        not isinstance(crop, dict)
        or set(crop) != {"hdu", "x0", "y0", "width", "height", "operation"}
        or any(type(crop[key]) is not int for key in ("hdu", "x0", "y0", "width", "height"))
        or crop["hdu"] < 0
        or crop["x0"] < 0
        or crop["y0"] < 0
        or crop["width"] != 32
        or crop["height"] != 32
        or not isinstance(crop["operation"], str)
        or not crop["operation"]
    ):
        raise ValueError("invalid fixture crop")
    files = manifest["files"]
    if not isinstance(files, dict) or set(files) != {"science-32.fits", "metadata.csv"}:
        raise ValueError("invalid fixture files")
    for record in files.values():
        if (
            not isinstance(record, dict)
            or set(record) != {"sha256", "size_bytes"}
            or not _hash(record["sha256"])
            or type(record["size_bytes"]) is not int
            or record["size_bytes"] <= 0
        ):
            raise ValueError("invalid fixture file record")
    if not isinstance(manifest["attribution"], str) or not manifest["attribution"]:
        raise ValueError("fixture attribution is required")
    return manifest


def _source_files(root: Path) -> dict[str, str]:
    package_root = root / "src/indoria"
    if not package_root.is_dir():
        package_root = root if root.name == "indoria" else root / "indoria"
    paths = [
        *package_root.glob("**/*.py"),
        *root.glob("configs/*.toml"),
        root / "tools/build_phase00_fixture.py",
        root / "pyproject.toml",
        root / "uv.lock",
        root / ".python-version",
        root / ".gitignore",
    ]
    return {
        path.relative_to(root).as_posix(): sha256_file(path)[0]
        for path in sorted(paths)
        if path.is_file()
    }


def _code_root() -> Path:
    candidate = Path(__file__).resolve().parents[3]
    return (
        candidate
        if (candidate / "pyproject.toml").is_file()
        else Path(__file__).resolve().parents[1]
    )


def source_identity(root: Path) -> dict:
    hashes = _source_files(root)
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        head = None
        dirty = None
    return {
        "head": head,
        "dirty": dirty,
        "revision_status": "git" if head else "unavailable_not_git",
        "source_hashes": hashes,
        "source_digest": digest_json(hashes),
    }


def _config_snapshot(config, root: Path) -> dict:
    return {
        "plan_id": config.plan_id,
        "plan_sha256": config.plan_sha256,
        "paths": {
            key: getattr(config, key).relative_to(root).as_posix()
            for key in ("raw", "cache", "fixtures", "runs")
        },
        "query": config.query,
        "network": config.network,
    }


def _versions() -> dict[str, str]:
    packages = (
        "indoria-survey",
        "astropy",
        "astropy-iers-data",
        "numpy",
        "httpx",
        "httpcore",
        "pyerfa",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _validate_sidecars(run_path: Path, manifest: dict) -> dict:
    config = json.loads((run_path / "config.json").read_text())
    environment = json.loads((run_path / "environment.json").read_text())
    config_keys = {
        "original_config_sha256",
        "normalized_config_sha256",
        "plan_id",
        "plan_sha256",
        "normalized_config",
    }
    if (
        not isinstance(config, dict)
        or set(config) != config_keys
        or not _hash(config["original_config_sha256"])
        or not _hash(config["normalized_config_sha256"])
        or config["plan_id"] != "phase-00"
        or not _hash(config["plan_sha256"])
        or not isinstance(config["normalized_config"], dict)
        or digest_json(config["normalized_config"]) != config["normalized_config_sha256"]
        or config["normalized_config"].get("plan_id") != config["plan_id"]
        or config["normalized_config"].get("plan_sha256") != config["plan_sha256"]
    ):
        raise ValueError("invalid recorded config provenance")
    env_keys = {
        "python",
        "platform",
        "indoria_version",
        "dependency_versions",
        "source",
        "uv_lock_sha256",
        "plan_id",
        "plan_sha256",
        "original_config_sha256",
        "normalized_config_sha256",
    }
    if not isinstance(environment, dict) or set(environment) != env_keys:
        raise ValueError("invalid environment record fields")
    if any(
        not isinstance(environment[key], str) or not environment[key]
        for key in ("python", "platform", "indoria_version")
    ):
        raise ValueError("invalid environment identity")
    if environment["uv_lock_sha256"] is not None and not _hash(environment["uv_lock_sha256"]):
        raise ValueError("invalid uv.lock digest")
    versions = environment["dependency_versions"]
    if not isinstance(versions, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in versions.items()
    ):
        raise ValueError("invalid dependency version inventory")
    source = environment["source"]
    source_keys = {"head", "dirty", "revision_status", "source_hashes", "source_digest"}
    if not isinstance(source, dict) or set(source) != source_keys:
        raise ValueError("invalid source identity fields")
    if source["head"] is not None and (
        not isinstance(source["head"], str) or not re.fullmatch(r"[0-9a-f]{40,64}", source["head"])
    ):
        raise ValueError("invalid source Git HEAD")
    if source["dirty"] is not None and type(source["dirty"]) is not bool:
        raise ValueError("invalid source dirty flag")
    if source["revision_status"] not in {"git", "unavailable_not_git"}:
        raise ValueError("invalid source revision status")
    hashes = source["source_hashes"]
    if not isinstance(hashes, dict) or any(
        not _path(key) or not _hash(value) for key, value in hashes.items()
    ):
        raise ValueError("invalid source hash inventory")
    if not _hash(source["source_digest"]) or digest_json(hashes) != source["source_digest"]:
        raise ValueError("source inventory digest mismatch")
    for key in ("plan_id", "plan_sha256", "original_config_sha256", "normalized_config_sha256"):
        if environment[key] != config[key]:
            raise ValueError(f"environment/config {key} mismatch")
    return {"config": config, "environment": environment}


def environment_differences(environment: dict) -> list[str]:
    current = {
        "python": sys.version,
        "platform": platform.platform(),
        "indoria_version": __version__,
        "dependency_versions": _versions(),
        "uv_lock_sha256": sha256_file(_code_root() / "uv.lock")[0]
        if (_code_root() / "uv.lock").is_file()
        else None,
        "source": source_identity(_code_root()),
    }
    fields = ("python", "platform", "indoria_version", "dependency_versions", "uv_lock_sha256")
    differences = [
        f"{key}: recorded and current values differ"
        for key in fields
        if environment.get(key) != current[key]
    ]
    if environment.get("source", {}).get("source_digest") != current["source"]["source_digest"]:
        differences.append("source: recorded and current source inventories differ")
    return differences


def begin(root: Path, run: Path, config, command: str, arguments: dict) -> dict:
    run.mkdir(parents=True, exist_ok=False)
    snapshot = _config_snapshot(config, root)
    config_path = root / arguments.get("config", "configs/phase00.toml")
    original_hash = sha256_file(config_path)[0]
    normalized_hash = digest_json(snapshot)
    atomic_json(
        run / "config.json",
        {
            "original_config_sha256": original_hash,
            "normalized_config_sha256": normalized_hash,
            "plan_id": config.plan_id,
            "plan_sha256": config.plan_sha256,
            "normalized_config": snapshot,
        },
    )
    atomic_json(
        run / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "indoria_version": __version__,
            "dependency_versions": _versions(),
            "source": source_identity(_code_root()),
            "uv_lock_sha256": sha256_file(_code_root() / "uv.lock")[0]
            if (_code_root() / "uv.lock").is_file()
            else None,
            "plan_id": config.plan_id,
            "plan_sha256": config.plan_sha256,
            "original_config_sha256": original_hash,
            "normalized_config_sha256": normalized_hash,
        },
    )
    manifest = {
        "schema_version": 1,
        "status": "running",
        "run_id": run.name,
        "command": command,
        "arguments": arguments,
        "started_at_utc": utcnow(),
        "finished_at_utc": None,
        "config_sha256": sha256_file(run / "config.json")[0],
        "inputs": [],
        "outputs": [],
        "parents": [],
        "warnings": [],
        "error_code": None,
    }
    atomic_json(run / "manifest.json", manifest)
    validate_run_manifest(manifest, complete=False)
    return manifest


def finish(run: Path, manifest: dict, status: str, *, error_code=None) -> None:
    manifest.update(
        status=status,
        finished_at_utc=utcnow(),
        error_code=error_code,
        outputs=[
            {"path": path.name, "sha256": sha256_file(path)[0], "size_bytes": path.stat().st_size}
            for path in sorted(run.iterdir())
            if path.name not in {"manifest.json", "events.jsonl"} and path.is_file()
        ],
    )
    validate_run_manifest(manifest, run_id=run.name, complete=False)
    atomic_json(run / "manifest.json", manifest)


def artifact_record(
    path: Path,
    workspace: Path,
    *,
    kind: str,
    media_type: str,
    source_service: str | None = None,
    request_url: str | None = None,
    request_params: dict | None = None,
    retrieved_at_utc: str | None = None,
    request_evidence: dict | None = None,
    selected_row: dict | None = None,
    parent_ids: list[str] | None = None,
) -> dict:
    digest, size = sha256_file(path)
    return {
        "artifact_id": "sha256:" + digest,
        "sha256": digest,
        "size_bytes": size,
        "relative_path": path.resolve().relative_to(workspace.resolve()).as_posix(),
        "kind": kind,
        "media_type": media_type,
        "source_service": source_service,
        "request_url": request_url,
        "request_params": request_params,
        "retrieved_at_utc": retrieved_at_utc,
        "request_evidence": (
            {
                "request_url": request_evidence["request_url"],
                "canonical_params": request_evidence.get("canonical_params"),
                "request_key": request_evidence["request_key"],
                "cache_hit": request_evidence["cache_hit"],
                "source_service": request_evidence["source_service"],
                "response_url": request_evidence["url"],
                "status": request_evidence["status"],
                "response_headers": request_evidence["response_headers"],
                "retrieved_at_utc": request_evidence["retrieved_at_utc"],
                "attempts": request_evidence["attempts"],
            }
            if request_evidence
            else None
        ),
        "selected_row_identity": (
            {key: str(selected_row[key]) for key in ROW_IDENTITY_KEYS} if selected_row else None
        ),
        "parent_artifact_ids": parent_ids or [],
    }


def verify_artifact(artifact: dict, workspace: Path) -> Path:
    validate_artifact_record(artifact)
    path = (workspace / artifact["relative_path"]).resolve()
    path.relative_to(workspace.resolve())
    if sha256_file(path) != (artifact["sha256"], artifact["size_bytes"]):
        raise ValueError("input artifact mismatch")
    return path


def verify_manifest(path: Path, workspace: Path) -> dict:
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("unreadable manifest") from error
    manifest = validate_run_manifest(manifest, run_id=path.parent.name)
    run_path = path.parent.resolve()
    run_path.relative_to(workspace.resolve())
    outputs = {record["path"]: record for record in manifest["outputs"]}
    if manifest["config_sha256"] != outputs.get("config.json", {}).get("sha256"):
        raise ValueError("manifest config digest mismatch")
    for record in manifest["outputs"]:
        output = (run_path / record["path"]).resolve()
        output.relative_to(workspace.resolve())
        if sha256_file(output) != (record["sha256"], record["size_bytes"]):
            raise ValueError("manifest output mismatch")
    _validate_sidecars(run_path, manifest)
    for artifact in manifest["inputs"]:
        verify_artifact(artifact, workspace)
    return manifest
