from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from indoria.provenance.hashing import sha256_file

from .schemas import contained_path, validate_request


class BaselineProcessError(RuntimeError):
    """An isolated OCI baseline process failed or returned invalid output."""


def oci_engine() -> str:
    for name in ("docker", "podman"):
        executable = shutil.which(name)
        if executable:
            return executable
    raise BaselineProcessError("OCI engine unavailable; install Docker or Podman")


def image_identity(engine: str, image: str) -> str:
    result = subprocess.run(
        [engine, "image", "inspect", "--format", "{{.Id}}", image],
        check=True,
        capture_output=True,
        text=True,
    )
    identity = result.stdout.strip()
    if not identity.startswith("sha256:"):
        raise BaselineProcessError("OCI image has no immutable image ID")
    return identity


def build_image(root: Path, baseline: str, image: str, *, network: bool) -> str:
    engine = oci_engine()
    context = root / "baselines" / baseline
    dockerfile = context / "Dockerfile"
    if not dockerfile.is_file():
        raise BaselineProcessError(f"missing {dockerfile}")
    command = [engine, "build", "--pull=false", "--tag", image, str(context)]
    if not network:
        command[2:2] = ["--network=none"]
    subprocess.run(command, cwd=root, check=True)
    return image_identity(engine, image)


def run_request(
    root: Path,
    run_dir: Path,
    request_path: Path,
    *,
    image: str,
    timeout_seconds: int,
) -> tuple[list[dict], dict, str]:
    request = validate_request(json.loads(request_path.read_text()))
    for item in request["inputs"]:
        input_path = contained_path(root, item["path"])
        if sha256_file(input_path) != (item["sha256"], item["size_bytes"]):
            raise BaselineProcessError(f"input identity mismatch: {item['input_id']}")
    for artifact in request["model"]["artifacts"]:
        artifact_path = contained_path(root, artifact["path"])
        if sha256_file(artifact_path) != (artifact["sha256"], artifact["size_bytes"]):
            raise BaselineProcessError(f"model artifact identity mismatch: {artifact['path']}")
    engine = oci_engine()
    identity = image_identity(engine, image)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_rel = request["output_path"]
    if "/" in output_rel or output_rel in {".", ".."}:
        raise BaselineProcessError("container output must be a file at output root")
    workspace_mount = f"type=bind,src={root.resolve()},dst=/workspace,readonly"
    try:
        with tempfile.TemporaryDirectory(prefix="indoria-baseline-output-") as temporary_output:
            output_directory = Path(temporary_output)
            output_mount = f"type=bind,src={output_directory.resolve()},dst=/output"
            command = [
                engine,
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=512",
                "--memory=8g",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--mount",
                workspace_mount,
                "--mount",
                output_mount,
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=256m",
                image,
                "/workspace/" + request_path.resolve().relative_to(root.resolve()).as_posix(),
                "/output/" + output_rel,
            ]
            try:
                completed = subprocess.run(
                    command,
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                raise BaselineProcessError("baseline deadline exceeded") from error
            if completed.returncode != 0:
                detail = completed.stderr[-4000:] or completed.stdout[-4000:]
                raise BaselineProcessError(
                    f"baseline container exited {completed.returncode}: {detail}"
                )
            expected_outputs = {output_rel, "benchmark.json", "container-environment.json"}
            output_entries = list(output_directory.iterdir())
            actual_outputs = {path.name for path in output_entries}
            if actual_outputs != expected_outputs:
                raise BaselineProcessError(
                    f"baseline output files differ from expected set: {sorted(actual_outputs)}"
                )
            if any(path.is_symlink() or not path.is_file() for path in output_entries):
                raise BaselineProcessError("baseline output directory contains a non-file entry")
            if any((run_dir / name).exists() for name in expected_outputs):
                raise BaselineProcessError("run directory already contains a model output")
            for name in sorted(expected_outputs):
                shutil.copyfile(output_directory / name, run_dir / name)
    except OSError as error:
        raise BaselineProcessError(f"baseline output publication failed: {error}") from error
    output = run_dir / output_rel
    if not output.is_file():
        raise BaselineProcessError("baseline container did not produce prediction JSONL")
    from .schemas import validate_prediction

    predictions = [
        validate_prediction(json.loads(line))
        for line in output.read_text().splitlines()
        if line.strip()
    ]
    expected_ids = {item["input_id"] for item in request["inputs"]}
    if request["task"] == "deepstreaks_branches":
        expected = {
            (input_id, branch) for input_id in expected_ids for branch in ("rb", "sl", "kd")
        }
        actual = {(item["input_id"], item["branch"]) for item in predictions}
        if actual != expected:
            raise BaselineProcessError("DeepStreaks output IDs/branches do not match request")
    elif {item["input_id"] for item in predictions} != expected_ids:
        raise BaselineProcessError("output IDs do not match request")
    if any(
        item["task_id"] != request["task_id"] or item["batch_id"] != request["batch_id"]
        for item in predictions
    ):
        raise BaselineProcessError("output task/batch identity mismatch")
    evidence = {
        "argv": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "image_id": identity,
        "network": "none",
    }
    return predictions, evidence, identity
