from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

from indoria.errors import IntegrityError
from indoria.provenance.hashing import sha256_file


class WriterLock:
    def __init__(self, workspace: Path):
        self.path = workspace / "data/.indoria-write.lock"
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as e:
            raise RuntimeError("workspace_busy") from e
        os.write(self.fd, json.dumps({"pid": os.getpid()}).encode())
        return self

    def __exit__(self, *_):
        if self.fd is not None:
            os.close(self.fd)
            self.path.unlink(missing_ok=True)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x") as f:
            f.write(
                json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def publish(temp: Path, root: Path, digest: str, name: str) -> Path:
    target = root / "sha256" / digest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target)[0] != digest:
            raise IntegrityError("content address corrupt")
        temp.unlink(missing_ok=True)
        return target
    os.link(temp, target)
    temp.unlink()
    return target


def request_key(url: str, params: dict | None) -> str:
    return hashlib.sha256(
        json.dumps([url, params], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
