from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import httpx

from indoria.errors import ArchiveError, IntegrityError, OfflineError
from indoria.provenance.hashing import sha256_file


class ArchiveClient:
    def __init__(
        self,
        workspace: Path,
        raw: Path,
        cache: Path,
        *,
        user_agent: str,
        attempts: int = 3,
        interval: float = 1,
        timeout: float = 60,
        max_bytes: int = 2_097_152,
    ):
        self.workspace, self.raw, self.cache = workspace, raw, cache
        self.user_agent, self.attempts, self.interval, self.timeout, self.max_bytes = (
            user_agent,
            attempts,
            interval,
            timeout,
            max_bytes,
        )

    async def get(
        self,
        url: str,
        params: dict[str, str] | None = None,
        *,
        offline: bool = False,
        refresh: bool = False,
    ) -> tuple[Path, str, int]:
        key = hashlib.sha256(
            json.dumps([url, params], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        index = self.cache / f"{key}.json"
        if index.exists() and not refresh:
            record = json.loads(index.read_text())
            p = self.workspace / record["path"]
            h, n = sha256_file(p)
            if h != record["sha256"] or n != record["size_bytes"]:
                raise IntegrityError("cached artifact failed integrity check")
            return p, h, n
        if offline:
            raise OfflineError("offline cache miss")
        deadline = time.monotonic() + self.timeout
        last = None
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(20, connect=10),
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"},
        ) as client:
            for attempt in range(self.attempts):
                temp = self.raw / f".{uuid.uuid4().hex}.part"
                temp.parent.mkdir(parents=True, exist_ok=True)
                try:
                    async with asyncio.timeout(max(0.01, deadline - time.monotonic())):
                        async with client.stream("GET", url, params=params) as response:
                            if response.status_code in (408, 429, 500, 502, 503, 504):
                                raise httpx.HTTPStatusError(
                                    "retryable status", request=response.request, response=response
                                )
                            response.raise_for_status()
                            h = hashlib.sha256()
                            size = 0
                            with temp.open("wb") as out:
                                async for chunk in response.aiter_bytes():
                                    size += len(chunk)
                                    if size > self.max_bytes:
                                        raise IntegrityError("response exceeds byte limit")
                                    h.update(chunk)
                                    out.write(chunk)
                                out.flush()
                                os.fsync(out.fileno())
                    digest = h.hexdigest()
                    suffix = Path(url.split("?")[0]).name or "response.bin"
                    target = self.raw / "sha256" / digest / suffix
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if sha256_file(target) != (digest, size):
                            raise IntegrityError("content address collision/corruption")
                        temp.unlink()
                    else:
                        os.rename(temp, target)
                    relative = target.relative_to(self.workspace).as_posix()
                    index.parent.mkdir(parents=True, exist_ok=True)
                    tmp = index.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps(
                            {"path": relative, "sha256": digest, "size_bytes": size}, sort_keys=True
                        )
                        + "\n"
                    )
                    os.replace(tmp, index)
                    return target, digest, size
                except (httpx.HTTPError, TimeoutError) as exc:
                    last = exc
                    if temp.exists():
                        temp.unlink()
                    if attempt + 1 >= self.attempts or time.monotonic() >= deadline:
                        break
                    await asyncio.sleep(min(2**attempt, max(0, deadline - time.monotonic())))
                except BaseException:
                    if temp.exists():
                        temp.unlink()
                    raise
        raise ArchiveError(f"archive request failed: {type(last).__name__}") from last
