"""Non-scientific harness-smoke payload. Imports only the standard library (never ``indoria``)."""

import json
import os
import signal
import socket
import sys
import time


def busy(seconds: float) -> None:
    start = time.process_time()
    while time.process_time() - start < seconds:
        pass


def touch(megabytes: int) -> bytearray:
    block = bytearray(megabytes * 1024 * 1024)
    for offset in range(0, len(block), 4096):
        block[offset] = 1
    return block


def connect(host: str, port: int) -> str:
    sock = socket.socket()
    sock.settimeout(2)
    try:
        sock.connect((host, port))
    except OSError as error:
        return f"blocked:{error.errno}"
    finally:
        sock.close()
    return "REACHED"


def main(mode: str, result: str, extra: str | None = None) -> None:
    data = {"mode": mode, "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0))}
    if mode == "load":
        mem = touch(64)
        kids = []
        for _ in range(2):
            pid = os.fork()
            if pid == 0:
                busy(1.0)
                os._exit(0)
            kids.append(pid)
        data["children"] = kids
        data["external_connect"] = connect("1.1.1.1", 53)
        busy(2.0)
        for pid in kids:
            os.waitpid(pid, 0)
        data["alloc_bytes"] = len(mem)
        time.sleep(1.0)  # keep the scope alive long enough for read-back sampling
    elif mode == "oom":
        pid = os.fork()
        if pid == 0:
            touch(128)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        data["child_signal"] = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
        time.sleep(2.0)
    elif mode == "linger":
        kids = []
        for _ in range(2):
            pid = os.fork()
            if pid == 0:
                time.sleep(120)
                os._exit(0)
            kids.append(pid)
        data["children"] = kids
        with open(result, "w") as stream:
            json.dump(data, stream)
        signal.pause()
    elif mode == "loopback":
        data["loopback_connect"] = connect("127.0.0.1", int(extra))
        time.sleep(0.5)
    with open(result, "w") as stream:
        json.dump(data, stream)


if __name__ == "__main__":
    main(*sys.argv[1:])
