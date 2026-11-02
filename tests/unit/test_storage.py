import multiprocessing

import pytest

from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import WriterLock, atomic_json, publish


def _process_holds_lock(workspace, acquired, release):
    with WriterLock(workspace):
        acquired.set()
        release.wait(8)


def test_writer_lock_excludes_second_writer(tmp_path):
    with WriterLock(tmp_path), pytest.raises(RuntimeError, match="workspace_busy"):
        WriterLock(tmp_path).__enter__()


def test_writer_lock_excludes_second_process(tmp_path):
    context = multiprocessing.get_context("spawn")
    acquired = context.Event()
    release = context.Event()
    process = context.Process(target=_process_holds_lock, args=(tmp_path, acquired, release))
    process.start()
    try:
        assert acquired.wait(5)
        with pytest.raises(RuntimeError, match="workspace_busy"), WriterLock(tmp_path):
            pass
    finally:
        release.set()
        process.join(8)
        if process.is_alive():
            process.terminate()
            process.join(3)
    assert process.exitcode == 0


def test_publish_is_content_addressed_and_no_clobber(tmp_path):
    temp = tmp_path / "x.part"
    temp.write_bytes(b"abc")
    import hashlib

    h = hashlib.sha256(b"abc").hexdigest()
    dest = publish(temp, tmp_path / "raw", h, "x.fits")
    assert sha256_file(dest) == (h, 3)
    temp.write_bytes(b"other")
    assert publish(temp, tmp_path / "raw", h, "x.fits") == dest and not temp.exists()


def test_atomic_json_roundtrip(tmp_path):
    import json

    p = tmp_path / "a/b.json"
    atomic_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
