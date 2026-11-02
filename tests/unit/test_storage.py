import pytest

from indoria.provenance.hashing import sha256_file
from indoria.provenance.storage import WriterLock, atomic_json, publish


def test_writer_lock_excludes_second_writer(tmp_path):
    with WriterLock(tmp_path), pytest.raises(RuntimeError, match="workspace_busy"):
        WriterLock(tmp_path).__enter__()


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
