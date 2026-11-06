import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap absent in test host")
def test_bubblewrap_hides_host_home_and_disables_network(tmp_path):
    b = shutil.which("bwrap")
    binds = ["--die-with-parent", "--unshare-net", "--ro-bind", "/usr", "/usr"]
    for p in ["/bin", "/lib", "/lib64", "/etc/ld.so.cache"]:
        if Path(p).exists():
            binds += ["--ro-bind", p, p]
    binds += [
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/home",
        "--dir",
        "/home/runner",
        "--setenv",
        "HOME",
        "/home/runner",
        "--",
    ]
    code = 'import pathlib,socket; assert not pathlib.Path("/home/aindoria/.ssh").exists(); s=socket.socket(); s.settimeout(1);\ntry: s.connect(("1.1.1.1",443)); raise AssertionError("network unexpectedly works")\nexcept OSError: pass'
    p = subprocess.run(
        [b, *binds, "/usr/bin/python3", "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert p.returncode == 0, p.stderr


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap absent in test host")
def test_phase03_runner_mounts_only_code_runtime_and_sanitized_bundle(tmp_path):
    from indoria.benchmark.sandbox import bwrap_command

    source = Path(__file__).resolve().parents[2]
    bundle = tmp_path / "bundle"
    output = tmp_path / "write-output"
    (bundle / "data").mkdir(parents=True)
    (bundle / "configs/phase02").mkdir(parents=True)
    (bundle / "runs").mkdir()
    output.mkdir()
    (bundle / "configs/phase02/detect-link.toml").write_text("[frozen]\n")
    (bundle / "data/derived").mkdir()
    (bundle / "data/derived/observation.json").write_text("{}\n")
    command = bwrap_command(
        bundle,
        output,
        source,
        str(source / ".venv/bin/python"),
        "configs/phase02/detect-link.toml",
        "data/derived/observation.json",
        "phase03-test-case",
    )
    separator = command.index("--")
    probe = r"""
import os, pathlib, socket
assert pathlib.Path('/app/src/indoria').is_dir()
assert pathlib.Path('/app/.venv/bin/python').exists()
assert pathlib.Path('/bundle/data/derived/observation.json').is_file()
assert not pathlib.Path('/app/.git').exists()
assert not pathlib.Path('/bundle/.git').exists()
assert not pathlib.Path('/home/aindoria').exists()
assert not any(k.lower().startswith(('truth', 'horizons', 'skybot')) for k in os.environ)
try:
    pathlib.Path('/bundle/data/derived/observation.json').write_text('tamper')
    raise AssertionError('sanitized input unexpectedly writable')
except OSError:
    pass
try:
    pathlib.Path('/input/data/derived/observation.json').write_text('tamper')
    raise AssertionError('input bundle unexpectedly writable')
except OSError:
    pass
s=socket.socket(); s.settimeout(1)
try:
    s.connect(('1.1.1.1', 443))
    raise AssertionError('network unexpectedly available')
except OSError:
    pass
pathlib.Path('/bundle/output/sandbox-proof.txt').write_text('writable output only')
"""
    p = subprocess.run(
        [*command[: separator + 1], "/app/.venv/bin/python", "-c", probe],
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    assert (output / "sandbox-proof.txt").read_text() == "writable output only"
    assert list((bundle / "runs").iterdir()) == []
