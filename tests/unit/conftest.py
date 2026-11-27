"""Shared unit-test isolation.

The canonical attempt-ledger root (revision 7) is fixed per account in production. Every test redirects the module
attribute to a per-test temporary directory so no test ever reads or writes the real account's attempt ledgers.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_attempt_ledger_root(tmp_path_factory, monkeypatch):
    from indoria.discovery import governance

    root = tmp_path_factory.mktemp("attempt-ledgers")
    monkeypatch.setattr(governance, "LEDGER_ROOT", root)
    yield root
