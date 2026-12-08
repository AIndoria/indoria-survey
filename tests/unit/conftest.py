"""Shared unit-test isolation.

The canonical attempt-ledger root (revision 7) is fixed per account in production. Every test redirects the module
attribute to a per-test temporary directory so no test ever reads or writes the real account's attempt ledgers.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True, scope="session")
def _session_isolated_attempt_ledger_root(tmp_path_factory):
    """Module- and session-scoped fixtures run before the per-test redirect below; they must not see the real account ledgers
    either (a consumed prospective attempt there makes every synthetic freeze fail the consumed-observation exclusion check)."""
    from indoria.discovery import governance

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(governance, "LEDGER_ROOT", tmp_path_factory.mktemp("attempt-ledgers-session"))
        yield


@pytest.fixture(autouse=True)
def _isolated_attempt_ledger_root(tmp_path_factory, monkeypatch):
    from indoria.discovery import governance

    root = tmp_path_factory.mktemp("attempt-ledgers")
    monkeypatch.setattr(governance, "LEDGER_ROOT", root)
    yield root
