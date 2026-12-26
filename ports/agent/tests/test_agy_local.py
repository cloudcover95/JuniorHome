"""Tests for ports.agent.agy_local selftest hermeticity.

Regression: VM make gate failed `assert "JuniorHome" in fb["text"]`
because fallback text is ambient workspace content (semantic-search
hits / repo listing), which need not mention "JuniorHome" in a suite
bundle or any non-operator layout. Selftest must pass regardless of
the ambient JUNIORCLOUD_WORKSPACE and must restore it afterwards.
Protocol goldend-osai-omega/1, rate 0.05, loopback only, flags false.
"""
from __future__ import annotations

import os

from ports.agent import agy_local


def test_selftest_passes_with_foreign_empty_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("JUNIORCLOUD_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("JUNIORCLOUD", str(tmp_path))
    out = agy_local.selftest()
    assert out["protocol"] == "goldend-osai-omega/1"
    assert out["selftest"] == "PASS"
    assert out["preflight_and_trit_fallback_verified"] is True
    assert out["model_pull"] is False
    # Ambient env restored, not leaked as the pinned repo root.
    assert os.environ["JUNIORCLOUD_WORKSPACE"] == str(tmp_path)
    assert os.environ["JUNIORCLOUD"] == str(tmp_path)


def test_selftest_passes_with_workspace_env_unset(monkeypatch):
    monkeypatch.delenv("JUNIORCLOUD_WORKSPACE", raising=False)
    monkeypatch.delenv("JUNIORCLOUD", raising=False)
    out = agy_local.selftest()
    assert out["selftest"] == "PASS"
    assert "JUNIORCLOUD_WORKSPACE" not in os.environ
    assert "JUNIORCLOUD" not in os.environ
