# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""osai bridge for ports.brain (JuniorFetch, MemSys MSIS, Obsidian close-ledger, 4B brain)."""
from __future__ import annotations

from typing import Any, Dict

from ports.brain import brain_4b, memsys_palace, obsidian_ledger


def overview() -> Dict[str, Any]:
    return brain_4b.overview()


def budget_4b(target: str = "junior_bitnet_4b") -> Dict[str, Any]:
    return brain_4b.architecture_budget(target=target)


def pipeline_selftest() -> Dict[str, Any]:
    return brain_4b.run_end_to_end_brain_test()


def memsys_selftest() -> Dict[str, Any]:
    return memsys_palace.selftest()


def obsidian_selftest() -> Dict[str, Any]:
    return obsidian_ledger.selftest()
