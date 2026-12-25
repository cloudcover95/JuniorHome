# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""ports.brain: MemSys MSIS palace, Obsidian close-ledger, and 4B ternary brain harness."""

from . import brain_4b, memsys_palace, obsidian_ledger

__protocol__ = "goldend-osai-omega/1"
__all__ = ["__protocol__", "memsys_palace", "obsidian_ledger", "brain_4b"]
