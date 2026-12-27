# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorOS userspace overlay helpers (vmlinuz=False, iso=False, 127.0.0.1 only)."""
from __future__ import annotations

__protocol__ = "goldend-osai-omega/1"
__overlay__ = True
__vmlinuz__ = False
__iso__ = False

# Additive: bind repo-root brain/ before junioros submodules import brain.*
# (reuses ports/osai/mce.py _ensure_top_level_brain).
from ports.osai.mce import _ensure_top_level_brain  # noqa: E402

_ensure_top_level_brain()
