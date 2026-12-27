# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""web3node package: bind repo-root `brain/` before submodules import `brain.*`.

Reuses the existing guard in
ports/osai/mce.py (_ensure_top_level_brain). No-op when `brain` already
resolves to repo-root `brain/`; `ports.brain` stays importable.
"""
from __future__ import annotations

from ports.osai.mce import _ensure_top_level_brain  # noqa: E402

_ensure_top_level_brain()
