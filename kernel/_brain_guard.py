# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Zero-dependency stdlib shim for the top-level `brain` guard.

Extracted from ports/osai/mce.py (_ensure_top_level_brain, cf6626e) so package
initializers can bind repo-root brain/ without importing the heavy
ports.osai.mce bridge. Imports only sys, importlib, and pathlib.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _ensure_top_level_brain() -> None:
    """Guard: `brain` must be JuniorHome/brain, not ports/brain.

    ports/brain/__init__.py (MemSys palace) shadows top-level brain when
    ports/ precedes the repo root on sys.path, or when `brain` was already
    bound to it; it has no mce_contract / gaia_bus. Rebind
    sys.modules['brain'] to the repo-root package only in that case
    (ports.brain stays available under its own qualified name). When the
    top-level brain already resolves correctly this is a no-op.
    """
    repo_brain = Path(__file__).resolve().parents[1] / "brain"
    cur = sys.modules.get("brain")
    if cur is not None:
        cur_file = Path(getattr(cur, "__file__", "") or "")
        if repo_brain in cur_file.parents:
            return
    else:
        # Let normal resolution try first; only intervene if it shadows.
        try:
            spec = importlib.util.find_spec("brain")
        except (ImportError, ValueError):
            spec = None
        origin = Path(spec.origin) if spec and spec.origin else None
        if origin is not None and repo_brain in origin.parents:
            return
    spec = importlib.util.spec_from_file_location(
        "brain", repo_brain / "__init__.py",
        submodule_search_locations=[str(repo_brain)])
    if spec is None or spec.loader is None:
        raise ImportError(f"top-level brain package not found at {repo_brain}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["brain"] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        if cur is not None:
            sys.modules["brain"] = cur
        else:
            sys.modules.pop("brain", None)
        raise


# Additive alias: public name for the same stdlib-only guard (Pack 92).
ensure_top_level_brain = _ensure_top_level_brain
