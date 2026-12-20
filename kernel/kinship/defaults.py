#!/usr/bin/env python3
"""Pin-driven security defaults.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import Any

DEFAULTS = {
    "binding": False,
    "custodial": False,
    "model_pull": False,
    "mint": False,
    "socket": False,
    "rate": 0.05,
    "paper": True,
    "protocol": "goldend-osai-omega/1",
}

def secure_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Inject security defaults. Caller values win only if explicitly set."""
    out = dict(DEFAULTS)
    out.update(entry)
    # Hard locks
    out["model_pull"] = False
    out["mint"] = False
    out["socket"] = False
    out["protocol"] = "goldend-osai-omega/1"
    return out
