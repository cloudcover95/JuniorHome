#!/usr/bin/env python3
"""JuniorPython-Suite / JuniorPiThon → os adapter.
Protocol: goldend-osai-omega/1

Local Python tool registry and edge runtime notes land under the os runtime.
"""
from __future__ import annotations

from typing import Any

def tool_note(name: str, purpose: str) -> dict[str, Any]:
    return {
        "runtime": "os",
        "module": "python",
        "name": name,
        "purpose": purpose,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
