#!/usr/bin/env python3
"""JuniorDrive → cad adapter.
Protocol: goldend-osai-omega/1

Driving / robotics sim notes land under the cad runtime.
"""
from __future__ import annotations

from typing import Any

def sim_note(name: str, state: dict) -> dict[str, Any]:
    return {
        "runtime": "cad",
        "module": "drive",
        "name": name,
        "state": state,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
