#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Six JuniorHome Runtimes & 12-Engine Rail Index."""
from __future__ import annotations

import json
from typing import Any, Dict

from kernel.engines import ENGINE_RAILS

RUNTIMES = ("vault", "media", "notes", "stock", "cad", "os")

CONSUMERS = {
    "vault": "kernel/engines/sovereign_execution_bus.py",
    "media": "kernel/engines/vision_text_engine.py",
    "notes": "ports/brain/memsys_palace.py",
    "stock": "kernel/engines/universal_asset_atml_rail.py",
    "cad": "kernel/engines/drive_adapter.py",
    "os": "kernel/engines/python_adapter.py",
}


def list_runtimes() -> Dict[str, Any]:
    return {
        "runtimes": list(RUNTIMES),
        "consumers": dict(CONSUMERS),
        "engine_rails": dict(ENGINE_RAILS),
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
        "paper_default": True,
    }


if __name__ == "__main__":
    print(json.dumps(list_runtimes(), indent=2))
