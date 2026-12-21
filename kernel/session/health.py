#!/usr/bin/env python3
"""Local health snapshot. No network server.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from kernel.session.manifest import manifest
from kernel.ui.stock_viewport.status import snapshot


def health() -> dict:
    return {
        "manifest": manifest(),
        "stock": snapshot(),
        "ok": True,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(health(), indent=2))
