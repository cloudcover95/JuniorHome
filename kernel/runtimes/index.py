#!/usr/bin/env python3
"""Six Home runtimes plus stock research consumer.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

RUNTIMES = ("vault", "media", "notes", "stock", "cad", "os")

CONSUMERS = {
    "stock": "kernel/stock/consume_research.py",
    "cad": "kernel/engines/drive_adapter.py",
    "notes": "kernel/tritvec/",
    "os": "kernel/engines/python_adapter.py",
}


def list_runtimes() -> dict:
    return {
        "runtimes": list(RUNTIMES),
        "consumers": CONSUMERS,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
        "paper_default": True,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(list_runtimes(), indent=2))
