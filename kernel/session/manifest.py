#!/usr/bin/env python3
"""Local session manifest for the Linux AI OS target.
Protocol: goldend-osai-omega/1

Does not boot an image. Records the session contract.
"""
from __future__ import annotations

from kernel.runtimes.orchestrator import session


def manifest() -> dict:
    snap = session()
    return {
        "session": "JuniorHome",
        "os_image": False,
        "bind": "127.0.0.1",
        "envelope_w": 45,
        "runtimes": [r["runtime"] for r in snap["runtimes"]],
        "paper_default": True,
        "model_pull": False,
        "protocol": "goldend-osai-omega/1",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(manifest(), indent=2))
