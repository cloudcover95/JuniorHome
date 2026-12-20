#!/usr/bin/env python3
"""Gaia-mesh receipt emitter for harness ticks.
Writes JSONL to ~/.juniorhome/gaia_mesh/ after successful kernel calls.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

MESH_DIR = Path.home() / ".juniorhome" / "gaia_mesh"
MESH_DIR.mkdir(parents=True, exist_ok=True)

def emit(note: str, prev: str = "", pack: bytes = b"") -> str:
    h = hashlib.sha256()
    h.update(prev.encode())
    h.update(pack)
    h.update(note.encode())
    close = h.hexdigest()[:16]
    receipt = {
        "protocol": "goldend-osai-omega/1",
        "rate": 0.05,
        "mint": False,
        "socket": False,
        "model_pull": False,
        "bind": "127.0.0.1",
        "ts": time.time(),
        "note": note,
        "close": close,
    }
    path = MESH_DIR / "trit_mcp_receipts.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(receipt) + "\n")
    return close

if __name__ == "__main__":
    print(emit("harness_tick_complete"))
