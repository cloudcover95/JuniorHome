#!/usr/bin/env python3
"""Ingest a JuniorStock research pack into tritvec.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import Any

try:
    from kernel.tritvec.db import insert as tritvec_insert
except ImportError:
    def tritvec_insert(vec_hex, meta=None, source="stock"):
        return {"skipped": True}

def ingest(signal: dict[str, Any]) -> dict[str, Any]:
    pack = signal.get("pack") or {}
    hexpack = pack.get("i2s_hex", "")
    meta = {
        "asset_id": signal.get("asset_id"),
        "asset_type": signal.get("asset_type"),
        "side": signal.get("side"),
        "runtime": "stock",
        "paper": True,
    }
    row = tritvec_insert(hexpack, meta=meta, source="juniorstock")
    return {"ok": True, "tritvec": row, "protocol": "goldend-osai-omega/1", "model_pull": False}
