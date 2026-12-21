#!/usr/bin/env python3
"""Tiny-layer fixture from a stock research telemetry vector.
Protocol: goldend-osai-omega/1

Phase-0 only. Uses the local tiny trainer. No model pull.
Emits a Gaia receipt.
"""
from __future__ import annotations

from typing import Any

from kernel.train.tiny_trainer import train_tiny

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"


def train_from_signal(name: str, telemetry: list[float], label: list[float] | None = None) -> dict[str, Any]:
    if not telemetry:
        return {"ok": False, "reason": "empty_telemetry"}
    price = float(telemetry[0])
    target = label if label is not None else ([1.0, 0.0] if price >= 0 else [0.0, 1.0])
    x = (list(telemetry) + [0.0, 0.0, 0.0, 0.0])[:4]
    result = train_tiny(name, [(x, target)], hidden=8, steps=10)
    close = emit_receipt(f"stock_fixture name={name} ok={result.get('ok')}")
    result["gaia_close"] = close
    result["protocol"] = "goldend-osai-omega/1"
    result["model_pull"] = False
    return result
