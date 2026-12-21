#!/usr/bin/env python3
"""Tiny-layer fixture from a stock research telemetry vector.
Protocol: goldend-osai-omega/1

Phase-0 only. Uses the local tiny trainer. No model pull.
"""
from __future__ import annotations

from typing import Any

from kernel.train.tiny_trainer import train_tiny


def train_from_signal(name: str, telemetry: list[float], label: list[float] | None = None) -> dict[str, Any]:
    """One-step fixture. label defaults to a 2-class one-hot from the sign of price."""
    if not telemetry:
        return {"ok": False, "reason": "empty_telemetry"}
    price = float(telemetry[0])
    target = label if label is not None else ([1.0, 0.0] if price >= 0 else [0.0, 1.0])
    # Pad input to a small fixed width for the trainer
    x = (list(telemetry) + [0.0, 0.0, 0.0, 0.0])[:4]
    return train_tiny(name, [(x, target)], hidden=8, steps=10)
