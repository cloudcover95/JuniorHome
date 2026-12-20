#!/usr/bin/env python3
"""Core trit types and packing for Trit MCP Kernel (Phase 0).
Winsor-P95 -> trit {-1,0,1} -> I2_S hex.
Stdlib only. No external deps.
"""
from __future__ import annotations

import binascii
from typing import List, Tuple

PROTOCOL_ID = "goldend-osai-omega/1"

def winsor_p95_i2s(values: List[float], percentile: float = 95.0) -> Tuple[List[int], float, str]:
    """Canonical JuniorCloud wire pack: Winsor-P95 -> trit {-1,0,1} -> I2_S hex."""
    n = len(values)
    if n == 0:
        return [], 0.0, ""
    abs_sorted = sorted(abs(v) for v in values)
    tau = abs_sorted[min(n - 1, int((percentile / 100.0) * (n - 1)))]
    gamma = (sum(min(abs(v), tau) for v in values) / n) + 1e-7
    inv = 1.0 / gamma
    trits = [max(-1, min(1, int(round(v * inv)))) for v in values]
    packed = bytearray((n + 3) // 4)
    for idx, i in enumerate(range(0, n, 4)):
        b = 0
        for shift, t in enumerate(trits[i : i + 4]):
            code = 0 if t < 0 else (2 if t > 0 else 1)
            b |= (code & 0x03) << (shift * 2)
        packed[idx] = b
    return trits, round(gamma, 6), binascii.hexlify(packed).decode("ascii")

def trit_axis(v: float, lo: float = -0.2, hi: float = 0.2) -> int:
    if v < lo:
        return -1
    if v > hi:
        return 1
    return 0
