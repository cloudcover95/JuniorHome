#!/usr/bin/env python3
"""Per-channel scale quantization adjacent to trit pack.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import List

def per_channel_gamma(matrix: List[List[float]]) -> List[float]:
    """One absmean-style gamma per output row."""
    gammas = []
    for row in matrix:
        if not row:
            gammas.append(0.0)
            continue
        gammas.append(sum(abs(x) for x in row) / len(row))
    return gammas

def quantize_row(row: List[float], gamma: float) -> List[int]:
    if gamma < 1e-9:
        return [0] * len(row)
    thresh = 0.5 * gamma
    return [1 if x > thresh else (-1 if x < -thresh else 0) for x in row]
