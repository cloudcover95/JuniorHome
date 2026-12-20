#!/usr/bin/env python3
"""Group-wise (block) quantization adjacent to trit pack.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import List

def groupwise_trit(values: List[float], block: int = 64) -> List[int]:
    out: List[int] = []
    for i in range(0, len(values), block):
        chunk = values[i : i + block]
        gamma = sum(abs(x) for x in chunk) / max(len(chunk), 1)
        thresh = 0.5 * gamma if gamma >= 1e-9 else 0.0
        for x in chunk:
            if thresh == 0.0:
                out.append(0)
            elif x > thresh:
                out.append(1)
            elif x < -thresh:
                out.append(-1)
            else:
                out.append(0)
    return out
