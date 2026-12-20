#!/usr/bin/env python3
"""Icosahedron golden-rectangle trit-pack inference math.
Protocol: goldend-osai-omega/1

Three orthogonal 1×Φ rectangles generate the 12 vertices of a regular icosahedron.
A 120° rotation about a 3-fold axis cycles the rectangles.
Coordinates are Winsor-P95 packed into I2_S for trit-pack workflows.
"""
from __future__ import annotations

import math
from typing import List, Tuple

PHI = (1.0 + math.sqrt(5.0)) / 2.0  # Φ

def golden_rectangles() -> List[List[Tuple[float, float, float]]]:
    """Three orthogonal golden rectangles. 12 corners = icosahedron vertices."""
    # Rectangle 1: xy plane, sides 1 and Φ
    r1 = [
        (0.0, 1.0, PHI),
        (0.0, 1.0, -PHI),
        (0.0, -1.0, PHI),
        (0.0, -1.0, -PHI),
    ]
    # Rectangle 2: yz plane
    r2 = [
        (1.0, PHI, 0.0),
        (1.0, -PHI, 0.0),
        (-1.0, PHI, 0.0),
        (-1.0, -PHI, 0.0),
    ]
    # Rectangle 3: zx plane
    r3 = [
        (PHI, 0.0, 1.0),
        (-PHI, 0.0, 1.0),
        (PHI, 0.0, -1.0),
        (-PHI, 0.0, -1.0),
    ]
    return [r1, r2, r3]

def rotate_3fold(p: Tuple[float, float, float], turns: int = 1) -> Tuple[float, float, float]:
    """120° rotation about the (1,1,1) 3-fold axis. Cycles the three rectangles."""
    x, y, z = p
    for _ in range(turns % 3):
        x, y, z = y, z, x
    return (x, y, z)

def all_vertices() -> List[Tuple[float, float, float]]:
    verts = []
    for rect in golden_rectangles():
        verts.extend(rect)
    return verts

def winsor_p95_i2s(values: List[float]) -> dict:
    """Stdlib Winsor-P95 → trit → I2_S hex."""
    vals = list(values)
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    n = len(vals)
    if n == 0:
        return {"gamma": 0.0, "i2s_hex": "", "active": 0}
    abs_sorted = sorted(abs(v) for v in vals)
    cap = abs_sorted[int((n - 1) * 0.95)]
    gamma = sum(min(abs(v), cap) for v in vals) / float(n)
    packed = bytearray(n // 4)
    active = 0
    if gamma >= 1e-9:
        thresh = 0.5 * gamma
        for b in range(n // 4):
            acc = 0
            for k in range(4):
                x = max(-cap, min(cap, vals[(b << 2) + k]))
                code = 1 if x > thresh else (2 if x < -thresh else 0)
                if code:
                    active += 1
                acc |= code << (k << 1)
            packed[b] = acc
    return {"gamma": round(gamma, 6), "i2s_hex": bytes(packed).hex(), "active": active}

def icosa_trit_pack(turns: int = 0) -> dict:
    """Rotate the icosahedron by `turns` × 120° and pack all coordinates into I2_S."""
    verts = all_vertices()
    rotated = [rotate_3fold(v, turns) for v in verts]
    flat = [c for v in rotated for c in v]
    pack = winsor_p95_i2s(flat)
    pack["turns"] = turns % 3
    pack["vertex_count"] = len(verts)
    pack["phi"] = round(PHI, 6)
    return pack

def cycle_signature() -> list[dict]:
    """Full 3-cycle of the 3-fold symmetry, each packed."""
    return [icosa_trit_pack(t) for t in range(3)]

if __name__ == "__main__":
    import json
    print(json.dumps(cycle_signature(), indent=2))
