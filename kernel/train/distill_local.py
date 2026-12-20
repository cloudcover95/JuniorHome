#!/usr/bin/env python3
"""Distill / convert a small checkpoint already on disk into tritvec vault.
Protocol: goldend-osai-omega/1

Reads a local JSON or simple weight list. Does not download.
Packs into I2_S and inserts into the tritvec workflow.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from kernel.tritvec.db import insert as tritvec_insert
except ImportError:
    def tritvec_insert(vec_hex, meta=None, source="distill"):
        return {"skipped": True}

def _winsor_pack(values: list[float]) -> str:
    vals = list(values)
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    n = len(vals)
    if n == 0:
        return ""
    abs_sorted = sorted(abs(v) for v in vals)
    cap = abs_sorted[int((n - 1) * 0.95)]
    gamma = sum(min(abs(v), cap) for v in vals) / float(n)
    packed = bytearray(n // 4)
    if gamma >= 1e-9:
        thresh = 0.5 * gamma
        for b in range(n // 4):
            acc = 0
            for k in range(4):
                x = max(-cap, min(cap, vals[(b << 2) + k]))
                code = 1 if x > thresh else (2 if x < -thresh else 0)
                acc |= code << (k << 1)
            packed[b] = acc
    return bytes(packed).hex()

def distill_checkpoint(path: str, name: str = "local_ckpt") -> dict[str, Any]:
    """Convert a local checkpoint file into tritvec entries.

    Accepts:
      - JSON list of floats
      - JSON dict with a "weights" list
    No network. File must already be on disk.
    """
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "reason": "file_not_found", "path": path}
    try:
        raw = json.loads(p.read_text())
    except Exception as e:
        return {"ok": False, "reason": f"parse_error: {e}"}

    if isinstance(raw, list):
        weights = [float(x) for x in raw]
    elif isinstance(raw, dict) and "weights" in raw:
        weights = [float(x) for x in raw["weights"]]
    else:
        return {"ok": False, "reason": "unsupported_format"}

    hexpack = _winsor_pack(weights)
    tritvec_insert(hexpack, meta={"name": name, "source": "local_distill", "n": len(weights)}, source="distill")
    return {
        "ok": True,
        "name": name,
        "n": len(weights),
        "i2s_bytes": len(hexpack) // 2,
        "model_pull": False,
        "protocol": "goldend-osai-omega/1",
    }
