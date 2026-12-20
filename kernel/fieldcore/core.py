#!/usr/bin/env python3
"""Modernized FieldCore.
Protocol: goldend-osai-omega/1

n=32, cap=64, backend=trit-energy.
Aligned with current trit pack, Gaia receipts, pin defaults, and layer stack.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from kernel.kinship.defaults import secure_entry

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

N = 32
CAP = 64
BACKEND = "trit-energy"

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain" / "fieldcore"
VAULT.mkdir(parents=True, exist_ok=True)

def _winsor_pack(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values][:CAP]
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

def tick(values: Sequence[float], runtime: str = "os", pin: str = "") -> dict[str, Any]:
    """One FieldCore tick. Packs up to CAP values, emits receipt."""
    pack = _winsor_pack(list(values)[:N] if len(values) > N else values)
    entry = secure_entry({
        "type": "fieldcore_tick",
        "ts": time.time(),
        "n": N,
        "cap": CAP,
        "backend": BACKEND,
        "runtime": runtime,
        "pin": pin,
        "gamma": pack["gamma"],
        "active": pack["active"],
        "i2s_hex": pack["i2s_hex"],
    })
    close = emit_receipt(f"fieldcore_tick runtime={runtime} active={pack['active']}")
    entry["gaia_close"] = close
    path = VAULT / f"tick_{int(time.time()*1000)}.json"
    path.write_text(json.dumps(entry))
    return entry

def status() -> dict[str, Any]:
    return {
        "n": N,
        "cap": CAP,
        "backend": BACKEND,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
