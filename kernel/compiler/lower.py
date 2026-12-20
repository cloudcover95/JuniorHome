#!/usr/bin/env python3
"""Lowering from IR to trit-kernel op sequence.
Protocol: goldend-osai-omega/1

Phase-0: produces a deterministic op list and a close.
Does not replace the C kernel; it describes what the kernel should run.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from kernel.compiler.ir import validate_ir

def lower(ir: dict) -> dict[str, Any]:
    issues = validate_ir(ir)
    if issues:
        return {"ok": False, "issues": issues}

    ops = []
    for layer in ir.get("layers", []):
        ops.append({
            "op": "i2s_gemv",
            "in": layer.get("in"),
            "out": layer.get("out"),
            "name": layer.get("name", ""),
            "quant": ir.get("quant", "winsor_p95"),
        })
    if ir.get("vectors"):
        ops.append({"op": "tritvec_search", "count": len(ir["vectors"])})

    material = json.dumps({"name": ir["name"], "ops": ops, "pin": ir.get("pin", "")}, sort_keys=True)
    close = hashlib.sha256(material.encode()).hexdigest()[:16]

    return {
        "ok": True,
        "name": ir["name"],
        "ops": ops,
        "close": close,
        "backend": "junior_trit_mcp",
        "model_pull": False,
        "protocol": "goldend-osai-omega/1",
    }
