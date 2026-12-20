#!/usr/bin/env python3
"""End-to-end compiler pipeline: IR → lower → receipt.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from kernel.compiler.ir import make_ir
from kernel.compiler.lower import lower

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
COMPILED = VAULT / "compiler"
COMPILED.mkdir(parents=True, exist_ok=True)

def compile_workflow(
    name: str,
    layers: list[dict],
    quant: str = "winsor_p95",
    vectors: list[dict] | None = None,
    pin: str = "",
) -> dict:
    ir = make_ir(name, layers, quant, vectors, pin)
    lowered = lower(ir)
    if not lowered.get("ok"):
        return lowered

    receipt_close = emit_receipt(f"compiler_emit name={name} close={lowered['close']}")
    result = {
        "ts": time.time(),
        "ir": ir,
        "lowered": lowered,
        "gaia_close": receipt_close,
        "protocol": "goldend-osai-omega/1",
    }
    path = COMPILED / f"{name}_{lowered['close']}.json"
    path.write_text(json.dumps(result, indent=2))
    return result
