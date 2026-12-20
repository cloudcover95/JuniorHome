#!/usr/bin/env python3
"""Lower home.infer / home.workflow into trit / tritvec ops.
Protocol: goldend-osai-omega/1

Identity is preserved; only the concrete op changes.
"""
from __future__ import annotations

from typing import Any

from kernel.dialects.ops import trit_i2s_gemv, tritvec_search

def lower_home_infer(envelope: dict) -> list[dict[str, Any]]:
    """Turn a compiled envelope into a trit op sequence."""
    ops = []
    for layer in envelope.get("layers", []):
        ops.append(trit_i2s_gemv(
            name=layer.get("name", ""),
            in_f=layer.get("in", 0),
            out_f=layer.get("out", 0),
            quant=envelope.get("quant", "winsor_p95"),
        ))
    if envelope.get("vector_count", 0):
        ops.append(tritvec_search(query_hex="", k=5))
    return ops
