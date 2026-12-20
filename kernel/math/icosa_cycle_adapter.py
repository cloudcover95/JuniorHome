#!/usr/bin/env python3
"""Thin adapters that expose the 3-cycle pack to JuniorLLM, OSai, and Terraforms.
Utility is limited to deterministic signatures and regression fixtures.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import Any

try:
    from kernel.math.icosa_trit import cycle_signature
except ImportError:
    from math.icosa_trit import cycle_signature  # type: ignore

def osai_audit_field() -> dict[str, Any]:
    """Optional geometric field for an OSai / Goldend receipt."""
    sig = cycle_signature()
    return {
        "field": "icosa_3cycle",
        "packs": [s["i2s_hex"] for s in sig],
        "phi": sig[0]["phi"],
        "note": "deterministic audit only; not a model weight",
    }

def juniorllm_cyclic_key() -> str:
    """Short cyclic key that can decorate a skill-pin or local note."""
    sig = cycle_signature()
    return "|".join(s["i2s_hex"][:8] for s in sig)

def terraforms_regression_fixture() -> dict[str, Any]:
    """Stable phase-0 fixture. Must always produce the same three packs."""
    return {
        "name": "icosa_3cycle_v1",
        "signature": cycle_signature(),
        "expected_vertex_count": 12,
        "expected_cycle_len": 3,
    }

if __name__ == "__main__":
    import json
    print(json.dumps({
        "osai": osai_audit_field(),
        "juniorllm_key": juniorllm_cyclic_key(),
        "terraforms": {"name": terraforms_regression_fixture()["name"]},
    }, indent=2))
