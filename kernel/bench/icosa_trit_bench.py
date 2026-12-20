#!/usr/bin/env python3
"""Bench the icosahedron trit-pack math against the training phase gate,
emit a Gaia receipt, and call the JuniorHome utility feedback hook.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

try:
    from kernel.math.icosa_trit import cycle_signature
except ImportError:
    from math.icosa_trit import cycle_signature  # type: ignore

try:
    from kernel.bench.prototype_test_bench import training_phase_gate
except ImportError:
    def training_phase_gate(phase: int = 0) -> dict:
        return {"phase": phase, "status": "local_ok"}

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

try:
    from kernel.hooks.utility_feedback import hook
except ImportError:
    def hook(source, status, detail=None, runtime=None):
        return {"skipped": True}

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
MESH.mkdir(parents=True, exist_ok=True)
LOG = MESH / "icosa_trit_bench.jsonl"

def run() -> dict:
    sig = cycle_signature()
    phase = training_phase_gate(0)
    result = {
        "ts": time.time(),
        "protocol": "goldend-osai-omega/1",
        "icosa_cycle": sig,
        "training_phase": phase,
        "monitor": "juniorhome_node",
    }
    close = emit_receipt(f"icosa_trit_bench turns=3 phase={phase['phase']}")
    result["gaia_close"] = close

    # Feedback into JuniorHome utility + Obsidian icosa group
    hook("icosa_trit", "cycle_complete", {"turns": 3, "close": close, "phase": phase["phase"]})

    with LOG.open("a") as f:
        f.write(json.dumps(result) + "\n")
    return result

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
