#!/usr/bin/env python3
"""Prototype test bench.
Protocol: goldend-osai-omega/1

Unifies:
  - Gaia mesh consensus
  - web3node / JuniorStock math inference stubs (ternary / CRT-style signals)
  - Training-pipeline phase gate (phase 0 / small phase 1)

All local. No model pull. Emits Gaia receipts.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

try:
    from kernel.gaia.mesh_consensus import consensus_close
except ImportError:
    def consensus_close(n: int = 16) -> dict:
        return {"ok": False, "close": "no_consensus", "reason": "import"}

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
MESH.mkdir(parents=True, exist_ok=True)
BENCH_LOG = MESH / "prototype_bench.jsonl"

def web3node_math_stub(values: list[float]) -> dict:
    """Minimal ternary / dynamical stub (no external deps)."""
    # Simple skip-zero ternary projection
    trits = [1 if v > 0.33 else (-1 if v < -0.33 else 0) for v in values]
    active = sum(1 for t in trits if t != 0)
    return {"trits": trits, "active": active, "source": "web3node_stub"}

def juniorstock_signal_stub(closes: list[float]) -> dict:
    """Minimal CRT-style range signal (own-capital research only)."""
    if len(closes) < 3:
        return {"signal": "none", "strength": 0.0}
    rng = max(closes) - min(closes)
    last = closes[-1]
    mid = (max(closes) + min(closes)) / 2
    side = "buy" if last > mid else "sell"
    strength = abs(last - mid) / (rng + 1e-9)
    return {"signal": side, "strength": round(strength, 4), "source": "juniorstock_stub"}

def training_phase_gate(phase: int = 0) -> dict:
    """Phase 0 / small phase 1 marker. Larger phases require external compute approval."""
    if phase == 0:
        return {"phase": 0, "status": "local_ok", "note": "inventory + small ablation"}
    if phase == 1:
        return {"phase": 1, "status": "small_ablation_ok", "note": "repo data only"}
    return {"phase": phase, "status": "needs_external_compute", "note": "operator approval required"}

def run_bench() -> dict:
    ts = time.time()
    # Sample data
    values = [0.1, -0.5, 0.8, 0.0, -0.2, 1.2]
    closes = [100.0, 101.5, 99.8, 102.0, 101.2]

    math_out = web3node_math_stub(values)
    signal = juniorstock_signal_stub(closes)
    phase = training_phase_gate(0)
    cons = consensus_close(8)

    result = {
        "ts": ts,
        "protocol": "goldend-osai-omega/1",
        "web3node_math": math_out,
        "juniorstock_signal": signal,
        "training_phase": phase,
        "gaia_consensus": cons,
        "rate": 0.05,
        "mint": False,
        "socket": False,
        "model_pull": False,
    }
    close = emit_receipt(f"prototype_bench signal={signal['signal']} phase={phase['phase']}")
    result["gaia_close"] = close

    with BENCH_LOG.open("a") as f:
        f.write(json.dumps(result) + "\n")
    return result

if __name__ == "__main__":
    print(json.dumps(run_bench(), indent=2))
