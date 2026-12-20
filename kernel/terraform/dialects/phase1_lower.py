#!/usr/bin/env python3
"""Phase-1 small dialect lowering ablation.
Protocol: goldend-osai-omega/1

Lowers a home workflow into trit ops, writes a tritvec entry,
and drops an Obsidian note + Gaia receipt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from kernel.dialects.lower_home import lower_home_infer
from kernel.dialects.ops import home_workflow

try:
    from kernel.tritvec.db import insert as tritvec_insert
except ImportError:
    def tritvec_insert(vec_hex, meta=None, source="dialect"):
        return {"skipped": True}

try:
    from kernel.notes.obsidian_groups import ensure_groups
except ImportError:
    def ensure_groups():
        return {}

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note, prev="", pack=b""):
        return "no_emitter"

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
MESH.mkdir(parents=True, exist_ok=True)
LOG = MESH / "dialect_terraform.jsonl"

def run(runtime: str = "notes") -> dict:
    wf = home_workflow(runtime)
    envelope = {
        "layers": [{"name": "fc1", "in": 32, "out": 64}],
        "quant": "winsor_p95",
        "vector_count": 1,
    }
    ops = lower_home_infer(envelope)
    # Land a tritvec marker
    tritvec_insert("00", meta={"runtime": runtime, "phase": 1}, source="dialect_terraform")
    # Obsidian
    groups = ensure_groups()
    g = groups.get("runtime") or groups.get("dialects")
    if g:
        note = g / f"dialect_phase1_{int(time.time())}.md"
        note.write_text(f"# Dialect phase 1\n\nruntime: {runtime}\n\n```json\n{json.dumps(ops, indent=2)}\n```\n")
    close = emit_receipt(f"dialect_terraform phase=1 runtime={runtime}")
    result = {
        "phase": 1,
        "runtime": runtime,
        "ops": len(ops),
        "gaia_close": close,
        "ts": time.time(),
        "protocol": "goldend-osai-omega/1",
    }
    with LOG.open("a") as f:
        f.write(json.dumps(result) + "\n")
    return result

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
