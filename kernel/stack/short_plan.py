#!/usr/bin/env python3
"""Short-horizon planner.
Protocol: goldend-osai-omega/1

Produces a few-step plan across repos and checks constraints
before emitting a receipt chain.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from kernel.stack.layers import check_constraints
from kernel.kinship.defaults import secure_entry

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain" / "plans"
VAULT.mkdir(parents=True, exist_ok=True)

def make_short_plan(name: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """steps: list of {repo, action, note}"""
    plan = secure_entry({
        "type": "short_plan",
        "layer": "short",
        "name": name,
        "steps": steps,
        "ts": time.time(),
    })
    issues = check_constraints(plan)
    plan["constraint_issues"] = issues
    plan["ok"] = len(issues) == 0
    if plan["ok"]:
        close = emit_receipt(f"short_plan name={name} steps={len(steps)}")
        plan["gaia_close"] = close
    path = VAULT / f"short_{name}_{int(time.time())}.json"
    path.write_text(json.dumps(plan, indent=2))
    plan["path"] = str(path)
    return plan
