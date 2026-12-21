#!/usr/bin/env python3
"""Robinhood execution adapter skeleton.
Protocol: goldend-osai-omega/1

For Grok bot / local OSai+ agent workflows.
Own-capital only. Paper default. Live requires explicit toggle.
Credentials from operator env — never committed.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

try:
    from kernel.stock.privilege_split import DeterministicRiskGate, emit_intent
except ImportError:
    DeterministicRiskGate = None  # type: ignore

    def emit_intent(*_a, **_k):
        raise RuntimeError("gate unavailable")

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
MESH.mkdir(parents=True, exist_ok=True)
LEDGER = MESH / "robinhood_adapter.jsonl"

def execute(
    ticker: str,
    side: str,
    qty: float,
    limit_price: float,
    rationale: str = "",
    live: bool = False,
) -> dict[str, Any]:
    """Pass intent through the gate, then (skeleton) record the adapter decision.

    Does not call Robinhood unless RH_LIVE=1 and live=True and gate passes.
    Default is paper record only.
    """
    if DeterministicRiskGate is None:
        return {"ok": False, "reason": "gate_unavailable"}

    side_n = side.strip().lower()
    if side_n not in ("buy", "sell"):
        return {"ok": False, "reason": "invalid_side"}
    if qty <= 0 or limit_price <= 0:
        return {"ok": False, "reason": "invalid_qty_or_price"}

    allow_live = live and os.environ.get("RH_LIVE") == "1"
    gate = DeterministicRiskGate(paper_only=not allow_live)
    intent = emit_intent(ticker, side_n, qty, limit_price, rationale)
    intent.source = "robinhood_adapter"
    decision = gate.evaluate(intent)

    row: dict[str, Any] = {
        "ts": time.time(),
        "ticker": ticker,
        "side": side_n,
        "qty": qty,
        "limit_price": limit_price,
        "gate": decision,
        "paper": not allow_live,
        "broker": "robinhood",
        "submitted": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }

    if decision.get("pass") and allow_live:
        # Skeleton: real HTTP lives behind operator credentials.
        # Do not import or call a broker SDK here until keys are present.
        row["submitted"] = False
        row["note"] = "live_toggle_set_but_client_not_wired"
    elif decision.get("pass"):
        row["note"] = "paper_recorded"
    else:
        row["note"] = decision.get("reason", "rejected")

    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row
