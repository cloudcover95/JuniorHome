#!/usr/bin/env python3
"""Paper-mode risk gate runtime for training / test ledger.
Protocol: goldend-osai-omega/1

Runs intents through DeterministicRiskGate and appends to the paper ledger.
Not the live path. Live still requires explicit set_live toggle.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

try:
    from kernel.stock.privilege_split import DeterministicRiskGate, TradeIntent, emit_intent
except ImportError:
    DeterministicRiskGate = None  # type: ignore
    TradeIntent = None  # type: ignore

    def emit_intent(*_a, **_k):
        raise RuntimeError("privilege_split unavailable")

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
LEDGER = VAULT / "paper_gate.jsonl"
VAULT.mkdir(parents=True, exist_ok=True)

def _normalize_side(side: str) -> str:
    s = side.strip().lower()
    if s in ("buy", "b", "long"):
        return "buy"
    if s in ("sell", "s", "short"):
        return "sell"
    raise ValueError(f"invalid_side:{side}")

def run_paper(
    ticker: str,
    side: str,
    qty: float,
    limit_price: float,
    rationale: str = "",
    source: str = "paper_runtime",
) -> dict[str, Any]:
    """Evaluate one intent in paper mode and record it."""
    if DeterministicRiskGate is None:
        return {"ok": False, "reason": "gate_unavailable"}
    try:
        side_n = _normalize_side(side)
    except ValueError as e:
        return {"ok": False, "reason": str(e)}
    if qty <= 0 or limit_price <= 0:
        return {"ok": False, "reason": "invalid_qty_or_price"}

    gate = DeterministicRiskGate(paper_only=True)
    intent = emit_intent(ticker, side_n, qty, limit_price, rationale)
    intent.source = source
    decision = gate.evaluate(intent)
    # Paper mode still records the order for wash checks in this process
    if decision.get("pass"):
        gate.open_orders.append({"ticker": ticker, "side": side_n, "qty": qty})

    row = {
        "ts": time.time(),
        "ticker": ticker,
        "side": side_n,
        "qty": qty,
        "limit_price": limit_price,
        "decision": decision,
        "paper": True,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row
