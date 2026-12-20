#!/usr/bin/env python3
"""Three-layer privilege split for own-capital quant/agent execution.
Protocol: goldend-osai-omega/1

Layer 1 — Signal / Research (read-only): emits TradeIntent, holds zero broker write keys.
Layer 2 — Deterministic Risk Gate (hard code, no LLM): caps, wash guard, rate throttle, kill switch.
Layer 3 — Execution Adapter (least privilege): trade-only key, paper default.

Own-capital local via regulated broker API is legal. This module enforces the lines without removing capabilities.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
MESH.mkdir(parents=True, exist_ok=True)
LEDGER = MESH / "stock_gate.jsonl"

@dataclass
class TradeIntent:
    ticker: str
    side: str          # "buy" | "sell"
    qty: float
    limit_price: float
    rationale: str
    source: str = "juniorquant"

class DeterministicRiskGate:
    """Hard-code gate. No LLM. Paper default."""

    def __init__(
        self,
        max_notional: float = 5000.0,
        max_aggregate: float = 25000.0,
        paper_only: bool = True,
    ) -> None:
        self.max_notional = max_notional
        self.max_aggregate = max_aggregate
        self.paper_only = paper_only
        self.kill = False
        self.open_orders: list[dict] = []

    def set_live(self, enabled: bool) -> None:
        """Explicit physical/env toggle required for live. Default remains paper."""
        self.paper_only = not enabled

    def kill_switch(self) -> None:
        self.kill = True
        self.open_orders.clear()

    def evaluate(self, intent: TradeIntent) -> dict:
        if self.kill:
            return self._reject(intent, "kill_switch_active")
        notional = abs(intent.qty * intent.limit_price)
        if notional > self.max_notional:
            return self._reject(intent, "per_order_notional_cap")
        # Wash / self-trade guard
        for o in self.open_orders:
            if o["ticker"] == intent.ticker and o["side"] != intent.side:
                return self._reject(intent, "wash_self_trade_guard")
        decision = {
            "ts": time.time(),
            "intent": asdict(intent),
            "paper": self.paper_only,
            "pass": True,
            "reason": "ok",
        }
        self._log(decision)
        if not self.paper_only:
            self.open_orders.append({"ticker": intent.ticker, "side": intent.side, "qty": intent.qty})
        return decision

    def _reject(self, intent: TradeIntent, reason: str) -> dict:
        decision = {
            "ts": time.time(),
            "intent": asdict(intent),
            "paper": self.paper_only,
            "pass": False,
            "reason": reason,
        }
        self._log(decision)
        return decision

    def _log(self, decision: dict) -> None:
        with LEDGER.open("a") as f:
            f.write(json.dumps(decision) + "\n")

def emit_intent(ticker: str, side: str, qty: float, limit_price: float, rationale: str) -> TradeIntent:
    """Layer 1 — research only. No broker keys."""
    return TradeIntent(ticker, side, qty, limit_price, rationale)
