#!/usr/bin/env python3
"""Three-layer privilege split for own-capital quant/agent execution.
Protocol: goldend-osai-omega/1

Layer 1 — Signal / Research (read-only): emits TradeIntent, holds zero broker write keys.
Layer 2 — Deterministic Risk Gate (hard code, no LLM): caps, wash guard, rate throttle, kill switch.
Layer 3 — Execution Adapter (least privilege): trade-only key, paper default.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
MESH = Path.home() / ".juniorhome" / "gaia_mesh"
try:
    MESH.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
LEDGER = MESH / "stock_gate.jsonl"


def normalize_side(side: str) -> str:
    s = side.strip().lower()
    if s in ("buy", "b", "long"):
        return "buy"
    if s in ("sell", "s", "short"):
        return "sell"
    raise ValueError(f"invalid_side:{side}")


@dataclass
class TradeIntent:
    ticker: str
    side: str
    qty: float
    limit_price: float
    rationale: str
    source: str = "juniorquant"


class DeterministicRiskGate:
    def __init__(
        self,
        max_notional: float = 5000.0,
        max_aggregate: float = 25000.0,
        paper_only: bool = True,
        min_interval_s: float = 0.05,
    ) -> None:
        self.max_notional = max_notional
        self.max_aggregate = max_aggregate
        self.paper_only = paper_only
        self.min_interval_s = min_interval_s
        self.kill = False
        self.open_orders: list[dict] = []
        self._last_ts = 0.0

    def set_live(self, enabled: bool) -> None:
        self.paper_only = not enabled

    def kill_switch(self) -> None:
        self.kill = True
        self.open_orders.clear()

    def _aggregate(self) -> float:
        return sum(abs(o["qty"] * o.get("limit_price", 0.0)) for o in self.open_orders)

    def evaluate(self, intent: TradeIntent) -> dict:
        now = time.time()
        if self.kill:
            return self._reject(intent, "kill_switch_active")
        if now - self._last_ts < self.min_interval_s:
            return self._reject(intent, "rate_throttle")
        try:
            intent.side = normalize_side(intent.side)
        except ValueError:
            return self._reject(intent, "invalid_side")
        if intent.qty <= 0 or intent.limit_price <= 0:
            return self._reject(intent, "invalid_qty_or_price")

        notional = abs(intent.qty * intent.limit_price)
        if notional > self.max_notional:
            return self._reject(intent, "per_order_notional_cap")
        if self._aggregate() + notional > self.max_aggregate:
            return self._reject(intent, "aggregate_cap")

        for o in self.open_orders:
            if o["ticker"] == intent.ticker and o["side"] != intent.side:
                return self._reject(intent, "wash_self_trade_guard")

        decision = {
            "ts": now,
            "intent": asdict(intent),
            "paper": self.paper_only,
            "pass": True,
            "reason": "ok",
        }
        self._last_ts = now
        self.open_orders.append({
            "ticker": intent.ticker,
            "side": intent.side,
            "qty": intent.qty,
            "limit_price": intent.limit_price,
        })
        self._log(decision)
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
        line = json.dumps(decision) + "\n"
        try:
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with LEDGER.open("a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            fb = REPO_ROOT / "archive" / "gaia_mesh_local" / "stock_gate.jsonl"
            fb.parent.mkdir(parents=True, exist_ok=True)
            with fb.open("a", encoding="utf-8") as f:
                f.write(line)


def emit_intent(ticker: str, side: str, qty: float, limit_price: float, rationale: str) -> TradeIntent:
    return TradeIntent(ticker, side, qty, limit_price, rationale)
