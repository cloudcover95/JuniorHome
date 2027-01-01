#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Package sync of JuniorStock engine/profit_oracle_tracking.py.

ProfitOracle compliant form: consensus-field tracking only.

Compliance bounds (2026-12-31): descriptive inference, same fields
for every operator, computed from public delayed data on operator
click. No unique/personalized calls, no buy/sell/tax advice, no
tax_strategy_call layer, no live broker execution. Legacy exact
consensus survives as field agreement (conditions met, labelled),
never as an instruction sized to cost basis/holdings/tax position.

Surfaces:
- consensus_fields: AND-gate condition agreement over SovereignEngine
  velocity/acceleration/z-score. Ghosting (velocity=acceleration=0)
  and insufficient history abstain; fields are never fabricated.
- PaperLedger: local paper tracking, cap 250/order, 1000 aggregate,
  kill switch, non-finite rejected. Records intent only; executes
  nothing.
- Inference records: close-linked (sha256 close_256, prev_close)
  with caller-supplied source+timestamp, direction trit from
  velocity sign. Deterministic seal: no wall clock read here.
- score_outcomes: hit rate / coverage / abstention against later
  realized closes, heldout discipline. Unscored inference is a
  label, not a track record; no performance claim without this.
Flags fetch/socket/train stay false; this module does no I/O.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional

try:
    from markets_status import sovereign_fields, _trit_sign as trit_sign
except ImportError:  # flat import when engine/ is on sys.path
    from kernel.ui.markets_status import sovereign_fields, _trit_sign as trit_sign  # type: ignore

PAPER_CAP_PER_ORDER = 250.0
PAPER_CAP_AGGREGATE = 1000.0
GENESIS_PREV = "0" * 64


def consensus_fields(closes: List[float]) -> Dict[str, Any]:
    """Descriptive condition agreement; abstains, never fabricates."""
    f = sovereign_fields(closes)
    if f["velocity_pct_day"] is None:
        return {"status": "abstain", "reason": "insufficient history",
                "fields": f, "agreement": None}
    vel, accel, z = (f["velocity_pct_day"], f["acceleration_pct_day"],
                     f["zscore"])
    if vel == 0.0 and accel == 0.0:
        return {"status": "abstain", "reason": "ghosting",
                "fields": f, "agreement": None}
    gates = {
        "deep_value": {"z_below_-2": z < -2.0, "accel_positive": accel > 0,
                       "velocity_positive": vel > 0},
        "momentum": {"velocity_positive": vel > 0,
                     "accel_positive": accel > 0, "z_positive": z > 0},
        "stress": {"z_below_-2": z < -2.0, "velocity_negative": vel < 0,
                   "accel_negative": accel < 0},
    }
    agreement = {name: {"conditions": cond,
                        "met": sum(cond.values()),
                        "of": len(cond),
                        "all_met": all(cond.values())}
                 for name, cond in gates.items()}
    return {"status": "described", "reason": None, "fields": f,
            "agreement": agreement,
            "direction_trit": trit_sign(vel / 100.0, 0.0005)}


class PaperLedger:
    """Local paper tracking only. Executes nothing, advises nothing."""

    def __init__(self, kill_switch: bool = False) -> None:
        self.kill_switch = kill_switch
        self.entries: List[Dict[str, Any]] = []
        self.aggregate = 0.0

    def record(self, symbol: str, notional: float) -> Dict[str, Any]:
        if self.kill_switch:
            return {"accepted": False, "reason": "kill switch"}
        if not math.isfinite(notional) or notional <= 0:
            return {"accepted": False, "reason": "non-finite or non-positive"}
        if notional > PAPER_CAP_PER_ORDER:
            return {"accepted": False, "reason": "per-order cap 250"}
        if self.aggregate + notional > PAPER_CAP_AGGREGATE:
            return {"accepted": False, "reason": "aggregate cap 1000"}
        entry = {"symbol": symbol.upper(), "notional": notional,
                 "paper_only": True, "executed": False}
        self.entries.append(entry)
        self.aggregate += notional
        return {"accepted": True, "entry": entry,
                "aggregate": self.aggregate}


def _close_256(record: Dict[str, Any]) -> str:
    canonical = json.dumps(record, sort_keys=True,
                           separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def inference_record(symbol: str, closes: List[float], source: str,
                     timestamp: str, horizon_sessions: int = 7,
                     prev_close: str = GENESIS_PREV) -> Dict[str, Any]:
    """Close-linked descriptive inference record (deterministic)."""
    c = consensus_fields(closes)
    record: Dict[str, Any] = {
        "schema": "profit-oracle-tracking/1",
        "symbol": symbol.upper(), "source": source,
        "timestamp": timestamp, "horizon_sessions": horizon_sessions,
        "status": c["status"], "reason": c["reason"],
        "direction_trit": c.get("direction_trit", 0),
        "reference_close": closes[-1] if closes else None,
        "fields": {k: c["fields"].get(k) for k in
                   ("velocity_pct_day", "acceleration_pct_day",
                    "zscore", "mesh_fold", "phase", "polyp")},
        "agreement": ({k: v["met"] for k, v in c["agreement"].items()}
                      if c["agreement"] else None),
        "descriptive_only": True, "advice": False,
        "prev_close": prev_close,
    }
    record["close_256"] = _close_256(record)
    record["close"] = record["close_256"][:16]
    return record


def verify_chain(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    prev = GENESIS_PREV
    for i, r in enumerate(records):
        body = {k: v for k, v in r.items()
                if k not in ("close", "close_256")}
        if r.get("prev_close") != prev or _close_256(body) != r.get("close_256"):
            return {"ok": False, "first_bad": i}
        prev = r["close_256"]
    return {"ok": True, "records": len(records), "tip": prev[:16]}


def score_outcomes(records: List[Dict[str, Any]],
                   realized_close: Dict[str, Optional[float]]
                   ) -> Dict[str, Any]:
    """Hit/coverage/abstention vs realized closes at horizon.

    A record scores only if direction_trit != 0 and a realized close
    exists; abstentions and unscored records are counted, never
    dropped from the denominator silently.
    """
    total = len(records)
    abstained = sum(1 for r in records
                    if r["status"] != "described"
                    or r["direction_trit"] == 0)
    scored = hits = 0
    for r in records:
        if r["status"] != "described" or r["direction_trit"] == 0:
            continue
        realized = realized_close.get(r["symbol"])
        ref = r.get("reference_close")
        if realized is None or not ref or not math.isfinite(realized):
            continue
        scored += 1
        move = realized - ref
        if move != 0 and (move > 0) == (r["direction_trit"] > 0):
            hits += 1
    return {"total": total, "abstained": abstained, "scored": scored,
            "hits": hits,
            "hit_rate": round(hits / scored, 4) if scored else None,
            "coverage": round(scored / total, 4) if total else 0.0,
            "abstention_rate": round(abstained / total, 4) if total else 0.0}
