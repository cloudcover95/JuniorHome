#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Data pop: parsers only, no I/O/keys/polling. Operator fetch.

CoinGecko markets / Polygon snapshot -> watchlist rows.
Yahoo chart / Stooq CSV (sunset 2027-01-01 reported) -> closes.
Finance lake = frozen fixture only. <21 closes abstains.
Descriptive only, advice=false, executed=false. MIT.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from typing import Any, Dict, List, Optional

SCHEMA = "data-pop/1"
AUDIT_DATE = "2026-12-31"
BLACKLIST = frozenset({"USDT", "USDC", "DAI", "WBTC", "FDUSD",
                       "STETH", "WETH", "USD1", "BUSD", "TUSD",
                       "USDD"})
MIN_CLOSES = 21

SOURCES = {
    "coingecko_markets": {"key": "optional_demo", "free": "keyless ~5/min; demo 100/min 10k/mo",
                          "delay": "near_realtime", "attribution": True},
    "polygon_snapshot": {"key": "operator_held_required", "free": "5/min eod 2y personal",
                         "delay": "end_of_day_free", "attribution": False},
    "yahoo_chart": {"key": "none_unofficial", "free": "no published quota",
                    "delay": "delayed", "attribution": False},
    "stooq_csv": {"key": "none", "free": "sunset_2027-01-01_reported",
                  "delay": "delayed", "attribution": False},
    "finance_lake": {"key": "none_frozen", "free": "local fixture",
                     "delay": "frozen_2026-04", "attribution": False},
}


class PopulationViolation(RuntimeError):
    pass


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _row(symbol: str, source: str, timestamp: str, **kw: Any) -> Dict[str, Any]:
    r = {"symbol": symbol.upper(), "source": source,
         "timestamp": timestamp, "descriptive_only": True,
         "advice": False, "executed": False}
    r.update({k: v for k, v in kw.items() if v is not None})
    return r


def _require_operator(operator_initiated: bool) -> None:
    if operator_initiated is not True:
        raise PopulationViolation(
            "operator_initiated=true required; no autonomous fetch")


def from_coingecko_markets(payload: Any, timestamp: str,
                           operator_initiated: bool = False,
                           limit: int = 100) -> List[Dict[str, Any]]:
    _require_operator(operator_initiated)
    rows = []
    for c in payload if isinstance(payload, list) else []:
        sym = str(c.get("symbol", "")).upper()
        if not sym or sym in BLACKLIST:
            continue
        rows.append(_row(sym, "coingecko_markets", timestamp,
                         cg_id=c.get("id"),
                         price=_num(c.get("current_price")),
                         market_cap=_num(c.get("market_cap")),
                         volume_24h=_num(c.get("total_volume")),
                         change_24h_pct=_num(
                             c.get("price_change_percentage_24h")),
                         last_updated=c.get("last_updated"),
                         yf_symbol=f"{sym}-USD"))
        if len(rows) >= limit:
            break
    return rows


def from_polygon_snapshot(payload: Any, timestamp: str,
                          operator_initiated: bool = False,
                          limit: int = 100) -> List[Dict[str, Any]]:
    _require_operator(operator_initiated)
    tickers = payload.get("tickers", []) if isinstance(payload, dict) else []
    tickers = sorted(tickers,
                     key=lambda t: _num(t.get("day", {}).get("v")) or 0,
                     reverse=True)
    rows = []
    for t in tickers:
        sym = str(t.get("ticker", "")).replace("X:", "").split("USD")[0]
        if not sym or sym in BLACKLIST:
            continue
        day = t.get("day", {})
        rows.append(_row(sym, "polygon_snapshot", timestamp,
                         price=_num(t.get("lastTrade", {}).get("p")),
                         volume_24h=_num(day.get("v")),
                         vwap_24h=_num(day.get("vw")),
                         change_24h_pct=_num(t.get("todaysChangePerc")),
                         yf_symbol=f"{sym}-USD"))
        if len(rows) >= limit:
            break
    return rows


def closes_from_yahoo_chart(payload: Any) -> Dict[str, Any]:
    """Daily closes+volume from Yahoo chart JSON (fallback spec)."""
    try:
        result = payload["chart"]["result"][0]
        quote = result["indicators"]["quote"][0]
        closes = [_num(c) for c in quote.get("close", [])]
        volumes = [_num(v) for v in quote.get("volume", [])]
        symbol = result.get("meta", {}).get("symbol", "")
    except (KeyError, IndexError, TypeError, AttributeError):
        return {"symbol": "", "closes": [], "volumes": [],
                "usable": False, "reason": "unparseable"}
    pairs = [(c, v) for c, v in zip(closes, volumes) if c is not None]
    closes = [c for c, _ in pairs]
    return {"symbol": str(symbol).upper(), "closes": closes,
            "volumes": [v for _, v in pairs],
            "usable": len(closes) >= MIN_CLOSES,
            "reason": "ok" if len(closes) >= MIN_CLOSES
            else f"insufficient_history_{len(closes)}_lt_{MIN_CLOSES}"}


def closes_from_stooq_csv(text: str) -> Dict[str, Any]:
    """Legacy Stooq daily CSV; sunset-labelled, demote not depend."""
    rows = list(csv.DictReader(io.StringIO(text or "")))
    closes, volumes = [], []
    for r in rows:
        c = _num(r.get("Close"))
        if c is not None:
            closes.append(c)
            volumes.append(_num(r.get("Volume")))
    return {"closes": closes, "volumes": volumes,
            "usable": len(closes) >= MIN_CLOSES,
            "sunset": "2027-01-01_reported",
            "reason": "ok" if len(closes) >= MIN_CLOSES
            else f"insufficient_history_{len(closes)}_lt_{MIN_CLOSES}"}


def from_finance_lake(rows_in: Any) -> List[Dict[str, Any]]:
    """Frozen fixture only: q magnitude sign-blind, liq placeholder."""
    out = []
    for r in rows_in if isinstance(rows_in, list) else []:
        out.append(_row(str(r.get("ticker", "")), "finance_lake",
                        str(r.get("timestamp", "")),
                        price=_num(r.get("spot")),
                        z_score=_num(r.get("z_score")),
                        q_mark_magnitude=_num(r.get("q_mark")),
                        fixture_only=True, live=False))
    return out


def populate_watchlist(*row_groups: List[Dict[str, Any]],
                       limit: int = 100) -> Dict[str, Any]:
    """Dedupe by symbol, first source wins, provenance kept."""
    seen: Dict[str, Dict[str, Any]] = {}
    for group in row_groups:
        for r in group:
            sym = r.get("symbol", "")
            if sym and sym not in seen and sym not in BLACKLIST:
                seen[sym] = r
    rows = list(seen.values())[:limit]
    record = {"schema": SCHEMA, "kind": "watchlist_population",
              "audit_date": AUDIT_DATE, "count": len(rows),
              "rows": rows, "sources": SOURCES,
              "operator_initiated_only": True,
              "descriptive_only": True, "advice": False,
              "executed": False}
    record["close_256"] = hashlib.sha256(json.dumps(
        record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    record["close"] = record["close_256"][:16]
    return record


def advisor_input(symbol: str, closes: List[float], source: str,
                  timestamp: str) -> Dict[str, Any]:
    clean = [c for c in (_num(c) for c in closes) if c is not None]
    return {"symbol": symbol.upper(), "closes": clean,
            "source": source, "timestamp": timestamp,
            "usable": len(clean) >= MIN_CLOSES,
            "abstain": len(clean) < MIN_CLOSES,
            "reason": "ok" if len(clean) >= MIN_CLOSES
            else f"insufficient_history_{len(clean)}_lt_{MIN_CLOSES}",
            "descriptive_only": True, "advice": False}
