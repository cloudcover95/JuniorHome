#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Markets status surface: ledger-backed tiles, free delayed quotes.

The stock plane (slot10 JuniorStock, slot11 JuniorQuant, slot12
stocksnode) has deep legacy research math but the Markets page showed
hardcoded seed prices. This surface backs the tiles with real local
ledgers and, only on explicit operator action, free delayed quotes.

Fetch discipline (hard):
- GET status never touches the network. It reads local JSONL ledgers
  under ~/.juniorhome/gaia_mesh and the last operator fetch record.
- The only network call in this module is refresh_quotes(), invoked
  solely from POST /api/markets/refresh (operator button click).
  No silent socket, no page-load fetch, no polling.
- Protocol flags stay fetch=false / socket=false for autonomous
  lanes; an operator-initiated refresh is recorded in the ledger
  as operator_initiated=true so the exception is auditable.
- Quotes are free and delayed, labelled as such per tile. There
  are no seed/simulated prices anywhere in this surface: before
  the first refresh the tile list is honestly empty.

Free sources (no key, no account):
- Primary: Stooq CSV https://stooq.com/q/l/?s=aapl.us,msft.us
  &f=sd2t2ohlcv&h&e=csv  (Symbol,Date,Time,Open,High,Low,Close,
  Volume; unknown symbols return N/D fields; delayed/EOD).
- Fallback spec: Yahoo chart public JSON
  https://query1.finance.yahoo.com/v8/finance/chart/{symbol}
  (undocumented, WAF may reject non-browser agents; not wired
  until Stooq proves insufficient).
- Tiingo free tier requires an API key; noted only, no key
  handling in this surface. Bloomberg-class terminals are not
  required for delayed retail quotes.

Paper only: no orders, no broker, caps 250/order 1000 aggregate.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROTOCOL = "goldend-osai-omega/1"
MESH = Path.home() / ".juniorhome" / "gaia_mesh"
VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
FETCH_LEDGER = "markets_fetch.jsonl"

# Watchlist: stooq symbol -> display label. GOLD seed maps to the
# SPDR gold ETF proxy so the tile can carry a real delayed quote.
WATCHLIST = [
    ("AAPL.US", "AAPL"),
    ("MSFT.US", "MSFT"),
    ("NVDA.US", "NVDA"),
    ("SPY.US", "SPY"),
    ("GLD.US", "GLD (gold proxy)"),
]
SYMBOL_RE = re.compile(r"^[A-Z][A-Z.]{0,9}$")
STOOQ_BASE = "https://stooq.com/q/l/"


def _recent(path: Path, n: int = 5) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines()[-n:]:
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _count(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(errors="replace").splitlines()
               if line.strip())


def parse_stooq_csv(text: str) -> List[Dict[str, Any]]:
    """Pure parser: Stooq sd2t2ohlcv CSV -> quote tiles.

    N/D fields (unknown symbol / no data) yield price=None tiles
    labelled no_data, never a fabricated number.
    """
    tiles: List[Dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = (row.get("Symbol") or "").strip().upper()
        if not sym:
            continue

        def num(key: str) -> Optional[float]:
            raw = (row.get(key) or "").strip()
            if raw in ("", "N/D"):
                return None
            try:
                v = float(raw)
            except ValueError:
                return None
            return v if math.isfinite(v) else None

        close = num("Close")
        tiles.append({
            "symbol": sym[:-3] if sym.endswith(".US") else sym,
            "stooq_symbol": sym,
            "price": close,
            "open": num("Open"), "high": num("High"), "low": num("Low"),
            "volume": num("Volume"),
            "date": (row.get("Date") or "").strip() or None,
            "time": (row.get("Time") or "").strip() or None,
            "source": "stooq free CSV",
            "delayed": True,
            "label": "free delayed" if close is not None else "no_data",
        })
    return tiles


def _default_opener(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(
        url, headers={"User-Agent": "JuniorHome markets (operator refresh)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read().decode("utf-8", errors="replace")


def refresh_quotes(mesh: Path = MESH,
                   opener: Callable[[str], str] = _default_opener,
                   symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """Operator-initiated only. Fetches free delayed Stooq quotes,
    appends one ledger record, returns tiles. Failures are returned
    as labelled errors; no prices are ever substituted silently.
    """
    wanted = symbols or [s for s, _ in WATCHLIST]
    wanted = [s.upper() for s in wanted if SYMBOL_RE.match(s.upper())][:20]
    if not wanted:
        return {"ok": False, "error": "no_valid_symbols", "tiles": []}
    url = (STOOQ_BASE + "?s=" + ",".join(s.lower() for s in wanted)
           + "&f=sd2t2ohlcv&h&e=csv")
    fetched_at = datetime.now(timezone.utc).isoformat()
    try:
        text = opener(url)
    except Exception as exc:  # network down, 404, timeout: honest label
        return {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:200],
                "source": "stooq free CSV", "delayed": True,
                "fetched_at": fetched_at, "tiles": []}
    tiles = parse_stooq_csv(text)
    record = {"schema": "juniorhome-markets-fetch/1",
              "operator_initiated": True, "source": "stooq free CSV",
              "delayed": True, "fetched_at": fetched_at, "tiles": tiles}
    try:
        mesh.mkdir(parents=True, exist_ok=True)
        with (mesh / FETCH_LEDGER).open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        record["ledgered"] = True
    except Exception as exc:
        record["ledgered"] = False
        record["ledger_error"] = type(exc).__name__
    record["ok"] = bool(tiles)
    return record


def status(mesh: Path = MESH, vault: Path = VAULT) -> Dict[str, Any]:
    """Ledger-backed status. No network, ever."""
    last_fetch_rows = _recent(mesh / FETCH_LEDGER, n=1)
    last_fetch = last_fetch_rows[-1] if last_fetch_rows else None
    if last_fetch and last_fetch.get("tiles"):
        tiles, tiles_source = last_fetch["tiles"], "ledger: last operator fetch"
    else:
        tiles = []
        tiles_source = "none yet — operator refresh fetches free delayed quotes"
    return {
        "protocol": PROTOCOL,
        "plane": "stock",
        "slots": {"10": "JuniorStock", "11": "JuniorQuant",
                  "12": "stocksnode"},
        "tiles": tiles,
        "tiles_source": tiles_source,
        "last_fetch_at": (last_fetch or {}).get("fetched_at"),
        "ledgers": {
            "stock_gate": {"count": _count(mesh / "stock_gate.jsonl"),
                           "recent": _recent(mesh / "stock_gate.jsonl")},
            "paper_gate": {"count": _count(vault / "paper_gate.jsonl"),
                           "recent": _recent(vault / "paper_gate.jsonl")},
            "robinhood_adapter": {
                "count": _count(mesh / "robinhood_adapter.jsonl"),
                "recent": _recent(mesh / "robinhood_adapter.jsonl")},
            "markets_fetch": {"count": _count(mesh / FETCH_LEDGER)},
        },
        "paper_gate_caps": {"per_order": 250, "aggregate": 1000,
                            "kill_switch": True},
        "flags": {"fetch": False, "socket": False, "mint": False,
                  "model_pull": False, "ue5_launch": False,
                  "ml_kem": False, "train": False},
        "fetch_policy": ("operator-initiated POST /api/markets/refresh "
                         "only; GET never fetches; free delayed Stooq "
                         "CSV, Yahoo chart fallback spec, Tiingo free "
                         "tier needs key (not wired)"),
        "bind": "127.0.0.1",
    }
