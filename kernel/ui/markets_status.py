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

SovereignEngine fields (Notion sovereign spec, computed -- not
simulated): on the same operator refresh, daily history CSV
(stooq.com/q/d/l/?s=aapl.us&i=d) is fetched per symbol and
velocity / acceleration / z-score / mesh-fold / 8-phase badge are
derived from real closes. Definitions (deterministic, documented
in sovereign_fields): velocity = mean daily log return, last 5
sessions (%/day); acceleration = velocity(last5) - velocity(prior5);
z = (close - mean20) / sd20; fold = sd(daily log returns, 20) /
efficiency, efficiency = |net log move| / sum|daily log moves|
(topological stress: high when path churns without progress).
Phase = octant of atan2(acceleration, velocity) over the 8-stage
ontology. Fewer than 21 closes -> fields null, phase "insufficient
history", never fabricated. History fetch failure per symbol is
labelled on that tile; quote tile itself is unchanged.
Trit/stellation/coral update (JuniorStock engine primary): trit
sign encoding + I2_S returns20, polyp state per tile, stellation
bound-prune pair readout and coral skeleton/bleaching analogue in
graph_readout(), computed from ledgered tiles, readout only.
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
STOOQ_HISTORY = "https://stooq.com/q/d/l/"
PHASES = ["Bull Accel", "Early Recovery", "Stabilizing",
          "Late Bear", "Bear Accel", "Market Bottom",
          "Market Top", "Bear Onset"]  # atan2 octants, CCW from +v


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


def parse_stooq_history(text: str) -> List[float]:
    """Pure parser: Stooq daily history CSV -> closes, oldest first."""
    closes: List[float] = []
    for row in csv.DictReader(io.StringIO(text)):
        raw = (row.get("Close") or "").strip()
        if raw in ("", "N/D"):
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if math.isfinite(v) and v > 0:
            closes.append(v)
    return closes


def _trit_sign(value: float, deadband: float) -> int:
    return 1 if value > deadband else -1 if value < -deadband else 0


def _pack_i2s(trits: List[int]) -> str:
    table = {0: 0, 1: 1, -1: 2}
    out = bytearray()
    for i in range(0, len(trits), 4):
        byte = 0
        for j, t in enumerate(trits[i:i + 4]):
            byte |= table[t] << (2 * j)
        out.append(byte)
    return out.hex()


def sovereign_fields(closes: List[float]) -> Dict[str, Any]:
    """SovereignEngine fields from real closes. Pure, deterministic.

    Needs >=21 closes (20 returns). Otherwise nulls + honest label.
    """
    if len(closes) < 21:
        return {"velocity_pct_day": None, "acceleration_pct_day": None,
                "zscore": None, "mesh_fold": None,
                "phase": "insufficient history", "trit": None,
                "polyp": None, "history_sessions": len(closes)}
    rets = [math.log(closes[i] / closes[i - 1])
            for i in range(1, len(closes))]
    vel = sum(rets[-5:]) / 5.0
    vel_prior = sum(rets[-10:-5]) / 5.0
    accel = vel - vel_prior
    window = closes[-20:]
    mean = sum(window) / 20.0
    sd = math.sqrt(sum((c - mean) ** 2 for c in window) / 20.0)
    z = (closes[-1] - mean) / sd if sd > 0 else 0.0
    r20 = rets[-20:]
    rmean = sum(r20) / 20.0
    rsd = math.sqrt(sum((r - rmean) ** 2 for r in r20) / 20.0)
    path = sum(abs(r) for r in r20)
    efficiency = abs(sum(r20)) / path if path > 0 else 0.0
    fold = rsd / max(efficiency, 1e-9) if rsd > 0 else 0.0
    octant = int((math.atan2(accel, vel) % (2 * math.pi))
                 / (math.pi / 4.0)) % 8
    trit = {"velocity": _trit_sign(vel, 0.0005),
            "acceleration": _trit_sign(accel, 0.0005),
            "zscore": _trit_sign(z, 0.25),
            "returns20": [_trit_sign(r, 0.001) for r in r20]}
    trit["returns20_i2s"] = _pack_i2s(trit["returns20"])
    polyp = ("extended" if trit["velocity"] > 0 else
             "retracted" if trit["velocity"] < 0 else "dormant")
    return {"velocity_pct_day": round(vel * 100.0, 4),
            "acceleration_pct_day": round(accel * 100.0, 4),
            "zscore": round(z, 4), "mesh_fold": round(fold, 6),
            "phase": PHASES[octant], "trit": trit, "polyp": polyp,
            "history_sessions": len(closes)}


SECTORS = {"AAPL": "Technology", "MSFT": "Technology",
           "NVDA": "Technology", "SPY": "Index", "GLD": "Commodity",
           "JPM": "Financials", "XOM": "Energy", "AMZN": "Consumer"}


def graph_readout(tiles: List[Dict[str, Any]],
                  threshold: float = 0.5) -> Dict[str, Any]:
    """Stellation bound-prune + coral analogue from computed tiles.
    Mirror of JuniorStock engine.asset_graph readout; tiles without
    trit vectors are excluded, never invented."""
    live = [t for t in tiles if t.get("trit")]
    vec = {t["symbol"]: t["trit"]["returns20"] for t in live}
    counts = {s: (sum(1 for x in v if x > 0),
                  sum(1 for x in v if x < 0)) for s, v in vec.items()}
    pairs = pruned = 0
    edges = []
    syms = sorted(vec)
    for i, a in enumerate(syms):
        for b in syms[i + 1:]:
            n = min(len(vec[a]), len(vec[b]))
            if not n:
                continue
            pairs += 1
            bound = (min(counts[a][0], counts[b][0])
                     + min(counts[a][1], counts[b][1])) / n
            if bound < threshold:
                pruned += 1
                continue
            score = sum(x * y for x, y in zip(vec[a], vec[b])) / n
            if score >= threshold:
                edges.append({"a": a, "b": b, "score": round(score, 4)})
    polyps = {t["symbol"]: t.get("polyp") for t in live}
    rank = {"retracted": 0, "dormant": 1, "extended": 2}
    weakest = sorted(live, key=lambda t: (
        rank.get(t.get("polyp"), 1),
        abs(t.get("velocity_pct_day") or 0.0), t["symbol"]))
    bleaching = []
    for frac in (0.0, 0.125, 0.25, 0.5):
        drop = {t["symbol"] for t in weakest[:int(len(live) * frac)]}
        surv = [t for t in live if t["symbol"] not in drop]
        bleaching.append({
            "loss_fraction": frac, "survivors": len(surv),
            "mean_velocity_pct_day": (
                round(sum(t["velocity_pct_day"] for t in surv)
                      / len(surv), 4) if surv else None)})
    return {"stellation": {"pairs": pairs, "pruned": pruned,
                           "evaluated": pairs - pruned,
                           "pruned_fraction": (
                               round(pruned / pairs, 4) if pairs else 0.0),
                           "threshold": threshold, "edges": edges},
            "coral": {"polyps": polyps, "bleaching": bleaching}}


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
    for tile in tiles:
        if tile["price"] is None:
            tile.update(sovereign_fields([]))
            continue
        hist_url = (STOOQ_HISTORY + "?s="
                    + tile["stooq_symbol"].lower() + "&i=d")
        try:
            tile.update(sovereign_fields(
                parse_stooq_history(opener(hist_url))))
        except Exception as exc:  # labelled per tile, quote kept
            tile.update(sovereign_fields([]))
            tile["phase"] = "history fetch failed"
            tile["history_error"] = type(exc).__name__
    record = {"schema": "juniorhome-markets-fetch/1",
              "operator_initiated": True, "source": "stooq free CSV",
              "delayed": True, "fetched_at": fetched_at, "tiles": tiles,
              "graph": graph_readout(tiles)}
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
        "graph": graph_readout(tiles),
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
