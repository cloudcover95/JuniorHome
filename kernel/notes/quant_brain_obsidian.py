#!/usr/bin/env python3
"""Quant-brain Obsidian vault & ledger bridge.
Protocol: goldend-osai-omega/1

Writes structured JSONL + Markdown notes that can be opened as an Obsidian vault.
Quant signals (CRT, Turtle Soup, TradeIntent decisions) land here without leaving the local envelope.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

VAULT_ROOT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
VAULT_ROOT.mkdir(parents=True, exist_ok=True)
LEDGER = VAULT_ROOT / "ledger.jsonl"
NOTES_DIR = VAULT_ROOT / "notes"
NOTES_DIR.mkdir(exist_ok=True)

def write_signal_note(ticker: str, signal: str, rationale: str, meta: dict | None = None) -> Path:
    """Append a Markdown note suitable for Obsidian."""
    ts = int(time.time())
    name = f"{ticker}_{signal}_{ts}.md"
    path = NOTES_DIR / name
    body = f"""---
ticker: {ticker}
signal: {signal}
ts: {ts}
protocol: goldend-osai-omega/1
---
# {ticker} — {signal}

{rationale}

```json
{json.dumps(meta or {}, indent=2)}
```
"""
    path.write_text(body)
    return path

def append_ledger(entry: dict) -> None:
    """Append-only JSONL ledger inside the vault."""
    entry.setdefault("ts", time.time())
    entry.setdefault("protocol", "goldend-osai-omega/1")
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")

def record_intent_decision(intent: dict, decision: dict) -> None:
    """Bridge from privilege-split gate into the Obsidian vault."""
    ticker = intent.get("ticker", "UNKNOWN")
    side = intent.get("side", "")
    rationale = intent.get("rationale", "")
    write_signal_note(ticker, side, rationale, {"intent": intent, "decision": decision})
    append_ledger({"type": "intent_decision", "intent": intent, "decision": decision})
