#!/usr/bin/env python3
"""Local consensus vault recording for JuniorSOL own-capital research.
Protocol: goldend-osai-omega/1

Records signals and decisions into the Gaia mesh and pin ledger.
Does not custody funds, pool third-party capital, or execute for others.
Paper default. Explicit toggle required for any live path.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
LEDGER = VAULT / "sol_vault.jsonl"
VAULT.mkdir(parents=True, exist_ok=True)

try:
    from kernel.gaia.mesh_consensus import consensus_close
except ImportError:
    def consensus_close(n: int = 16) -> dict:
        return {"ok": False, "close": ""}

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

def record_signal(ticker: str, side: str, rationale: str, paper: bool = True) -> dict[str, Any]:
    """Record an own-capital research signal. Paper by default."""
    entry = {
        "type": "sol_research_signal",
        "ts": time.time(),
        "ticker": ticker,
        "side": side,
        "rationale": rationale,
        "paper": paper,
        "custodial": False,
        "third_party": False,
        "protocol": "goldend-osai-omega/1",
    }
    close = emit_receipt(f"sol_vault ticker={ticker} side={side} paper={paper}")
    entry["gaia_close"] = close
    cons = consensus_close(8)
    entry["consensus"] = cons.get("close", "")
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    # Obsidian note
    g = VAULT / "sol"
    g.mkdir(exist_ok=True)
    (g / f"{int(time.time())}_{ticker}.md").write_text(
        f"---\nticker: {ticker}\nside: {side}\npaper: {paper}\n---\n\n# {ticker} {side}\n\n{rationale}\n\nclose: {close}\n"
    )
    return entry
