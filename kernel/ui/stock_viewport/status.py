#!/usr/bin/env python3
"""Local status feed for the stock viewport.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
from pathlib import Path

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"

def recent(path: Path, n: int = 20) -> list[dict]:
    if not path.is_file():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for line in lines[-n:]:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows

def snapshot() -> dict:
    return {
        "gate": recent(MESH / "stock_gate.jsonl"),
        "paper": recent(VAULT / "paper_gate.jsonl"),
        "robinhood": recent(MESH / "robinhood_adapter.jsonl"),
        "bind": "127.0.0.1",
        "model_pull": False,
        "protocol": "goldend-osai-omega/1",
    }

if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
