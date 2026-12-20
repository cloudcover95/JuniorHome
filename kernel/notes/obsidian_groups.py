#!/usr/bin/env python3
"""Obsidian vault groupings for JuniorHome notes and quant-brain.
Protocol: goldend-osai-omega/1

Creates logical groups (folders + index notes) so the vault stays navigable.
"""
from __future__ import annotations

from pathlib import Path

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
GROUPS = {
    "signals": "JuniorStock / JuniorQuant signals (CRT, range, TradeIntent)",
    "gates": "Deterministic privilege-split decisions and kill-switch events",
    "gaia": "Gaia-mesh receipts and consensus closes",
    "icosa": "Icosahedron golden-rectangle trit-pack cycles",
    "training": "Training phase gates and ablation notes",
    "runtime": "JuniorHome six-runtime ticks (vault/media/notes/stock/cad/os)",
}

def ensure_groups() -> dict[str, Path]:
    paths = {}
    for name, desc in GROUPS.items():
        g = VAULT / name
        g.mkdir(parents=True, exist_ok=True)
        index = g / "_index.md"
        if not index.exists():
            index.write_text(f"# {name}\n\n{desc}\n\nProtocol: goldend-osai-omega/1\n")
        paths[name] = g
    return paths

def group_for_runtime(runtime: str) -> str:
    mapping = {
        "stock": "signals",
        "notes": "runtime",
        "vault": "runtime",
        "media": "runtime",
        "cad": "runtime",
        "os": "runtime",
    }
    return mapping.get(runtime, "runtime")

if __name__ == "__main__":
    print(ensure_groups())
