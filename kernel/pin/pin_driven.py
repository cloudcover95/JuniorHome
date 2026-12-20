#!/usr/bin/env python3
"""Pin-driven layer for JuniorLLM, Terraforms, and multi-agent seeds.
Protocol: goldend-osai-omega/1

Uses the deterministic icosa 3-cycle (or any stable close) as a bit-exact pin.
Not on the inference hot path.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

try:
    from kernel.math.icosa_cycle_adapter import juniorllm_cyclic_key, terraforms_regression_fixture
except ImportError:
    def juniorllm_cyclic_key() -> str:
        return "fallback_key"
    def terraforms_regression_fixture() -> dict:
        return {"name": "fallback"}

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
LEDGER = VAULT / "pin_ledger.jsonl"
VAULT.mkdir(parents=True, exist_ok=True)

def pin_skill(note: str, extra: str = "") -> dict[str, Any]:
    """Short cyclic key for a skill-pin or local note."""
    key = juniorllm_cyclic_key()
    material = f"{key}|{note}|{extra}"
    pin = hashlib.sha256(material.encode()).hexdigest()[:16]
    entry = {
        "type": "skill_pin",
        "ts": time.time(),
        "key": key,
        "pin": pin,
        "note": note,
        "protocol": "goldend-osai-omega/1",
    }
    _append(entry)
    _obsidian_note("pins", f"skill_{pin}", entry)
    return entry

def pin_fixture() -> dict[str, Any]:
    """Stable phase-0 regression fixture. Must always return the same three packs."""
    fix = terraforms_regression_fixture()
    packs = [s.get("i2s_hex", "") for s in fix.get("signature", [])]
    material = "|".join(packs)
    pin = hashlib.sha256(material.encode()).hexdigest()[:16]
    entry = {
        "type": "regression_fixture",
        "ts": time.time(),
        "name": fix.get("name", "icosa_3cycle"),
        "pin": pin,
        "packs": packs,
        "protocol": "goldend-osai-omega/1",
    }
    _append(entry)
    _obsidian_note("fixtures", f"fixture_{pin}", entry)
    return entry

def pin_agreement_seed(agents: list[str], context: str = "") -> dict[str, Any]:
    """Bit-exact seed for multi-agent or multi-process agreement."""
    key = juniorllm_cyclic_key()
    roster = "|".join(sorted(agents))
    material = f"{key}|{roster}|{context}"
    seed = hashlib.sha256(material.encode()).hexdigest()[:16]
    entry = {
        "type": "agreement_seed",
        "ts": time.time(),
        "seed": seed,
        "agents": agents,
        "context": context,
        "protocol": "goldend-osai-omega/1",
    }
    _append(entry)
    _obsidian_note("seeds", f"seed_{seed}", entry)
    return entry

def _append(entry: dict) -> None:
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")

def _obsidian_note(group: str, name: str, entry: dict) -> None:
    g = VAULT / group
    g.mkdir(exist_ok=True)
    path = g / f"{name}.md"
    path.write_text(
        f"---\ntype: {entry['type']}\npin: {entry.get('pin') or entry.get('seed')}\n---\n\n# {entry['type']}\n\n```json\n{json.dumps(entry, indent=2)}\n```\n"
    )
