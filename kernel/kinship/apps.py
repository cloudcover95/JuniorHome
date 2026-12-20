#!/usr/bin/env python3
"""Kinship pin-driven applications for JuniorHome full stack.
Protocol: goldend-osai-omega/1

Consumes the general kinship pin from JuniorLLM.
Home provides orchestration, Obsidian notes, and Gaia receipts.
Non-binding, non-custodial.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain" / "kinship_apps"
VAULT.mkdir(parents=True, exist_ok=True)
LEDGER = VAULT / "apps.jsonl"

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

def _pin(domain: str, name: str, relation: str = "peer") -> str:
    return hashlib.sha256(f"{domain}|{name}|{relation}".encode()).hexdigest()[:16]

def workflow_coord(name: str, steps: list[str], owner: str = "user") -> dict[str, Any]:
    """Pin-driven end-user workflow coordination."""
    pin = _pin("workflow", name, owner)
    entry = {
        "type": "workflow_coord",
        "ts": time.time(),
        "name": name,
        "owner": owner,
        "steps": steps,
        "pin": pin,
        "binding": False,
        "protocol": "goldend-osai-omega/1",
    }
    return _land(entry, "workflows")

def research_group(name: str, members: list[str]) -> dict[str, Any]:
    """Pin-driven research group."""
    pin = _pin("research", name, "group")
    member_pins = [_pin("research", m, "member") for m in members]
    entry = {
        "type": "research_group",
        "ts": time.time(),
        "name": name,
        "members": members,
        "member_pins": member_pins,
        "pin": pin,
        "binding": False,
        "custodial": False,
        "protocol": "goldend-osai-omega/1",
    }
    return _land(entry, "research")

def agent_seed(agents: list[str], context: str = "") -> dict[str, Any]:
    """Pin-driven agent agreement seed."""
    roster = "|".join(sorted(agents))
    pin = _pin("agent", roster, context or "seed")
    entry = {
        "type": "agent_seed",
        "ts": time.time(),
        "agents": agents,
        "context": context,
        "pin": pin,
        "binding": False,
        "protocol": "goldend-osai-omega/1",
    }
    return _land(entry, "agents")

def skill_decoration(skill: str, note: str = "") -> dict[str, Any]:
    """Pin-driven skill-pin utility decoration."""
    pin = _pin("skill", skill, "decoration")
    entry = {
        "type": "skill_decoration",
        "ts": time.time(),
        "skill": skill,
        "note": note,
        "pin": pin,
        "binding": False,
        "protocol": "goldend-osai-omega/1",
    }
    return _land(entry, "skills")

def _land(entry: dict, group: str) -> dict:
    close = emit_receipt(f"kinship_app type={entry['type']} pin={entry['pin']}")
    entry["gaia_close"] = close
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    g = VAULT / group
    g.mkdir(exist_ok=True)
    (g / f"{entry['pin']}.md").write_text(
        f"---\ntype: {entry['type']}\npin: {entry['pin']}\n---\n\n```json\n{json.dumps(entry, indent=2)}\n```\n"
    )
    return entry
