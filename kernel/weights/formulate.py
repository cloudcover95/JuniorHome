#!/usr/bin/env python3
"""End-user neural weight formulation.
Protocol: goldend-osai-omega/1

Lets a JuniorHome user define a small local ternary (I2_S) weight set
from pins, fixtures, or explicit shapes. No model pull. No external training.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
WEIGHTS = VAULT / "weights"
WEIGHTS.mkdir(parents=True, exist_ok=True)
LEDGER = VAULT / "pin_ledger.jsonl"

def formulate(name: str, layers: list[dict], pin: str = "") -> dict[str, Any]:
    """
    layers example:
      [{"in": 32, "out": 64, "name": "fc1"}, {"in": 64, "out": 16, "name": "fc2"}]
    Produces a local I2_S envelope and records it.
    """
    material = f"{name}|{pin}|{json.dumps(layers, sort_keys=True)}"
    wid = hashlib.sha256(material.encode()).hexdigest()[:16]
    env = {
        "type": "formulated_weights",
        "name": name,
        "id": wid,
        "pin": pin,
        "layers": layers,
        "precision": "I2_S",
        "backend": "local_trit",
        "model_pull": False,
        "ts": time.time(),
        "protocol": "goldend-osai-omega/1",
    }
    path = WEIGHTS / f"{name}_{wid}.json"
    path.write_text(json.dumps(env, indent=2))
    with LEDGER.open("a") as f:
        f.write(json.dumps(env) + "\n")
    return env
