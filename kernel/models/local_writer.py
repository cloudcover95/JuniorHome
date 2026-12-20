#!/usr/bin/env python3
"""Local edge-native model writer.
Protocol: goldend-osai-omega/1

Turns a user workflow (pin + layers + vectors + quant choice) into a
JuniorLLM-style local envelope. No model pull.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

try:
    from kernel.weights.formulate import formulate
except ImportError:
    def formulate(name, layers, pin=""):
        return {"id": "stub", "name": name, "layers": layers, "pin": pin}

try:
    from kernel.tritvec.compiler import compile_spec
except ImportError:
    def compile_spec(weights, vectors=None):
        return {"weights_id": weights.get("id"), "name": weights.get("name")}

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
MODELS = VAULT / "models"
MODELS.mkdir(parents=True, exist_ok=True)
LEDGER = VAULT / "pin_ledger.jsonl"

def write_local_model(
    name: str,
    layers: list[dict],
    pin: str = "",
    vectors: list[dict] | None = None,
    quant: str = "winsor_p95",
) -> dict[str, Any]:
    weights = formulate(name, layers, pin)
    spec = compile_spec(weights, vectors)
    envelope = {
        "type": "local_juniorllm_envelope",
        "name": name,
        "weights_id": weights.get("id"),
        "spec": spec,
        "quant": quant,
        "pin": pin,
        "precision": "I2_S",
        "backend": "local_trit",
        "model_pull": False,
        "ts": time.time(),
        "protocol": "goldend-osai-omega/1",
    }
    path = MODELS / f"{name}_{weights.get('id', 'noid')}.json"
    path.write_text(json.dumps(envelope, indent=2))
    with LEDGER.open("a") as f:
        f.write(json.dumps(envelope) + "\n")
    return envelope
