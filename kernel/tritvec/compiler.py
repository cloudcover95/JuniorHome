#!/usr/bin/env python3
"""Trit vector compiler.
Protocol: goldend-osai-omega/1

Turns formulated weights + trit vectors into a small local inference spec
that the existing trit MCP / kernels can consume. No external deps.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
SPECS = VAULT / "compiled"
SPECS.mkdir(parents=True, exist_ok=True)

def compile_spec(weights: dict, vectors: list[dict] | None = None) -> dict[str, Any]:
    """Produce a local inference spec from formulated weights and optional vectors."""
    spec = {
        "type": "compiled_trit_spec",
        "weights_id": weights.get("id", ""),
        "name": weights.get("name", ""),
        "layers": weights.get("layers", []),
        "precision": "I2_S",
        "vector_count": len(vectors or []),
        "backend": "junior_trit_mcp",
        "model_pull": False,
        "protocol": "goldend-osai-omega/1",
    }
    path = SPECS / f"{weights.get('name', 'spec')}_{weights.get('id', 'noid')}.json"
    path.write_text(json.dumps(spec, indent=2))
    return spec
