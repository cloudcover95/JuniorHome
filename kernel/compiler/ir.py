#!/usr/bin/env python3
"""Typed IR for the JuniorCloud SDK compiler.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import Any

def make_ir(
    name: str,
    layers: list[dict],
    quant: str = "winsor_p95",
    vectors: list[dict] | None = None,
    pin: str = "",
) -> dict[str, Any]:
    return {
        "ir_version": 1,
        "name": name,
        "quant": quant,
        "layers": layers,
        "vectors": vectors or [],
        "pin": pin,
        "backend": "junior_trit_mcp",
        "model_pull": False,
        "protocol": "goldend-osai-omega/1",
    }

def validate_ir(ir: dict) -> list[str]:
    issues = []
    if ir.get("ir_version") != 1:
        issues.append("bad_ir_version")
    if not ir.get("name"):
        issues.append("missing_name")
    if ir.get("model_pull") is not False:
        issues.append("model_pull_must_be_false")
    if ir.get("backend") != "junior_trit_mcp":
        issues.append("unexpected_backend")
    return issues
