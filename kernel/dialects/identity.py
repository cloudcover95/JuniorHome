#!/usr/bin/env python3
"""Homogeneous op identity for goldend dialects.
Protocol: goldend-osai-omega/1

Identity is independent of lowering backend.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

def signature_hash(operands: list[str], attrs: dict[str, Any]) -> str:
    material = json.dumps({"operands": operands, "attrs": attrs}, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()[:16]

def make_identity(dialect: str, op_name: str, operands: list[str], attrs: dict[str, Any] | None = None) -> dict[str, Any]:
    attrs = attrs or {}
    return {
        "dialect": dialect,
        "op": op_name,
        "sig": signature_hash(operands, attrs),
        "operands": operands,
        "attrs": attrs,
    }

def same_identity(a: dict, b: dict) -> bool:
    return a.get("dialect") == b.get("dialect") and a.get("op") == b.get("op") and a.get("sig") == b.get("sig")

def is_refinement(child: dict, parent: dict) -> bool:
    """Declared refinement (e.g. trit.i2s_gemv refines home.infer)."""
    refinements = {
        ("trit", "i2s_gemv"): ("home", "infer"),
        ("trit", "i2s_pack"): ("tritvec", "insert"),
        ("tritvec", "search"): ("home", "retrieve"),
    }
    return refinements.get((child.get("dialect"), child.get("op"))) == (parent.get("dialect"), parent.get("op"))
