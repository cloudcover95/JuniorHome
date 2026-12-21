#!/usr/bin/env python3
"""Dialect identity for the stock research path.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import hashlib
from typing import Any

DIALECT = "goldend"
OP = "stock.research"


def identity(payload: dict[str, Any]) -> dict[str, str]:
    material = f"{DIALECT}|{OP}|{payload.get('asset_id')}|{payload.get('action')}"
    sig = hashlib.sha256(material.encode()).hexdigest()[:16]
    return {"dialect": DIALECT, "op": OP, "sig": sig}
