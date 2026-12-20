#!/usr/bin/env python3
"""Layer stack: tiny / mini / short / long.
Protocol: goldend-osai-omega/1

Each layer has a role. Constraint checks run before any handoff.
"""
from __future__ import annotations

from typing import Any

LAYERS = {
    "tiny": {
        "role": "single-envelope pack and score",
        "max_params": 10_000,
        "horizon": "one shot",
        "phase": 0,
    },
    "mini": {
        "role": "small trained net + constraint-checked envelope",
        "max_params": 100_000,
        "horizon": "few steps",
        "phase": 1,
    },
    "short": {
        "role": "multi-step plan across 2–4 repos with receipt chain",
        "max_params": 1_000_000,
        "horizon": "session",
        "phase": 1,
    },
    "long": {
        "role": "cross-repo coordination with dialect identity and compliance gates",
        "max_params": None,
        "horizon": "multi-session",
        "phase": "operator",
    },
}

REQUIRED = {
    "protocol": "goldend-osai-omega/1",
    "model_pull": False,
    "mint": False,
    "socket": False,
    "rate": 0.05,
}

def check_constraints(entry: dict[str, Any]) -> list[str]:
    issues = []
    for k, v in REQUIRED.items():
        if entry.get(k) != v:
            issues.append(f"{k}={entry.get(k)!r} expected {v!r}")
    if entry.get("binding") is True:
        issues.append("binding_must_be_false_by_default")
    return issues

def layer_info(name: str) -> dict[str, Any]:
    return dict(LAYERS.get(name, {}))
