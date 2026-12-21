#!/usr/bin/env python3
"""Vault runtime entry. Receipt sink.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from pathlib import Path

MESH = Path.home() / ".juniorhome" / "gaia_mesh"


def status() -> dict:
    MESH.mkdir(parents=True, exist_ok=True)
    return {
        "runtime": "vault",
        "mesh": str(MESH),
        "files": len(list(MESH.glob("*.jsonl"))),
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
