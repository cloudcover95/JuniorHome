#!/usr/bin/env python3
"""Media runtime entry. Local notes only.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from pathlib import Path

NOTES = Path.home() / ".juniorhome" / "notes"


def status() -> dict:
    NOTES.mkdir(parents=True, exist_ok=True)
    return {
        "runtime": "media",
        "notes": str(NOTES),
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
