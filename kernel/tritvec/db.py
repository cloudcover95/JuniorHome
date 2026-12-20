#!/usr/bin/env python3
"""Custom trit vector database / index.
Protocol: goldend-osai-omega/1

Stores I2_S packed vectors with metadata. Local JSONL + simple in-memory index.
Suitable for JuniorHome notes, skill-pins, and small retrieval.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
DB_PATH = VAULT / "tritvec.jsonl"
VAULT.mkdir(parents=True, exist_ok=True)

def insert(vec_hex: str, meta: dict | None = None, source: str = "user") -> dict[str, Any]:
    entry = {
        "ts": time.time(),
        "vec": vec_hex,
        "meta": meta or {},
        "source": source,
        "protocol": "goldend-osai-omega/1",
    }
    with DB_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry

def load_all() -> list[dict]:
    if not DB_PATH.is_file():
        return []
    rows = []
    for line in DB_PATH.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows

def search_by_meta(key: str, value: str) -> list[dict]:
    return [r for r in load_all() if r.get("meta", {}).get(key) == value]
