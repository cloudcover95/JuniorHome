#!/usr/bin/env python3
"""Local Gaia-mesh consensus.
Protocol: goldend-osai-omega/1

Aggregates receipts from ~/.juniorhome/gaia_mesh/*.jsonl and produces a
simple majority close over the most recent N receipts. No network.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

MESH_DIR = Path.home() / ".juniorhome" / "gaia_mesh"

def load_recent(n: int = 32) -> list[dict]:
    if not MESH_DIR.is_dir():
        return []
    rows: list[dict] = []
    for path in MESH_DIR.glob("*.jsonl"):
        try:
            lines = path.read_text().splitlines()
            for line in lines[-n:]:
                if line.strip():
                    rows.append(json.loads(line))
        except Exception:
            continue
    rows.sort(key=lambda r: r.get("ts", 0))
    return rows[-n:]

def consensus_close(n: int = 16) -> dict[str, Any]:
    """Majority close over recent receipts. Local only."""
    recent = load_recent(n)
    if not recent:
        return {"ok": False, "reason": "empty_mesh", "close": ""}
    closes = [r.get("close", "") for r in recent if r.get("close")]
    if not closes:
        return {"ok": False, "reason": "no_closes", "close": ""}
    counts = Counter(closes)
    top, count = counts.most_common(1)[0]
    ok = count > len(closes) // 2
    # Canonical note over the agreed close
    note = f"gaia_mesh_consensus n={len(closes)} agree={count}"
    h = hashlib.sha256()
    h.update(top.encode())
    h.update(note.encode())
    final = h.hexdigest()[:16]
    return {
        "ok": ok,
        "majority_close": top,
        "agree_count": count,
        "total": len(closes),
        "close": final,
        "note": note,
        "protocol": "goldend-osai-omega/1",
    }

if __name__ == "__main__":
    print(json.dumps(consensus_close(), indent=2))
