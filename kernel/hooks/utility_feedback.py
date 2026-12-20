#!/usr/bin/env python3
"""JuniorHome utility hooks and feedback.
Protocol: goldend-osai-omega/1

Central place for runtimes and inference modules to report status back into Home.
Writes both a Gaia receipt and an Obsidian group note.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

try:
    from kernel.notes.obsidian_groups import ensure_groups, group_for_runtime
except ImportError:
    def ensure_groups():
        return {}
    def group_for_runtime(r):
        return "runtime"

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note, prev="", pack=b""):
        return "no_emitter"

MESH = Path.home() / ".juniorhome" / "gaia_mesh"
MESH.mkdir(parents=True, exist_ok=True)
FEEDBACK_LOG = MESH / "utility_feedback.jsonl"

def hook(source: str, status: str, detail: dict | None = None, runtime: str | None = None) -> dict:
    """Report a utility event. Lands in Gaia mesh + Obsidian group."""
    ts = time.time()
    entry = {
        "ts": ts,
        "source": source,
        "status": status,
        "detail": detail or {},
        "protocol": "goldend-osai-omega/1",
    }
    close = emit_receipt(f"utility_feedback source={source} status={status}")
    entry["gaia_close"] = close

    with FEEDBACK_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")

    groups = ensure_groups()
    group_name = group_for_runtime(runtime) if runtime else "runtime"
    if source == "icosa_trit":
        group_name = "icosa"
    elif source.startswith("gate"):
        group_name = "gates"
    elif source.startswith("gaia"):
        group_name = "gaia"
    elif source.startswith("train"):
        group_name = "training"

    gpath = groups.get(group_name)
    if gpath:
        note = gpath / f"{int(ts)}_{source}.md"
        note.write_text(
            f"---\nsource: {source}\nstatus: {status}\ngaia_close: {close}\n---\n\n# {source}\n\n{status}\n\n```json\n{json.dumps(detail or {}, indent=2)}\n```\n"
        )
    return entry

if __name__ == "__main__":
    print(json.dumps(hook("icosa_trit", "cycle_complete", {"turns": 3}), indent=2))
