#!/usr/bin/env python3
"""JuniorFetch → notes + tritvec adapter.
Protocol: goldend-osai-omega/1

Local offline file search results can be packed and inserted into tritvec.
"""
from __future__ import annotations

from typing import Any

try:
    from kernel.tritvec.db import insert as tritvec_insert
except ImportError:
    def tritvec_insert(vec_hex, meta=None, source="fetch"):
        return {"skipped": True}

def index_chunk(text: str, source_path: str, vec_hex: str = "") -> dict[str, Any]:
    """Record a fetched chunk into tritvec under the notes runtime."""
    return tritvec_insert(
        vec_hex or "00",
        meta={"runtime": "notes", "source": "juniorfetch", "path": source_path, "preview": text[:120]},
        source="juniorfetch",
    )
