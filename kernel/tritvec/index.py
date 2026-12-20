#!/usr/bin/env python3
"""Simple in-memory index over the tritvec JSONL.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

try:
    from kernel.tritvec.db import load_all
except ImportError:
    def load_all() -> list[dict]:
        return []

class TritVecIndex:
    def __init__(self) -> None:
        self.by_meta: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        self.rows: list[dict] = []
        self.rebuild()

    def rebuild(self) -> None:
        self.rows = load_all()
        self.by_meta.clear()
        for i, row in enumerate(self.rows):
            for k, v in row.get("meta", {}).items():
                self.by_meta[k][str(v)].append(i)

    def filter_meta(self, key: str, value: str) -> list[dict]:
        idxs = self.by_meta.get(key, {}).get(str(value), [])
        return [self.rows[i] for i in idxs]

    def hamming(self, a: str, b: str) -> int:
        """Byte-wise Hamming on hex strings (padded)."""
        ba, bb = bytes.fromhex(a), bytes.fromhex(b)
        n = min(len(ba), len(bb))
        return sum(bin(ba[i] ^ bb[i]).count("1") for i in range(n)) + abs(len(ba) - len(bb)) * 8

    def nearest(self, query_hex: str, candidates: list[dict] | None = None, k: int = 5) -> list[dict]:
        pool = candidates if candidates is not None else self.rows
        scored = []
        for row in pool:
            d = self.hamming(query_hex, row.get("vec", ""))
            scored.append((d, row))
        scored.sort(key=lambda x: x[0])
        return [{"distance": d, "row": r} for d, r in scored[:k]]
