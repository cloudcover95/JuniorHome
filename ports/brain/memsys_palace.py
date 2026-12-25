#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compressed MemSys Topological Palace, Knowledge Graph & Toy Module-SIS Integrity.

Unifies:
  - JuniorMemSys-Suite/junior_memsys_suite/lattice/msis_commit.py (Q=8380417, N=16, M=32)
  - JuniorMemSys-Suite/junior_memsys_suite/core/knowledge_graph.py (stdlib JSONL, zero networkx)
  - JuniorAGI_SDK/memsys/core.py (short-term -> long-term -> episodic consolidation)
  - JuniorMemSys-Suite/junior_memsys_suite/core/palace.py (wing/hall/room + I2_S bit-drift)

Note: msis_commit is a local integrity commitment over ternary vectors ONLY —
NOT a SNARK, NOT Jolt, NOT NIST ML-DSA (`ml_kem=False`).
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kernel.engines.fetch_adapter import i2s_hamming, text_to_i2s_hex  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
MSIS_Q = 8380417
MSIS_N = 16
MSIS_M = 32


def _msis_matrix(seed: bytes) -> List[List[int]]:
    rows: List[List[int]] = []
    h = seed
    for _ in range(MSIS_N):
        row: List[int] = []
        for _j in range(MSIS_M):
            h = hashlib.sha256(h).digest()
            row.append(int.from_bytes(h[:4], "big") % MSIS_Q)
        rows.append(row)
    return rows


def _clamp3(xs: List[int]) -> List[int]:
    out = [1 if x > 0 else (-1 if x < 0 else 0) for x in xs[:MSIS_M]]
    while len(out) < MSIS_M:
        out.append(0)
    return out


def msis_commit(trits: List[int], seed: bytes = b"junior-msis-v0") -> Dict[str, Any]:
    """Toy Module-SIS commitment over clamped ternary vector (local integrity only)."""
    mat = _msis_matrix(seed)
    zz = _clamp3(trits)
    vec = [sum(a * x for a, x in zip(row, zz)) % MSIS_Q for row in mat]
    return {"seed_hex": seed.hex(), "c": vec, "q": MSIS_Q, "n": MSIS_N, "m": MSIS_M, "ml_kem": False}


def msis_verify(trits: List[int], commit_obj: Dict[str, Any]) -> bool:
    seed = bytes.fromhex(str(commit_obj.get("seed_hex", "")))
    return msis_commit(trits, seed=seed)["c"] == list(commit_obj.get("c", []))


def i2s_hex_to_trits(hex_str: str, n: int = MSIS_M) -> List[int]:
    raw = bytes.fromhex(hex_str)
    dec = {0: 0, 1: 1, 2: -1, 3: 0}
    out: List[int] = []
    for byte in raw:
        for k in range(4):
            if len(out) >= n:
                return out
            out.append(dec[(byte >> (k << 1)) & 0x3])
    while len(out) < n:
        out.append(0)
    return out


class MemSysConsolidator:
    """Short-term -> long-term -> episodic tiered memory (from JuniorAGI_SDK/memsys)."""

    def __init__(self, max_short_term: int = 50, max_long_term: int = 1000) -> None:
        self.short_term: List[Dict[str, Any]] = []
        self.long_term: List[Dict[str, Any]] = []
        self.episodic: List[Dict[str, Any]] = []
        self.max_short_term = max_short_term
        self.max_long_term = max_long_term

    def remember(self, item: Any, memory_type: str = "short") -> Dict[str, Any]:
        rec = {"ts": time.time(), "type": memory_type, "item": item}
        if memory_type == "short":
            self.short_term.append(rec)
            if len(self.short_term) > self.max_short_term:
                moved = self.short_term.pop(0)
                moved["type"] = "long_consolidated"
                self.long_term.append(moved)
                if len(self.long_term) > self.max_long_term:
                    self.long_term.pop(0)
        elif memory_type == "long":
            self.long_term.append(rec)
        else:
            self.episodic.append(rec)
        return rec

    def recall(self, memory_type: str = "all") -> List[Dict[str, Any]]:
        if memory_type == "short":
            return list(self.short_term[-10:])
        if memory_type == "long":
            return list(self.long_term[-20:])
        if memory_type == "episodic":
            return list(self.episodic[-10:])
        return list(self.short_term[-5:] + self.long_term[-10:])


class TopologicalKnowledgeGraph:
    """Stdlib JSONL-persisted directed knowledge graph (zero networkx dependency)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else None
        self.triples: List[Dict[str, Any]] = []
        if self.db_path and self.db_path.is_file():
            for ln in self.db_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.strip():
                    try:
                        self.triples.append(json.loads(ln))
                    except json.JSONDecodeError:
                        continue

    def add_triple(self, subject: str, predicate: str, obj: str, q_mark: float = 1.0) -> Dict[str, Any]:
        row = {"s": subject, "p": predicate, "o": obj, "q_mark": round(float(q_mark), 4), "ts": time.time()}
        self.triples.append(row)
        if self.db_path:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self.db_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        return row

    def query(self, entity: str) -> List[Tuple[str, str, str]]:
        return [(t["s"], t["p"], t["o"]) for t in self.triples if t["s"] == entity or t["o"] == entity]


class MemoryPalace:
    """Wing / Hall / Room memory store sealed with I2_S bit-drift + MSIS commitment."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root else None
        self.rooms: List[Dict[str, Any]] = []
        self.consolidator = MemSysConsolidator(max_short_term=16, max_long_term=256)
        self.kg = TopologicalKnowledgeGraph(db_path=(self.root / "kg_triples.jsonl") if self.root else None)

    def store(self, wing: str, hall: str, room: str, content: str, q_mark: float = 1.0) -> Dict[str, Any]:
        sig_hex = text_to_i2s_hex(content)
        trits = i2s_hex_to_trits(sig_hex, n=MSIS_M)
        com = msis_commit(trits)
        entry = {
            "protocol": PROTOCOL,
            "wing": wing,
            "hall": hall,
            "room": room,
            "i2s_hex": sig_hex,
            "msis_commit": com,
            "q_mark": round(float(q_mark), 4),
            "content": content[:2000],
            "ts": time.time(),
        }
        self.rooms.append(entry)
        self.consolidator.remember({"wing": wing, "hall": hall, "room": room, "i2s_prefix": sig_hex[:16]}, "short")
        self.kg.add_triple(f"{wing}/{hall}", "contains", room, q_mark=q_mark)
        if self.root:
            rfile = self.root / wing / hall / f"{room}.json"
            rfile.parent.mkdir(parents=True, exist_ok=True)
            rfile.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        return entry

    def bit_drift_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_hex = text_to_i2s_hex(query)
        scored = [(i2s_hamming(q_hex, r["i2s_hex"]), r) for r in self.rooms]
        scored.sort(key=lambda item: item[0])
        return [
            {
                "distance": d,
                "path": f"{r['wing']}/{r['hall']}/{r['room']}",
                "msis_ok": msis_verify(i2s_hex_to_trits(r["i2s_hex"], MSIS_M), r["msis_commit"]),
                "preview": r["content"][:160],
            }
            for d, r in scored[:top_k]
        ]


def selftest(prev_tip: str = "f459a71") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        palace = MemoryPalace(root=Path(td) / "palace")
        e1 = palace.store("brain", "ternary_4b", "budget_m4", "JuniorBitNet 4B TQ2_0 fits inside 16 GB M4 with q8_0 KV cache.")
        e2 = palace.store("agent", "calc", "fast_path", "LibreOffice Calc UNO and OOXML path runs under 100 ms with zero vision tokens.")
        trits = i2s_hex_to_trits(e1["i2s_hex"], MSIS_M)
        assert msis_verify(trits, e1["msis_commit"]) is True
        tampered = list(trits)
        tampered[0] = -1 if tampered[0] != -1 else 1
        assert msis_verify(tampered, e1["msis_commit"]) is False

        hits = palace.bit_drift_search("TQ2_0 4B M4 budget", top_k=2)
        assert hits and hits[0]["path"] == "brain/ternary_4b/budget_m4" and hits[0]["msis_ok"] is True
        triples = palace.kg.query("brain/ternary_4b")
        assert len(triples) == 1

        # Test overflow consolidation
        mc = MemSysConsolidator(max_short_term=2, max_long_term=4)
        for i in range(4):
            mc.remember(f"item-{i}", "short")
        assert len(mc.short_term) == 2 and len(mc.long_term) == 2

        note = f"receipt: memsys_palace selftest | rooms={len(palace.rooms)} | msis_verified=true | top={hits[0]['path']} | rate={RATE}"
        h = hashlib.sha256()
        h.update(prev_tip.encode("utf-8"))
        h.update(bytes.fromhex(e1["i2s_hex"][:16]))
        h.update(note.encode("utf-8"))
        return {
            "protocol": PROTOCOL,
            "selftest": "PASS",
            "rooms": len(palace.rooms),
            "msis_tamper_detected": True,
            "top_hit": hits[0],
            "kg_edges": len(palace.kg.triples),
            "consolidated_long_term": len(mc.long_term),
            "ml_kem": False,
            "note": note,
            "close": h.hexdigest()[:16],
        }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
