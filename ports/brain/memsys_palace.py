#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compressed MemSys Topological Palace, Knowledge Graph & Toy Module-SIS Integrity.

Unifies:
  - JuniorMemSys/junior_memsys_suite/lattice/msis_commit.py (Q=8380417, N=16, M=32)
  - JuniorMemSys/junior_memsys_suite/core/knowledge_graph.py (stdlib JSONL, zero networkx)
  - JuniorAGI_SDK/memsys/core.py (short-term -> long-term -> episodic consolidation)
  - JuniorMemSys/junior_memsys_suite/core/palace.py (wing/hall/room + I2_S bit-drift)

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

    def __init__(self, max_short_term: int = 50, max_long_term: int = 1000,
                 persist_path: Optional[Path] = None) -> None:
        self.short_term: List[Dict[str, Any]] = []
        self.long_term: List[Dict[str, Any]] = []
        self.episodic: List[Dict[str, Any]] = []
        self.max_short_term = max_short_term
        self.max_long_term = max_long_term
        # Long tier persists as JSONL (one record per line, append-only);
        # reload on construction so consolidation survives restarts.
        self.persist_path = Path(persist_path) if persist_path else None
        if self.persist_path and self.persist_path.is_file():
            for ln in self.persist_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.strip():
                    try:
                        self.long_term.append(json.loads(ln))
                    except json.JSONDecodeError:
                        continue
            self.long_term = self.long_term[-self.max_long_term:]

    def _persist_long(self, rec: Dict[str, Any]) -> None:
        if self.persist_path:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            with self.persist_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")

    def remember(self, item: Any, memory_type: str = "short") -> Dict[str, Any]:
        rec = {"ts": time.time(), "type": memory_type, "item": item}
        if memory_type == "short":
            self.short_term.append(rec)
            if len(self.short_term) > self.max_short_term:
                moved = self.short_term.pop(0)
                moved["type"] = "long_consolidated"
                self.long_term.append(moved)
                self._persist_long(moved)
                if len(self.long_term) > self.max_long_term:
                    self.long_term.pop(0)
        elif memory_type == "long":
            self.long_term.append(rec)
            self._persist_long(rec)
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
        self.etch_digests: Dict[str, str] = {}
        self.transition_counts: Dict[str, Dict[str, int]] = {}
        self._last_room_path: Optional[str] = None
        self.consolidator = MemSysConsolidator(
            max_short_term=16, max_long_term=256,
            persist_path=(self.root / "consolidator_long.jsonl") if self.root else None)
        # Close-linked palace ledger (mem_ledger_array alignment): every
        # room store emits one prev/close record compatible with
        # ports.osai.vault.verify_close_chain via obsidian_ledger format.
        self.ledger_path = (self.root / "palace_ledger.jsonl") if self.root else None
        self.ledger_records: List[Dict[str, Any]] = []
        self.kg = TopologicalKnowledgeGraph(db_path=(self.root / "kg_triples.jsonl") if self.root else None)

    def _record_transition(self, room_path: str) -> None:
        if self._last_room_path and self._last_room_path != room_path:
            bucket = self.transition_counts.setdefault(self._last_room_path, {})
            bucket[room_path] = bucket.get(room_path, 0) + 1
            self.kg.add_triple(self._last_room_path, "precedes", room_path, q_mark=1.0)
        self._last_room_path = room_path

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
        entry["ledger"] = self._emit_ledger_record(wing, hall, room, sig_hex)
        rpath = f"{wing}/{hall}/{room}"
        self.etch_digests[rpath] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        self._record_transition(rpath)
        self.consolidator.remember({"wing": wing, "hall": hall, "room": room, "i2s_prefix": sig_hex[:16]}, "short")
        self.kg.add_triple(f"{wing}/{hall}", "contains", room, q_mark=q_mark)
        if self.root:
            rfile = self.root / wing / hall / f"{room}.json"
            rfile.parent.mkdir(parents=True, exist_ok=True)
            rfile.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        return entry

    def delta_etch(self, wing: str, hall: str, room: str, content: str, q_mark: float = 1.0) -> Dict[str, Any]:
        """v0.5 Incremental Indexing: only re-etches room when SHA-256 content delta is detected."""
        rpath = f"{wing}/{hall}/{room}"
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if self.etch_digests.get(rpath) == digest:
            self._record_transition(rpath)
            return {"protocol": PROTOCOL, "status": "skipped_unchanged", "path": rpath, "sha256_16": digest[:16]}
        self.rooms = [r for r in self.rooms if f"{r['wing']}/{r['hall']}/{r['room']}" != rpath]
        stored = self.store(wing, hall, room, content, q_mark=q_mark)
        return {
            "protocol": PROTOCOL,
            "status": "delta_etched",
            "path": rpath,
            "sha256_16": digest[:16],
            "i2s_hex": stored["i2s_hex"],
        }

    def predict_future_patterns(self, seed_path_or_query: str, horizon: int = 3) -> Dict[str, Any]:
        """v0.5 Forward Pattern Predictor: combines room transition Markov weights + I2_S bit-drift."""
        by_path = {f"{r['wing']}/{r['hall']}/{r['room']}": r for r in self.rooms}
        if seed_path_or_query in by_path:
            anchor_path = seed_path_or_query
            anchor_hex = by_path[anchor_path]["i2s_hex"]
        else:
            hits = self.bit_drift_search(seed_path_or_query, top_k=1)
            anchor_path = hits[0]["path"] if hits else ""
            anchor_hex = by_path[anchor_path]["i2s_hex"] if anchor_path in by_path else text_to_i2s_hex(seed_path_or_query)

        trans = self.transition_counts.get(anchor_path, {})
        trans_total = float(sum(trans.values()) or 1.0)
        candidates: List[Dict[str, Any]] = []
        other_items = [(path, room) for path, room in by_path.items() if path != anchor_path]
        other_hexes = [room["i2s_hex"] for _, room in other_items]
        try:
            from kernel.bench.i2s_protocol_opt import i2s_hamming_batch
            other_drifts = i2s_hamming_batch(anchor_hex, other_hexes)
        except Exception:
            other_drifts = [i2s_hamming(anchor_hex, h) for h in other_hexes]
        for (path, room), drift in zip(other_items, other_drifts):
            markov_p = trans.get(path, 0) / trans_total
            affinity = max(0.0, 1.0 - (drift / 128.0))
            score = round(0.65 * markov_p + 0.35 * affinity, 6)
            candidates.append(
                {
                    "predicted_path": path,
                    "score": score,
                    "transition_prob": round(markov_p, 4),
                    "bit_drift_distance": drift,
                    "i2s_prefix": room["i2s_hex"][:16],
                }
            )
        candidates.sort(key=lambda c: (-c["score"], c["bit_drift_distance"], c["predicted_path"]))
        return {
            "protocol": PROTOCOL,
            "anchor": anchor_path or seed_path_or_query,
            "horizon": max(1, int(horizon)),
            "predictions": candidates[: max(1, int(horizon))],
        }

    def _emit_ledger_record(self, wing: str, hall: str, room: str, sig_hex: str) -> Dict[str, Any]:
        """Close-linked record: close = sha256(prev || pack || text)[:16].

        Same shape as obsidian_ledger.append_close_entry (group memsys),
        flags false, no SVD. In-memory chain when root is None.
        """
        text = f"palace/{wing}/{hall}/{room}"
        if self.ledger_path:
            from ports.brain.obsidian_ledger import append_close_entry
            row = append_close_entry(self.ledger_path, text=text,
                                     pack_hex=sig_hex[:16], group="memsys",
                                     meta={"wing": wing, "hall": hall, "room": room,
                                           "train": False, "model_pull": False})
        else:
            prev = self.ledger_records[-1]["close"] if self.ledger_records else "0" * 16
            close = hashlib.sha256((prev + sig_hex[:16] + text).encode("utf-8")).hexdigest()[:16]
            row = {"seq": len(self.ledger_records), "prev": prev, "pack": sig_hex[:16],
                   "text": text, "close": close, "group": "memsys",
                   "meta": {"wing": wing, "hall": hall, "room": room,
                            "train": False, "model_pull": False},
                   "protocol": PROTOCOL, "ml_kem": False}
        self.ledger_records.append(row)
        return {"seq": row["seq"], "prev": row["prev"], "close": row["close"]}

    def verify_ledger(self) -> Dict[str, Any]:
        """Recompute the close chain; tamper raises via ok=False report."""
        if self.ledger_path and self.ledger_path.is_file():
            from ports.osai import vault as osai_vault
            return osai_vault.verify_close_chain(self.ledger_path)
        prev = "0" * 16
        for i, row in enumerate(self.ledger_records):
            expect = hashlib.sha256((prev + row["pack"] + row["text"]).encode("utf-8")).hexdigest()[:16]
            if row["prev"] != prev or row["close"] != expect:
                return {"exists": True, "ok": False, "entries": len(self.ledger_records), "first_bad": i}
            prev = row["close"]
        return {"exists": True, "ok": True, "entries": len(self.ledger_records), "tip": prev}

    def bit_drift_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_hex = text_to_i2s_hex(query)
        room_hexes = [r["i2s_hex"] for r in self.rooms]
        try:
            from kernel.bench.i2s_protocol_opt import i2s_hamming_batch
            dists = i2s_hamming_batch(q_hex, room_hexes)
        except Exception:
            dists = [i2s_hamming(q_hex, h) for h in room_hexes]
        scored = list(zip(dists, self.rooms))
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
        assert len(triples) >= 1

        # v0.5 Incremental delta_etch + predict_future_patterns verification
        skip_rep = palace.delta_etch("agent", "calc", "fast_path", "LibreOffice Calc UNO and OOXML path runs under 100 ms with zero vision tokens.")
        assert skip_rep["status"] == "skipped_unchanged"
        etch_rep = palace.delta_etch("vision", "zoom_tag", "quant_feature", "VisionTextEngine quantizes 2D zoom-tag patches into I2_S bit-planes.")
        assert etch_rep["status"] == "delta_etched"
        pred = palace.predict_future_patterns("brain/ternary_4b/budget_m4", horizon=2)
        assert pred["predictions"] and pred["predictions"][0]["predicted_path"] == "agent/calc/fast_path"

        # Test overflow consolidation
        mc = MemSysConsolidator(max_short_term=2, max_long_term=4)
        for i in range(4):
            mc.remember(f"item-{i}", "short")
        assert len(mc.short_term) == 2 and len(mc.long_term) == 2

        # Close-linked ledger + long-tier JSONL persistence alignment
        chain = palace.verify_ledger()
        assert chain["ok"] is True and chain["entries"] == len(palace.ledger_records) >= 3
        assert e2["ledger"]["prev"] == e1["ledger"]["close"]
        mc2 = MemSysConsolidator(max_short_term=2, max_long_term=4,
                                 persist_path=Path(td) / "long.jsonl")
        for i in range(4):
            mc2.remember(f"persist-{i}", "short")
        mc3 = MemSysConsolidator(max_short_term=2, max_long_term=4,
                                 persist_path=Path(td) / "long.jsonl")
        assert len(mc3.long_term) == 2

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


def gaia_receipt(signal: str = "memsys_palace topological palace knowledge graph integrity",
                 prev: str = "0" * 16) -> Dict[str, Any]:
    """Canonical Gaia bridge receipt (additive; no existing behavior changed).

    Deterministic pass per ports/workflows/tri_pack_bridge.py:
    text_to_fieldcore_vec -> Winsor-P95 junior_absmean I2_S pack ->
    canonical_close(prev, pack_hex, structured note). Protocol
    goldend-osai-omega/1, rate 0.05, loopback only; flags
    mint/socket/fetch/model_pull/ue5_launch stay False (hash-seal only,
    no network, no model pull, no UE5 launch).
    """
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from brain.gaia_bus import (  # noqa: E402
        BIND_HOST as _BIND_HOST,
        FLAGS as _FLAGS,
        PROTOCOL as _PROTOCOL,
        RATE as _RATE,
        canonical_close,
        junior_absmean,
        text_to_fieldcore_vec,
    )

    assert _PROTOCOL == "goldend-osai-omega/1" and _RATE == 0.05
    assert _BIND_HOST == "127.0.0.1"
    pack = junior_absmean(text_to_fieldcore_vec(signal))
    note = (f"gaia_receipt memsys_palace i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "memsys_palace",
        "rate": _RATE,
        "bind_host": _BIND_HOST,
        "flags": flags,
        "pack": {"i2s_hex": pack["i2s_hex"], "scale": pack["scale"],
                 "energy": pack["energy"], "active": pack["active"],
                 "n": pack["n"], "tier": pack["tier"]},
        "prev": prev,
        "note": note,
        "close": canonical_close(prev, pack["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
