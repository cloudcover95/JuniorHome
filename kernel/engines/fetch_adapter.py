#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorFetch -> notes + tritvec offline RAG adapter.

Keeps legacy `index_chunk(text, source_path, vec_hex="")` backward-compatible while
adding a deterministic pure-stdlib `JuniorFetchIndexer` using Winsor-P95 ->
junior_absmean -> 256-trit I2_S signatures (64 bytes = 128 hex chars) and Hamming
similarity search (zero network pulls, air-gap safe).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
EMBED_TRITS = 256  # 64 bytes = 128 hex chars
SUPPORTED_EXTS = {".md", ".txt", ".py", ".toml", ".json", ".c", ".h", ".rs", ".sh"}
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "build",
    "bin",
    "target",
    "01_legal",
    "02_assets",
    "financial",
    "juniorcloud-ops",
    "juniorcloud-legal",
    ".ssh",
    ".aws",
    ".gnupg",
}
_I2S_ENC = {0: 0, 1: 1, -1: 2}


def index_chunk(text: str, source_path: str, vec_hex: str = "") -> Dict[str, Any]:
    """Record a fetched chunk into tritvec under the notes runtime (lazy DB import)."""
    try:
        from kernel.tritvec.db import insert as tritvec_insert
    except Exception:
        return {"skipped": True, "source": "juniorfetch", "path": source_path}
    try:
        sig = vec_hex or text_to_i2s_hex(text)
        return tritvec_insert(
            sig,
            meta={"runtime": "notes", "source": "juniorfetch", "path": source_path, "preview": text[:120]},
            source="juniorfetch",
        )
    except OSError:
        return {"skipped": True, "reason": "vault_not_writable", "path": source_path}


def text_to_i2s_hex(text: str, n_trits: int = EMBED_TRITS) -> str:
    """Deterministic bag-of-trigrams + Winsor-P95 -> junior_absmean -> I2_S hex signature."""
    n = ((max(16, n_trits) + 3) // 4) * 4
    acc = [0.0] * n
    s = (text or "").lower()
    if not s:
        return "00" * (n // 4)
    tokens = [tok for tok in "".join(ch if ch.isalnum() else " " for ch in s).split() if len(tok) >= 2]
    features = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append(tok[i : i + 3])
    if not features:
        features = [s[:16]]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % n
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        acc[idx] += sign

    abs_sorted = sorted(abs(v) for v in acc)
    cap = abs_sorted[int(0.95 * (n - 1))] or 1.0
    clipped = [max(-cap, min(cap, v)) for v in acc]
    scale = (sum(abs(v) for v in clipped) / float(n)) or 1.0
    thresh = 0.5 * scale
    trits = [1 if v > thresh else (-1 if v < -thresh else 0) for v in clipped]
    out = bytearray(n // 4)
    for b in range(len(out)):
        byte = 0
        base = b << 2
        for k in range(4):
            byte |= _I2S_ENC[trits[base + k]] << (k << 1)
        out[b] = byte
    return bytes(out).hex()


def i2s_hamming(hex_a: str, hex_b: str) -> int:
    ba, bb = bytes.fromhex(hex_a), bytes.fromhex(hex_b)
    n = min(len(ba), len(bb))
    if hasattr(int, "bit_count"):
        diff = sum((ba[i] ^ bb[i]).bit_count() for i in range(n))
    else:
        diff = sum(bin(ba[i] ^ bb[i]).count("1") for i in range(n))
    return diff + abs(len(ba) - len(bb)) * 8


def chunk_text(text: str, chunk_chars: int = 800, overlap: int = 120) -> List[str]:
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [clean]
    out: List[str] = []
    pos = 0
    step = max(1, chunk_chars - overlap)
    while pos < len(clean):
        piece = clean[pos : pos + chunk_chars].strip()
        if piece:
            out.append(piece)
        pos += step
    return out


class JuniorFetchIndexer:
    """Offline local file chunker & I2_S Hamming retrieval index."""

    def __init__(self, store_path: Optional[Path] = None) -> None:
        self.store_path = Path(store_path) if store_path else None
        self.entries: List[Dict[str, Any]] = []
        if self.store_path and self.store_path.is_file():
            self._load()

    def _load(self) -> None:
        if not self.store_path:
            return
        self.entries = []
        for ln in self.store_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    self.entries.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue

    def _append(self, row: Dict[str, Any]) -> None:
        self.entries.append(row)
        if self.store_path:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            with self.store_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    def add_document(self, doc_id: str, text: str, meta: Optional[Dict[str, Any]] = None) -> int:
        chunks = chunk_text(text)
        for idx, piece in enumerate(chunks):
            self._append(
                {
                    "protocol": PROTOCOL,
                    "doc_id": doc_id,
                    "chunk_idx": idx,
                    "vec": text_to_i2s_hex(piece),
                    "text": piece[:1000],
                    "meta": meta or {},
                }
            )
        return len(chunks)

    def index_directory(self, root: str | Path, max_files: int = 200) -> Dict[str, Any]:
        t0 = time.perf_counter()
        base = Path(root).resolve()
        files_seen = 0
        chunks_added = 0
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in sorted(dirnames) if d.lower() not in SKIP_DIRS]
            for fn in sorted(filenames):
                if files_seen >= max_files:
                    break
                fp = Path(dirpath) / fn
                if fp.suffix.lower() not in SUPPORTED_EXTS or not fp.is_file() or fp.is_symlink():
                    continue
                if fp.stat().st_size > 256_000:
                    continue
                text = fp.read_text(encoding="utf-8", errors="ignore")
                rel = str(fp.relative_to(base))
                chunks_added += self.add_document(rel, text, {"path": rel, "bytes": fp.stat().st_size})
                files_seen += 1
            if files_seen >= max_files:
                break
        return {
            "protocol": PROTOCOL,
            "root": str(base),
            "files_indexed": files_seen,
            "chunks_added": chunks_added,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_hex = text_to_i2s_hex(query)
        vecs = [row.get("vec", "") for row in self.entries]
        try:
            from kernel.bench.i2s_protocol_opt import i2s_hamming_batch
            dists = i2s_hamming_batch(q_hex, vecs)
        except Exception:
            dists = [i2s_hamming(q_hex, v) for v in vecs]
        scored: List[Tuple[int, Dict[str, Any]]] = list(zip(dists, self.entries))
        scored.sort(key=lambda item: item[0])
        return [
            {
                "distance": d,
                "doc_id": r["doc_id"],
                "chunk_idx": r["chunk_idx"],
                "preview": r["text"][:180],
                "vec_prefix": r["vec"][:16],
            }
            for d, r in scored[:top_k]
        ]


def search_local(query: str, target_dir: str | Path, top_k: int = 5, max_files: int = 120) -> Dict[str, Any]:
    ix = JuniorFetchIndexer()
    stats = ix.index_directory(target_dir, max_files=max_files)
    hits = ix.search(query, top_k=top_k)
    return {"protocol": PROTOCOL, "query": query, "index": stats, "hits": hits}


def selftest(prev_tip: str = "f459a71") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "calc_fast.md").write_text("LibreOffice Calc UNO openpyxl fast path sub 100ms zero vision tokens.", encoding="utf-8")
        (root / "ternary_4b.md").write_text("BitNet 4B ternary TQ2_0 GGUF v3 header C99 forward pass M4 16GB budget.", encoding="utf-8")
        (root / "obsidian_chain.md").write_text("Obsidian vault ledger sha256 prev pack text close chain verification.", encoding="utf-8")
        store = root / "fetch_tritvec.jsonl"
        ix = JuniorFetchIndexer(store_path=store)
        stats = ix.index_directory(root)
        hits = ix.search("TQ2_0 GGUF ternary C99 forward pass", top_k=2)
        assert stats["files_indexed"] == 3 and stats["chunks_added"] == 3
        assert hits and hits[0]["doc_id"] == "ternary_4b.md", hits
        note = f"receipt: fetch_adapter selftest | files={stats['files_indexed']} | top={hits[0]['doc_id']} | rate={RATE}"
        h = hashlib.sha256()
        h.update(prev_tip.encode("utf-8"))
        h.update(bytes.fromhex(hits[0]["vec_prefix"]))
        h.update(note.encode("utf-8"))
        return {
            "protocol": PROTOCOL,
            "selftest": "PASS",
            "index": stats,
            "top_hit": hits[0],
            "note": note,
            "close": h.hexdigest()[:16],
        }


def gaia_receipt(signal: str = "fetch_adapter JuniorFetch offline tritvec retrieval adapter",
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
    note = (f"gaia_receipt fetch_adapter i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "fetch_adapter",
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
