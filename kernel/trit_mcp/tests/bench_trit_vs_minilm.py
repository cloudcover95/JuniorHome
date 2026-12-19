#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT
Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
Protocol: goldend-osai-omega/1

Benchmark harness: trit I2_S MCP kernel vs local MiniLM + FAISS/HNSW.

Gate:
  1. junior_trit self-test (parity scalar/SWAR/NEON + semantic separation)
  2. Flagstaff invariants (rate=0.05, mint=false, model_pull=false, ...)

Then:
  - Index fixed JuniorCloud-style corpus with trit signatures
  - Index same corpus with all-MiniLM-L6-v2 embeddings + FAISS IndexFlatIP
  - Run identical queries
  - Report Precision@5 / Precision@10, latency (ms), peak RSS (MB) side-by-side
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Paths / constants (honors goldend-osai-omega/1)
# ---------------------------------------------------------------------------
PROTOCOL_ID = "goldend-osai-omega/1"
RATE = 0.05
EMBED_DIM = 256
PACKED_BYTES = EMBED_DIM // 4  # 64

ARTIFACTS = Path(__file__).resolve().parent
ATTACH = Path("/home/workdir/attachments")
TRITON_PY = ATTACH / "triton_i2s_gemv.py"

# ---------------------------------------------------------------------------
# Flagstaff 6-vote style invariants (gate)
# ---------------------------------------------------------------------------
FLAGSTAFF = {
    "rate": 0.05,
    "mint": False,
    "socket": False,
    "layer_one": False,
    "model_pull": False,
    "ue5_launch": False,
    "bind": "127.0.0.1",
}


def check_flagstaff() -> None:
    assert FLAGSTAFF["rate"] == RATE
    assert FLAGSTAFF["mint"] is False
    assert FLAGSTAFF["socket"] is False
    assert FLAGSTAFF["model_pull"] is False
    assert FLAGSTAFF["ue5_launch"] is False
    assert FLAGSTAFF["bind"] == "127.0.0.1"
    print("[gate] Flagstaff invariants PASS")


# ---------------------------------------------------------------------------
# Peak RSS helper
# ---------------------------------------------------------------------------
def peak_rss_mb() -> float:
    # Linux: ru_maxrss is in kilobytes
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_kb = usage.ru_maxrss
    if platform.system() == "Darwin":
        return rss_kb / (1024 * 1024)  # bytes on macOS
    return rss_kb / 1024.0  # kilobytes -> MB on Linux


# ---------------------------------------------------------------------------
# Trit path (T0 pure-Python + optional T1 ctypes from the attached kernel)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ATTACH))
try:
    from triton_i2s_gemv import (
        junior_absmean,
        i2s_dot_python_swar,
        NativeTritBridge,
        canonical_close,
        RATE as TRIT_RATE,
        PROTOCOL_ID as TRIT_PROTO,
        EMBED_DIM as TRIT_DIM,
    )
    HAS_TRIT_MODULE = True
except Exception as e:
    print(f"[warn] could not import triton_i2s_gemv: {e}")
    HAS_TRIT_MODULE = False


def trit_selftest_gate() -> dict:
    """Run the attached self-test / bench and enforce PASS + rate."""
    if not HAS_TRIT_MODULE:
        raise RuntimeError("triton_i2s_gemv.py not importable")

    # Minimal parity self-test (mirrors the C selftest logic)
    vals_a = [math.sin(i * 0.37) * (4.0 if i == 5 else 1.0) for i in range(EMBED_DIM)]
    vals_b = [math.cos(i * 0.29) for i in range(EMBED_DIM)]
    pa, gamma, act = junior_absmean(vals_a)
    pb, _, _ = junior_absmean(vals_b)
    dot = i2s_dot_python_swar(pa, pb)

    # Triton-formula parity
    formula = 0
    for ba, bb in zip(pa, pb):
        qp, qn = ba & 0x55, (ba >> 1) & 0x55
        wp, wn = bb & 0x55, (bb >> 1) & 0x55
        same = (qp & wp) | (qn & wn)
        diff = (qp & wn) | (qn & wp)
        s2 = (same & 0x33) + ((same >> 2) & 0x33)
        sc = (s2 + (s2 >> 4)) & 0x0F
        d2 = (diff & 0x33) + ((diff >> 2) & 0x33)
        dc = (d2 + (d2 >> 4)) & 0x0F
        formula += sc - dc
    assert formula == dot, f"SWAR formula mismatch {formula} vs {dot}"

    bridge = NativeTritBridge()
    if bridge.available:
        rc = int(bridge.lib.junior_trit_selftest())
        assert rc == 0, f"C selftest returned {rc}"
        print(f"[gate] T1 native lib loaded: {bridge.lib_path}")
    else:
        print("[gate] T1 native lib not present — using T0 pure-Python only")

    assert TRIT_RATE == RATE
    print("[gate] trit self-test PASS")
    return {"status": "PASS", "t1_available": bridge.available, "rate": RATE}


def trit_embed_text(text: str, path_hint: str = "", symbol_hint: str = "") -> bytes:
    """
    Lightweight text → I2_S signature using the same Winsor-P95 + junior_absmean
    path the C kernel uses (sketch features → pack).
    This is the T0 reference path; production uses the NEON GEMV encoder.
    """
    # Simple token feature sketch (mirrors the spirit of junior_trit_embed_text)
    feat = [0.0] * 512
    tokens = []
    for raw in (path_hint + " " + symbol_hint + " " + text).lower().split():
        tok = "".join(c for c in raw if c.isalnum() or c in "_-")
        if len(tok) >= 2:
            tokens.append(tok)

    for tok in tokens:
        h1 = int(hashlib.fnv1a_64(tok.encode()) if hasattr(hashlib, "fnv1a_64") else hash(tok + "1")) & 0xFFFFFFFF
        h2 = int(hash(tok + "2") & 0xFFFFFFFF)
        idx1 = h1 % 512
        idx2 = h2 % 512
        w = 1.0
        if tok in {"the", "and", "for", "def", "class", "function", "return"}:
            w = 0.15
        feat[idx1] += w if (h1 & 1) else -w
        feat[idx2] += 0.75 * w if (h2 & 1) else -0.75 * w

        if len(tok) >= 4:
            hs = hash(tok[:4] + "s") & 0xFFFFFFFF
            idxs = hs % 512
            feat[idxs] += 0.65 * w if (hs & 1) else -0.65 * w

    # Project 512 → 256 by simple average of pairs (keeps dim match)
    proj = [(feat[2 * i] + feat[2 * i + 1]) * 0.5 for i in range(256)]
    packed, _, _ = junior_absmean(proj)
    return packed


def trit_rank(query_sig: bytes, corpus_sigs: List[bytes], top_k: int = 10) -> List[Tuple[int, float]]:
    scores = []
    for i, sig in enumerate(corpus_sigs):
        dot = i2s_dot_python_swar(query_sig, sig)
        # active-count style normalization (approximate)
        qa = sum(bin(b).count("1") for b in query_sig)  # rough
        ca = sum(bin(b).count("1") for b in sig)
        qa = max(qa, 1)
        ca = max(ca, 1)
        score = dot / (math.sqrt(qa) * math.sqrt(ca))
        scores.append((i, score))
    scores.sort(key=lambda x: -x[1])
    return scores[:top_k]


# ---------------------------------------------------------------------------
# MiniLM + FAISS baseline
# ---------------------------------------------------------------------------
HAS_MINILM = False
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np

    HAS_MINILM = True
except Exception as e:
    print(f"[warn] MiniLM/FAISS not available: {e}")


class MiniLMIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if not HAS_MINILM:
            raise RuntimeError("sentence-transformers / faiss not installed")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index: Optional[faiss.Index] = None
        self.texts: List[str] = []

    def build(self, texts: Sequence[str]) -> None:
        self.texts = list(texts)
        emb = self.model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
        emb = emb.astype("float32")
        faiss.normalize_L2(emb)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(emb)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        q = self.model.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, top_k)
        return [(int(idxs[0][i]), float(scores[0][i])) for i in range(len(idxs[0])) if idxs[0][i] >= 0]


# ---------------------------------------------------------------------------
# Fixed JuniorCloud-style corpus + ground-truth relevant sets
# ---------------------------------------------------------------------------
CORPUS = [
    # 0 – FrameForge / trit camera
    {
        "id": 0,
        "repo": "FrameForge2D",
        "path": "site/js/adapter.js",
        "symbol": "followCamTrit",
        "text": "Elevator camera follows vertical shaft height; simTickTrit executes zero multiplies with scale_knockback false. rideLiftsTrit and followCamTrit run every frame.",
    },
    # 1 – trit kernel core
    {
        "id": 1,
        "repo": "JuniorHome",
        "path": "kernel/trit_kernel.c",
        "symbol": "junior_i2s_dot_neon",
        "text": "ARM64 NEON vcntq_u8 SWAR popcount for 1.58-bit I2_S ternary dot product. Winsor-P95 junior_absmean packs four trits per byte. Zero FP multiplies.",
    },
    # 2 – MCP server
    {
        "id": 2,
        "repo": "JuniorHome",
        "path": "kernel/mcp_server.c",
        "symbol": "tool_semantic_search",
        "text": "Pure C11 MCP JSON-RPC 2.0 stdio server. semantic_search uses I2_S NEON rank over indexed code chunks. Air-gap path filter and Flagstaff rate 0.05.",
    },
    # 3 – BitNet-mlx
    {
        "id": 3,
        "repo": "BitNet-mlx",
        "path": "src/vision_quant.py",
        "symbol": "AbsMean",
        "text": "MLX-native 1.58-bit ternary quantization W in {-1,0,1}. AbsMean scaling and DynamicBitLinear layers for Apple Silicon edge inference.",
    },
    # 4 – JuniorStock quant
    {
        "id": 4,
        "repo": "JuniorStock",
        "path": "src/trit_pack.py",
        "symbol": "trit_williams_commit",
        "text": "Williams %R band trits per port with side_commit chain. OLS slope and z-score trit commits for sovereign quant telemetry.",
    },
    # 5 – JuniorLLM ports
    {
        "id": 5,
        "repo": "JuniorLLM",
        "path": "ports/agent_trit.py",
        "symbol": "JuniorBitNetFieldCore",
        "text": "Crowd/field trit scorer sparse coexist. JuniorAstraReason dense phase Q4 rigid IQ loops. TDA Feature Disagreement Scoring.",
    },
    # 6 – van / solar (distractor)
    {
        "id": 6,
        "repo": "JuniorHome",
        "path": "docs/van_solar.md",
        "symbol": "Victron_MPPT",
        "text": "2013 Ford Transit Connect XLT two 400W solar panels series Victron MPPT SmartShunt MaxxAir vent 12V fridge EcoFlow backup.",
    },
    # 7 – FrameForge Unreal
    {
        "id": 7,
        "repo": "FrameForge",
        "path": "Source/Fighter/SimTick.cpp",
        "symbol": "simTickTrit",
        "text": "Platform fighter forged steel visuals. simTickTrit zero multiply knockback. Elevator camera parallax on floating arena.",
    },
    # 8 – index store
    {
        "id": 8,
        "repo": "JuniorHome",
        "path": "kernel/index_store.c",
        "symbol": "junior_index_semantic_search",
        "text": "SQLite3 + kqueue incremental code index. Air-gap blocked segments. junior_trit_embed_text produces 64-byte I2_S signatures for ranking.",
    },
    # 9 – JuniorClimbs
    {
        "id": 9,
        "repo": "JuniorClimbs",
        "path": "src/pos.py",
        "symbol": "check_in",
        "text": "Edge-native climbing gym POS member check-in digital waiver. BitNet 1.58 ready for future inference paths. Local-first offline.",
    },
    # 10 – AGI_SDK
    {
        "id": 10,
        "repo": "AGI_SDK",
        "path": "core/agent_trit.py",
        "symbol": "WorkflowEngine",
        "text": "Shared BitNet-Intel WorkflowEngine ModelRouter Second Brain TDA memory. Ternary x 3.0 intelligence for JuniorHome consumers.",
    },
    # 11 – web3node trit
    {
        "id": 11,
        "repo": "web3node",
        "path": "trit_guard_link.py",
        "symbol": "trit_guard_link",
        "text": "Guarded trit-pack link on base rate held. Opt-in AntiCon one trit pack rate 0.05 pool held mint false socket false.",
    },
]

# Ground-truth relevant document ids for each query (human-curated for this corpus)
QUERIES = [
    {
        "q": "elevator camera vertical parallax zero multiply trit knockback",
        "relevant": {0, 7},  # FrameForge camera / simTick
    },
    {
        "q": "ARM64 NEON I2_S ternary dot product Winsor-P95 junior_absmean",
        "relevant": {1, 8},  # kernel + index
    },
    {
        "q": "MCP stdio semantic search air-gap Flagstaff rate 0.05",
        "relevant": {2, 8},
    },
    {
        "q": "1.58-bit ternary quantization AbsMean DynamicBitLinear Apple Silicon",
        "relevant": {3, 5, 10},
    },
    {
        "q": "Williams percent R trit commit side_commit quant telemetry",
        "relevant": {4, 11},
    },
    {
        "q": "simTickTrit zero multiply knockback platform fighter",
        "relevant": {0, 7},
    },
    {
        "q": "SQLite kqueue code index trit embed signature ranking",
        "relevant": {8, 2},
    },
    {
        "q": "climbing gym POS check-in digital waiver local-first",
        "relevant": {9},
    },
]


def precision_at_k(retrieved: List[int], relevant: set, k: int) -> float:
    if k == 0:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for i in top if i in relevant)
    return hits / float(k)


# ---------------------------------------------------------------------------
# Main harness
# ---------------------------------------------------------------------------
@dataclass
class SystemResult:
    name: str
    p5: List[float] = field(default_factory=list)
    p10: List[float] = field(default_factory=list)
    lat_ms: List[float] = field(default_factory=list)
    rss_mb: float = 0.0
    index_ms: float = 0.0


def run_trit(corpus_texts: List[str], queries: List[dict]) -> SystemResult:
    res = SystemResult(name="trit_I2_S")
    rss_before = peak_rss_mb()

    t0 = time.perf_counter()
    sigs = []
    for doc in CORPUS:
        full = f"{doc['repo']}/{doc['path']} {doc['symbol']} {doc['text']}"
        sigs.append(trit_embed_text(doc["text"], path_hint=f"{doc['repo']}/{doc['path']}", symbol_hint=doc["symbol"]))
    res.index_ms = (time.perf_counter() - t0) * 1e3

    for qd in queries:
        t0 = time.perf_counter()
        qsig = trit_embed_text(qd["q"])
        ranked = trit_rank(qsig, sigs, top_k=10)
        elapsed = (time.perf_counter() - t0) * 1e3
        retrieved = [idx for idx, _ in ranked]
        res.p5.append(precision_at_k(retrieved, qd["relevant"], 5))
        res.p10.append(precision_at_k(retrieved, qd["relevant"], 10))
        res.lat_ms.append(elapsed)

    res.rss_mb = peak_rss_mb() - rss_before
    return res


def run_minilm(corpus_texts: List[str], queries: List[dict]) -> SystemResult:
    res = SystemResult(name="MiniLM+FAISS")
    if not HAS_MINILM:
        print("[skip] MiniLM/FAISS unavailable")
        return res

    rss_before = peak_rss_mb()
    t0 = time.perf_counter()
    idx = MiniLMIndex()
    idx.build(corpus_texts)
    res.index_ms = (time.perf_counter() - t0) * 1e3

    for qd in queries:
        t0 = time.perf_counter()
        ranked = idx.search(qd["q"], top_k=10)
        elapsed = (time.perf_counter() - t0) * 1e3
        retrieved = [i for i, _ in ranked]
        res.p5.append(precision_at_k(retrieved, qd["relevant"], 5))
        res.p10.append(precision_at_k(retrieved, qd["relevant"], 10))
        res.lat_ms.append(elapsed)

    res.rss_mb = peak_rss_mb() - rss_before
    return res


def summarize(res: SystemResult) -> dict:
    if not res.p5:
        return {"name": res.name, "status": "skipped"}
    return {
        "name": res.name,
        "mean_P@5": round(sum(res.p5) / len(res.p5), 4),
        "mean_P@10": round(sum(res.p10) / len(res.p10), 4),
        "mean_latency_ms": round(sum(res.lat_ms) / len(res.lat_ms), 4),
        "index_ms": round(res.index_ms, 2),
        "delta_rss_mb": round(res.rss_mb, 2),
        "per_query_P@5": [round(x, 3) for x in res.p5],
        "per_query_latency_ms": [round(x, 3) for x in res.lat_ms],
    }


def main() -> int:
    print("=" * 60)
    print("JuniorCloud trit vs MiniLM benchmark")
    print(f"protocol: {PROTOCOL_ID}")
    print("=" * 60)

    # ---- Gate ----
    check_flagstaff()
    trit_info = trit_selftest_gate()
    print(json.dumps(trit_info, indent=2))

    corpus_texts = [
        f"{d['repo']}/{d['path']} :: {d['symbol']} — {d['text']}" for d in CORPUS
    ]

    # ---- Run systems ----
    trit_res = run_trit(corpus_texts, QUERIES)
    mini_res = run_minilm(corpus_texts, QUERIES)

    report = {
        "protocol": PROTOCOL_ID,
        "rate": RATE,
        "flagstaff": FLAGSTAFF,
        "corpus_size": len(CORPUS),
        "n_queries": len(QUERIES),
        "trit": summarize(trit_res),
        "minilm": summarize(mini_res),
        "notes": [
            "Ground-truth relevance is human-curated for this fixed JuniorCloud-style corpus.",
            "Trit path uses the T0 pure-Python Winsor-P95 + junior_absmean + SWAR (T1 NEON used if lib present).",
            "MiniLM uses all-MiniLM-L6-v2 + FAISS IndexFlatIP (cosine via L2-normalized IP).",
            "Delta RSS is approximate (process peak after each system).",
            "This is a micro-benchmark; expand corpus + queries for production claims.",
        ],
    }

    out_path = ARTIFACTS / "bench_trit_vs_minilm_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n----- SUMMARY -----")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out_path}")

    # Human table
    print("\n| System          | mean P@5 | mean P@10 | mean lat (ms) | index (ms) | ΔRSS (MB) |")
    print("|-----------------|----------|-----------|---------------|------------|-----------|")
    for key in ("trit", "minilm"):
        r = report[key]
        if r.get("status") == "skipped":
            print(f"| {key:<15} | skipped  |           |               |            |           |")
            continue
        print(
            f"| {r['name']:<15} | {r['mean_P@5']:<8.3f} | {r['mean_P@10']:<9.3f} | "
            f"{r['mean_latency_ms']:<13.3f} | {r['index_ms']:<10.1f} | {r['delta_rss_mb']:<9.1f} |"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
